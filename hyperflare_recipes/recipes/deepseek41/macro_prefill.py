# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TP1 layer-major prefill with tile-local attention and bounded decoder replay."""

import torch

from hyperflare_recipes.components.tiered_moe.macro import encoder_workspace

from .decoder import _collapse_and_normalize, _mean_four_streams_bf16
from .decoder_prefill import prefill_lanes, prefill_tiles


def _finish_tile(layer, normalized, routed, metadata):
    live = {"live_rows": metadata.live_counts[:1]} if getattr(layer, "dynamic_live_rows", False) else {}
    if getattr(layer.mlp_reduce, "fused_addend", False):
        return layer.mlp_reduce(routed, addend=layer.shared(normalized), **live)
    if getattr(layer.shared, "supports_residual", False):
        return layer.mlp_reduce(layer.shared(normalized, residual=routed), **live)
    return layer.mlp_reduce(routed + layer.shared(normalized), **live)


def _lookup_packed(lookups, metadata, width, lanes, carry):
    # Disk rows are contiguous in publication order. FC2 storage is idle until
    # all attention lanes have finished reading their projected Engram rows.
    rows = metadata.positions.numel()
    table = lanes[:rows * 6144 * 2].view(torch.bfloat16).view(rows, 6144)
    for j, lookup in enumerate(lookups):
        start = j * width
        count = (metadata.live_counts[:1] - start).clamp(0, width)
        anchor = carry[j][0][0] if carry else metadata.token_ids[start:start + width]
        table[start:start + width].copy_(lookup(anchor, count))
    return table


def packed_lookup_tile(table, metadata, tile, start):
    row, offset = divmod(start, metadata.max_query_tokens)
    indices = metadata.query_start_loc[row] + offset + torch.arange(tile.positions.numel(), device=table.device)
    return torch.where(tile.positions[:, None] >= 0, table[indices.clamp_max(table.shape[0] - 1)], 0)


def run_macro_prefill(decoder, metadata, raw):
    """Keep token-ordered attention and one encoder-wide expert plan per layer."""
    if raw is None:
        raw = decoder.table_requests(metadata)
    width = decoder.macro_tile
    sources = prefill_lanes(metadata)
    tiles = tuple(t for source in sources for t in prefill_tiles(source, width))
    live = torch.cat([source.positions for source in sources]) >= 0
    valid_count = metadata.live_counts[:1] if len(sources) == 1 else None
    geometry = [decoder.window_metadata(t) for t in tiles]
    dev = metadata.positions.device
    runtime = decoder._offload_runtime
    rows = metadata.positions.numel()
    carry = []
    selection = [(torch.full((width, 512), -1, dtype=torch.int32, device=dev), None, None) for _ in tiles]
    stop = decoder.weights.config.decoder_start
    restored = False
    residual, hidden, routed, lanes, scratch = encoder_workspace(runtime, rows)
    try:
        for index, layer in enumerate(decoder.layers[:stop]):
            lookups = decoder.macro_lookups.get(index)
            packed_table = None
            if lookups is not None and len(sources) > 1:
                packed_table = _lookup_packed(lookups, metadata, width, lanes, carry)
            states = []
            for j, tile in enumerate(tiles):
                span = slice(j * width, (j + 1) * width)
                if index == 0:
                    vision = None
                    if decoder.vision is not None:
                        vision = metadata, torch.arange(span.start, span.stop, device=dev)
                    incoming, mix, _ = decoder._embed_incoming(tile, vision_rows=vision)
                else:
                    incoming, mix = carry[j]
                projected = None
                if lookups is not None:
                    table = (
                        lookups[j](incoming[0], tile.live_counts[:1]) if packed_table is None
                        else packed_lookup_tile(packed_table, metadata, tile, span.start)
                    )
                    projected = layer.engram.projection(table)
                state, selection[j] = layer._run(
                    incoming, mix, tile, geometry[j], selection[j], route_only=True, engram_projected=projected,
                    image_mask=tile.token_ids >= 129280 if layer.has_image_mask else None,
                )
                res, post, comb, normalized, mix, ids, weights = state
                residual[span].copy_(res)
                hidden[span].copy_(normalized)
                states.append((post, comb, mix, ids, weights))
            ids = torch.cat([s[3] for s in states])
            weights = torch.cat([s[4] for s in states])
            ids = torch.where(live[:, None], ids, -1)
            result = layer.experts(
                hidden, ids, weights, num_valid_tokens=valid_count, borrowed=(routed, lanes, scratch),
            )
            carry = []
            for j, (post, comb, mix, _, _) in enumerate(states):
                span = slice(j * width, (j + 1) * width)
                y = _finish_tile(layer, hidden[span], result[span], tiles[j])
                if layer.post is None:
                    routed[span].copy_(y)
                    incoming = (routed[span], residual[span], post, comb)
                else:
                    residual[span].copy_(layer.post(y, residual[span], post, comb))
                    incoming = (residual[span],)
                carry.append((incoming, mix))

        # All L20 writes must finish before any restored decoder slab is consumed.
        if decoder.encoder_only:
            for (incoming, mix), t, g in zip(carry, tiles, geometry, strict=True):
                values = decoder.encoder_boundary(incoming, mix, t, g, emit_tile=True)
            if runtime.lease is not None:
                runtime.lease.restore(runtime, rows, values[3])
            restored = True
            decoder.table_requests.commit(metadata.lengths, raw, metadata)
            return None, None, None, (None, (), raw)
        boundary = decoder.layers[stop].boundary
        suffixes = tuple(decoder.packing.begin(source) for source in sources)
        gathered = [None] * len(sources)
        for j, ((incoming, mix), t, g) in enumerate(zip(carry, tiles, geometry, strict=True)):
            values = boundary(incoming, mix, t, g, decoder.layers[stop].attention.selectors[0], emit_tile=True)
            row, offset = divmod(j * width, metadata.max_query_tokens)
            gathered[row] = suffixes[row].gather_tile(values, offset, gathered[row])
        if runtime.lease is not None:
            runtime.lease.restore(runtime, rows, gathered[-1][0])
        restored = True
    finally:
        if not restored and runtime.lease is not None:
            runtime.lease.restore(runtime, rows, residual)
    if len(sources) > 1:
        hidden, auxiliary = _packed_suffix(decoder, stop, suffixes, gathered)
        logits = decoder.head(hidden, row_indices=None)
        decoder.table_requests.commit(metadata.lengths, raw, metadata)
        return hidden, logits, auxiliary, (None, (), raw, None)
    suffix, gathered = suffixes[0], gathered[0]
    tail = suffix.metadata
    indices = decoder.suffix_window_metadata(tail, replay_start=suffix.replay_start)
    incoming, mix = (gathered[0],), gathered[-1]
    selected = (None, None, None)
    auxiliary = torch.zeros(decoder.auxiliary_shape, dtype=decoder.auxiliary_dtype, device=dev)
    for index, layer in enumerate(decoder.layers[stop:], start=stop):
        capture = index in decoder.aux_layers
        handoff = [] if capture and len(incoming) != 1 else None
        previous = incoming[0]
        incoming, mix, _, selected = layer(
            incoming, mix, tail, indices, selected,
            boundary=(gathered[:4], mix) if index == stop else None,
            image_mask=tail.token_ids >= 129280 if layer.has_image_mask else None,
            residual_handoff=handoff,
        )
        if capture:
            feedback = _mean_four_streams_bf16(previous if handoff is None else handoff[0])
            column = decoder.aux_layers.index(index) * 5120
            auxiliary[:, column:column + 5120].copy_(torch.where(suffix.live[:, None], feedback, 0))
    hidden = _collapse_and_normalize(
        incoming[0], mix, decoder.weights.norm, decoder.weights.config.text["rms_norm_eps"],
        samples=tail.sample_indices,
    )
    logits = decoder.head(hidden, row_indices=None)
    decoder.table_requests.commit(metadata.lengths, raw, metadata)
    return hidden, logits, auxiliary, (None, (), raw, None)


def _packed_suffix(decoder, stop, suffixes, gathered):
    tails = [s.metadata for s in suffixes]
    windows = [decoder.suffix_window_metadata(s.metadata, replay_start=s.replay_start) for s in suffixes]
    selected = [(None, None, None)] * len(tails)
    carry = [((values[0],), values[-1]) for values in gathered]
    live = torch.cat([s.live for s in suffixes])
    auxiliary = torch.zeros(decoder.auxiliary_shape, dtype=decoder.auxiliary_dtype, device=live.device)
    for index, layer in enumerate(decoder.layers[stop:], start=stop):
        capture = index in decoder.aux_layers
        states = []
        for row, tail in enumerate(tails):
            incoming, mix = carry[row]
            handoff = [] if capture and len(incoming) != 1 else None
            if capture and handoff is None:
                feedback = _mean_four_streams_bf16(incoming[0])
            state, selected[row] = layer._run(
                incoming, mix, tail, windows[row], selected[row], route_only=True,
                boundary=(gathered[row][:4], mix) if index == stop else None,
                image_mask=tail.token_ids >= 129280 if layer.has_image_mask else None,
                residual_handoff=handoff,
            )
            states.append(state)
            if capture:
                if handoff is not None:
                    feedback = _mean_four_streams_bf16(handoff[0])
                column = decoder.aux_layers.index(index) * 5120
                auxiliary[row * 128:(row + 1) * 128, column:column + 5120].copy_(
                    torch.where(suffixes[row].live[:, None], feedback, 0)
                )
        normalized = torch.cat([s[3] for s in states])
        ids = torch.where(live[:, None], torch.cat([s[5] for s in states]), -1)
        routed = layer.experts(normalized, ids, torch.cat([s[6] for s in states]))
        carry = []
        for row, (res, post, comb, x, mix, _, _) in enumerate(states):
            y = _finish_tile(layer, x, routed[row * 128:(row + 1) * 128], tails[row])
            incoming = (layer.post(y, res, post, comb),) if layer.post is not None else (y, res, post, comb)
            carry.append((incoming, mix))
    hidden = torch.cat([
        _collapse_and_normalize(
            incoming[0], mix, decoder.weights.norm, decoder.weights.config.text["rms_norm_eps"],
            samples=tail.sample_indices,
        )
        for (incoming, mix), tail in zip(carry, tails, strict=True)
    ])
    return hidden, auxiliary
