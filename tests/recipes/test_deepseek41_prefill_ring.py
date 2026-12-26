# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TP1 prefill capacity, tile and decoder replay contracts."""

from dataclasses import replace

import pytest
import torch
from ignition.parameters import ParameterContext

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix, prefill_tiles
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE, UsageError


def parameters(**kwargs):
    base = PreparationConfig().parameters
    return replace(
        base, max_concurrency=16,
        tiered_moe_offload=replace(base.tiered_moe_offload, enabled=True, offload_only=True),
        **kwargs,
    )


@pytest.mark.parametrize("chunk,tile,slots", [(32768, 4096, 24), (65536, 8192, 32), (131072, 8192, 24)])
@pytest.mark.parametrize("capacity", [16, 32, 64])
def test_packed_speculation(chunk, tile, slots, capacity):
    base = parameters(prefill_chunk=8192, packed_prefill=True)
    params = replace(base, speculation=replace(base.speculation, draft_tokens=7, token_capacity=capacity))
    wide = replace(params, prefill_chunk=chunk, prefill_tile=tile, prefill_ring_slots=slots)
    wide.validate(ParameterContext(recipe=RECIPE, world_size=1, command="export"))
    stock = PreparationConfig(parameters=params, devices=(0,))
    cfg = replace(stock, parameters=wide)
    assert cfg.prefill_capacities[-1] == chunk
    assert cfg.decode_tokens == stock.decode_tokens
    assert cfg.draft_tokens == 7
    assert cfg.packed_speculative_shapes == stock.packed_speculative_shapes
    assert cfg.packed_speculative_shapes
    assert cfg.packed_prefill_shapes == stock.packed_prefill_shapes


@pytest.mark.parametrize("changes", [
    dict(prefill_tile=1024), dict(prefill_ring_slots=23), dict(prefill_chunk=16384),
    dict(prefill_ring_host_bytes=123), dict(prefill_tile=0, prefill_ring_slots=32),
])
def test_ring_rejects_invalid_geometry(changes):
    params = parameters(prefill_chunk=65536, prefill_tile=8192)
    with pytest.raises(UsageError, match="--prefill-"):
        replace(params, **changes).validate(ParameterContext(recipe=RECIPE, world_size=1, command="export"))


@pytest.mark.parametrize("rows", [32768, 65536, 131072])
def test_cross_layer_encoder_budget(rows):
    from hyperflare_recipes.components.trellis_prefill import layout

    params = parameters(prefill_chunk=rows, prefill_tile=8192, packed_prefill=True)
    shared = replace(params, tiered_moe_offload=replace(params.tiered_moe_offload, cross_layer_slabs=True))
    checkpoint = RECIPE.checkpoints[0]
    ctx = ParameterContext(recipe=RECIPE, checkpoint=checkpoint, world_size=1, command="export", root=shared)
    shared.validate(ctx)
    costs = RECIPE.ranks[1]
    leased = params.adjust_rank_costs(costs, replace(ctx, root=params))
    dedicated = shared.adjust_rank_costs(costs, ctx)
    assert dedicated.graph_bytes - leased.graph_bytes == sum(layout(rows))


@pytest.mark.parametrize("width", [4096, 8192])
def test_swa_and_feedback_gather_cross_tile(width):
    source = Metadata.allocate(131072, 1, 128, "cpu")
    source.page_table[0] = torch.arange(128).flip(0)
    source.token_ids.copy_(torch.arange(131072) % 129280)
    start = 129
    source.starts.fill_(start)
    packing = PreparedDecoderSuffix(source).functional()
    for length in (131072, 8192 + 43, width, 127, 1, 0):
        source.state_rows.fill_(5 if length else 0)
        source.lengths.fill_(length)
        source.live_counts.copy_(torch.tensor([length, int(length > 0)]))
        source.query_start_loc[1] = length
        source.sample_indices.fill_(max(0, length - 1))
        source.positions.fill_(-1)
        source.positions[:length] = torch.arange(start, start + length)
        suffix = packing.begin(source)
        retained = None
        for j, tile in enumerate(prefill_tiles(source, width)):
            offset = j * width
            assert tile.starts.item() == start + min(length, offset)
            assert tile.lengths.item() == min(width, max(length - offset, 0))
            assert tile.state_rows.item() == (5 if offset < length else 0)
            assert torch.equal(tile.page_table, source.page_table)
            retained = suffix.gather_tile((tile.positions, tile.token_ids), offset, retained)
        assert torch.equal(retained[0], suffix.gather(source.positions))
        assert torch.equal(retained[1], suffix.gather(source.token_ids))


@pytest.mark.parametrize("chunk,batches", [
    (32768, (2, 4)), (65536, (2, 4, 8)), (131072, (2, 4, 8, 16)),
])
def test_stationary_graph_catalog(chunk, batches):
    params = parameters(prefill_chunk=chunk, prefill_tile=8192, packed_prefill=True)
    cfg = PreparationConfig(parameters=params, devices=(0,))
    assert cfg.stationary_prefill_shapes == ()
    enabled = replace(params, layer_stationary_prefill=True)
    ctx = ParameterContext(recipe=RECIPE, world_size=1, command="export")
    enabled.validate(ctx)
    stationary = replace(cfg, parameters=enabled)
    assert stationary.stationary_prefill_shapes == tuple((b, chunk // b, chunk) for b in batches)
    assert stationary.packed_speculative_shapes == cfg.packed_speculative_shapes
    for options in (dict(prefill_tile=0), dict(max_concurrency=1), dict(packed_prefill=False)):
        with pytest.raises(UsageError, match="layer-stationary"):
            replace(enabled, **options).validate(ctx)


@pytest.mark.parametrize("tile", [4096, 8192])
def test_stationary_ragged_lanes(tile):
    from hyperflare_recipes.components.dspark import packed_suffix_slots
    from hyperflare_recipes.recipes.deepseek41.decoder_prefill import prefill_lanes
    from hyperflare_recipes.recipes.deepseek41.macro_prefill import packed_lookup_tile

    width = 16384
    starts = torch.tensor([1025, 7, 643, 500, 0, 16, 127, 0])
    lengths = torch.tensor([8195, 128, 1, 4097, 16384, 121, 8192, 0], dtype=torch.int32)
    rows = len(lengths)
    states = torch.tensor([2, 8, 4, 5, 9, 11, 6, 0])
    pages = torch.arange(rows * 512, dtype=torch.int32).view(rows, -1).flip(1)
    ids = torch.arange(rows * width).view(rows, width)
    source = Metadata.allocate(rows * width, rows, 512, "cpu", token_pages=False)
    source.set(starts, lengths, states, pages, ids, torch.tensor([rows - 1]))
    assert source.token_page_table is None
    packed_positions, slots = packed_suffix_slots(source, lengths)
    table = torch.stack((source.positions, source.token_ids), dim=1)
    for row, lane in enumerate(prefill_lanes(source)):
        count = int(lengths[row])
        pos = starts[row] + torch.arange(count)
        assert torch.equal(lane.positions[:count], pos)
        assert (lane.positions[count:] == -1).all()
        assert torch.equal(lane.token_ids[:count], ids[row, :count])
        for j, t in enumerate(prefill_tiles(lane, tile)):
            assert t.token_page_table.stride(0) == 0
            assert torch.equal(t.token_page_table[0], pages[row])
            table_slice = packed_lookup_tile(table, source, t, row * width + j * tile)
            assert torch.equal(table_slice[:, 0], t.positions.clamp_min(0))
            assert torch.equal(table_slice[:, 1], t.token_ids)
        suffix = PreparedDecoderSuffix(lane).functional().begin(lane)
        assert torch.equal(packed_positions.view(rows, 128)[row], suffix.metadata.positions)
        retained = pos[-128:]
        expected = torch.full((128,), -1)
        expected[:len(retained)] = states[row] * 128 + retained % 128
        assert torch.equal(slots.view(rows, 128)[row], expected)
        assert suffix.metadata.sample_indices.item() == min(127, max(count - 1, 0))
