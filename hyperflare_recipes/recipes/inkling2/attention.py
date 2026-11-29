# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Whole-head attention shards with FP8 histories, relative bias and causal convolutions.

Prefill stages the complete query chunk after its preceding sliding window.
Verification stages candidate window entries without changing committed rings
or convolution histories. Accepted counts commit those histories afterward.
Full-attention candidates write private request pages. Attention uses BF16
queries and relative-bias operands, FP8 K/V and FP32 row sinks. The gated
BF16 result projects to FP32 partial sums for cross-rank reduction before the
replicated BF16 output convolution.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.causal_convolution import PreparedCausalConvolution
from hyperflare_recipes.components.head_gate import PreparedHeadGate
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from ignition.preparation.persistent import persistent_empty
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from ignition.preparation.triton import launch_triton, prepare_triton

from .arithmetic import l2_clip, log_scaling
from .pool import KV_DTYPE, PAGE_TOKENS
from ignition.preparation.rebuild_manifest import weight_container

RELATIVE_RANK = 16


def _launch_compiled(owner, attr, kernel, args, grid, **options):
    # Compiled forwards trace the kernel, never the process-local Triton handle.
    compiled = None if torch.compiler.is_compiling() or get_proxy_mode() is not None else getattr(owner, attr)
    launch_triton(kernel, compiled, args, grid, **options)


@dataclass(frozen=True)
class Columns:
    """Column ranges of one rank's fused attention projections, by stream."""

    streams: tuple[tuple[tuple[str, int], ...], ...]

    @classmethod
    def of(cls, local, heads, kv_heads, dim, width, separate_inputs=False):
        query = (("query", heads * dim), ("gate", heads * dim))
        relative = (("relative", heads * RELATIVE_RANK), ("sink", heads))
        if local and separate_inputs:
            return cls(((*query, *relative), (("key", kv_heads * dim),), (("value", kv_heads * dim),)))
        if local:
            return cls(((*query, ("key", kv_heads * dim), ("value", kv_heads * dim), *relative),))
        return cls(((*query, *relative), (("key", kv_heads * dim), ("key_lags", kv_heads * width)),
                    (("value", kv_heads * dim), ("value_lags", kv_heads * width))))

    def widths(self):
        """Fused output widths, padded to 8 columns so that every BF16 row starts 16-byte aligned."""
        return tuple(-(-sum(width for _, width in stream) // 8) * 8 for stream in self.streams)

    def split(self, outputs):
        parts = {}
        for stream, output in zip(self.streams, outputs, strict=True):
            offset = 0
            for name, width in stream:
                parts[name] = output[:, offset:offset + width]
                offset += width
        return parts


@weight_container(('projections', 'query_clip_scale', 'relative_clip_scale', 'relative_projection', 'relative_rows', 'key_convolution', 'value_convolution', 'output'))
@dataclass(frozen=True)
class AttentionWeights:
    """One rank's attention tensors of one layer in serving layouts.

    `projections` hold one fused BF16 weight per input stream with the rows of
    `Columns`. Local layers carry static `[channels, 1, W]` K/V convolution taps;
    global layers carry `[W, channels]` static lag taps. `relative_projection` is
    the checkpoint's `[16, extent]` relative-logit projection and
    `relative_rows` its contiguous `[extent, 16]` transpose.
    """

    projections: tuple[torch.Tensor, ...]
    query_clip_scale: torch.Tensor
    relative_clip_scale: torch.Tensor
    relative_projection: torch.Tensor
    relative_rows: torch.Tensor
    key_convolution: torch.Tensor
    value_convolution: torch.Tensor
    output: torch.Tensor


def fuse_projections(placed, columns: Columns, *, local):
    """Concatenate a rank's projection rows in `Columns` order; padding rows are zero."""
    from ignition.preparation.persistent import persistent_zeros

    names = {"query": "query", "gate": "output_gate", "key": "key", "value": "value", "relative": "relative_query",
             "sink": "sink", "key_lags": "key_convolution_dynamic", "value_lags": "value_convolution_dynamic"}
    fused = []
    for stream, width in zip(columns.streams, columns.widths(), strict=True):
        hidden = placed["query"].shape[1]
        weight = persistent_zeros((width, hidden), dtype=torch.bfloat16, device=placed["query"].device)
        offset = 0
        for name, rows in stream:
            source = placed[names[name]]
            if source.shape != (rows, hidden):
                raise ValueError(f"{names[name]} has {tuple(source.shape)} rows, the fused projection requires {rows}")
            weight[offset:offset + rows].copy_(source)
            offset += rows
        fused.append(weight)
    return tuple(fused)


def attention_weights(placed, *, local, heads, kv_heads, dim, width, separate_inputs=False):
    """Serving attention tensors from one rank's placed checkpoint roles (`weights.checkpoint_layout`)."""
    from ignition.preparation.persistent import persistent_copy

    columns = Columns.of(local, heads, kv_heads, dim, width, separate_inputs)
    projection = placed["relative_projection"]
    if local:
        key, value = placed["key_convolution"], placed["value_convolution"]
    else:
        key, value = placed["key_convolution_static"], placed["value_convolution_static"]
    return AttentionWeights(fuse_projections(placed, columns, local=local), placed["query_clip_scale"],
        placed["relative_clip_scale"], projection, persistent_copy(projection.t().contiguous()), key, value,
        placed["output"])


@dataclass(frozen=True)
class LayerCache:
    """A layer's rank-local storage: K/V (paged or ring pages) and K/V convolution histories.

    Local layers also expose each continuation row's K and V rings as bytes
    (`key_rings`, `value_rings`, `[rows, ring bytes]`), which prefill reads and
    rewrites one request row at a time.
    """

    key: torch.Tensor
    value: torch.Tensor
    key_history: torch.Tensor
    value_history: torch.Tensor
    ring_row_pages: int = 0
    key_rings: torch.Tensor | None = None
    value_rings: torch.Tensor | None = None

    @classmethod
    def of(cls, pool, layer):
        if pool.text.local(layer):
            return cls(pool.ring_pages(layer, "key"), pool.ring_pages(layer, "value"),
                       pool.history(layer, "key_convolution"), pool.history(layer, "value_convolution"),
                       pool.ring_row_pages, pool.ring_rows(layer, "key"), pool.ring_rows(layer, "value"))
        return cls(pool.cache(layer, "key"), pool.cache(layer, "value"), pool.history(layer, "key_convolution"),
                   pool.history(layer, "value_convolution"))


def ring_slots(positions, rows, ring, row_pages):
    """Flat cache slots of positions in their requests' rings."""
    slot = positions.clamp_min(0).remainder(ring)
    page = rows * row_pages + slot // PAGE_TOKENS
    return torch.where(positions >= 0, page * PAGE_TOKENS + slot % PAGE_TOKENS, -1)


def rotated_ring(metadata, ring, window, row_pages):
    """Page tables and lengths that list each decoding request's window in position order.

    Returns int32 `[requests, ring pages]` pages, starting with the page that holds
    position `max(p - window + 1, 0)` of the request's current position `p`, and
    each request's key count from that page's first position through `p`.
    """
    m = metadata
    count = ring // PAGE_TOKENS
    current = (m.starts + m.lengths - 1).clamp_min(0)
    first = (current - window + 1).clamp_min(0) // PAGE_TOKENS
    columns = torch.arange(count, device=current.device)
    pages = m.state_rows[:, None] * row_pages + (first[:, None] + columns).remainder(count)
    lengths = torch.where(m.lengths > 0, current + 1 - first * PAGE_TOKENS, 0)
    return pages.int(), lengths.int()


class PreparedAttention(torch.nn.Module):
    """A rank's attention for prefill, decode or speculative verification."""

    def __init__(self, layer, weights: AttentionWeights, text, cache: LayerCache, metadata, *, mode, tokens,
                 session, workspace, name, examples=None, tuning_page_count=None, output_dtype=torch.float32):
        super().__init__()
        if mode not in ("prefill", "decode", "verify"):
            raise ValueError(f"unsupported Inkling attention mode: {mode}")
        self.layer, self.mode, self.text, self.cache = layer, mode, text, cache
        self.local = text.local(layer)
        self.heads, self.kv_heads, self.dim = weights.query_clip_scale.shape[0], cache.key.shape[2], text.head_dim
        self.window, self.ring = text.window, text.window + PAGE_TOKENS
        self.columns = Columns.of(self.local, self.heads, self.kv_heads, self.dim, text.convolution_width,
                                  separate_inputs=len(weights.projections) == 3)
        self.weights = weights
        self.key_convolution = PreparedCausalConvolution(weights.key_convolution, cache.key_history,
            dynamic_heads=0 if self.local else self.kv_heads)
        self.value_convolution = PreparedCausalConvolution(weights.value_convolution, cache.value_history,
            dynamic_heads=0 if self.local else self.kv_heads)
        device = weights.output.device
        examples = {} if examples is None else examples

        def example(role, shape, dtype=torch.bfloat16):
            from ignition.preparation.examples import declaration_tensor
            return declaration_tensor(examples, role, shape, dtype, device)

        source = example("inkling.attention.source", (tokens, text.hidden))
        self.projections = tuple(UnquantizedProjection(source, weight,
            example(f"inkling.attention.projection{index}", (tokens, width)), session=session,
            name=f"{name}.projection{index}").functional(session=session)
            for index, (weight, width) in enumerate(zip(weights.projections, self.columns.widths(), strict=True)))
        attended = example("inkling.attention.attended", (tokens, self.heads * self.dim))
        self.output_projection = UnquantizedProjection(attended, weights.output,
            example("inkling.attention.partial", (tokens, text.hidden), output_dtype),
            session=session, name=f"{name}.output").functional(session=session)
        query = example("inkling.attention.query", (tokens, self.heads, self.dim))
        output = example("inkling.attention.output", (tokens, self.heads, self.dim))
        sink = example("inkling.attention.sink", (tokens, self.heads), torch.float32)
        key = example("inkling.attention.key", (tokens, self.kv_heads, self.dim))
        value = example("inkling.attention.value", (tokens, self.kv_heads, self.dim))
        relative_ex = example("inkling.attention.relative_factor", (tokens, self.heads, RELATIVE_RANK))
        gain_key = ("inkling.attention.value_norm_gain", self.dim, device)
        gain = examples.get(gain_key)
        if gain is None:
            gain = examples[gain_key] = persistent_empty((self.dim,), torch.bfloat16, device).fill_(1)
        self.value_norm = PreparedRMSNorm(value.view(-1, self.dim), gain,
            example("inkling.attention.normalized_value", (tokens * self.kv_heads, self.dim)),
            eps=text.eps, session=session, name=f"{name}.value_norm").functional()
        proj_exs = [example(f"inkling.attention.projection{i}", (tokens, w)) for i, w in enumerate(self.columns.widths())]
        projection = proj_exs[0]
        parts_ex = self.columns.split(proj_exs)
        self._kv_strides = (parts_ex["key"].stride(0), parts_ex["value"].stride(0))
        # Prepared fused Triton L2-clip kernels (query + relative + sink + log_scaling, and key).
        self._use_qrs = (
            device.type == "cuda" and (self.dim & (self.dim - 1)) == 0 and (RELATIVE_RANK & (RELATIVE_RANK - 1)) == 0
        )
        self._use_kv_verify = (
            self._use_qrs
            and self.local
            and mode == "verify"
            and self.key_convolution.width == 4
            and self.value_convolution.width == 4
        )
        self._qrs_compiled = self._key_clip_compiled = self._kv_verify_compiled = None
        self._qrs_opts = self._key_clip_opts = self._kv_verify_opts = None
        self._qrs_grid = self._key_clip_grid = self._kv_verify_grid = None
        if self._use_qrs:
            col_offsets, off = {}, 0
            for col_name, col_w in self.columns.streams[0]:
                col_offsets[col_name] = off
                off += col_w
            qs = weights.query_clip_scale
            rs = weights.relative_clip_scale
            qs0 = qs.stride(0)
            qs1 = 0 if (qs.ndim < 2 or qs.shape[1] == 1) else qs.stride(1)
            rs0 = rs.stride(0)
            rs1 = 0 if (rs.ndim < 2 or rs.shape[1] == 1) else rs.stride(1)
            self._qrs_grid = (tokens, self.heads, 1)
            self._qrs_opts = dict(
                PROJ_STRIDE=projection.stride(0),
                Q_OFF=col_offsets["query"], R_OFF=col_offsets["relative"], S_OFF=col_offsets["sink"],
                HEADS=self.heads, DIM=self.dim, REL_RANK=RELATIVE_RANK,
                QS0=qs0, QS1=qs1, RS0=rs0, RS1=rs1,
                QK_CLIP=float(text.qk_clip), REL_CLIP=float(text.relative_clip), EPS=1e-6,
                USE_TAU=not self.local, LOG_FLOOR=float(text.log_scaling_floor), LOG_ALPHA=float(text.log_scaling_alpha),
                num_warps=2, enable_fp_fusion=False,
            )
            self._qrs_compiled = prepare_triton(
                _qrs_clip_kernel,
                (projection, qs, rs, metadata.positions, query, relative_ex, sink),
                self._qrs_grid, **self._qrs_opts,
            ).compiled
            key_flat_ex = example("inkling.attention.key_flat", (tokens, self.kv_heads * self.dim))
            self._key_clip_grid = (tokens, self.kv_heads, 1)
            self._key_clip_opts = dict(
                KV_HEADS=self.kv_heads, DIM=self.dim,
                QK_CLIP=float(text.qk_clip), EPS=1e-6,
                num_warps=2, enable_fp_fusion=False,
            )
            self._key_clip_compiled = prepare_triton(
                _key_l2_clip_kernel,
                (key_flat_ex, key),
                self._key_clip_grid, **self._key_clip_opts,
            ).compiled
            if self.local and mode == "verify" and self.key_convolution.width == 4 and self.value_convolution.width == 4:
                reqs = metadata.state_rows.numel()
                kv_ch = self.kv_heads * self.dim
                prev_k_ex = example("inkling.attention.prev_k", (reqs, 3, kv_ch))
                prev_v_ex = example("inkling.attention.prev_v", (reqs, 3, kv_ch))
                self._kv_verify_grid = (max(tokens, reqs), self.kv_heads, 1)
                self._kv_verify_opts = dict(
                    TOKENS=tokens, SEQS=reqs, KV_HEADS=self.kv_heads, DIM=self.dim,
                    XKS=self._kv_strides[0], XVS=self._kv_strides[1],
                    HKS0=cache.key_history.stride(0), HKS1=cache.key_history.stride(1),
                    HVS0=cache.value_history.stride(0), HVS1=cache.value_history.stride(1),
                    SCALE=float(self.key_convolution.scale), QK_CLIP=float(text.qk_clip),
                    CLIP_EPS=1e-6, NORM_EPS=float(text.eps),
                    num_warps=2, enable_fp_fusion=False,
                )
                self._kv_verify_compiled = prepare_triton(
                    _local_kv_sconv_clip_norm_verify,
                    (parts_ex["key"], parts_ex["value"],
                     self.key_convolution.weight, self.value_convolution.weight,
                     cache.key_history, cache.value_history,
                     metadata.requests, metadata.positions, metadata.query_start_loc, metadata.state_rows,
                     key, value, prev_k_ex, prev_v_ex),
                    self._kv_verify_grid, **self._kv_verify_opts,
                ).compiled
        channels = self.heads * self.dim
        self.gate = PreparedHeadGate(attended.view(tokens, channels, 1), projection[:, channels:2 * channels],
            session=session, name=f"{name}.gate").functional(session=session)
        slots = example("inkling.attention.slots", (tokens,), torch.int64)
        requests = metadata.lengths.numel()
        self.writer = None
        self._stage_compiled = self._retain_compiled = None
        self._stage_opts = self._retain_opts = None
        self._stage_grid = self._retain_grid = None
        if self.local and mode in ("prefill", "verify"):
            self.staged_pages = -(-(self.window - 1 + metadata.max_query_tokens) // PAGE_TOKENS)
            count = requests * self.staged_pages
            cache_key = example("inkling.attention.staged_key", (count, PAGE_TOKENS, self.kv_heads, self.dim), KV_DTYPE)
            cache_value = example("inkling.attention.staged_value", (count, PAGE_TOKENS, self.kv_heads, self.dim), KV_DTYPE)
            pages = torch.arange(count, dtype=torch.int32, device=device).view(requests, self.staged_pages)
            self.staged_table = pages
            cap = self.staged_pages * PAGE_TOKENS
            row_elems = self.kv_heads * self.dim
            block_e = triton.next_power_of_2(row_elems)
            out_len = example("inkling.attention.staged_lengths", (requests,), torch.int32)
            row_stride = cache.key_rings.stride(0)
            if cache.value_rings.stride(0) != row_stride or cache.key_rings.stride(1) != 1 or cache.value_rings.stride(1) != 1:
                raise ValueError("ring staging requires matching row strides and contiguous ring elements")
            self._stage_opts = dict(
                RING_LEN=self.ring, RING_ROW_STRIDE=row_stride, WINDOW=self.window, CAPACITY=cap,
                ROW_ELEMS=row_elems, MAX_TOKENS=tokens, BLOCK_E=block_e, num_warps=4,
            )
            self._stage_grid = (requests, cap, 1)
            self._stage_compiled = prepare_triton(
                _stage_kv_kernel,
                (cache.key_rings.view(KV_DTYPE), cache.value_rings.view(KV_DTYPE), key, value,
                 metadata.state_rows, metadata.starts, metadata.lengths, metadata.query_start_loc,
                 cache_key, cache_value, out_len),
                self._stage_grid, **self._stage_opts,
            ).compiled
            retain_w = min(metadata.max_query_tokens, self.ring)
            counts_ex = example("inkling.attention.retain_counts", (requests,), torch.int32)
            self._retain_opts = dict(
                RING_LEN=self.ring, RING_ROW_STRIDE=row_stride, ROW_ELEMS=row_elems, MAX_TOKENS=tokens,
                BLOCK_E=block_e, num_warps=4,
            )
            self._retain_grid = (requests, retain_w, 1)
            self._retain_compiled = prepare_triton(
                _retain_kv_kernel,
                (cache.key_rings.view(KV_DTYPE), cache.value_rings.view(KV_DTYPE), key, value,
                 metadata.state_rows, metadata.starts, counts_ex, metadata.query_start_loc),
                self._retain_grid, **self._retain_opts,
            ).compiled
        else:
            cache_key, cache_value = cache.key, cache.value
            pages = (example("inkling.attention.ring_table", (requests, self.ring // PAGE_TOKENS), torch.int32)
                     if self.local else metadata.page_table)
            self.writer = PreparedPagedKVWriter(key, value, cache_key, cache_value, slots,
                session=session, name=f"{name}.cache_write").functional()
        lengths = example("inkling.attention.lengths", (requests,), torch.int32)
        if mode == "prefill":
            bias_arguments = dict(relative_bias_factors=example("inkling.attention.relative_factor",
                (tokens, self.heads, RELATIVE_RANK)), relative_bias_projection=weights.relative_rows)
        else:
            bias_arguments = dict(relative_bias=example("inkling.attention.relative_bias",
                (tokens, self.heads, weights.relative_projection.shape[1])))
        self.attention = PreparedPagedAttention(query, cache_key, cache_value, pages, lengths,
            metadata.query_start_loc, output, sink=sink, mode="extend" if mode == "prefill" else mode,
            width=metadata.max_query_tokens, window=self.window - 1 if self.local else -1,
            tuning_page_count=min(tuning_page_count or cache_key.shape[0], cache_key.shape[0]),
            session=session, workspace=workspace, name=f"{name}.attention", **bias_arguments)
        self.attention = self.attention.functional(session=session,
            k_cache=None if self.local and mode in ("prefill", "verify") else cache.key,
            v_cache=None if self.local and mode in ("prefill", "verify") else cache.value,
            cache_seqlens=None, page_table=None, cu_seqlens_q=None, sink=None,
            **({"relative_bias_factors": None, "relative_bias_projection": None} if mode == "prefill"
               else {"relative_bias": None}))

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.endswith("_compiled")}

    def project(self, streams, metadata):
        """Fused projections, convolved and clipped K/V and queries, sinks and gates of `streams`."""
        t, m = self.text, metadata
        inputs = streams if len(streams) == len(self.projections) else streams * len(self.projections)
        projected = [projection(source) for projection, source in zip(self.projections, inputs, strict=True)]
        parts = self.columns.split(projected)
        tokens = m.positions.shape[0]
        heads, kv_heads, dim = self.heads, self.kv_heads, self.dim
        key_raw, value_raw = parts["key"], parts["value"]
        if self._use_kv_verify:
            device = projected[0].device
            reqs = m.state_rows.numel()
            kv_ch = kv_heads * dim
            key = torch.empty((tokens, kv_heads, dim), dtype=torch.bfloat16, device=device)
            value = torch.empty((tokens, kv_heads, dim), dtype=torch.bfloat16, device=device)
            key_previous = torch.empty((reqs, 3, kv_ch), dtype=torch.bfloat16, device=device)
            value_previous = torch.empty((reqs, 3, kv_ch), dtype=torch.bfloat16, device=device)
            _launch_compiled(
                self, "_kv_verify_compiled", _local_kv_sconv_clip_norm_verify,
                (key_raw, value_raw, self.key_convolution.weight, self.value_convolution.weight,
                 self.cache.key_history, self.cache.value_history,
                 m.requests, m.positions, m.query_start_loc, m.state_rows,
                 key, value, key_previous, value_previous),
                self._kv_verify_grid, **self._kv_verify_opts,
            )
            query = torch.empty((tokens, heads, dim), dtype=torch.bfloat16, device=device)
            relative = torch.empty((tokens, heads, RELATIVE_RANK), dtype=torch.bfloat16, device=device)
            sink = torch.empty((tokens, heads), dtype=torch.float32, device=device)
            _launch_compiled(
                self, "_qrs_compiled", _qrs_clip_kernel,
                (projected[0], self.weights.query_clip_scale, self.weights.relative_clip_scale,
                 m.positions, query, relative, sink),
                self._qrs_grid, **self._qrs_opts,
            )
            return dict(query=query, key=key, value=value, relative=relative, sink=sink,
                        gate=parts["gate"].reshape(tokens, heads, dim), key_raw=key_raw, value_raw=value_raw,
                        key_previous=key_previous, value_previous=value_previous)
        dynamic_shape = (tokens, kv_heads, t.convolution_width)
        key, key_previous = self.key_convolution(key_raw, m,
            dynamic=None if self.local else parts["key_lags"].reshape(dynamic_shape), commit=self.mode != "verify")
        value, value_previous = self.value_convolution(value_raw, m,
            dynamic=None if self.local else parts["value_lags"].reshape(dynamic_shape), commit=self.mode != "verify")
        if self._use_qrs:
            device = projected[0].device
            query = torch.empty((tokens, heads, dim), dtype=torch.bfloat16, device=device)
            relative = torch.empty((tokens, heads, RELATIVE_RANK), dtype=torch.bfloat16, device=device)
            sink = torch.empty((tokens, heads), dtype=torch.float32, device=device)
            _launch_compiled(
                self, "_qrs_compiled", _qrs_clip_kernel,
                (projected[0], self.weights.query_clip_scale, self.weights.relative_clip_scale,
                 m.positions, query, relative, sink),
                self._qrs_grid, **self._qrs_opts,
            )
            key_clipped = torch.empty((tokens, kv_heads, dim), dtype=torch.bfloat16, device=device)
            _launch_compiled(
                self, "_key_clip_compiled", _key_l2_clip_kernel,
                (key, key_clipped),
                self._key_clip_grid, **self._key_clip_opts,
            )
            key = key_clipped
        else:
            tau = None if self.local else log_scaling(m.positions, t.log_scaling_floor, t.log_scaling_alpha)
            query = l2_clip(parts["query"].reshape(tokens, heads, dim), t.qk_clip, scale=self.weights.query_clip_scale,
                            tau=tau)
            key = l2_clip(key.reshape(tokens, kv_heads, dim), t.qk_clip)
            relative = l2_clip(parts["relative"].reshape(tokens, heads, RELATIVE_RANK), t.relative_clip,
                               scale=self.weights.relative_clip_scale, tau=tau)
            sink = parts["sink"].to(dtype=torch.float32, memory_format=torch.contiguous_format)
        value = self.value_norm(value.view(-1, dim)).view(tokens, kv_heads, dim)
        return dict(query=query, key=key, value=value, relative=relative, sink=sink,
                    gate=parts["gate"].reshape(tokens, heads, dim), key_raw=key_raw, value_raw=value_raw,
                    key_previous=key_previous, value_previous=value_previous)

    def attend(self, streams, metadata, *, global_cache=None):
        """The gated attention `[tokens, heads * dim]` and its partial output projection."""
        m = metadata
        values = self.project(streams, m)
        if self.mode == "prefill":
            attended = self._prefill(values, m, global_cache=global_cache)
        elif self.mode == "verify":
            attended = self._verify(values, m, global_cache=global_cache)
        else:
            attended = self._decode(values, m, global_cache=global_cache)
        attended = self.gate(attended.view(attended.shape[0], -1, 1),
            values["gate"].reshape(attended.shape[0], -1)).flatten(1)
        return attended, self.output_projection(attended), values

    def forward(self, streams, metadata):
        return self.attend(streams, metadata)[1]

    def _stage_kv(self, key, value, m):
        requests = m.lengths.numel()
        count = requests * self.staged_pages
        staged_key = torch.empty((count, PAGE_TOKENS, self.kv_heads, self.dim), dtype=KV_DTYPE, device=key.device)
        staged_value = torch.empty((count, PAGE_TOKENS, self.kv_heads, self.dim), dtype=KV_DTYPE, device=key.device)
        lengths = torch.empty((requests,), dtype=torch.int32, device=key.device)
        launch_triton(
            _stage_kv_kernel, self._stage_compiled,
            (self.cache.key_rings.view(KV_DTYPE), self.cache.value_rings.view(KV_DTYPE), key, value,
             m.state_rows, m.starts, m.lengths, m.query_start_loc, staged_key, staged_value, lengths),
            self._stage_grid, **self._stage_opts,
        )
        return staged_key, staged_value, lengths

    def _retain_kv(self, key, value, counts, m):
        launch_triton(
            _retain_kv_kernel, self._retain_compiled,
            (self.cache.key_rings.view(KV_DTYPE), self.cache.value_rings.view(KV_DTYPE), key, value,
             m.state_rows, m.starts, counts, m.query_start_loc),
            self._retain_grid, **self._retain_opts,
        )

    def _prefill(self, v, m, *, global_cache=None):
        key, value = v["key"], v["value"]
        if self.local:
            staged_key, staged_value, staged = self._stage_kv(key, value, m)
            self._retain_kv(key, value, m.lengths, m)
            return self.attention(v["query"], sink=v["sink"], relative_bias_factors=v["relative"],
                                  relative_bias_projection=self.weights.relative_rows,
                                  k_cache=staged_key, v_cache=staged_value, cache_seqlens=staged,
                                  page_table=self.staged_table, cu_seqlens_q=m.query_start_loc)
        slots, lengths = (_page_slots(m), torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()) if global_cache is None else global_cache
        self.writer(key, value, slots)
        return self.attention(v["query"], sink=v["sink"], relative_bias_factors=v["relative"],
                                  relative_bias_projection=self.weights.relative_rows,
                              cache_seqlens=lengths, page_table=m.page_table, cu_seqlens_q=m.query_start_loc)

    def _decode(self, v, m, *, global_cache=None):
        if self.local:
            slots = ring_slots(m.positions, m.state_rows[m.requests], self.ring, self.cache.ring_row_pages)
            pages, lengths = rotated_ring(m, self.ring, self.window, self.cache.ring_row_pages)
        else:
            slots, lengths = (_page_slots(m), torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()) if global_cache is None else global_cache
            pages = m.page_table
        self.writer(v["key"], v["value"], slots)
        tokens = v["relative"].shape[0]
        bias = (v["relative"].reshape(tokens * self.heads, RELATIVE_RANK) @ self.weights.relative_projection)
        attended = self.attention(v["query"], sink=v["sink"], relative_bias=bias.view(tokens, self.heads, -1),
                                  cache_seqlens=lengths, page_table=pages, cu_seqlens_q=m.query_start_loc)
        return attended

    def _verify(self, v, m, *, global_cache=None):
        if self.local:
            cache_key, cache_value, lengths = self._stage_kv(v["key"], v["value"], m)
            pages = self.staged_table
            kwargs = dict(k_cache=cache_key, v_cache=cache_value)
        else:
            slots, lengths = (_page_slots(m), torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()) if global_cache is None else global_cache
            self.writer(v["key"], v["value"], slots)
            pages = m.page_table
            kwargs = {}
        bias = (v["relative"].flatten(0, 1) @ self.weights.relative_projection).view(
            v["relative"].shape[0], self.heads, -1)
        return self.attention(v["query"], sink=v["sink"], relative_bias=bias,
            cache_seqlens=lengths, page_table=pages, cu_seqlens_q=m.query_start_loc, **kwargs)

    def commit(self, values, counts, metadata):
        self.key_convolution.commit(values["key_previous"], values["key_raw"], metadata, counts=counts)
        self.value_convolution.commit(values["value_previous"], values["value_raw"], metadata, counts=counts)
        if self.local:
            self._retain_kv(values["key"], values["value"], counts.int(), metadata)


@triton.jit
def _qrs_clip_kernel(
    Proj0, QScale, RScale, Positions,
    OutQ, OutR, OutS,
    PROJ_STRIDE: tl.constexpr,
    Q_OFF: tl.constexpr, R_OFF: tl.constexpr, S_OFF: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, REL_RANK: tl.constexpr,
    QS0: tl.constexpr, QS1: tl.constexpr, RS0: tl.constexpr, RS1: tl.constexpr,
    QK_CLIP: tl.constexpr, REL_CLIP: tl.constexpr, EPS: tl.constexpr,
    USE_TAU: tl.constexpr, LOG_FLOOR: tl.constexpr, LOG_ALPHA: tl.constexpr,
):
    """Fused Q/Relative scaled L2-clip (+ exact BF16 round before global log-scaling) and FP32 sink extraction."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    row_base = t * PROJ_STRIDE
    if USE_TAU:
        pos = tl.maximum(tl.load(Positions + t).to(tl.int64), 0).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / LOG_FLOOR, 1.0)
        tau = 1.0 + LOG_ALPHA * tl.log(ratio)
    else:
        tau = 1.0

    d = tl.arange(0, DIM)
    qv = tl.load(Proj0 + row_base + Q_OFF + h * DIM + d).to(tl.float32)
    qs = tl.load(QScale + h * QS0 + d * QS1).to(tl.float32)
    qv = qv * qs
    qnorm = tl.sqrt(tl.sum(qv * qv, axis=0))
    qy = (qv * tl.minimum(QK_CLIP / (qnorm + EPS), 1.0)).to(tl.bfloat16)
    if USE_TAU:
        qy = (qy.to(tl.float32) * tau).to(tl.bfloat16)
    tl.store(OutQ + (t * HEADS + h) * DIM + d, qy)

    rd = tl.arange(0, REL_RANK)
    rv = tl.load(Proj0 + row_base + R_OFF + h * REL_RANK + rd).to(tl.float32)
    rs = tl.load(RScale + h * RS0 + rd * RS1).to(tl.float32)
    rv = rv * rs
    rnorm = tl.sqrt(tl.sum(rv * rv, axis=0))
    ry = (rv * tl.minimum(REL_CLIP / (rnorm + EPS), 1.0)).to(tl.bfloat16)
    if USE_TAU:
        ry = (ry.to(tl.float32) * tau).to(tl.bfloat16)
    tl.store(OutR + (t * HEADS + h) * REL_RANK + rd, ry)

    sv = tl.load(Proj0 + row_base + S_OFF + h).to(tl.float32)
    tl.store(OutS + t * HEADS + h, sv)


@triton.jit
def _local_kv_sconv_clip_norm_verify(
    XK, XV, WK, WV, HK, HV,
    Requests, Positions, QueryStarts, Slots,
    OutK, OutV, PrevK, PrevV,
    TOKENS: tl.constexpr, SEQS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr,
    XKS: tl.constexpr, XVS: tl.constexpr,
    HKS0: tl.constexpr, HKS1: tl.constexpr, HVS0: tl.constexpr, HVS1: tl.constexpr,
    SCALE: tl.constexpr, QK_CLIP: tl.constexpr, CLIP_EPS: tl.constexpr, NORM_EPS: tl.constexpr,
):
    """Fused local static width-4 K/V conv (verify, commit=False) + K L2-clip + V RMSNorm (gain=1)."""
    row = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, DIM)
    ch = h * DIM + d
    channels = KV_HEADS * DIM

    if row < SEQS:
        slot = tl.load(Slots + row).to(tl.int64)
        valid_slot = slot >= 0
        for lag in tl.static_range(3):
            vk = tl.load(HK + slot * HKS0 + lag * HKS1 + ch, mask=valid_slot, other=0.0)
            vv = tl.load(HV + slot * HVS0 + lag * HVS1 + ch, mask=valid_slot, other=0.0)
            tl.store(PrevK + (row * 3 + lag) * channels + ch, vk)
            tl.store(PrevV + (row * 3 + lag) * channels + ch, vv)

    if row < TOKENS:
        req = tl.load(Requests + row).to(tl.int32)
        pos = tl.load(Positions + row)
        live = (pos >= 0) & (req >= 0) & (req < SEQS)
        begin = tl.load(QueryStarts + req, live, other=0)
        slot = tl.load(Slots + req, live, other=-1).to(tl.int64)
        live = live & (slot >= 0)
        r64 = row.to(tl.int64)

        cur_k = tl.load(XK + r64 * XKS + ch, live, other=0.0).to(tl.float32)
        cur_v = tl.load(XV + r64 * XVS + ch, live, other=0.0).to(tl.float32)
        tot_k = tl.zeros((DIM,), dtype=tl.float32)
        tot_v = tl.zeros((DIM,), dtype=tl.float32)
        for tap in tl.static_range(4):
            lag = 3 - tap
            rel = row - begin - lag
            from_b = rel >= 0
            valid = live & (pos - lag >= 0)
            vk_b = tl.load(XK + (r64 - lag) * XKS + ch, valid & from_b, other=0.0).to(tl.float32)
            vk_h = tl.load(HK + slot * HKS0 + (3 + rel) * HKS1 + ch, valid & ~from_b, other=0.0).to(tl.float32)
            wk = tl.load(WK + ch * 4 + tap).to(tl.float32)
            pk = tl.where(from_b, vk_b, vk_h) * wk
            tot_k = pk if tap == 0 else tot_k + pk

            vv_b = tl.load(XV + (r64 - lag) * XVS + ch, valid & from_b, other=0.0).to(tl.float32)
            vv_h = tl.load(HV + slot * HVS0 + (3 + rel) * HVS1 + ch, valid & ~from_b, other=0.0).to(tl.float32)
            wv = tl.load(WV + ch * 4 + tap).to(tl.float32)
            pv = tl.where(from_b, vv_b, vv_h) * wv
            tot_v = pv if tap == 0 else tot_v + pv

        yk = tl.where(live, (tot_k + cur_k) * SCALE, 0.0).to(tl.bfloat16).to(tl.float32)
        knorm = tl.sqrt(tl.sum(yk * yk, axis=0))
        yk_clip = (yk * tl.minimum(QK_CLIP / (knorm + CLIP_EPS), 1.0)).to(tl.bfloat16)
        tl.store(OutK + r64 * channels + ch, yk_clip)

        yv = tl.where(live, (tot_v + cur_v) * SCALE, 0.0).to(tl.bfloat16).to(tl.float32)
        vinv = tl.rsqrt(tl.sum(yv * yv, axis=0) / DIM + NORM_EPS)
        tl.store(OutV + r64 * channels + ch, (yv * vinv).to(tl.bfloat16))


@triton.jit
def _key_l2_clip_kernel(
    KeyIn, OutK,
    KV_HEADS: tl.constexpr, DIM: tl.constexpr,
    QK_CLIP: tl.constexpr, EPS: tl.constexpr,
):
    """Fused unscaled K L2-clip in FP32 with BF16 output."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, DIM)
    off = (t * KV_HEADS + h) * DIM + d
    kv = tl.load(KeyIn + off).to(tl.float32)
    knorm = tl.sqrt(tl.sum(kv * kv, axis=0))
    ky = (kv * tl.minimum(QK_CLIP / (knorm + EPS), 1.0)).to(tl.bfloat16)
    tl.store(OutK + off, ky)


@triton.jit
def _stage_kv_kernel(
    KeyRings, ValRings, KeyVals, ValVals,
    StateRows, Starts, Lengths, QueryStartLoc,
    OutKey, OutVal, OutLengths,
    RING_LEN: tl.constexpr, RING_ROW_STRIDE: tl.constexpr, WINDOW: tl.constexpr, CAPACITY: tl.constexpr,
    ROW_ELEMS: tl.constexpr, MAX_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Fused K/V sliding-window staging: copies raw FP8 ring bytes directly without BF16 round-trip."""
    b = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    start = tl.load(Starts + b).to(tl.int64)
    length = tl.load(Lengths + b).to(tl.int64)
    first = tl.maximum(start - WINDOW + 1, 0)
    if j == 0:
        out_len = tl.where(length > 0, start - first + length, 0).to(tl.int32)
        tl.store(OutLengths + b, out_len)

    pos = first + j
    out_offset = (b * CAPACITY + j) * ROW_ELEMS
    cols = tl.arange(0, BLOCK_E)
    mask = cols < ROW_ELEMS

    if length <= 0 or pos >= start + length:
        z = tl.zeros((BLOCK_E,), dtype=tl.float8e4nv)
        tl.store(OutKey + out_offset + cols, z, mask=mask)
        tl.store(OutVal + out_offset + cols, z, mask=mask)
    elif pos < start:
        srow = tl.load(StateRows + b).to(tl.int64)
        slot = pos % RING_LEN
        ring_offset = srow * RING_ROW_STRIDE + slot * ROW_ELEMS
        k = tl.load(KeyRings + ring_offset + cols, mask=mask)
        v = tl.load(ValRings + ring_offset + cols, mask=mask)
        tl.store(OutKey + out_offset + cols, k, mask=mask)
        tl.store(OutVal + out_offset + cols, v, mask=mask)
    else:
        qstart = tl.load(QueryStartLoc + b).to(tl.int64)
        idx = tl.minimum(tl.maximum(qstart + pos - start, 0), MAX_TOKENS - 1)
        val_offset = idx * ROW_ELEMS
        k_bf = tl.load(KeyVals + val_offset + cols, mask=mask, other=0.0).to(tl.float32)
        v_bf = tl.load(ValVals + val_offset + cols, mask=mask, other=0.0).to(tl.float32)
        k_fp8 = tl.minimum(tl.maximum(k_bf, -448.0), 448.0).to(tl.float8e4nv)
        v_fp8 = tl.minimum(tl.maximum(v_bf, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(OutKey + out_offset + cols, k_fp8, mask=mask)
        tl.store(OutVal + out_offset + cols, v_fp8, mask=mask)


@triton.jit
def _retain_kv_kernel(
    KeyRings, ValRings, KeyVals, ValVals,
    StateRows, Starts, Counts, QueryStartLoc,
    RING_LEN: tl.constexpr, RING_ROW_STRIDE: tl.constexpr, ROW_ELEMS: tl.constexpr, MAX_TOKENS: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Fused K/V sliding-window ring commit: writes only the newly accepted tail tokens in place."""
    b = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    count = tl.load(Counts + b).to(tl.int64)
    offset = tl.maximum(count - RING_LEN, 0)
    k_idx = offset + j
    if k_idx >= count:
        return
    start = tl.load(Starts + b).to(tl.int64)
    srow = tl.load(StateRows + b).to(tl.int64)
    qstart = tl.load(QueryStartLoc + b).to(tl.int64)
    pos = start + k_idx
    slot = pos % RING_LEN
    tok_idx = tl.minimum(tl.maximum(qstart + k_idx, 0), MAX_TOKENS - 1)

    cols = tl.arange(0, BLOCK_E)
    mask = cols < ROW_ELEMS
    k_bf = tl.load(KeyVals + tok_idx * ROW_ELEMS + cols, mask=mask, other=0.0).to(tl.float32)
    v_bf = tl.load(ValVals + tok_idx * ROW_ELEMS + cols, mask=mask, other=0.0).to(tl.float32)
    k_fp8 = tl.minimum(tl.maximum(k_bf, -448.0), 448.0).to(tl.float8e4nv)
    v_fp8 = tl.minimum(tl.maximum(v_bf, -448.0), 448.0).to(tl.float8e4nv)
    ring_offset = srow * RING_ROW_STRIDE + slot * ROW_ELEMS
    tl.store(KeyRings + ring_offset + cols, k_fp8, mask=mask)
    tl.store(ValRings + ring_offset + cols, v_fp8, mask=mask)


def _page_slots(m):
    page = m.token_page_table.gather(1, (m.positions.clamp(min=0) // PAGE_TOKENS)[:, None]).squeeze(1)
    return torch.where((m.positions >= 0) & (page >= 0), page.long() * PAGE_TOKENS + m.positions % PAGE_TOKENS, -1)
