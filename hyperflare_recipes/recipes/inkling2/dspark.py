# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling2 noncausal DSpark blocks and accepted target-feature context storage."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.recurrent_proposal import PreparedRecurrentProposalHead
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.speculation import SpeculativeRngState
from ignition.components.state import gather_rows, save_hidden
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from ignition.preparation.triton import launch_triton, prepare_triton

from .dspark_state import context_slots, mix_features, rotary, stage_paged_tail, stage_window


def _launch_compiled(owner, attr, kernel, args, grid, **options):
    # Compiled forwards trace the kernel, never the process-local Triton handle.
    compiled = None if torch.compiler.is_compiling() or get_proxy_mode() is not None else getattr(owner, attr)
    launch_triton(kernel, compiled, args, grid, **options)


@triton.jit
def _mix_features_kernel(
    Feat, Alpha, Weight, Out,
    FS0, FS1,
    N_TAPS: tl.constexpr, HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    m = c < HIDDEN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(N_TAPS):
        a = tl.load(Alpha + i).to(tl.float32)
        v = tl.load(Feat + row * FS0 + i * FS1 + c, mask=m, other=0.0).to(tl.float32)
        acc = acc + v * a
    inv = tl.rsqrt(tl.sum(acc * acc, axis=0) / HIDDEN + EPS)
    w = tl.load(Weight + c, mask=m, other=0.0).to(tl.float32)
    tl.store(Out + row * HIDDEN + c, (acc * inv * w).to(tl.bfloat16), mask=m)


@triton.jit
def _rotary_kernel(
    Val, Pos, Inv, Out,
    HEADS: tl.constexpr, HALF: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, HALF)
    pos = tl.maximum(tl.load(Pos + t).to(tl.int64), 0).to(tl.float32)
    angle = pos * tl.load(Inv + d)
    cos = tl.extra.cuda.libdevice.cos(angle)
    sin = tl.extra.cuda.libdevice.sin(angle)
    base = (t * HEADS + h) * (2 * HALF)
    left = tl.load(Val + base + d).to(tl.float32)
    right = tl.load(Val + base + HALF + d).to(tl.float32)
    tl.store(Out + base + d, (left * cos - right * sin).to(tl.bfloat16))
    tl.store(Out + base + HALF + d, (right * cos + left * sin).to(tl.bfloat16))


@triton.jit
def _dspark_qkv_norm_rotary_kernel(
    QKV, QNormW, KNormW, Pos, Inv, OutQ, OutK, OutV,
    Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr, HALF: tl.constexpr, EPS: tl.constexpr,
):
    """Single-launch DSpark Q/K RMSNorm, RoPE, and contiguous V unpack from fused QKV output."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    total_stride = (Q_HEADS + 2 * KV_HEADS) * DIM
    row_base = t * total_stride
    dh = tl.arange(0, HALF)

    if h < Q_HEADS:
        qbase = row_base + h * DIM
        left = tl.load(QKV + qbase + dh).to(tl.float32)
        right = tl.load(QKV + qbase + HALF + dh).to(tl.float32)
        inv_rms = tl.rsqrt((tl.sum(left * left, 0) + tl.sum(right * right, 0)) / DIM + EPS)
        wl = tl.load(QNormW + dh).to(tl.float32)
        wr = tl.load(QNormW + HALF + dh).to(tl.float32)
        nl = (left * inv_rms * wl).to(tl.bfloat16).to(tl.float32)
        nr = (right * inv_rms * wr).to(tl.bfloat16).to(tl.float32)
        pos = tl.maximum(tl.load(Pos + t).to(tl.int64), 0).to(tl.float32)
        angle = pos * tl.load(Inv + dh)
        cos = tl.extra.cuda.libdevice.cos(angle)
        sin = tl.extra.cuda.libdevice.sin(angle)
        ob = (t * Q_HEADS + h) * DIM
        tl.store(OutQ + ob + dh, (nl * cos - nr * sin).to(tl.bfloat16))
        tl.store(OutQ + ob + HALF + dh, (nr * cos + nl * sin).to(tl.bfloat16))
    elif h < Q_HEADS + KV_HEADS:
        kh = h - Q_HEADS
        kbase = row_base + (Q_HEADS + kh) * DIM
        left = tl.load(QKV + kbase + dh).to(tl.float32)
        right = tl.load(QKV + kbase + HALF + dh).to(tl.float32)
        inv_rms = tl.rsqrt((tl.sum(left * left, 0) + tl.sum(right * right, 0)) / DIM + EPS)
        wl = tl.load(KNormW + dh).to(tl.float32)
        wr = tl.load(KNormW + HALF + dh).to(tl.float32)
        nl = (left * inv_rms * wl).to(tl.bfloat16).to(tl.float32)
        nr = (right * inv_rms * wr).to(tl.bfloat16).to(tl.float32)
        pos = tl.maximum(tl.load(Pos + t).to(tl.int64), 0).to(tl.float32)
        angle = pos * tl.load(Inv + dh)
        cos = tl.extra.cuda.libdevice.cos(angle)
        sin = tl.extra.cuda.libdevice.sin(angle)
        ob = (t * KV_HEADS + kh) * DIM
        tl.store(OutK + ob + dh, (nl * cos - nr * sin).to(tl.bfloat16))
        tl.store(OutK + ob + HALF + dh, (nr * cos + nl * sin).to(tl.bfloat16))
    else:
        vh = h - Q_HEADS - KV_HEADS
        vbase = row_base + (Q_HEADS + KV_HEADS + vh) * DIM
        ob = (t * KV_HEADS + vh) * DIM
        tl.store(OutV + ob + dh, tl.load(QKV + vbase + dh))
        tl.store(OutV + ob + HALF + dh, tl.load(QKV + vbase + HALF + dh))


@triton.jit
def _stage_window_kv_kernel(
    KeyHist, ValHist, KeyVals, ValVals,
    StateRows, Starts, Lengths, QueryStartLoc,
    OutKey, OutVal,
    WINDOW: tl.constexpr, HIST_ROW_STRIDE: tl.constexpr, CAPACITY: tl.constexpr,
    ROW_ELEMS: tl.constexpr, MAX_TOKENS: tl.constexpr, BLOCK_E: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    start = tl.load(Starts + b).to(tl.int64)
    length = tl.load(Lengths + b).to(tl.int64)
    prefix = tl.minimum(start, WINDOW)
    out_off = (b * CAPACITY + j) * ROW_ELEMS
    cols = tl.arange(0, BLOCK_E)
    mask = cols < ROW_ELEMS
    if length <= 0 or j >= prefix + length:
        z = tl.zeros((BLOCK_E,), dtype=tl.bfloat16)
        tl.store(OutKey + out_off + cols, z, mask=mask)
        tl.store(OutVal + out_off + cols, z, mask=mask)
    elif j < prefix:
        srow = tl.load(StateRows + b).to(tl.int64)
        valid_row = (srow >= 0) & mask
        slot = (start - prefix + j) % WINDOW
        hoff = srow * HIST_ROW_STRIDE + slot * ROW_ELEMS
        tl.store(OutKey + out_off + cols, tl.load(KeyHist + hoff + cols, mask=valid_row, other=0.0), mask=mask)
        tl.store(OutVal + out_off + cols, tl.load(ValHist + hoff + cols, mask=valid_row, other=0.0), mask=mask)
    else:
        qstart = tl.load(QueryStartLoc + b).to(tl.int64)
        idx = tl.minimum(tl.maximum(qstart + j - prefix, 0), MAX_TOKENS - 1)
        voff = idx * ROW_ELEMS
        tl.store(OutKey + out_off + cols, tl.load(KeyVals + voff + cols, mask=mask), mask=mask)
        tl.store(OutVal + out_off + cols, tl.load(ValVals + voff + cols, mask=mask), mask=mask)


@triton.jit
def _stage_paged_tail_kv_kernel(
    KeyCache, ValCache, KeyVals, ValVals,
    PageTable, Starts, Lengths, QueryStartLoc,
    OutKey, OutVal,
    PAGE_TOKENS: tl.constexpr, TABLE_WIDTH: tl.constexpr, CAPACITY: tl.constexpr,
    ROW_ELEMS: tl.constexpr, MAX_TOKENS: tl.constexpr, BLOCK_E: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    start = tl.load(Starts + b).to(tl.int64)
    length = tl.load(Lengths + b).to(tl.int64)
    prefix = start % PAGE_TOKENS
    out_off = (b * CAPACITY + j) * ROW_ELEMS
    cols = tl.arange(0, BLOCK_E)
    mask = cols < ROW_ELEMS
    if length <= 0 or j >= prefix + length:
        z = tl.zeros((BLOCK_E,), dtype=tl.bfloat16)
        tl.store(OutKey + out_off + cols, z, mask=mask)
        tl.store(OutVal + out_off + cols, z, mask=mask)
    elif j < prefix:
        col_idx = tl.minimum(start // PAGE_TOKENS, TABLE_WIDTH - 1)
        page = tl.maximum(tl.load(PageTable + b * TABLE_WIDTH + col_idx).to(tl.int64), 0)
        poff = (page * PAGE_TOKENS + (j % PAGE_TOKENS)) * ROW_ELEMS
        tl.store(OutKey + out_off + cols, tl.load(KeyCache + poff + cols, mask=mask), mask=mask)
        tl.store(OutVal + out_off + cols, tl.load(ValCache + poff + cols, mask=mask), mask=mask)
    else:
        qstart = tl.load(QueryStartLoc + b).to(tl.int64)
        idx = tl.minimum(tl.maximum(qstart + j - prefix, 0), MAX_TOKENS - 1)
        voff = idx * ROW_ELEMS
        tl.store(OutKey + out_off + cols, tl.load(KeyVals + voff + cols, mask=mask), mask=mask)
        tl.store(OutVal + out_off + cols, tl.load(ValVals + voff + cols, mask=mask), mask=mask)


@triton.jit
def _draft_add_fp32_bf16_kernel(A, B, OutFP32, OutBF16, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    s = tl.load(A + offs, mask=m, other=0.0).to(tl.float32) + tl.load(B + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(OutFP32 + offs, s, mask=m)
    tl.store(OutBF16 + offs, s.to(tl.bfloat16), mask=m)


@triton.jit
def _draft_add_fp32_only_kernel(A, B, OutFP32, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    s = tl.load(A + offs, mask=m, other=0.0).to(tl.float32) + tl.load(B + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(OutFP32 + offs, s, mask=m)


def inverse_frequencies(draft, device):
    return persistent_copy(1. / (draft.theta ** (torch.arange(0, draft.head_dim, 2,
        dtype=torch.float32, device=device) / draft.head_dim)))


def norm(source, weight, output, *, eps, session, name):
    return PreparedRMSNorm(source, weight, output, eps=eps, session=session, name=name).functional()


class PreparedContext:
    """Overwrite accepted proposal positions with context projected from target taps."""

    def __init__(self, weights, auxiliary, metadata, pool, *, session, name, workspace=None, **kwargs):
        d, draft = weights.config.draft, weights.draft
        self.pool, self.alpha, self.window = pool, draft.alpha, d.window
        self.eps = d.text["rms_norm_eps"]
        self.recurrent_norm = draft.recurrent.context_norm
        self.inverse = inverse_frequencies(d, auxiliary.device)
        tokens, hidden = auxiliary.shape[0], weights.config.text["hidden_size"]
        kv_heads = d.kv_heads // weights.shard.world_size
        self.key_shape = (tokens, kv_heads, d.head_dim)
        source = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=auxiliary.device)
        kv = torch.empty((tokens, 2 * kv_heads * d.head_dim), dtype=torch.bfloat16, device=auxiliary.device)
        key = torch.empty(self.key_shape, dtype=torch.bfloat16, device=auxiliary.device)
        slots = torch.full((tokens,), -1, dtype=torch.int64, device=auxiliary.device)
        self.stages = []
        for index, layer in enumerate(draft.layers):
            projection = UnquantizedProjection(source, layer.context_kv, kv,
                session=session, name=f"{name}.{index}.kv").functional(session=session)
            key_norm = norm(key.flatten(0, 1), layer.context_key_norm, key.flatten(0, 1),
                eps=self.eps, session=session, name=f"{name}.{index}.key_norm")
            local = index in d.local_layers
            caches = ((pool.reserved_region(f"draft{index}.key"), pool.reserved_region(f"draft{index}.value"))
                      if local else (pool.key(index, draft=True), pool.value(index, draft=True)))
            writer = PreparedPagedKVWriter(key, key, *caches, slots,
                session=session, name=f"{name}.{index}.write").functional()
            self.stages.append((projection, key_norm, layer.context_norm, writer, local))
        self.tokens, self.hidden, self.n_taps = tokens, hidden, auxiliary.shape[1]
        self._use_fused_context = auxiliary.device.type == "cuda" and (d.head_dim & (d.head_dim - 1)) == 0
        self._mix_compiled = self._mix_tail_compiled = self._rotary_compiled = None
        if self._use_fused_context:
            rows = metadata.lengths.numel()
            block = triton.next_power_of_2(hidden)
            self._mix_opts = dict(N_TAPS=self.n_taps, HIDDEN=hidden, EPS=float(self.eps), BLOCK=block, num_warps=8, enable_fp_fusion=False)
            self._mix_grid = (tokens, 1, 1)
            self._mix_compiled = prepare_triton(
                _mix_features_kernel,
                (auxiliary, draft.alpha[0], self.recurrent_norm, source, auxiliary.stride(0), auxiliary.stride(1)),
                self._mix_grid, **self._mix_opts,
            ).compiled
            tail_aux = torch.empty((rows, self.n_taps, hidden), dtype=torch.bfloat16, device=auxiliary.device)
            tail_out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=auxiliary.device)
            self._mix_tail_grid = (rows, 1, 1)
            self._mix_tail_compiled = prepare_triton(
                _mix_features_kernel,
                (tail_aux, draft.alpha[-1], self.recurrent_norm, tail_out, tail_aux.stride(0), tail_aux.stride(1)),
                self._mix_tail_grid, **self._mix_opts,
            ).compiled
            self._rotary_grid = (tokens, kv_heads, 1)
            self._rotary_opts = dict(HEADS=kv_heads, HALF=d.head_dim // 2, num_warps=2, enable_fp_fusion=False)
            self._rotary_compiled = prepare_triton(
                _rotary_kernel, (key, metadata.positions, self.inverse, torch.empty_like(key)),
                self._rotary_grid, **self._rotary_opts,
            ).compiled

    def functional(self):
        return self

    def __getstate__(self):
        # Compiled forwards trace Triton kernels via wrap_triton, never process-local CompiledKernel handles.
        return {k: v for k, v in self.__dict__.items() if not k.endswith("_compiled")}

    def __call__(self, auxiliary, counts, metadata):
        m = metadata
        full_slots = context_slots(m, counts)
        local_slots = context_slots(m, counts, window=self.window)
        for index, (projection, key_norm, context_norm, writer, local) in enumerate(self.stages):
            if self._use_fused_context:
                context = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=auxiliary.device)
                _launch_compiled(
                    self, "_mix_compiled", _mix_features_kernel,
                    (auxiliary, self.alpha[index], context_norm, context, auxiliary.stride(0), auxiliary.stride(1)),
                    self._mix_grid, **self._mix_opts,
                )
            else:
                context = mix_features(auxiliary, self.alpha[index], context_norm, self.eps)
            key, value = projection(context).chunk(2, -1)
            key = key_norm(key.contiguous().view(-1, self.key_shape[-1])).view(self.key_shape)
            if self._use_fused_context:
                key_rot = torch.empty_like(key)
                _launch_compiled(
                    self, "_rotary_compiled", _rotary_kernel,
                    (key, m.positions, self.inverse, key_rot),
                    self._rotary_grid, **self._rotary_opts,
                )
            else:
                key_rot = rotary(key, m.positions, self.inverse)
            writer(key_rot, value.contiguous().view(self.key_shape),
                local_slots if local else full_slots)
        indices = (m.query_start_loc[:-1].long() + counts.long() - 1).clamp(0, auxiliary.shape[0] - 1)
        tail_aux = auxiliary[indices]
        if self._use_fused_context:
            context = torch.empty((indices.numel(), self.hidden), dtype=torch.bfloat16, device=auxiliary.device)
            _launch_compiled(
                self, "_mix_tail_compiled", _mix_features_kernel,
                (tail_aux, self.alpha[-1], self.recurrent_norm, context, tail_aux.stride(0), tail_aux.stride(1)),
                self._mix_tail_grid, **self._mix_opts,
            )
        else:
            context = mix_features(tail_aux, self.alpha[-1], self.recurrent_norm, self.eps)
        save_hidden(context, self.pool.reserved_region("draft.rnn_context"), m.state_rows, counts > 0)

    def scratch_tensors(self):
        return ()


@dataclass(frozen=True)
class DraftScratch:
    hidden: torch.Tensor
    accumulator: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    attended: torch.Tensor
    partial: torch.Tensor
    mlp: MLPScratch
    local_logits: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens, block, device):
        d, hidden = config.draft, config.text["hidden_size"]
        q, kv = d.heads // shard.world_size, d.kv_heads // shard.world_size
        start, end = shard.padded_partition(config.vocabulary, alignment=64)
        def empty(*shape, dtype=torch.bfloat16):
            return torch.empty(shape, dtype=dtype, device=device)
        return cls(empty(tokens, hidden), empty(tokens, hidden, dtype=torch.float32),
            empty(tokens, (q + 2 * kv) * d.head_dim), empty(tokens, q, d.head_dim),
            empty(tokens, kv, d.head_dim), empty(tokens, q, d.head_dim), empty(tokens, hidden),
            MLPScratch.allocate(tokens, hidden, d.text["intermediate_size"] // shard.world_size, device),
            empty(tokens, end - start))

    def rows(self, tokens, samples):
        if samples != tokens:
            raise ValueError("Inkling2 DSpark projects every block position")
        return type(self)(*(self.mlp.rows(tokens) if field == "mlp" else getattr(self, field)[:tokens]
                           for field in self.__dataclass_fields__))


class DraftAttention:
    def __init__(self, index, weights, config, scratch, metadata, pool, *, shard, runtime, coordinator,
                 session, name, workspace):
        d = config.draft
        self.query_shape, self.key_shape = tuple(scratch.query.shape), tuple(scratch.key.shape)
        self.window, self.local = d.window, index in d.local_layers
        self.inverse = inverse_frequencies(d, scratch.hidden.device)
        self.qkv = UnquantizedProjection(scratch.hidden, weights.qkv, scratch.qkv,
            session=session, name=name + ".qkv").functional(session=session)
        self.query_norm = norm(scratch.query.flatten(0, 1), weights.query_norm, scratch.query.flatten(0, 1),
            eps=d.text["rms_norm_eps"], session=session, name=name + ".q_norm")
        self.key_norm = norm(scratch.key.flatten(0, 1), weights.key_norm, scratch.key.flatten(0, 1),
            eps=d.text["rms_norm_eps"], session=session, name=name + ".k_norm")
        self.pages_per_row = (d.window + d.block_size + 127) // 128
        rows = metadata.lengths.numel()
        if self.local:
            self.key_cache, self.value_cache = (pool.reserved_region(f"draft{index}.{role}") for role in ("key", "value"))
            self.pages = persistent_copy(torch.arange(rows * self.pages_per_row, device=scratch.hidden.device,
                dtype=torch.int32).view(rows, self.pages_per_row))
            shape = (rows * self.pages_per_row, 128, *self.key_shape[1:])
            key, value = (torch.empty(shape, dtype=torch.bfloat16, device=scratch.hidden.device) for _ in range(2))
            tail = {}
        else:
            self.key_cache, self.value_cache = pool.key(index, draft=True), pool.value(index, draft=True)
            self.pages = None
            key, value = self.key_cache, self.value_cache
            self.tail_pages = (key.shape[1] - 1 + d.block_size + key.shape[1] - 1) // key.shape[1]
            shape = (rows * self.tail_pages, key.shape[1], *self.key_shape[1:])
            tail = {role: torch.empty(shape, dtype=key.dtype, device=key.device)
                    for role in ("tail_key", "tail_value")}
        self.attention = PreparedPagedAttention(scratch.query, key, value,
            self.pages if self.local else metadata.page_table, metadata.lengths, metadata.query_start_loc,
            scratch.attended, mode="verify", width=d.block_size, window=-1, causal=False,
            session=session, workspace=workspace, name=name + ".attention", caller_owned_placeholders=True,
            **tail).functional(
                session=session, k_cache=None, v_cache=None, cache_seqlens=None, cu_seqlens_q=None,
                **({} if self.local else {"page_table": None, "tail_key": None, "tail_value": None}))
        heads = scratch.attended.flatten(1)
        self.output = UnquantizedProjection(heads, weights.output, scratch.partial,
            session=session, name=name + ".output").functional(session=session)
        self.reduce = PreparedAllReduce(scratch.partial, scratch.hidden, runtime=runtime, coordinator=coordinator,
            session=session, name=name + ".reduce").functional(session=session)
        self._qkv_nr_compiled = self._stage_compiled = None
        self._query_norm_w, self._key_norm_w = weights.query_norm, weights.key_norm
        device = scratch.hidden.device
        tokens, q_heads, head_dim = self.query_shape
        kv_heads = self.key_shape[1]
        self._use_fused_attn = device.type == "cuda" and (head_dim & (head_dim - 1)) == 0
        if self._use_fused_attn:
            self._qkv_nr_grid = (tokens, q_heads + 2 * kv_heads, 1)
            self._qkv_nr_opts = dict(
                Q_HEADS=q_heads, KV_HEADS=kv_heads, DIM=head_dim, HALF=head_dim // 2,
                EPS=float(d.text["rms_norm_eps"]), num_warps=2, enable_fp_fusion=False,
            )
            self._qkv_nr_compiled = prepare_triton(
                _dspark_qkv_norm_rotary_kernel,
                (scratch.qkv, weights.query_norm, weights.key_norm, metadata.positions, self.inverse,
                 torch.empty_like(scratch.query), torch.empty_like(scratch.key), torch.empty_like(scratch.key)),
                self._qkv_nr_grid, **self._qkv_nr_opts,
            ).compiled
            val_in_ex = torch.empty_like(scratch.key)
            row_elems = kv_heads * head_dim
            block_e = triton.next_power_of_2(row_elems)
            if self.local:
                cap = self.pages_per_row * 128
                self._stage_shape = (rows * self.pages_per_row, 128, *self.key_shape[1:])
                self._stage_grid = (rows, cap, 1)
                self._stage_opts = dict(
                    WINDOW=self.window, HIST_ROW_STRIDE=self.key_cache.stride(0), CAPACITY=cap,
                    ROW_ELEMS=row_elems, MAX_TOKENS=tokens, BLOCK_E=block_e, num_warps=4,
                )
                self._stage_compiled = prepare_triton(
                    _stage_window_kv_kernel,
                    (self.key_cache, self.value_cache, scratch.key, val_in_ex,
                     metadata.state_rows, metadata.starts, metadata.lengths, metadata.query_start_loc,
                     key, value),
                    self._stage_grid, **self._stage_opts,
                ).compiled
            else:
                page_tokens = self.key_cache.shape[1]
                cap = self.tail_pages * page_tokens
                self._stage_shape = (rows * self.tail_pages, page_tokens, *self.key_shape[1:])
                self._stage_grid = (rows, cap, 1)
                self._stage_opts = dict(
                    PAGE_TOKENS=page_tokens, TABLE_WIDTH=metadata.page_table.shape[1], CAPACITY=cap,
                    ROW_ELEMS=row_elems, MAX_TOKENS=tokens, BLOCK_E=block_e, num_warps=4,
                )
                self._stage_compiled = prepare_triton(
                    _stage_paged_tail_kv_kernel,
                    (self.key_cache, self.value_cache, scratch.key, val_in_ex,
                     metadata.page_table, metadata.starts, metadata.lengths, metadata.query_start_loc,
                     tail["tail_key"], tail["tail_value"]),
                    self._stage_grid, **self._stage_opts,
                ).compiled

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.endswith("_compiled")}

    def __call__(self, hidden, metadata):
        m = metadata
        qkv_out = self.qkv(hidden)
        if self._use_fused_attn:
            q = torch.empty(self.query_shape, dtype=torch.bfloat16, device=qkv_out.device)
            k = torch.empty(self.key_shape, dtype=torch.bfloat16, device=qkv_out.device)
            v = torch.empty(self.key_shape, dtype=torch.bfloat16, device=qkv_out.device)
            _launch_compiled(
                self, "_qkv_nr_compiled", _dspark_qkv_norm_rotary_kernel,
                (qkv_out, self._query_norm_w, self._key_norm_w, m.positions, self.inverse, q, k, v),
                self._qkv_nr_grid, **self._qkv_nr_opts,
            )
        else:
            q_width = self.query_shape[1] * self.query_shape[2]
            kv_width = self.key_shape[1] * self.key_shape[2]
            q, k, v = qkv_out.split((q_width, kv_width, kv_width), -1)
            q = self.query_norm(q.contiguous().view(-1, self.query_shape[-1])).view(self.query_shape)
            k = self.key_norm(k.contiguous().view(-1, self.key_shape[-1])).view(self.key_shape)
            q, k = rotary(q, m.positions, self.inverse), rotary(k, m.positions, self.inverse)
            v = v.contiguous().view(self.key_shape)
        if self.local:
            if self._use_fused_attn:
                key = torch.empty(self._stage_shape, dtype=torch.bfloat16, device=k.device)
                value = torch.empty(self._stage_shape, dtype=torch.bfloat16, device=k.device)
                _launch_compiled(
                    self, "_stage_compiled", _stage_window_kv_kernel,
                    (self.key_cache, self.value_cache, k, v,
                     m.state_rows, m.starts, m.lengths, m.query_start_loc, key, value),
                    self._stage_grid, **self._stage_opts,
                )
            else:
                key = stage_window(self.key_cache, k, m, self.pages_per_row)
                value = stage_window(self.value_cache, v, m, self.pages_per_row)
            lengths = torch.where(m.lengths > 0, m.starts.clamp(max=self.window).int() + m.lengths, 0)
            tail = {}
        else:
            key, value = self.key_cache, self.value_cache
            if self._use_fused_attn:
                tk = torch.empty(self._stage_shape, dtype=key.dtype, device=key.device)
                tv = torch.empty(self._stage_shape, dtype=value.dtype, device=value.device)
                _launch_compiled(
                    self, "_stage_compiled", _stage_paged_tail_kv_kernel,
                    (key, value, k, v, m.page_table, m.starts, m.lengths, m.query_start_loc, tk, tv),
                    self._stage_grid, **self._stage_opts,
                )
                tail = dict(tail_key=tk, tail_value=tv)
            else:
                tail = dict(tail_key=stage_paged_tail(key, k, m, self.tail_pages),
                            tail_value=stage_paged_tail(value, v, m, self.tail_pages))
            lengths = torch.where(m.lengths > 0, m.starts.int() + m.lengths, 0)
        attended = self.attention(q, k_cache=key, v_cache=value, cache_seqlens=lengths,
            cu_seqlens_q=m.query_start_loc, **tail, **({} if self.local else {"page_table": m.page_table}))
        return self.reduce(self.output(attended.flatten(1)))


class DraftLayer:
    def __init__(self, index, weights, owner, scratch, metadata, pool, *, session, name, workspace, runtime, coordinator, add_compiled=None, add_grid=None, add_opts=None):
        eps = owner.config.draft.text["rms_norm_eps"]
        source = scratch.hidden if index == 0 else scratch.accumulator
        self.input_norm = norm(source, weights.input_norm, scratch.hidden, eps=eps, session=session, name=name + ".input_norm")
        self.post_norm = norm(scratch.accumulator, weights.post_attention_norm, scratch.hidden,
            eps=eps, session=session, name=name + ".post_norm")
        self.attention = DraftAttention(index, weights, owner.config, scratch, metadata, pool, shard=owner.shard,
            runtime=runtime, coordinator=coordinator, session=session, name=name + ".attention", workspace=workspace)
        s = scratch.mlp
        self.mlp = PreparedMLP(scratch.hidden, weights.mlp, s.gate_up, s.intermediate, s.output,
            session=session, name=name + ".mlp", workspace=workspace, activation_mode="quantized",
            round_silu=False).functional(session=session)
        self.reduce = PreparedAllReduce(s.output, scratch.hidden, runtime=runtime, coordinator=coordinator,
            session=session, name=name + ".mlp.reduce").functional(session=session)
        self._add_compiled, self._add_grid, self._add_opts = add_compiled, add_grid, add_opts
        self._use_fused_add = add_compiled is not None

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.endswith("_compiled")}

    def __call__(self, hidden, residual, metadata):
        if residual is None:
            residual = hidden
        elif self._use_fused_add:
            summed = torch.empty(hidden.shape, dtype=torch.float32, device=hidden.device)
            res_bf = torch.empty_like(hidden)
            _launch_compiled(self, "_add_compiled", _draft_add_fp32_bf16_kernel, (hidden, residual, summed, res_bf), self._add_grid, **self._add_opts)
            hidden, residual = summed, res_bf
        else:
            hidden = hidden.float() + residual.float()
            residual = hidden.bfloat16()
        attended = self.attention(self.input_norm(hidden), metadata)
        if self._use_fused_add:
            summed = torch.empty(attended.shape, dtype=torch.float32, device=attended.device)
            res_bf = torch.empty_like(attended)
            _launch_compiled(self, "_add_compiled", _draft_add_fp32_bf16_kernel, (attended, residual, summed, res_bf), self._add_grid, **self._add_opts)
            residual = res_bf
        else:
            summed = attended.float() + residual.float()
            residual = summed.bfloat16()
        return self.reduce(self.mlp(self.post_norm(summed))), residual


class PreparedDraft:
    """Predict positions one through seven from a normalized anchor and learned masks."""

    def __init__(self, weights, scratch, metadata, pool, *, runtime, coordinator, session, name, workspace,
                 vocabulary_parallel=True, **kwargs):
        d, device = weights.config.draft, scratch.hidden.device
        self.pool, self.block = pool, d.block_size
        self.recurrent_context = pool.reserved_region("draft.rnn_context")
        self.mask = weights.draft.mask_embedding
        self.local_logit_shape = self.logit_shape = tuple(scratch.local_logits.shape)
        self.local_logit_dtype = self.logit_dtype = torch.bfloat16
        first, _ = weights.shard.padded_partition(weights.config.vocabulary, alignment=64)
        self.vocabulary_start = persistent_copy(torch.tensor([first], dtype=torch.int64, device=device))
        self.embedding_weight = weights.embedding
        ids = metadata.token_ids.clamp(0, weights.embedding.shape[0] - 1)
        self.embedding = PreparedEmbedding(weights.embedding, ids, scratch.hidden, session=session,
            name=name + ".embed").functional(session=session, dynamic_inputs=True)
        self.embed_reduce = PreparedAllReduce(scratch.hidden, scratch.hidden, runtime=runtime,
            coordinator=coordinator, session=session, name=name + ".embed.reduce").functional(session=session)
        self.embed_norm = norm(scratch.hidden, weights.embedding_norm, scratch.hidden,
            eps=d.text["rms_norm_eps"], session=session, name=name + ".embed.norm")
        self._use_fused_add = device.type == "cuda"
        self._add_compiled = self._add_final_compiled = None
        self._add_grid = self._add_opts = None
        if self._use_fused_add:
            n = scratch.hidden.numel()
            block = 256 if scratch.hidden.shape[0] <= 64 else 1024
            self._add_grid = (triton.cdiv(n, block), 1, 1)
            self._add_opts = dict(N=n, BLOCK=block, num_warps=4 if block == 256 else 8, enable_fp_fusion=False)
            self._add_compiled = prepare_triton(
                _draft_add_fp32_bf16_kernel,
                (scratch.hidden, torch.empty_like(scratch.hidden), scratch.accumulator, torch.empty_like(scratch.hidden)),
                self._add_grid, **self._add_opts,
            ).compiled
            self._add_final_compiled = prepare_triton(
                _draft_add_fp32_only_kernel,
                (scratch.hidden, torch.empty_like(scratch.hidden), scratch.accumulator),
                self._add_grid, **self._add_opts,
            ).compiled
        self.layers = [DraftLayer(i, layer, weights, scratch, metadata, pool,
            runtime=runtime, coordinator=coordinator, session=session, name=f"{name}.{i}", workspace=workspace,
            add_compiled=self._add_compiled, add_grid=self._add_grid, add_opts=self._add_opts)
            for i, layer in enumerate(weights.draft.layers)]
        self.norm = norm(scratch.accumulator, weights.draft.norm, scratch.hidden,
            eps=d.text["rms_norm_eps"], session=session, name=name + ".norm")
        draft_head = getattr(weights.draft, "draft_head", None)
        head_weight = draft_head if draft_head is not None else weights.head
        self.head = prepare_projection(scratch.hidden, head_weight, scratch.local_logits,
            session=session, name=name + ".head", workspace=workspace).functional(session=session)
        self.recurrent = PreparedRecurrentProposalHead(weights.draft.recurrent,
            torch.zeros(metadata.lengths.numel(), dtype=torch.int64, device=device),
            session=session, name=name + ".recurrent", workspace=workspace)

    def release_outputs(self):
        return self

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.endswith("_compiled")}

    def __call__(self, metadata):
        ids = metadata.token_ids - self.vocabulary_start
        owned = (ids >= 0) & (ids < self.embedding_weight.shape[0])
        local = self.embedding(token_ids=ids.clamp(0, self.embedding_weight.shape[0] - 1))
        hidden = self.embed_norm(self.embed_reduce(torch.where(owned[:, None], local, 0)))
        positions = torch.arange(hidden.shape[0], device=hidden.device) % self.block
        hidden = torch.where((positions == 0)[:, None], hidden, self.mask)
        residual = None
        for layer in self.layers:
            hidden, residual = layer(hidden, residual, metadata)
        if self._use_fused_add:
            final_sum = torch.empty(hidden.shape, dtype=torch.float32, device=hidden.device)
            _launch_compiled(self, "_add_final_compiled", _draft_add_fp32_only_kernel, (hidden, residual, final_sum), self._add_grid, **self._add_opts)
        else:
            final_sum = hidden.float() + residual.float()
        hidden = self.norm(final_sum)[metadata.sample_indices]
        logits = self.head(hidden)
        context = torch.empty((metadata.state_rows.numel(), self.recurrent_context.shape[1]),
            dtype=self.recurrent_context.dtype, device=hidden.device)
        gather_rows(self.recurrent_context, metadata.state_rows, context)
        return logits, None, {"hidden": hidden, "recurrent_context": context}


@dataclass(frozen=True)
class DraftForwards:
    decoder: object
    context: object
    draft: object
    markov: object = None


class SpeculativePreparation:
    def __init__(self, weights, pool, requests, inputs, scratch, *, decoder, completion, frame, sequence,
                 session, workspace, collectives, draft_tokens=7, page_tokens=128,
                 sampling_runtime=None, logprob_runtime=None):
        if not 0 <= draft_tokens <= 7:
            raise ValueError("Inkling2 DSpark permits zero through seven proposals per eight-position block")
        self.weights, self.pool, self.requests, self.inputs, self.scratch = weights, pool, requests, inputs, scratch
        self.tables, self.page_tokens = None, page_tokens
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.session, self.workspace, self.collectives = session, workspace, collectives
        self.block_size, self.logit_offset = weights.config.draft.block_size, 1
        self.forwards = DraftForwards(decoder, PreparedContext, PreparedDraft)
        self.vocabulary_parallel_sampling, self.markov_runtime = True, None
        self.sampling_runtime, self.logprob_runtime = sampling_runtime, logprob_runtime
        self.rng = SpeculativeRngState.allocate(pool.backing.device, capacity=requests.capacity)
        self.generation, self.offset = (persistent_zeros(requests.generation.shape, requests.generation.dtype,
            requests.generation.device) for _ in range(2))
        self.draft_scratch = DraftScratch.allocate(weights.config, weights.shard,
            requests.capacity * self.block_size, self.block_size, pool.backing.device)

    def release_examples(self):
        self.scratch = self.draft_scratch = None
