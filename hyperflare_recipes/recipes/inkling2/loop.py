# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-materialization cross-pass message routing and fused loop message gates.

At the start of each repeated loop pass, the previous pass supplies two residual
blocks `(s0, s1)`. Normalizing them once yields BF16 `(n0, n1)` and FP32 `n1 - n0`.
For every core layer `l` and stream `s in {attn, k, v, mlp}`, the two-source
attention-residual weight is algebraically:

    p1[t, l, s] = sigmoid(dot(n1[t] - n0[t], q[l, s]))
    msg[t, l, s] = (1 - p1) * n0[t] + p1 * n1[t]

All `4 * core_layers` scalar probabilities compute in one small matrix multiply
and remain `[T, 4 * core_layers]` in memory. No `[T, H]` message tensor is
materialized to DRAM: the fused gate kernels reconstruct `msg` in registers from
`(n0, n1, p1)`.

For decode/verify (`T <= 256`), `forget_gain` uses BF16 `F.linear` followed by a
fused mix+RMSNorm Triton kernel (and a single fused Q/K/V launch on sliding loop
layers). For prefill (`T > 256`), a three-stage zero-intermediate Triton pipeline
fuses RMSNorm + cross-pass message + down-projection directly into `Z [T, R]`
(eliminating `[T, 2H]` `cat_bf16`), fuses `Z @ [ForgetT, GainT]` + `tanh` +
cross-pass mixing + deterministic partial sum-of-squares directly into the BF16
output tensor, and applies RMSNorm scaling in place in L2 (and shares `Hidden`,
`N0`, `N1`, and `NormWeight` across Q/K/V on sliding loop layers).

Controller semantics follow Inkling2MessageController in vLLM PR #69028 at
b3c0ff75424ea9393ce2dbfd2e912bb19f7323f0:
https://github.com/vllm-project/vllm/blob/b3c0ff75424ea9393ce2dbfd2e912bb19f7323f0/vllm/models/inkling2/nvidia/loop.py
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.triton import launch_triton, prepare_triton

STREAMS = ("attn", "k", "v", "mlp")
_PREFILL_FUSE_MIN_TOKENS = 257


@triton.jit
def _prepare_cross_pass_sources(
    S0, S1, N0, N1, Diff,
    HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    """RMS-normalize the two previous-pass residual blocks once; emit BF16 `(n0, n1)` and FP32 `n1 - n0`."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < HIDDEN
    s0 = tl.load(S0 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    n0 = s0 * tl.rsqrt(tl.sum(s0 * s0, 0) / HIDDEN + EPS)
    s1 = tl.load(S1 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    n1 = s1 * tl.rsqrt(tl.sum(s1 * s1, 0) / HIDDEN + EPS)
    tl.store(N0 + row * HIDDEN + cols, n0.to(tl.bfloat16), valid)
    tl.store(N1 + row * HIDDEN + cols, n1.to(tl.bfloat16), valid)
    tl.store(Diff + row * HIDDEN + cols, n1 - n0, valid)


@triton.jit
def _norm_cat_from_cross_pass(
    Hidden, N0, N1, Probs, Out,
    STREAM_IDX: tl.constexpr, NUM_STREAMS: tl.constexpr,
    HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Reconstruct `msg = (1-p1)*n0 + p1*n1` in registers, normalize both inputs, and store BF16 `[2H]`."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < HIDDEN
    h = tl.load(Hidden + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    h_inv = tl.rsqrt(tl.sum(h * h, 0) / HIDDEN + EPS)
    tl.store(Out + row * (2 * HIDDEN) + cols, (h * h_inv).to(tl.bfloat16), valid)

    p1 = tl.load(Probs + row * NUM_STREAMS + STREAM_IDX).to(tl.float32)
    n0 = tl.load(N0 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    n1 = tl.load(N1 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    m = (1.0 - p1) * n0 + p1 * n1
    m_inv = tl.rsqrt(tl.sum(m * m, 0) / HIDDEN + EPS)
    tl.store(Out + row * (2 * HIDDEN) + HIDDEN + cols, (m * m_inv).to(tl.bfloat16), valid)


@triton.jit
def _norm_cat_qkv_shared_hidden(
    Hidden, N0, N1, Probs, OutQ, OutK, OutV,
    BASE_STREAM: tl.constexpr, NUM_STREAMS: tl.constexpr,
    HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Fused Q/K/V norm-cat for sliding loop layers where Q, K, and V share one `Hidden` tensor."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < HIDDEN
    h = tl.load(Hidden + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    nh = (h * tl.rsqrt(tl.sum(h * h, 0) / HIDDEN + EPS)).to(tl.bfloat16)
    n0 = tl.load(N0 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    n1 = tl.load(N1 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    base = row * (2 * HIDDEN)
    prob_base = row * NUM_STREAMS + BASE_STREAM

    pq = tl.load(Probs + prob_base).to(tl.float32)
    mq = (1.0 - pq) * n0 + pq * n1
    nmq = (mq * tl.rsqrt(tl.sum(mq * mq, 0) / HIDDEN + EPS)).to(tl.bfloat16)
    tl.store(OutQ + base + cols, nh, valid)
    tl.store(OutQ + base + HIDDEN + cols, nmq, valid)

    pk = tl.load(Probs + prob_base + 1).to(tl.float32)
    mk = (1.0 - pk) * n0 + pk * n1
    nmk = (mk * tl.rsqrt(tl.sum(mk * mk, 0) / HIDDEN + EPS)).to(tl.bfloat16)
    tl.store(OutK + base + cols, nh, valid)
    tl.store(OutK + base + HIDDEN + cols, nmk, valid)

    pv = tl.load(Probs + prob_base + 2).to(tl.float32)
    mv = (1.0 - pv) * n0 + pv * n1
    nmv = (mv * tl.rsqrt(tl.sum(mv * mv, 0) / HIDDEN + EPS)).to(tl.bfloat16)
    tl.store(OutV + base + cols, nh, valid)
    tl.store(OutV + base + HIDDEN + cols, nmv, valid)


@triton.jit
def _gate_mix_rms_norm_from_cross_pass(
    Hidden, N0, N1, Probs, ForgetGain, NormWeight, Out,
    STREAM_IDX: tl.constexpr, NUM_STREAMS: tl.constexpr,
    HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Apply `(1 - tanh(f)) * hidden + tanh(g) * msg` and weighted RMSNorm directly to BF16."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < HIDDEN
    h = tl.load(Hidden + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    p1 = tl.load(Probs + row * NUM_STREAMS + STREAM_IDX).to(tl.float32)
    n0 = tl.load(N0 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    n1 = tl.load(N1 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    m = (1.0 - p1) * n0 + p1 * n1

    fg_base = ForgetGain + row * (2 * HIDDEN)
    forget = tl.extra.cuda.libdevice.tanh(tl.load(fg_base + cols, valid, other=0.0).to(tl.float32))
    gain = tl.extra.cuda.libdevice.tanh(tl.load(fg_base + HIDDEN + cols, valid, other=0.0).to(tl.float32))
    mixed = (1.0 - forget) * h + gain * m
    inv = tl.rsqrt(tl.sum(mixed * mixed, 0) / HIDDEN + EPS)
    gamma = tl.load(NormWeight + cols, valid, other=0.0).to(tl.float32)
    tl.store(Out + row * HIDDEN + cols, (mixed * inv * gamma).to(tl.bfloat16), valid)


@triton.jit
def _gate_mix_rms_norm_qkv_shared(
    Hidden, N0, N1, Probs, FG_Q, FG_K, FG_V, NormWeight, OutQ, OutK, OutV,
    BASE_STREAM: tl.constexpr, NUM_STREAMS: tl.constexpr,
    HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Fused Q/K/V gate-mix+RMSNorm reading `Hidden`, `N0`, `N1`, and `NormWeight` once."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < HIDDEN
    h = tl.load(Hidden + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    n0 = tl.load(N0 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    n1 = tl.load(N1 + row * HIDDEN + cols, valid, other=0.0).to(tl.float32)
    gamma = tl.load(NormWeight + cols, valid, other=0.0).to(tl.float32)
    pbase = row * NUM_STREAMS + BASE_STREAM
    fg_off = row * (2 * HIDDEN)
    out_off = row * HIDDEN

    pq = tl.load(Probs + pbase).to(tl.float32)
    mq = (1.0 - pq) * n0 + pq * n1
    fq = tl.extra.cuda.libdevice.tanh(tl.load(FG_Q + fg_off + cols, valid, other=0.0).to(tl.float32))
    gq = tl.extra.cuda.libdevice.tanh(tl.load(FG_Q + fg_off + HIDDEN + cols, valid, other=0.0).to(tl.float32))
    xq = (1.0 - fq) * h + gq * mq
    inv_q = tl.rsqrt(tl.sum(xq * xq, 0) / HIDDEN + EPS)
    tl.store(OutQ + out_off + cols, (xq * inv_q * gamma).to(tl.bfloat16), valid)

    pk = tl.load(Probs + pbase + 1).to(tl.float32)
    mk = (1.0 - pk) * n0 + pk * n1
    fk = tl.extra.cuda.libdevice.tanh(tl.load(FG_K + fg_off + cols, valid, other=0.0).to(tl.float32))
    gk = tl.extra.cuda.libdevice.tanh(tl.load(FG_K + fg_off + HIDDEN + cols, valid, other=0.0).to(tl.float32))
    xk = (1.0 - fk) * h + gk * mk
    inv_k = tl.rsqrt(tl.sum(xk * xk, 0) / HIDDEN + EPS)
    tl.store(OutK + out_off + cols, (xk * inv_k * gamma).to(tl.bfloat16), valid)

    pv = tl.load(Probs + pbase + 2).to(tl.float32)
    mv = (1.0 - pv) * n0 + pv * n1
    fv = tl.extra.cuda.libdevice.tanh(tl.load(FG_V + fg_off + cols, valid, other=0.0).to(tl.float32))
    gv = tl.extra.cuda.libdevice.tanh(tl.load(FG_V + fg_off + HIDDEN + cols, valid, other=0.0).to(tl.float32))
    xv = (1.0 - fv) * h + gv * mv
    inv_v = tl.rsqrt(tl.sum(xv * xv, 0) / HIDDEN + EPS)
    tl.store(OutV + out_off + cols, (xv * inv_v * gamma).to(tl.bfloat16), valid)


@triton.jit
def _norm_down_prefill(
    Hidden, N0, N1, Probs, DownW, Z, stream_idx,
    NUM_STREAMS: tl.constexpr,
    T: tl.constexpr, HIDDEN: tl.constexpr, RANK: tl.constexpr, EPS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Single-pass fused RMSNorm + cross-pass msg + Down projection -> Z [T, R] (zero cat_bf16 DRAM)."""
    pid_m = tl.program_id(0)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < T
    rows_i64 = rows.to(tl.int64)
    p1 = tl.load(Probs + rows_i64 * NUM_STREAMS + stream_idx, mask=rmask, other=0.0).to(tl.float32)[:, None]
    p0 = 1.0 - p1
    r_offs = tl.arange(0, RANK)

    sum_h2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    sum_m2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_h = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)
    acc_m = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)

    for k0 in range(0, HIDDEN, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        kmask = k_offs < HIDDEN
        mask = rmask[:, None] & kmask[None, :]
        h = tl.load(Hidden + rows_i64[:, None] * HIDDEN + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        n0 = tl.load(N0 + rows_i64[:, None] * HIDDEN + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        n1 = tl.load(N1 + rows_i64[:, None] * HIDDEN + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        m = p0 * n0 + p1 * n1
        sum_h2 += tl.sum(h * h, axis=1)
        sum_m2 += tl.sum(m * m, axis=1)
        wh = tl.load(DownW + r_offs[:, None] * (2 * HIDDEN) + k_offs[None, :], mask=kmask[None, :], other=0.0)
        wm = tl.load(DownW + r_offs[:, None] * (2 * HIDDEN) + HIDDEN + k_offs[None, :], mask=kmask[None, :], other=0.0)
        acc_h = tl.dot(h.to(tl.bfloat16), tl.trans(wh), acc_h)
        acc_m = tl.dot(m.to(tl.bfloat16), tl.trans(wm), acc_m)

    h_inv = tl.rsqrt(sum_h2 / HIDDEN + EPS)[:, None]
    m_inv = tl.rsqrt(sum_m2 / HIDDEN + EPS)[:, None]
    z = (acc_h * h_inv + acc_m * m_inv).to(tl.bfloat16)
    tl.store(Z + rows_i64[:, None] * RANK + r_offs[None, :], z, mask=rmask[:, None])


@triton.jit
def _norm_down_qkv_prefill(
    Hidden, N0, N1, Probs, DownQ, DownK, DownV, ZQ, ZK, ZV, base_stream,
    NUM_STREAMS: tl.constexpr,
    T: tl.constexpr, HIDDEN: tl.constexpr, RANK: tl.constexpr, EPS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Co-scheduled 3-CTA-per-row-tile Q/K/V norm+down sharing Hidden/N0/N1 in L2 with zero cat_bf16."""
    s = tl.program_id(0)
    pid_m = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < T
    rows_i64 = rows.to(tl.int64)
    p1 = tl.load(Probs + rows_i64 * NUM_STREAMS + base_stream + s, mask=rmask, other=0.0).to(tl.float32)[:, None]
    p0 = 1.0 - p1
    r_offs = tl.arange(0, RANK)
    dw_ptr = DownQ if s == 0 else (DownK if s == 1 else DownV)
    z_ptr = ZQ if s == 0 else (ZK if s == 1 else ZV)

    sum_h2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    sum_m2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_h = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)
    acc_m = tl.zeros((BLOCK_M, RANK), dtype=tl.float32)

    for k0 in range(0, HIDDEN, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        kmask = k_offs < HIDDEN
        mask = rmask[:, None] & kmask[None, :]
        h = tl.load(Hidden + rows_i64[:, None] * HIDDEN + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        n0 = tl.load(N0 + rows_i64[:, None] * HIDDEN + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        n1 = tl.load(N1 + rows_i64[:, None] * HIDDEN + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        m = p0 * n0 + p1 * n1
        sum_h2 += tl.sum(h * h, axis=1)
        sum_m2 += tl.sum(m * m, axis=1)
        wh = tl.load(dw_ptr + r_offs[:, None] * (2 * HIDDEN) + k_offs[None, :], mask=kmask[None, :], other=0.0)
        wm = tl.load(dw_ptr + r_offs[:, None] * (2 * HIDDEN) + HIDDEN + k_offs[None, :], mask=kmask[None, :], other=0.0)
        acc_h = tl.dot(h.to(tl.bfloat16), tl.trans(wh), acc_h)
        acc_m = tl.dot(m.to(tl.bfloat16), tl.trans(wm), acc_m)

    h_inv = tl.rsqrt(sum_h2 / HIDDEN + EPS)[:, None]
    m_inv = tl.rsqrt(sum_m2 / HIDDEN + EPS)[:, None]
    z = (acc_h * h_inv + acc_m * m_inv).to(tl.bfloat16)
    tl.store(z_ptr + rows_i64[:, None] * RANK + r_offs[None, :], z, mask=rmask[:, None])


@triton.jit
def _fused_fg_mix_bf16_sumsq(
    Hidden, N0, N1, Probs, Z, ForgetT, GainT, OutBF16, PartSumSq, stream_idx,
    NUM_STREAMS: tl.constexpr,
    T: tl.constexpr, HIDDEN: tl.constexpr, RANK: tl.constexpr,
    NUM_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """2D Tensor-Core FG+mix writing L2-resident BF16 output + deterministic partial sum_sq [T, NUM_N]."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < T
    cmask = cols < HIDDEN
    mask = rmask[:, None] & cmask[None, :]
    rows_i64 = rows.to(tl.int64)

    r_offs = tl.arange(0, RANK)
    z = tl.load(Z + rows_i64[:, None] * RANK + r_offs[None, :], mask=rmask[:, None], other=0.0)
    wf = tl.load(ForgetT + r_offs[:, None] * HIDDEN + cols[None, :], mask=cmask[None, :], other=0.0)
    wg = tl.load(GainT + r_offs[:, None] * HIDDEN + cols[None, :], mask=cmask[None, :], other=0.0)
    f = tl.extra.cuda.libdevice.tanh(tl.dot(z, wf, out_dtype=tl.float32))
    g = tl.extra.cuda.libdevice.tanh(tl.dot(z, wg, out_dtype=tl.float32))

    p1 = tl.load(Probs + rows_i64 * NUM_STREAMS + stream_idx, mask=rmask, other=0.0).to(tl.float32)[:, None]
    h = tl.load(Hidden + rows_i64[:, None] * HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s0 = tl.load(N0 + rows_i64[:, None] * HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(N1 + rows_i64[:, None] * HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    mixed = (1.0 - f) * h + g * ((1.0 - p1) * s0 + p1 * s1)
    psq = tl.sum(tl.where(cmask[None, :], mixed * mixed, 0.0), axis=1)
    tl.store(PartSumSq + rows_i64 * NUM_N + pid_n, psq, mask=rmask)
    tl.store(OutBF16 + rows_i64[:, None] * HIDDEN + cols[None, :], mixed.to(tl.bfloat16), mask=mask)


@triton.jit
def _fused_fg_mix_qkv_bf16_sumsq(
    Hidden, N0, N1, Probs, ZQ, ZK, ZV,
    FQ, GQ, FK, GK, FV, GV,
    OQ, OK, OV, SQ, SK, SV, base_stream,
    NUM_STREAMS: tl.constexpr,
    T: tl.constexpr, HIDDEN: tl.constexpr, RANK: tl.constexpr,
    NUM_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Shared-QKV 2D tiled FG+mix reading Hidden, N0, N1 once for Q, K, and V."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < T
    cmask = cols < HIDDEN
    mask = rmask[:, None] & cmask[None, :]
    rows_i64 = rows.to(tl.int64)
    r_offs = tl.arange(0, RANK)

    h = tl.load(Hidden + rows_i64[:, None] * HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s0 = tl.load(N0 + rows_i64[:, None] * HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(N1 + rows_i64[:, None] * HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    pbase = rows_i64 * NUM_STREAMS + base_stream
    z_off = rows_i64[:, None] * RANK + r_offs[None, :]
    w_off = r_offs[:, None] * HIDDEN + cols[None, :]
    o_off = rows_i64[:, None] * HIDDEN + cols[None, :]

    z = tl.load(ZQ + z_off, mask=rmask[:, None], other=0.0)
    f = tl.extra.cuda.libdevice.tanh(tl.dot(z, tl.load(FQ + w_off, mask=cmask[None, :], other=0.0), out_dtype=tl.float32))
    g = tl.extra.cuda.libdevice.tanh(tl.dot(z, tl.load(GQ + w_off, mask=cmask[None, :], other=0.0), out_dtype=tl.float32))
    p = tl.load(Probs + pbase + 0, mask=rmask, other=0.0).to(tl.float32)[:, None]
    mx = (1.0 - f) * h + g * ((1.0 - p) * s0 + p * s1)
    tl.store(SQ + rows_i64 * NUM_N + pid_n, tl.sum(tl.where(cmask[None, :], mx * mx, 0.0), axis=1), mask=rmask)
    tl.store(OQ + o_off, mx.to(tl.bfloat16), mask=mask)

    z = tl.load(ZK + z_off, mask=rmask[:, None], other=0.0)
    f = tl.extra.cuda.libdevice.tanh(tl.dot(z, tl.load(FK + w_off, mask=cmask[None, :], other=0.0), out_dtype=tl.float32))
    g = tl.extra.cuda.libdevice.tanh(tl.dot(z, tl.load(GK + w_off, mask=cmask[None, :], other=0.0), out_dtype=tl.float32))
    p = tl.load(Probs + pbase + 1, mask=rmask, other=0.0).to(tl.float32)[:, None]
    mx = (1.0 - f) * h + g * ((1.0 - p) * s0 + p * s1)
    tl.store(SK + rows_i64 * NUM_N + pid_n, tl.sum(tl.where(cmask[None, :], mx * mx, 0.0), axis=1), mask=rmask)
    tl.store(OK + o_off, mx.to(tl.bfloat16), mask=mask)

    z = tl.load(ZV + z_off, mask=rmask[:, None], other=0.0)
    f = tl.extra.cuda.libdevice.tanh(tl.dot(z, tl.load(FV + w_off, mask=cmask[None, :], other=0.0), out_dtype=tl.float32))
    g = tl.extra.cuda.libdevice.tanh(tl.dot(z, tl.load(GV + w_off, mask=cmask[None, :], other=0.0), out_dtype=tl.float32))
    p = tl.load(Probs + pbase + 2, mask=rmask, other=0.0).to(tl.float32)[:, None]
    mx = (1.0 - f) * h + g * ((1.0 - p) * s0 + p * s1)
    tl.store(SV + rows_i64 * NUM_N + pid_n, tl.sum(tl.where(cmask[None, :], mx * mx, 0.0), axis=1), mask=rmask)
    tl.store(OV + o_off, mx.to(tl.bfloat16), mask=mask)


@triton.jit
def _scale_from_sumsq_inplace(
    OutBF16, PartSumSq, NormW,
    T: tl.constexpr, HIDDEN: tl.constexpr, EPS: tl.constexpr, NUM_N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_N_POW2: tl.constexpr,
):
    """In-place BF16 RMSNorm scaling from deterministic partial sum_sq (L2-resident, zero copy)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < T
    cmask = cols < HIDDEN
    mask = rmask[:, None] & cmask[None, :]
    rows_i64 = rows.to(tl.int64)
    n_offs = tl.arange(0, NUM_N_POW2)
    psq = tl.load(PartSumSq + rows_i64[:, None] * NUM_N + n_offs[None, :],
                  mask=rmask[:, None] & (n_offs[None, :] < NUM_N), other=0.0)
    inv = tl.rsqrt(tl.sum(psq, axis=1) / HIDDEN + EPS)[:, None]
    gamma = tl.load(NormW + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
    x = tl.load(OutBF16 + rows_i64[:, None] * HIDDEN + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    tl.store(OutBF16 + rows_i64[:, None] * HIDDEN + cols[None, :], (x * inv * gamma).to(tl.bfloat16), mask=mask)


@triton.jit
def _scale_qkv_from_sumsq_inplace(
    OQ, OK, OV, SQ, SK, SV, NormW,
    T: tl.constexpr, HIDDEN: tl.constexpr, EPS: tl.constexpr, NUM_N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_N_POW2: tl.constexpr,
):
    """Fused in-place BF16 RMSNorm scaling for Q, K, and V sharing NormW."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < T
    cmask = cols < HIDDEN
    mask = rmask[:, None] & cmask[None, :]
    rows_i64 = rows.to(tl.int64)
    n_offs = tl.arange(0, NUM_N_POW2)
    nmask = rmask[:, None] & (n_offs[None, :] < NUM_N)
    gamma = tl.load(NormW + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
    off = rows_i64[:, None] * HIDDEN + cols[None, :]
    soff = rows_i64[:, None] * NUM_N + n_offs[None, :]

    inv = tl.rsqrt(tl.sum(tl.load(SQ + soff, mask=nmask, other=0.0), axis=1) / HIDDEN + EPS)[:, None]
    tl.store(OQ + off, (tl.load(OQ + off, mask=mask, other=0.0).to(tl.float32) * inv * gamma).to(tl.bfloat16), mask=mask)

    inv = tl.rsqrt(tl.sum(tl.load(SK + soff, mask=nmask, other=0.0), axis=1) / HIDDEN + EPS)[:, None]
    tl.store(OK + off, (tl.load(OK + off, mask=mask, other=0.0).to(tl.float32) * inv * gamma).to(tl.bfloat16), mask=mask)

    inv = tl.rsqrt(tl.sum(tl.load(SV + soff, mask=nmask, other=0.0), axis=1) / HIDDEN + EPS)[:, None]
    tl.store(OV + off, (tl.load(OV + off, mask=mask, other=0.0).to(tl.float32) * inv * gamma).to(tl.bfloat16), mask=mask)


@weight_container(("down", "forget_gain", "forget_t", "gain_t"))
@dataclass(frozen=True)
class GateWeights:
    """Packed BF16 controller weights: `down [R, 2H]`, `forget_gain [2H, R]`, and transposed `[R, H]`."""

    down: torch.Tensor
    forget_gain: torch.Tensor
    forget_t: torch.Tensor
    gain_t: torch.Tensor


@weight_container(("q", "k", "v", "mlp"))
@dataclass(frozen=True)
class LayerControllers:
    q: GateWeights
    k: GateWeights
    v: GateWeights
    mlp: GateWeights


class PreparedCrossPassRouter:
    """Normalizes the two previous-pass blocks once and computes all `4 * core_layers` scalar weights."""

    def __init__(self, queries_all: torch.Tensor | None = None, *, tokens: int, hidden: int, eps: float,
                 queries_all_t: torch.Tensor | None = None, examples=None):
        if queries_all_t is not None:
            if queries_all_t.ndim != 2 or queries_all_t.dtype != torch.float32 or queries_all_t.shape[0] != hidden:
                raise ValueError("transposed cross-pass queries must be FP32 [hidden, 4 * core_layers]")
            self.queries_all_t = queries_all_t
            self.num_streams = queries_all_t.shape[1]
            device = queries_all_t.device
        else:
            if queries_all is None or queries_all.ndim != 2 or queries_all.dtype != torch.float32 or queries_all.shape[1] != hidden:
                raise ValueError("cross-pass queries must be FP32 [4 * core_layers, hidden]")
            self.queries_all_t = queries_all.t().contiguous()
            self.num_streams = queries_all.shape[0]
            device = queries_all.device
        self.tokens, self.hidden, self.eps = tokens, hidden, eps
        declarations = {} if examples is None else examples

        def example(role, shape, dtype=torch.float32):
            return declaration_tensor(declarations, "inkling.cross_pass." + role, shape, dtype, device)

        s0 = example("s0", (tokens, hidden), torch.bfloat16)
        s1 = example("s1", (tokens, hidden), torch.bfloat16)
        n0 = example("n0_bf16", (tokens, hidden), torch.bfloat16)
        n1 = example("n1_bf16", (tokens, hidden), torch.bfloat16)
        diff = example("diff", (tokens, hidden), torch.float32)
        block = triton.next_power_of_2(hidden)
        self._prep_opts = dict(HIDDEN=hidden, EPS=eps, BLOCK=block, num_warps=8, enable_fp_fusion=False)
        self._prep_compiled = prepare_triton(
            _prepare_cross_pass_sources, (s0, s1, n0, n1, diff), (tokens, 1, 1), **self._prep_opts
        ).compiled

    def __call__(self, s0: torch.Tensor, s1: torch.Tensor):
        device = s0.device
        n0 = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        n1 = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        diff = torch.empty((self.tokens, self.hidden), dtype=torch.float32, device=device)
        launch_triton(
            _prepare_cross_pass_sources, self._prep_compiled,
            (s0, s1, n0, n1, diff), (self.tokens, 1, 1), **self._prep_opts,
        )
        probs = torch.sigmoid(diff @ self.queries_all_t)
        return n0, n1, probs


class PreparedMessageGate:
    """Fused cross-pass message gate and downstream weighted RMSNorm."""

    def __init__(self, weights: GateWeights, norm_weight: torch.Tensor, *,
                 stream_idx: int, num_streams: int, tokens: int, hidden: int, eps: float,
                 examples=None):
        device = weights.down.device
        rank = weights.down.shape[0]
        if weights.down.shape != (rank, 2 * hidden) or weights.forget_gain.shape != (2 * hidden, rank):
            raise ValueError("loop message gate weights do not match hidden size and gate rank")
        if norm_weight.shape != (hidden,) or norm_weight.dtype != torch.bfloat16:
            raise ValueError("loop message gate requires a BF16 downstream RMSNorm weight")
        self.tokens, self.hidden, self.rank, self.eps = tokens, hidden, rank, eps
        self.stream_idx, self.num_streams = stream_idx, num_streams
        self.down_w = weights.down
        self.fg_w = weights.forget_gain
        self.forget_t, self.gain_t = weights.forget_t, weights.gain_t
        self.norm_weight = norm_weight
        self.use_tiled_fg = tokens >= _PREFILL_FUSE_MIN_TOKENS
        if self.use_tiled_fg and (rank <= 0 or (rank & (rank - 1)) != 0):
            raise ValueError(f"fused prefill message gate requires a power-of-two rank, got {rank}")
        declarations = {} if examples is None else examples

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(declarations, "inkling.gate." + role, shape, dtype, device)

        fp32_h = example("fp32_h", (tokens, hidden), torch.float32)
        bf16_n0 = example("bf16_n0", (tokens, hidden), torch.bfloat16)
        bf16_n1 = example("bf16_n1", (tokens, hidden), torch.bfloat16)
        probs = example("probs", (tokens, num_streams), torch.float32)
        z_bf16 = example("z_bf16", (tokens, rank), torch.bfloat16)
        out_bf16 = example("out_bf16", (tokens, hidden), torch.bfloat16)

        block = triton.next_power_of_2(hidden)
        self._norm_cat_compiled = None
        if not self.use_tiled_fg:
            cat_bf16 = example("cat_bf16", (tokens, 2 * hidden), torch.bfloat16)
            self._norm_cat_opts = dict(
                STREAM_IDX=stream_idx, NUM_STREAMS=num_streams,
                HIDDEN=hidden, EPS=eps, BLOCK=block, num_warps=8, enable_fp_fusion=False,
            )
            self._norm_cat_compiled = prepare_triton(
                _norm_cat_from_cross_pass, (fp32_h, bf16_n0, bf16_n1, probs, cat_bf16),
                (tokens, 1, 1), **self._norm_cat_opts,
            ).compiled

        self._norm_down_prefill_compiled = None
        if self.use_tiled_fg:
            bm_nd, bk_nd = 64, 64
            self._norm_down_grid = (triton.cdiv(tokens, bm_nd), 1, 1)
            self._norm_down_opts = dict(
                NUM_STREAMS=num_streams,
                T=tokens, HIDDEN=hidden, RANK=rank, EPS=eps,
                BLOCK_M=bm_nd, BLOCK_K=bk_nd, num_warps=4, num_stages=2,
            )
            self._norm_down_prefill_compiled = prepare_triton(
                _norm_down_prefill,
                (fp32_h, bf16_n0, bf16_n1, probs, self.down_w, z_bf16, stream_idx),
                self._norm_down_grid, **self._norm_down_opts,
            ).compiled

            bm, bn = 32, 128
            num_n = triton.cdiv(hidden, bn)
            self._num_n = num_n
            part_sumsq = example("part_sumsq", (tokens, num_n), torch.float32)
            self._tiled_grid = (triton.cdiv(tokens, bm), num_n, 1)
            self._tiled_opts = dict(
                NUM_STREAMS=num_streams,
                T=tokens, HIDDEN=hidden, RANK=rank, NUM_N=num_n,
                BLOCK_M=bm, BLOCK_N=bn, num_warps=4, num_stages=2,
            )
            self._tiled_compiled = prepare_triton(
                _fused_fg_mix_bf16_sumsq,
                (fp32_h, bf16_n0, bf16_n1, probs, z_bf16, self.forget_t, self.gain_t, out_bf16, part_sumsq, stream_idx),
                self._tiled_grid, **self._tiled_opts,
            ).compiled
            self._scale_grid = (triton.cdiv(tokens, 32), num_n, 1)
            self._scale_opts = dict(
                T=tokens, HIDDEN=hidden, EPS=eps, NUM_N=num_n,
                BLOCK_M=32, BLOCK_N=bn, NUM_N_POW2=triton.next_power_of_2(num_n),
                num_warps=4, enable_fp_fusion=False,
            )
            self._scale_compiled = prepare_triton(
                _scale_from_sumsq_inplace, (out_bf16, part_sumsq, norm_weight),
                self._scale_grid, **self._scale_opts,
            ).compiled
            self._mix_norm_compiled = None
        else:
            fg_bf16 = example("fg_bf16", (tokens, 2 * hidden), torch.bfloat16)
            self._mix_norm_opts = dict(
                STREAM_IDX=stream_idx, NUM_STREAMS=num_streams,
                HIDDEN=hidden, EPS=eps, BLOCK=block, num_warps=8, enable_fp_fusion=False,
            )
            self._mix_norm_compiled = prepare_triton(
                _gate_mix_rms_norm_from_cross_pass,
                (fp32_h, bf16_n0, bf16_n1, probs, fg_bf16, norm_weight, out_bf16),
                (tokens, 1, 1), **self._mix_norm_opts,
            ).compiled
            self._tiled_compiled = None
            self._scale_compiled = None

    def compute_fg(self, cat_bf16: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(cat_bf16, self.down_w), self.fg_w)

    def apply_with_cat(self, hidden: torch.Tensor, cat_bf16: torch.Tensor,
                       n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        device = hidden.device
        z = F.linear(cat_bf16, self.down_w)
        out = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        if self.use_tiled_fg:
            part_sumsq = torch.empty((self.tokens, self._num_n), dtype=torch.float32, device=device)
            launch_triton(
                _fused_fg_mix_bf16_sumsq, self._tiled_compiled,
                (hidden, n0, n1, probs, z, self.forget_t, self.gain_t, out, part_sumsq, self.stream_idx),
                self._tiled_grid, **self._tiled_opts,
            )
            launch_triton(
                _scale_from_sumsq_inplace, self._scale_compiled,
                (out, part_sumsq, self.norm_weight),
                self._scale_grid, **self._scale_opts,
            )
            return out
        fg = F.linear(z, self.fg_w)
        launch_triton(
            _gate_mix_rms_norm_from_cross_pass, self._mix_norm_compiled,
            (hidden, n0, n1, probs, fg, self.norm_weight, out),
            (self.tokens, 1, 1), **self._mix_norm_opts,
        )
        return out

    def __call__(self, hidden: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        if self.use_tiled_fg:
            device = hidden.device
            z = torch.empty((self.tokens, self.rank), dtype=torch.bfloat16, device=device)
            launch_triton(
                _norm_down_prefill, self._norm_down_prefill_compiled,
                (hidden, n0, n1, probs, self.down_w, z, self.stream_idx),
                self._norm_down_grid, **self._norm_down_opts,
            )
            out = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
            part_sumsq = torch.empty((self.tokens, self._num_n), dtype=torch.float32, device=device)
            launch_triton(
                _fused_fg_mix_bf16_sumsq, self._tiled_compiled,
                (hidden, n0, n1, probs, z, self.forget_t, self.gain_t, out, part_sumsq, self.stream_idx),
                self._tiled_grid, **self._tiled_opts,
            )
            launch_triton(
                _scale_from_sumsq_inplace, self._scale_compiled,
                (out, part_sumsq, self.norm_weight),
                self._scale_grid, **self._scale_opts,
            )
            return out
        cat_bf16 = torch.empty((self.tokens, 2 * self.hidden), dtype=torch.bfloat16, device=hidden.device)
        launch_triton(
            _norm_cat_from_cross_pass, self._norm_cat_compiled,
            (hidden, n0, n1, probs, cat_bf16), (self.tokens, 1, 1), **self._norm_cat_opts,
        )
        return self.apply_with_cat(hidden, cat_bf16, n0, n1, probs)


class PreparedSharedQKVNormCat:
    """Computes Q, K, and V `[nh, nm]` inputs and fused decode/prefill gate-mix in minimal Triton launches."""

    def __init__(self, norm_weight: torch.Tensor, *, base_stream: int, num_streams: int,
                 tokens: int, hidden: int, eps: float, device, examples=None,
                 gates: tuple[GateWeights, GateWeights, GateWeights] | None = None):
        self.tokens, self.hidden = tokens, hidden
        self.base_stream = base_stream
        self.norm_weight = norm_weight
        self.use_fused_mix = tokens < _PREFILL_FUSE_MIN_TOKENS
        rank = gates[0].down.shape[0] if gates is not None else 0
        self.rank = rank
        self.use_fused_prefill = (
            gates is not None and tokens >= _PREFILL_FUSE_MIN_TOKENS
            and rank > 0 and (rank & (rank - 1)) == 0
        )
        self._qkv_gates = gates
        declarations = {} if examples is None else examples

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(declarations, "inkling.qkv_cat." + role, shape, dtype, device)

        fp32_h = example("fp32_h", (tokens, hidden), torch.float32)
        bf16_n0 = example("bf16_n0", (tokens, hidden), torch.bfloat16)
        bf16_n1 = example("bf16_n1", (tokens, hidden), torch.bfloat16)
        probs = example("probs", (tokens, num_streams), torch.float32)

        block = triton.next_power_of_2(hidden)
        self._opts = dict(
            BASE_STREAM=base_stream, NUM_STREAMS=num_streams,
            HIDDEN=hidden, EPS=eps, BLOCK=block, num_warps=8, enable_fp_fusion=False,
        )
        self._compiled = self._mix_compiled = None
        if not self.use_fused_prefill:
            out_q = example("out_q", (tokens, 2 * hidden), torch.bfloat16)
            out_k = example("out_k", (tokens, 2 * hidden), torch.bfloat16)
            out_v = example("out_v", (tokens, 2 * hidden), torch.bfloat16)
            self._compiled = prepare_triton(
                _norm_cat_qkv_shared_hidden, (fp32_h, bf16_n0, bf16_n1, probs, out_q, out_k, out_v),
                (tokens, 1, 1), **self._opts,
            ).compiled
            if self.use_fused_mix:
                fg_q = example("fg_q", (tokens, 2 * hidden), torch.bfloat16)
                fg_k = example("fg_k", (tokens, 2 * hidden), torch.bfloat16)
                fg_v = example("fg_v", (tokens, 2 * hidden), torch.bfloat16)
                oq = example("mix_oq", (tokens, hidden), torch.bfloat16)
                ok = example("mix_ok", (tokens, hidden), torch.bfloat16)
                ov = example("mix_ov", (tokens, hidden), torch.bfloat16)
                self._mix_compiled = prepare_triton(
                    _gate_mix_rms_norm_qkv_shared,
                    (fp32_h, bf16_n0, bf16_n1, probs, fg_q, fg_k, fg_v, norm_weight, oq, ok, ov),
                    (tokens, 1, 1), **self._opts,
                ).compiled

        self._prefill_nd_compiled = self._prefill_fg_compiled = self._prefill_sc_compiled = None
        if self.use_fused_prefill:
            gq, gk, gv = gates
            zq = example("pref_zq", (tokens, rank), torch.bfloat16)
            zk = example("pref_zk", (tokens, rank), torch.bfloat16)
            zv = example("pref_zv", (tokens, rank), torch.bfloat16)
            oq = example("pref_oq", (tokens, hidden), torch.bfloat16)
            ok = example("pref_ok", (tokens, hidden), torch.bfloat16)
            ov = example("pref_ov", (tokens, hidden), torch.bfloat16)
            bm_nd, bk_nd = 64, 64
            self._prefill_nd_grid = (3, triton.cdiv(tokens, bm_nd), 1)
            self._prefill_nd_opts = dict(
                NUM_STREAMS=num_streams,
                T=tokens, HIDDEN=hidden, RANK=rank, EPS=eps,
                BLOCK_M=bm_nd, BLOCK_K=bk_nd, num_warps=4, num_stages=2,
            )
            self._prefill_nd_compiled = prepare_triton(
                _norm_down_qkv_prefill,
                (fp32_h, bf16_n0, bf16_n1, probs, gq.down, gk.down, gv.down, zq, zk, zv, base_stream),
                self._prefill_nd_grid, **self._prefill_nd_opts,
            ).compiled
            bm_fg, bn_fg = 32, 128
            num_n = triton.cdiv(hidden, bn_fg)
            self._prefill_num_n = num_n
            sq = example("pref_sq", (tokens, num_n), torch.float32)
            sk = example("pref_sk", (tokens, num_n), torch.float32)
            sv = example("pref_sv", (tokens, num_n), torch.float32)
            self._prefill_fg_grid = (triton.cdiv(tokens, bm_fg), num_n, 1)
            self._prefill_fg_opts = dict(
                NUM_STREAMS=num_streams,
                T=tokens, HIDDEN=hidden, RANK=rank, NUM_N=num_n,
                BLOCK_M=bm_fg, BLOCK_N=bn_fg, num_warps=4, num_stages=2,
            )
            self._prefill_fg_compiled = prepare_triton(
                _fused_fg_mix_qkv_bf16_sumsq,
                (fp32_h, bf16_n0, bf16_n1, probs, zq, zk, zv,
                 gq.forget_t, gq.gain_t, gk.forget_t, gk.gain_t, gv.forget_t, gv.gain_t,
                 oq, ok, ov, sq, sk, sv, base_stream),
                self._prefill_fg_grid, **self._prefill_fg_opts,
            ).compiled
            self._prefill_sc_grid = (triton.cdiv(tokens, 32), num_n, 1)
            self._prefill_sc_opts = dict(
                T=tokens, HIDDEN=hidden, EPS=eps, NUM_N=num_n,
                BLOCK_M=32, BLOCK_N=bn_fg, NUM_N_POW2=triton.next_power_of_2(num_n),
                num_warps=4, enable_fp_fusion=False,
            )
            self._prefill_sc_compiled = prepare_triton(
                _scale_qkv_from_sumsq_inplace,
                (oq, ok, ov, sq, sk, sv, norm_weight),
                self._prefill_sc_grid, **self._prefill_sc_opts,
            ).compiled

    def apply_fused_prefill(self, hidden: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor):
        device = hidden.device
        gq, gk, gv = self._qkv_gates
        zq = torch.empty((self.tokens, self.rank), dtype=torch.bfloat16, device=device)
        zk = torch.empty((self.tokens, self.rank), dtype=torch.bfloat16, device=device)
        zv = torch.empty((self.tokens, self.rank), dtype=torch.bfloat16, device=device)
        launch_triton(
            _norm_down_qkv_prefill, self._prefill_nd_compiled,
            (hidden, n0, n1, probs, gq.down, gk.down, gv.down, zq, zk, zv, self.base_stream),
            self._prefill_nd_grid, **self._prefill_nd_opts,
        )
        oq = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        ok = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        ov = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        sq = torch.empty((self.tokens, self._prefill_num_n), dtype=torch.float32, device=device)
        sk = torch.empty((self.tokens, self._prefill_num_n), dtype=torch.float32, device=device)
        sv = torch.empty((self.tokens, self._prefill_num_n), dtype=torch.float32, device=device)
        launch_triton(
            _fused_fg_mix_qkv_bf16_sumsq, self._prefill_fg_compiled,
            (hidden, n0, n1, probs, zq, zk, zv,
             gq.forget_t, gq.gain_t, gk.forget_t, gk.gain_t, gv.forget_t, gv.gain_t,
             oq, ok, ov, sq, sk, sv, self.base_stream),
            self._prefill_fg_grid, **self._prefill_fg_opts,
        )
        launch_triton(
            _scale_qkv_from_sumsq_inplace, self._prefill_sc_compiled,
            (oq, ok, ov, sq, sk, sv, self.norm_weight),
            self._prefill_sc_grid, **self._prefill_sc_opts,
        )
        return oq, ok, ov

    def __call__(self, hidden: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor):
        device = hidden.device
        out_q = torch.empty((self.tokens, 2 * self.hidden), dtype=torch.bfloat16, device=device)
        out_k = torch.empty((self.tokens, 2 * self.hidden), dtype=torch.bfloat16, device=device)
        out_v = torch.empty((self.tokens, 2 * self.hidden), dtype=torch.bfloat16, device=device)
        launch_triton(
            _norm_cat_qkv_shared_hidden, self._compiled,
            (hidden, n0, n1, probs, out_q, out_k, out_v), (self.tokens, 1, 1), **self._opts,
        )
        return out_q, out_k, out_v

    def mix_qkv(self, hidden: torch.Tensor, n0: torch.Tensor, n1: torch.Tensor, probs: torch.Tensor,
                fg_q: torch.Tensor, fg_k: torch.Tensor, fg_v: torch.Tensor):
        device = hidden.device
        oq = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        ok = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        ov = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=device)
        launch_triton(
            _gate_mix_rms_norm_qkv_shared, self._mix_compiled,
            (hidden, n0, n1, probs, fg_q, fg_k, fg_v, self.norm_weight, oq, ok, ov),
            (self.tokens, 1, 1), **self._opts,
        )
        return oq, ok, ov
