# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0

"""Prepared block-scaled experts with route-weighted SiTU intermediates.

The route weight precedes the intermediate BF16 rounding and quantization.
NVFP4 uses the four-or-six MAE rule with a per-row amax/1536 outer scale;
MXFP8 uses nearest E4M3 values and upward-rounded UE8M0 block scales.

SiTU, scale rounding, and SM120 expert arithmetic are adapted from vLLM
PR #69028 at b3c0ff75424ea9393ce2dbfd2e912bb19f7323f0:
https://github.com/vllm-project/vllm/blob/b3c0ff75424ea9393ce2dbfd2e912bb19f7323f0/vllm/models/inkling2/nvidia/ops/activation.py
https://github.com/vllm-project/vllm/blob/b3c0ff75424ea9393ce2dbfd2e912bb19f7323f0/vllm/models/inkling2/nvidia/ops/mxfp8.py
https://github.com/vllm-project/vllm/blob/b3c0ff75424ea9393ce2dbfd2e912bb19f7323f0/vllm/models/inkling2/nvidia/ops/moe_sm120.py
Flare prepares persistent buffers and captures these operations through b12x.
"""

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.runtime.jit import MockTensor
from b12x.moe.fused_moe import (
    token_outer_clear as _clear,
    token_outer_pack as _pack,
    token_outer_tasks as _tasks,
)

from ignition.preparation.triton import prepare_triton, launch_triton
from hyperflare_recipes.components.four_six_quantization import _quantize_block


@triton.jit
def _clear_tasks(TaskExpert, Tasks: tl.constexpr, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(TaskExpert + idx, -1, idx < Tasks)


@triton.jit
def _mxfp8(x):
    raw = tl.max(tl.abs(x), -1) * (1. / 448.)
    minimum = tl.full((), 2. ** -127, tl.float32)
    exponent = ((raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23
    exponent = tl.where(raw <= minimum, 0, tl.minimum(exponent, 254))
    scale = tl.maximum((exponent << 23).to(tl.float32, bitcast=True), minimum)
    inverse = tl.where(exponent == 0, 2. ** 127, libdevice.rcp_rn(scale))
    q = tl.minimum(tl.maximum(x * tl.expand_dims(inverse, -1), -448.), 448.).to(tl.float8e4nv)
    return q, exponent


@triton.jit
def _situ(gate, up):
    sigmoid = tl.inline_asm_elementwise(
        "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
        "add.rn.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 $0, t; }",
        "=f,f", [gate], dtype=tl.float32, is_pure=True, pack=1)
    gate = 4. * tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f",
        [tl.div_rn(gate, 4.)], dtype=tl.float32, is_pure=True, pack=1)
    up = 25. * tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f",
        [tl.div_rn(up, 25.)], dtype=tl.float32, is_pure=True, pack=1)
    return (gate * sigmoid) * up


@triton.jit
def _quantize(X, Q, S, Outer, K: tl.constexpr, FP4: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, B)
    x = tl.load(X + row * K + cols, cols < K, 0).to(tl.float32)
    if FP4:
        amax = tl.max(tl.abs(x), 0)
        encode = tl.minimum(tl.div_rn(1536., amax), 3.4028234663852886e38)
        outer = amax * (1. / 1536.)
        q, s = _quantize_block(x, encode, tl.div_rn(1., encode), outer, B)
        tl.store(Q + row * (K // 2) + tl.arange(0, B // 2), q, tl.arange(0, B // 2) < K // 2)
        tl.store(S + row * (K // 16) + tl.arange(0, B // 16), s, tl.arange(0, B // 16) < K // 16)
    else:
        x = tl.reshape(x, (B // 32, 32))
        q, exponent = _mxfp8(x)
        tl.store(Q + row * K + cols, tl.reshape(q, (B,)), cols < K)
        groups = tl.arange(0, B // 32)
        tl.store(S + row * (K // 32) + groups, exponent, groups < K // 32)
        outer = 1.
    tl.store(Outer + row, amax if FP4 else outer)


@triton.jit
def _quantize_fp4_2304(X, Q, S, Outer):
    """Unpadded exact 2048+256 NVFP4 four-six quantizer for hidden=2304."""
    row = tl.program_id(0).to(tl.int64)
    base = row * 2304
    v0 = tl.load(X + base + tl.arange(0, 2048)).to(tl.float32)
    v1 = tl.load(X + base + 2048 + tl.arange(0, 256)).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(v0), 0), tl.max(tl.abs(v1), 0))
    encode = tl.minimum(tl.div_rn(1536., amax), 3.4028234663852886e38)
    inv_encode = tl.div_rn(1., encode)
    outer = amax * (1. / 1536.)
    q0, s0 = _quantize_block(v0, encode, inv_encode, outer, 2048)
    q1, s1 = _quantize_block(v1, encode, inv_encode, outer, 256)
    tl.store(Q + row * 1152 + tl.arange(0, 1024), q0)
    tl.store(Q + row * 1152 + 1024 + tl.arange(0, 128), q1)
    tl.store(S + row * 144 + tl.arange(0, 128), s0)
    tl.store(S + row * 144 + 128 + tl.arange(0, 16), s1)
    tl.store(Outer + row, amax)


@triton.jit
def _expand(scales):
    r: tl.constexpr = scales.shape[0]
    g: tl.constexpr = scales.shape[1]
    exponents = scales.to(tl.uint32)
    bits = tl.where(exponents == 0, 0x00400000, exponents << 23)
    return tl.reshape(tl.broadcast_to(bits.to(tl.float32, bitcast=True)[:, :, None], (r, g, 32)), (r, g * 32))


@triton.jit
def _gemm(A, AS, AO, W, WS, WG, Rows, Counts, TaskExpert, TaskBegin, Y, YS, RouteWeights,
          K: tl.constexpr, N: tl.constexpr, TopK: tl.constexpr, Capacity: tl.constexpr,
          FIRST: tl.constexpr, FP4: tl.constexpr, NATIVE_MX: tl.constexpr, PACK_GATE_UP: tl.constexpr,
          E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    task = tl.program_id(0)
    expert = tl.load(TaskExpert + task).to(tl.int64)
    if expert >= 0:
        r = tl.load(TaskBegin + task) + tl.arange(0, BM)
        live = r < tl.load(Counts + expert)
        route = tl.load(Rows + expert * Capacity + r, live, 0).to(tl.int64)
        ar = route // TopK if FIRST else route
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        nmask = n < N
        acc = tl.zeros((BM, BN), tl.float32)
        if FP4:
            for base in range(tl.cdiv(K, BK)):
                k = base * (BK // 2) + tl.arange(0, BK // 2)
                g = base * (BK // 16) + tl.arange(0, BK // 16)
                a = tl.load(A + ar[:, None] * (K // 2) + k[None, :], live[:, None] & (k[None, :] < K // 2), 0,
                            eviction_policy="evict_last")
                sa = tl.load(AS + ar[:, None] * (K // 16) + g[None, :], live[:, None] & (g[None, :] < K // 16), 0.0,
                             eviction_policy="evict_last")
                w = tl.load(W + (expert * N + n[None, :]) * (K // 2) + k[:, None], nmask[None, :] & (k[:, None] < K // 2), 0,
                            eviction_policy="evict_first")
                sw = tl.load(WS + (expert * N + n[:, None]) * (K // 16) + g[None, :], nmask[:, None] & (g[None, :] < K // 16), 0.0,
                             eviction_policy="evict_first")
                acc = tl.dot_scaled(a, sa, "e2m1", w, sw, "e2m1", acc)
        else:
            for base in range(tl.cdiv(K, BK)):
                k = base * BK + tl.arange(0, BK)
                g = base * (BK // 32) + tl.arange(0, BK // 32)
                a = tl.load(A + ar[:, None] * K + k[None, :], live[:, None] & (k[None, :] < K), 0.0,
                            eviction_policy="evict_last")
                sa = tl.load(AS + ar[:, None] * (K // 32) + g[None, :], live[:, None] & (g[None, :] < K // 32), 0,
                             eviction_policy="evict_last")
                w = tl.load(W + (expert * N + n[:, None]) * K + k[None, :], nmask[:, None] & (k[None, :] < K), 0.0,
                            eviction_policy="evict_first")
                sw = tl.load(WS + (expert * N + n[:, None]) * (K // 32) + g[None, :], nmask[:, None] & (g[None, :] < K // 32), 0,
                             eviction_policy="evict_first")
                if NATIVE_MX:
                    acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(w), sw, "e4m3", acc)
                else:
                    a = (a.to(tl.float32) * _expand(sa)).to(tl.bfloat16)
                    w = (w.to(tl.float32) * _expand(sw)).to(tl.bfloat16)
                    acc = tl.dot(a, tl.trans(w), acc)
        if FP4:
            gain = (tl.load(AO + ar, live, 0) * tl.load(WG + expert)) * libdevice.rcp_rn(1536. * tl.load(WG + E + expert))
            acc *= gain[:, None]
        if PACK_GATE_UP:
            tl.static_assert(FIRST and not FP4 and BN % 64 == 0 and N % 64 == 0)
            gate, up = tl.split(tl.reshape(acc.to(tl.bfloat16), (BM, BN // 2, 2)))
            weight = tl.load(RouteWeights + route, live, 0)
            value = (_situ(gate.to(tl.float32), up.to(tl.float32)) * weight[:, None]).to(tl.bfloat16)
            q, scale = _mxfp8(tl.reshape(value.to(tl.float32), (BM, BN // 64, 32)))
            col = tl.program_id(1) * (BN // 2) + tl.arange(0, BN // 2)
            group = tl.program_id(1) * (BN // 64) + tl.arange(0, BN // 64)
            tl.store(Y + route[:, None] * (N // 2) + col[None, :], tl.reshape(q, (BM, BN // 2)),
                     live[:, None] & (col[None, :] < N // 2))
            tl.store(YS + route[:, None] * (N // 64) + group[None, :], scale,
                     live[:, None] & (group[None, :] < N // 64))
        else:
            tl.store(Y + route[:, None] * N + n[None, :], acc, live[:, None] & nmask[None, :])


@triton.jit
def _activate(Pair, Weights, Ids, Y, I: tl.constexpr, B: tl.constexpr):
    route = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, B)
    live = (cols < I) & (tl.load(Ids + route) >= 0)
    gate = tl.load(Pair + route * (2 * I) + 2 * cols, live, 0).to(tl.float32)
    up = tl.load(Pair + route * (2 * I) + 2 * cols + 1, live, 0).to(tl.float32)
    value = _situ(gate, up) * tl.load(Weights + route)
    tl.store(Y + route * I + cols, value, cols < I)


@triton.jit
def _activate_nvfp4_quant(Pair, Weights, Ids, Q, S, Outer, I: tl.constexpr, B: tl.constexpr):
    route = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, B)
    live = (cols < I) & (tl.load(Ids + route) >= 0)
    gate = tl.load(Pair + route * (2 * I) + 2 * cols, live, 0).to(tl.float32)
    up = tl.load(Pair + route * (2 * I) + 2 * cols + 1, live, 0).to(tl.float32)
    value = (_situ(gate, up) * tl.load(Weights + route)).to(tl.bfloat16).to(tl.float32)
    value = tl.where(cols < I, value, 0.0)
    amax = tl.max(tl.abs(value), 0)
    encode = tl.minimum(tl.div_rn(1536., amax), 3.4028234663852886e38)
    outer = amax * (1. / 1536.)
    q, s = _quantize_block(value, encode, tl.div_rn(1., encode), outer, B)
    tl.store(Q + route * (I // 2) + tl.arange(0, B // 2), q, tl.arange(0, B // 2) < I // 2)
    tl.store(S + route * (I // 16) + tl.arange(0, B // 16), s, tl.arange(0, B // 16) < I // 16)
    tl.store(Outer + route, amax)


@triton.jit
def _activate_nvfp4_quant_1152(Pair, Weights, Ids, Q, S, Outer):
    """Unpadded exact 1024+128 coalesced SiTU activation and NVFP4 four-six quantizer for intermediate=1152."""
    route = tl.program_id(0).to(tl.int64)
    live = tl.load(Ids + route) >= 0
    w = tl.load(Weights + route)
    base = route * 2304

    c0 = tl.arange(0, 2048)
    p0 = tl.load(Pair + base + c0, mask=live, other=0.0).to(tl.float32)
    g0, u0 = tl.split(tl.reshape(p0, (1024, 2)))
    v0 = (_situ(g0, u0) * w).to(tl.bfloat16).to(tl.float32)

    c1 = tl.arange(0, 256)
    p1 = tl.load(Pair + base + 2048 + c1, mask=live, other=0.0).to(tl.float32)
    g1, u1 = tl.split(tl.reshape(p1, (128, 2)))
    v1 = (_situ(g1, u1) * w).to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(v0), 0), tl.max(tl.abs(v1), 0))
    encode = tl.minimum(tl.div_rn(1536., amax), 3.4028234663852886e38)
    inv_encode = tl.div_rn(1., encode)
    outer = amax * (1. / 1536.)

    q0, s0 = _quantize_block(v0, encode, inv_encode, outer, 1024)
    q1, s1 = _quantize_block(v1, encode, inv_encode, outer, 128)
    tl.store(Q + route * 576 + tl.arange(0, 512), q0)
    tl.store(Q + route * 576 + 512 + tl.arange(0, 64), q1)
    tl.store(S + route * 72 + tl.arange(0, 64), s0)
    tl.store(S + route * 72 + 64 + tl.arange(0, 8), s1)
    tl.store(Outer + route, amax)


@triton.jit
def _topk_reduce(Out, Ids, Y, H: tl.constexpr, TopK: tl.constexpr, BH: tl.constexpr):
    tok = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BH + tl.arange(0, BH)
    cmask = col < H
    acc = tl.zeros((BH,), dtype=tl.float32)
    base_row = tok * TopK
    for k in tl.static_range(TopK):
        live = tl.load(Ids + base_row + k) >= 0
        val = tl.load(Out + (base_row + k) * H + col, cmask & live, other=0.0).to(tl.float32)
        acc += val
    tl.store(Y + tok * H + col, acc.to(tl.bfloat16), cmask)


def _gemm_tiles(tokens, nvfp4, native_mx):
    """Select (BM, BN, BK, num_warps, num_stages) separately for first (w13) and second (w2) GEMMs."""
    if nvfp4:
        if tokens >= 16384:
            return (128, 128, 256, 8, 3), (128, 128, 256, 8, 3)
        if tokens > 128:
            return (128, 128, 256, 8, 3), (64, 128, 128, 4, 3)
        if tokens >= 4:
            return (16, 64, 512, 4, 3), (16, 64, 256, 4, 2)
        return (16, 64, 256, 4, 2), (16, 64, 256, 4, 2)
    if native_mx:
        if tokens > 128:
            return (128, 128, 128, 8, 3), (64, 128, 128, 4, 2)
        if tokens >= 4:
            return (16, 64, 256, 4, 2), (16, 64, 128, 4, 3)
        return (16, 64, 256, 4, 2), (16, 64, 128, 4, 3)
    if tokens >= 4096:
        return (64, 128, 128, 8, 2), (64, 128, 128, 8, 2)
    if tokens >= 4:
        return (16, 128, 256, 4, 2), (16, 128, 256, 4, 2)
    return (16, 64, 256, 4, 2), (16, 64, 256, 4, 2)


class PreparedSiTUExperts:
    def __init__(self, weights, *, tokens, top_k):
        self.weights, self.tokens, self.top_k = weights, tokens, top_k
        self.hidden, self.intermediate = weights.w2.shape[1], weights.w13.shape[1] // 2
        self.experts, self.rows = weights.w2.shape[0], tokens * top_k
        device = weights.w2.device
        self.native_mx = (
            not weights.nvfp4
            and device.type == "cuda"
            and (torch.cuda.get_device_capability(device) == (12, 0) or (torch.cuda.get_device_capability(device) == (12, 1) and tokens > 64))
            and self.hidden % 32 == 0
            and self.intermediate % 32 == 0
        )
        self.g1_tile, self.g2_tile = _gemm_tiles(tokens, weights.nvfp4, self.native_mx)
        self.bm, self.bn, self.bk, self.num_warps = self.g1_tile[:4]
        self.tasks1 = triton.cdiv(self.rows, self.g1_tile[0]) + self.experts
        self.tasks2 = triton.cdiv(self.rows, self.g2_tile[0]) + self.experts
        self.tasks = self.tasks1
        self.pack_gate_up = (
            self.native_mx
            and tokens >= 32
            and self.intermediate % 32 == 0
            and self.g1_tile[1] % 64 == 0
        )
        self.fuse_act_fp4_1152 = (weights.nvfp4 and self.intermediate == 1152)
        self.fuse_act_fp4 = (
            self.fuse_act_fp4_1152
            or (weights.nvfp4 and tokens <= 512 and self.intermediate % 16 == 0)
        )
        self.programs = {}
        self._declare()

    def _call(self, name, kernel, args, grid, **options):
        grid = (*grid, *((1,) * (3 - len(grid))))
        # Compiled forwards trace the kernel, never the process-local launch handle.
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            launch_triton(kernel, None, args, grid, **options)
        elif name not in self.programs:
            self.programs[name] = prepare_triton(kernel, args, grid, **options).compiled
        else:
            launch_triton(kernel, self.programs[name], args, grid, **options)

    def _declare(self):
        # Mock tensors compile each specialization without retaining example storage.
        mock = lambda dtype: MockTensor(dtype, (1,))
        self._execute(mock(torch.bfloat16), mock(torch.int32), mock(torch.float32), mock=mock)

    def _execute(self, source, ids, weights, mock=None):
        w, h, i, r = self.weights, self.hidden, self.intermediate, self.rows
        fp4 = w.nvfp4
        def empty(shape, dtype):
            return mock(dtype) if mock else torch.empty(shape, dtype=dtype, device=source.device)
        counts = empty((self.experts,), torch.int32)
        rows = empty((self.experts, r), torch.int32)
        valid = empty((r,), torch.uint8)
        bm1 = self.g1_tile[0]
        bm2 = self.g2_tile[0]
        te1, tb1 = (empty((self.tasks1,), torch.int32) for _ in range(2))
        self._call("clear", _clear, (counts, te1), (triton.cdiv(max(self.experts, self.tasks1), 256),),
                   E=self.experts, Tasks=self.tasks1, B=256)
        self._call("pack", _pack, (ids, counts, rows, valid, r), (triton.cdiv(r, 256),),
                   E=self.experts, Capacity=r, B=256)
        self._call("tasks1", _tasks, (counts, te1, tb1), (self.experts,), E=self.experts, BM=bm1,
                   BE=triton.next_power_of_2(self.experts), BT=triton.next_power_of_2(triton.cdiv(r, bm1)))
        if bm2 != bm1:
            te2, tb2 = (empty((self.tasks2,), torch.int32) for _ in range(2))
            self._call("clear_tasks2", _clear_tasks, (te2,), (triton.cdiv(self.tasks2, 256),),
                       Tasks=self.tasks2, B=256)
            self._call("tasks2", _tasks, (counts, te2, tb2), (self.experts,), E=self.experts, BM=bm2,
                       BE=triton.next_power_of_2(self.experts), BT=triton.next_power_of_2(triton.cdiv(r, bm2)))
        else:
            te2, tb2 = te1, tb1

        value = source
        q = s = outer = None
        for first, n, k, matrix, scales, gain, tile, te, tb, tasks in (
            (True, 2 * i, h, w.w13, w.s13, w.g13, self.g1_tile, te1, tb1, self.tasks1),
            (False, h, i, w.w2, w.s2, w.g2, self.g2_tile, te2, tb2, self.tasks2),
        ):
            label = "first" if first else "second"
            bm, bn, bk, nwarps, nstages = tile
            m = self.tokens if first else r
            if first or (not self.pack_gate_up and not self.fuse_act_fp4):
                q = empty((m, k // 2 if fp4 else k), torch.uint8 if fp4 else torch.float8_e4m3fn)
                s = empty((m, k // (16 if fp4 else 32)), torch.float8_e4m3fn if fp4 else torch.uint8)
                outer = empty((m,), torch.float32)
                if fp4 and k == 2304:
                    self._call(label + "_quant", _quantize_fp4_2304, (value, q, s, outer), (m,),
                               num_warps=4, enable_fp_fusion=False)
                else:
                    self._call(label + "_quant", _quantize, (value, q, s, outer), (m,),
                               K=k, FP4=fp4, B=triton.next_power_of_2(k), enable_fp_fusion=False)
            pack = first and self.pack_gate_up
            if pack:
                output = empty((r, i), torch.float8_e4m3fn)
                next_scales = empty((r, i // 32), torch.uint8)
            else:
                output = empty((r, n), torch.bfloat16)
                next_scales = None
            self._call(label + "_gemm", _gemm,
                       (q, s, outer, matrix, scales, gain, rows, counts, te, tb, output, next_scales, weights if pack else None),
                       (tasks, triton.cdiv(n, bn)), K=k, N=n, TopK=self.top_k, Capacity=r,
                       FIRST=first, FP4=fp4, NATIVE_MX=self.native_mx, PACK_GATE_UP=pack, E=self.experts,
                       BM=bm, BN=bn, BK=bk, num_warps=nwarps, num_stages=nstages, enable_fp_fusion=False)
            if pack:
                q, s = output, next_scales
            elif first and self.fuse_act_fp4:
                q = empty((r, i // 2), torch.uint8)
                s = empty((r, i // 16), torch.float8_e4m3fn)
                outer = empty((r,), torch.float32)
                if self.fuse_act_fp4_1152:
                    self._call("activate_quant", _activate_nvfp4_quant_1152, (output, weights, ids, q, s, outer), (r,),
                               num_warps=4, enable_fp_fusion=False)
                else:
                    self._call("activate_quant", _activate_nvfp4_quant, (output, weights, ids, q, s, outer), (r,),
                               I=i, B=triton.next_power_of_2(i), enable_fp_fusion=False)
            elif first:
                value = empty((r, i), torch.bfloat16)
                self._call("activate", _activate, (output, weights, ids, value), (r,),
                           I=i, B=triton.next_power_of_2(i), enable_fp_fusion=False)
        y_out = empty((self.tokens, h), torch.bfloat16)
        bh = 64 if self.tokens <= 4 else 256
        self._call("topk_reduce", _topk_reduce, (output, ids, y_out), (self.tokens, triton.cdiv(h, bh)),
                   H=h, TopK=self.top_k, BH=bh)
        if mock:
            return None
        return y_out

    def __call__(self, source, ids, weights):
        return self._execute(source, ids, weights)
