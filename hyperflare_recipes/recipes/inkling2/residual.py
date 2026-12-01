# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared FP32 attention-residual mixtures with fused downstream RMSNorm."""

import torch
import triton
import triton.language as tl

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.triton import launch_triton, prepare_triton


@triton.jit
def _mixture(Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8,
             Queries, Output0, Output1, Output2, Addend, STRIDES: tl.constexpr, HIDDEN: tl.constexpr,
             SOURCES: tl.constexpr, STREAMS: tl.constexpr, ADD: tl.constexpr, ADD_STRIDE: tl.constexpr,
             EPS: tl.constexpr, BLOCK: tl.constexpr):
    Sources = (Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8)
    Outputs = (Output0, Output1, Output2)
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    valid = columns < HIDDEN
    for stream in tl.static_range(STREAMS):
        query = tl.load(Queries + stream * HIDDEN + columns, valid, other=0.)
        maximum = tl.full((), -float('inf'), tl.float32)
        denominator = tl.full((), 0., tl.float32)
        mixture = tl.full((BLOCK,), 0., tl.float32)
        for source in tl.static_range(SOURCES):
            value = tl.load(Sources[source] + row * STRIDES[source] + columns, valid, other=0.).to(tl.float32)
            if ADD and source == SOURCES - 1:
                value += tl.load(Addend + row * ADD_STRIDE + columns, valid, other=0.).to(tl.float32)
            inverse = tl.rsqrt(tl.sum(value * value, 0) / HIDDEN + EPS)
            score = tl.sum(value * query, 0) * inverse
            peak = tl.maximum(maximum, score)
            rescale = tl.exp(maximum - peak)
            probability = tl.exp(score - peak)
            denominator = denominator * rescale + probability
            mixture = mixture * rescale + value * (inverse * probability)
            maximum = peak
        tl.store(Outputs[stream] + row * HIDDEN + columns, mixture / denominator, valid)


@triton.jit
def _mixture_norm(Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8,
                  Queries, Norm0, Norm1, Norm2, Output0, Output1, Output2, Addend,
                  STRIDES: tl.constexpr, HIDDEN: tl.constexpr, SOURCES: tl.constexpr,
                  STREAMS: tl.constexpr, ADD: tl.constexpr, ADD_STRIDE: tl.constexpr,
                  EPS: tl.constexpr, BLOCK: tl.constexpr):
    Sources = (Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8)
    Norms = (Norm0, Norm1, Norm2)
    Outputs = (Output0, Output1, Output2)
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    valid = columns < HIDDEN
    for stream in tl.static_range(STREAMS):
        query = tl.load(Queries + stream * HIDDEN + columns, valid, other=0.)
        maximum = tl.full((), -float('inf'), tl.float32)
        denominator = tl.full((), 0., tl.float32)
        mixture = tl.full((BLOCK,), 0., tl.float32)
        for source in tl.static_range(SOURCES):
            value = tl.load(Sources[source] + row * STRIDES[source] + columns, valid, other=0.).to(tl.float32)
            if ADD and source == SOURCES - 1:
                value += tl.load(Addend + row * ADD_STRIDE + columns, valid, other=0.).to(tl.float32)
            inverse = tl.rsqrt(tl.sum(value * value, 0) / HIDDEN + EPS)
            score = tl.sum(value * query, 0) * inverse
            peak = tl.maximum(maximum, score)
            rescale = tl.exp(maximum - peak)
            probability = tl.exp(score - peak)
            denominator = denominator * rescale + probability
            mixture = mixture * rescale + value * (inverse * probability)
            maximum = peak
        mixed = mixture / denominator
        out_inv = tl.rsqrt(tl.sum(mixed * mixed, 0) / HIDDEN + EPS)
        gamma = tl.load(Norms[stream] + columns, valid, other=0.).to(tl.float32)
        tl.store(Outputs[stream] + row * HIDDEN + columns, (mixed * out_inv * gamma).to(tl.bfloat16), valid)


@triton.jit
def _mixture_multi_2304(
    Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8,
    Queries, Output0, Output1, Output2, Addend,
    SOURCES: tl.constexpr, STREAMS: tl.constexpr, ADD: tl.constexpr, EPS: tl.constexpr,
):
    """Single-pass 2048+256 exact-width multi-stream attention-residual mix (loads each source once)."""
    Sources = (Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8)
    row = tl.program_id(0).to(tl.int64)
    c0 = tl.arange(0, 2048)
    c1 = tl.arange(0, 256)
    base = row * 2304

    q0_lo = tl.load(Queries + c0)
    q0_hi = tl.load(Queries + 2048 + c1)
    m0 = tl.full((), -float('inf'), tl.float32)
    d0 = tl.full((), 0., tl.float32)
    a0_lo = tl.zeros((2048,), dtype=tl.float32)
    a0_hi = tl.zeros((256,), dtype=tl.float32)

    if STREAMS >= 2:
        q1_lo = tl.load(Queries + 2304 + c0)
        q1_hi = tl.load(Queries + 2304 + 2048 + c1)
        m1 = tl.full((), -float('inf'), tl.float32)
        d1 = tl.full((), 0., tl.float32)
        a1_lo = tl.zeros((2048,), dtype=tl.float32)
        a1_hi = tl.zeros((256,), dtype=tl.float32)
    if STREAMS >= 3:
        q2_lo = tl.load(Queries + 4608 + c0)
        q2_hi = tl.load(Queries + 4608 + 2048 + c1)
        m2 = tl.full((), -float('inf'), tl.float32)
        d2 = tl.full((), 0., tl.float32)
        a2_lo = tl.zeros((2048,), dtype=tl.float32)
        a2_hi = tl.zeros((256,), dtype=tl.float32)

    for s in tl.static_range(SOURCES):
        v_lo = tl.load(Sources[s] + base + c0).to(tl.float32)
        v_hi = tl.load(Sources[s] + base + 2048 + c1).to(tl.float32)
        if ADD and s == SOURCES - 1:
            v_lo += tl.load(Addend + base + c0).to(tl.float32)
            v_hi += tl.load(Addend + base + 2048 + c1).to(tl.float32)
        ss = tl.sum(v_lo * v_lo, 0) + tl.sum(v_hi * v_hi, 0)
        inv = tl.rsqrt(ss * (1.0 / 2304.0) + EPS)

        sc0 = (tl.sum(v_lo * q0_lo, 0) + tl.sum(v_hi * q0_hi, 0)) * inv
        pk0 = tl.maximum(m0, sc0)
        rs0 = tl.exp(m0 - pk0)
        pr0 = tl.exp(sc0 - pk0)
        d0 = d0 * rs0 + pr0
        w0 = inv * pr0
        a0_lo = a0_lo * rs0 + v_lo * w0
        a0_hi = a0_hi * rs0 + v_hi * w0
        m0 = pk0

        if STREAMS >= 2:
            sc1 = (tl.sum(v_lo * q1_lo, 0) + tl.sum(v_hi * q1_hi, 0)) * inv
            pk1 = tl.maximum(m1, sc1)
            rs1 = tl.exp(m1 - pk1)
            pr1 = tl.exp(sc1 - pk1)
            d1 = d1 * rs1 + pr1
            w1 = inv * pr1
            a1_lo = a1_lo * rs1 + v_lo * w1
            a1_hi = a1_hi * rs1 + v_hi * w1
            m1 = pk1
        if STREAMS >= 3:
            sc2 = (tl.sum(v_lo * q2_lo, 0) + tl.sum(v_hi * q2_hi, 0)) * inv
            pk2 = tl.maximum(m2, sc2)
            rs2 = tl.exp(m2 - pk2)
            pr2 = tl.exp(sc2 - pk2)
            d2 = d2 * rs2 + pr2
            w2 = inv * pr2
            a2_lo = a2_lo * rs2 + v_lo * w2
            a2_hi = a2_hi * rs2 + v_hi * w2
            m2 = pk2

    inv_d0 = 1.0 / d0
    tl.store(Output0 + base + c0, a0_lo * inv_d0)
    tl.store(Output0 + base + 2048 + c1, a0_hi * inv_d0)
    if STREAMS >= 2:
        inv_d1 = 1.0 / d1
        tl.store(Output1 + base + c0, a1_lo * inv_d1)
        tl.store(Output1 + base + 2048 + c1, a1_hi * inv_d1)
    if STREAMS >= 3:
        inv_d2 = 1.0 / d2
        tl.store(Output2 + base + c0, a2_lo * inv_d2)
        tl.store(Output2 + base + 2048 + c1, a2_hi * inv_d2)


@triton.jit
def _mixture_norm_multi_2304(
    Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8,
    Queries, Norm0, Norm1, Norm2, Output0, Output1, Output2, Addend,
    SOURCES: tl.constexpr, STREAMS: tl.constexpr, ADD: tl.constexpr, EPS: tl.constexpr,
):
    """Single-pass 2048+256 exact-width multi-stream attention-residual mix + RMSNorm."""
    Sources = (Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8)
    row = tl.program_id(0).to(tl.int64)
    c0 = tl.arange(0, 2048)
    c1 = tl.arange(0, 256)
    base = row * 2304

    q0_lo = tl.load(Queries + c0)
    q0_hi = tl.load(Queries + 2048 + c1)
    m0 = tl.full((), -float('inf'), tl.float32)
    d0 = tl.full((), 0., tl.float32)
    a0_lo = tl.zeros((2048,), dtype=tl.float32)
    a0_hi = tl.zeros((256,), dtype=tl.float32)

    if STREAMS >= 2:
        q1_lo = tl.load(Queries + 2304 + c0)
        q1_hi = tl.load(Queries + 2304 + 2048 + c1)
        m1 = tl.full((), -float('inf'), tl.float32)
        d1 = tl.full((), 0., tl.float32)
        a1_lo = tl.zeros((2048,), dtype=tl.float32)
        a1_hi = tl.zeros((256,), dtype=tl.float32)
    if STREAMS >= 3:
        q2_lo = tl.load(Queries + 4608 + c0)
        q2_hi = tl.load(Queries + 4608 + 2048 + c1)
        m2 = tl.full((), -float('inf'), tl.float32)
        d2 = tl.full((), 0., tl.float32)
        a2_lo = tl.zeros((2048,), dtype=tl.float32)
        a2_hi = tl.zeros((256,), dtype=tl.float32)

    for s in tl.static_range(SOURCES):
        v_lo = tl.load(Sources[s] + base + c0).to(tl.float32)
        v_hi = tl.load(Sources[s] + base + 2048 + c1).to(tl.float32)
        if ADD and s == SOURCES - 1:
            v_lo += tl.load(Addend + base + c0).to(tl.float32)
            v_hi += tl.load(Addend + base + 2048 + c1).to(tl.float32)
        ss = tl.sum(v_lo * v_lo, 0) + tl.sum(v_hi * v_hi, 0)
        inv = tl.rsqrt(ss * (1.0 / 2304.0) + EPS)

        sc0 = (tl.sum(v_lo * q0_lo, 0) + tl.sum(v_hi * q0_hi, 0)) * inv
        pk0 = tl.maximum(m0, sc0)
        rs0 = tl.exp(m0 - pk0)
        pr0 = tl.exp(sc0 - pk0)
        d0 = d0 * rs0 + pr0
        w0 = inv * pr0
        a0_lo = a0_lo * rs0 + v_lo * w0
        a0_hi = a0_hi * rs0 + v_hi * w0
        m0 = pk0

        if STREAMS >= 2:
            sc1 = (tl.sum(v_lo * q1_lo, 0) + tl.sum(v_hi * q1_hi, 0)) * inv
            pk1 = tl.maximum(m1, sc1)
            rs1 = tl.exp(m1 - pk1)
            pr1 = tl.exp(sc1 - pk1)
            d1 = d1 * rs1 + pr1
            w1 = inv * pr1
            a1_lo = a1_lo * rs1 + v_lo * w1
            a1_hi = a1_hi * rs1 + v_hi * w1
            m1 = pk1
        if STREAMS >= 3:
            sc2 = (tl.sum(v_lo * q2_lo, 0) + tl.sum(v_hi * q2_hi, 0)) * inv
            pk2 = tl.maximum(m2, sc2)
            rs2 = tl.exp(m2 - pk2)
            pr2 = tl.exp(sc2 - pk2)
            d2 = d2 * rs2 + pr2
            w2 = inv * pr2
            a2_lo = a2_lo * rs2 + v_lo * w2
            a2_hi = a2_hi * rs2 + v_hi * w2
            m2 = pk2

    inv_d0 = 1.0 / d0
    x0_lo, x0_hi = a0_lo * inv_d0, a0_hi * inv_d0
    o_inv0 = tl.rsqrt((tl.sum(x0_lo * x0_lo, 0) + tl.sum(x0_hi * x0_hi, 0)) * (1.0 / 2304.0) + EPS)
    tl.store(Output0 + base + c0, (x0_lo * o_inv0 * tl.load(Norm0 + c0).to(tl.float32)).to(tl.bfloat16))
    tl.store(Output0 + base + 2048 + c1, (x0_hi * o_inv0 * tl.load(Norm0 + 2048 + c1).to(tl.float32)).to(tl.bfloat16))
    if STREAMS >= 2:
        inv_d1 = 1.0 / d1
        x1_lo, x1_hi = a1_lo * inv_d1, a1_hi * inv_d1
        o_inv1 = tl.rsqrt((tl.sum(x1_lo * x1_lo, 0) + tl.sum(x1_hi * x1_hi, 0)) * (1.0 / 2304.0) + EPS)
        tl.store(Output1 + base + c0, (x1_lo * o_inv1 * tl.load(Norm1 + c0).to(tl.float32)).to(tl.bfloat16))
        tl.store(Output1 + base + 2048 + c1, (x1_hi * o_inv1 * tl.load(Norm1 + 2048 + c1).to(tl.float32)).to(tl.bfloat16))
    if STREAMS >= 3:
        inv_d2 = 1.0 / d2
        x2_lo, x2_hi = a2_lo * inv_d2, a2_hi * inv_d2
        o_inv2 = tl.rsqrt((tl.sum(x2_lo * x2_lo, 0) + tl.sum(x2_hi * x2_hi, 0)) * (1.0 / 2304.0) + EPS)
        tl.store(Output2 + base + c0, (x2_lo * o_inv2 * tl.load(Norm2 + c0).to(tl.float32)).to(tl.bfloat16))
        tl.store(Output2 + base + 2048 + c1, (x2_hi * o_inv2 * tl.load(Norm2 + 2048 + c1).to(tl.float32)).to(tl.bfloat16))


class PreparedResidualMix:
    def __init__(self, source, queries, norms, *, sources, eps, session, name, addend=False, examples=None):
        del session, name
        if not 1 <= sources <= 9 or not 1 <= len(norms) <= 3:
            raise ValueError('attention-residual mixtures require one to nine sources and one to three output streams')
        if queries.dtype != torch.float32 or queries.shape != (len(norms), source.shape[1]):
            raise ValueError('attention-residual queries must contain one FP32 row per output stream')
        self.queries, self.norms, self.sources = queries, tuple(norms), sources
        self.eps, self.streams, self.addend = eps, len(norms), addend
        self.tokens, self.hidden = source.shape
        self._fast_2304 = (self.hidden == 2304 and self.streams > 1 and source.stride(0) == 2304 and source.is_cuda)
        declarations = {} if examples is None else examples
        mixtures = tuple(declaration_tensor(declarations, f"inkling.residual.mixture{index}",
            tuple(source.shape), torch.float32, source.device) for index in range(self.streams))
        outputs = tuple(declaration_tensor(declarations, f"inkling.residual.output{index}",
            tuple(source.shape), torch.bfloat16, source.device) for index in range(self.streams))
        arguments = ((source,) * 9 + (queries,) + mixtures
                     + (mixtures[0],) * (3 - self.streams) + (source,))
        norm_args = self.norms + (self.norms[0],) * (3 - self.streams)
        out_args = outputs + (outputs[0],) * (3 - self.streams)
        fused_args = (source,) * 9 + (queries,) + norm_args + out_args + (source,)
        if self._fast_2304:
            self.options = dict(SOURCES=sources, STREAMS=self.streams, ADD=addend, EPS=eps,
                                num_warps=8, enable_fp_fusion=False)
            self._mix_fn, self._fused_fn = _mixture_multi_2304, _mixture_norm_multi_2304
        else:
            self.options = dict(HIDDEN=self.hidden, SOURCES=sources, STREAMS=self.streams, ADD=addend,
                ADD_STRIDE=source.stride(0), EPS=eps, BLOCK=triton.next_power_of_2(self.hidden),
                STRIDES=(source.stride(0),) * sources, num_warps=8, enable_fp_fusion=False)
            self._mix_fn, self._fused_fn = _mixture, _mixture_norm
        self.compiled = prepare_triton(self._mix_fn, arguments, (self.tokens, 1, 1), **self.options).compiled
        self.fused_compiled = prepare_triton(
            self._fused_fn, fused_args, (self.tokens, 1, 1), **self.options
        ).compiled

    def mix(self, sources, *, addend=None):
        if len(sources) != self.sources:
            raise ValueError('attention-residual source count differs from the prepared layer')
        if (addend is not None) != self.addend:
            raise ValueError('attention-residual addend differs from the prepared layer')
        output = tuple(torch.empty((self.tokens, self.hidden), dtype=torch.float32,
            device=sources[0].device) for _ in range(self.streams))
        arguments = (sources + (sources[0],) * (9 - self.sources) + (self.queries,) + output
                     + (output[0],) * (3 - self.streams) + (sources[0] if addend is None else addend,))
        launch_triton(self._mix_fn, self.compiled,
            arguments, (self.tokens, 1, 1), **self.options)
        return output

    def __call__(self, sources, *, addend=None):
        if len(sources) != self.sources:
            raise ValueError('attention-residual source count differs from the prepared layer')
        if (addend is not None) != self.addend:
            raise ValueError('attention-residual addend differs from the prepared layer')
        outputs = tuple(torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16,
            device=sources[0].device) for _ in range(self.streams))
        norm_args = self.norms + (self.norms[0],) * (3 - self.streams)
        out_args = outputs + (outputs[0],) * (3 - self.streams)
        arguments = (sources + (sources[0],) * (9 - self.sources) + (self.queries,)
                     + norm_args + out_args + (sources[0] if addend is None else addend,))
        launch_triton(self._fused_fn, self.fused_compiled, arguments, (self.tokens, 1, 1), **self.options)
        return outputs
