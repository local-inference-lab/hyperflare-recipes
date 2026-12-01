# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared recurrent corrections for sequential draws from parallel draft logits."""

import torch
import triton
import triton.language as tl

from torch.fx.experimental.proxy_tensor import get_proxy_mode
from ignition.preparation.triton import launch_triton, prepare_triton

from .embedding import PreparedEmbedding
from .linear import UnquantizedProjection, prepare_projection


@triton.jit
def _recurrent_gate_kernel(
    Dyn, Fix, Bias, StateIn, StateOut, LatentOut,
    RANK: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    m = c < RANK
    base3 = row * (3 * RANK)
    g_raw = (tl.load(Dyn + base3 + c, mask=m, other=0.0)
             + (tl.load(Fix + base3 + c, mask=m, other=0.0) + tl.load(Bias + c, mask=m, other=0.0))).to(tl.bfloat16).to(tl.float32)
    u_raw = (tl.load(Dyn + base3 + RANK + c, mask=m, other=0.0)
             + (tl.load(Fix + base3 + RANK + c, mask=m, other=0.0) + tl.load(Bias + RANK + c, mask=m, other=0.0))).to(tl.bfloat16).to(tl.float32)
    o_raw = (tl.load(Dyn + base3 + 2 * RANK + c, mask=m, other=0.0)
             + (tl.load(Fix + base3 + 2 * RANK + c, mask=m, other=0.0) + tl.load(Bias + 2 * RANK + c, mask=m, other=0.0))).to(tl.bfloat16).to(tl.float32)
    gate = (1.0 / (1.0 + tl.extra.cuda.libdevice.exp(-g_raw))).to(tl.bfloat16).to(tl.float32)
    cand = tl.extra.cuda.libdevice.tanh(u_raw).to(tl.bfloat16).to(tl.float32)
    st = tl.load(StateIn + row * RANK + c, mask=m, other=0.0).to(tl.float32)
    keep = (gate * st).to(tl.bfloat16).to(tl.float32)
    upd = ((1.0 - gate).to(tl.bfloat16).to(tl.float32) * cand).to(tl.bfloat16).to(tl.float32)
    new_st = (keep + upd).to(tl.bfloat16)
    lat = tl.extra.cuda.libdevice.tanh(o_raw).to(tl.bfloat16)
    tl.store(StateOut + row * RANK + c, new_st, mask=m)
    tl.store(LatentOut + row * RANK + c, lat, mask=m)


@triton.jit
def _corrected_logits_kernel(
    Base, Corr, Out,
    BASE_STRIDE0, OUT_STRIDE0,
    WIDTH: tl.constexpr, SOFTCAP: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = col < WIDTH
    b = tl.load(Base + row * BASE_STRIDE0 + col, mask=m, other=0.0).to(tl.float32)
    c = tl.load(Corr + row * WIDTH + col, mask=m, other=0.0).to(tl.float32)
    summed = (b + c).to(tl.bfloat16).to(tl.float32)
    capped = (SOFTCAP * tl.extra.cuda.libdevice.tanh(summed / SOFTCAP)).to(tl.bfloat16)
    tl.store(Out + row * OUT_STRIDE0 + col, capped, mask=m)


def recurrent_gate(raw, state):
    """Round each gate, product, and state update to checkpoint BF16 precision."""
    gate, candidate, output = raw.bfloat16().chunk(3, -1)
    gate = gate.float().sigmoid().bfloat16()
    candidate = candidate.float().tanh().bfloat16()
    keep = (gate.float() * state.float()).bfloat16()
    update = ((1. - gate.float()).bfloat16().float() * candidate.float()).bfloat16()
    state = (keep.float() + update.float()).bfloat16()
    return state, output.float().tanh().bfloat16()


def corrected_logits(base, correction, softcap):
    """Add BF16 logits before applying the FP32 softcap and BF16 output rounding."""
    summed = (base.float() + correction.float()).bfloat16().float()
    return (softcap * (summed / softcap).tanh()).bfloat16()


class PreparedRecurrentProposalHead:
    """Keep recurrence state inside one block while retaining its actual sampled q."""

    def __init__(self, weights, tokens, *, session, name, workspace=None):
        rows, device = tokens.numel(), tokens.device
        rank = weights.embedding.shape[1]
        hidden = weights.context_weight.shape[1] // 2
        self.rows, self.rank, self.softcap = rows, rank, weights.softcap
        self.context_bias = weights.bias
        embedding = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)
        dynamic = torch.empty((rows, 2 * rank), dtype=torch.bfloat16, device=device)
        context = torch.empty((rows, 2 * hidden), dtype=torch.bfloat16, device=device)
        raw = torch.empty((rows, 3 * rank), dtype=torch.float32, device=device)
        head_rows = weights.head.shape[0] if isinstance(weights.head, torch.Tensor) else weights.head.out_features
        self.head_rows = head_rows
        correction = torch.empty((rows, head_rows), dtype=torch.bfloat16, device=device)
        self.embed = PreparedEmbedding(weights.embedding, tokens, embedding,
            session=session, name=name + ".embedding").functional(session=session, dynamic_inputs=True)
        self.context = UnquantizedProjection(context, weights.context_weight, raw,
            session=session, name=name + ".context").functional(session=session)
        self.dynamic = UnquantizedProjection(dynamic, weights.state_weight, raw,
            session=session, name=name + ".dynamic").functional(session=session)
        self.output = prepare_projection(embedding, weights.head, correction,
            bias=weights.head_bias, session=session, name=name + ".output", workspace=workspace).functional(session=session)
        self._use_fused_triton = device.type == "cuda"
        self._gate_compiled = self._corr_compiled = None
        if self._use_fused_triton:
            rblock = triton.next_power_of_2(rank)
            self._gate_grid = (rows, 1, 1)
            self._gate_opts = dict(RANK=rank, BLOCK=rblock, num_warps=4, enable_fp_fusion=False)
            self._gate_compiled = prepare_triton(
                _recurrent_gate_kernel,
                (raw, torch.empty_like(raw), weights.bias, embedding, torch.empty_like(embedding), torch.empty_like(embedding)),
                self._gate_grid, **self._gate_opts,
            ).compiled
            cblock = 1024
            self._corr_grid = (rows, triton.cdiv(head_rows, cblock), 1)
            self._corr_opts = dict(WIDTH=head_rows, SOFTCAP=float(self.softcap), BLOCK=cblock, num_warps=8, enable_fp_fusion=False)
            self._corr_compiled = prepare_triton(
                _corrected_logits_kernel,
                (torch.empty_like(correction), correction, torch.empty_like(correction), head_rows, head_rows),
                self._corr_grid, **self._corr_opts,
            ).compiled

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.endswith("_compiled")}

    def begin(self, hidden):
        return torch.zeros((hidden.shape[0], self.rank), dtype=torch.bfloat16, device=hidden.device)

    def step(self, state, previous, hidden, context, base, *, out=None):
        fixed = self.context(torch.cat((hidden, context), -1))
        dynamic = self.dynamic(torch.cat((state, self.embed(token_ids=previous)), -1))
        if self._use_fused_triton:
            new_state = torch.empty_like(state)
            latent = torch.empty_like(state)
            gate_compiled = None if torch.compiler.is_compiling() or get_proxy_mode() is not None else self._gate_compiled
            launch_triton(
                _recurrent_gate_kernel, gate_compiled,
                (dynamic, fixed, self.context_bias, state, new_state, latent),
                self._gate_grid, **self._gate_opts,
            )
            state = new_state
        else:
            state, latent = recurrent_gate(dynamic + (fixed + self.context_bias), state)
        corr = self.output(latent)
        if (
            self._use_fused_triton
            and base is not None
            and base.stride(1) == 1
            and (out is None or out.stride(1) == 1)
        ):
            dst = torch.empty_like(corr) if out is None else out
            corr_compiled = None if torch.compiler.is_compiling() or get_proxy_mode() is not None else self._corr_compiled
            launch_triton(
                _corrected_logits_kernel, corr_compiled,
                (base, corr, dst, base.stride(0), dst.stride(0)),
                self._corr_grid, **self._corr_opts,
            )
            return state, dst
        res = corrected_logits(base, corr, self.softcap)
        if out is not None:
            out.copy_(res)
            return state, out
        return state, res
