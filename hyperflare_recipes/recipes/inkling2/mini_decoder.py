# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Mini layer visits and cross-pass message execution with independent cache histories."""

from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import PreparedAllGather, PreparedChunkedAllReduce
from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm
from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts
from ignition.preparation.examples import declaration_tensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from ignition.preparation.triton import launch_triton, prepare_triton

from .attention import _page_slots
from .pool import KV_DTYPE
from .decoder import PreparedDecoder, PreparedLayer, ResidualState, reduction_dtype
from .loop import PreparedCrossPassRouter, PreparedMessageGate, PreparedSharedQKVNormCat
from .residual import PreparedResidualMix
from .vocabulary import PreparedLogits, embedding_rows


def _launch_compiled(owner, attr, kernel, args, grid, **options):
    # Compiled forwards trace the kernel, never the process-local Triton handle.
    compiled = None if torch.compiler.is_compiling() or get_proxy_mode() is not None else getattr(owner, attr)
    launch_triton(kernel, compiled, args, grid, **options)


@triton.jit
def _residual_add2_kernel(A, B, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + offs, (a + b).to(tl.bfloat16), mask=mask)


@triton.jit
def _residual_add3_kernel(A, B, C, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)
    c = tl.load(C + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + offs, ((a + b) + c).to(tl.bfloat16), mask=mask)


@triton.jit
def _fused_layer_commit_kernel(
    PK, XK, HK,
    PV, XV, HV,
    PA, XA, HA,
    PM, XM, HM,
    KeyRings, ValRings, KeyClipped, ValNormed,
    Starts, QueryStarts, Slots, Counts,
    TOKENS: tl.constexpr, KV_CH: tl.constexpr, H_CH: tl.constexpr,
    XKS: tl.constexpr, XVS: tl.constexpr, XAS: tl.constexpr, XMS: tl.constexpr,
    HKS0: tl.constexpr, HKS1: tl.constexpr, HVS0: tl.constexpr, HVS1: tl.constexpr,
    HAS0: tl.constexpr, HAS1: tl.constexpr, HMS0: tl.constexpr, HMS1: tl.constexpr,
    IS_LOCAL: tl.constexpr, RING_LEN: tl.constexpr, RING_ROW_STRIDE: tl.constexpr, RETAIN_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-launch verify commit for K/V, attention, and MLP convolutions and local KV rings."""
    req = tl.program_id(0).to(tl.int64)
    kind = tl.program_id(1)
    blk = tl.program_id(2).to(tl.int64)

    count = tl.load(Counts + req).to(tl.int64)
    slot = tl.load(Slots + req).to(tl.int64)
    if count <= 0 or slot < 0:
        return
    start = tl.load(Starts + req).to(tl.int64)
    begin = tl.load(QueryStarts + req).to(tl.int64)

    if kind < 4:
        ch_base = blk * BLOCK + tl.arange(0, BLOCK)
        if kind == 0:
            if blk * BLOCK >= KV_CH:
                return
            mask = ch_base < KV_CH
            for lag in tl.static_range(3):
                rel = count - 3 + lag
                tok = begin + rel
                fb = rel >= 0
                val = tl.load(XK + tok * XKS + ch_base, mask & fb & (tok < TOKENS), other=0)
                old = tl.load(PK + (req * 3 + 3 + rel) * KV_CH + ch_base, mask & ~fb, other=0)
                out = tl.where(start + rel >= 0, tl.where(fb, val, old), 0.)
                tl.store(HK + slot * HKS0 + lag * HKS1 + ch_base, out, mask)
        elif kind == 1:
            if blk * BLOCK >= KV_CH:
                return
            mask = ch_base < KV_CH
            for lag in tl.static_range(3):
                rel = count - 3 + lag
                tok = begin + rel
                fb = rel >= 0
                val = tl.load(XV + tok * XVS + ch_base, mask & fb & (tok < TOKENS), other=0)
                old = tl.load(PV + (req * 3 + 3 + rel) * KV_CH + ch_base, mask & ~fb, other=0)
                out = tl.where(start + rel >= 0, tl.where(fb, val, old), 0.)
                tl.store(HV + slot * HVS0 + lag * HVS1 + ch_base, out, mask)
        elif kind == 2:
            if blk * BLOCK >= H_CH:
                return
            mask = ch_base < H_CH
            for lag in tl.static_range(3):
                rel = count - 3 + lag
                tok = begin + rel
                fb = rel >= 0
                val = tl.load(XA + tok * XAS + ch_base, mask & fb & (tok < TOKENS), other=0)
                old = tl.load(PA + (req * 3 + 3 + rel) * H_CH + ch_base, mask & ~fb, other=0)
                out = tl.where(start + rel >= 0, tl.where(fb, val, old), 0.)
                tl.store(HA + slot * HAS0 + lag * HAS1 + ch_base, out, mask)
        else:
            if blk * BLOCK >= H_CH:
                return
            mask = ch_base < H_CH
            for lag in tl.static_range(3):
                rel = count - 3 + lag
                tok = begin + rel
                fb = rel >= 0
                val = tl.load(XM + tok * XMS + ch_base, mask & fb & (tok < TOKENS), other=0)
                old = tl.load(PM + (req * 3 + 3 + rel) * H_CH + ch_base, mask & ~fb, other=0)
                out = tl.where(start + rel >= 0, tl.where(fb, val, old), 0.)
                tl.store(HM + slot * HMS0 + lag * HMS1 + ch_base, out, mask)
    elif IS_LOCAL:
        if blk >= RETAIN_W:
            return
        offset = tl.maximum(count - RING_LEN, 0)
        k_idx = offset + blk
        if k_idx >= count:
            return
        pos = start + k_idx
        rslot = pos % RING_LEN
        tok_idx = tl.minimum(tl.maximum(begin + k_idx, 0), TOKENS - 1)
        ring_base = slot * RING_ROW_STRIDE + rslot * KV_CH
        for c_off in tl.static_range(0, KV_CH, BLOCK):
            cols = c_off + tl.arange(0, BLOCK)
            m = cols < KV_CH
            k_bf = tl.load(KeyClipped + tok_idx * KV_CH + cols, mask=m, other=0.0).to(tl.float32)
            v_bf = tl.load(ValNormed + tok_idx * KV_CH + cols, mask=m, other=0.0).to(tl.float32)
            tl.store(KeyRings + ring_base + cols, tl.minimum(tl.maximum(k_bf, -448.0), 448.0).to(tl.float8e4nv), mask=m)
            tl.store(ValRings + ring_base + cols, tl.minimum(tl.maximum(v_bf, -448.0), 448.0).to(tl.float8e4nv), mask=m)


class _PreparedResidualAdd:
    """Bit-exact FP32-accumulated BF16 2-way and 3-way residual sum in a single Triton launch."""

    def __init__(self, tokens: int, hidden: int, device, examples=None):
        self.tokens, self.hidden = tokens, hidden
        n = tokens * hidden
        block = 256 if tokens <= 64 else 1024
        warps = 4 if tokens <= 64 else 8
        self._grid = (triton.cdiv(n, block), 1, 1)
        self._opts = dict(N=n, BLOCK=block, num_warps=warps, enable_fp_fusion=False)
        decls = {} if examples is None else examples
        a = declaration_tensor(decls, "inkling.mini.res_a", (tokens, hidden), torch.bfloat16, device)
        b = declaration_tensor(decls, "inkling.mini.res_b", (tokens, hidden), torch.bfloat16, device)
        c = declaration_tensor(decls, "inkling.mini.res_c", (tokens, hidden), torch.bfloat16, device)
        out = declaration_tensor(decls, "inkling.mini.res_out", (tokens, hidden), torch.bfloat16, device)
        self._add2_compiled = prepare_triton(_residual_add2_kernel, (a, b, out), self._grid, **self._opts).compiled
        self._add3_compiled = prepare_triton(_residual_add3_kernel, (a, b, c, out), self._grid, **self._opts).compiled

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.endswith("_compiled")}

    def add2(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        out = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=a.device)
        _launch_compiled(self, "_add2_compiled", _residual_add2_kernel, (a, b, out), self._grid, **self._opts)
        return out

    def add3(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        out = torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=a.device)
        _launch_compiled(self, "_add3_compiled", _residual_add3_kernel, (a, b, c, out), self._grid, **self._opts)
        return out


class PreparedLoopLayer(PreparedLayer):
    def __init__(self, layer, weights, text, pool, metadata, reduction, reduction_dtype, *, mode, tokens,
                 session, workspace, name, examples=None, cache_layer=None, messages=False,
                 core_offset=0, num_cross_pass_streams=0, single_rank=False, residual_add=None):
        self.single_rank = single_rank
        self.residual_add = residual_add
        self._use_residual_add = residual_add is not None
        super().__init__(layer, weights, text, pool, metadata, reduction, reduction_dtype,
            mode=mode, tokens=tokens, session=session, workspace=workspace, name=name,
            examples=examples, cache_layer=cache_layer,
            attention_output_dtype=torch.bfloat16 if single_rank else torch.float32)
        self.gates = None
        self.shared_qkv_cat = None
        if messages:
            norms = weights.input_norms if len(weights.input_norms) == 3 else weights.input_norms * 3
            base = 4 * core_offset
            ctrl = weights.controllers
            self.gates = tuple(PreparedMessageGate(gate_w, norm_w, stream_idx=base + i,
                num_streams=num_cross_pass_streams, tokens=tokens, hidden=text.hidden, eps=text.eps,
                examples=examples) for i, (gate_w, norm_w) in enumerate(
                zip((ctrl.q, ctrl.k, ctrl.v, ctrl.mlp), (*norms, weights.mlp_norm), strict=True)))
            if len(weights.input_norms) == 1:
                self.shared_qkv_cat = PreparedSharedQKVNormCat(weights.input_norms[0],
                    base_stream=base, num_streams=num_cross_pass_streams, tokens=tokens,
                    hidden=text.hidden, eps=text.eps, device=weights.router.device, examples=examples)
        self._commit_compiled = None
        device = weights.router.device
        self._use_fused_commit = (
            mode == "verify" and device.type == "cuda"
            and self.attention.key_convolution.width == 4
            and self.attention.value_convolution.width == 4
            and self.attention_convolution.width == 4
            and self.mlp_convolution.width == 4
        )
        if self._use_fused_commit:
            decls = {} if examples is None else examples
            reqs = metadata.lengths.numel()
            kv_ch = self.attention.kv_heads * self.attention.dim
            h_ch = text.hidden
            is_local = self.attention.local
            retain_w = min(metadata.max_query_tokens, self.attention.ring) if is_local else 1
            num_kinds = 5 if is_local else 4
            n_blks = max(triton.cdiv(h_ch, 128), retain_w)
            self._commit_grid = (reqs, num_kinds, n_blks)
            xks, xvs = self.attention._kv_strides
            hk = self.attention.key_convolution.history
            hv = self.attention.value_convolution.history
            ha = self.attention_convolution.history
            hm = self.mlp_convolution.history
            kr = self.attention.cache.key_rings.view(KV_DTYPE) if is_local else self.attention.cache.key
            vr = self.attention.cache.value_rings.view(KV_DTYPE) if is_local else self.attention.cache.value
            self._commit_opts = dict(
                TOKENS=tokens, KV_CH=kv_ch, H_CH=h_ch,
                XKS=xks, XVS=xvs, XAS=h_ch, XMS=h_ch,
                HKS0=hk.stride(0), HKS1=hk.stride(1),
                HVS0=hv.stride(0), HVS1=hv.stride(1),
                HAS0=ha.stride(0), HAS1=ha.stride(1),
                HMS0=hm.stride(0), HMS1=hm.stride(1),
                IS_LOCAL=is_local,
                RING_LEN=self.attention.ring if is_local else 1,
                RING_ROW_STRIDE=self.attention.cache.key_rings.stride(0) if is_local else 1,
                RETAIN_W=retain_w,
                BLOCK=128, num_warps=4, enable_fp_fusion=False,
            )
            pk_ex = declaration_tensor(decls, "inkling.mini.commit_pk", (reqs, 3, kv_ch), torch.bfloat16, device)
            pv_ex = declaration_tensor(decls, "inkling.mini.commit_pv", (reqs, 3, kv_ch), torch.bfloat16, device)
            pa_ex = declaration_tensor(decls, "inkling.mini.commit_pa", (reqs, 3, h_ch), torch.bfloat16, device)
            pm_ex = declaration_tensor(decls, "inkling.mini.commit_pm", (reqs, 3, h_ch), torch.bfloat16, device)
            proj_exs = [declaration_tensor(decls, f"inkling.attention.projection{i}", (tokens, w), torch.bfloat16, device)
                        for i, w in enumerate(self.attention.columns.widths())]
            p_ex = self.attention.columns.split(proj_exs)
            xa_ex = declaration_tensor(decls, "inkling.mini.commit_xa", (tokens, h_ch), torch.bfloat16, device)
            xm_ex = declaration_tensor(decls, "inkling.mini.commit_xm", (tokens, h_ch), torch.bfloat16, device)
            kc_ex = declaration_tensor(decls, "inkling.mini.commit_kc", (tokens, self.attention.kv_heads, self.attention.dim), torch.bfloat16, device)
            vn_ex = declaration_tensor(decls, "inkling.mini.commit_vn", (tokens, self.attention.kv_heads, self.attention.dim), torch.bfloat16, device)
            cnt_ex = declaration_tensor(decls, "inkling.mini.commit_cnt", (reqs,), torch.int32, device)
            self._commit_rings = (kr, vr)
            self._commit_hists = (hk, hv, ha, hm)
            self._commit_compiled = prepare_triton(
                _fused_layer_commit_kernel,
                (pk_ex, p_ex["key"], hk, pv_ex, p_ex["value"], hv,
                 pa_ex, xa_ex, ha, pm_ex, xm_ex, hm,
                 kr, vr, kc_ex, vn_ex,
                 metadata.starts, metadata.query_start_loc, metadata.state_rows, cnt_ex),
                self._commit_grid, **self._commit_opts,
            ).compiled

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.endswith("_compiled")}

    def _build_experts(self, source, weights, routes, *, tokens, mode, session, workspace, name, example):
        del source, routes, mode, session, workspace, name, example
        return PreparedSiTUExperts(weights.experts, tokens=tokens, top_k=self.text.experts_per_token)

    def forward(self, state, metadata, cross_pass=None, *, global_cache=None):
        t, m = self.text, metadata
        if cross_pass is None:
            streams = (tuple(norm(state.partial) for norm in self.input_norms) if self.input_mix is None
                       else self.input_mix((*state.blocks, state.partial)))
        else:
            n0, n1, probs = cross_pass
            dests = self.input_mix.mix((*state.blocks, state.partial))
            if self.shared_qkv_cat is not None:
                h = dests[0]
                cat_q, cat_k, cat_v = self.shared_qkv_cat(h, n0, n1, probs)
                if self.shared_qkv_cat.use_fused_mix:
                    streams = self.shared_qkv_cat.mix_qkv(
                        h, n0, n1, probs,
                        self.gates[0].compute_fg(cat_q),
                        self.gates[1].compute_fg(cat_k),
                        self.gates[2].compute_fg(cat_v),
                    )
                else:
                    streams = (
                        self.gates[0].apply_with_cat(h, cat_q, n0, n1, probs),
                        self.gates[1].apply_with_cat(h, cat_k, n0, n1, probs),
                        self.gates[2].apply_with_cat(h, cat_v, n0, n1, probs),
                    )
            else:
                streams = tuple(gate(dest, n0, n1, probs)
                                for gate, dest in zip(self.gates[:3], dests, strict=True))
        _, attention_partial, attention_values = self.attention.attend(streams, m, global_cache=global_cache)
        if self.single_rank:
            attention_raw = attention_partial if attention_partial.dtype == torch.bfloat16 else attention_partial.to(torch.bfloat16)
        else:
            attention_raw = self.reduction(attention_partial.to(self.reduction_dtype)).to(torch.bfloat16)
        attention, attention_previous = self.attention_convolution(attention_raw, m, commit=self.mode != "verify")
        sources = (*state.blocks, state.partial, attention) if self.layer % t.residual_block == 0 else (*state.blocks, state.partial)
        options = {} if self.layer % t.residual_block == 0 else dict(addend=attention)
        if cross_pass is None:
            mlp_input = self.mlp_mix(sources, **options)[0]
        else:
            n0, n1, probs = cross_pass
            mlp_input = self.gates[3](self.mlp_mix.mix(sources, **options)[0], n0, n1, probs)
        routes = self.router(self.router_projection(mlp_input.to(self.router_dtype)), num_valid_tokens=m.live_counts[:1])
        expert_partial = self.experts(mlp_input, routes.ids, routes.weights)
        if self.single_rank:
            mlp_raw = expert_partial if expert_partial.dtype == torch.bfloat16 else expert_partial.to(torch.bfloat16)
        else:
            mlp_raw = self.reduction(expert_partial.to(self.reduction_dtype)).to(torch.bfloat16)
        mlp, mlp_previous = self.mlp_convolution(mlp_raw, m, commit=self.mode != "verify")
        records = (attention_values, attention_previous, attention_raw, mlp_previous, mlp_raw)
        if self.layer % t.residual_block == 0:
            next_partial = (self.residual_add.add2(attention, mlp) if self._use_residual_add
                            else (attention.float() + mlp.float()).to(torch.bfloat16))
            state = ResidualState((*state.blocks, state.partial), next_partial)
        else:
            next_partial = (self.residual_add.add3(state.partial, attention, mlp) if self._use_residual_add
                            else (state.partial.float() + attention.float() + mlp.float()).to(torch.bfloat16))
            state = ResidualState(state.blocks, next_partial)
        return state, records

    def commit(self, records, counts, metadata):
        if self._use_fused_commit:
            v, attention_previous, attention_raw, mlp_previous, mlp_raw = records
            hk, hv, ha, hm = self._commit_hists
            kr, vr = self._commit_rings
            cnt = counts if counts.dtype == torch.int32 else counts.int()
            _launch_compiled(
                self, "_commit_compiled", _fused_layer_commit_kernel,
                (v["key_previous"], v["key_raw"], hk,
                 v["value_previous"], v["value_raw"], hv,
                 attention_previous, attention_raw, ha,
                 mlp_previous, mlp_raw, hm,
                 kr, vr, v["key"], v["value"],
                 metadata.starts, metadata.query_start_loc, metadata.state_rows, cnt),
                self._commit_grid, **self._commit_opts,
            )
            return
        super().commit(records, counts, metadata)


class PreparedLoopDecoder(PreparedDecoder):
    def __init__(self, weights, tables, scratch, metadata, pool, *, mode, session, name, workspace,
                 runtime, vocabulary_runtime, coordinator, examples=None, vision_state=None,
                 vocabulary_parallel=False, **kwargs):
        del tables, kwargs
        self.weights, self.pool, self.mode, self.scratch = weights, pool, mode, scratch
        self.vision_state, self.vocabulary_parallel = vision_state, vocabulary_parallel
        text, tokens, samples = weights.config.text, scratch.tokens, scratch.logits.shape[0]
        device = weights.embedding.device
        examples = {} if examples is None else examples
        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "inkling.decoder." + role, shape, dtype, device)
        # Traced forwards read this attribute, never the runtime, which compile workers see as a placeholder.
        self.reduction_dtype = reduction_dtype(runtime)
        partial = example("partial", (tokens, text.hidden), self.reduction_dtype)
        self.reduce = PreparedChunkedAllReduce(partial, example("reduced", partial.shape, self.reduction_dtype),
            runtime=runtime, coordinator=coordinator, session=session, name=name + ".reduction").functional(session=session)
        self.visits = text.visits
        core_start, core_end = text.loop.core_start, text.loop.core_end
        bank_sources = (core_end - core_start) // text.residual_block
        if bank_sources != 2:
            raise ValueError(f"PreparedCrossPassRouter requires 2 core residual blocks, got {bank_sources}")
        if weights.cross_pass_queries_t is not None:
            self.cross_pass_router = PreparedCrossPassRouter(
                queries_all_t=weights.cross_pass_queries_t, tokens=tokens, hidden=text.hidden,
                eps=text.eps, examples=examples)
        else:
            queries_all = torch.cat([weights.layers[i].message_queries for i in range(core_start, core_end)], dim=0)
            self.cross_pass_router = PreparedCrossPassRouter(
                queries_all, tokens=tokens, hidden=text.hidden, eps=text.eps, examples=examples)
        num_streams = self.cross_pass_router.num_streams
        self.single_rank = weights.world == 1
        self._residual_add = _PreparedResidualAdd(tokens, text.hidden, device, examples=examples) if device.type == "cuda" else None
        self.layers = [PreparedLoopLayer(index, weights.layers[index], text, pool, metadata, self.reduce,
            self.reduction_dtype, mode=mode, tokens=tokens, session=session, workspace=workspace,
            name=f"{name}.visit{visit}", examples=examples, cache_layer=visit, messages=pass_index > 0,
            core_offset=index - core_start if pass_index > 0 else 0,
            num_cross_pass_streams=num_streams if pass_index > 0 else 0,
            single_rank=self.single_rank, residual_add=self._residual_add)
            for visit, (index, pass_index) in enumerate(self.visits)]
        self.logits = PreparedLogits(weights.head, text, weights.rank, tokens=samples,
                                     session=session, name=name + ".logits", examples=examples)
        local = example("local_logits", (samples, weights.head.shape[0]), torch.float32)
        gathered = example("gathered_logits", (samples, weights.head.shape[0] * weights.world), torch.float32)
        self.gather = PreparedAllGather(local.view(torch.bfloat16), gathered.view(torch.bfloat16),
            runtime=vocabulary_runtime, coordinator=coordinator, session=session,
            name=name + ".logit_gather").functional(session=session)
        self.head = SimpleNamespace(gather=SimpleNamespace(runtime=vocabulary_runtime))
        self.first_token = torch.full((1,), weights.rank * weights.embedding.shape[0], dtype=torch.int64, device=device)
        self.auxiliary = (example("auxiliary", (tokens, len(weights.config.draft.taps), text.hidden))
                          if weights.draft is not None else None)
        self.local_logits = scratch.local_logits
        embedded = example("embedded", (tokens, text.hidden))
        self.embedding_norm = PreparedTorchRMSNorm(embedded, weights.embedding_norm, example("normalized_embedding", embedded.shape),
            eps=text.eps, session=session, name=name + ".embedding_norm").functional(session=session)
        self.output_mix = PreparedResidualMix(embedded, weights.output_query, (weights.final_norm,),
            sources=(len(weights.layers) + text.residual_block - 1) // text.residual_block + 1,
            eps=text.eps, session=session, name=name + ".output_mix", examples=examples)

    def __call__(self, metadata):
        w, t, m = self.weights, self.weights.config.text, metadata
        embedded = embedding_rows(w.embedding, m.token_ids, self.first_token)
        hidden = embedded if self.single_rank else self.reduce(embedded.to(self.reduction_dtype)).to(torch.bfloat16)
        hidden = self.embedding_norm(hidden)
        if self.vision_state is not None and self.mode == "prefill":
            self.vision_state.inject(m, hidden)
        hidden = torch.where((m.positions >= 0)[:, None], hidden, 0)
        state, records, taps = ResidualState((), hidden), [], []
        global_cache = (_page_slots(m), torch.where(m.lengths > 0, m.starts + m.lengths, 0).int())
        prelude = cross_pass = None
        for visit, (layer, (index, pass_index)) in enumerate(zip(self.layers, self.visits, strict=True)):
            if t.loop is not None and index == t.loop.core_start:
                if pass_index == 0:
                    prelude = state
                else:
                    s0, s1 = (*state.blocks[len(prelude.blocks) + 1:], state.partial)
                    cross_pass = self.cross_pass_router(s0, s1)
                    state = prelude
            if w.draft is not None and visit in w.config.draft.taps:
                taps.append(state.partial)
            state, record = layer(state, m, cross_pass if pass_index > 0 else None, global_cache=global_cache)
            if self.mode == "verify":
                records.append(record)
            del record
        normalized = self.output_mix((*state.blocks, state.partial))[0]
        if w.draft is not None:
            taps.append(normalized)
        sampled_hidden = normalized[m.sample_indices]
        local = self.logits(sampled_hidden)
        logits = local if self.vocabulary_parallel else self.gather(local.view(torch.bfloat16)).view(torch.float32)[:, :t.valid_vocabulary].contiguous()
        auxiliary = torch.stack(taps, dim=1) if taps else None
        return sampled_hidden, logits, auxiliary, tuple(records)

    def commit(self, counts, records, metadata):
        cnt = counts if counts.dtype == torch.int32 else counts.int()
        for layer, record in zip(self.layers, records, strict=True):
            layer.commit(record, cnt, metadata)
