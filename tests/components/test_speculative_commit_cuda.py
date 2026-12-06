# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, mutation, AOT guard, and graph-capture checks for fused speculative commit."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors
from torch.fx.experimental.proxy_tensor import make_fx

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import FINISHED, RUNNING, DeviceRequestState, RequestAdmission
from ignition.preparation.aot import StorageBackend
from ignition.preparation.compilation import compile_forward
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeStateCommit,
    SpeculativeAcceptance,
    SpeculativeRngState,
    _fused_speculative_commit_kernel,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


class _NoLogprobs:
    def prepare(self):
        pass

    def functional(self, *, session=None, dynamic_inputs=False):
        return self

    def __call__(self):
        pass

    def run(self, logits, *, slots=None, generations=None, live_rows=None, sample_indices=None):
        pass


def _make_case(
    *, batch, capacity, width, token_capacity=None, verification_width=None, vocab=64,
    with_history=True, with_rng=True, with_records=True, with_limits=False,
    seed=0, setup_fn=None,
):
    g = torch.Generator().manual_seed(seed)
    tc = width if token_capacity is None else token_capacity
    vw = width if verification_width is None else verification_width
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=capacity)
    for s in range(capacity):
        eos_n = int(torch.randint(0, 4, (1,), generator=g).item())
        eos = tuple(int(x) for x in torch.randint(0, vocab, (eos_n,), generator=g).tolist())
        max_new = int(torch.randint(1, 20, (1,), generator=g).item())
        admission = RequestAdmission(
            generation=10 + s,
            seed=100 + s,
            max_new_tokens=max_new,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            eos_token_ids=eos,
        )
        state.admit(s, admission, [1, 2, 3], consumed_tokens=2)
        state.consumed_tokens[s] = 3 + s
        state.generated_tokens[s] = int(torch.randint(0, 5, (1,), generator=g).item())
        state.pending_token[s] = int(torch.randint(0, vocab, (1,), generator=g).item())
        state.rng_counter[s] = 5 + s
    if with_history:
        state.ple_history = torch.randint(0, vocab, (capacity, 2), dtype=torch.int64, generator=g)

    slots = torch.randint(-1, capacity + 1, (batch,), dtype=torch.int32, generator=g)
    gens = torch.tensor(
        [state.generation[int(sl)] if 0 <= int(sl) < capacity else 0 for sl in slots],
        dtype=torch.int64,
    )
    live = torch.tensor([min(batch, max(1, batch - 1))], dtype=torch.int32)
    inputs = torch.randint(0, vocab, (batch, width), dtype=torch.int64, generator=g)
    for r, sl in enumerate(slots.tolist()):
        if 0 <= sl < capacity:
            inputs[r, 0] = state.pending_token[sl]

    acc = SpeculativeAcceptance.allocate(batch, width, "cpu")
    for r in range(batch):
        prop = int(torch.randint(1, width + 1, (1,), generator=g).item())
        acc.proposed_count[r] = prop
        acc.accepted_drafts[r] = prop - 1
        acc.offered_drafts[r] = width - 1
        acc.valid[r] = True
        acc.rng_increment[r] = 4 if with_rng else 0
        if prop > 1:
            acc.token_ids[r, :prop - 1] = inputs[r, 1:prop]
        acc.token_ids[r, prop - 1] = int(torch.randint(0, vocab, (1,), generator=g).item())
        if width > 1:
            acc.survival[r] = torch.rand(width - 1, generator=g)

    limits = torch.randint(1, width + 1, (batch,), dtype=torch.int32, generator=g) if with_limits else None
    rng = SpeculativeRngState.allocate("cpu", capacity=capacity) if with_rng else None
    if rng is not None:
        rng.generation.copy_(state.generation)
        rng.target_offset.copy_(torch.randint(0, 50, (capacity,), dtype=torch.int64, generator=g))

    frame = torch.tensor([seed % 2], dtype=torch.int32) if with_records else None
    seq = torch.tensor([100 + seed], dtype=torch.int64) if with_records else None
    comp = CompletionOutputs.allocate((2, capacity, VECTOR_TOKENS_FIELD + tc), device="cpu") if with_records else None
    if comp is not None:
        comp.records.fill_(-77)
        if comp.speculative_survival is not None:
            comp.speculative_survival.fill_(-9.0)
    if setup_fn is not None:
        setup_fn(state, slots, gens, live, inputs, acc, limits, rng)
    return state, slots, gens, live, inputs, acc, limits, rng, comp, frame, seq, tc, vw


def _assert_cuda_matches_cpu(*, functional=False, draft_context_lag=1, **kwargs):
    st_c, sl_c, gn_c, lv_c, inp_c, acc_c, lim_c, rng_c, comp_c, fr_c, sq_c, tc, vw = _make_case(**kwargs)
    st_g = DeviceRequestState(**{f: getattr(st_c, f).cuda().clone() for f in st_c.__dataclass_fields__})
    if hasattr(st_c, "ple_history"):
        st_g.ple_history = st_c.ple_history.cuda().clone()
    sl_g = sl_c.cuda()
    gn_g = gn_c.cuda()
    lv_g = lv_c.cuda()
    inp_g = inp_c.cuda()
    acc_g = SpeculativeAcceptance(**{f: getattr(acc_c, f).cuda().clone() for f in acc_c.__dataclass_fields__})
    lim_g = None if lim_c is None else lim_c.cuda()
    rng_g = (
        None if rng_c is None
        else SpeculativeRngState(rng_c.generation.cuda().clone(), rng_c.target_offset.cuda().clone())
    )
    fr_g = None if fr_c is None else fr_c.cuda()
    sq_g = None if sq_c is None else sq_c.cuda()
    comp_g = None
    if comp_c is not None:
        comp_g = CompletionOutputs.allocate((2, st_c.capacity, VECTOR_TOKENS_FIELD + tc), device="cuda")
        comp_g.records.copy_(comp_c.records.cuda())
        if comp_c.speculative_survival is not None:
            comp_g.speculative_survival.copy_(comp_c.speculative_survival.cuda())

    def make_commit(st, acc, inp, sl, gn, lv, comp, fr, sq, rng, lim):
        return PreparedSpeculativeStateCommit(
            st, acc, inp, sl, gn, lv, comp, fr, sq,
            logprobs=_NoLogprobs() if comp is not None else None,
            rng=rng,
            draft_context_lag=draft_context_lag,
            token_limits=lim,
            verification_width=vw,
        )

    c_cpu = make_commit(st_c, acc_c, inp_c, sl_c, gn_c, lv_c, comp_c, fr_c, sq_c, rng_c, lim_c)
    c_gpu = make_commit(st_g, acc_g, inp_g, sl_g, gn_g, lv_g, comp_g, fr_g, sq_g, rng_g, lim_g)
    if functional:
        c_cpu.functional()
        c_gpu.functional()
        o_cpu = c_cpu(acceptance=acc_c, inputs=inp_c, token_limits=lim_c)
        o_gpu = c_gpu(acceptance=acc_g, inputs=inp_g, token_limits=lim_g)
    else:
        o_cpu = c_cpu()
        o_gpu = c_gpu()
    torch.cuda.synchronize()

    for name in c_cpu._output_names:
        assert torch.equal(getattr(o_cpu, name), getattr(o_gpu, name).cpu()), name
    for name in ("consumed_tokens", "generated_tokens", "pending_token", "status", "error_code", "rng_counter", "histogram"):
        assert torch.equal(getattr(st_c, name), getattr(st_g, name).cpu()), name
    if hasattr(st_c, "ple_history"):
        assert torch.equal(st_c.ple_history, st_g.ple_history.cpu())
    if rng_c is not None:
        assert torch.equal(rng_c.generation, rng_g.generation.cpu())
        assert torch.equal(rng_c.target_offset, rng_g.target_offset.cpu())
    if comp_c is not None:
        assert torch.equal(comp_c.records, comp_g.records.cpu())
        if comp_c.speculative_survival is not None:
            a = comp_c.speculative_survival
            b = comp_g.speculative_survival.cpu()
            assert torch.equal(torch.isnan(a), torch.isnan(b))
            assert torch.equal(torch.nan_to_num(a), torch.nan_to_num(b))


@pytest.mark.parametrize("cfg", [
    dict(batch=1, capacity=1, width=1, with_history=False, with_rng=False, with_records=False),
    dict(batch=1, capacity=8, width=1, token_capacity=8, with_history=True, with_rng=True, with_records=True),
    dict(batch=1, capacity=8, width=8, with_history=True, with_rng=True, with_records=True, with_limits=True),
    dict(batch=4, capacity=8, width=8, with_history=True, with_rng=True, with_records=True, with_limits=True, functional=True),
    dict(batch=8, capacity=8, width=8, with_history=True, with_rng=True, with_records=True, draft_context_lag=None),
    dict(batch=6, capacity=8, width=6, token_capacity=8, verification_width=8, with_history=True, with_rng=True, with_records=True),
    dict(batch=12, capacity=12, width=4, token_capacity=8, verification_width=6, with_history=False, with_rng=False, with_records=True),
    dict(batch=24, capacity=32, width=8, with_history=True, with_rng=True, with_records=True, with_limits=True, functional=True),
    dict(batch=64, capacity=64, width=16, with_history=True, with_rng=True, with_records=True, with_limits=True, functional=True),
    dict(batch=8, capacity=4, width=4, with_history=True, with_rng=True, with_records=True, draft_context_lag=0),
    dict(batch=1, capacity=8, width=32, token_capacity=32, with_history=True, with_rng=True, with_records=True),
])
def test_fused_speculative_commit_matches_pytorch_across_shapes(cfg):
    _assert_cuda_matches_cpu(seed=17, **cfg)


@pytest.mark.parametrize("functional", [False, True])
def test_fused_speculative_commit_edge_cases(functional):
    # Cross-warp pre-commit snapshot: inactive rows read slot 0 while row 0 commits repeated tokens and NaN survival.
    def setup_cross_warp(st, sl, gn, lv, inp, acc, lim, rng):
        sl.zero_()
        gn.fill_(st.generation[0])
        lv[0] = 1
        st.max_new_tokens[0] = 100
        st.eos_count[0] = 0
        inp[0] = torch.tensor([st.pending_token[0], 5, 5, 5, 5, 5, 5, 5])
        acc.token_ids[0].fill_(5)
        acc.proposed_count[0] = 8
        acc.accepted_drafts[0] = 7
        acc.offered_drafts[0] = 7
        acc.valid[0] = True
        acc.survival[0, 5] = float("nan")

    _assert_cuda_matches_cpu(batch=64, capacity=64, width=8, functional=functional, setup_fn=setup_cross_warp, seed=31)

    # Duplicates, invalid distribution/framing, remaining==0 -> FINISHED, EOS at last column, RNG epoch reset.
    def setup_errors(st, sl, gn, lv, inp, acc, lim, rng):
        sl[:] = torch.tensor([0, 1, 0, 2, 3, 4, 5, 6], dtype=torch.int32)
        gn[:] = torch.tensor([st.generation[int(s)] for s in sl])
        lv[0] = 8
        acc.valid[1] = False
        acc.proposed_count[1] = 0
        acc.accepted_drafts[1] = 0
        acc.token_ids[1] = -1
        acc.valid[3] = True
        acc.proposed_count[3] = 3
        acc.accepted_drafts[3] = 1
        st.generated_tokens[3] = st.max_new_tokens[3]
        st.status[3] = RUNNING
        st.status[4] = FINISHED
        st.max_new_tokens[5] = 100
        st.eos_count[5] = 1
        st.eos_token_ids[5, 0] = 19
        inp[6] = torch.tensor([st.pending_token[5], 11, 12, 13])
        acc.token_ids[6] = torch.tensor([11, 12, 13, 19])
        acc.proposed_count[6] = 4
        acc.accepted_drafts[6] = 3
        acc.offered_drafts[6] = 3
        rng.generation[6] = st.generation[6] - 1
        rng.target_offset[6] = 999
        st.max_new_tokens[6] = 100
        st.eos_count[6] = -2
        inp[7] = torch.tensor([st.pending_token[6], 21, 22, 23])
        acc.token_ids[7] = torch.tensor([21, 22, 23, 24])
        acc.proposed_count[7] = 1
        acc.accepted_drafts[7] = 0
        acc.rng_increment[7] = 12

    _assert_cuda_matches_cpu(batch=8, capacity=8, width=4, functional=functional, setup_fn=setup_errors, seed=37)

    for bad_live in (-1, 0, 5):
        _assert_cuda_matches_cpu(
            batch=4, capacity=4, width=4, functional=functional,
            setup_fn=lambda st, sl, gn, lv, inp, acc, lim, rng, v=bad_live: lv.fill_(v),
            seed=41 + bad_live,
        )


@pytest.mark.parametrize("with_optionals", [False, True])
def test_fused_speculative_commit_mutation_visibility(with_optionals):
    st = DeviceRequestState.allocate("cuda", vocab_size=248320, capacity=8)
    if with_optionals:
        st.ple_history = torch.zeros((8, 2), dtype=torch.int64, device="cuda")
    slots = torch.zeros(8, dtype=torch.int32, device="cuda")
    gens = torch.zeros(8, dtype=torch.int64, device="cuda")
    live = torch.zeros(1, dtype=torch.int32, device="cuda")
    inputs = torch.zeros((8, 8), dtype=torch.int64, device="cuda")
    acc = SpeculativeAcceptance.allocate(8, 8, "cuda")
    comp = CompletionOutputs.allocate((2, 8, 24), device="cuda") if with_optionals else None
    rng = SpeculativeRngState.allocate("cuda", capacity=8) if with_optionals else None
    lims = torch.ones(8, dtype=torch.int32, device="cuda") if with_optionals else None
    frame = torch.zeros(1, dtype=torch.int32, device="cuda") if with_optionals else None
    seq = torch.zeros(1, dtype=torch.int64, device="cuda") if with_optionals else None
    commit = PreparedSpeculativeStateCommit(
        st, acc, inputs, slots, gens, live, comp, frame, seq,
        logprobs=_NoLogprobs() if with_optionals else None,
        rng=rng,
        token_limits=lims,
    )
    traced = make_fx(lambda: commit().emitted_count, tracing_mode="fake", _allow_non_fake_inputs=True)()
    nodes = [n for n in traced.graph.nodes if n.target is torch.ops.higher_order.triton_kernel_wrapper_mutation]
    assert len(nodes) == 1
    kw = nodes[0].kwargs
    writes = set(get_mutated_tensors(
        kw["kernel_idx"],
        kw["constant_args_idx"],
        torch.fx.map_arg(kw["kwargs"], lambda a: a.meta["val"]),
        kw["tma_descriptor_metadata"],
    ))
    expected = {
        "RStatus", "RError", "RGenerated", "RPending", "RRngCounter", "RHistogram",
        "OutEmittedIds", "OutCommittedInputIds", "OutEmittedCount", "OutAcceptedCount",
        "OutAcceptedDrafts", "OutCommitColumn", "OutConsumedBefore", "OutGeneratedBefore", "OutHistoryBefore",
    }
    if with_optionals:
        # Under make_fx tracing with ple_history, pool views are staged so RConsumed and History stay read-only.
        expected.update(("OutConsumedAfter", "OutHistoryAfter", "RngGen", "RngOff", "Records", "Survival"))
    else:
        expected.add("RConsumed")
    assert writes == expected

    commit()
    torch.cuda.synchronize()
    compiled_kernels = [
        compiled
        for entry in _fused_speculative_commit_kernel.device_caches.values()
        for compiled in entry[0].values()
    ]
    assert compiled_kernels and all(compiled.n_spills == 0 for compiled in compiled_kernels)


def _run_commit_aot(holder):
    out = holder.commit(acceptance=holder.acc, inputs=holder.inputs, token_limits=holder.limits)
    return out.emitted_count, out.emitted_ids


def _run_commit_with_pool_read(holder):
    out = holder.commit(acceptance=holder.acc, inputs=holder.inputs, token_limits=holder.limits)
    pool_checksum = holder.consumed[:4].sum() + holder.history[:4].sum()
    return out.emitted_count, pool_checksum


def _build_pooled_rank(seed, *, consumed, history, backing):
    st = DeviceRequestState.allocate("cuda", vocab_size=248320, capacity=8, consumed_tokens=consumed)
    st.ple_history = history
    for s in range(8):
        admission = RequestAdmission(
            generation=7, seed=seed + s, max_new_tokens=100, temperature=1.0, top_k=0, top_p=1.0,
        )
        st.admit(s, admission, [1, 2], consumed_tokens=2)
        st.pending_token[s] = 3
        st.generated_tokens[s] = 1
    history.copy_(torch.tensor([[1, 2]] * 8, device="cuda"))
    slots = torch.arange(4, dtype=torch.int32, device="cuda")
    gens = torch.full((4,), 7, dtype=torch.int64, device="cuda")
    live = torch.tensor([4], dtype=torch.int32, device="cuda")
    inputs = torch.arange(3, 11, dtype=torch.int64, device="cuda").expand(4, -1).contiguous()
    acc = SpeculativeAcceptance.allocate(4, 8, "cuda")
    acc.token_ids.copy_(inputs + 1)
    acc.proposed_count.fill_(8)
    acc.accepted_drafts.fill_(7)
    acc.offered_drafts.fill_(7)
    acc.valid.fill_(True)
    acc.rng_increment.fill_(12)
    acc.survival.fill_(0.75)
    limits = torch.full((4,), 8, dtype=torch.int32, device="cuda")
    comp = CompletionOutputs.allocate((2, 8, 24), device="cuda")
    rng = SpeculativeRngState.allocate("cuda", capacity=8)
    rng.generation.fill_(7)
    commit = PreparedSpeculativeStateCommit(
        st, acc, inputs, slots, gens, live, comp,
        torch.tensor([0], dtype=torch.int32, device="cuda"),
        torch.tensor([1], dtype=torch.int64, device="cuda"),
        logprobs=_NoLogprobs(),
        rng=rng,
        token_limits=limits,
    ).functional()
    return SimpleNamespace(
        backing=backing, consumed=consumed, history=history, state=st,
        acc=acc, inputs=inputs, limits=limits, comp=comp, rng=rng, commit=commit,
    )


def _snapshot_and_restore(rank):
    saved_state = {f: getattr(rank.state, f).clone() for f in rank.state.__dataclass_fields__}
    saved_hist = rank.state.ple_history.clone()
    saved_rng = (rank.rng.generation.clone(), rank.rng.target_offset.clone())

    def restore():
        for f, v in saved_state.items():
            getattr(rank.state, f).copy_(v)
        rank.state.ple_history.copy_(saved_hist)
        rank.rng.generation.copy_(saved_rng[0])
        rank.rng.target_offset.copy_(saved_rng[1])
        rank.comp.records.zero_()
        rank.comp.speculative_survival.fill_(-1.0)

    return restore


@torch.no_grad()
def test_fused_speculative_commit_pool_compile_aot_and_cuda_graph():
    from torch._dynamo.aot_compile_types import GraphModuleSerializableCallable
    from hyperflare_recipes.recipes.qwen38.state import HybridStatePool

    def build_hybrid_rank(seed):
        pool = HybridStatePool.allocate(16, "cuda", speculative_tokens=7)
        rank = _build_pooled_rank(
            seed,
            consumed=pool.consumed_tokens[1:9, 0],
            history=pool.ple_history[1:9],
            backing=pool.backing,
        )
        rank.pool = pool
        return rank

    # 1. compile_forward with shared HybridStatePool backing (zero pool copies) + CUDAGraph 0-alloc replay.
    r0 = build_hybrid_rank(101)
    restore = _snapshot_and_restore(r0)
    compiled = compile_forward(lambda: _run_commit_with_pool_read(r0))
    restore()
    torch.cuda.synchronize()
    alloc0 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    emitted_cf, checksum_cf = compiled()
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - alloc0 < r0.backing.nbytes // 16
    assert emitted_cf.cpu().tolist() == [8] * 4
    assert checksum_cf.item() == 4 * (10 + 9 + 10)
    assert r0.state.consumed_tokens[:4].cpu().tolist() == [10] * 4
    assert r0.state.ple_history[:4].cpu().tolist() == [[9, 10]] * 4
    assert r0.comp.records[0, :4, 8].cpu().tolist() == [8] * 4

    restore()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    restore()
    torch.cuda.synchronize()
    before = torch.cuda.memory_stats()
    graph.replay()
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats()
    assert before["allocation.all.allocated"] == after["allocation.all.allocated"]
    assert r0.state.consumed_tokens[:4].cpu().tolist() == [10] * 4
    assert r0.state.ple_history[:4].cpu().tolist() == [[9, 10]] * 4
    assert r0.comp.records[0, :4, 8].cpu().tolist() == [8] * 4

    # 2. StorageBackend and GraphModule aot_compile TP guard sharing across distinct rank objects.
    r2 = build_hybrid_rank(303)
    r3 = build_hybrid_rank(404)
    aot_gm = torch.compile(
        _run_commit_aot,
        backend=lambda g, inputs: GraphModuleSerializableCallable(g),
        fullgraph=True,
        dynamic=False,
    ).aot_compile(((r2,), {}))
    assert aot_gm.guard_check(r2) and aot_gm.guard_check(r3)
    c2, _ = aot_gm(r2)
    c3, _ = aot_gm(r3)
    assert c2.cpu().tolist() == [8] * 4 and c3.cpu().tolist() == [8] * 4
    assert r2.state.ple_history[:4].cpu().tolist() == [[9, 10]] * 4
    assert r3.state.ple_history[:4].cpu().tolist() == [[9, 10]] * 4

    r4 = build_hybrid_rank(505)
    restore4 = _snapshot_and_restore(r4)
    aot_sb = torch.compile(
        _run_commit_with_pool_read, backend=StorageBackend, fullgraph=True, dynamic=False,
    ).aot_compile(((r4,), {}))
    restore4()
    torch.cuda.synchronize()
    alloc4 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    c4, sum4 = aot_sb(r4)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - alloc4 < r4.backing.nbytes // 16
    assert c4.cpu().tolist() == [8] * 4 and sum4.item() == 4 * (10 + 9 + 10)


@torch.no_grad()
def test_fused_speculative_commit_torch_compile_shared_pool_no_clone():
    # Plain Inductor torch.compile with strided shared-backing views and a post-commit read of the same backing.
    backing = torch.zeros((10, 4_000_000), dtype=torch.int64, device="cuda")
    rank = _build_pooled_rank(
        707, consumed=backing[1:9, 0], history=backing[1:9, 1:3], backing=backing,
    )
    restore = _snapshot_and_restore(rank)

    @torch.compile(fullgraph=True)
    def run_inductor(acc_tok, acc_p, acc_a, acc_o, acc_v, acc_i, acc_s, inps, lm):
        acc = SpeculativeAcceptance(acc_tok, acc_p, acc_a, acc_o, acc_v, acc_i, acc_s)
        out = rank.commit(acceptance=acc, inputs=inps, token_limits=lm)
        return out.emitted_count, backing[1:5, 0].sum() + backing[1:5, 1:3].sum()

    run_inductor(*vars(rank.acc).values(), rank.inputs, rank.limits)
    restore()
    torch.cuda.synchronize()
    alloc0 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    emitted, checksum = run_inductor(*vars(rank.acc).values(), rank.inputs, rank.limits)
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - alloc0
    assert peak_delta < backing.nbytes // 16, f"Inductor cloned pooled backing: {peak_delta / 1e6:.2f} MB"
    assert emitted.cpu().tolist() == [8] * 4
    assert checksum.item() == 4 * (10 + 9 + 10)
    assert rank.state.consumed_tokens[:4].cpu().tolist() == [10] * 4
    assert rank.state.ple_history[:4].cpu().tolist() == [[9, 10]] * 4
    assert rank.state.rng_counter[:4].to(torch.int64).cpu().tolist() == [8] * 4
    assert rank.comp.records[0, :4, 8].cpu().tolist() == [8] * 4

    # Contiguous standalone state (no ple_history) must also compile fullgraph without graph breaks.
    standalone = DeviceRequestState.allocate("cuda", vocab_size=248320, capacity=8)
    for s in range(4):
        admission = RequestAdmission(
            generation=7, seed=800 + s, max_new_tokens=100, temperature=1.0, top_k=0, top_p=1.0,
        )
        standalone.admit(s, admission, [1, 2], consumed_tokens=2)
        standalone.pending_token[s] = 3
        standalone.generated_tokens[s] = 1
    standalone_acc = SpeculativeAcceptance(
        **{f: getattr(rank.acc, f).clone() for f in rank.acc.__dataclass_fields__}
    )
    standalone_acc.rng_increment.zero_()
    standalone_commit = PreparedSpeculativeStateCommit(
        standalone, standalone_acc, rank.inputs, rank.commit.slots, rank.commit.generations, rank.commit.live,
        None, None, None, token_limits=rank.limits,
    )
    assert not standalone_commit._pool_backed_state

    @torch.compile(fullgraph=True)
    def run_standalone():
        return standalone_commit().emitted_count

    standalone_emitted = run_standalone()
    torch.cuda.synchronize()
    assert standalone_emitted.cpu().tolist() == [8] * 4
    assert standalone.consumed_tokens[:4].cpu().tolist() == [10] * 4
