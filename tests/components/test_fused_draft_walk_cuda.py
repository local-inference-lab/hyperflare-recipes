# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA verification for the fused persistent selector + draft sampling walk kernel."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") and torch.cuda.is_available()),
    reason="set FLARE_RUN_CUDA_TESTS=1 on a CUDA host",
)


def _build_reference_chain(
    *,
    batch, depth, vocab, support, state, slots, gens, live, seed, base_offset,
):
    from hyperflare_recipes.components.draft_sampling import (
        PreparedDraftBlockBroadcast,
        PreparedDraftDistribution,
    )

    device = state.histogram.device
    logits_ex = torch.zeros((batch, 1, vocab), dtype=torch.float32, device=device)
    drafts_ex = torch.zeros((batch, depth), dtype=torch.int64, device=device)
    probs_ex = torch.zeros((batch, depth, vocab), dtype=torch.float32, device=device)
    valid_ex = torch.zeros((batch, depth), dtype=torch.bool, device=device)
    sampled_ex = torch.zeros((batch,), dtype=torch.int64, device=device)
    scores_ex = torch.empty((batch, support), dtype=torch.float32, device=device)
    ids_ex = torch.empty((batch, depth, support), dtype=torch.int64, device=device)

    proposals = []
    for i in range(depth):
        p = PreparedDraftDistribution(
            logits_ex, state, slots, gens, live, drafts_ex,
            prefix_offset=i, seed=seed, offset=base_offset, sampled=sampled_ex,
        )
        p.bind_shortlist_scores(scores_ex, ids_ex[:, i])
        p.prepare()
        proposals.append(p)
    block = PreparedDraftBlockBroadcast(
        proposals, drafts_ex, probs_ex, valid_ex, sampled_ex,
        runtime=None, session=None, coordinator=None, name="ref.block",
    )
    for p in proposals:
        p.functional(dynamic_inputs=True)
    return proposals, block


def _run_reference_chain(
    proposals, block, selector, *, features, unary, ids, initial_pred,
    slots, gens, live, seed, base_offset,
):
    batch, depth, _ = features.shape
    device = features.device
    block_state = block.begin(device)
    drafts = torch.zeros((batch, depth), dtype=torch.int64, device=device)
    sampled = torch.zeros((batch,), dtype=torch.int64, device=device)
    prev = initial_pred.clone()
    for i, sampler in enumerate(proposals):
        scores = selector.score_shortlist(prev, i, features, unary, ids)
        scratch = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in sampler.layout.items()}
        scratch["support_ids"] = block_state["support_ids"][i]
        scratch["support_probabilities"] = block_state["support_probabilities"][i]
        sampler.run(
            scratch, None,
            shortlist_scores=scores, shortlist_ids=ids[:, i],
            candidates=drafts, seed=seed, offset=base_offset + 4 * i, sampled=sampled,
            slots=slots, generations=gens, live_rows=live,
        )
        drafts[:, i].copy_(sampled)
        block.retain(block_state, i, scratch, sampled)
        prev = sampled.clone()
    return block_state


@pytest.mark.parametrize("batch,depth,vocab,support,rank_dim", [
    (1, 5, 257, 16, 16),
    (4, 7, 1024, 16, 256),  # Multi-tile R=256 (2 x BLOCK_R=128) matching Qwen3.8.
    (2, 5, 512, 16, 192),   # Multi-tile R=192 exercising both second tile and r_valid tail masking.
    (4, 3, 17, 12, 12),     # Small vocab < top_k=20 and non-power-of-two support & rank_dim.
    (2, 5, 512, 20, 64),    # Non-power-of-two support > 16 (K_PAD=32, num_warps=4).
])
@torch.no_grad()
def test_fused_walk_matches_reference_across_all_sampling_modes(batch, depth, vocab, support, rank_dim):
    """Fused walk matches multi-step score_shortlist + PreparedDraftDistribution across policy modes.

    Asserts exact equality on valid, sampled, and support_ids, and <= 4 FP32 ULPs (atol=1e-6, rtol=1e-6)
    on support_probabilities to allow only 16-lane vs 64-lane FP32 softmax reduction-tree order differences.
    """
    from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector
    from hyperflare_recipes.components.draft_sampling import (
        can_fused_selector_draft_walk,
        fused_selector_draft_walk,
    )
    from ignition.components.sampling import DeviceRequestState, RUNNING

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gen = torch.Generator(device=device).manual_seed(8100 + batch * 17 + depth * 5 + support)

    # Dyadic BF16 codebook entries (multiples of 0.25) make BF16 dot products associative across reduction orders,
    # allowing strict bit-for-bit equality checks on every sampling/penalty/RNG/padding branch.
    pred_w = (torch.randint(-2, 3, (vocab, rank_dim), generator=gen, device=device).bfloat16() * 0.25).contiguous()
    succ_w = (torch.randint(-2, 3, (vocab, rank_dim), generator=gen, device=device).bfloat16() * 0.25).contiguous()
    selector = object.__new__(PreparedCandidateSelector)
    selector.functional_mode = True
    selector.top_k = support
    selector.weights = {"predecessor": pred_w, "successor": succ_w}

    cap = max(4, batch)
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=cap)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.full((batch,), 7, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    seed = torch.arange(batch, dtype=torch.int64, device=device) + 419
    base_offset = torch.zeros(batch, dtype=torch.int64, device=device)

    proposals, block = _build_reference_chain(
        batch=batch, depth=depth, vocab=vocab, support=support,
        state=state, slots=slots, gens=gens, live=live, seed=seed, base_offset=base_offset,
    )

    base_features = (torch.randint(-2, 3, (batch, depth, rank_dim), generator=gen, device=device).bfloat16() * 0.25).contiguous()
    base_unary = torch.randn((batch, depth, support), generator=gen, dtype=torch.float32, device=device) * 2.0
    base_ids = torch.empty((batch, depth, support), dtype=torch.int64, device=device)
    for b_idx in range(batch):
        for t in range(depth):
            if vocab >= support:
                perm = torch.randperm(vocab, generator=gen, device=device)[:support]
                perm[0] = 0
                base_ids[b_idx, t].copy_(perm)
            else:
                base_ids[b_idx, t].copy_(torch.arange(support, device=device) % vocab)
    base_pred = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64, device=device)

    modes = (
        "default_topk20",
        "topk_disabled",
        "topk_lt_support",
        "topk_eq_support",
        "greedy_temp0",
        "temperature_scale",
        "tiny_temperature",
        "top_p_ties",
        "min_p_renorm",
        "penalties_and_inblock_repeat",
        "penalty_overflow",
        "signed_zero_penalties",
        "grammar_partial",
        "grammar_exhaustion_and_invalid_prop",
        "nan_invalidation_and_invalid_prop",
        "pos_inf_score_invalidation",
        "duplicate_shortlist_ids",
        "out_of_range_ids_and_pred",
        "token_zero_kept_and_padded",
        "inactive_duplicate_stale_slots",
        "rng_offset_wrap",
    )

    for phase, mode in enumerate(modes):
        features = base_features.clone()
        unary = base_unary.clone()
        ids = base_ids.clone()
        initial_pred = base_pred.clone()

        state.generation.fill_(7)
        state.status.fill_(RUNNING)
        state.histogram.copy_(torch.randint(0, 3, state.histogram.shape, generator=gen, dtype=torch.int32, device=device))
        state.parameters.copy_(torch.tensor([1.0, 0.95, 0.0, 1.0, 0.0, 0.0], device=device))
        state.top_k.fill_(20)
        state.grammar_mask.fill_(-1)
        state.grammar_enabled.zero_()
        slots.copy_(torch.arange(batch, dtype=torch.int32, device=device))
        gens.fill_(7)
        live.fill_(batch)
        base_offset.fill_(phase * 16)

        if mode == "topk_disabled":
            state.top_k.fill_(0)
        elif mode == "topk_lt_support":
            state.top_k.fill_(max(1, support // 2))
        elif mode == "topk_eq_support":
            state.top_k.fill_(support)
        elif mode == "greedy_temp0":
            state.parameters.copy_(torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
            state.top_k.fill_(1)
        elif mode == "temperature_scale":
            state.parameters.copy_(torch.tensor([0.65, 0.9, 0.02, 1.0, 0.0, 0.0], device=device))
        elif mode == "tiny_temperature":
            state.parameters[:, 0] = torch.finfo(torch.float32).tiny
        elif mode == "top_p_ties":
            features.zero_()
            unary.fill_(1.5)
            state.parameters.copy_(torch.tensor([1.0, 0.25, 0.0, 1.0, 0.0, 0.0], device=device))
        elif mode == "min_p_renorm":
            state.parameters.copy_(torch.tensor([1.0, 1.0, 0.35, 1.0, 0.0, 0.0], device=device))
        elif mode == "penalties_and_inblock_repeat":
            # Make token 1 dominate every step so in-block count increments across t = 0..depth-1.
            state.parameters.copy_(torch.tensor([0.8, 0.95, 0.01, 1.35, 0.25, 0.15], device=device))
            ids[:, :, 1] = 1
            unary[:, :, 1] = 8.0
        elif mode == "penalty_overflow":
            state.histogram.fill_(2)
            state.parameters[:, 5] = -torch.finfo(torch.float32).max
        elif mode == "signed_zero_penalties":
            features.zero_()
            unary.zero_()
            unary[:, :, 0::2] = -0.0
            state.parameters[:, 4] = -0.0
            state.parameters[:, 5] = -0.0
        elif mode == "grammar_partial":
            state.grammar_enabled.fill_(1)
            state.grammar_mask.copy_(
                torch.randint(-2**31, 2**31 - 1, state.grammar_mask.shape, generator=gen, dtype=torch.int64, device=device).to(torch.int32)
            )
        elif mode == "grammar_exhaustion_and_invalid_prop":
            # Mask all tokens on step 0/1 to exercise invalid-step propagation with penalties.
            state.grammar_enabled.fill_(1)
            state.grammar_mask.zero_()
            state.parameters.copy_(torch.tensor([1.0, 0.95, 0.0, 1.2, 0.3, 0.2], device=device))
            if batch > 1:
                state.grammar_mask[1].fill_(-1)
        elif mode == "nan_invalidation_and_invalid_prop":
            # Inject NaN at step 0 to propagate sampled=0 to step 1 predecessor and prefix counts.
            state.parameters.copy_(torch.tensor([1.0, 0.95, 0.0, 1.25, 0.2, 0.1], device=device))
            unary[:, 0, 2] = float("nan")
            unary[:, 1, 0] = 5.0
        elif mode == "pos_inf_score_invalidation":
            unary[:, 0, 1] = float("inf")
            if depth > 1:
                unary[:, 1, 0] = 4.0
        elif mode == "duplicate_shortlist_ids":
            ids[:, :, 2] = ids[:, :, 0]
            ids[:, :, 3] = ids[:, :, 1]
        elif mode == "out_of_range_ids_and_pred":
            ids[:, :, 0] = -1
            ids[:, :, 1] = vocab + 5
            if batch > 1:
                initial_pred[0] = -3
                initial_pred[-1] = vocab + 2
            else:
                initial_pred[0] = vocab + 2
        elif mode == "token_zero_kept_and_padded":
            features.zero_()
            ids[:, :, 0] = 0
            unary.fill_(-10.0)
            unary[:, :, 0] = 3.0
            unary[:, :, 1] = 2.0
            state.top_k.fill_(2)
        elif mode == "inactive_duplicate_stale_slots":
            live.fill_(max(1, batch - 1))
            if batch >= 2:
                gens[-1] = 99
            if batch >= 3:
                slots[1] = slots[0]
            if batch >= 4:
                state.status[2] = 0
        elif mode == "rng_offset_wrap":
            base_offset.fill_(2**32 - 4)

        ref_state = _run_reference_chain(
            proposals, block, selector,
            features=features, unary=unary, ids=ids, initial_pred=initial_pred,
            slots=slots, gens=gens, live=live, seed=seed, base_offset=base_offset,
        )

        cand_state = block.begin(device)
        assert can_fused_selector_draft_walk(
            selector.weights, features, unary, ids, initial_pred,
            state, slots, gens, live, seed, base_offset, cand_state,
        )
        fused_selector_draft_walk(
            selector.weights, features, unary, ids, initial_pred,
            state, slots, gens, live, seed, base_offset, cand_state,
        )
        torch.cuda.synchronize()

        assert torch.equal(cand_state["valid"], ref_state["valid"]), mode
        assert torch.equal(cand_state["sampled"], ref_state["sampled"]), mode
        assert torch.equal(cand_state["support_ids"], ref_state["support_ids"]), mode
        torch.testing.assert_close(
            cand_state["support_probabilities"],
            ref_state["support_probabilities"],
            atol=1e-6,
            rtol=1e-6,
        )
        ulp_diff = (
            cand_state["support_probabilities"].view(torch.int32)
            - ref_state["support_probabilities"].view(torch.int32)
        ).abs().max().item()
        assert ulp_diff <= 4, f"{mode}: max ULP diff {ulp_diff}"


@pytest.mark.parametrize("batch,depth,pre_sliced", [(1, 7, True), (8, 5, True), (32, 7, True), (4, 5, False)])
@torch.no_grad()
def test_fused_walk_random_weights_cuda_graph_zero_alloc_and_mutations(batch, depth, pre_sliced):
    """Realistic random BF16 codebooks (R=256, K=16) match reference, mutate outputs only, and replay with 0 allocs."""
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors, kernel_side_table
    from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector
    from hyperflare_recipes.components.draft_sampling import (
        DRAFT_CANDIDATES,
        _fused_selector_draft_walk,
        _fused_walk_launch_config,
        fused_selector_draft_walk,
    )
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from ignition.preparation.compilation import compile_forward

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(9300 + batch * 11 + depth)
    vocab, support, rank_dim, block_size = 4096, 16, 256, 8
    pred_w = (torch.randn((vocab, rank_dim), dtype=torch.bfloat16, device=device) * 0.1).contiguous()
    succ_w = (torch.randn((vocab, rank_dim), dtype=torch.bfloat16, device=device) * 0.1).contiguous()
    selector = object.__new__(PreparedCandidateSelector)
    selector.functional_mode = True
    selector.top_k = support
    selector.weights = {"predecessor": pred_w, "successor": succ_w}

    cap = max(batch, 32)
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=cap)
    state.generation.fill_(5)
    state.status.fill_(RUNNING)
    state.parameters.copy_(torch.tensor([1.0, 0.95, 0.0, 1.0, 0.0, 0.0], device=device))
    state.top_k.fill_(20)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.full((batch,), 5, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    seed = torch.arange(batch, dtype=torch.int64, device=device) + 77
    base_offset = torch.zeros(batch, dtype=torch.int64, device=device)

    positions = depth if pre_sliced else block_size
    full_features = torch.randn((batch, positions, rank_dim), dtype=torch.bfloat16, device=device)
    full_unary = torch.randn((batch, positions, support), dtype=torch.float32, device=device) * 4.0
    full_ids = torch.randint(0, vocab, (batch, positions, support), dtype=torch.int64, device=device)
    initial_pred = torch.randint(0, vocab, (batch,), dtype=torch.int64, device=device)

    step_features = full_features if pre_sliced else full_features[:, 1:1 + depth]
    step_unary = full_unary if pre_sliced else full_unary[:, 1:1 + depth]
    step_ids = full_ids if pre_sliced else full_ids[:, 1:1 + depth]

    proposals, block = _build_reference_chain(
        batch=batch, depth=depth, vocab=vocab, support=support,
        state=state, slots=slots, gens=gens, live=live, seed=seed, base_offset=base_offset,
    )
    ref_state = _run_reference_chain(
        proposals, block, selector,
        features=step_features.contiguous(), unary=step_unary.contiguous(), ids=step_ids.contiguous(),
        initial_pred=initial_pred, slots=slots, gens=gens, live=live, seed=seed, base_offset=base_offset,
    )

    out_state = block.begin(device)

    def run_fused():
        fused_selector_draft_walk(
            selector.weights, step_features, step_unary, step_ids, initial_pred,
            state, slots, gens, live, seed, base_offset, out_state,
        )

    compiled = compile_forward(run_fused)
    compiled()
    assert out_state["valid"].all()
    assert torch.equal(out_state["valid"], ref_state["valid"])
    # Reconstruct dense probabilities and compare against multi-step reference for every step
    # whose predecessor chain matches (always t == 0, plus subsequent steps with matching sampled token).
    cand_dense = torch.zeros((depth, batch, vocab), dtype=torch.float32, device=device)
    cand_dense.scatter_(2, out_state["support_ids"], out_state["support_probabilities"])
    ref_dense = torch.zeros((depth, batch, vocab), dtype=torch.float32, device=device)
    ref_dense.scatter_(2, ref_state["support_ids"], ref_state["support_probabilities"])
    torch.testing.assert_close(cand_dense.sum(-1), torch.ones((depth, batch), device=device), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cand_dense[0], ref_dense[0], atol=2e-3, rtol=2e-3)
    matched_prefix = torch.ones((batch,), dtype=torch.bool, device=device)
    for t in range(depth):
        if matched_prefix.any():
            torch.testing.assert_close(cand_dense[t, matched_prefix], ref_dense[t, matched_prefix], atol=2e-3, rtol=2e-3)
        matched_prefix &= out_state["sampled"][t] == ref_state["sampled"][t]

    # CUDA graph replay: zero allocations + exact 2x determinism.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    for t in out_state.values():
        t.zero_()
    alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before
    first = {k: v.clone() for k, v in out_state.items()}
    graph.replay()
    torch.cuda.synchronize()
    for k, v in out_state.items():
        assert torch.equal(v, first[k])

    if batch == 1 and pre_sliced:
        b_pad, d_pad, k_pad = 2, 8, 16
        br, _ = _fused_walk_launch_config(rank_dim, k_pad)
        args = (
            pred_w, succ_w, step_features, step_unary, step_ids, initial_pred,
            state.histogram, slots, gens, live, state.generation, state.status,
            state.top_k, state.parameters, state.grammar_mask, state.grammar_enabled,
            seed, base_offset,
            out_state["support_ids"], out_state["support_probabilities"],
            out_state["sampled"], out_state["valid"],
            pred_w.stride(0), succ_w.stride(0),
            step_features.stride(0), step_features.stride(1),
            step_unary.stride(0), step_unary.stride(1),
            step_ids.stride(0), step_ids.stride(1),
            state.histogram.stride(0), state.grammar_mask.stride(0),
            vocab, vocab, vocab, cap, batch, b_pad, depth, d_pad,
            support, k_pad, DRAFT_CANDIDATES, rank_dim, br, RUNNING,
        )
        arguments = dict(zip(_fused_selector_draft_walk.arg_names, args))
        constants = {n: v for n, v in arguments.items() if not isinstance(v, torch.Tensor)}
        tensors = {n: v for n, v in arguments.items() if isinstance(v, torch.Tensor)}
        mutated = set(get_mutated_tensors(
            kernel_side_table.add_kernel(_fused_selector_draft_walk),
            kernel_side_table.add_constant_args(constants),
            tensors,
            {},
        ))
        assert mutated == {"OutSupportIds", "OutSupportProbs", "OutSampled", "OutValid"}


class _WalkAOTModule:
    def __init__(self, weights, features, unary, ids, initial_pred, state, slots, gens, live, seed, base_offset, block_state):
        self.weights = weights
        self.features, self.unary, self.ids, self.initial_pred = features, unary, ids, initial_pred
        self.state, self.slots, self.gens, self.live = state, slots, gens, live
        self.seed, self.base_offset, self.block_state = seed, base_offset, block_state

    def __call__(self):
        from hyperflare_recipes.components.draft_sampling import fused_selector_draft_walk

        fused_selector_draft_walk(
            self.weights, self.features, self.unary, self.ids, self.initial_pred,
            self.state, self.slots, self.gens, self.live, self.seed, self.base_offset, self.block_state,
        )


def _run_walk_aot(module):
    module()


@torch.no_grad()
def test_fused_walk_tp_aot_guards_match_across_ranks():
    """Fused walk compiled via aot_compile shares guards cleanly across distinct TP rank objects."""
    from torch._dynamo.aot_compile_types import GraphModuleSerializableCallable
    from hyperflare_recipes.components.draft_sampling import DRAFT_CANDIDATES
    from ignition.components.sampling import DeviceRequestState, RUNNING

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    batch, depth, vocab, support, rank_dim = 4, 5, 1024, 16, 256

    def build_rank(seed_val):
        torch.manual_seed(seed_val)
        weights = {
            "predecessor": torch.randn((vocab, rank_dim), dtype=torch.bfloat16, device=device) * 0.1,
            "successor": torch.randn((vocab, rank_dim), dtype=torch.bfloat16, device=device) * 0.1,
        }
        features = torch.randn((batch, depth, rank_dim), dtype=torch.bfloat16, device=device)
        unary = torch.randn((batch, depth, support), dtype=torch.float32, device=device)
        ids = torch.randint(0, vocab, (batch, depth, support), dtype=torch.int64, device=device)
        initial_pred = torch.randint(0, vocab, (batch,), dtype=torch.int64, device=device)
        state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
        state.generation.fill_(1)
        state.status.fill_(RUNNING)
        state.parameters.copy_(torch.tensor([1.0, 0.95, 0.0, 1.0, 0.0, 0.0], device=device))
        state.top_k.fill_(20)
        slots = torch.arange(batch, dtype=torch.int32, device=device)
        gens = torch.ones(batch, dtype=torch.int64, device=device)
        live = torch.tensor([batch], dtype=torch.int32, device=device)
        seed = torch.arange(batch, dtype=torch.int64, device=device) + 55
        base_offset = torch.zeros(batch, dtype=torch.int64, device=device)
        block_state = {
            "support_ids": torch.empty((depth, batch, DRAFT_CANDIDATES), dtype=torch.int64, device=device),
            "support_probabilities": torch.empty((depth, batch, DRAFT_CANDIDATES), dtype=torch.float32, device=device),
            "sampled": torch.empty((depth, batch), dtype=torch.int64, device=device),
            "valid": torch.empty((depth, batch), dtype=torch.bool, device=device),
        }
        return _WalkAOTModule(weights, features, unary, ids, initial_pred, state, slots, gens, live, seed, base_offset, block_state)

    r0, r1 = build_rank(101), build_rank(202)
    aot = torch.compile(
        _run_walk_aot,
        backend=lambda graph, inputs: GraphModuleSerializableCallable(graph),
        fullgraph=True,
        dynamic=False,
    ).aot_compile(((r0,), {}))
    assert aot.guard_check(r0)
    assert aot.guard_check(r1)
    aot(r0)
    aot(r1)
    assert r0.block_state["valid"].all() and r1.block_state["valid"].all()

