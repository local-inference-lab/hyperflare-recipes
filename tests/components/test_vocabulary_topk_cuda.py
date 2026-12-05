# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA and TP2 verification for sharded top-k target distributions and sparse chain verification."""

from datetime import timedelta
import math
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="set FLARE_RUN_CUDA_TESTS=1 on a CUDA host",
)


def _reference_topk_distributions(
    full_logits: torch.Tensor,
    state,
    slots: torch.Tensor,
    generations: torch.Tensor,
    live_rows: torch.Tensor,
    candidates: torch.Tensor,
    *,
    max_top_k: int,
    prefix_offset: int = 0,
    grammar_masks: torch.Tensor | None = None,
    grammar_mask_count: torch.Tensor | None = None,
    token_limits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 PyTorch reference matching PreparedVocabularyTopKDistributions."""
    from ignition.components.sampling import RUNNING

    device = full_logits.device
    batch, width, vocab = full_logits.shape
    rows = torch.arange(batch, device=device)
    safe = slots.long().clamp(0, state.capacity - 1)
    live_count = int(live_rows[0].item())
    selected = (
        (rows < live_count)
        & (0 <= live_count <= batch)
        & (slots >= 0)
        & (slots < state.capacity)
        & (state.generation[safe] == generations)
    )
    duplicates = ((slots[:, None] == slots[None, :]) & selected[None, :]).sum(-1) > 1
    live = selected & ~duplicates & (state.status[safe] == RUNNING)

    out_ids = torch.zeros((batch, width, max_top_k), dtype=torch.int64, device=device)
    out_probs = torch.zeros((batch, width, max_top_k), dtype=torch.float32, device=device)
    out_valid = torch.zeros((batch, width), dtype=torch.bool, device=device)
    token_ids = torch.arange(vocab, dtype=torch.int64, device=device)

    for r in range(batch):
        s_idx = int(safe[r].item())
        params = state.parameters[s_idx]
        temp = float(params[0].item())
        top_p = float(params[1].item())
        min_p = float(params[2].item())
        rep = float(params[3].item())
        pres = float(params[4].item())
        freq = float(params[5].item())
        k_req = int(state.top_k[s_idx].item())
        gram_en = bool(state.grammar_enabled[s_idx].item() != 0)
        neutral = (
            rep == 1.0
            and int(params[4].view(torch.int32).item()) == 0
            and int(params[5].view(torch.int32).item()) == 0
        )
        for c in range(width):
            prefix = c + prefix_offset
            score = full_logits[r, c].float().clone()
            prefix_ok = True
            if not neutral:
                count = state.histogram[s_idx].clone()
                for idx in range(prefix):
                    cand = int(candidates[r, idx].item())
                    if 0 <= cand < vocab:
                        count[cand] += 1
                    else:
                        prefix_ok = False
                adjusted = torch.where(score > 0.0, score / rep, score * rep)
                score = torch.where(count > 0, adjusted, score)
                score = score - (count > 0).float() * pres - count.float() * freq
            else:
                for idx in range(prefix):
                    cand = int(candidates[r, idx].item())
                    if not (0 <= cand < vocab):
                        prefix_ok = False
            score = score / (temp if temp > 0.0 else 1.0)
            gram_ok = True
            if gram_en:
                if grammar_masks is not None:
                    cnt = int(grammar_mask_count[s_idx].item())
                    gram_ok = prefix < cnt <= grammar_masks.shape[1]
                    words = grammar_masks[s_idx, prefix, token_ids // 32]
                else:
                    if width > 1:
                        gram_ok = prefix == 0
                    words = state.grammar_mask[s_idx, token_ids // 32]
                allowed = ((words >> (token_ids % 32)) & 1) != 0
                score = torch.where(allowed, score, torch.tensor(-float("inf"), device=device))

            limit_ok = True if token_limits is None else (c < int(token_limits[r].item()))
            has_nan = bool(torch.isnan(score).any().item())
            has_pos_inf = bool(torch.isposinf(score).any().item())
            max_val = float("nan") if has_nan else float(score.max().item())
            finite = (not has_nan) and (not has_pos_inf) and math.isfinite(max_val)
            temp_ok = math.isfinite(temp) and temp >= 0.0
            is_greedy = temp == 0.0
            policy_ok = is_greedy or (1 <= k_req <= max_top_k)
            top_p_ok = math.isfinite(top_p) and top_p >= 0.0
            min_p_ok = math.isfinite(min_p) and 0.0 <= min_p <= 1.0

            row_ok = (
                bool(live[r].item())
                and prefix_ok
                and limit_ok
                and gram_ok
                and finite
                and temp_ok
                and policy_ok
                and top_p_ok
                and min_p_ok
            )
            if not row_ok:
                out_valid[r, c] = False
                out_ids[r, c].zero_()
                out_probs[r, c].zero_()
                out_probs[r, c, 0] = 1.0
                continue

            # Exact deterministic ordering by (-score, +id) with -0.0 == +0.0.
            clean_score = torch.where(score == 0.0, torch.zeros_like(score), score)
            # Use stable sort ascending by ID first, then descending by score (stable).
            sorted_scores, sorted_ids = torch.sort(clean_score, descending=True, stable=True)
            k_cap = min(max_top_k, vocab)
            top_s = sorted_scores[:k_cap]
            top_i = sorted_ids[:k_cap]
            if is_greedy:
                active = torch.isfinite(top_s) & (torch.arange(k_cap, device=device) == 0)
            else:
                k_eff = min(k_req, max_top_k)
                k_pivot = top_s[k_eff - 1] if k_eff <= k_cap else torch.tensor(-float("inf"), device=device)
                active = torch.isfinite(top_s) & (top_s >= k_pivot)
            w = torch.where(active, torch.exp(top_s - top_s[0]), torch.zeros_like(top_s))
            p = w / w.sum()
            if top_p < 1.0:
                before = torch.cumsum(p, dim=0) - p
                in_prefix = active & ((torch.arange(k_cap, device=device) == 0) | (before < top_p))
                p_cutoff = torch.where(in_prefix, p, torch.tensor(float("inf"), device=device)).min()
                keep = active & (p >= p_cutoff)
            else:
                keep = active
            p = torch.where(keep, p, torch.zeros_like(p))
            p = p / p.sum()
            if min_p > 0.0:
                keep = keep & (p > 0.0) & (p >= p.max() * min_p)
            else:
                keep = keep & (p > 0.0)
            p = torch.where(keep, p, torch.zeros_like(p))
            mass = float(p.sum().item())
            if not (mass > 0.0 and math.isfinite(mass)):
                out_valid[r, c] = False
                out_probs[r, c, 0] = 1.0
                continue
            p = p / mass
            out_valid[r, c] = True
            out_ids[r, c, :k_cap] = torch.where(keep, top_i, torch.zeros_like(top_i))
            out_probs[r, c, :k_cap] = torch.where(keep, p, torch.zeros_like(p))
    return out_ids, out_probs, out_valid


def _assert_sparse_distributions_match(actual_ids, actual_probs, actual_valid, ref_ids, ref_probs, ref_valid):
    assert torch.equal(actual_valid, ref_valid)
    batch, width, _ = actual_ids.shape
    for r in range(batch):
        for c in range(width):
            if not ref_valid[r, c].item():
                assert torch.equal(actual_ids[r, c], torch.zeros_like(actual_ids[r, c]))
                expected_dummy = torch.zeros_like(actual_probs[r, c])
                expected_dummy[0] = 1.0
                assert torch.equal(actual_probs[r, c], expected_dummy)
                continue
            a_mask = actual_probs[r, c] > 0.0
            r_mask = ref_probs[r, c] > 0.0
            assert torch.equal(actual_ids[r, c][a_mask], ref_ids[r, c][r_mask]), f"row={r} col={c}"
            torch.testing.assert_close(
                actual_probs[r, c][a_mask], ref_probs[r, c][r_mask], atol=2e-6, rtol=2e-5,
            )
            torch.testing.assert_close(
                actual_probs[r, c].sum(), torch.tensor(1.0, device=actual_probs.device), atol=1e-5, rtol=1e-5,
            )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "batch,width,vocab,local_vocab,max_top_k,as_2d",
    [
        (1, 1, 257, 257, 32, False),
        (4, 8, 4093, 4100, 32, False),   # Padded local vocab + multi-chunk.
        (8, 8, 32700, 32768, 32, True),  # Streaming path + 2D [B*W, local_V] + padded tail.
        (2, 4, 20, 20, 32, False),       # V < max_top_k.
    ],
)
@torch.no_grad()
def test_vocabulary_topk_distributions_matches_reference_across_policies(
    dtype, batch, width, vocab, local_vocab, max_top_k, as_2d,
):
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gen = torch.Generator(device=device).manual_seed(4200 + batch * 13 + width * 7 + vocab)

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=max(4, batch))
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.full((batch,), 7, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    candidates = torch.randint(0, vocab, (batch, max(0, width - 1)), generator=gen, dtype=torch.int64, device=device)
    token_limits = torch.full((batch,), width, dtype=torch.int32, device=device)

    local_logits = torch.full((batch, width, local_vocab), float("nan"), dtype=dtype, device=device)
    full_logits = torch.randn((batch, width, vocab), generator=gen, dtype=torch.float32, device=device).to(dtype) * 3.0
    local_logits[:, :, :vocab].copy_(full_logits)
    logits_in = local_logits.view(batch * width, local_vocab) if as_2d else local_logits

    op = PreparedVocabularyTopKDistributions(
        logits_in, state, slots, gens, live, candidates,
        start=0, runtime=None, session=None, coordinator=None, name="topk.test",
        max_top_k=max_top_k, token_limits=token_limits,
    )
    op.prepare()
    for kernel in op.operations:
        kernel.compiled._init_handles()
        assert kernel.compiled.n_spills == 0

    modes = (
        "default_k20_p95",
        "k1_greedy_temp0_negk",
        "k1_greedy_temp0_k64",
        "k5_p50_minp05",
        "k32_p100_minp20",
        "k20_p0_floor",
        "penalties_and_prefix",
        "signed_zero_penalties",
        "ties_and_signed_zero",
        "grammar_2d",
        "grammar_all_masked",
        "grammar_hides_nan",
        "nan_and_posinf_invalidation",
        "all_neginf",
        "out_of_contract_topk_zero",
        "out_of_contract_topk_64",
        "invalid_sampling_params",
        "invalid_prefix_and_limits",
        "inactive_duplicate_stale",
    )

    for mode in modes:
        state.generation.fill_(7)
        state.status.fill_(RUNNING)
        state.histogram.copy_(torch.randint(0, 3, state.histogram.shape, generator=gen, dtype=torch.int32, device=device))
        state.parameters.copy_(torch.tensor([1.0, 0.95, 0.0, 1.0, 0.0, 0.0], device=device))
        state.top_k.fill_(min(20, max_top_k))
        state.grammar_mask.fill_(-1)
        state.grammar_enabled.zero_()
        slots.copy_(torch.arange(batch, dtype=torch.int32, device=device))
        gens.fill_(7)
        live.fill_(batch)
        if width > 1:
            candidates.copy_(torch.randint(0, vocab, (batch, width - 1), generator=gen, dtype=torch.int64, device=device))
        token_limits.fill_(width)
        full_logits.copy_(torch.randn((batch, width, vocab), generator=gen, dtype=torch.float32, device=device).to(dtype) * 3.0)
        # Keep NaN in padded tail on every mode to prove padded NaNs never poison valid rows.
        local_logits.fill_(float("nan"))
        local_logits[:, :, :vocab].copy_(full_logits)

        if mode == "k1_greedy_temp0_negk":
            state.parameters[:, 0] = 0.0
            state.top_k.fill_(-1)
        elif mode == "k1_greedy_temp0_k64":
            state.parameters[:, 0] = 0.0
            state.top_k.fill_(64)
        elif mode == "k5_p50_minp05":
            state.parameters.copy_(torch.tensor([0.7, 0.5, 0.05, 1.0, 0.0, 0.0], device=device))
            state.top_k.fill_(5)
        elif mode == "k32_p100_minp20":
            state.parameters.copy_(torch.tensor([0.85, 1.0, 0.20, 1.0, 0.0, 0.0], device=device))
            state.top_k.fill_(max_top_k)
        elif mode == "k20_p0_floor":
            state.parameters[:, 1] = 0.0
            state.top_k.fill_(min(20, max_top_k))
        elif mode == "penalties_and_prefix":
            state.parameters.copy_(torch.tensor([0.75, 0.9, 0.02, 1.3, 0.25, 0.15], device=device))
            if width > 1:
                candidates.fill_(3)
                full_logits[:, :, 3] = 8.0
                local_logits[:, :, :vocab].copy_(full_logits)
        elif mode == "signed_zero_penalties":
            state.parameters[:, 4] = -0.0
            state.parameters[:, 5] = -0.0
            full_logits.zero_()
            full_logits[:, :, 0::2] = -0.0
            local_logits[:, :, :vocab].copy_(full_logits)
        elif mode == "ties_and_signed_zero":
            full_logits.fill_(1.5)
            full_logits[:, :, 0::3] = 1.5
            local_logits[:, :, :vocab].copy_(full_logits)
        elif mode == "grammar_2d":
            state.grammar_enabled.fill_(1)
            state.grammar_mask.copy_(
                torch.randint(-2**31, 2**31 - 1, state.grammar_mask.shape, generator=gen, dtype=torch.int64, device=device).to(torch.int32)
            )
            state.grammar_mask[:, 0] |= 1  # Ensure at least token 0 is allowed.
        elif mode == "grammar_all_masked":
            state.grammar_enabled.fill_(1)
            state.grammar_mask.zero_()
        elif mode == "grammar_hides_nan":
            state.grammar_enabled.fill_(1)
            state.grammar_mask.fill_(-1)
            state.grammar_mask[:, 0] &= ~2  # Disallow token 1.
            full_logits[:, :, 1] = float("nan")
            local_logits[:, :, :vocab].copy_(full_logits)
        elif mode == "nan_and_posinf_invalidation":
            full_logits[0, 0, min(7, vocab - 1)] = float("nan")
            if width > 1:
                full_logits[0, 1, min(11, vocab - 1)] = float("inf")
            local_logits[:, :, :vocab].copy_(full_logits)
        elif mode == "all_neginf":
            full_logits[0, 0].fill_(-float("inf"))
            local_logits[:, :, :vocab].copy_(full_logits)
        elif mode == "out_of_contract_topk_zero":
            state.top_k.fill_(0)
        elif mode == "out_of_contract_topk_64":
            state.top_k.fill_(max_top_k + 1)
        elif mode == "invalid_sampling_params":
            state.parameters[0, 1] = float("inf")
            if batch >= 2:
                state.parameters[1, 1] = float("nan")
            if batch >= 3:
                state.parameters[2, 2] = 1.5
            if batch >= 4:
                state.parameters[3, 0] = -0.5
            if batch >= 5:
                state.parameters[4, 0] = float("inf")
            if batch >= 6:
                state.parameters[5, 0] = float("nan")
        elif mode == "invalid_prefix_and_limits":
            if width > 1:
                candidates[0, 0] = -1
                if batch > 1:
                    candidates[1, 0] = vocab + 2
                token_limits[0] = max(1, width // 2)
        elif mode == "inactive_duplicate_stale":
            live.fill_(max(1, batch - 1))
            if batch >= 2:
                gens[-1] = 99
            if batch >= 3:
                slots[1] = slots[0]
            if batch >= 4:
                state.status[2] = 0

        ids, probs, valid = op()
        ref_ids, ref_probs, ref_valid = _reference_topk_distributions(
            full_logits, state, slots, gens, live, candidates,
            max_top_k=max_top_k, token_limits=token_limits,
        )
        torch.cuda.synchronize()
        _assert_sparse_distributions_match(ids, probs, valid, ref_ids, ref_probs, ref_valid)


@torch.no_grad()
def test_vocabulary_topk_3d_grammar_and_mutation_metadata():
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors, kernel_side_table
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    batch, width, vocab, max_top_k = 4, 4, 2048, 32
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.generation.fill_(5)
    state.status.fill_(RUNNING)
    state.parameters.copy_(torch.tensor([0.9, 0.95, 0.02, 1.0, 0.0, 0.0], device=device))
    state.top_k.fill_(16)
    state.grammar_enabled.copy_(torch.tensor([1, 1, 0, 1], dtype=torch.int32, device=device))
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.full((batch,), 5, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    candidates = torch.randint(0, vocab, (batch, width - 1), dtype=torch.int64, device=device)
    gmask = torch.zeros((batch, width, (vocab + 31) // 32), dtype=torch.int32, device=device)
    # Distinct allowed words per conditional prefix column.
    for col in range(width):
        gmask[:, col, col] = 0xFFFF
    gcount = torch.tensor([width, 2, width, width + 1], dtype=torch.int32, device=device)
    logits = torch.randn((batch, width, vocab), dtype=torch.bfloat16, device=device) * 2.0

    op = PreparedVocabularyTopKDistributions(
        logits, state, slots, gens, live, candidates,
        start=0, runtime=None, session=None, coordinator=None, name="topk.3d",
        max_top_k=max_top_k, grammar_masks=gmask, grammar_mask_count=gcount,
    )
    op.prepare()
    ids, probs, valid = op()
    ref_ids, ref_probs, ref_valid = _reference_topk_distributions(
        logits, state, slots, gens, live, candidates,
        max_top_k=max_top_k, grammar_masks=gmask, grammar_mask_count=gcount,
    )
    torch.cuda.synchronize()
    _assert_sparse_distributions_match(ids, probs, valid, ref_ids, ref_probs, ref_valid)
    # Slot 0: all 4 cols valid; slot 1: only cols 0..1 valid (gcount=2); slot 2: grammar disabled -> all valid;
    # slot 3: gcount > GRAMMAR_ROWS -> all invalid.
    assert valid[0].tolist() == [True, True, True, True]
    assert valid[1].tolist() == [True, True, False, False]
    assert valid[2].tolist() == [True, True, True, True]
    assert valid[3].tolist() == [False, False, False, False]

    # Verify Triton mutation analysis sees only output tensors on both kernels.
    expected_mutated = ({"OutKeys"}, {"OutIds", "OutProbs", "OutValid"})
    for prep_op, exp in zip(op.operations, expected_mutated, strict=True):
        kernel = prep_op.kernel
        args_map = dict(zip(kernel.arg_names, prep_op.args))
        constants = {k: v for k, v in args_map.items() if not isinstance(v, torch.Tensor)}
        constants.update({k: v for k, v in prep_op.options.items() if k in kernel.arg_names})
        tensors = {k: v for k, v in args_map.items() if isinstance(v, torch.Tensor)}
        mutated = set(get_mutated_tensors(
            kernel_side_table.add_kernel(kernel),
            kernel_side_table.add_constant_args(constants),
            tensors,
            {},
        ))
        assert mutated == exp

    # Verify functional(dynamic_inputs=False) honors runtime row overrides on run().
    op.functional(dynamic_inputs=False)
    override_live = torch.tensor([1], dtype=torch.int32, device=device)
    _, _, override_valid = op.run(logits, candidates, live_rows=override_live)
    torch.cuda.synchronize()
    assert override_valid[0].tolist() == [True, True, True, True]
    assert not override_valid[1:].any().item()


@pytest.mark.parametrize("width", [1, 8])
@torch.no_grad()
def test_sparse_chain_verification_contracts_padding_token_zero_and_cuda_graph(width):
    """Test W=1 and W=8, token_limits, token-0 padding collisions, invalidation, commit ABI, and CUDA graph."""
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from ignition.preparation.compilation import compile_forward
    from hyperflare_recipes.components.speculation import PreparedSpeculativeCommit, SpeculativeRngState
    from hyperflare_recipes.components.vocabulary_topk import PreparedSparseChainVerification

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    batch, vocab, k_t, s_d = 8, 1024, 32, 64

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.generation.fill_(7)
    state.status.fill_(RUNNING)
    state.max_new_tokens.fill_(32)
    state.pending_token.fill_(5)
    state.seed.copy_(torch.arange(batch, dtype=torch.int64, device=device) + 101)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.full((batch,), 7, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    rng = SpeculativeRngState.allocate(device, capacity=batch)
    rng.generation.fill_(7)

    target_ids = torch.zeros((batch, width, k_t), dtype=torch.int64, device=device)
    target_probs = torch.zeros((batch, width, k_t), dtype=torch.float32, device=device)
    target_valid = torch.ones((batch, width), dtype=torch.bool, device=device)
    draft_ids = torch.zeros((batch, width - 1, s_d), dtype=torch.int64, device=device)
    draft_probs = torch.zeros((batch, width - 1, s_d), dtype=torch.float32, device=device)
    drafts = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device)
    token_limits = torch.full((batch,), width, dtype=torch.int32, device=device)

    # Row 0: token 0 active with 62 zero-prob padding slots (id=0, prob=0.0) in draft and 29 in target.
    target_ids[:, :, 0] = 0
    target_probs[:, :, 0] = 0.2
    target_ids[:, :, 1] = 5
    target_probs[:, :, 1] = 0.3
    target_ids[:, :, 2] = 9
    target_probs[:, :, 2] = 0.5
    if width > 1:
        draft_ids[:, :, 0] = 0
        draft_probs[:, :, 0] = 0.4
        draft_ids[:, :, 1] = 5
        draft_probs[:, :, 1] = 0.6
        drafts.zero_()  # Propose token 0 at every step.
        # Row 1: partial token_limit = 3; corrupt draft beyond limit to prove tail is ignored.
        token_limits[1] = 3
        draft_probs[1, 2:, :] = float("nan")
        target_valid[1, 3:] = False
        # Row 2: invalid draft prob sum (0.5).
        draft_probs[2, 0, 1] = 0.1
        # Row 3: NaN in draft prob.
        draft_probs[3, 0, 1] = float("nan")
        # Row 4: out-of-range token ID with positive prob in draft.
        draft_ids[4, 0, 1] = vocab + 5
        # Row 5: out-of-range token_limit = width + 2 invalidates without OOB access.
        token_limits[5] = width + 2
        # Row 6: token_limit = 0 invalidates without OOB access.
        token_limits[6] = 0
        # Row 7: inactive via status != RUNNING.
        state.status[7] = 0
    else:
        token_limits[1] = 2  # Out of range for W=1.
        target_probs[2, 0, 0] = 0.9  # Bad target mass sum.
        target_probs[3, 0, 0] = float("nan")
        target_ids[4, 0, 2] = vocab + 3  # Positive prob on OOB token ID.
        target_valid[5, 0] = False
        token_limits[6] = 0
        state.status[7] = 0

    op = PreparedSparseChainVerification(
        draft_ids, draft_probs, drafts, target_ids, target_probs,
        state, slots, gens, live, rng=rng,
        draft_valid=draft_valid, target_valid=target_valid, token_limits=token_limits,
    )
    op.prepare()
    op.kernel.compiled._init_handles()
    assert op.kernel.compiled.n_spills == 0

    out = op()
    torch.cuda.synchronize()

    if width > 1:
        assert out.valid.tolist() == [True, True, False, False, False, False, False, False]
        # Row 0: p(0)=0.2, q(0)=0.4 -> ratio 0.5 at every step -> survival = [0.5, 0.25, 0.125, ...].
        expected_surv = [0.5 ** (k + 1) for k in range(width - 1)]
        torch.testing.assert_close(out.survival[0].cpu(), torch.tensor(expected_surv), atol=1e-6, rtol=1e-6)
        # Strict monotonicity on row 0 and row 1.
        assert (out.survival[0, :-1] >= out.survival[0, 1:]).all()
        torch.testing.assert_close(out.survival[1, :2].cpu(), torch.tensor([0.5, 0.25]), atol=1e-6, rtol=1e-6)
        assert (out.survival[1, 2:] == -1.0).all()
        # Whenever row 0 rejects before bonus, residual max(p - q, 0) places full mass on token 9.
        acc0 = int(out.accepted_drafts[0].item())
        assert out.proposed_count[0].item() == acc0 + 1
        assert out.offered_drafts[0].item() == width - 1
        assert out.rng_increment[0].item() == op.draw_reservation
        if acc0 < width - 1:
            assert out.token_ids[0, acc0].item() == 9
        assert (out.token_ids[0, acc0 + 1:] == -1).all()
        # Invalid rows have exact ABI defaults.
        for bad in range(2, batch):
            assert (out.token_ids[bad] == -1).all()
            assert (out.survival[bad] == -1.0).all()
            assert out.accepted_drafts[bad].item() == 0
            assert out.proposed_count[bad].item() == 0
            assert out.rng_increment[bad].item() == 0
    else:
        assert out.valid.tolist() == [True, False, False, False, False, False, False, False]
        assert out.accepted_drafts[0].item() == 0
        assert out.proposed_count[0].item() == 1
        assert out.offered_drafts[0].item() == 0
        assert out.rng_increment[0].item() == 4
        assert out.token_ids[0, 0].item() in (0, 5, 9)
        for bad in range(1, batch):
            assert out.token_ids[bad, 0].item() == -1
            assert out.proposed_count[bad].item() == 0
            assert out.rng_increment[bad].item() == 0

    # Verify functional + torch.compile + CUDA graph capture with alloc_delta == 0 + PreparedSpeculativeCommit ABI.
    op_func = PreparedSparseChainVerification(
        draft_ids, draft_probs, drafts, target_ids, target_probs,
        state, slots, gens, live, rng=rng,
        draft_valid=draft_valid, target_valid=target_valid, token_limits=token_limits,
    )
    op_func.prepare()
    op_func.functional()

    completion = CompletionOutputs.allocate((2, batch, VECTOR_TOKENS_FIELD + width), device=device)
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    sequence = torch.ones((1,), dtype=torch.int64, device=device)
    inputs = torch.zeros((batch, width), dtype=torch.int64, device=device)
    inputs[:, 0] = 5
    if width > 1:
        inputs[:, 1:] = drafts
    dummy_logits = torch.zeros((batch, width, vocab), dtype=torch.bfloat16, device=device)
    commit = PreparedSpeculativeCommit(
        state, out, inputs, slots, gens, live, completion, frame, sequence,
        logits=dummy_logits, rng=rng, draft_context_lag=0, token_limits=token_limits,
    )
    commit.prepare()
    commit.functional()

    captured_tokens = torch.empty((batch, width), dtype=torch.int64, device=device)
    captured_valid = torch.empty((batch,), dtype=torch.bool, device=device)

    def step():
        acc = op_func.run(draft_ids, draft_probs, drafts, target_ids, target_probs,
                          draft_valid=draft_valid, target_valid=target_valid, token_limits=token_limits)
        captured_tokens.copy_(acc.token_ids)
        captured_valid.copy_(acc.valid)

    compiled = compile_forward(step)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before
    assert torch.equal(captured_tokens, out.token_ids)
    assert torch.equal(captured_valid, out.valid)
    graph.reset()

    # Verify functional(dynamic_inputs=False) honors runtime row overrides on run().
    override_live = torch.tensor([0], dtype=torch.int32, device=device)
    acc_override = op_func.run(
        draft_ids, draft_probs, drafts, target_ids, target_probs,
        draft_valid=draft_valid, target_valid=target_valid, token_limits=token_limits,
        live_rows=override_live,
    )
    torch.cuda.synchronize()
    assert not acc_override.valid.any().item()

    # Run commit on row 0's acceptance to confirm exact ABI compatibility.
    state.status.fill_(RUNNING)
    state.generated_tokens.zero_()
    state.pending_token.fill_(5)
    committed = commit(dummy_logits, acceptance=out, inputs=inputs, token_limits=token_limits)
    torch.cuda.synchronize()
    assert committed.emitted_count[0].item() == out.proposed_count[0].item()


@torch.no_grad()
def test_sparse_chain_verification_statistical_fidelity_and_holey_residual():
    """Verify exact acceptance rate, holey residual CDF sampling, zero-mass fallback, and target marginal."""
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_recipes.components.speculation import SpeculativeRngState
    from hyperflare_recipes.components.vocabulary_topk import PreparedSparseChainVerification

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    batch, width, vocab, k_t, s_d = 64, 2, 128, 8, 8
    rounds = 256  # 64 * 256 = 16,384 independent trials.

    # Choose p and q with holes in residual max(p - q, 0):
    # tokens:   [  0,    3,    7,   11,   19]
    # target p: [0.30, 0.25, 0.15, 0.20, 0.10]
    # draft  q: [0.50, 0.10, 0.30, 0.05, 0.05]
    # residual: [0.00, 0.15, 0.00, 0.15, 0.05] -> normalized [0, 3/7, 0, 3/7, 1/7] (holes at indices 0 and 2).
    toks = [0, 3, 7, 11, 19]
    p_vals = [0.30, 0.25, 0.15, 0.20, 0.10]
    q_vals = [0.50, 0.10, 0.30, 0.05, 0.05]
    expected_accept = sum(min(p, q) for p, q in zip(p_vals, q_vals))  # 0.30+0.10+0.15+0.05+0.05 = 0.65

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    state.seed.copy_(torch.arange(batch, dtype=torch.int64, device=device) + 7777)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.ones((batch,), dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    rng = SpeculativeRngState.allocate(device, capacity=batch)
    rng.generation.fill_(1)

    target_ids = torch.zeros((batch, width, k_t), dtype=torch.int64, device=device)
    target_probs = torch.zeros((batch, width, k_t), dtype=torch.float32, device=device)
    draft_ids = torch.zeros((batch, width - 1, s_d), dtype=torch.int64, device=device)
    draft_probs = torch.zeros((batch, width - 1, s_d), dtype=torch.float32, device=device)
    for idx, (t, pv, qv) in enumerate(zip(toks, p_vals, q_vals)):
        target_ids[:, :, idx] = t
        target_probs[:, :, idx] = pv
        draft_ids[:, :, idx] = t
        draft_probs[:, :, idx] = qv
    drafts = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)

    op = PreparedSparseChainVerification(
        draft_ids, draft_probs, drafts, target_ids, target_probs,
        state, slots, gens, live, rng=rng,
    )
    op.prepare()

    gen = torch.Generator(device=device).manual_seed(9991)
    q_tensor = torch.tensor(q_vals, device=device)
    tok_tensor = torch.tensor(toks, dtype=torch.int64, device=device)
    emitted_counts = torch.zeros((vocab,), dtype=torch.int64, device=device)
    residual_counts = torch.zeros((vocab,), dtype=torch.int64, device=device)
    accepted_total = 0
    rejected_total = 0

    for _ in range(rounds):
        sampled_idx = torch.multinomial(q_tensor.expand(batch, -1), 1, generator=gen).squeeze(-1)
        drafts[:, 0].copy_(tok_tensor[sampled_idx])
        out = op()
        assert out.valid.all()
        emitted_counts.scatter_add_(0, out.token_ids[:, 0], torch.ones((batch,), dtype=torch.int64, device=device))
        rejected = out.accepted_drafts == 0
        if rejected.any():
            rej_toks = out.token_ids[rejected, 0]
            residual_counts.scatter_add_(0, rej_toks, torch.ones_like(rej_toks))
            rejected_total += int(rejected.sum().item())
        accepted_total += int(out.accepted_drafts.sum().item())
        rng.target_offset.add_(op.draw_reservation)

    total = batch * rounds
    emp_accept = accepted_total / total
    se_accept = math.sqrt(expected_accept * (1.0 - expected_accept) / total)
    assert abs(emp_accept - expected_accept) < 4.5 * se_accept, f"emp={emp_accept}, exp={expected_accept}"

    # Residual tokens exclude holes (tokens 0 and 7, where p <= q).
    assert residual_counts[0].item() == 0 and residual_counts[7].item() == 0
    for tok, exp_res in ((3, 3 / 7), (11, 3 / 7), (19, 1 / 7)):
        emp_res = residual_counts[tok].item() / rejected_total
        se_res = math.sqrt(exp_res * (1.0 - exp_res) / rejected_total)
        assert abs(emp_res - exp_res) < 4.5 * se_res, f"tok={tok}: emp={emp_res}, exp={exp_res}"

    # Marginal distribution of emitted token 0 matches target p.
    chi2 = 0.0
    for tok, pv in zip(toks, p_vals):
        expected_n = pv * total
        observed_n = emitted_counts[tok].item()
        chi2 += (observed_n - expected_n) ** 2 / expected_n
    assert emitted_counts.sum().item() == total
    # 4 degrees of freedom: p=1e-4 threshold is 23.51.
    assert chi2 < 23.5, f"chi2={chi2} exceeded 4-dof threshold"

    # Zero-mass residual fallback: q == p, force draft with q_x == 0 and p_x == 0 so step rejects
    # while max(p - q, 0) == 0 everywhere.
    draft_probs.copy_(target_probs[:, :1, :])
    drafts.fill_(99)  # Token 99 has q(99) = 0 and p(99) = 0, so step rejects with zero residual mass.
    out_fb = op()
    assert out_fb.valid.all()
    assert (out_fb.accepted_drafts == 0).all()
    emitted_fb = out_fb.token_ids[:, 0].cpu().tolist()
    assert all(tok in toks for tok in emitted_fb)

    # Zero draft mass with positive target mass (q_x == 0, p_x > 0) accepts with ratio 1.0.
    draft_ids.zero_()
    draft_probs.zero_()
    draft_ids[:, 0, 0] = 0
    draft_probs[:, 0, 0] = 1.0
    drafts.fill_(3)  # Token 3 has q(3) = 0 and p(3) = 0.25.
    out_zero_q = op()
    assert out_zero_q.valid.all()
    assert (out_zero_q.accepted_drafts == 1).all()
    assert (out_zero_q.token_ids[:, 0] == 3).all()
    torch.testing.assert_close(out_zero_q.survival[:, 0].cpu(), torch.ones((batch,)), atol=1e-6, rtol=1e-6)


class _TopKRankModule:
    def __init__(self, op, logits, candidates, out_ids, out_probs, out_valid):
        self.op = op
        self.logits = logits
        self.candidates = candidates
        self.out_ids, self.out_probs, self.out_valid = out_ids, out_probs, out_valid

    def __call__(self):
        ids, probs, valid = self.op.run(self.logits, self.candidates)
        self.out_ids.copy_(ids)
        self.out_probs.copy_(probs)
        self.out_valid.copy_(valid)


class _FakeAllGather:
    def __init__(self, source, output, *, runtime, session, coordinator, name):
        del source, output, session, coordinator, name
        self.world = runtime.world_size
        self.captured = None
        self.gathered = None

    def functional(self, *, session=None):
        del session
        return self

    def __call__(self, packet):
        if self.gathered is not None:
            return self.gathered
        self.captured = packet.clone()
        return packet.repeat(1, self.world)


@torch.no_grad()
def test_vocabulary_topk_tp_aot_guards_share_compiled_forward(monkeypatch):
    """Distinct TP ranks with different vocabulary_offset values satisfy one AOT-compiled guard set."""
    from types import SimpleNamespace
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from ignition.preparation.aot import aot_forward
    from hyperflare_recipes.components import vocabulary_topk
    from hyperflare_recipes.components.vocabulary_topk import (
        PreparedVocabularyTopKDistributions,
        topk_packet_bf16_cols,
    )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    batch, width, local_vocab, world, max_top_k = 4, 8, 4096, 2, 32
    vocab = local_vocab * world
    cols = topk_packet_bf16_cols(max_top_k)

    full_logits = torch.randn((batch, width, vocab), dtype=torch.bfloat16, device=device)
    shards = [full_logits[:, :, r * local_vocab:(r + 1) * local_vocab].contiguous() for r in range(world)]
    monkeypatch.setattr(vocabulary_topk, "PreparedAllGather", _FakeAllGather)

    def build_rank(rank):
        state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
        state.generation.fill_(3)
        state.status.fill_(RUNNING)
        state.parameters.copy_(torch.tensor([0.9, 0.95, 0.0, 1.0, 0.0, 0.0], device=device))
        state.top_k.fill_(20)
        slots = torch.arange(batch, dtype=torch.int32, device=device)
        gens = torch.full((batch,), 3, dtype=torch.int64, device=device)
        live = torch.tensor([batch], dtype=torch.int32, device=device)
        candidates = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
        op = PreparedVocabularyTopKDistributions(
            shards[rank], state, slots, gens, live, candidates,
            start=rank * local_vocab, runtime=SimpleNamespace(world_size=world),
            session=None, coordinator=None, name=f"aot.r{rank}",
            max_top_k=max_top_k,
        )
        op.prepare()
        op.functional()
        out_ids = torch.empty((batch, width, max_top_k), dtype=torch.int64, device=device)
        out_probs = torch.empty((batch, width, max_top_k), dtype=torch.float32, device=device)
        out_valid = torch.empty((batch, width), dtype=torch.bool, device=device)
        return _TopKRankModule(op, shards[rank], candidates, out_ids, out_probs, out_valid)

    r0 = build_rank(0)
    r1 = build_rank(1)
    # Capture each rank's real packet and form the exact 2-rank gathered tensor.
    r0()
    r1()
    assert r0.op.gather.captured.shape == (batch * width, cols)
    assert r1.op.gather.captured.shape == (batch * width, cols)
    gathered = torch.cat((r0.op.gather.captured, r1.op.gather.captured), dim=-1).contiguous()
    r0.op.gather.gathered = gathered
    r1.op.gather.gathered = gathered

    aot = aot_forward(r0)
    assert aot.guard_check(r0)
    assert aot.guard_check(r1)
    aot(r0)
    aot(r1)
    assert r0.out_valid.all() and r1.out_valid.all()
    assert torch.equal(r0.out_ids, r1.out_ids)
    assert torch.equal(r0.out_probs.view(torch.int32), r1.out_probs.view(torch.int32))


@torch.no_grad()
def test_sparse_draft_block_broadcast_integrates_with_sparse_verification_on_cuda():
    """PreparedDraftBlockBroadcast(write_dense=False) feeds PreparedSparseChainVerification with token-0 active."""
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_recipes.components.draft_sampling import (
        PreparedDraftBlockBroadcast,
        PreparedDraftDistribution,
    )
    from hyperflare_recipes.components.speculation import SpeculativeRngState
    from hyperflare_recipes.components.vocabulary_topk import (
        PreparedSparseChainVerification,
        PreparedVocabularyTopKDistributions,
    )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    batch, width, vocab, support = 4, 4, 2048, 16
    depth = width - 1

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.generation.fill_(5)
    state.status.fill_(RUNNING)
    state.parameters.copy_(torch.tensor([0.9, 0.95, 0.0, 1.0, 0.0, 0.0], device=device))
    state.top_k.fill_(16)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.full((batch,), 5, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    seed = torch.arange(batch, dtype=torch.int64, device=device) + 313
    base_offset = torch.zeros((batch,), dtype=torch.int64, device=device)
    sampled = torch.zeros((batch,), dtype=torch.int64, device=device)
    drafts = torch.zeros((batch, depth), dtype=torch.int64, device=device)
    draft_valid = torch.zeros((batch, depth), dtype=torch.bool, device=device)
    limits = torch.full((batch,), width, dtype=torch.int32, device=device)
    active = torch.ones((batch,), dtype=torch.bool, device=device)

    shortlist_ids = torch.arange(support, dtype=torch.int64, device=device).view(1, 1, support).expand(batch, depth, support).contiguous()
    shortlist_scores = torch.full((batch, depth, support), -3.0, dtype=torch.float32, device=device)
    # Put high probability on token 0 so scatter-padding deduplication is exercised on CUDA.
    shortlist_scores[:, :, 0] = 4.0
    shortlist_scores[:, :, 1] = 3.0
    logits_ex = torch.zeros((batch, 1, vocab), dtype=torch.float32, device=device)

    proposals = []
    for i in range(depth):
        p = PreparedDraftDistribution(
            logits_ex, state, slots, gens, live, drafts,
            prefix_offset=i, seed=seed, offset=base_offset, sampled=sampled,
        )
        p.bind_shortlist_scores(shortlist_scores[:, i], shortlist_ids[:, i])
        p.prepare()
        proposals.append(p)
    block = PreparedDraftBlockBroadcast(
        proposals, drafts, None, draft_valid, sampled,
        runtime=None, session=None, coordinator=None, name="cuda.sparse.block",
        write_dense=False,
    )
    for p in proposals:
        p.functional()

    block_state = block.begin(device)
    for i, sampler in enumerate(proposals):
        scratch = {k: torch.empty(sh, dtype=dt, device=device) for k, (sh, dt) in sampler.layout.items()}
        scratch["support_ids"] = block_state["support_ids"][i]
        scratch["support_probabilities"] = block_state["support_probabilities"][i]
        sampler.run(
            scratch, None,
            shortlist_scores=shortlist_scores[:, i], shortlist_ids=shortlist_ids[:, i],
            candidates=drafts, seed=seed, offset=base_offset + 4 * i, sampled=sampled,
        )
        drafts[:, i].copy_(sampled)
        block.retain(block_state, i, scratch, sampled)

    sup_ids, sup_probs = block.finish(block_state, drafts, None, draft_valid, sampled, active, limits)
    torch.testing.assert_close(sup_probs.sum(-1), torch.ones((batch, depth), device=device), atol=1e-5, rtol=1e-5)

    target_logits = torch.randn((batch, width, vocab), dtype=torch.bfloat16, device=device)
    target_logits[:, :, 0] = 4.0
    target_logits[:, :, 1] = 3.0
    target = PreparedVocabularyTopKDistributions(
        target_logits, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="cuda.sparse.target",
        max_top_k=32, token_limits=limits,
    )
    target.prepare()
    t_ids, t_probs, t_valid = target()

    rng = SpeculativeRngState.allocate(device, capacity=batch)
    rng.generation.fill_(5)
    verify = PreparedSparseChainVerification(
        sup_ids, sup_probs, drafts, t_ids, t_probs,
        state, slots, gens, live, rng=rng,
        draft_valid=draft_valid, target_valid=t_valid, token_limits=limits,
    )
    verify.prepare()
    out = verify()
    torch.cuda.synchronize()
    assert out.valid.all()
    assert (out.proposed_count >= 1).all()
    assert (out.proposed_count <= width).all()


def _tp2_rank(rank, rendezvous, vocab, local_vocab):
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.collectives import create_all_gather_runtime
    from hyperflare_recipes.components.speculation import SpeculativeRngState
    from hyperflare_recipes.components.vocabulary_topk import (
        PreparedSparseChainVerification,
        PreparedVocabularyTopKDistributions,
        topk_packet_bf16_cols,
    )

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(minutes=3),
    )
    coordinator = CollectivePreparation(dist.group.WORLD)
    batch, width, max_top_k, s_d = 4, 8, 32, 64
    topk_cols = topk_packet_bf16_cols(max_top_k)
    runtime = create_all_gather_runtime(
        dist.group.WORLD, device, max_rows=batch * width, columns=topk_cols * 2,
    )

    gen = torch.Generator().manual_seed(20260)
    full_logits = (torch.randn((batch, width, vocab), generator=gen, dtype=torch.float32) * 3.0).to(torch.bfloat16)
    # Row 0: exact cross-rank ties across the full vocabulary.
    full_logits[0, 0].fill_(2.0)
    # Row 1, col 1: NaN strictly on rank 1 to test cross-rank NaN invalidation.
    full_logits[1, 1, local_vocab + 5] = float("nan")
    # Row 2: normal finite logits with a rank-1 winner.
    full_logits[2, :, local_vocab + 7] = 12.0

    start = rank * local_vocab
    covered = min(local_vocab, vocab - start)
    local_logits = torch.full((batch, width, local_vocab), float("nan"), dtype=torch.bfloat16, device=device)
    local_logits[:, :, :covered].copy_(full_logits[:, :, start:start + covered].to(device))

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.generation.fill_(9)
    state.status.fill_(RUNNING)
    state.seed.copy_(torch.arange(batch, dtype=torch.int64, device=device) + 909)
    state.parameters.copy_(torch.tensor([0.8, 0.95, 0.02, 1.15, 0.1, 0.05], device=device))
    state.top_k.fill_(20)
    # Row 0: top_p=1.0 and zero histogram so all 20 tied tokens survive with ascending IDs 0..19.
    state.parameters[0, 1] = 1.0
    # Row 3: greedy temperature == 0 with top_k = -1.
    state.parameters[3, 0] = 0.0
    state.top_k[3] = -1
    state.histogram.copy_(torch.randint(0, 3, state.histogram.shape, generator=gen, dtype=torch.int32).to(device))
    state.histogram[0].zero_()

    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.full((batch,), 9, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    drafts = torch.randint(0, vocab, (batch, width - 1), generator=gen, dtype=torch.int64).to(device)
    drafts[2].fill_(local_vocab + 7)
    draft_support_ids = torch.zeros((batch, width - 1, s_d), dtype=torch.int64, device=device)
    draft_support_probs = torch.zeros((batch, width - 1, s_d), dtype=torch.float32, device=device)
    draft_support_ids[:, :, 0] = drafts
    draft_support_probs[:, :, 0] = 0.7
    draft_support_ids[:, :, 1] = 0
    draft_support_probs[:, :, 1] = 0.3
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device)
    token_limits = torch.tensor([width, width, 5, width], dtype=torch.int32, device=device)
    rng = SpeculativeRngState.allocate(device, capacity=batch)
    rng.generation.fill_(9)

    graph = call = None
    try:
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"topk-tp2-{vocab}",
            workload_schema="topk-tp2-v1",
            numerical_policy="fp32",
            coordinator=coordinator,
            autotune_effort="off",
        ) as session:
            target = PreparedVocabularyTopKDistributions(
                local_logits, state, slots, gens, live, drafts,
                start=start, runtime=runtime, session=session, coordinator=coordinator,
                name="target", max_top_k=max_top_k, token_limits=token_limits,
            )
            target.prepare()
            verify = PreparedSparseChainVerification(
                draft_support_ids, draft_support_probs, drafts, target.ids, target.probabilities,
                state, slots, gens, live, rng=rng,
                draft_valid=draft_valid, target_valid=target.valid, token_limits=token_limits,
            )
            verify.prepare()

            # Verify zero spills and identical compiled hashes across both TP ranks.
            for op in (*target.operations, verify.kernel):
                op.compiled._init_handles()
                assert op.compiled.n_spills == 0
            hashes = [None, None]
            local_hashes = [op.compiled.hash for op in target.operations] + [verify.kernel.compiled.hash]
            dist.all_gather_object(hashes, local_hashes)
            assert hashes[0] == hashes[1], "TP peers must compile identical Triton kernels"

            session.tune(show_progress=False)

            class Pipeline:
                def __call__(self):
                    target()
                    verify()

            call = compile_forward(Pipeline())
            call()
            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph, stream=stream):
                call()
            torch.cuda.synchronize()

            for iteration in range(3):
                rng.target_offset.add_(verify.draw_reservation)
                torch.cuda.synchronize()
                alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
                dist.barrier()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before

                # Verify bit-identical target distributions and acceptance across TP ranks without broadcast.
                peer_payload = [None, None]
                local_payload = (
                    target.ids.cpu().tolist(),
                    target.probabilities.view(torch.int32).cpu().tolist(),
                    target.valid.cpu().tolist(),
                    verify.output.token_ids.cpu().tolist(),
                    verify.output.accepted_drafts.cpu().tolist(),
                    verify.output.proposed_count.cpu().tolist(),
                    verify.output.valid.cpu().tolist(),
                    verify.output.survival.view(torch.int32).cpu().tolist(),
                )
                dist.all_gather_object(peer_payload, local_payload)
                assert peer_payload[0] == peer_payload[1], f"rank mismatch on iter {iteration}"
            dist.barrier()
            saved_outputs = (
                target.ids.clone(),
                target.probabilities.clone(),
                target.valid.clone(),
                verify.output.valid.clone(),
            )
    finally:
        torch.cuda.synchronize()
        del graph, call
        runtime.close()
        dist.destroy_process_group()

    # Run rank-0 reference assertions after collective teardown so any failure cannot stall rank 1.
    if rank == 0:
        out_ids, out_probs, out_valid, verify_valid = saved_outputs
        ref_ids, ref_probs, ref_valid = _reference_topk_distributions(
            full_logits.to(device), state, slots, gens, live, drafts,
            max_top_k=max_top_k, token_limits=token_limits,
        )
        _assert_sparse_distributions_match(out_ids, out_probs, out_valid, ref_ids, ref_probs, ref_valid)
        # Row 0 col 0 cross-rank tie retains all max_top_k tied tokens 0..max_top_k-1 ascending.
        assert out_ids[0, 0, :max_top_k].cpu().tolist() == list(range(max_top_k))
        # Row 1 col 1 had rank-1 NaN -> target_valid[1, 1] == False -> verify.valid[1] == False.
        assert not out_valid[1, 1].item()
        assert not verify_valid[1].item()
        # Row 2 limit=5 -> cols 0..4 valid, cols 5..7 invalid; row 2 verify valid.
        assert out_valid[2].cpu().tolist() == [True, True, True, True, True, False, False, False]
        assert verify_valid[2].item()
        # Row 3 greedy -> single token with prob 1.0.
        assert verify_valid[3].item()
        assert out_probs[3, 0, 0].item() == pytest.approx(1.0)
        assert out_probs[3, 0, 1:].sum().item() == 0.0


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_TP_CUDA_TESTS=1 and two assigned CUDA devices",
)
@pytest.mark.parametrize("vocab,local_vocab", [(4097, 2112), (248320, 124160)])
def test_tp2_vocabulary_topk_and_sparse_verification_bit_identical(tmp_path, vocab, local_vocab):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two explicitly assigned CUDA devices")
    mp.spawn(
        _tp2_rank,
        args=((tmp_path / f"rendezvous_{vocab}").as_uri(), vocab, local_vocab),
        nprocs=2,
        join=True,
    )


@torch.no_grad()
def test_vocabulary_topk_matches_flashinfer_bf16_distributions():
    """Verify exact support and FP32 probability parity against FlashInfer PreparedSpeculativeDistributions."""
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_recipes.components.speculation import PreparedSpeculativeDistributions
    from hyperflare_recipes.components.vocabulary_topk import PreparedVocabularyTopKDistributions

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    batch, width, vocab, max_top_k = 8, 8, 248320, 32
    gen = torch.Generator(device=device).manual_seed(202612)
    logits = (torch.randn((batch, width, vocab), generator=gen, dtype=torch.float32, device=device) * 2.5).to(torch.bfloat16)

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.generation.fill_(5)
    state.status.fill_(RUNNING)
    state.parameters.copy_(torch.tensor([0.7, 0.95, 0.0, 1.0, 0.5, 0.0], device=device))
    state.top_k.fill_(20)
    state.histogram.copy_(torch.randint(0, 2, state.histogram.shape, generator=gen, dtype=torch.int32, device=device))
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.full((batch,), 5, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    drafts = torch.randint(0, vocab, (batch, width - 1), generator=gen, dtype=torch.int64, device=device)
    limits = torch.full((batch,), width, dtype=torch.int32, device=device)
    state.status[0] = 0
    limits[1] = 4

    ref = PreparedSpeculativeDistributions(logits, state, slots, gens, live, drafts, token_limits=limits)
    ref.prepare()
    ref_probs = ref()
    ref_valid = ref.valid

    cand = PreparedVocabularyTopKDistributions(
        logits, state, slots, gens, live, drafts,
        start=0, runtime=None, session=None, coordinator=None, name="flashinfer.parity",
        max_top_k=max_top_k, token_limits=limits,
    )
    cand.prepare()
    cand_ids, cand_probs, cand_valid = cand()
    torch.cuda.synchronize(device)

    assert torch.equal(cand_valid, ref_valid)
    dense_cand = torch.zeros_like(ref_probs)
    dense_cand.scatter_add_(2, cand_ids, cand_probs)
    assert torch.equal(dense_cand > 0, ref_probs > 0)
    torch.testing.assert_close(dense_cand, ref_probs, atol=1e-5, rtol=1e-5)
