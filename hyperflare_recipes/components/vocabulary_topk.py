# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vocabulary-sharded top-k target distributions and sparse chain verification.

Target logits stay sharded across tensor-parallel ranks. Each rank applies
request penalties, temperature scaling, and grammar masking in a single pass
over its local vocabulary shard, extracts its top-k candidates into a compact
packet, and gathers only those candidates across ranks before applying softmax,
top-p, and min-p.

Because the global top-k support is bounded, chain verification evaluates draft
acceptance, survival ratios, and rejection residuals directly over the sparse
draft and target supports without materializing dense full-vocabulary
probability buffers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ignition.components.sampling import RUNNING
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import bind_scratch
from ignition.preparation.triton import launch_triton, prepare_triton

from hyperflare_recipes.components.collectives import PreparedAllGather
from .shortlist_topk import _f32_u32_to_ord, _ord_u32_to_f32_u32
from .speculation import (
    SpeculativeAcceptance,
    TARGET_RNG_DOMAIN,
    _geometry,
    _metadata,
    _tensor,
)

MAX_TOP_K = 64
DEFAULT_TOP_K = 32
_MAX_STAGE2_CANDS = 2048
_MAX_VOCAB = 1 << 24
_ID_MASK = tl.constexpr(0xFFFFFF)
_KEY_PAD_MAX = tl.constexpr(0x7FFFFFFFFFFFFFFF)
_TARGET_DOMAIN = tl.constexpr(TARGET_RNG_DOMAIN)
# Largest float32 strictly below 1.0 (1.0 - 2^-24).
_MAX_UNIFORM_F32 = tl.constexpr(0.9999999403953552)


def topk_packet_bf16_cols(max_top_k: int) -> int:
    """Return the 64-aligned BF16 column count carrying ``max_top_k`` FP32 score/ID pairs."""
    if type(max_top_k) is not int or not 1 <= max_top_k <= MAX_TOP_K:
        raise ValueError(f"max_top_k must be an integer in [1, {MAX_TOP_K}]")
    return ((max_top_k * 4 + 63) // 64) * 64


def bounded_vocabulary_top_k(sampling_defaults, *, capacity: int = DEFAULT_TOP_K) -> int | None:
    """Return the prepared top-k capacity when recipe sampling defaults bound top-k within capacity."""
    if type(capacity) is not int or not 1 <= capacity <= MAX_TOP_K:
        raise ValueError(f"capacity must be an integer in [1, {MAX_TOP_K}]")
    if sampling_defaults is None:
        return None
    ranges = getattr(sampling_defaults, "ranges", None) or {}
    bounds = ranges.get("top_k")
    if bounds is not None:
        low, high = bounds.min, bounds.max
    else:
        low = high = getattr(sampling_defaults, "top_k", -1)
    if low < 1 or high < 1 or high > capacity:
        return None
    return capacity


def _plan_stage1(rows: int, local_vocab: int, top_k: int) -> tuple[int, int, int, int]:
    """Choose Stage 1 tiling: ``(tile, tiles_per_chunk, num_chunks, num_warps)``."""
    if local_vocab <= 1024:
        tile = max(64, triton.next_power_of_2(local_vocab))
        num_warps = 1 if tile <= 256 else (2 if tile <= 512 else 4)
        return tile, 1, 1, num_warps
    tile = 1024
    tpc = 1
    while triton.cdiv(local_vocab, tile * tpc) * top_k > _MAX_STAGE2_CANDS:
        tpc *= 2
    while tpc < 16:
        next_chunks = triton.cdiv(local_vocab, tile * (tpc * 2))
        if next_chunks < 1 or rows * next_chunks < 1024:
            break
        tpc *= 2
    return tile, tpc, triton.cdiv(local_vocab, tile * tpc), 2


def _merge_launch_config(total_cands: int) -> tuple[int, int]:
    block = max(32, triton.next_power_of_2(total_cands))
    if block <= 256:
        return block, 2
    if block <= 1024:
        return block, 4
    return block, 8


@triton.jit
def _row_is_live(
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    row,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    """Return ``(live, safe_slot)`` matching ``speculation._live`` without batch-unrolled loops."""
    live_rows = tl.load(LiveRows)
    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    selected = (
        (row < live_rows)
        & (live_rows >= 0)
        & (live_rows <= BATCH)
        & (slot >= 0)
        & (slot < CAPACITY)
        & (tl.load(Generation + safe) == tl.load(Generations + row))
    )
    b_offs = tl.arange(0, BATCH_PAD)
    b_mask = b_offs < BATCH
    other_slots = tl.load(Slots + b_offs, mask=b_mask, other=-1).to(tl.int64)
    other_safe = tl.minimum(tl.maximum(other_slots, 0), CAPACITY - 1)
    other_gens = tl.load(Generations + b_offs, mask=b_mask, other=0)
    other_state_gens = tl.load(Generation + other_safe, mask=b_mask, other=-1)
    other_selected = (
        b_mask
        & (b_offs < live_rows)
        & (live_rows >= 0)
        & (live_rows <= BATCH)
        & (other_slots >= 0)
        & (other_slots < CAPACITY)
        & (other_state_gens == other_gens)
    )
    sharing = tl.sum((other_selected & (other_slots == slot)).to(tl.int32), axis=0)
    live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    return live, safe


@triton.jit(do_not_specialize=["logit_stride", "candidate_stride"])
def _topk_target_stage1(
    Logits,
    VocabOffset,
    Histogram,
    Candidates,
    Slots,
    Params,
    GrammarMask,
    GrammarEnabled,
    TokenLimits,
    OutKeys,
    logit_stride,
    hist_stride,
    mask_row_stride,
    mask_col_stride,
    candidate_stride,
    CAPACITY: tl.constexpr,
    WIDTH: tl.constexpr,
    LOCAL_VOCAB: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    PREFIX_OFFSET: tl.constexpr,
    MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
    PADDED: tl.constexpr,
    K_MAX: tl.constexpr,
    K_PAD: tl.constexpr,
    TILE: tl.constexpr,
    TILES_PER_CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
):
    """Score one chunk of a local vocabulary shard and emit packed top-K keys.

    Each valid entry packs ``(ord_u32(score) << 24) | (0xFFFFFF - global_id)``
    into a nonnegative signed ``int64`` key. ``+-NaN`` maps to ``0xFFFFFFFF``
    (strictly above ``+inf``), ``-0.0`` equals ``+0.0``, and equal scores break
    ties by lower ``global_id``. Unused lanes carry ``-1``.
    """
    pid0 = tl.program_id(0)
    chunk = tl.program_id(1)
    row = pid0 // WIDTH
    col = pid0 % WIDTH
    k_offs = tl.arange(0, K_PAD)
    out_base = (pid0.to(tl.int64) * NUM_CHUNKS + chunk) * K_MAX

    if HAS_TOKEN_LIMITS:
        if col >= tl.load(TokenLimits + row):
            tl.store(OutKeys + out_base + k_offs, tl.full((K_PAD,), -1, dtype=tl.int64), mask=k_offs < K_MAX)
            return

    vocab_off = tl.load(VocabOffset).to(tl.int32)
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    prefix = col + PREFIX_OFFSET

    temperature = tl.load(Params + safe * 6)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    # Signed -0.0 presence/frequency penalties are non-neutral so signed-zero behavior stays exact.
    neutral = (
        (repetition == 1.0)
        & (presence.to(tl.int32, bitcast=True) == 0)
        & (frequency.to(tl.int32, bitcast=True) == 0)
    )
    temp_divisor = tl.where(temperature > 0.0, temperature, 1.0)
    grammar_enabled = tl.load(GrammarEnabled + safe) != 0

    # Lanes >= K_MAX hold INT64_MAX so tl.min/tl.argmin only inspect active slots 0..K_MAX-1.
    top_keys = tl.where(
        k_offs < K_MAX,
        tl.full((K_PAD,), -1, dtype=tl.int64),
        tl.full((K_PAD,), _KEY_PAD_MAX, dtype=tl.int64),
    )
    min_key = tl.full((), -1, dtype=tl.int64)

    offs = tl.arange(0, TILE)
    chunk_base = chunk * (TILES_PER_CHUNK * TILE)
    logit_base = pid0.to(tl.int64) * logit_stride

    for t in range(TILES_PER_CHUNK):
        cols = chunk_base + t * TILE + offs
        gid = vocab_off + cols
        if PADDED:
            inside = (cols < LOCAL_VOCAB) & (gid < VOCAB_SIZE)
        else:
            inside = cols < LOCAL_VOCAB

        score = tl.load(Logits + logit_base + cols, mask=inside, other=0.0).to(tl.float32)
        if not neutral:
            count = tl.load(Histogram + safe * hist_stride + gid, mask=inside, other=0)
            for idx in tl.static_range(MAX_PREFIX):
                if idx < prefix:
                    cand = tl.load(Candidates + row * candidate_stride + idx)
                    count += ((gid == cand) & (cand >= 0) & (cand < VOCAB_SIZE)).to(tl.int32)
            adjusted = tl.where(score > 0.0, tl.math.div_rn(score, repetition), score * repetition)
            score = tl.where(count > 0, adjusted, score)
            score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
        score = tl.math.div_rn(score, temp_divisor)
        if grammar_enabled:
            if HAS_3D_GRAMMAR:
                word = tl.load(
                    GrammarMask + safe * mask_row_stride + prefix.to(tl.int64) * mask_col_stride + gid // 32,
                    mask=inside,
                    other=0,
                )
            else:
                word = tl.load(GrammarMask + safe * mask_row_stride + gid // 32, mask=inside, other=0)
            score = tl.where(((word >> (gid % 32)) & 1) != 0, score, -float("inf"))

        ord_u32 = _f32_u32_to_ord(score.to(tl.uint32, bitcast=True))
        packed = tl.where(
            inside,
            (ord_u32.to(tl.int64) << 24) | (_ID_MASK - gid).to(tl.int64),
            tl.full((TILE,), -1, dtype=tl.int64),
        )

        best = tl.max(packed, axis=0)
        while best > min_key:
            min_pos = tl.argmin(top_keys, axis=0)
            top_keys = tl.where(k_offs == min_pos, best, top_keys)
            min_key = tl.min(top_keys, axis=0)
            packed = tl.where(packed == best, tl.full((TILE,), -1, dtype=tl.int64), packed)
            best = tl.max(packed, axis=0)

    tl.store(OutKeys + out_base + k_offs, top_keys, mask=k_offs < K_MAX)


@triton.jit
def _topk_target_stage2_pack(
    InKeys,
    OutPacket,
    TOTAL_CANDS: tl.constexpr,
    BLOCK_S2: tl.constexpr,
    K_MAX: tl.constexpr,
    WORDS_PER_RANK: tl.constexpr,
):
    """Merge Stage 1 chunk keys into a rank's sorted ``[scores(K_MAX), ids(K_MAX), zeros]`` packet."""
    pid0 = tl.program_id(0)
    offs = tl.arange(0, BLOCK_S2)
    keys = tl.load(InKeys + pid0.to(tl.int64) * TOTAL_CANDS + offs, mask=offs < TOTAL_CANDS, other=-1)
    out_base = pid0.to(tl.int64) * WORDS_PER_RANK

    for k_idx in range(K_MAX):
        best = tl.max(keys, axis=0)
        keys = tl.where(keys == best, tl.full((BLOCK_S2,), -1, dtype=tl.int64), keys)
        is_valid = best >= 0
        win_ord = ((best >> 24) & 0xFFFFFFFF).to(tl.uint32)
        win_gid = (_ID_MASK - (best & _ID_MASK)).to(tl.int32)
        win_score = tl.where(is_valid, _ord_u32_to_f32_u32(win_ord).to(tl.float32, bitcast=True), -float("inf"))
        win_id = tl.where(is_valid, win_gid, -1)
        tl.store(OutPacket + out_base + k_idx, win_score.to(tl.int32, bitcast=True))
        tl.store(OutPacket + out_base + K_MAX + k_idx, win_id)

    if WORDS_PER_RANK > 2 * K_MAX:
        pad_idx = 2 * K_MAX + offs
        tl.store(
            OutPacket + out_base + pad_idx,
            tl.zeros((BLOCK_S2,), dtype=tl.int32),
            mask=pad_idx < WORDS_PER_RANK,
        )


@triton.jit
def _apply_topk_policy_and_store(
    top_keys,
    Candidates,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    TopK,
    Params,
    GrammarEnabled,
    GrammarMaskCount,
    TokenLimits,
    OutIds,
    OutProbs,
    OutValid,
    candidate_stride,
    pid0,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    PREFIX_OFFSET: tl.constexpr,
    MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr,
    GRAMMAR_ROWS: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
    K_MAX: tl.constexpr,
    K_PAD: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    """Validate policy and row liveness, run softmax + top-p + min-p, and store sparse outputs."""
    row = pid0 // WIDTH
    col = pid0 % WIDTH
    prefix = col + PREFIX_OFFSET

    live, safe = _row_is_live(
        Slots, Generations, LiveRows, Generation, Status,
        row, CAPACITY, BATCH, BATCH_PAD, RUNNING_STATE,
    )

    prefix_valid = True
    for idx in tl.static_range(MAX_PREFIX):
        if idx < prefix:
            cand = tl.load(Candidates + row * candidate_stride + idx)
            prefix_valid &= (cand >= 0) & (cand < VOCAB_SIZE)

    if HAS_TOKEN_LIMITS:
        limit_ok = col < tl.load(TokenLimits + row)
    else:
        limit_ok = True

    gram_en = tl.load(GrammarEnabled + safe) != 0
    if HAS_3D_GRAMMAR:
        cnt = tl.load(GrammarMaskCount + safe)
        gram_ok = (~gram_en) | ((prefix < cnt) & (cnt <= GRAMMAR_ROWS))
    elif WIDTH > 1:
        gram_ok = (~gram_en) | (prefix == 0)
    else:
        gram_ok = True

    temperature = tl.load(Params + safe * 6)
    top_p = tl.load(Params + safe * 6 + 1)
    min_p = tl.load(Params + safe * 6 + 2)
    k_req = tl.load(TopK + safe)

    temp_valid = (temperature == temperature) & (temperature >= 0.0) & (temperature < float("inf"))
    is_greedy = temperature == 0.0
    # Enforce the declared bounded top-k contract on device for stochastic rows; greedy uses k=1.
    policy_ok = is_greedy | ((k_req >= 1) & (k_req <= K_MAX))
    k_eff = tl.where(is_greedy, 1, tl.minimum(tl.maximum(k_req, 1), K_MAX))
    top_p_ok = (top_p == top_p) & (top_p >= 0.0) & (top_p < float("inf"))
    min_p_ok = (min_p == min_p) & (min_p >= 0.0) & (min_p <= 1.0)

    k_offs = tl.arange(0, K_PAD)
    s_present = (k_offs < K_MAX) & (top_keys >= 0)
    s_ord = ((top_keys >> 24) & 0xFFFFFFFF).to(tl.uint32)
    s_ids = tl.where(s_present, (_ID_MASK - (top_keys & _ID_MASK)).to(tl.int32), 0)
    s_scores = tl.where(s_present, _ord_u32_to_f32_u32(s_ord).to(tl.float32, bitcast=True), -float("inf"))

    # Because NaN > +inf > finite > -inf in the packed key order, rank 0 alone detects any NaN,
    # any +inf, or an all--inf row across the entire vocabulary.
    top1_present = tl.sum((s_present & (k_offs == 0)).to(tl.int32), axis=0) != 0
    top1_score = tl.sum(tl.where(k_offs == 0, s_scores, 0.0), axis=0)
    top1_is_nan = tl.sum(((k_offs == 0) & (s_scores != s_scores)).to(tl.int32), axis=0) != 0
    finite = top1_present & (~top1_is_nan) & (tl.abs(top1_score) < float("inf"))

    elem_finite = s_present & (s_scores == s_scores) & (tl.abs(s_scores) < float("inf"))
    # Preserve top-k boundary ties within the extracted max_top_k support (matching FlashInfer
    # top_k_mask_logits_out and draft_sampling.py); greedy (temperature == 0) keeps only rank 0.
    at_k = s_present & (k_offs == k_eff - 1)
    has_at_k = tl.max(at_k.to(tl.int32), axis=0) != 0
    k_pivot = tl.where(has_at_k, tl.max(tl.where(at_k, s_scores, -float("inf")), axis=0), -float("inf"))
    active = elem_finite & tl.where(is_greedy, k_offs == 0, s_scores >= k_pivot)
    safe_max = tl.where(finite, top1_score, 0.0)
    safe_scores = tl.where(active, s_scores, safe_max)
    weights = tl.where(active, tl.exp(safe_scores - safe_max), 0.0)
    w_sum = tl.sum(weights, axis=0)
    probs = tl.math.div_rn(weights, tl.where(w_sum > 0.0, w_sum, 1.0))

    # Top-p keeps the shortest descending prefix reaching top_p plus every active token tied
    # with its boundary probability (matching FlashInfer top_p_renorm_probs_out).
    before = tl.cumsum(probs, axis=0) - probs
    p_cutoff = tl.min(tl.where(active & ((k_offs == 0) | (before < top_p)), probs, float("inf")), axis=0)
    keep_top_p = tl.where(top_p >= 1.0, True, probs >= p_cutoff)
    kept = active & keep_top_p
    probs = tl.where(kept, probs, 0.0)
    p_sum = tl.sum(probs, axis=0)
    probs = tl.math.div_rn(probs, tl.where(p_sum > 0.0, p_sum, 1.0))

    # Min-p against the largest remaining probability, then renormalize.
    if_min_p = tl.where(min_p > 0.0, probs >= tl.max(probs, axis=0) * min_p, True)
    kept = kept & (probs > 0.0) & if_min_p
    probs = tl.where(kept, probs, 0.0)
    mass = tl.sum(probs, axis=0)
    row_valid = (
        live
        & prefix_valid
        & limit_ok
        & gram_ok
        & finite
        & temp_valid
        & policy_ok
        & top_p_ok
        & min_p_ok
        & (mass > 0.0)
        & (mass == mass)
        & (mass < float("inf"))
    )
    probs = tl.math.div_rn(probs, tl.where(mass > 0.0, mass, 1.0))

    out_ids = tl.where(row_valid & kept, s_ids, 0).to(tl.int64)
    out_probs = tl.where(row_valid, tl.where(kept, probs, 0.0), tl.where(k_offs == 0, 1.0, 0.0))

    out_base = pid0.to(tl.int64) * K_MAX
    tl.store(OutIds + out_base + k_offs, out_ids, mask=k_offs < K_MAX)
    tl.store(OutProbs + out_base + k_offs, out_probs, mask=k_offs < K_MAX)
    tl.store(OutValid + pid0, row_valid)


@triton.jit(do_not_specialize=["candidate_stride"])
def _topk_target_finish_local(
    InKeys,
    Candidates,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    TopK,
    Params,
    GrammarEnabled,
    GrammarMaskCount,
    TokenLimits,
    OutIds,
    OutProbs,
    OutValid,
    candidate_stride,
    TOTAL_CANDS: tl.constexpr,
    BLOCK_S2: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    PREFIX_OFFSET: tl.constexpr,
    MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr,
    GRAMMAR_ROWS: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
    K_MAX: tl.constexpr,
    K_PAD: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    """Single-rank fused merge and policy filter over Stage 1 chunk keys."""
    pid0 = tl.program_id(0)
    offs = tl.arange(0, BLOCK_S2)
    keys = tl.load(InKeys + pid0.to(tl.int64) * TOTAL_CANDS + offs, mask=offs < TOTAL_CANDS, other=-1)
    k_offs = tl.arange(0, K_PAD)
    top_keys = tl.full((K_PAD,), -1, dtype=tl.int64)
    for k_idx in range(K_MAX):
        best = tl.max(keys, axis=0)
        keys = tl.where(keys == best, tl.full((BLOCK_S2,), -1, dtype=tl.int64), keys)
        top_keys = tl.where(k_offs == k_idx, best, top_keys)

    _apply_topk_policy_and_store(
        top_keys,
        Candidates, Slots, Generations, LiveRows, Generation, Status, TopK, Params,
        GrammarEnabled, GrammarMaskCount, TokenLimits,
        OutIds, OutProbs, OutValid, candidate_stride, pid0,
        CAPACITY, BATCH, BATCH_PAD, WIDTH, VOCAB_SIZE,
        PREFIX_OFFSET, MAX_PREFIX, HAS_3D_GRAMMAR, GRAMMAR_ROWS, HAS_TOKEN_LIMITS,
        K_MAX, K_PAD, RUNNING_STATE,
    )


@triton.jit(do_not_specialize=["gathered_stride", "candidate_stride"])
def _topk_target_finish_gathered(
    GatheredI32,
    Candidates,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    TopK,
    Params,
    GrammarEnabled,
    GrammarMaskCount,
    TokenLimits,
    OutIds,
    OutProbs,
    OutValid,
    gathered_stride,
    candidate_stride,
    WORLD_SIZE: tl.constexpr,
    WORDS_PER_RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    PREFIX_OFFSET: tl.constexpr,
    MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr,
    GRAMMAR_ROWS: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
    K_MAX: tl.constexpr,
    K_PAD: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    """Multi-rank merge and policy filter over all-gathered per-rank top-K packets."""
    pid0 = tl.program_id(0)
    idx = tl.arange(0, BLOCK_M)
    total = WORLD_SIZE * K_MAX
    in_range = idx < total
    rank_idx = idx // K_MAX
    slot_idx = idx % K_MAX
    rank_base = pid0.to(tl.int64) * gathered_stride + rank_idx * WORDS_PER_RANK
    val_u32 = tl.load(GatheredI32 + rank_base + slot_idx, mask=in_range, other=0).to(tl.uint32, bitcast=True)
    gid = tl.load(GatheredI32 + rank_base + K_MAX + slot_idx, mask=in_range, other=-1).to(tl.int32)
    entry_valid = in_range & (gid >= 0) & (gid < VOCAB_SIZE)
    ord_u32 = _f32_u32_to_ord(val_u32)
    keys = tl.where(
        entry_valid,
        (ord_u32.to(tl.int64) << 24) | (_ID_MASK - gid).to(tl.int64),
        tl.full((BLOCK_M,), -1, dtype=tl.int64),
    )

    k_offs = tl.arange(0, K_PAD)
    top_keys = tl.full((K_PAD,), -1, dtype=tl.int64)
    for k_idx in range(K_MAX):
        best = tl.max(keys, axis=0)
        keys = tl.where(keys == best, tl.full((BLOCK_M,), -1, dtype=tl.int64), keys)
        top_keys = tl.where(k_offs == k_idx, best, top_keys)

    _apply_topk_policy_and_store(
        top_keys,
        Candidates, Slots, Generations, LiveRows, Generation, Status, TopK, Params,
        GrammarEnabled, GrammarMaskCount, TokenLimits,
        OutIds, OutProbs, OutValid, candidate_stride, pid0,
        CAPACITY, BATCH, BATCH_PAD, WIDTH, VOCAB_SIZE,
        PREFIX_OFFSET, MAX_PREFIX, HAS_3D_GRAMMAR, GRAMMAR_ROWS, HAS_TOKEN_LIMITS,
        K_MAX, K_PAD, RUNNING_STATE,
    )


@triton.jit
def _philox_uniform(seed, counter_i64):
    """Draw one FP32 uniform strictly inside ``(0, 1)`` using Philox4x32-10."""
    counter = counter_i64.to(tl.uint64)
    bits, _, _, _ = tl.philox(seed, counter.to(tl.uint32), (counter >> 32).to(tl.uint32), 0, 0)
    u = (bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    return tl.minimum(u, _MAX_UNIFORM_F32)


@triton.jit
def _sparse_chain_verify_kernel(
    DraftSupportIds,
    DraftSupportProbs,
    Drafts,
    TargetIds,
    TargetProbs,
    DraftValid,
    TargetValid,
    TokenLimits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Seeds,
    RngGeneration,
    RngOffset,
    OutTokens,
    OutCount,
    OutAccepted,
    OutOffered,
    OutValid,
    OutIncrement,
    OutSurvival,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
    SURV_WIDTH: tl.constexpr,
    SURV_PAD: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    K_T: tl.constexpr,
    K_T_PAD: tl.constexpr,
    S_D: tl.constexpr,
    S_D_PAD: tl.constexpr,
    HAS_DRAFTS: tl.constexpr,
    HAS_TOKEN_LIMITS: tl.constexpr,
    RESERVATION: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    """Single-CTA per-request serial-chain verification over sparse draft and target supports."""
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    live, safe = _row_is_live(
        Slots, Generations, LiveRows, Generation, Status,
        row, CAPACITY, BATCH, BATCH_PAD, RUNNING_STATE,
    )
    limit = tl.load(TokenLimits + row) if HAS_TOKEN_LIMITS else WIDTH
    valid = live & (limit >= 1) & (limit <= WIDTH)
    safe_limit = tl.minimum(tl.maximum(limit, 0), WIDTH)
    offered = tl.minimum(tl.maximum(limit - 1, 0), WIDTH - 1)

    seed = tl.load(Seeds + safe).to(tl.int64) ^ _TARGET_DOMAIN
    offset = tl.where(
        tl.load(RngGeneration + safe) == tl.load(Generations + row),
        tl.load(RngOffset + safe),
        tl.full((), 0, dtype=tl.int64),
    )

    kt_offs = tl.arange(0, K_T_PAD)
    kt_mask = kt_offs < K_T
    sd_offs = tl.arange(0, S_D_PAD)
    sd_mask = sd_offs < S_D
    surv_offs = tl.arange(0, SURV_PAD)
    survivals = tl.full((SURV_PAD,), -1.0, dtype=tl.float32)

    prev_survival = tl.full((), 1.0, dtype=tl.float32)
    still_accepting = tl.full((), True, dtype=tl.int1)
    accepted = tl.full((), 0, dtype=tl.int32)

    for step in range(WIDTH):
        if step < safe_limit:
            t_base = (row_i64 * WIDTH + step) * K_T
            t_ids = tl.load(TargetIds + t_base + kt_offs, mask=kt_mask, other=0)
            t_probs = tl.load(TargetProbs + t_base + kt_offs, mask=kt_mask, other=0.0)
            t_fin = (t_probs == t_probs) & (t_probs >= 0.0) & (t_probs < float("inf"))
            t_id_ok = (t_probs == 0.0) | ((t_ids >= 0) & (t_ids < VOCAB_SIZE))
            t_entries_ok = tl.min(tl.where(kt_mask, (t_fin & t_id_ok).to(tl.int32), 1), axis=0) != 0
            t_mass = tl.sum(tl.where(kt_mask, t_probs, 0.0), axis=0)
            t_mass_ok = (t_mass == t_mass) & (tl.abs(t_mass - 1.0) <= 1e-4)
            t_step_ok = tl.load(TargetValid + row_i64 * WIDTH + step) != 0
            valid = valid & t_step_ok & t_entries_ok & t_mass_ok

            if HAS_DRAFTS:
                if step < safe_limit - 1:
                    d_step_idx = row_i64 * (WIDTH - 1) + step
                    x = tl.load(Drafts + d_step_idx)
                    d_step_ok = tl.load(DraftValid + d_step_idx) != 0
                    d_base = d_step_idx * S_D
                    d_ids = tl.load(DraftSupportIds + d_base + sd_offs, mask=sd_mask, other=0)
                    d_probs = tl.load(DraftSupportProbs + d_base + sd_offs, mask=sd_mask, other=0.0)
                    d_fin = (d_probs == d_probs) & (d_probs >= 0.0) & (d_probs < float("inf"))
                    d_id_ok = (d_probs == 0.0) | ((d_ids >= 0) & (d_ids < VOCAB_SIZE))
                    d_entries_ok = tl.min(tl.where(sd_mask, (d_fin & d_id_ok).to(tl.int32), 1), axis=0) != 0
                    d_mass = tl.sum(tl.where(sd_mask, d_probs, 0.0), axis=0)
                    d_mass_ok = (d_mass == d_mass) & (tl.abs(d_mass - 1.0) <= 1e-4)
                    valid = valid & d_step_ok & (x >= 0) & (x < VOCAB_SIZE) & d_entries_ok & d_mass_ok

                    # Sum over matching token IDs so zero-mass padding slots at id 0 never collide with token 0.
                    q_x = tl.sum(tl.where(sd_mask & (d_ids == x), d_probs, 0.0), axis=0)
                    p_x = tl.sum(tl.where(kt_mask & (t_ids == x), t_probs, 0.0), axis=0)
                    ratio = tl.where(
                        q_x > 0.0,
                        tl.minimum(tl.math.div_rn(p_x, q_x), 1.0),
                        tl.where(p_x > 0.0, 1.0, 0.0),
                    )
                    prev_survival = prev_survival * ratio
                    survivals = tl.where(surv_offs == step, prev_survival, survivals)

                    u_step = _philox_uniform(seed, offset + step)
                    step_accept = still_accepting & (p_x > 0.0) & ((p_x >= q_x) | (u_step * q_x <= p_x))
                    still_accepting = step_accept
                    accepted = tl.where(step_accept, accepted + 1, accepted)

    # Sample the correction token at the first rejection step or the bonus token at step == safe_limit - 1.
    sample_step = tl.minimum(accepted, WIDTH - 1)
    t_base = (row_i64 * WIDTH + sample_step) * K_T
    t_ids = tl.load(TargetIds + t_base + kt_offs, mask=kt_mask, other=0)
    t_probs = tl.load(TargetProbs + t_base + kt_offs, mask=kt_mask, other=0.0)

    sample_probs = tl.where(kt_mask, t_probs, 0.0)
    sample_active = kt_mask & (t_probs > 0.0)

    if HAS_DRAFTS:
        if accepted < safe_limit - 1:
            d_base = (row_i64 * (WIDTH - 1) + sample_step) * S_D
            q_at_t = tl.zeros((K_T_PAD,), dtype=tl.float32)
            j_tile = tl.arange(0, 16)
            for j0 in range(0, S_D, 16):
                j_idx = j0 + j_tile
                j_valid = j_idx < S_D
                dj_ids = tl.load(DraftSupportIds + d_base + j_idx, mask=j_valid, other=-1)
                dj_probs = tl.load(DraftSupportProbs + d_base + j_idx, mask=j_valid, other=0.0)
                matches = (t_ids[:, None] == dj_ids[None, :]) & j_valid[None, :]
                q_at_t += tl.sum(tl.where(matches, dj_probs[None, :], 0.0), axis=1)
            res = tl.where(kt_mask & (t_probs > 0.0), tl.maximum(t_probs - q_at_t, 0.0), 0.0)
            res_mass = tl.sum(res, axis=0)
            has_res = (res_mass > 0.0) & (res_mass == res_mass) & (res_mass < float("inf"))
            norm_res = tl.math.div_rn(res, tl.where(has_res, res_mass, 1.0))
            sample_probs = tl.where(has_res, norm_res, sample_probs)
            sample_active = tl.where(has_res, kt_mask & (res > 0.0), sample_active)

    has_any_active = tl.max(sample_active.to(tl.int32), axis=0) != 0
    valid = valid & has_any_active

    u_final = _philox_uniform(seed, offset + WIDTH)
    cdf = tl.cumsum(sample_probs, axis=0)
    hit = sample_active & (cdf > u_final)
    has_hit = tl.max(hit.to(tl.int32), axis=0) != 0
    first_hit = tl.min(tl.where(hit, kt_offs, K_T_PAD), axis=0)
    last_active = tl.max(tl.where(sample_active, kt_offs, 0), axis=0)
    chosen_idx = tl.where(has_hit, first_hit, last_active)
    next_token = tl.sum(tl.where(kt_offs == chosen_idx, t_ids, 0), axis=0)

    w_offs = tl.arange(0, WIDTH_PAD)
    w_mask = w_offs < WIDTH
    if HAS_DRAFTS:
        draft_row = tl.load(
            Drafts + row_i64 * (WIDTH - 1) + w_offs,
            mask=w_offs < (WIDTH - 1),
            other=-1,
        )
        emitted_tokens = tl.where(w_offs < accepted, draft_row, next_token)
    else:
        emitted_tokens = tl.full((WIDTH_PAD,), 0, dtype=tl.int64) + next_token

    tl.store(OutTokens + row_i64 * WIDTH + w_offs, tl.where(valid & (w_offs <= accepted), emitted_tokens, -1), mask=w_mask)
    if HAS_DRAFTS:
        tl.store(
            OutSurvival + row_i64 * SURV_WIDTH + surv_offs,
            tl.where(valid, survivals, -1.0),
            mask=surv_offs < SURV_WIDTH,
        )
    tl.store(OutValid + row, valid)
    tl.store(OutOffered + row, offered)
    tl.store(OutAccepted + row, tl.where(valid, accepted, 0))
    tl.store(OutCount + row, tl.where(valid, accepted + 1, 0))
    tl.store(OutIncrement + row, tl.where(valid, RESERVATION, 0))


class PreparedVocabularyTopKDistributions:
    """Sharded single-pass top-k target distributions with on-device policy enforcement.

    Consumes rank-local ``[B, W, local_V]`` or ``[B*W, local_V]`` BF16/FP32
    logits, applies request penalties, temperature, and 2D/3D grammar masks,
    exchanges only ``max_top_k`` score/ID pairs per position across ranks, and
    returns normalized sparse FP32 distributions ``(ids, probabilities, valid)``.
    Requests whose device ``top_k`` exceeds ``max_top_k`` (or disables top-k)
    when ``temperature > 0`` are explicitly invalidated.
    """

    def __init__(
        self,
        logits: torch.Tensor,
        requests,
        slots: torch.Tensor,
        generations: torch.Tensor,
        live_rows: torch.Tensor,
        candidate_prefix_ids: torch.Tensor,
        *,
        start: int,
        runtime,
        session,
        coordinator,
        name: str,
        max_top_k: int = DEFAULT_TOP_K,
        prefix_offset: int = 0,
        grammar_masks: torch.Tensor | None = None,
        grammar_mask_count: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        workspace=None,
    ):
        if type(max_top_k) is not int or not 1 <= max_top_k <= MAX_TOP_K:
            raise ValueError(f"max_top_k must be an integer in [1, {MAX_TOP_K}]")
        if logits.dtype not in (torch.bfloat16, torch.float32) or not logits.is_contiguous():
            raise ValueError("vocabulary top-k logits require contiguous BF16 or FP32 storage")
        if logits.ndim == 3:
            batch, width, local_vocab = logits.shape
        elif logits.ndim == 2:
            batch = slots.shape[0]
            if batch <= 0 or logits.shape[0] % batch != 0:
                raise ValueError("2D vocabulary top-k logits must have rows divisible by batch size")
            width = logits.shape[0] // batch
            local_vocab = logits.shape[1]
        else:
            raise ValueError("vocabulary top-k logits require [B, W, local_V] or [B*W, local_V] shape")

        _geometry(batch, width)
        device = logits.device
        world = 1 if runtime is None else runtime.world_size
        vocab = requests.vocab_size
        if (
            type(start) is not int
            or local_vocab <= 0
            or start < 0
            or start % local_vocab != 0
            or start + local_vocab > local_vocab * world
            or not (local_vocab * (world - 1) < vocab <= local_vocab * world)
            or vocab > _MAX_VOCAB
            or local_vocab * world > _MAX_VOCAB
        ):
            raise ValueError(
                "vocabulary top-k shards require equal contiguous partitions covering the vocabulary within 2^24 tokens"
            )
        _metadata(requests, slots, generations, live_rows, batch, device)
        if candidate_prefix_ids.ndim != 2 or candidate_prefix_ids.shape[0] != batch:
            raise ValueError("candidate_prefix_ids requires [B, K]")
        _tensor(candidate_prefix_ids, candidate_prefix_ids.shape, torch.int64, device, "candidate_prefix_ids")
        if type(prefix_offset) is not int or prefix_offset < 0 or width - 1 + prefix_offset > candidate_prefix_ids.shape[1]:
            raise ValueError("prefix_offset must keep every conditional prefix within candidate IDs")
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        if (grammar_masks is None) != (grammar_mask_count is None):
            raise ValueError("conditional grammar masks and counts must be provided together")
        if grammar_masks is not None:
            if grammar_masks.ndim != 3 or not 1 <= grammar_masks.shape[1] < (1 << 31):
                raise ValueError("conditional grammar requires a positive Int32 mask-row capacity")
            _tensor(
                grammar_masks,
                (requests.capacity, grammar_masks.shape[1], (vocab + 31) // 32),
                torch.int32,
                device,
                "grammar_masks",
            )
            _tensor(grammar_mask_count, (requests.capacity,), torch.int32, device, "grammar_mask_count")
            if width + prefix_offset > grammar_masks.shape[1]:
                raise ValueError("conditional grammar prefix exceeds prepared mask rows")

        self.logits = logits
        self.state = requests
        self.slots, self.generations, self.live_rows = slots, generations, live_rows
        self.candidates, self.prefix_offset = candidate_prefix_ids, prefix_offset
        self.grammar_masks, self.grammar_mask_count = grammar_masks, grammar_mask_count
        self.token_limits = token_limits
        self._has_token_limits = token_limits is not None
        self._has_3d_grammar = grammar_masks is not None
        self.batch, self.width, self.local_vocab = batch, width, local_vocab
        self.vocab_size = vocab
        self.world = world
        self.max_top_k = max_top_k
        self.padded = (local_vocab * world) != vocab
        # Rank-local vocabulary offset is a persistent binding so TP peers share one compiled forward.
        self.vocabulary_offset = persistent_copy(torch.tensor([start], dtype=torch.int32, device=device))

        rows = batch * width
        self._tile, self._tpc, self._num_chunks, self._stage1_warps = _plan_stage1(rows, local_vocab, max_top_k)
        self._total_cands = self._num_chunks * max_top_k

        self.ids = torch.zeros((batch, width, max_top_k), dtype=torch.int64, device=device)
        self.probabilities = torch.zeros((batch, width, max_top_k), dtype=torch.float32, device=device)
        self.valid = torch.zeros((batch, width), dtype=torch.bool, device=device)

        scratch_spec = dict(stage1_keys=((rows, self._total_cands), torch.int64))
        if world > 1:
            self.topk_cols = topk_packet_bf16_cols(max_top_k)
            self.words_per_rank = self.topk_cols // 2
            scratch_spec["packet"] = ((rows, self.words_per_rank), torch.int32)
            scratch_spec["gathered"] = ((rows, world * self.words_per_rank), torch.int32)
        else:
            self.topk_cols = 0
            self.words_per_rank = 0
        self.scratch = bind_scratch(scratch_spec, device=device, workspace=workspace)
        if world > 1:
            self.gather = PreparedAllGather(
                self.scratch["packet"].view(torch.bfloat16),
                self.scratch["gathered"].view(torch.bfloat16),
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=name + ".gather",
            )
        else:
            self.gather = None
        self.operations = ()
        self._functional = False

    def prepare(self):
        if self.operations:
            return
        if self.logits.device.type != "cuda":
            raise ValueError("vocabulary top-k distributions require CUDA")
        state, s = self.state, self.scratch
        b, w = self.batch, self.width
        rows = b * w
        k_pad = max(2, triton.next_power_of_2(self.max_top_k))
        batch_pad = max(2, triton.next_power_of_2(b))
        max_prefix = w - 1 + self.prefix_offset
        gmask = self.grammar_masks if self._has_3d_grammar else state.grammar_mask
        gcount = self.grammar_mask_count if self._has_3d_grammar else self.slots
        g_row_stride = gmask.stride(0)
        g_col_stride = gmask.stride(1) if self._has_3d_grammar else 0
        g_rows = gmask.shape[1] if self._has_3d_grammar else 0
        limits_arg = self.slots if self.token_limits is None else self.token_limits
        logit_stride = self.logits.stride(-2)

        stage1 = prepare_triton(
            _topk_target_stage1,
            (
                self.logits,
                self.vocabulary_offset,
                state.histogram,
                self.candidates,
                self.slots,
                state.parameters,
                gmask,
                state.grammar_enabled,
                limits_arg,
                s["stage1_keys"],
                logit_stride,
                state.histogram.stride(0),
                g_row_stride,
                g_col_stride,
                self.candidates.stride(0),
            ),
            (rows, self._num_chunks, 1),
            CAPACITY=state.capacity,
            WIDTH=w,
            LOCAL_VOCAB=self.local_vocab,
            VOCAB_SIZE=self.vocab_size,
            PREFIX_OFFSET=self.prefix_offset,
            MAX_PREFIX=max_prefix,
            HAS_3D_GRAMMAR=self._has_3d_grammar,
            HAS_TOKEN_LIMITS=self._has_token_limits,
            PADDED=self.padded,
            K_MAX=self.max_top_k,
            K_PAD=k_pad,
            TILE=self._tile,
            TILES_PER_CHUNK=self._tpc,
            NUM_CHUNKS=self._num_chunks,
            num_warps=self._stage1_warps,
            enable_fp_fusion=False,
        )

        common_finish_kwargs = dict(
            CAPACITY=state.capacity,
            BATCH=b,
            BATCH_PAD=batch_pad,
            WIDTH=w,
            VOCAB_SIZE=self.vocab_size,
            PREFIX_OFFSET=self.prefix_offset,
            MAX_PREFIX=max_prefix,
            HAS_3D_GRAMMAR=self._has_3d_grammar,
            GRAMMAR_ROWS=g_rows,
            HAS_TOKEN_LIMITS=self._has_token_limits,
            K_MAX=self.max_top_k,
            K_PAD=k_pad,
            RUNNING_STATE=RUNNING,
            enable_fp_fusion=False,
        )

        if self.world == 1:
            block_s2, warps_s2 = _merge_launch_config(self._total_cands)
            finish = prepare_triton(
                _topk_target_finish_local,
                (
                    s["stage1_keys"],
                    self.candidates,
                    self.slots,
                    self.generations,
                    self.live_rows,
                    state.generation,
                    state.status,
                    state.top_k,
                    state.parameters,
                    state.grammar_enabled,
                    gcount,
                    limits_arg,
                    self.ids,
                    self.probabilities,
                    self.valid,
                    self.candidates.stride(0),
                ),
                (rows, 1, 1),
                TOTAL_CANDS=self._total_cands,
                BLOCK_S2=block_s2,
                num_warps=warps_s2,
                **common_finish_kwargs,
            )
            self.operations = (stage1, finish)
        else:
            block_s2, warps_s2 = _merge_launch_config(max(self._total_cands, self.words_per_rank))
            pack = prepare_triton(
                _topk_target_stage2_pack,
                (s["stage1_keys"], s["packet"]),
                (rows, 1, 1),
                TOTAL_CANDS=self._total_cands,
                BLOCK_S2=block_s2,
                K_MAX=self.max_top_k,
                WORDS_PER_RANK=self.words_per_rank,
                num_warps=warps_s2,
            )
            block_m, warps_m = _merge_launch_config(self.world * self.max_top_k)
            finish = prepare_triton(
                _topk_target_finish_gathered,
                (
                    s["gathered"],
                    self.candidates,
                    self.slots,
                    self.generations,
                    self.live_rows,
                    state.generation,
                    state.status,
                    state.top_k,
                    state.parameters,
                    state.grammar_enabled,
                    gcount,
                    limits_arg,
                    self.ids,
                    self.probabilities,
                    self.valid,
                    s["gathered"].stride(0),
                    self.candidates.stride(0),
                ),
                (rows, 1, 1),
                WORLD_SIZE=self.world,
                WORDS_PER_RANK=self.words_per_rank,
                BLOCK_M=block_m,
                num_warps=warps_m,
                **common_finish_kwargs,
            )
            self.operations = (stage1, pack, finish)

    def functional(self, *, session=None, dynamic_inputs=False):
        if self._functional:
            return self
        if not self.operations:
            raise RuntimeError("vocabulary top-k distributions require prepare() before functional conversion")
        values = dict(
            self.scratch,
            logits=self.logits,
            candidates=self.candidates,
            ids=self.ids,
            probabilities=self.probabilities,
            valid=self.valid,
        )
        if self._has_token_limits:
            values["token_limits"] = self.token_limits
        row_inputs = dict(slots=self.slots, generations=self.generations, live_rows=self.live_rows)
        self.local_layout = {name: (tuple(t.shape), t.dtype) for name, t in values.items() if t is not None}
        names = {id(t): name for name, t in values.items() if t is not None}
        names.update({id(t): name for name, t in row_inputs.items()})
        for op in self.operations:
            op.local_slots = tuple((idx, names[id(val)]) for idx, val in enumerate(op.args) if id(val) in names)
            op.args = tuple(None if id(val) in names else val for val in op.args)
        if self.gather is not None:
            self.gather.functional(session=session)
        self.logits = self.candidates = self.ids = self.probabilities = self.valid = self.scratch = None
        if dynamic_inputs:
            self.slots = self.generations = self.live_rows = None
            if self._has_token_limits:
                self.token_limits = None
        self._functional = True
        return self

    def run(
        self,
        logits: torch.Tensor,
        candidates: torch.Tensor,
        *,
        slots: torch.Tensor | None = None,
        generations: torch.Tensor | None = None,
        live_rows: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        ids: torch.Tensor | None = None,
        probabilities: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.operations:
            raise RuntimeError("vocabulary top-k distributions require prepare() before execution")
        if not self._functional:
            raise RuntimeError("run() requires functional(); call the bound object directly otherwise")
        limits = self.token_limits if token_limits is None else token_limits
        if (limits is not None) != self._has_token_limits:
            raise ValueError("vocabulary top-k token_limits must match the prepared contract")
        device = logits.device
        skip = {"logits", "candidates", "token_limits", "gathered"}
        if ids is not None:
            skip.add("ids")
        if probabilities is not None:
            skip.add("probabilities")
        if valid is not None:
            skip.add("valid")
        local = {
            name: torch.empty(shape, dtype=dtype, device=device)
            for name, (shape, dtype) in self.local_layout.items()
            if name not in skip
        }
        local["logits"] = logits
        local["candidates"] = candidates
        if self._has_token_limits:
            local["token_limits"] = limits
        if ids is not None:
            local["ids"] = ids
        if probabilities is not None:
            local["probabilities"] = probabilities
        if valid is not None:
            local["valid"] = valid
        if logits.ndim not in (2, 3) or not logits.is_contiguous():
            raise ValueError("vocabulary top-k run() requires contiguous 2D or 3D logits")
        for name, val in (("slots", slots), ("generations", generations), ("live_rows", live_rows)):
            resolved = getattr(self, name) if val is None else val
            if resolved is None:
                raise ValueError(f"vocabulary top-k requires runtime {name} when prepared with dynamic_inputs=True")
            local[name] = resolved

        def _launch(op, extra_strides=()):
            args = list(op.args)
            for idx, key in op.local_slots:
                args[idx] = local[key]
            for idx, stride_val in extra_strides:
                args[idx] = stride_val
            launch_triton(op.kernel, op.compiled, tuple(args), op.grid, **op.options)

        if self.world == 1:
            stage1, finish = self.operations
            _launch(stage1, ((10, logits.stride(-2)), (14, candidates.stride(0))))
            _launch(finish, ((15, candidates.stride(0)),))
        else:
            stage1, pack, finish = self.operations
            _launch(stage1, ((10, logits.stride(-2)), (14, candidates.stride(0))))
            _launch(pack)
            gathered_i32 = self.gather(local["packet"].view(torch.bfloat16)).view(torch.int32)
            local["gathered"] = gathered_i32
            _launch(finish, ((15, gathered_i32.stride(0)), (16, candidates.stride(0))))
        return local["ids"], local["probabilities"], local["valid"]

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.operations:
            raise RuntimeError("vocabulary top-k distributions require prepare() before execution")
        if self._functional:
            raise RuntimeError("functional vocabulary top-k distributions require run(logits, candidates, ...)")
        if self.world == 1:
            stage1, finish = self.operations
            stage1()
            finish()
        else:
            stage1, pack, finish = self.operations
            stage1()
            pack()
            self.gather(self.scratch["packet"].view(torch.bfloat16))
            finish()
        return self.ids, self.probabilities, self.valid


class PreparedSparseChainVerification:
    """Serial-chain speculative verification over bounded sparse draft and target supports.

    Each request evaluates draft acceptance, monotonic survival ratios, and
    residual correction ``max(p - q, 0)`` (or bonus token sampling when every
    draft is accepted or ``W == 1``) in one Triton launch, emitting the exact
    ``SpeculativeAcceptance`` ABI consumed by ``PreparedSpeculativeCommit``.
    Active positive-probability entries in ``target_ids`` must carry distinct
    token IDs per ``(row, step)``.
    """

    def __init__(
        self,
        draft_support_ids: torch.Tensor | None,
        draft_support_probs: torch.Tensor | None,
        drafts: torch.Tensor,
        target_ids: torch.Tensor,
        target_probs: torch.Tensor,
        requests,
        slots: torch.Tensor,
        generations: torch.Tensor,
        live_rows: torch.Tensor,
        *,
        rng,
        draft_valid: torch.Tensor | None = None,
        target_valid: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        output: SpeculativeAcceptance | None = None,
        workspace=None,
    ):
        del workspace
        if target_ids.ndim != 3 or target_probs.ndim != 3:
            raise ValueError("sparse verification requires 3D [B, W, K] target_ids and target_probs")
        batch, width, k_t = target_ids.shape
        if not 1 <= k_t <= MAX_TOP_K:
            raise ValueError(f"target sparse support width must be in [1, {MAX_TOP_K}]")
        _geometry(batch, width)
        device = target_ids.device
        _tensor(target_ids, (batch, width, k_t), torch.int64, device, "target_ids")
        _tensor(target_probs, (batch, width, k_t), torch.float32, device, "target_probs")
        _tensor(drafts, (batch, width - 1), torch.int64, device, "drafts")
        _metadata(requests, slots, generations, live_rows, batch, device)
        for field_name in ("generation", "target_offset"):
            _tensor(getattr(rng, field_name), (requests.capacity,), torch.int64, device, f"rng.{field_name}")

        has_drafts = width > 1
        if has_drafts:
            if draft_support_ids is None or draft_support_probs is None:
                raise ValueError("sparse verification with width > 1 requires draft_support_ids and draft_support_probs")
            if draft_support_ids.ndim != 3 or draft_support_ids.shape[:2] != (batch, width - 1):
                raise ValueError("draft_support_ids requires [B, W-1, S_d]")
            s_d = draft_support_ids.shape[2]
            if not 1 <= s_d <= MAX_TOP_K:
                raise ValueError(f"draft sparse support width must be in [1, {MAX_TOP_K}]")
            _tensor(draft_support_ids, (batch, width - 1, s_d), torch.int64, device, "draft_support_ids")
            _tensor(draft_support_probs, (batch, width - 1, s_d), torch.float32, device, "draft_support_probs")
        else:
            s_d = 1
            if draft_support_ids is not None:
                if draft_support_ids.ndim != 3 or draft_support_ids.shape[:2] != (batch, 0) or draft_support_ids.dtype != torch.int64 or draft_support_ids.device != device or not draft_support_ids.is_contiguous():
                    raise ValueError("width-1 draft_support_ids requires contiguous int64 [B, 0, S_d]")
            if draft_support_probs is not None:
                if draft_support_probs.ndim != 3 or draft_support_probs.shape[:2] != (batch, 0) or draft_support_probs.dtype != torch.float32 or draft_support_probs.device != device or not draft_support_probs.is_contiguous():
                    raise ValueError("width-1 draft_support_probs requires contiguous float32 [B, 0, S_d]")

        draft_valid = (
            torch.ones((batch, width - 1), dtype=torch.bool, device=device)
            if draft_valid is None
            else draft_valid
        )
        target_valid = (
            torch.ones((batch, width), dtype=torch.bool, device=device)
            if target_valid is None
            else target_valid
        )
        _tensor(draft_valid, (batch, width - 1), torch.bool, device, "draft_valid")
        _tensor(target_valid, (batch, width), torch.bool, device, "target_valid")
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")

        self.draft_support_ids = draft_support_ids
        self.draft_support_probs = draft_support_probs
        self.drafts = drafts
        self.target_ids = target_ids
        self.target_probs = target_probs
        self.draft_valid = draft_valid
        self.target_valid = target_valid
        self.token_limits = token_limits
        self._has_token_limits = token_limits is not None
        self._has_drafts = has_drafts
        self.state = requests
        self.slots, self.generations, self.live_rows = slots, generations, live_rows
        self.rng = rng
        self.batch, self.width = batch, width
        self.k_t, self.s_d = k_t, s_d
        self.draw_reservation = 4 * ((width + 1 + 3) // 4)
        self.output = SpeculativeAcceptance.allocate(batch, width, device) if output is None else output
        self.output.validate(batch, width, device)
        self._dummy_survival = None if has_drafts else torch.empty((1,), dtype=torch.float32, device=device)
        self.kernel = None
        self._functional = False

    def prepare(self):
        if self.kernel is not None:
            return
        if self.target_ids.device.type != "cuda":
            raise ValueError("sparse chain verification requires CUDA")
        state, out = self.state, self.output
        b, w = self.batch, self.width
        d_ids_arg = self.draft_support_ids if self._has_drafts else self.target_ids
        d_probs_arg = self.draft_support_probs if self._has_drafts else self.target_probs
        drafts_arg = self.drafts if self._has_drafts else self.target_ids
        d_valid_arg = self.draft_valid if self._has_drafts else self.target_valid
        limits_arg = self.slots if self.token_limits is None else self.token_limits
        # When width == 1, survival has shape (B, 0); OutSurvival is never stored, so pass a disjoint float32 tensor
        # to keep Triton mutation analysis free of input/output aliasing.
        surv_arg = out.survival if self._has_drafts else self._dummy_survival
        surv_width = max(1, w - 1)

        self.kernel = prepare_triton(
            _sparse_chain_verify_kernel,
            (
                d_ids_arg,
                d_probs_arg,
                drafts_arg,
                self.target_ids,
                self.target_probs,
                d_valid_arg,
                self.target_valid,
                limits_arg,
                self.slots,
                self.generations,
                self.live_rows,
                state.generation,
                state.status,
                state.seed,
                self.rng.generation,
                self.rng.target_offset,
                out.token_ids,
                out.proposed_count,
                out.accepted_drafts,
                out.offered_drafts,
                out.valid,
                out.rng_increment,
                surv_arg,
            ),
            (b, 1, 1),
            CAPACITY=state.capacity,
            BATCH=b,
            BATCH_PAD=max(2, triton.next_power_of_2(b)),
            WIDTH=w,
            WIDTH_PAD=max(2, triton.next_power_of_2(w)),
            SURV_WIDTH=surv_width,
            SURV_PAD=max(2, triton.next_power_of_2(surv_width)),
            VOCAB_SIZE=state.vocab_size,
            K_T=self.k_t,
            K_T_PAD=max(2, triton.next_power_of_2(self.k_t)),
            S_D=self.s_d,
            S_D_PAD=max(2, triton.next_power_of_2(self.s_d)),
            HAS_DRAFTS=self._has_drafts,
            HAS_TOKEN_LIMITS=self._has_token_limits,
            RESERVATION=self.draw_reservation,
            RUNNING_STATE=RUNNING,
            num_warps=4,
            enable_fp_fusion=False,
        )

    def functional(self, *, session=None, dynamic_inputs=False):
        del session
        if self._functional:
            return self
        if self.kernel is None:
            raise RuntimeError("sparse chain verification requires prepare() before functional conversion")
        op = self.kernel
        slot_map = {
            3: "target_ids",
            4: "target_probs",
            6: "target_valid",
            16: "out_token_ids",
            17: "out_proposed_count",
            18: "out_accepted_drafts",
            19: "out_offered_drafts",
            20: "out_valid",
            21: "out_rng_increment",
        }
        if self._has_drafts:
            slot_map.update({
                0: "draft_support_ids",
                1: "draft_support_probs",
                2: "drafts",
                5: "draft_valid",
                22: "out_survival",
            })
        else:
            slot_map.update({
                0: "target_ids",
                1: "target_probs",
                2: "target_ids",
                5: "target_valid",
                22: "dummy_survival",
            })
        slot_map.update({8: "slots", 9: "generations", 10: "live_rows"})
        if self._has_token_limits:
            slot_map[7] = "token_limits"
        else:
            slot_map[7] = "slots"
        op.local_slots = tuple(sorted(slot_map.items()))
        op.args = tuple(None if idx in slot_map else val for idx, val in enumerate(op.args))
        self.draft_support_ids = self.draft_support_probs = self.drafts = None
        self.target_ids = self.target_probs = self.draft_valid = self.target_valid = None
        self.output = self._dummy_survival = None
        if dynamic_inputs:
            self.slots = self.generations = self.live_rows = None
            if self._has_token_limits:
                self.token_limits = None
        self._functional = True
        return self

    def run(
        self,
        draft_support_ids: torch.Tensor | None,
        draft_support_probs: torch.Tensor | None,
        drafts: torch.Tensor,
        target_ids: torch.Tensor,
        target_probs: torch.Tensor,
        *,
        draft_valid: torch.Tensor | None = None,
        target_valid: torch.Tensor | None = None,
        token_limits: torch.Tensor | None = None,
        slots: torch.Tensor | None = None,
        generations: torch.Tensor | None = None,
        live_rows: torch.Tensor | None = None,
        output: SpeculativeAcceptance | None = None,
    ) -> SpeculativeAcceptance:
        if self.kernel is None:
            raise RuntimeError("sparse chain verification requires prepare() before execution")
        if not self._functional:
            raise RuntimeError("run() requires functional(); call the bound object directly otherwise")
        limits = self.token_limits if token_limits is None else token_limits
        if (limits is not None) != self._has_token_limits:
            raise ValueError("sparse verification token_limits must match the prepared contract")
        device = target_ids.device
        out = SpeculativeAcceptance.allocate(self.batch, self.width, device) if output is None else output
        if self._has_drafts and (draft_support_ids is None or draft_support_probs is None):
            raise ValueError("sparse verification with width > 1 requires draft_support_ids and draft_support_probs")
        if target_valid is None:
            target_valid = torch.ones((self.batch, self.width), dtype=torch.bool, device=device)
        if self._has_drafts and draft_valid is None:
            draft_valid = torch.ones((self.batch, self.width - 1), dtype=torch.bool, device=device)

        local = {
            "draft_support_ids": draft_support_ids,
            "draft_support_probs": draft_support_probs,
            "drafts": drafts,
            "target_ids": target_ids,
            "target_probs": target_probs,
            "draft_valid": draft_valid,
            "target_valid": target_valid,
            "token_limits": limits,
            "out_token_ids": out.token_ids,
            "out_proposed_count": out.proposed_count,
            "out_accepted_drafts": out.accepted_drafts,
            "out_offered_drafts": out.offered_drafts,
            "out_valid": out.valid,
            "out_rng_increment": out.rng_increment,
            "out_survival": out.survival,
            "dummy_survival": None if self._has_drafts else torch.empty((1,), dtype=torch.float32, device=device),
        }
        for name, val in (("slots", slots), ("generations", generations), ("live_rows", live_rows)):
            resolved = getattr(self, name) if val is None else val
            if resolved is None:
                raise ValueError(f"sparse verification requires runtime {name} when prepared with dynamic_inputs=True")
            local[name] = resolved
        op = self.kernel
        args = list(op.args)
        for idx, key in op.local_slots:
            args[idx] = local[key]
        launch_triton(op.kernel, op.compiled, tuple(args), op.grid, **op.options)
        return out

    def __call__(self) -> SpeculativeAcceptance:
        if self.kernel is None:
            raise RuntimeError("sparse chain verification requires prepare() before execution")
        if self._functional:
            raise RuntimeError("functional sparse chain verification requires run(...)")
        self.kernel()
        return self.output
