# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-pass two-stage Triton packed top-k for DFlash2 vocabulary shortlists."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_MAX_TOP_K = 32
_MAX_STAGE2_CANDS = 2048


def _plan_stage1(rows: int, local_vocab: int, top_k: int) -> tuple[bool, int, int, int, int]:
    """Choose Stage 1 kernel variant and tiling: (use_stream, tile, tiles_per_chunk, num_chunks, num_warps)."""
    if local_vocab <= 2048:
        tile = max(64, triton.next_power_of_2(local_vocab))
        num_warps = 1 if tile <= 256 else (2 if tile <= 1024 else 4)
        return False, tile, 1, 1, num_warps
    # Streaming threshold-pruned chunks saturate HBM bandwidth once total CTAs fill the GPU.
    if local_vocab >= 16384 and rows * triton.cdiv(local_vocab, 16384) >= 1024:
        tpc = 16
        while triton.cdiv(local_vocab, 1024 * tpc) * top_k > _MAX_STAGE2_CANDS:
            tpc *= 2
        return True, 1024, tpc, triton.cdiv(local_vocab, 1024 * tpc), 2
    for tile, num_warps in ((2048, 4), (4096, 8)):
        num_chunks = triton.cdiv(local_vocab, tile)
        if num_chunks * top_k <= _MAX_STAGE2_CANDS:
            return False, tile, 1, num_chunks, num_warps
    tpc = 8
    while triton.cdiv(local_vocab, 1024 * tpc) * top_k > _MAX_STAGE2_CANDS:
        tpc *= 2
    return True, 1024, tpc, triton.cdiv(local_vocab, 1024 * tpc), 2


def _stage2_launch_config(total_cands: int) -> tuple[int, int]:
    block = max(32, triton.next_power_of_2(total_cands))
    if block <= 512:
        return block, 1
    if block <= 1024:
        return block, 2
    return block, 4


@triton.jit
def _bf16_u16_to_ord(u16):
    """Map raw BF16 bits to a monotonic uint16 key with +-NaN > +inf and -0.0 == +0.0."""
    is_nan = (u16 & 0x7FFF) > 0x7F80
    is_neg = (u16 & 0x8000) != 0
    is_neg_zero = u16 == 0x8000
    ord_val = tl.where(is_neg, u16 ^ 0xFFFF, u16 ^ 0x8000)
    ord_val = tl.where(is_neg_zero, 0x8000, ord_val)
    ord_val = tl.where(is_nan, 0xFFFF, ord_val)
    return ord_val


@triton.jit
def _ord_u16_to_bf16_u16(ord_u16):
    """Invert _bf16_u16_to_ord (mapping 0xFFFF back to canonical quiet NaN 0x7FC0)."""
    is_nan = ord_u16 == 0xFFFF
    is_pos = ord_u16 >= 0x8000
    raw = tl.where(is_pos, ord_u16 ^ 0x8000, ord_u16 ^ 0xFFFF)
    raw = tl.where(is_nan, 0x7FC0, raw)
    return raw.to(tl.uint16)


@triton.jit
def _f32_u32_to_ord(u32):
    """Map raw FP32 bits to a monotonic uint32 key with +-NaN > +inf and -0.0 == +0.0."""
    is_nan = (u32 & 0x7FFFFFFF) > 0x7F800000
    is_neg = (u32 & 0x80000000) != 0
    is_neg_zero = u32 == 0x80000000
    ord_val = tl.where(is_neg, u32 ^ 0xFFFFFFFF, u32 ^ 0x80000000)
    ord_val = tl.where(is_neg_zero, 0x80000000, ord_val)
    ord_val = tl.where(is_nan, 0xFFFFFFFF, ord_val)
    return ord_val


@triton.jit
def _ord_u32_to_f32_u32(ord_u32):
    """Invert _f32_u32_to_ord (mapping 0xFFFFFFFF back to canonical quiet NaN 0x7FC00000)."""
    is_nan = ord_u32 == 0xFFFFFFFF
    is_pos = (ord_u32 & 0x80000000) != 0
    raw = tl.where(is_pos, ord_u32 ^ 0x80000000, ord_u32 ^ 0xFFFFFFFF)
    raw = tl.where(is_nan, 0x7FC00000, raw)
    return raw.to(tl.uint32)


@triton.jit
def _topk_stage1_single_tile(
    Logits, VocabOffset, OutKeys,
    LS: tl.constexpr, LOCAL_VOCAB: tl.constexpr, VOCAB_SIZE: tl.constexpr,
    K: tl.constexpr, CHUNK_SIZE: tl.constexpr, NUM_CHUNKS: tl.constexpr,
    PADDED: tl.constexpr,
):
    """Extract top-K packed keys from one CHUNK_SIZE slice of a BF16 logit row."""
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    chunk_start = chunk * CHUNK_SIZE
    offs = tl.arange(0, CHUNK_SIZE)
    cols = chunk_start + offs
    in_local = cols < LOCAL_VOCAB

    raw_u16 = tl.load(Logits + row.to(tl.int64) * LS + cols, mask=in_local, other=0).to(tl.uint16, bitcast=True)
    if PADDED:
        vocab_off = tl.load(VocabOffset).to(tl.int32)
        raw_u16 = tl.where((cols + vocab_off) < VOCAB_SIZE, raw_u16, 0xFF80)

    ord_u16 = _bf16_u16_to_ord(raw_u16)
    # Valid entries have ord_u16 >= 0x007F (-inf), so packed >= 0x007F0000 > 0 sentinel.
    packed = tl.where(
        in_local,
        (ord_u16.to(tl.uint32) << 16) | (0xFFFF ^ offs.to(tl.uint32)),
        tl.zeros((CHUNK_SIZE,), dtype=tl.uint32),
    )

    out_base = (row.to(tl.int64) * NUM_CHUNKS + chunk) * K
    for k_idx in tl.static_range(K):
        best = tl.max(packed, axis=0)
        packed = tl.where(packed == best, tl.zeros((CHUNK_SIZE,), dtype=tl.uint32), packed)
        is_valid = best != 0
        win_ord = (best >> 16) & 0xFFFF
        win_off = (0xFFFF ^ (best & 0xFFFF)).to(tl.int32)
        win_col = chunk_start + win_off
        key64 = tl.where(
            is_valid,
            (win_ord.to(tl.int64) << 31) | (0x7FFFFFFF - win_col).to(tl.int64),
            tl.full((), -1, dtype=tl.int64),
        )
        tl.store(OutKeys + out_base + k_idx, key64)


@triton.jit
def _topk_stage1_stream(
    Logits, VocabOffset, OutKeys,
    LS: tl.constexpr, LOCAL_VOCAB: tl.constexpr, VOCAB_SIZE: tl.constexpr,
    K: tl.constexpr, K_PAD: tl.constexpr,
    TILE: tl.constexpr, TILES_PER_CHUNK: tl.constexpr, NUM_CHUNKS: tl.constexpr,
    PADDED: tl.constexpr,
):
    """Stream TILES_PER_CHUNK tiles per CTA with exact running-minimum threshold pruning."""
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    chunk_base = chunk * (TILES_PER_CHUNK * TILE)
    if PADDED:
        vocab_off = tl.load(VocabOffset).to(tl.int32)
    offs = tl.arange(0, TILE)
    k_offs = tl.arange(0, K_PAD)

    # Lanes >= K hold INT64_MAX so tl.min/tl.argmin only consider active slots 0..K-1.
    top_keys = tl.where(k_offs < K, tl.full((K_PAD,), -1, dtype=tl.int64), tl.full((K_PAD,), 0x7FFFFFFFFFFFFFFF, dtype=tl.int64))
    min_key = tl.full((), -1, dtype=tl.int64)

    for t in tl.static_range(TILES_PER_CHUNK):
        tile_start = chunk_base + t * TILE
        cols = tile_start + offs
        in_local = cols < LOCAL_VOCAB
        raw_u16 = tl.load(Logits + row.to(tl.int64) * LS + cols, mask=in_local, other=0).to(tl.uint16, bitcast=True)
        if PADDED:
            raw_u16 = tl.where((cols + vocab_off) < VOCAB_SIZE, raw_u16, 0xFF80)
        ord_u16 = _bf16_u16_to_ord(raw_u16)
        packed = tl.where(
            in_local,
            (ord_u16.to(tl.uint32) << 16) | (0xFFFF ^ offs.to(tl.uint32)),
            tl.zeros((TILE,), dtype=tl.uint32),
        )
        if t == 0:
            for k_idx in tl.static_range(K):
                best = tl.max(packed, axis=0)
                packed = tl.where(packed == best, tl.zeros((TILE,), dtype=tl.uint32), packed)
                is_valid = best != 0
                win_ord = (best >> 16) & 0xFFFF
                win_off = (0xFFFF ^ (best & 0xFFFF)).to(tl.int32)
                win_col = tile_start + win_off
                key64 = tl.where(
                    is_valid,
                    (win_ord.to(tl.int64) << 31) | (0x7FFFFFFF - win_col).to(tl.int64),
                    tl.full((), -1, dtype=tl.int64),
                )
                top_keys = tl.where(k_offs == k_idx, key64, top_keys)
            min_key = tl.min(top_keys, axis=0)
        else:
            best = tl.max(packed, axis=0)
            is_valid = best != 0
            win_ord = (best >> 16) & 0xFFFF
            win_off = (0xFFFF ^ (best & 0xFFFF)).to(tl.int32)
            win_col = tile_start + win_off
            cand_key = tl.where(
                is_valid,
                (win_ord.to(tl.int64) << 31) | (0x7FFFFFFF - win_col).to(tl.int64),
                tl.full((), -1, dtype=tl.int64),
            )
            while cand_key > min_key:
                min_pos = tl.argmin(top_keys, axis=0)
                top_keys = tl.where(k_offs == min_pos, cand_key, top_keys)
                min_key = tl.min(top_keys, axis=0)
                packed = tl.where(packed == best, tl.zeros((TILE,), dtype=tl.uint32), packed)
                best = tl.max(packed, axis=0)
                is_valid = best != 0
                win_ord = (best >> 16) & 0xFFFF
                win_off = (0xFFFF ^ (best & 0xFFFF)).to(tl.int32)
                win_col = tile_start + win_off
                cand_key = tl.where(
                    is_valid,
                    (win_ord.to(tl.int64) << 31) | (0x7FFFFFFF - win_col).to(tl.int64),
                    tl.full((), -1, dtype=tl.int64),
                )

    out_base = (row.to(tl.int64) * NUM_CHUNKS + chunk) * K
    tl.store(OutKeys + out_base + k_offs, top_keys, mask=k_offs < K)


@triton.jit
def _topk_stage2(
    InKeys, VocabOffset, OutUnary, OutIds,
    TOTAL_CANDS: tl.constexpr, BLOCK_S2: tl.constexpr,
    K: tl.constexpr, VOCAB_SIZE: tl.constexpr,
    MULTIPLIER: tl.constexpr, SOFTCAP: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr, PADDED: tl.constexpr,
):
    """Single-CTA merge of Stage 1 chunk candidates into final FP32 unary scores and int64 IDs."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_S2)
    mask = offs < TOTAL_CANDS
    keys = tl.load(InKeys + row.to(tl.int64) * TOTAL_CANDS + offs, mask=mask, other=-1)
    vocab_off = tl.load(VocabOffset).to(tl.int32)
    out_base = row.to(tl.int64) * K
    for k_idx in tl.static_range(K):
        best = tl.max(keys, axis=0)
        keys = tl.where(keys == best, tl.full((BLOCK_S2,), -1, dtype=tl.int64), keys)
        win_ord = ((best >> 31) & 0xFFFF).to(tl.uint16)
        local_col = (0x7FFFFFFF - (best & 0x7FFFFFFF)).to(tl.int32)
        global_id = local_col + vocab_off
        raw_u16 = _ord_u16_to_bf16_u16(win_ord)
        val_f32 = raw_u16.to(tl.bfloat16, bitcast=True).to(tl.float32) * MULTIPLIER
        if HAS_SOFTCAP:
            val_f32 = libdevice.tanh(val_f32 / SOFTCAP) * SOFTCAP
            if PADDED:
                val_f32 = tl.where(global_id < VOCAB_SIZE, val_f32, float("-inf"))
        tl.store(OutUnary + out_base + k_idx, val_f32)
        tl.store(OutIds + out_base + k_idx, global_id.to(tl.int64))


@triton.jit
def _topk_stage2_pack(
    InKeys, VocabOffset, OutPacket,
    TOTAL_CANDS: tl.constexpr, BLOCK_S2: tl.constexpr,
    K: tl.constexpr, VOCAB_SIZE: tl.constexpr, WORDS_PER_RANK: tl.constexpr,
    MULTIPLIER: tl.constexpr, SOFTCAP: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr, PADDED: tl.constexpr,
):
    """Merge Stage 1 candidates directly into the int32 send packet [scores(K), ids(K), zeros]."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_S2)
    mask = offs < TOTAL_CANDS
    keys = tl.load(InKeys + row.to(tl.int64) * TOTAL_CANDS + offs, mask=mask, other=-1)
    vocab_off = tl.load(VocabOffset).to(tl.int32)
    out_base = row.to(tl.int64) * WORDS_PER_RANK
    for k_idx in tl.static_range(K):
        best = tl.max(keys, axis=0)
        keys = tl.where(keys == best, tl.full((BLOCK_S2,), -1, dtype=tl.int64), keys)
        win_ord = ((best >> 31) & 0xFFFF).to(tl.uint16)
        local_col = (0x7FFFFFFF - (best & 0x7FFFFFFF)).to(tl.int32)
        global_id = local_col + vocab_off
        raw_u16 = _ord_u16_to_bf16_u16(win_ord)
        val_f32 = raw_u16.to(tl.bfloat16, bitcast=True).to(tl.float32) * MULTIPLIER
        if HAS_SOFTCAP:
            val_f32 = libdevice.tanh(val_f32 / SOFTCAP) * SOFTCAP
            if PADDED:
                val_f32 = tl.where(global_id < VOCAB_SIZE, val_f32, float("-inf"))
        tl.store(OutPacket + out_base + k_idx, val_f32.to(tl.int32, bitcast=True))
        tl.store(OutPacket + out_base + K + k_idx, global_id)
    if WORDS_PER_RANK > 2 * K:
        pad_offs = tl.arange(0, BLOCK_S2)
        pad_idx = 2 * K + pad_offs
        tl.store(
            OutPacket + out_base + pad_idx,
            tl.zeros((BLOCK_S2,), dtype=tl.int32),
            mask=pad_idx < WORDS_PER_RANK,
        )


@triton.jit
def _topk_merge_gathered(
    GatheredI32, OutUnary, OutIds,
    GS: tl.constexpr, WORLD_SIZE: tl.constexpr, WORDS_PER_RANK: tl.constexpr,
    K: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """Single-CTA merge of all-gathered per-rank FP32 score/ID shortlist packets."""
    row = tl.program_id(0)
    idx = tl.arange(0, BLOCK_M)
    total = WORLD_SIZE * K
    valid = idx < total
    rank_idx = idx // K
    slot_idx = idx % K
    row_base = row.to(tl.int64) * GS
    rank_base = row_base + rank_idx * WORDS_PER_RANK
    val_u32 = tl.load(GatheredI32 + rank_base + slot_idx, mask=valid, other=0).to(tl.uint32, bitcast=True)
    gid = tl.load(GatheredI32 + rank_base + K + slot_idx, mask=valid, other=0).to(tl.int32)
    ord_u32 = _f32_u32_to_ord(val_u32)
    # 32-bit ordered FP32 key + 31-bit descending global ID fits in 63 bits (bit 63 = 0 > -1 sentinel).
    keys = tl.where(
        valid,
        (ord_u32.to(tl.int64) << 31) | (0x7FFFFFFF - gid).to(tl.int64),
        tl.full((BLOCK_M,), -1, dtype=tl.int64),
    )
    out_base = row.to(tl.int64) * K
    for k_idx in tl.static_range(K):
        best = tl.max(keys, axis=0)
        keys = tl.where(keys == best, tl.full((BLOCK_M,), -1, dtype=tl.int64), keys)
        win_ord = ((best >> 31) & 0xFFFFFFFF).to(tl.uint32)
        win_gid = (0x7FFFFFFF - (best & 0x7FFFFFFF)).to(tl.int32)
        win_f32 = _ord_u32_to_f32_u32(win_ord).to(tl.float32, bitcast=True)
        tl.store(OutUnary + out_base + k_idx, win_f32)
        tl.store(OutIds + out_base + k_idx, win_gid.to(tl.int64))


def can_shortlist_topk(
    local_logits: torch.Tensor,
    vocab_offset: torch.Tensor | None,
    *,
    top_k: int,
    vocabulary_size: int,
    world_size: int,
    shortlist_cols: int = 0,
) -> bool:
    if (not local_logits.is_cuda or local_logits.dtype != torch.bfloat16
            or local_logits.ndim != 2 or local_logits.stride(1) != 1
            or local_logits.shape[0] <= 0 or local_logits.shape[1] < top_k
            or not 1 <= top_k <= _MAX_TOP_K
            or vocab_offset is None or not vocab_offset.is_cuda
            or vocab_offset.device != local_logits.device
            or vocab_offset.dtype != torch.int32 or vocab_offset.numel() != 1
            or vocabulary_size <= 0 or local_logits.shape[1] * world_size >= 2**31):
        return False
    if shortlist_cols > 0:
        words_per_rank = shortlist_cols // 2
        if shortlist_cols % 2 != 0 or words_per_rank < 2 * top_k or world_size * top_k > _MAX_STAGE2_CANDS:
            return False
    return True


def _run_stage1(
    local_logits: torch.Tensor,
    vocab_offset: torch.Tensor,
    *,
    top_k: int,
    vocabulary_size: int,
    padded: bool,
) -> tuple[torch.Tensor, int]:
    rows, local_vocab = local_logits.shape
    use_stream, tile, tpc, num_chunks, num_warps = _plan_stage1(rows, local_vocab, top_k)
    total_cands = num_chunks * top_k
    stage1_keys = torch.empty((rows, total_cands), dtype=torch.int64, device=local_logits.device)
    if use_stream:
        k_pad = max(2, triton.next_power_of_2(top_k))
        torch.library.wrap_triton(_topk_stage1_stream)[(rows, num_chunks)](
            local_logits, vocab_offset, stage1_keys,
            local_logits.stride(0), local_vocab, vocabulary_size,
            top_k, k_pad, tile, tpc, num_chunks, padded,
            num_warps=num_warps,
        )
    else:
        torch.library.wrap_triton(_topk_stage1_single_tile)[(rows, num_chunks)](
            local_logits, vocab_offset, stage1_keys,
            local_logits.stride(0), local_vocab, vocabulary_size,
            top_k, tile, num_chunks, padded,
            num_warps=num_warps,
        )
    return stage1_keys, total_cands


def shortlist_topk(
    local_logits: torch.Tensor,
    vocab_offset: torch.Tensor,
    *,
    top_k: int,
    vocabulary_size: int,
    multiplier: float,
    softcap: float | None,
    padded: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass two-stage top-k returning FP32 unary scores [M, top_k] and int64 IDs [M, top_k]."""
    rows = local_logits.shape[0]
    stage1_keys, total_cands = _run_stage1(
        local_logits, vocab_offset, top_k=top_k, vocabulary_size=vocabulary_size, padded=padded,
    )
    block_s2, num_warps = _stage2_launch_config(total_cands)
    out_unary = torch.empty((rows, top_k), dtype=torch.float32, device=local_logits.device)
    out_ids = torch.empty((rows, top_k), dtype=torch.int64, device=local_logits.device)
    has_softcap = softcap is not None
    softcap_val = float(softcap) if has_softcap else 1.0
    torch.library.wrap_triton(_topk_stage2)[(rows,)](
        stage1_keys, vocab_offset, out_unary, out_ids,
        total_cands, block_s2, top_k, vocabulary_size,
        float(multiplier), softcap_val, has_softcap, padded,
        num_warps=num_warps,
    )
    return out_unary, out_ids


def shortlist_topk_pack(
    local_logits: torch.Tensor,
    vocab_offset: torch.Tensor,
    *,
    top_k: int,
    vocabulary_size: int,
    multiplier: float,
    softcap: float | None,
    padded: bool,
    shortlist_cols: int,
) -> torch.Tensor:
    """Single-pass two-stage top-k packed directly into the BF16-viewed int32 all-gather packet."""
    rows = local_logits.shape[0]
    words_per_rank = shortlist_cols // 2
    stage1_keys, total_cands = _run_stage1(
        local_logits, vocab_offset, top_k=top_k, vocabulary_size=vocabulary_size, padded=padded,
    )
    block_s2, num_warps = _stage2_launch_config(max(total_cands, words_per_rank))
    packet_i32 = torch.empty((rows, words_per_rank), dtype=torch.int32, device=local_logits.device)
    has_softcap = softcap is not None
    softcap_val = float(softcap) if has_softcap else 1.0
    torch.library.wrap_triton(_topk_stage2_pack)[(rows,)](
        stage1_keys, vocab_offset, packet_i32,
        total_cands, block_s2, top_k, vocabulary_size, words_per_rank,
        float(multiplier), softcap_val, has_softcap, padded,
        num_warps=num_warps,
    )
    return packet_i32.view(torch.bfloat16)


def shortlist_topk_merge(
    gathered: torch.Tensor,
    *,
    top_k: int,
    world_size: int,
    shortlist_cols: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-CTA merge over all-gathered per-rank shortlist packets."""
    rows = gathered.shape[0]
    words_per_rank = shortlist_cols // 2
    gathered_i32 = gathered.view(torch.int32)
    block_m, num_warps = _stage2_launch_config(world_size * top_k)
    out_unary = torch.empty((rows, top_k), dtype=torch.float32, device=gathered.device)
    out_ids = torch.empty((rows, top_k), dtype=torch.int64, device=gathered.device)
    torch.library.wrap_triton(_topk_merge_gathered)[(rows,)](
        gathered_i32, out_unary, out_ids,
        gathered_i32.stride(0), world_size, words_per_rank, top_k, block_m,
        num_warps=num_warps,
    )
    return out_unary, out_ids
