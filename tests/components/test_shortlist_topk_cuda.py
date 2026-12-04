# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA verification for single-pass two-stage Triton shortlist top-k."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") and torch.cuda.is_available()),
    reason="set FLARE_RUN_CUDA_TESTS=1 on a CUDA host",
)


def _reference_shortlist(local_logits, vocab_offset, *, top_k, vocabulary_size, world_size, multiplier, softcap):
    local_vocab = local_logits.shape[-1]
    padded = local_vocab * world_size != vocabulary_size
    valid_col = None
    if padded:
        col_ids = torch.arange(local_vocab, device=local_logits.device, dtype=torch.int32) + vocab_offset
        valid_col = col_ids < vocabulary_size
    monotonic = multiplier > 0 and (softcap is None or softcap > 0)
    if monotonic:
        work = torch.where(valid_col[None, :], local_logits, -torch.inf) if padded else local_logits
        local_vals, local_pos = work.topk(top_k, dim=-1, sorted=True)
        ids = (local_pos.to(torch.int32) + vocab_offset).long()
        unary = local_vals.float() * multiplier
        if softcap is not None:
            unary = (unary / softcap).tanh() * softcap
            if padded:
                unary = torch.where(ids < vocabulary_size, unary, -torch.inf)
        return unary, ids
    scores = local_logits.float() * multiplier
    if softcap is not None:
        scores = (scores / softcap).tanh() * softcap
    if padded:
        scores = torch.where(valid_col[None, :], scores, -torch.inf)
    unary, local_pos = scores.topk(top_k, dim=-1, sorted=True)
    ids = (local_pos.to(torch.int32) + vocab_offset).long()
    return unary, ids


def _assert_shortlist_equivalent(actual_u, actual_i, ref_u, ref_i, *, check_strict_ids=False):
    assert actual_u.shape == ref_u.shape and actual_i.shape == ref_i.shape
    rows, k = actual_u.shape
    for r in range(rows):
        # Distinct IDs in every row.
        assert actual_i[r].unique().numel() == k
        # Compare sorted multiset of values (handling NaN explicitly).
        au_nan = torch.isnan(actual_u[r])
        ru_nan = torch.isnan(ref_u[r])
        assert au_nan.sum().item() == ru_nan.sum().item()
        a_fin = actual_u[r][~au_nan].sort(descending=True).values
        r_fin = ref_u[r][~ru_nan].sort(descending=True).values
        torch.testing.assert_close(a_fin, r_fin, atol=1e-6, rtol=1e-6)
        if check_strict_ids:
            assert torch.equal(actual_i[r], ref_i[r])


@pytest.mark.parametrize(
    "rows,local_vocab,vocab_size,top_k",
    [
        (5, 248320, 248320, 16),
        (7, 248320, 248320, 16),
        (28, 248320, 248320, 16),
        (40, 248320, 248320, 16),
        (56, 248320, 248320, 16),
        (160, 248320, 248320, 16),
        (224, 248320, 248320, 16),
        (7, 124160, 124160, 16),
        (160, 124160, 124160, 16),
        (7, 62080, 62080, 16),
        (5, 4100, 4100, 16),     # Final chunk has only 4 valid elements (< top_k).
        (5, 4100, 4093, 16),     # Padded vocabulary tail.
        (4, 257, 257, 1),
        (4, 257, 257, 12),
        (4, 512, 500, 20),       # Non-power-of-two top_k with padded tail.
        (64, 32768, 32700, 20),  # Streaming path with non-power-of-two top_k and padded tail.
        (4, 5000, 5000, 32),
    ],
)
@torch.no_grad()
def test_shortlist_topk_matches_pytorch_across_shapes(rows, local_vocab, vocab_size, top_k):
    """Single-pass Triton top-k matches PyTorch reference across single-tile and streaming regimes."""
    from hyperflare_recipes.components.shortlist_topk import shortlist_topk

    torch.cuda.set_device(0)
    torch.manual_seed(3100 + rows * 7 + top_k)
    logits = torch.randn((rows, local_vocab), dtype=torch.bfloat16, device="cuda") * 4.0
    voff = torch.tensor(0, dtype=torch.int32, device="cuda")
    padded = local_vocab != vocab_size

    actual_u, actual_i = shortlist_topk(
        logits, voff, top_k=top_k, vocabulary_size=vocab_size,
        multiplier=1.0, softcap=None, padded=padded,
    )
    ref_u, ref_i = _reference_shortlist(
        logits, voff, top_k=top_k, vocabulary_size=vocab_size, world_size=1,
        multiplier=1.0, softcap=None,
    )
    _assert_shortlist_equivalent(actual_u, actual_i, ref_u, ref_i)
    if padded:
        assert (actual_i[actual_u > -torch.inf] < vocab_size).all()


@pytest.mark.parametrize("rows,local_vocab", [(6, 4100), (64, 32768)])
@torch.no_grad()
def test_shortlist_topk_edge_values_ties_signed_zero_inf_nan_and_adversarial(rows, local_vocab):
    """Verify ties, signed zero, negative values, +-inf, +-NaN, padded NaN, and ascending/descending rows."""
    from hyperflare_recipes.components.shortlist_topk import shortlist_topk

    torch.cuda.set_device(0)
    top_k = 16
    vocab_size = local_vocab - 7  # Leave 7 padded tail columns.
    voff = torch.tensor(0, dtype=torch.int32, device="cuda")
    logits = torch.full((rows, local_vocab), -5.0, dtype=torch.bfloat16, device="cuda")

    # Row 0: exact all-ties -> must select ascending IDs 0..top_k-1.
    logits[0].fill_(1.25)
    # Row 1: mixed +0.0 and -0.0 ties -> -0.0 == +0.0, ascending IDs 0..top_k-1, finite 0.0 outputs.
    logits[1].zero_()
    logits[1, 0::2] = -0.0
    logits[1, 1::2] = 0.0
    # Row 2: strictly ascending (worst case for threshold-pruned streaming).
    asc = torch.linspace(-10.0, 10.0, local_vocab, dtype=torch.float32, device="cuda").bfloat16()
    logits[2].copy_(asc)
    # Row 3: negative values with -inf, +inf, positive NaN, and negative NaN (0xFFC0).
    logits[3].fill_(-100.0)
    logits[3, 17] = float("-inf")
    logits[3, 1025] = float("inf")
    logits[3, 2049] = torch.tensor(0x7FC0, dtype=torch.uint16, device="cuda").view(torch.bfloat16)
    logits[3, 3073] = torch.tensor(0xFFC0, dtype=torch.uint16, device="cuda").view(torch.bfloat16)
    # Put a NaN in the padded tail of row 4 -> must be masked to -inf and NOT selected!
    logits[4].fill_(-2.0)
    logits[4, vocab_size:] = float("nan")
    logits[4, 50] = 3.0
    # Row 5: all -inf.
    logits[5].fill_(float("-inf"))

    actual_u, actual_i = shortlist_topk(
        logits, voff, top_k=top_k, vocabulary_size=vocab_size,
        multiplier=1.0, softcap=None, padded=True,
    )
    ref_u, ref_i = _reference_shortlist(
        logits, voff, top_k=top_k, vocabulary_size=vocab_size, world_size=1,
        multiplier=1.0, softcap=None,
    )
    _assert_shortlist_equivalent(actual_u, actual_i, ref_u, ref_i)

    # Row 0 & Row 1 deterministic ascending-ID tie-breaking.
    expected_ties = torch.arange(top_k, dtype=torch.int64, device="cuda")
    assert torch.equal(actual_i[0], expected_ties)
    assert torch.equal(actual_i[1], expected_ties)
    assert torch.equal(actual_u[1], torch.zeros(top_k, dtype=torch.float32, device="cuda"))
    # Row 3: both +NaN (2049) and -NaN (3073) beat +inf (1025).
    assert torch.isnan(actual_u[3, 0]) and torch.isnan(actual_u[3, 1])
    assert set(actual_i[3, :2].tolist()) == {2049, 3073}
    assert torch.isinf(actual_u[3, 2]) and actual_u[3, 2] > 0 and actual_i[3, 2].item() == 1025
    # Row 4: padded tail NaN must not leak into shortlist.
    assert not torch.isnan(actual_u[4]).any()
    assert actual_i[4, 0].item() == 50 and actual_u[4, 0].item() == 3.0
    # Row 5: all -inf produces distinct in-bounds ascending IDs.
    assert torch.equal(actual_i[5], expected_ties)
    assert torch.isinf(actual_u[5]).all() and (actual_u[5] < 0).all()


@pytest.mark.parametrize("world_size,local_vocab,vocab_size,top_k", [
    (1, 4100, 4093, 16),
    (2, 2048, 4090, 16),
    (2, 64, 70, 16),          # Rank 1 has only 6 valid cols < top_k (padded slots must stay -inf after softcap).
    (2, 2048, 4090, 20),      # words_per_rank > 2 * top_k (requires zero-padding inside packet).
    (4, 16384, 65500, 16),    # Streaming + TP4 merge.
])
@pytest.mark.parametrize("multiplier,softcap", [(1.0, None), (0.75, 30.0), (-0.5, None), (0.0, 30.0)])
@torch.no_grad()
def test_prepared_draft_shortlist_distributed_softcap_and_fallbacks(
    world_size, local_vocab, vocab_size, top_k, multiplier, softcap
):
    """PreparedDraft._shortlist_from_local_logits matches full-vocab reference across TP1/2/4, softcap, and fallbacks."""
    from hyperflare_recipes.components.dflash2 import PreparedDraft

    torch.cuda.set_device(0)
    torch.manual_seed(5500 + world_size * 31 + top_k)
    batch, positions = (16, 5) if local_vocab >= 16384 else (2, 5)
    rows = batch * positions
    total_padded = world_size * local_vocab
    full_logits = torch.randn((rows, total_padded), dtype=torch.bfloat16, device="cuda") * 5.0
    # Force an exact tie across ranks on row 0 to test deterministic cross-rank tie-breaking.
    full_logits[0].fill_(0.5)
    shards = full_logits.chunk(world_size, dim=-1)
    shortlist_cols = ((top_k * 4 + 63) // 64) * 64 if world_size > 1 else 0

    def make_draft(rank, gather):
        draft = object.__new__(PreparedDraft)
        draft.shortlist_output = True
        draft.top_k, draft.world_size = top_k, world_size
        draft.block_size, draft.vocabulary_size = 8, vocab_size
        draft.logit_slice = (1, 1 + positions)
        draft.logit_pre_sliced = True
        draft.selector_pre_sliced = True
        draft.multiplier, draft.softcap = multiplier, softcap
        draft.vocab_offset = torch.tensor(rank * local_vocab, dtype=torch.int32, device="cuda")
        draft.shortlist_cols = shortlist_cols
        draft.shortlist_gather = gather
        return draft

    if world_size == 1:
        draft = make_draft(0, None)
        actual_u, actual_i = draft._shortlist_from_local_logits(shards[0].contiguous())
    else:
        packets = []
        for rank in range(world_size):
            captured = []

            def capture_gather(pkt, cap=captured):
                cap.append(pkt.clone())
                return pkt.repeat(1, world_size)

            make_draft(rank, capture_gather)._shortlist_from_local_logits(shards[rank].contiguous())
            packets.append(captured[0])
        gathered = torch.cat(packets, dim=-1)
        actual_u, actual_i = make_draft(0, lambda _pkt: gathered)._shortlist_from_local_logits(shards[0].contiguous())

    ref_u, ref_i = _reference_shortlist(
        full_logits, torch.tensor(0, dtype=torch.int32, device="cuda"),
        top_k=top_k, vocabulary_size=vocab_size, world_size=1,
        multiplier=multiplier, softcap=softcap,
    )
    _assert_shortlist_equivalent(
        actual_u.reshape(rows, top_k), actual_i.reshape(rows, top_k), ref_u, ref_i,
    )


@torch.no_grad()
def test_shortlist_topk_triton_mutation_metadata():
    """Triton wrapper mutation analysis sees exact output buffers on all 5 shortlist top-k kernels."""
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors, kernel_side_table
    from hyperflare_recipes.components.shortlist_topk import (
        _topk_merge_gathered,
        _topk_stage1_single_tile,
        _topk_stage1_stream,
        _topk_stage2,
        _topk_stage2_pack,
    )

    torch.cuda.set_device(0)
    rows, vocab, k = 8, 4096, 16
    logits = torch.empty((rows, vocab), dtype=torch.bfloat16, device="cuda")
    voff = torch.zeros((), dtype=torch.int32, device="cuda")
    keys = torch.empty((rows, 2 * k), dtype=torch.int64, device="cuda")
    out_u = torch.empty((rows, k), dtype=torch.float32, device="cuda")
    out_i = torch.empty((rows, k), dtype=torch.int64, device="cuda")
    pkt = torch.empty((rows, 32), dtype=torch.int32, device="cuda")
    gathered = torch.empty((rows, 64), dtype=torch.int32, device="cuda")

    def mutated(kernel, args):
        arguments = dict(zip(kernel.arg_names, args))
        constants = {name: val for name, val in arguments.items() if not isinstance(val, torch.Tensor)}
        tensors = {name: val for name, val in arguments.items() if isinstance(val, torch.Tensor)}
        return set(get_mutated_tensors(
            kernel_side_table.add_kernel(kernel),
            kernel_side_table.add_constant_args(constants),
            tensors,
            {},
        ))

    assert mutated(_topk_stage1_single_tile, (logits, voff, keys, vocab, vocab, vocab, k, 2048, 2, False)) == {"OutKeys"}
    assert mutated(_topk_stage1_stream, (logits, voff, keys, vocab, vocab, vocab, k, 16, 1024, 4, 1, False)) == {"OutKeys"}
    assert mutated(_topk_stage2, (keys, voff, out_u, out_i, 2 * k, 32, k, vocab, 1.0, 1.0, False, False)) == {"OutUnary", "OutIds"}
    assert mutated(_topk_stage2_pack, (keys, voff, pkt, 2 * k, 32, k, vocab, 32, 1.0, 1.0, False, False)) == {"OutPacket"}
    assert mutated(_topk_merge_gathered, (gathered, out_u, out_i, 64, 2, 32, k, 32)) == {"OutUnary", "OutIds"}


class _TopKForward:
    def __init__(self, draft, local_logits, out_u, out_i):
        self.draft = draft
        self.local_logits = local_logits
        self.out_u = out_u
        self.out_i = out_i

    def __call__(self):
        u, i = self.draft._shortlist_from_local_logits(self.local_logits)
        self.out_u.copy_(u)
        self.out_i.copy_(i)


def _run_topk_forward(module):
    module()


class _FixedGather:
    def __init__(self, gathered):
        self.gathered = gathered

    def __call__(self, packet):
        return self.gathered


@pytest.mark.parametrize("batch,local_vocab", [(1, 124160), (32, 124160)])
@torch.no_grad()
def test_shortlist_topk_tp_aot_guards_and_cuda_graph_zero_alloc(batch, local_vocab):
    """Single-tile and streaming shortlist top-k share TP AOT guards and replay with zero GPU allocations."""
    from torch._dynamo.aot_compile_types import GraphModuleSerializableCallable
    from hyperflare_recipes.components.dflash2 import PreparedDraft
    from ignition.preparation.compilation import compile_forward

    torch.cuda.set_device(0)
    torch.manual_seed(7700 + batch)
    positions, top_k, world = 5, 16, 2
    rows = batch * positions
    vocab = local_vocab * world
    shortlist_cols = ((top_k * 4 + 63) // 64) * 64
    full_logits = torch.randn((rows, vocab), dtype=torch.bfloat16, device="cuda")
    shards = [s.contiguous() for s in full_logits.chunk(world, dim=-1)]

    def make_draft(rank, gather):
        draft = object.__new__(PreparedDraft)
        draft.shortlist_output = True
        draft.top_k, draft.world_size = top_k, world
        draft.block_size, draft.vocabulary_size = 8, vocab
        draft.logit_slice = (1, 1 + positions)
        draft.logit_pre_sliced = True
        draft.selector_pre_sliced = True
        draft.multiplier, draft.softcap = 1.0, None
        draft.vocab_offset = torch.tensor(rank * local_vocab, dtype=torch.int32, device="cuda")
        draft.shortlist_cols = shortlist_cols
        draft.shortlist_gather = gather
        return draft

    packets = []
    for rank in range(world):
        cap = []
        make_draft(rank, lambda pkt, c=cap: (c.append(pkt.clone()), pkt.repeat(1, world))[1])._shortlist_from_local_logits(shards[rank])
        packets.append(cap[0])
    gathered = torch.cat(packets, dim=-1)

    def build(rank):
        out_u = torch.empty((batch, positions, top_k), dtype=torch.float32, device="cuda")
        out_i = torch.empty((batch, positions, top_k), dtype=torch.int64, device="cuda")
        return _TopKForward(make_draft(rank, _FixedGather(gathered)), shards[rank], out_u, out_i), (out_u, out_i)

    f0, (u0, i0) = build(0)
    f1, (u1, i1) = build(1)
    aot = torch.compile(
        _run_topk_forward,
        backend=lambda graph, inputs: GraphModuleSerializableCallable(graph),
        fullgraph=True,
        dynamic=False,
    ).aot_compile(((f0,), {}))
    assert aot.guard_check(f0)
    assert aot.guard_check(f1)
    aot(f0)
    aot(f1)
    assert torch.equal(u0, u1) and torch.equal(i0, i1)

    # Also test single-rank compiled CUDA graph capture with alloc_delta == 0 and 2x replay determinism.
    single = make_draft(0, None)
    single.world_size = 1
    single.vocabulary_size = local_vocab
    single.shortlist_cols = 0
    g_u = torch.empty((batch, positions, top_k), dtype=torch.float32, device="cuda")
    g_i = torch.empty((batch, positions, top_k), dtype=torch.int64, device="cuda")

    def run_single():
        u, i = single._shortlist_from_local_logits(shards[0])
        g_u.copy_(u)
        g_i.copy_(i)

    compiled = compile_forward(run_single)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    g_u.zero_()
    g_i.zero_()
    alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before
    first_u, first_i = g_u.clone(), g_i.clone()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_u, first_u) and torch.equal(g_i, first_i)
