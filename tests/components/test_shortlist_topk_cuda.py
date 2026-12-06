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
    valid_col = (torch.arange(local_vocab, device=local_logits.device, dtype=torch.int32) + vocab_offset) < vocabulary_size if padded else None
    if multiplier > 0 and (softcap is None or softcap > 0):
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
    return unary, (local_pos.to(torch.int32) + vocab_offset).long()


def _assert_shortlist_equivalent(actual_u, actual_i, ref_u, ref_i):
    assert actual_u.shape == ref_u.shape and actual_i.shape == ref_i.shape
    for r in range(actual_u.shape[0]):
        assert actual_i[r].unique().numel() == actual_u.shape[1]
        au_nan, ru_nan = torch.isnan(actual_u[r]), torch.isnan(ref_u[r])
        assert au_nan.sum().item() == ru_nan.sum().item()
        torch.testing.assert_close(
            actual_u[r][~au_nan].sort(descending=True).values,
            ref_u[r][~ru_nan].sort(descending=True).values,
            atol=1e-6, rtol=1e-6,
        )


def _make_draft(rank, gather, *, local_vocab, vocab_size, world_size, top_k, positions, multiplier=1.0, softcap=None, shortlist_cols=0):
    from hyperflare_recipes.components.dflash2 import PreparedDraft

    draft = object.__new__(PreparedDraft)
    draft.shortlist_output = draft.logit_pre_sliced = draft.selector_pre_sliced = True
    draft.top_k, draft.world_size, draft.block_size, draft.vocabulary_size = top_k, world_size, 8, vocab_size
    draft.logit_slice = (1, 1 + positions)
    draft.multiplier, draft.softcap = multiplier, softcap
    draft.vocab_offset = torch.tensor(rank * local_vocab, dtype=torch.int32, device="cuda")
    draft.shortlist_cols, draft.shortlist_gather = shortlist_cols, gather
    return draft


def _gather_packets(shards, **draft_kw):
    world = draft_kw["world_size"]
    packets = []
    for rank in range(world):
        cap = []
        _make_draft(rank, lambda pkt, c=cap: (c.append(pkt.clone()), pkt.repeat(1, world))[1], **draft_kw)._shortlist_from_local_logits(shards[rank].contiguous())
        packets.append(cap[0])
    return torch.cat(packets, dim=-1)


@pytest.mark.parametrize(
    "rows,local_vocab,vocab_size,top_k",
    [
        (5, 248320, 248320, 16), (7, 248320, 248320, 16), (28, 248320, 248320, 16),
        (40, 248320, 248320, 16), (56, 248320, 248320, 16), (160, 248320, 248320, 16), (224, 248320, 248320, 16),
        (7, 124160, 124160, 16), (160, 124160, 124160, 16), (7, 62080, 62080, 16),
        (5, 4100, 4100, 16),     # Final chunk has only 4 valid elements (< top_k).
        (5, 4100, 4093, 16),     # Padded vocabulary tail.
        (4, 257, 257, 1), (4, 257, 257, 12),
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
    actual_u, actual_i = shortlist_topk(logits, voff, top_k=top_k, vocabulary_size=vocab_size, multiplier=1.0, softcap=None, padded=padded)
    ref_u, ref_i = _reference_shortlist(logits, voff, top_k=top_k, vocabulary_size=vocab_size, world_size=1, multiplier=1.0, softcap=None)
    _assert_shortlist_equivalent(actual_u, actual_i, ref_u, ref_i)
    if padded:
        assert (actual_i[actual_u > -torch.inf] < vocab_size).all()


@pytest.mark.parametrize("rows,local_vocab,top_k", [(6, 4100, 16), (64, 32768, 16), (32, 32768, 12)])
@torch.no_grad()
def test_shortlist_topk_edge_values_ties_signed_zero_inf_nan_and_adversarial(rows, local_vocab, top_k):
    """Verify ties, signed zero, negative values, +-inf, +-NaN (incl. col 0), padded NaN, and ascending rows."""
    from hyperflare_recipes.components.shortlist_topk import shortlist_topk

    torch.cuda.set_device(0)
    vocab_size = local_vocab - 7
    voff = torch.tensor(0, dtype=torch.int32, device="cuda")
    logits = torch.full((rows, local_vocab), -5.0, dtype=torch.bfloat16, device="cuda")

    logits[0].fill_(1.25)                                          # All-ties -> ascending IDs 0..top_k-1.
    logits[1].zero_()
    logits[1, 0::2] = -0.0                                         # Mixed +-0.0 -> -0.0 == +0.0, ascending IDs.
    logits[2].copy_(torch.linspace(-10.0, 10.0, local_vocab, dtype=torch.float32, device="cuda").bfloat16())  # Ascending.
    logits[3].fill_(-100.0)
    logits[3, 0] = torch.tensor(0x7FC0, dtype=torch.uint16, device="cuda").view(torch.bfloat16)     # +NaN at col 0 (0xFFFFFFFF key).
    logits[3, 17], logits[3, 1025] = float("-inf"), float("inf")
    logits[3, 3073] = torch.tensor(0xFFC0, dtype=torch.uint16, device="cuda").view(torch.bfloat16)  # -NaN.
    logits[4].fill_(-2.0)
    logits[4, vocab_size:], logits[4, 50] = float("nan"), 3.0      # Padded tail NaN masked to -inf.
    logits[5].fill_(float("-inf"))                                 # All -inf.

    actual_u, actual_i = shortlist_topk(logits, voff, top_k=top_k, vocabulary_size=vocab_size, multiplier=1.0, softcap=None, padded=True)
    ref_u, ref_i = _reference_shortlist(logits, voff, top_k=top_k, vocabulary_size=vocab_size, world_size=1, multiplier=1.0, softcap=None)
    _assert_shortlist_equivalent(actual_u, actual_i, ref_u, ref_i)

    expected_ties = torch.arange(top_k, dtype=torch.int64, device="cuda")
    assert torch.equal(actual_i[0], expected_ties) and torch.equal(actual_i[1], expected_ties)
    assert torch.equal(actual_u[1], torch.zeros(top_k, dtype=torch.float32, device="cuda"))
    assert torch.isnan(actual_u[3, 0]) and torch.isnan(actual_u[3, 1]) and actual_i[3, :2].tolist() == [0, 3073]
    assert torch.isinf(actual_u[3, 2]) and actual_u[3, 2] > 0 and actual_i[3, 2].item() == 1025
    assert not torch.isnan(actual_u[4]).any() and actual_i[4, 0].item() == 50 and actual_u[4, 0].item() == 3.0
    assert torch.equal(actual_i[5], expected_ties) and torch.isinf(actual_u[5]).all() and (actual_u[5] < 0).all()


@pytest.mark.parametrize("world_size,local_vocab,vocab_size,top_k", [
    (1, 4100, 4093, 16),
    (2, 2048, 4090, 16),
    (2, 64, 70, 16),          # Rank 1 has only 6 valid cols < top_k (padded slots stay -inf after softcap).
    (2, 2048, 4090, 20),      # words_per_rank > 2 * top_k (zero-padded packet).
    (4, 16384, 65500, 16),    # Streaming + TP4 merge.
])
@pytest.mark.parametrize("multiplier,softcap", [(1.0, None), (0.75, 30.0), (-0.5, None), (0.0, 30.0)])
@torch.no_grad()
def test_prepared_draft_shortlist_distributed_softcap_and_fallbacks(world_size, local_vocab, vocab_size, top_k, multiplier, softcap):
    """PreparedDraft._shortlist_from_local_logits matches full-vocab reference across TP1/2/4, softcap, and fallbacks."""
    torch.cuda.set_device(0)
    torch.manual_seed(5500 + world_size * 31 + top_k)
    batch, positions = (16, 5) if local_vocab >= 16384 else (2, 5)
    rows = batch * positions
    full_logits = torch.randn((rows, world_size * local_vocab), dtype=torch.bfloat16, device="cuda") * 5.0
    full_logits[0].fill_(0.5)  # Cross-rank exact tie.
    shards = full_logits.chunk(world_size, dim=-1)
    draft_kw = dict(
        local_vocab=local_vocab, vocab_size=vocab_size, world_size=world_size, top_k=top_k, positions=positions,
        multiplier=multiplier, softcap=softcap, shortlist_cols=((top_k * 4 + 63) // 64) * 64 if world_size > 1 else 0,
    )
    if world_size == 1:
        actual_u, actual_i = _make_draft(0, None, **draft_kw)._shortlist_from_local_logits(shards[0].contiguous())
    else:
        gathered = _gather_packets(shards, **draft_kw)
        actual_u, actual_i = _make_draft(0, lambda _pkt: gathered, **draft_kw)._shortlist_from_local_logits(shards[0].contiguous())
    ref_u, ref_i = _reference_shortlist(
        full_logits, torch.tensor(0, dtype=torch.int32, device="cuda"),
        top_k=top_k, vocabulary_size=vocab_size, world_size=1, multiplier=multiplier, softcap=softcap,
    )
    _assert_shortlist_equivalent(actual_u.reshape(rows, top_k), actual_i.reshape(rows, top_k), ref_u, ref_i)


@torch.no_grad()
def test_shortlist_topk_triton_mutation_metadata():
    """Triton wrapper mutation analysis sees exact output buffers across all shortlist top-k kernels and modes."""
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors, kernel_side_table
    from hyperflare_recipes.components.shortlist_topk import _topk_merge_gathered, _topk_stage1, _topk_stage2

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
        return set(get_mutated_tensors(
            kernel_side_table.add_kernel(kernel),
            kernel_side_table.add_constant_args({n: v for n, v in arguments.items() if not isinstance(v, torch.Tensor)}),
            {n: v for n, v in arguments.items() if isinstance(v, torch.Tensor)},
            {},
        ))

    assert mutated(_topk_stage1, (logits, voff, keys, vocab, vocab, vocab, k, 16, 2048, 1, 2, False)) == {"OutKeys"}
    assert mutated(_topk_stage1, (logits, voff, keys, vocab, vocab, vocab, k, 16, 512, 4, 2, False)) == {"OutKeys"}
    assert mutated(_topk_stage2, (keys, voff, out_u, out_i, 2 * k, 32, k, 16, vocab, 0, 1.0, 1.0, False, False, False)) == {"OutA", "OutB"}
    assert mutated(_topk_stage2, (keys, voff, pkt, pkt, 2 * k, 32, k, 16, vocab, 32, 1.0, 1.0, False, False, True)) == {"OutA"}
    assert mutated(_topk_merge_gathered, (gathered, out_u, out_i, 64, 2, 32, k, 16, 32)) == {"OutUnary", "OutIds"}


class _TopKForward:
    def __init__(self, draft, local_logits, out_u, out_i):
        self.draft, self.local_logits, self.out_u, self.out_i = draft, local_logits, out_u, out_i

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
    from ignition.preparation.compilation import compile_forward

    torch.cuda.set_device(0)
    torch.manual_seed(7700 + batch)
    positions, top_k, world = 5, 16, 2
    vocab = local_vocab * world
    shards = [s.contiguous() for s in torch.randn((batch * positions, vocab), dtype=torch.bfloat16, device="cuda").chunk(world, dim=-1)]
    draft_kw = dict(local_vocab=local_vocab, vocab_size=vocab, world_size=world, top_k=top_k, positions=positions, shortlist_cols=((top_k * 4 + 63) // 64) * 64)
    gathered = _gather_packets(shards, **draft_kw)

    def build(rank):
        out_u = torch.empty((batch, positions, top_k), dtype=torch.float32, device="cuda")
        out_i = torch.empty((batch, positions, top_k), dtype=torch.int64, device="cuda")
        return _TopKForward(_make_draft(rank, _FixedGather(gathered), **draft_kw), shards[rank], out_u, out_i), (out_u, out_i)

    f0, (u0, i0) = build(0)
    f1, (u1, i1) = build(1)
    aot = torch.compile(
        _run_topk_forward,
        backend=lambda graph, inputs: GraphModuleSerializableCallable(graph),
        fullgraph=True,
        dynamic=False,
    ).aot_compile(((f0,), {}))
    assert aot.guard_check(f0) and aot.guard_check(f1)
    aot(f0)
    aot(f1)
    assert torch.equal(u0, u1) and torch.equal(i0, i1)

    single = _make_draft(0, None, local_vocab=local_vocab, vocab_size=local_vocab, world_size=1, top_k=top_k, positions=positions)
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
    graph.reset()
