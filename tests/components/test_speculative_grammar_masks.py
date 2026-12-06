# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for per-position speculative grammar masks and target-distribution parity."""

from __future__ import annotations

import hashlib
import json
import os
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components import speculation as spec_mod
from hyperflare_recipes.components import speculative_grammar as spec_grammar_mod
from hyperflare_recipes.components.speculation import (
    FINISHED,
    RUNNING,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from hyperflare_recipes.components.speculative_grammar import (
    SPECULATIVE_GRAMMAR_COUNT_BUFFER,
    SPECULATIVE_GRAMMAR_MASK_BUFFER,
    SpeculativeGrammarBuffers,
    grammar_mask_words,
    supports_speculative_grammar_masks,
)
from ignition.components.completion import COMPLETION_FRAMES, CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState
from ignition.preparation import contract as contract_lib
from ignition.preparation import runtime_core_pb2 as default_proto
from .target_score_reference import UnfusedSpeculativeDistributions

_CUDA_TESTS_ENABLED = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()


def _make_request_state(*, capacity: int = 4, vocab_size: int = 64, device: str = "cpu") -> DeviceRequestState:
    state = DeviceRequestState.allocate(device, vocab_size=vocab_size, capacity=capacity)
    for slot in range(capacity):
        state.generation[slot] = slot + 1
        state.status[slot] = RUNNING
        state.max_new_tokens[slot] = 32
        state.consumed_tokens[slot] = 4
        state.generated_tokens[slot] = 1
        state.pending_token[slot] = 3
        state.parameters[slot] = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device)
        state.top_k[slot] = 0
        state.grammar_enabled[slot] = 0
        state.grammar_mask[slot].fill_(-1)
    return state


def _metadata(batch: int, *, live: int | None = None, device: str = "cpu"):
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    generations = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    live_rows = torch.tensor([batch if live is None else live], dtype=torch.int32, device=device)
    return slots, generations, live_rows


def _bitmask_row(allowed_ids: list[int] | set[int], vocab_size: int) -> torch.Tensor:
    words = grammar_mask_words(vocab_size)
    row = torch.zeros(words, dtype=torch.int32)
    for tok in allowed_ids:
        assert 0 <= tok < vocab_size
        word_idx = tok // 32
        bit = 1 << (tok % 32)
        val = int(row[word_idx].item()) | bit
        if val >= (1 << 31):
            val -= 1 << 32
        row[word_idx] = val
    return row


class _NoLogprobs:
    def __init__(self):
        self.calls = 0

    def prepare(self):
        pass

    def functional(self, *, session=None, dynamic_inputs=False):
        return self

    def __call__(self):
        self.calls += 1

    def run(self, logits, *, slots=None, generations=None, live_rows=None, sample_indices=None):
        self.calls += 1


def _fake_proto(*, with_spec_grammar: bool):
    ns = SimpleNamespace(
        REQUEST_ROW=default_proto.REQUEST_ROW,
        ACTIVE_ROW=default_proto.ACTIVE_ROW,
    )
    if with_spec_grammar:
        ns.SPECULATIVE_GRAMMAR_MASK = 44
        ns.SPECULATIVE_GRAMMAR_COUNT = 45
    return ns


def _exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if actual.is_floating_point():
        assert torch.equal(torch.isnan(actual), torch.isnan(expected))
        non_nan = ~torch.isnan(expected)
        assert torch.equal(actual.view(torch.int32)[non_nan], expected.view(torch.int32)[non_nan])
    else:
        assert torch.equal(actual, expected)


# ---------------------------------------------------------------------------
# 1. Buffer helpers, feature detection, and Gemma 4 bootstrap/contract wiring
# ---------------------------------------------------------------------------


def test_feature_detection_and_speculative_grammar_buffers(monkeypatch):
    def _both_bindings(kind):
        return {
            SPECULATIVE_GRAMMAR_MASK_BUFFER: {},
            SPECULATIVE_GRAMMAR_COUNT_BUFFER: {},
        }

    monkeypatch.setattr(spec_grammar_mod, "default_proto", _fake_proto(with_spec_grammar=False))
    monkeypatch.setattr(contract_lib, "text_inputs", _both_bindings)
    assert not supports_speculative_grammar_masks()

    # Enum-bearing proto WITHOUT upload bindings MUST return False.
    monkeypatch.setattr(spec_grammar_mod, "default_proto", _fake_proto(with_spec_grammar=True))
    monkeypatch.setattr(contract_lib, "text_inputs", lambda kind: {})
    assert not supports_speculative_grammar_masks()
    monkeypatch.setattr(contract_lib, "text_inputs", lambda kind: {SPECULATIVE_GRAMMAR_MASK_BUFFER: {}})
    assert not supports_speculative_grammar_masks()

    # Only when BOTH proto enums AND BOTH upload bindings exist does detection return True.
    monkeypatch.setattr(contract_lib, "text_inputs", _both_bindings)
    assert supports_speculative_grammar_masks()

    bufs = SpeculativeGrammarBuffers.allocate(capacity=4, positions=5, vocab_size=65, device="cpu")
    assert bufs.capacity == 4
    assert bufs.positions == 5
    assert bufs.mask.shape == (4, 5, 3)
    assert bufs.count.shape == (4,)
    assert bufs.mask.dtype == torch.int32
    assert bufs.count.dtype == torch.int32
    assert bool((bufs.mask == -1).all())
    assert bool((bufs.count == 0).all())
    assert bufs.input_names() == (SPECULATIVE_GRAMMAR_MASK_BUFFER, SPECULATIVE_GRAMMAR_COUNT_BUFFER)
    assert bufs.target_kwargs() == {"grammar_masks": bufs.mask, "grammar_mask_count": bufs.count}

    # Invalid / bool arguments are rejected.
    with pytest.raises(ValueError, match="positive integer"):
        SpeculativeGrammarBuffers.allocate(capacity=True, positions=4, vocab_size=32, device="cpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive Int32"):
        SpeculativeGrammarBuffers.allocate(capacity=2, positions=0, vocab_size=32, device="cpu")
    with pytest.raises(ValueError, match="positive integer"):
        grammar_mask_words(0)


def test_gemma4_bootstrap_invariance_and_contract_init_restore_precondition(monkeypatch):
    from hyperflare_recipes.recipes.gemma4 import bootstrap as gemma4_bootstrap
    from hyperflare_recipes.recipes.gemma4 import contract as gemma4_contract

    fake_weights = SimpleNamespace(
        config=SimpleNamespace(
            architecture="Gemma4ForConditionalGeneration",
            text={"hidden_size": 128},
            draft=SimpleNamespace(text={"hidden_size": 64}),
        )
    )
    fake_manifest = SimpleNamespace(shards=[SimpleNamespace(header_sha256="abc123")])
    fake_shard = SimpleNamespace(world_size=1)

    def _both_bindings(kind):
        return {
            SPECULATIVE_GRAMMAR_MASK_BUFFER: {},
            SPECULATIVE_GRAMMAR_COUNT_BUFFER: {},
        }

    # Pre-HF#794 proto: no buffers allocated, cache identity byte-identical to upstream main.
    with monkeypatch.context() as mp:
        mp.setattr(spec_grammar_mod, "default_proto", _fake_proto(with_spec_grammar=False))
        mp.setattr(contract_lib, "text_inputs", _both_bindings)
        none_bufs = gemma4_bootstrap._allocate_speculative_grammar(4, [(1, 4), (2, 3)], 64, "cpu", drafting=True)
    assert none_bufs is None
    baseline_payload = {
        "architecture": "Gemma4ForConditionalGeneration",
        "config": {"hidden_size": 128},
        "draft": {"hidden_size": 64},
        "headers": ["abc123"],
        "world_size": 1,
        "contract": "gemma4.graph-inputs.v1",
    }
    pre_payload = gemma4_bootstrap._build_identity_payload(
        fake_weights, fake_manifest, fake_shard, drafting=True, speculative_grammar=none_bufs
    )
    assert pre_payload == baseline_payload
    assert (
        hashlib.sha256(json.dumps(pre_payload, sort_keys=True).encode()).hexdigest()
        == hashlib.sha256(json.dumps(baseline_payload, sort_keys=True).encode()).hexdigest()
    )

    # Enum-bearing proto WITHOUT upload bindings: still no allocation, legacy cache identity preserved.
    with monkeypatch.context() as mp:
        mp.setattr(spec_grammar_mod, "default_proto", _fake_proto(with_spec_grammar=True))
        mp.setattr(contract_lib, "text_inputs", lambda kind: {})
        missing_bindings_bufs = gemma4_bootstrap._allocate_speculative_grammar(
            4, [(1, 4), (2, 3)], 64, "cpu", drafting=True
        )
    assert missing_bindings_bufs is None
    assert (
        gemma4_bootstrap._build_identity_payload(
            fake_weights, fake_manifest, fake_shard, drafting=True, speculative_grammar=missing_bindings_bufs
        )
        == baseline_payload
    )

    # Post-HF#794 proto + upload bindings: buffers allocated with max speculative width and distinct cache identity.
    with monkeypatch.context() as mp:
        mp.setattr(spec_grammar_mod, "default_proto", _fake_proto(with_spec_grammar=True))
        mp.setattr(contract_lib, "text_inputs", _both_bindings)
        post_bufs = gemma4_bootstrap._allocate_speculative_grammar(4, [(1, 4), (2, 3)], 64, "cpu", drafting=True)
        non_draft_bufs = gemma4_bootstrap._allocate_speculative_grammar(4, [(1, 4)], 64, "cpu", drafting=False)
    assert post_bufs is not None
    assert post_bufs.capacity == 4 and post_bufs.positions == 4 and post_bufs.mask.shape[2] == 2
    assert non_draft_bufs is None
    post_payload = gemma4_bootstrap._build_identity_payload(
        fake_weights, fake_manifest, fake_shard, drafting=True, speculative_grammar=post_bufs
    )
    assert post_payload["speculative_grammar_masks"] == 4
    assert post_payload != baseline_payload

    # Contract test: verifies BOTH init and restore bind GRAMMAR_ENABLED (HF#794 precondition),
    # and verifies speculative graph inputs match ignition's text_inputs regardless of wheel version.
    signatures = {
        "decode1": SimpleNamespace(
            kind="decode", token_capacity=1, inputs=("row_slot_ids", "sampling_grammar_mask"), speculation_enabled=False
        ),
        "init1": SimpleNamespace(
            kind="init", token_capacity=1, inputs=("admission_grammar_enabled",), speculation_enabled=False
        ),
        "restore1": SimpleNamespace(
            kind="restore", token_capacity=1, inputs=("admission_grammar_enabled",), speculation_enabled=False
        ),
        "speculative1x4": SimpleNamespace(
            kind="speculative",
            token_capacity=4,
            inputs=(
                "row_slot_ids",
                "sampling_grammar_mask",
                SPECULATIVE_GRAMMAR_MASK_BUFFER,
                SPECULATIVE_GRAMMAR_COUNT_BUFFER,
            ),
            speculation_enabled=True,
        ),
    }
    pool = SimpleNamespace(
        layout=SimpleNamespace(row_bytes=64, region=lambda name: SimpleNamespace(offset=0, nbytes=8)),
        pages={},
    )
    buffers = {"state_pool": torch.zeros((2, 64), dtype=torch.uint8)}

    # Test against whichever ignition wheel is currently installed.
    installed = gemma4_contract.prepare(signatures, buffers, pool, vocabulary=64, mtp=True)
    by_graph = {g["graph"]: {e["buffer"]: e for e in g["inputs"]} for g in installed["graphs"]}
    assert by_graph["init1"]["admission_grammar_enabled"]["source"] == default_proto.GRAMMAR_ENABLED
    assert by_graph["restore1"]["admission_grammar_enabled"]["source"] == default_proto.GRAMMAR_ENABLED
    installed_spec_inputs = contract_lib.text_inputs("speculative")
    assert (SPECULATIVE_GRAMMAR_MASK_BUFFER in by_graph["speculative1x4"]) == (
        SPECULATIVE_GRAMMAR_MASK_BUFFER in installed_spec_inputs
    )
    assert (SPECULATIVE_GRAMMAR_COUNT_BUFFER in by_graph["speculative1x4"]) == (
        SPECULATIVE_GRAMMAR_COUNT_BUFFER in installed_spec_inputs
    )

    # Also test against simulated post-HF#794 ignition text_inputs.
    orig_text_inputs = contract_lib.text_inputs

    def _post_hf794_text_inputs(kind: str):
        base = dict(orig_text_inputs(kind))
        if kind in ("speculative", "mixed"):
            base[SPECULATIVE_GRAMMAR_MASK_BUFFER] = contract_lib.binding(
                SPECULATIVE_GRAMMAR_MASK_BUFFER, 44, default_proto.REQUEST_ROW
            )
            base[SPECULATIVE_GRAMMAR_COUNT_BUFFER] = contract_lib.binding(
                SPECULATIVE_GRAMMAR_COUNT_BUFFER, 45, default_proto.REQUEST_ROW
            )
        return base

    monkeypatch.setattr(contract_lib, "text_inputs", _post_hf794_text_inputs)
    post_contract = gemma4_contract.prepare(signatures, buffers, pool, vocabulary=64, mtp=True)
    post_by_graph = {g["graph"]: {e["buffer"]: e for e in g["inputs"]} for g in post_contract["graphs"]}
    assert post_by_graph["speculative1x4"][SPECULATIVE_GRAMMAR_MASK_BUFFER]["source"] == 44
    assert post_by_graph["speculative1x4"][SPECULATIVE_GRAMMAR_COUNT_BUFFER]["source"] == 45
    assert SPECULATIVE_GRAMMAR_MASK_BUFFER not in post_by_graph["decode1"]
    assert SPECULATIVE_GRAMMAR_MASK_BUFFER not in post_by_graph["init1"]
    assert SPECULATIVE_GRAMMAR_MASK_BUFFER not in post_by_graph["restore1"]


# ---------------------------------------------------------------------------
# 2. PreparedSpeculativeDistributions 3D grammar masking, oracle parity, tracing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "width,offset,prefix_masks",
    [(2, 1, True), (4, 1, True), (6, 0, True), (8, 0, True), (3, 0, False)],
)
def test_unfused_target_score_reference_parity_matches_prepared_scores(width, offset, prefix_masks):
    """Mirror test_conditional_scores_cuda.py on CPU: oracle and PreparedSpeculativeDistributions stay bit-exact."""
    batch, vocab, capacity = 4, 256, 4
    generator = torch.Generator().manual_seed(932 + batch * 10 + width)
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=capacity)
    state.generation.fill_(7)
    state.status.fill_(RUNNING)
    state.histogram.copy_(torch.randint(0, 3, state.histogram.shape, generator=generator, dtype=torch.int32))
    state.parameters.copy_(
        torch.tensor(
            [
                [0.0, 0.95, 0.0, 0.8, -0.1, 0.3],
                [0.7, 0.9, 0.1, 1.3, 0.2, -0.05],
                [1.2, 1.0, 0.05, 1.0, -0.2, 0.1],
                [1.0, 0.8, 0.0, 1.1, 0.3, -0.1],
            ]
        )
    )
    state.top_k.copy_(torch.tensor([0, 17, 32, 100], dtype=torch.int32))
    state.grammar_enabled.copy_(torch.tensor([0, 1, 0, 1], dtype=torch.int32))
    state.grammar_mask.fill_(-1)
    slots = torch.tensor([3, 0, 2, 1], dtype=torch.int32)
    epochs = torch.tensor([7, 7, 99, 7], dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    candidates = torch.tensor([[7, 7, -1, 9, vocab, 3, 4, 5]] * batch, dtype=torch.int64)
    logits = torch.randn((batch, width, vocab), generator=generator, dtype=torch.float32)
    masks = state.grammar_mask[:, None].expand(-1, 8, -1).clone() if prefix_masks else None
    counts = torch.full((capacity,), 2, dtype=torch.int32) if prefix_masks else None
    options = dict(prefix_offset=offset, grammar_masks=masks, grammar_mask_count=counts)

    reference = UnfusedSpeculativeDistributions(logits, state, slots, epochs, live, candidates, **options)
    candidate = PreparedSpeculativeDistributions(logits, state, slots, epochs, live, candidates, **options)

    for phase in range(5):
        if phase == 1:
            live.fill_(batch - 1)
            if counts is not None:
                counts[0] = 0
                counts[1] = 9
                counts[3] = 2
        elif phase == 2:
            live.fill_(batch)
            logits[0, 0, 5] = float("nan")
            logits[0, 0, 6] = float("inf")
            logits[0, 0, 7] = -float("inf")
            logits[0, 0, 0] = 0.0
            logits[0, 0, 1] = -0.0
            if masks is not None:
                masks.zero_()
                masks[..., 0] = 1 << 4
                logits[:, :, 4] = 1.0
                logits[:, :, 5] = float("nan")
        elif phase == 3:
            live.fill_(batch)
            if counts is not None:
                # Exercise count <= 0 on grammar-enabled slots (slot 3 -> row 0, slot 1 -> row 3).
                counts[3] = 0
                counts[1] = -1
        elif phase == 4:
            live.fill_(-1)

        ref_safe, ref_params = reference.prepare_scores()
        cand_safe, cand_params = candidate.prepare_scores()
        _exact(cand_safe, ref_safe)
        _exact(cand_params, ref_params)
        for name in ("scores", "maximum", "valid", "packed_top_k", "packed_top_p"):
            _exact(getattr(candidate, name), getattr(reference, name))

        # Explicitly verify inactive 3D grammar rows mask to -inf in both oracle and candidate.
        if prefix_masks and phase == 1:
            # Row 0 maps to slot 3 (grammar_enabled=1, count=2): prefixes >= 2 must be -inf and invalid.
            for c_idx in range(width):
                if c_idx + offset >= 2:
                    assert bool(torch.isneginf(reference.scores[0, c_idx]).all())
                    assert bool(torch.isneginf(reference.maximum[0, c_idx]))
                    assert not bool(reference.valid[0, c_idx].item())
            # Row 3 maps to slot 1 (grammar_enabled=1, count=9 > 8): all positions masked to -inf.
            assert bool(torch.isneginf(reference.scores[3]).all())
            assert bool(torch.isneginf(reference.maximum[3]).all())
            assert not bool(reference.valid[3].any().item())
        if prefix_masks and phase == 3:
            # Row 0 (slot 3, grammar_enabled=1, count=0) and row 3 (slot 1, grammar_enabled=1, count=-1).
            for r_idx in (0, 3):
                assert bool(torch.isneginf(reference.scores[r_idx]).all())
                assert bool(torch.isneginf(reference.maximum[r_idx]).all())
                assert not bool(reference.valid[r_idx].any().item())


@pytest.mark.parametrize("tail_poison", [0, -1, 0x55555555])
def test_3d_grammar_mask_per_position_and_unread_tail_contract(tail_poison):
    vocab = 64
    batch, width, positions = 4, 4, 4
    state = _make_request_state(capacity=4, vocab_size=vocab)
    state.grammar_enabled[:] = torch.tensor([1, 1, 1, 0], dtype=torch.int32)

    bufs = SpeculativeGrammarBuffers.allocate(capacity=4, positions=positions, vocab_size=vocab, device="cpu")
    bufs.mask.fill_(tail_poison)
    bufs.mask[0, 0] = _bitmask_row([5, 10], vocab)
    bufs.mask[0, 1] = _bitmask_row([12], vocab)
    bufs.mask[0, 2] = _bitmask_row([33, 63], vocab)
    bufs.mask[3].fill_(0)
    bufs.count[:] = torch.tensor([3, -1, 5, 0], dtype=torch.int32)

    logits = torch.arange(batch * width * vocab, dtype=torch.float32).reshape(batch, width, vocab) / 100.0
    candidates = torch.tensor([[5, 12, 33], [1, 2, 3], [1, 2, 3], [1, 2, 3]], dtype=torch.int64)
    op = PreparedSpeculativeDistributions(
        logits,
        state,
        *_metadata(batch),
        candidates,
        **bufs.target_kwargs(),
    )
    op.prepare_scores()

    assert op.valid[0].tolist() == [True, True, True, False]
    assert op.valid[1].tolist() == [False, False, False, False]
    assert op.valid[2].tolist() == [False, False, False, False]
    assert op.valid[3].tolist() == [True, True, True, True]

    for pos, allowed in ((0, {5, 10}), (1, {12}), (2, {33, 63})):
        for tok in range(vocab):
            if tok in allowed:
                assert op.scores[0, pos, tok].item() == pytest.approx(logits[0, pos, tok].item())
            else:
                assert op.scores[0, pos, tok].item() == float("-inf")
    assert bool(torch.isneginf(op.scores[0, 3]).all())
    assert bool(torch.isneginf(op.scores[1]).all())
    assert bool(torch.isneginf(op.scores[2]).all())
    torch.testing.assert_close(op.scores[3], logits[3], rtol=0, atol=0)


def test_3d_grammar_mask_non_multiple_of_32_vocab_and_sign_bit_tokens():
    vocab = 65
    state = _make_request_state(capacity=2, vocab_size=vocab)
    state.grammar_enabled[:] = torch.tensor([1, 1], dtype=torch.int32)
    bufs = SpeculativeGrammarBuffers.allocate(capacity=2, positions=3, vocab_size=vocab, device="cpu")
    bufs.mask[0, 0] = _bitmask_row([0, 31], vocab)
    bufs.mask[0, 1] = _bitmask_row([32, 63], vocab)
    bufs.mask[0, 2] = _bitmask_row([64], vocab)
    bufs.mask[1, 0] = _bitmask_row([], vocab)
    bufs.count[:] = torch.tensor([3, 1], dtype=torch.int32)

    logits = torch.linspace(-1.0, 2.0, 2 * 3 * vocab).reshape(2, 3, vocab)
    candidates = torch.tensor([[31, 63], [0, 0]], dtype=torch.int64)
    op = PreparedSpeculativeDistributions(logits, state, *_metadata(2), candidates, **bufs.target_kwargs())
    op.prepare_scores()

    assert op.valid[0].tolist() == [True, True, True]
    assert op.valid[1].tolist() == [False, False, False]
    assert op.scores[0, 0, 31].item() == pytest.approx(logits[0, 0, 31].item())
    assert op.scores[0, 0, 30].item() == float("-inf")
    assert op.scores[0, 1, 63].item() == pytest.approx(logits[0, 1, 63].item())
    assert op.scores[0, 1, 62].item() == float("-inf")
    assert op.scores[0, 2, 64].item() == pytest.approx(logits[0, 2, 64].item())
    assert op.scores[0, 2, 0].item() == float("-inf")


def test_3d_grammar_mask_chunked_col_offset_and_prefix_offset_parity():
    vocab = 64
    batch, width = 2, 4
    state = _make_request_state(capacity=2, vocab_size=vocab)
    state.grammar_enabled[:] = torch.tensor([1, 1], dtype=torch.int32)
    bufs = SpeculativeGrammarBuffers.allocate(capacity=2, positions=6, vocab_size=vocab, device="cpu")
    for p_idx in range(6):
        bufs.mask[0, p_idx] = _bitmask_row([p_idx, p_idx + 10, 60 - p_idx], vocab)
        bufs.mask[1, p_idx] = _bitmask_row([2 * p_idx + 1], vocab)
    bufs.count[:] = torch.tensor([5, 3], dtype=torch.int32)

    logits = torch.randn((batch, width, vocab), generator=torch.Generator().manual_seed(7))
    candidates = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int64)
    limits = torch.tensor([4, 2], dtype=torch.int32)

    full = PreparedSpeculativeDistributions(
        logits,
        state,
        *_metadata(batch),
        candidates,
        prefix_offset=1,
        token_limits=limits,
        **bufs.target_kwargs(),
    )
    full.prepare_scores()

    chunked = PreparedSpeculativeDistributions(
        logits,
        state,
        *_metadata(batch),
        candidates,
        prefix_offset=1,
        token_limits=limits,
        chunk_width=2,
        **bufs.target_kwargs(),
    )
    for c0 in range(0, width, 2):
        sub_scratch = {
            "scores": torch.empty((batch, 2, vocab), dtype=torch.float32),
            "maximum": torch.empty((batch, 2), dtype=torch.float32),
            "valid": torch.empty((batch, 2), dtype=torch.bool),
            "packed_top_k": torch.empty((batch * 2,), dtype=torch.int32),
            "packed_top_p": torch.empty((batch * 2,), dtype=torch.float32),
        }
        chunked._prepare_scores(sub_scratch, logits[:, c0 : c0 + 2], col_offset=c0, total_width=width)
        torch.testing.assert_close(sub_scratch["scores"], full.scores[:, c0 : c0 + 2], rtol=0, atol=0)
        torch.testing.assert_close(sub_scratch["maximum"], full.maximum[:, c0 : c0 + 2], rtol=0, atol=0)
        assert torch.equal(sub_scratch["valid"], full.valid[:, c0 : c0 + 2])


def test_legacy_2d_grammar_fallback_invalidates_positions_past_zero():
    vocab = 64
    state = _make_request_state(capacity=2, vocab_size=vocab)
    state.grammar_enabled[:] = torch.tensor([1, 0], dtype=torch.int32)
    state.grammar_mask[0] = _bitmask_row([7, 8], vocab)

    logits = torch.randn((2, 3, vocab), generator=torch.Generator().manual_seed(11))
    candidates = torch.tensor([[7, 8], [1, 2]], dtype=torch.int64)
    op = PreparedSpeculativeDistributions(logits, state, *_metadata(2), candidates)
    op.prepare_scores()
    assert op.valid[0].tolist() == [True, False, False]
    assert op.valid[1].tolist() == [True, True, True]


def test_3d_grammar_scores_trace_under_fake_tensor_mode_and_dynamo_eager():
    vocab = 64
    state = _make_request_state(capacity=2, vocab_size=vocab)
    state.grammar_enabled[:] = torch.tensor([1, 0], dtype=torch.int32)
    bufs = SpeculativeGrammarBuffers.allocate(capacity=2, positions=4, vocab_size=vocab, device="cpu")
    bufs.mask[0, 0] = _bitmask_row([2, 3], vocab)
    bufs.mask[0, 1] = _bitmask_row([4, 5], vocab)
    bufs.mask[0, 2] = _bitmask_row([6, 7], vocab)
    bufs.count[:] = torch.tensor([3, 0], dtype=torch.int32)

    logits = torch.randn((2, 3, vocab), generator=torch.Generator().manual_seed(13))
    candidates = torch.tensor([[2, 4], [1, 2]], dtype=torch.int64)

    ref = PreparedSpeculativeDistributions(logits, state, *_metadata(2), candidates, **bufs.target_kwargs())
    ref.prepare_scores()

    op = PreparedSpeculativeDistributions(
        torch.zeros_like(logits),
        state,
        *_metadata(2),
        torch.full_like(candidates, -1),
        **bufs.target_kwargs(),
    ).functional()

    def run_scores(x, cand):
        scratch = {
            "scores": torch.empty((2, 3, vocab), dtype=torch.float32, device=x.device),
            "maximum": torch.empty((2, 3), dtype=torch.float32, device=x.device),
            "valid": torch.empty((2, 3), dtype=torch.bool, device=x.device),
            "packed_top_k": torch.empty((6,), dtype=torch.int32, device=x.device),
            "packed_top_p": torch.empty((6,), dtype=torch.float32, device=x.device),
        }
        op._prepare_scores(scratch, x, candidates=cand)
        return scratch["scores"], scratch["maximum"], scratch["valid"]

    compiled = torch.compile(run_scores, backend="aot_eager", fullgraph=True)
    scores, maximum, valid = compiled(logits, candidates)
    torch.testing.assert_close(scores, ref.scores, rtol=0, atol=0)
    torch.testing.assert_close(maximum, ref.maximum, rtol=0, atol=0)
    assert torch.equal(valid, ref.valid)

    with FakeTensorMode(allow_non_fake_inputs=True):
        fake_logits = torch.empty_like(logits)
        fake_cands = torch.empty_like(candidates)
        f_scores, f_max, f_valid = run_scores(fake_logits, fake_cands)
        assert f_scores.shape == (2, 3, vocab)
        assert f_max.shape == (2, 3)
        assert f_valid.shape == (2, 3)


# ---------------------------------------------------------------------------
# 3. Component-level JSON schema pipeline (Distributions -> StochasticVerification -> Commit)
# ---------------------------------------------------------------------------

_JSON_VOCAB = [
    "{",        # 0
    '"ok"',     # 1
    ":",        # 2
    "true",     # 3
    "false",    # 4
    ",",        # 5
    '"n"',      # 6
    "0",        # 7
    "1",        # 8
    "2",        # 9
    "}",        # 10
    "<eos>",    # 11
    "BAD_A",    # 12 (never legal under schema)
    "BAD_B",    # 13 (never legal under schema)
]
_JSON_VOCAB_SIZE = 32
_JSON_EOS = 11

# Deterministic DFA for {"ok":(true|false),"n":(0|1|2)}<eos>:
_JSON_DFA: dict[int, tuple[list[int], dict[int, int]]] = {
    0: ([0], {0: 1}),
    1: ([1], {1: 2}),
    2: ([2], {2: 3}),
    3: ([3, 4], {3: 4, 4: 4}),
    4: ([5], {5: 5}),
    5: ([6], {6: 6}),
    6: ([2], {2: 7}),
    7: ([7, 8, 9], {7: 8, 8: 8, 9: 8}),
    8: ([10], {10: 9}),
    9: ([11], {11: 10}),
    10: ([], {}),
}


class _JsonGrammarTracker:
    def __init__(self, state_id: int = 0):
        self.state_id = state_id

    def allowed(self, state_id: int | None = None) -> list[int]:
        sid = self.state_id if state_id is None else state_id
        return list(_JSON_DFA[sid][0])

    def advance(self, token_id: int) -> None:
        _, trans = _JSON_DFA[self.state_id]
        assert token_id in trans, f"Illegal token {token_id} in grammar state {self.state_id}"
        self.state_id = trans[token_id]

    def build_forced_prefix_masks(self, max_positions: int, vocab_size: int) -> tuple[torch.Tensor, int]:
        masks = torch.zeros((max_positions, grammar_mask_words(vocab_size)), dtype=torch.int32)
        sid = self.state_id
        count = 0
        while count < max_positions:
            allowed, trans = _JSON_DFA[sid]
            if not allowed:
                break
            masks[count] = _bitmask_row(allowed, vocab_size)
            count += 1
            if len(allowed) != 1:
                break
            sid = trans[allowed[0]]
        return masks, count

    def build_draft_ahead_masks(
        self,
        draft_tokens: list[int],
        max_positions: int,
        vocab_size: int,
    ) -> tuple[torch.Tensor, int]:
        masks = torch.zeros((max_positions, grammar_mask_words(vocab_size)), dtype=torch.int32)
        sid = self.state_id
        count = 0
        while count < max_positions:
            allowed, trans = _JSON_DFA[sid]
            if not allowed:
                break
            masks[count] = _bitmask_row(allowed, vocab_size)
            count += 1
            if count >= max_positions:
                break
            if count - 1 < len(draft_tokens) and draft_tokens[count - 1] in trans:
                sid = trans[draft_tokens[count - 1]]
            elif len(allowed) == 1:
                sid = trans[allowed[0]]
            else:
                break
        return masks, count


def _target_logits_for_prefix(history: list[int], vocab_size: int) -> torch.Tensor:
    step = len(history)
    gen = torch.Generator().manual_seed(1000 + step * 37 + sum((i + 1) * t for i, t in enumerate(history)))
    logits = torch.randn(vocab_size, generator=gen)
    logits[12] = 9.5
    logits[13] = 8.5
    return logits


def _cpu_target_probs_from_scores(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    probs = torch.zeros_like(scores)
    for b in range(scores.shape[0]):
        for w in range(scores.shape[1]):
            if valid[b, w]:
                probs[b, w] = torch.softmax(scores[b, w], dim=-1)
            else:
                probs[b, w, 0] = 1.0
    return probs


def _make_cpu_verify_chain(*, greedy: bool, rng: torch.Generator):
    """Exact CPU reference drop-in for FlashInfer's CUDA-only verify_chain."""

    def _chain(draft_probs, ids, target_probs, independent_accepted, emitted_drafts, *, seed, offset):
        batch, width, _ = target_probs.shape
        out_tokens = torch.full((batch, width), -1, dtype=torch.int64, device=target_probs.device)
        for b in range(batch):
            accepted = 0
            for k in range(width - 1):
                tok = int(ids[b, k].item())
                if greedy:
                    best = int(target_probs[b, k].argmax().item())
                    if tok == best:
                        out_tokens[b, k] = tok
                        accepted += 1
                    else:
                        out_tokens[b, k] = best
                        break
                else:
                    p_t = float(target_probs[b, k, tok].item())
                    q_t = float(draft_probs[b, k, tok].item())
                    accept_prob = 1.0 if q_t <= 0.0 and p_t > 0.0 else (0.0 if q_t <= 0.0 else min(1.0, p_t / q_t))
                    if float(torch.rand((), generator=rng).item()) < accept_prob:
                        out_tokens[b, k] = tok
                        accepted += 1
                    else:
                        residual = (target_probs[b, k] - draft_probs[b, k]).clamp_min(0.0)
                        residual = residual / residual.sum()
                        out_tokens[b, k] = int(torch.multinomial(residual, 1, generator=rng).item())
                        break
            else:
                if greedy:
                    out_tokens[b, width - 1] = int(target_probs[b, width - 1].argmax().item())
                else:
                    out_tokens[b, width - 1] = int(torch.multinomial(target_probs[b, width - 1], 1, generator=rng).item())
            emitted_drafts[b] = accepted
            independent_accepted[b] = accepted
        return out_tokens, independent_accepted, emitted_drafts

    return _chain


def _run_width1_constrained_greedy(vocab_size: int) -> list[int]:
    tracker = _JsonGrammarTracker()
    emitted: list[int] = []
    state = _make_request_state(capacity=1, vocab_size=vocab_size)
    state.grammar_enabled[0] = 1
    state.parameters[0, 0] = 0.05
    bufs = SpeculativeGrammarBuffers.allocate(capacity=1, positions=1, vocab_size=vocab_size, device="cpu")
    while tracker.allowed():
        masks, count = tracker.build_forced_prefix_masks(1, vocab_size)
        bufs.mask[0].copy_(masks)
        bufs.count[0] = count
        logits = _target_logits_for_prefix(emitted, vocab_size).view(1, 1, vocab_size)
        op = PreparedSpeculativeDistributions(
            logits,
            state,
            *_metadata(1),
            torch.zeros((1, 0), dtype=torch.int64),
            **bufs.target_kwargs(),
        )
        op.prepare_scores()
        assert bool(op.valid[0, 0])
        tok = int(op.scores[0, 0].argmax().item())
        emitted.append(tok)
        tracker.advance(tok)
        if tok == _JSON_EOS:
            break
    return emitted


@pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize("mode", ["forced_prefix", "draft_ahead", "adversarial_drafts"])
def test_component_json_schema_pipeline_via_stochastic_verification(monkeypatch, width, mode):
    """Exercise PreparedSpeculativeDistributions -> PreparedStochasticVerification -> PreparedSpeculativeCommit."""
    expected_tokens = _run_width1_constrained_greedy(_JSON_VOCAB_SIZE)
    expected_json = "".join(_JSON_VOCAB[t] for t in expected_tokens[:-1])
    parsed = json.loads(expected_json)
    assert isinstance(parsed["ok"], bool) and isinstance(parsed["n"], int)

    rng = torch.Generator().manual_seed(42 + width)
    monkeypatch.setattr(
        spec_mod,
        "verify_chain",
        _make_cpu_verify_chain(greedy=(mode != "adversarial_drafts"), rng=rng),
    )

    tracker = _JsonGrammarTracker()
    emitted: list[int] = []
    state = _make_request_state(capacity=1, vocab_size=_JSON_VOCAB_SIZE)
    state.grammar_enabled[0] = 1
    state.eos_count[0] = 1
    state.eos_token_ids[0, 0] = _JSON_EOS
    state.parameters[0, 0] = 0.05
    spec_rng = SpeculativeRngState.allocate("cpu", capacity=1)
    bufs = SpeculativeGrammarBuffers.allocate(capacity=1, positions=width, vocab_size=_JSON_VOCAB_SIZE, device="cpu")
    completion = CompletionOutputs.allocate((COMPLETION_FRAMES, 1, VECTOR_TOKENS_FIELD + width), device="cpu")
    frame = torch.tensor([0], dtype=torch.int32)
    sequence = torch.tensor([1], dtype=torch.int64)

    pending_next_drafts: list[int] = []
    rounds = 0
    while tracker.allowed() and rounds < 32:
        rounds += 1
        if mode == "forced_prefix":
            masks, count = tracker.build_forced_prefix_masks(width, _JSON_VOCAB_SIZE)
        else:
            masks, count = tracker.build_draft_ahead_masks(pending_next_drafts, width, _JSON_VOCAB_SIZE)
        assert count >= 1
        bufs.mask[0].fill_(0x55555555)
        bufs.mask[0, :count].copy_(masks[:count])
        bufs.count[0] = count

        round_limit = min(width, count)
        if mode == "draft_ahead" and pending_next_drafts:
            round_drafts = pending_next_drafts[: round_limit - 1]
        elif mode == "adversarial_drafts":
            round_drafts = [12 if (k % 2 == 0) else 13 for k in range(round_limit - 1)]
        else:
            round_drafts = []
            sim_hist = list(emitted)
            for k in range(round_limit - 1):
                l_k = _target_logits_for_prefix(sim_hist, _JSON_VOCAB_SIZE)
                allowed_k = [t for t in range(_JSON_VOCAB_SIZE) if (int(masks[k, t // 32].item()) >> (t % 32)) & 1]
                best_k = max(allowed_k, key=lambda t: float(l_k[t].item()))
                round_drafts.append(best_k)
                sim_hist.append(best_k)

        padded_drafts = round_drafts + [0] * (width - 1 - len(round_drafts))
        candidates = torch.tensor([padded_drafts], dtype=torch.int64)
        logits_rows = []
        sim_hist = list(emitted)
        for pos in range(width):
            logits_rows.append(_target_logits_for_prefix(sim_hist, _JSON_VOCAB_SIZE))
            if pos < len(round_drafts):
                sim_hist.append(round_drafts[pos])
        logits = torch.stack(logits_rows, dim=0).unsqueeze(0)
        token_limits = torch.tensor([round_limit], dtype=torch.int32)

        # Stage 1: real PreparedSpeculativeDistributions._prepare_scores with 3D grammar masks.
        dist = PreparedSpeculativeDistributions(
            logits,
            state,
            *_metadata(1),
            candidates,
            token_limits=token_limits,
            **bufs.target_kwargs(),
        )
        dist.prepare_scores()
        assert dist.valid[0, :round_limit].all()
        assert not dist.valid[0, round_limit:].any()

        target_probs = _cpu_target_probs_from_scores(dist.scores, dist.valid)
        draft_probs = torch.full((1, width - 1, _JSON_VOCAB_SIZE), 1.0 / _JSON_VOCAB_SIZE, dtype=torch.float32)
        draft_valid = torch.zeros((1, width - 1), dtype=torch.bool)
        for k, d_tok in enumerate(round_drafts):
            draft_probs[0, k].fill_(1e-6)
            draft_probs[0, k, d_tok] = 1.0 - (_JSON_VOCAB_SIZE - 1) * 1e-6
            draft_valid[0, k] = True

        # Stage 2: real PreparedStochasticVerification (with CPU verify_chain drop-in).
        verifier = PreparedStochasticVerification(
            draft_probs,
            candidates,
            target_probs,
            state,
            *_metadata(1),
            rng=spec_rng,
            draft_valid=draft_valid,
            target_valid=dist.valid,
            token_limits=token_limits,
            grammar_mask_count=bufs.count,
        )
        verifier._prepared = True
        for mask_op in verifier.probability_masks:
            mask_op.prepared = True

            def _apply_mask(source, destination, valid_in, limits_in, dummy, *, offset=mask_op.limit_offset):
                cols = torch.arange(source.shape[1])[None, :]
                keep = valid_in[:, None] & (cols < limits_in[:, None] - offset)
                destination.copy_(torch.where(keep[:, :, None], source, dummy))

            monkeypatch.setattr(mask_op, "run_disjoint", _apply_mask)

        verifier.functional()
        v_scratch = {name: torch.empty(shape, dtype=dtype) for name, (shape, dtype) in verifier.layout.items()}
        acceptance = verifier.run(
            v_scratch,
            draft_probs,
            target_probs,
            dist.valid,
            drafts=candidates,
            draft_valid=draft_valid,
            disjoint=True,
        )
        assert bool(acceptance.valid[0].item())
        if mode == "adversarial_drafts" and len(round_drafts) > 0:
            # Illegal draft has target_prob == 0 -> verifier MUST reject at k=0 (survival[0] == 0).
            assert int(acceptance.accepted_drafts[0].item()) == 0
            assert float(acceptance.survival[0, 0].item()) == 0.0

        # Stage 3: real PreparedSpeculativeCommit.
        inputs = torch.tensor([[int(state.pending_token[0].item()), *padded_drafts]], dtype=torch.int64)
        commit = PreparedSpeculativeCommit(
            state,
            acceptance,
            inputs,
            *_metadata(1),
            completion,
            frame,
            sequence,
            logprobs=_NoLogprobs(),
            rng=spec_rng,
            token_limits=token_limits,
        )
        out = commit()
        emitted_cnt = int(out.emitted_count[0].item())
        assert emitted_cnt >= 1
        for tok in out.emitted_ids[0, :emitted_cnt].tolist():
            tracker.advance(tok)
            emitted.append(tok)

        if int(state.status[0].item()) != RUNNING:
            pending_next_drafts = []
            break
        if mode != "draft_ahead":
            pending_next_drafts = []
        else:
            sim_tracker = _JsonGrammarTracker(tracker.state_id)
            lookahead = []
            for _ in range(width - 1):
                allowed_next = sim_tracker.allowed()
                if not allowed_next:
                    break
                pick = allowed_next[0]
                lookahead.append(pick)
                sim_tracker.advance(pick)
            pending_next_drafts = lookahead

        frame.copy_(1 - frame)
        sequence.add_(1)

    assert emitted[-1] == _JSON_EOS
    decoded_json = "".join(_JSON_VOCAB[t] for t in emitted[:-1])
    decoded_obj = json.loads(decoded_json)
    assert isinstance(decoded_obj["ok"], bool) and isinstance(decoded_obj["n"], int)
    if mode in ("forced_prefix", "draft_ahead"):
        assert emitted == expected_tokens


def test_unconditional_token_limits_early_grammar_count_exact_enumeration_and_fail_closed(monkeypatch):
    """Exact-enumeration marginal check deriving weights directly from verifier-forwarded (dp, tp).

    Runs PreparedStochasticVerification (with CPU verify_chain and probability-mask stubs) and
    PreparedSpeculativeCommit across every nonzero-mass (d_0, accept/reject, residual_token)
    outcome. Captures the actual draft_probs and target_probs tensors passed to verify_chain,
    verifies row count-1 is forwarded unmodified and NaN tails [count, token_limits) become the
    exact dummy distribution, derives acceptance/residual weights from those captured tensors,
    commits both accepted and rejected branches, and asserts first-token TV <= 1e-6 (FP32 tolerance). Also
    verifies token_limits=None with grammar_mask_count, grammar_enabled=0 control, and fail-closed
    rejection of accepted non-EOS drafts past count.
    """
    vocab, width = 32, 2
    expected_dummy = (torch.arange(vocab) == 0).float()

    def _run_verifier(
        *,
        d0: int,
        count: int,
        p0: list[float],
        q0: list[float],
        eos_id: int | None,
        grammar_enabled: int,
        force_accept: bool,
        residual_token: int | None,
        use_token_limits: bool = True,
    ):
        state = _make_request_state(capacity=1, vocab_size=vocab)
        state.grammar_enabled[0] = grammar_enabled
        if eos_id is not None:
            state.eos_count[0] = 1
            state.eos_token_ids[0, 0] = eos_id
        bufs = SpeculativeGrammarBuffers.allocate(capacity=1, positions=width, vocab_size=vocab, device="cpu")
        bufs.count[0] = count

        target_probs = torch.zeros((1, width, vocab), dtype=torch.float32)
        for i, v in enumerate(p0):
            target_probs[0, 0, i] = v
        if grammar_enabled and count < width:
            target_probs[0, 1].fill_(float("nan"))
            target_valid = torch.tensor([[True, False]], dtype=torch.bool)
        else:
            target_probs[0, 1, 5] = 1.0
            target_valid = torch.tensor([[True, True]], dtype=torch.bool)

        draft_probs = torch.zeros((1, width - 1, vocab), dtype=torch.float32)
        for i, v in enumerate(q0):
            draft_probs[0, 0, i] = v
        draft_valid = torch.tensor([[True]], dtype=torch.bool)
        drafts = torch.tensor([[d0]], dtype=torch.int64)
        token_limits = torch.tensor([width], dtype=torch.int32) if use_token_limits else None
        spec_rng = SpeculativeRngState.allocate("cpu", capacity=1)
        captured: dict[str, torch.Tensor] = {}

        def _branch_chain(dp, ids, tp, indep, emitted, *, seed, offset):
            captured["dp"] = dp.clone()
            captured["tp"] = tp.clone()
            assert bool(torch.isfinite(tp).all()), "Unmasked NaN tail reached verify_chain"
            tok = int(ids[0, 0].item())
            out_toks = torch.full((1, width), -1, dtype=torch.int64)
            if force_accept:
                out_toks[0, 0] = tok
                out_toks[0, 1] = int(tp[0, 1].argmax().item())
                emitted[0] = 1
                indep[0] = 1
            else:
                assert residual_token is not None
                out_toks[0, 0] = residual_token
                emitted[0] = 0
                indep[0] = 0
            return out_toks, indep, emitted

        monkeypatch.setattr(spec_mod, "verify_chain", _branch_chain)
        verifier = PreparedStochasticVerification(
            draft_probs,
            drafts,
            target_probs,
            state,
            *_metadata(1),
            rng=spec_rng,
            draft_valid=draft_valid,
            target_valid=target_valid,
            token_limits=token_limits,
            grammar_mask_count=bufs.count,
        )
        verifier._prepared = True
        for mask_op in verifier.probability_masks:
            mask_op.prepared = True

            def _apply_mask(src, dst, v, lim, dum, *, offset=mask_op.limit_offset):
                if lim is None:
                    keep = v[:, None].expand(src.shape[0], src.shape[1])
                else:
                    cols = torch.arange(src.shape[1])[None, :]
                    keep = v[:, None] & (cols < lim[:, None] - offset)
                dst.copy_(torch.where(keep[:, :, None], src, dum))

            monkeypatch.setattr(mask_op, "run_disjoint", _apply_mask)

        verifier.functional()
        scratch = {name: torch.empty(shape, dtype=dtype) for name, (shape, dtype) in verifier.layout.items()}
        acc = verifier.run(
            scratch,
            draft_probs,
            target_probs,
            target_valid,
            drafts=drafts,
            draft_valid=draft_valid,
            disjoint=True,
        )
        return state, acc, token_limits, captured

    def _commit_first_token(state, acc, d0: int, token_limits, eos_id: int | None):
        comp = CompletionOutputs.allocate((COMPLETION_FRAMES, 1, VECTOR_TOKENS_FIELD + width), device="cpu")
        commit = PreparedSpeculativeCommit(
            state,
            acc,
            torch.tensor([[3, d0]], dtype=torch.int64),
            *_metadata(1),
            comp,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int64),
            logprobs=_NoLogprobs(),
            rng=SpeculativeRngState.allocate("cpu", capacity=1),
            token_limits=token_limits,
        )
        out = commit()
        assert int(out.emitted_count[0].item()) >= 1
        first_tok = int(out.emitted_ids[0, 0].item())
        if eos_id is not None and first_tok == eos_id:
            assert int(out.emitted_count[0].item()) == 1
            assert int(state.status[0].item()) == FINISHED
        return first_tok

    def _enumerate_marginal(*, p0: list[float], q0: list[float], eos_id: int | None, early_tokens: set[int]):
        marginal = [0.0] * len(p0)
        total_mass = 0.0
        for d0, q_d in enumerate(q0):
            if q_d <= 0.0:
                continue
            count = 1 if d0 in early_tokens else 2

            _, _, _, probe_cap = _run_verifier(
                d0=d0,
                count=count,
                p0=p0,
                q0=q0,
                eos_id=eos_id,
                grammar_enabled=1,
                force_accept=False,
                residual_token=0,
            )
            tp_row0 = probe_cap["tp"][0, 0]
            dp_row0 = probe_cap["dp"][0, 0]
            torch.testing.assert_close(tp_row0[: len(p0)], torch.tensor(p0), rtol=0, atol=0)
            torch.testing.assert_close(dp_row0[: len(q0)], torch.tensor(q0), rtol=0, atol=0)
            if count < width:
                assert torch.equal(probe_cap["tp"][0, 1], expected_dummy)
            else:
                assert int(probe_cap["tp"][0, 1].argmax().item()) == 5

            p_d = float(tp_row0[d0].item())
            q_cap = float(dp_row0[d0].item())
            accept_prob = min(1.0, p_d / q_cap)
            reject_prob = 1.0 - accept_prob

            if accept_prob > 0.0:
                state, acc, lim, cap = _run_verifier(
                    d0=d0,
                    count=count,
                    p0=p0,
                    q0=q0,
                    eos_id=eos_id,
                    grammar_enabled=1,
                    force_accept=True,
                    residual_token=None,
                )
                assert bool(acc.valid[0].item())
                assert torch.equal(cap["tp"][0, 0], tp_row0)
                assert torch.equal(cap["dp"][0, 0], dp_row0)
                first_tok = _commit_first_token(state, acc, d0, lim, eos_id)
                w = q_cap * accept_prob
                marginal[first_tok] += w
                total_mass += w

            if reject_prob > 0.0:
                res_tensor = (tp_row0 - dp_row0).clamp_min(0.0)
                res_sum = float(res_tensor.sum().item())
                assert res_sum > 0.0
                for y in range(len(p0)):
                    ry = float(res_tensor[y].item())
                    if ry <= 0.0:
                        continue
                    state, acc, lim, cap = _run_verifier(
                        d0=d0,
                        count=count,
                        p0=p0,
                        q0=q0,
                        eos_id=eos_id,
                        grammar_enabled=1,
                        force_accept=False,
                        residual_token=y,
                    )
                    assert bool(acc.valid[0].item())
                    assert int(acc.accepted_drafts[0].item()) == 0
                    assert torch.equal(cap["tp"][0, 0], tp_row0)
                    assert torch.equal(cap["dp"][0, 0], dp_row0)
                    first_tok = _commit_first_token(state, acc, d0, lim, eos_id)
                    assert first_tok == y
                    w = q_cap * reject_prob * (ry / res_sum)
                    marginal[first_tok] += w
                    total_mass += w

        assert total_mass == pytest.approx(1.0, abs=1e-6)
        tv = 0.5 * sum(abs(marginal[i] - p0[i]) for i in range(len(p0)))
        assert tv == pytest.approx(0.0, abs=1e-6)
        return marginal

    # 1. Forbidden-draft counterexample: M_0={0,1}, p_0=(0.5,0.5,0), q_0=(0.5,0,0.5).
    m1 = _enumerate_marginal(p0=[0.5, 0.5, 0.0], q0=[0.5, 0.0, 0.5], eos_id=None, early_tokens={2})
    assert m1 == pytest.approx([0.5, 0.5, 0.0], abs=1e-6)

    # 2. Legal-EOS counterexample: M_0={0,EOS}, p_0=(0.5,0.5), q_0=(0.8,0.2) across all 3 branches.
    m2 = _enumerate_marginal(p0=[0.5, 0.5], q0=[0.8, 0.2], eos_id=1, early_tokens={1})
    assert m2 == pytest.approx([0.5, 0.5], abs=1e-6)

    # 3. Grammar-disabled control: grammar_enabled=0 ignores count=0 and preserves bonus token 5.
    _, acc_off, _, cap_off = _run_verifier(
        d0=0,
        count=0,
        p0=[0.5, 0.5],
        q0=[0.5, 0.5],
        eos_id=1,
        grammar_enabled=0,
        force_accept=True,
        residual_token=None,
    )
    assert bool(acc_off.valid[0].item())
    assert int(cap_off["tp"][0, 1].argmax().item()) == 5
    assert int(acc_off.token_ids[0, 1].item()) == 5

    # 4. token_limits=None with grammar_mask_count: early count=1 masks NaN tail and rejects forbidden draft.
    _, acc_nolim, _, cap_nolim = _run_verifier(
        d0=2,
        count=1,
        p0=[0.5, 0.5, 0.0],
        q0=[0.5, 0.0, 0.5],
        eos_id=None,
        grammar_enabled=1,
        force_accept=False,
        residual_token=1,
        use_token_limits=False,
    )
    assert bool(acc_nolim.valid[0].item())
    assert torch.equal(cap_nolim["tp"][0, 1], expected_dummy)

    # 5. Fail-closed guard: count=1 < token_limits=2 on accepted non-EOS draft d_0=0 -> valid=False.
    _, acc_bad, _, _ = _run_verifier(
        d0=0,
        count=1,
        p0=[0.5, 0.5],
        q0=[0.5, 0.5],
        eos_id=1,
        grammar_enabled=1,
        force_accept=True,
        residual_token=None,
    )
    assert not bool(acc_bad.valid[0].item())
    assert int(acc_bad.proposed_count[0].item()) == 0


# ---------------------------------------------------------------------------
# 4. Survival telemetry masking and functional/disjoint verification contracts
# ---------------------------------------------------------------------------


def test_survival_telemetry_masks_columns_at_or_past_grammar_count(monkeypatch):
    """Columns >= grammar_mask_count must emit -1.0 survival (never dummy-target ratios) on grammar-enabled slots."""
    vocab, width, batch = 16, 4, 4
    state = _make_request_state(capacity=batch, vocab_size=vocab)
    # Row 0: grammar_enabled=1, count=2 < width=4; draft 0 accepted, draft 1 at count-1 rejected -> survival[0, 2] == -1.0.
    # Row 1: grammar_enabled=1, count=1 < width=4; legal EOS draft 0 at count-1 rejected -> survival[1, 1:] == -1.0.
    # Row 2: grammar_enabled=0, count=0; unconstrained -> all 3 survival columns populated.
    # Row 3: grammar_enabled=1, count=4 == width; full mask count -> all 3 survival columns populated.
    state.grammar_enabled[:] = torch.tensor([1, 1, 0, 1], dtype=torch.int32)
    state.eos_count[1] = 1
    state.eos_token_ids[1, 0] = 5
    count = torch.tensor([2, 1, 0, 4], dtype=torch.int32)
    spec_rng = SpeculativeRngState.allocate("cpu", capacity=batch)

    target_probs = torch.zeros((batch, width, vocab), dtype=torch.float32)
    # Row 0: col 0 matches draft 2 (ratio=1.0), col 1 has p(3)=0.5 vs q(3)=1.0 (ratio=0.5), cols 2..3 poisoned NaN.
    target_probs[0, 0, 2] = 1.0
    target_probs[0, 1, 3] = 0.5
    target_probs[0, 1, 4] = 0.5
    target_probs[0, 2:].fill_(float("nan"))
    # Row 1: col 0 has p(5)=0.4 (EOS) vs q(5)=1.0 (ratio=0.4), cols 1..3 poisoned NaN.
    target_probs[1, 0, 5] = 0.4
    target_probs[1, 0, 6] = 0.6
    target_probs[1, 1:].fill_(float("nan"))
    # Rows 2..3: all cols valid with p(1)=1.0.
    target_probs[2, :, 1] = 1.0
    target_probs[3, :, 1] = 1.0

    target_valid = torch.tensor(
        [
            [True, True, False, False],
            [True, False, False, False],
            [True, True, True, True],
            [True, True, True, True],
        ],
        dtype=torch.bool,
    )
    draft_probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    draft_probs[0, 0, 2] = 1.0
    draft_probs[0, 1, 3] = 1.0
    draft_probs[0, 2, 0] = 1.0  # Matches dummy e_0 on col 2: would leak ratio=1.0 if unmasked!
    draft_probs[1, 0, 5] = 1.0
    draft_probs[1, 1, 0] = 1.0
    draft_probs[1, 2, 0] = 1.0
    draft_probs[2, :, 1] = 1.0
    draft_probs[3, :, 1] = 1.0
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)
    drafts = torch.tensor([[2, 3, 0], [5, 0, 0], [1, 1, 1], [1, 1, 1]], dtype=torch.int64)
    limits = torch.tensor([4, 4, 4, 4], dtype=torch.int32)

    def _stub_verify_chain(dp, dids, tp, indep, emitted_drafts, *, seed, offset):
        out_tokens = torch.full((batch, width), -1, dtype=torch.int64)
        # Row 0: accept d0=2, reject d1=3 -> emit residual 4 (accepted=1 < count=2, emitted=2 > emitted_drafts=1).
        out_tokens[0, 0] = 2
        out_tokens[0, 1] = 4
        emitted_drafts[0] = 1
        # Row 1: reject d0=5 (EOS) -> emit residual 6 (accepted=0 < count=1, emitted=1 > emitted_drafts=0).
        out_tokens[1, 0] = 6
        emitted_drafts[1] = 0
        # Rows 2..3: accept all 3 drafts + bonus token 1.
        out_tokens[2, :] = 1
        emitted_drafts[2] = 3
        out_tokens[3, :] = 1
        emitted_drafts[3] = 3
        return out_tokens, indep, emitted_drafts

    monkeypatch.setattr(spec_mod, "verify_chain", _stub_verify_chain)

    verifier = PreparedStochasticVerification(
        draft_probs,
        drafts,
        target_probs,
        state,
        *_metadata(batch),
        rng=spec_rng,
        draft_valid=draft_valid,
        target_valid=target_valid,
        token_limits=limits,
        grammar_mask_count=count,
    )
    verifier._prepared = True

    def _copy_mask(src, dst, valid_t, lim_t, dummy_t):
        dst.copy_(src)

    verifier.probability_masks = (
        SimpleNamespace(run_disjoint=_copy_mask),
        SimpleNamespace(run_disjoint=_copy_mask),
    )
    scratch = {name: getattr(verifier, name) for name in verifier.layout}
    acc = verifier.run(scratch, draft_probs, target_probs, target_valid, disjoint=True)

    assert acc.valid.tolist() == [True, True, True, True]
    assert acc.survival[0, 0].item() == pytest.approx(1.0)
    assert acc.survival[0, 1].item() == pytest.approx(0.5)
    assert acc.survival[0, 2].item() == -1.0
    assert acc.survival[1, 0].item() == pytest.approx(0.4)
    assert acc.survival[1, 1].item() == -1.0
    assert acc.survival[1, 2].item() == -1.0
    assert acc.survival[2].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert acc.survival[3].tolist() == pytest.approx([1.0, 1.0, 1.0])

    # End-to-end through PreparedSpeculativeCommit: completion.speculative_survival must preserve -1.0 past count.
    completion = CompletionOutputs.allocate(
        (COMPLETION_FRAMES, batch, VECTOR_TOKENS_FIELD + width),
        device="cpu",
    )
    frame = torch.tensor([0], dtype=torch.int32)
    sequence = torch.tensor([1], dtype=torch.int64)
    inputs = torch.cat((state.pending_token[:, None], drafts), dim=1)
    commit = PreparedSpeculativeCommit(
        state,
        acc,
        inputs,
        *_metadata(batch),
        completion,
        frame,
        sequence,
        logprobs=_NoLogprobs(),
        rng=spec_rng,
        token_limits=limits,
    )
    commit()
    published = completion.speculative_survival[0]
    assert published[0, 0].item() == pytest.approx(1.0)
    assert published[0, 1].item() == pytest.approx(0.5)
    assert published[0, 2].item() == -1.0
    assert published[1, 0].item() == pytest.approx(0.4)
    assert published[1, 1].item() == -1.0
    assert published[1, 2].item() == -1.0
    assert published[2].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert published[3].tolist() == pytest.approx([1.0, 1.0, 1.0])


@pytest.mark.parametrize("with_token_limits", [True, False])
def test_functional_disjoint_verification_routes_target_mask_limits(monkeypatch, with_token_limits):
    """Verify Gemma 4's functional=True, disjoint=True path routes separate draft/target limits to run_disjoint."""
    vocab, width, batch = 16, 3, 2
    state = _make_request_state(capacity=batch, vocab_size=vocab)
    state.grammar_enabled[:] = torch.tensor([1, 0], dtype=torch.int32)
    count = torch.tensor([1, 0], dtype=torch.int32)
    spec_rng = SpeculativeRngState.allocate("cpu", capacity=batch)

    target_probs = torch.zeros((batch, width, vocab), dtype=torch.float32)
    target_probs[0, 0, 1] = 1.0
    target_probs[0, 1:].fill_(float("nan"))
    target_probs[1, :, 2] = 1.0
    target_valid = torch.tensor([[True, False, False], [True, True, True]], dtype=torch.bool)

    draft_probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)
    draft_probs[0, 0, 3] = 1.0
    draft_probs[0, 1, 0] = 1.0
    draft_probs[1, :, 2] = 1.0
    draft_valid = torch.ones((batch, width - 1), dtype=torch.bool)
    drafts = torch.tensor([[3, 0], [2, 2]], dtype=torch.int64)
    limits = torch.tensor([3, 3], dtype=torch.int32) if with_token_limits else None

    captured_calls: list[tuple[str, torch.Tensor | None]] = []

    def _make_recorder(tag: str):
        def _run_disjoint(src, dst, valid_t, lim_t, dummy_t):
            captured_calls.append((tag, None if lim_t is None else lim_t.clone()))
            dst.copy_(src)

        return _run_disjoint

    def _stub_verify(dp, dids, tp, indep, emitted_drafts, *, seed, offset):
        out_tokens = torch.full((batch, width), -1, dtype=torch.int64)
        out_tokens[0, 0] = 1
        emitted_drafts[0] = 0
        out_tokens[1, :] = 2
        emitted_drafts[1] = 2
        return out_tokens, indep, emitted_drafts

    monkeypatch.setattr(spec_mod, "verify_chain", _stub_verify)

    slots, gens, live = _metadata(batch)
    verifier = PreparedStochasticVerification(
        draft_probs,
        drafts,
        target_probs,
        state,
        slots,
        gens,
        live,
        rng=spec_rng,
        draft_valid=draft_valid,
        target_valid=target_valid,
        token_limits=limits,
        grammar_mask_count=count,
    )
    verifier._prepared = True
    # Verify target PreparedProbabilityMask is bound with non-None limits even when token_limits is None.
    assert (verifier.probability_masks[0].limits is not None) == with_token_limits
    assert verifier.probability_masks[1].limits is not None
    monkeypatch.setattr(verifier.probability_masks[0], "run_disjoint", _make_recorder("draft"))
    monkeypatch.setattr(verifier.probability_masks[1], "run_disjoint", _make_recorder("target"))
    verifier.functional(dynamic_inputs=True)
    assert verifier._target_mask_limits is None

    scratch = {
        name: torch.empty(shape, dtype=dtype, device="cpu")
        for name, (shape, dtype) in PreparedStochasticVerification.scratch_layout(batch, width, vocab).items()
    }
    acc = verifier.run(
        scratch,
        draft_probs,
        target_probs,
        target_valid,
        drafts=drafts,
        draft_valid=draft_valid,
        slots=slots,
        generations=gens,
        live_rows=live,
        token_limits=limits,
        disjoint=True,
    )
    assert acc.valid.tolist() == [True, True]
    assert acc.accepted_drafts.tolist() == [0, 2]
    assert acc.survival[0, 0].item() == pytest.approx(0.0)
    assert acc.survival[0, 1].item() == -1.0
    assert acc.survival[1].tolist() == pytest.approx([1.0, 1.0])

    assert [tag for tag, _ in captured_calls] == ["draft", "target"]
    draft_lim_seen, target_lim_seen = captured_calls[0][1], captured_calls[1][1]
    if with_token_limits:
        assert draft_lim_seen is not None and draft_lim_seen.tolist() == [3, 3]
    else:
        assert draft_lim_seen is None
    assert target_lim_seen is not None and target_lim_seen.tolist() == [1, 3]


# ---------------------------------------------------------------------------
# 5. CUDA SM120 Triton kernel parity tests (gated on FLARE_RUN_CUDA_TESTS=1)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _CUDA_TESTS_ENABLED, reason="Set FLARE_RUN_CUDA_TESTS=1 with CUDA to run Triton parity")
@pytest.mark.parametrize("vocab", [65, 128, 4200])
@pytest.mark.parametrize("prefix_offset", [0, 1])
@pytest.mark.parametrize("chunk_width", [None, 2])
def test_cuda_triton_3d_grammar_scores_parity_against_cpu(vocab, prefix_offset, chunk_width):
    batch, width, positions = 4, 4, 5
    cpu_state = _make_request_state(capacity=4, vocab_size=vocab, device="cpu")
    cpu_state.grammar_enabled[:] = torch.tensor([1, 1, 1, 0], dtype=torch.int32)
    cpu_bufs = SpeculativeGrammarBuffers.allocate(capacity=4, positions=positions, vocab_size=vocab, device="cpu")
    cpu_bufs.mask.fill_(-1)
    for p_idx in range(positions):
        allowed = [0, 31, 32, 63, vocab - 1] if p_idx % 2 == 0 else [1, 30, 64 % vocab, vocab - 2]
        cpu_bufs.mask[0, p_idx] = _bitmask_row(allowed, vocab)
    cpu_bufs.mask[3].fill_(0)
    cpu_bufs.count[:] = torch.tensor([3, 0, positions + 1, 0], dtype=torch.int32)

    logits = torch.randn((batch, width, vocab), generator=torch.Generator().manual_seed(99 + vocab + prefix_offset))
    candidates = torch.tensor(
        [[1, 31, 63, 0], [2, 3, 4, 5], [5, 6, 7, 8], [8, 9, 10, 11]],
        dtype=torch.int64,
    )
    limits = torch.tensor([4, 2, 4, 3], dtype=torch.int32)

    cpu_op = PreparedSpeculativeDistributions(
        logits,
        cpu_state,
        *_metadata(batch, device="cpu"),
        candidates,
        prefix_offset=prefix_offset,
        token_limits=limits,
        chunk_width=chunk_width,
        **cpu_bufs.target_kwargs(),
    )
    cuda_state = _make_request_state(capacity=4, vocab_size=vocab, device="cuda")
    cuda_state.grammar_enabled.copy_(cpu_state.grammar_enabled.cuda())
    cuda_bufs = SpeculativeGrammarBuffers.allocate(capacity=4, positions=positions, vocab_size=vocab, device="cuda")
    cuda_bufs.mask.copy_(cpu_bufs.mask.cuda())
    cuda_bufs.count.copy_(cpu_bufs.count.cuda())

    cuda_op = PreparedSpeculativeDistributions(
        logits.cuda(),
        cuda_state,
        *_metadata(batch, device="cuda"),
        candidates.cuda(),
        prefix_offset=prefix_offset,
        token_limits=limits.cuda(),
        chunk_width=chunk_width,
        **cuda_bufs.target_kwargs(),
    )

    if chunk_width is None:
        cpu_op.prepare_scores()
        cuda_op.prepare_scores()
        assert torch.equal(cuda_op.valid.cpu(), cpu_op.valid)
        torch.testing.assert_close(cuda_op.scores.cpu(), cpu_op.scores, rtol=1e-5, atol=1e-5, equal_nan=True)
        torch.testing.assert_close(cuda_op.maximum.cpu(), cpu_op.maximum, rtol=1e-5, atol=1e-5, equal_nan=True)
    else:
        for c0 in range(0, width, chunk_width):
            cw = min(chunk_width, width - c0)
            cpu_scratch = {
                "scores": torch.empty((batch, cw, vocab), dtype=torch.float32),
                "maximum": torch.empty((batch, cw), dtype=torch.float32),
                "valid": torch.empty((batch, cw), dtype=torch.bool),
                "packed_top_k": torch.empty((batch * cw,), dtype=torch.int32),
                "packed_top_p": torch.empty((batch * cw,), dtype=torch.float32),
            }
            cuda_scratch = {k: v.cuda() for k, v in cpu_scratch.items()}
            cpu_op._prepare_scores(cpu_scratch, logits[:, c0 : c0 + cw].contiguous(), col_offset=c0, total_width=width)
            cuda_op._prepare_scores(
                cuda_scratch, logits[:, c0 : c0 + cw].contiguous().cuda(), col_offset=c0, total_width=width
            )
            assert torch.equal(cuda_scratch["valid"].cpu(), cpu_scratch["valid"])
            torch.testing.assert_close(
                cuda_scratch["scores"].cpu(), cpu_scratch["scores"], rtol=1e-5, atol=1e-5, equal_nan=True
            )
            torch.testing.assert_close(
                cuda_scratch["maximum"].cpu(), cpu_scratch["maximum"], rtol=1e-5, atol=1e-5, equal_nan=True
            )


@pytest.mark.skipif(not _CUDA_TESTS_ENABLED, reason="Set FLARE_RUN_CUDA_TESTS=1 with CUDA to run Triton parity")
def test_cuda_triton_legacy_2d_grammar_scores_parity_against_cpu():
    """Verify HAS_3D_GRAMMAR=False path has zero regressions after _target_scores_kernel signature update."""
    vocab, batch, width = 4200, 2, 3
    cpu_state = _make_request_state(capacity=2, vocab_size=vocab, device="cpu")
    cpu_state.grammar_enabled[:] = torch.tensor([1, 0], dtype=torch.int32)
    cpu_state.grammar_mask[0].copy_(_bitmask_row([0, 31, 4095, 4199], vocab))
    logits = torch.randn((batch, width, vocab), generator=torch.Generator().manual_seed(123))
    candidates = torch.tensor([[31, 4095], [1, 2]], dtype=torch.int64)

    cpu_op = PreparedSpeculativeDistributions(logits, cpu_state, *_metadata(batch, device="cpu"), candidates)
    cpu_op.prepare_scores()

    cuda_state = _make_request_state(capacity=2, vocab_size=vocab, device="cuda")
    cuda_state.grammar_enabled.copy_(cpu_state.grammar_enabled.cuda())
    cuda_state.grammar_mask.copy_(cpu_state.grammar_mask.cuda())
    cuda_op = PreparedSpeculativeDistributions(logits.cuda(), cuda_state, *_metadata(batch, device="cuda"), candidates.cuda())
    cuda_op.prepare_scores()

    assert torch.equal(cuda_op.valid.cpu(), cpu_op.valid)
    torch.testing.assert_close(cuda_op.scores.cpu(), cpu_op.scores, rtol=1e-5, atol=1e-5, equal_nan=True)
    torch.testing.assert_close(cuda_op.maximum.cpu(), cpu_op.maximum, rtol=1e-5, atol=1e-5, equal_nan=True)


@pytest.mark.skipif(not _CUDA_TESTS_ENABLED, reason="Set FLARE_RUN_CUDA_TESTS=1 with CUDA to run verification test")
@pytest.mark.parametrize("mode", ["bound_copy", "bound_inplace", "functional_disjoint"])
@pytest.mark.parametrize("with_token_limits", [True, False])
def test_cuda_stochastic_verification_early_grammar_count_with_poisoned_tail(mode, with_token_limits):
    """Verify CUDA PreparedStochasticVerification across bound, inplace, and Gemma 4 functional+disjoint paths."""
    vocab, width = 64, 3
    state = _make_request_state(capacity=4, vocab_size=vocab, device="cuda")
    # Row 0: constrained, count=1 < width=3, forbidden draft d_0=2, NaN tail -> valid=True, rejected -> in {0,1}
    # Row 1: constrained, count=1 < width=3, legal EOS draft d_0=1, d_1=2, NaN tail -> valid=True, accepted EOS
    # Row 2: constrained, count=1 < width=3, accepted non-EOS draft d_0=0, NaN tail -> FAIL CLOSED (valid=False)
    # Row 3: unconstrained (grammar_enabled=0), count=0, valid cols 0..2 -> valid=True, both drafts accepted
    state.grammar_enabled[:] = torch.tensor([1, 1, 1, 0], dtype=torch.int32, device="cuda")
    state.eos_count[:3] = 1
    state.eos_token_ids[:3, 0] = 1
    count = torch.tensor([1, 1, 1, 0], dtype=torch.int32, device="cuda")
    spec_rng = SpeculativeRngState.allocate("cuda", capacity=4)

    target_probs = torch.zeros((4, width, vocab), dtype=torch.float32, device="cuda")
    target_probs[0, 0, 0] = 0.5
    target_probs[0, 0, 1] = 0.5
    target_probs[0, 1:].fill_(float("nan"))
    target_probs[1, 0, 1] = 1.0
    target_probs[1, 1:].fill_(float("nan"))
    target_probs[2, 0, 0] = 1.0
    target_probs[2, 1:].fill_(float("nan"))
    target_probs[3, :, 0] = 1.0
    target_valid = torch.tensor(
        [
            [True, False, False],
            [True, False, False],
            [True, False, False],
            [True, True, True],
        ],
        dtype=torch.bool,
        device="cuda",
    )

    draft_probs = torch.zeros((4, width - 1, vocab), dtype=torch.float32, device="cuda")
    draft_probs[0, 0, 2] = 1.0
    draft_probs[0, 1, 0] = 1.0
    draft_probs[1, 0, 1] = 1.0
    draft_probs[1, 1, 2] = 1.0
    draft_probs[2, 0, 0] = 1.0
    draft_probs[2, 1, 2] = 1.0
    draft_probs[3, :, 0] = 1.0
    draft_valid = torch.ones((4, width - 1), dtype=torch.bool, device="cuda")
    drafts = torch.tensor([[2, 0], [1, 2], [0, 2], [0, 0]], dtype=torch.int64, device="cuda")
    limits = torch.tensor([width, width, width, width], dtype=torch.int32, device="cuda") if with_token_limits else None
    slots, gens, live = _metadata(4, device="cuda")

    verifier = PreparedStochasticVerification(
        draft_probs,
        drafts,
        target_probs,
        state,
        slots,
        gens,
        live,
        rng=spec_rng,
        draft_valid=draft_valid,
        target_valid=target_valid,
        token_limits=limits,
        grammar_mask_count=count,
        inplace_mask=(mode == "bound_inplace"),
    )
    verifier.prepare()
    if mode == "functional_disjoint":
        verifier.functional(dynamic_inputs=True)
        scratch = {
            name: torch.empty(shape, dtype=dtype, device="cuda")
            for name, (shape, dtype) in PreparedStochasticVerification.scratch_layout(4, width, vocab).items()
        }
        out = verifier.run(
            scratch,
            draft_probs,
            target_probs,
            target_valid,
            drafts=drafts,
            draft_valid=draft_valid,
            slots=slots,
            generations=gens,
            live_rows=live,
            token_limits=limits,
            disjoint=True,
        )
    else:
        out = verifier()
    assert out.valid.cpu().tolist() == [True, True, False, True]
    assert int(out.accepted_drafts[0].item()) == 0
    assert int(out.token_ids[0, 0].item()) in (0, 1)
    assert out.survival[0, 0].item() == pytest.approx(0.0)
    assert out.survival[0, 1].item() == -1.0
    assert int(out.accepted_drafts[1].item()) == 1
    assert int(out.token_ids[1, 0].item()) == 1
    assert out.survival[1, 0].item() == pytest.approx(1.0)
    assert out.survival[1, 1].item() == -1.0
    assert int(out.proposed_count[2].item()) == 0
    assert out.survival[2].cpu().tolist() == [-1.0, -1.0]
    assert int(out.accepted_drafts[3].item()) == 2
    assert out.survival[3].cpu().tolist() == pytest.approx([1.0, 1.0])
