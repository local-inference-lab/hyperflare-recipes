# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FP8 Markov checkpoint conversion retains explicit row reconstruction scales."""

import pytest
import torch

from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight, fp8_markov_head


def test_markov_fp8_rows_follow_amax_scale_and_preserve_checkpoint_weight():
    weight = torch.stack((torch.linspace(-1, 1, 64), torch.zeros(64),
                          torch.arange(64).float() / 8)).bfloat16()
    saved = weight.clone()
    packed = fp8_markov_head(weight, rows_per_chunk=1)
    expected_scale = weight.float().abs().amax(dim=1).clamp_min(1e-12) / 448.0
    expected_values = (weight.float() / expected_scale[:, None]).to(torch.float8_e4m3fn)
    assert packed.out_features == 3 and packed.in_features == 64
    assert torch.equal(packed.scale, expected_scale)
    assert torch.equal(packed.values.view(torch.uint8), expected_values.view(torch.uint8))
    assert torch.equal(weight, saved)


def test_markov_fp8_rows_reject_invalid_weights_and_storage():
    with pytest.raises(ValueError, match="contiguous BF16"):
        fp8_markov_head(torch.zeros((2, 64), dtype=torch.float32))
    with pytest.raises(ValueError, match="finite checkpoint"):
        fp8_markov_head(torch.full((2, 64), float("nan"), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="row scales"):
        RowScaledFP8MarkovWeight(torch.empty((2, 64), dtype=torch.float8_e4m3fn),
                                torch.empty((2,), dtype=torch.bfloat16))
    for shape in ((0, 64), (2, 0), (2, 32)):
        with pytest.raises(ValueError, match="contiguous BF16"):
            fp8_markov_head(torch.empty(shape, dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="row-scaled FP8"):
            RowScaledFP8MarkovWeight(torch.empty(shape, dtype=torch.float8_e4m3fn),
                                    torch.empty((shape[0],), dtype=torch.float32))


def test_markov_fp8_weight_views_and_numeric_owners_survive_preparation(monkeypatch):
    from hyperflare_recipes.components import markov_sampling
    from ignition.preparation.rebuild_manifest import rebuild_weights_metadata
    from ignition.preparation.tensor_metadata import NumericStorage

    packed = fp8_markov_head(torch.ones((2, 64), dtype=torch.bfloat16))
    source = torch.zeros((1, 64), dtype=torch.bfloat16)
    output = torch.empty((1, 2), dtype=torch.float32)
    monkeypatch.setattr(markov_sampling, "register_finalizer", lambda session, callback: None)
    with NumericStorage() as numeric:
        projection = markov_sampling.PreparedRowScaledFP8MarkovProjection(source, packed, output,
            session=object(), name="markov")
    assert projection.weight is packed
    ranges = numeric.ranges()
    for tensor in (packed.values, packed.scale):
        assert any(start <= tensor.data_ptr() and end >= tensor.data_ptr() + tensor.nbytes
                   for start, end in ranges)
    catalog = rebuild_weights_metadata({"markov": packed})
    views = {item["name"]: item for item in catalog["tensors"]}
    assert views["markov.values"]["dtype"] == "float8_e4m3fn"
    assert views["markov.scale"]["dtype"] == "float32"
    assert not catalog["unavailable"]


def test_vocabulary_score_tiles_markov_transition_bias_cpu_interpreter():
    import os
    from pathlib import Path
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _score_tiles_markov_cases():
    from hyperflare_recipes.components import vocabulary_sampling as v

    torch.manual_seed(0)
    vocab, rank, block = 32, 64, 32
    logits = torch.randn((1, 1, vocab), dtype=torch.float32)
    embedding = torch.randn((vocab, rank), dtype=torch.bfloat16)
    head_bf16 = torch.randn((vocab, rank), dtype=torch.bfloat16)
    head_fp8 = fp8_markov_head(head_bf16)
    pending = torch.tensor([7], dtype=torch.int64)
    drafts = torch.zeros((1, 1), dtype=torch.int64)
    histogram = torch.zeros((1, vocab), dtype=torch.int32)
    slots = torch.zeros((1,), dtype=torch.int32)
    generations = torch.ones((1,), dtype=torch.int64)
    live_rows = torch.ones((1,), dtype=torch.int32)
    generation = torch.ones((1,), dtype=torch.int64)
    status = torch.ones((1,), dtype=torch.int32)
    params = torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    top_k = torch.zeros((1,), dtype=torch.int32)
    grammar = torch.zeros((1, 1), dtype=torch.int32)
    grammar_enabled = torch.zeros((1,), dtype=torch.int32)
    seeds = torch.zeros((1,), dtype=torch.int64)
    offsets = torch.zeros((1,), dtype=torch.int64)
    limits = torch.ones((1,), dtype=torch.int32)
    vocab_offset = torch.zeros((1,), dtype=torch.int32)

    for is_fp8, head_vals, head_scale in (
        (False, head_bf16, head_bf16),
        (True, head_fp8.values, head_fp8.scale),
    ):
        probs = torch.empty((1, 1, vocab), dtype=torch.float32)
        partials = torch.empty((1, 6, 1), dtype=torch.float32)
        v._score_tiles[(1, 1)](
            vocab_offset,
            logits,
            probs,
            partials,
            embedding,
            head_vals,
            head_scale,
            pending,
            drafts,
            histogram,
            slots,
            generations,
            live_rows,
            generation,
            status,
            params,
            top_k,
            grammar,
            grammar_enabled,
            seeds,
            offsets,
            limits,
            None,
            None,
            None,
            logits.stride(0),
            logits.stride(1),
            histogram.stride(0),
            grammar.stride(0),
            LOCAL=vocab,
            VOCAB=vocab,
            WIDTH=1,
            DRAFTS=1,
            PREFIX=0,
            BLOCKS=1,
            CAPACITY=1,
            BATCH=1,
            RUNNING=1,
            MARKOV=True,
            RANK=rank,
            FP8=is_fp8,
            SAMPLE=False,
            STEP=0,
            BLOCK=block,
            HAS_LIMITS=False,
        )
        ref_head = head_vals.float() * head_scale[:, None].float() if is_fp8 else head_vals.float()
        expected = logits[0, 0] + ref_head @ embedding[7].float()
        torch.testing.assert_close(probs[0, 0], expected, atol=1e-4, rtol=1e-4)

    from hyperflare_recipes.components import markov_sampling as ms

    embed_fp8 = fp8_markov_head(embedding)
    token_ids = torch.tensor([0, 7, vocab - 1, -3, vocab + 5], dtype=torch.int64)
    gathered = torch.empty((token_ids.shape[0], rank), dtype=torch.bfloat16)
    ms._row_scaled_embedding_kernel[(token_ids.shape[0], 1, 1)](
        token_ids,
        embed_fp8.values,
        embed_fp8.scale,
        gathered,
        V=vocab,
        RANK=rank,
        BLOCK=rank,
    )
    clamped = token_ids.clamp(0, vocab - 1)
    expected_embed = (embed_fp8.values[clamped].float() * embed_fp8.scale[clamped, None]).to(torch.bfloat16)
    # Triton's CPU interpreter truncates FP32->BF16 while PyTorch rounds to nearest even (<= 1 BF16 ULP).
    torch.testing.assert_close(gathered, expected_embed, atol=1e-2, rtol=1e-2)

    out_bias = torch.empty((vocab,), dtype=torch.float32)
    row_ptr = torch.tensor([7], dtype=torch.int64)
    _run_transition_bias_fp8_embed(embed_fp8, head_fp8, row_ptr, out_bias, vocab, rank, block)
    expected_fp8_bias = (head_fp8.values.float() * head_fp8.scale[:, None]) @ (
        embed_fp8.values[7].float() * embed_fp8.scale[7]
    )
    torch.testing.assert_close(out_bias, expected_fp8_bias, atol=1e-4, rtol=1e-4)


def _run_transition_bias_fp8_embed(embed_fp8, head_fp8, row_ptr, out_bias, vocab, rank, block):
    import triton
    import triton.language as tl
    from hyperflare_recipes.components.markov_sampling import _transition_bias

    globals()["tl"] = tl
    globals()["_transition_bias"] = _transition_bias

    @triton.jit
    def _transition_bias_driver(
        Embed, EmbedScale, Head, HeadScale, RowPtr, Out,
        V: tl.constexpr, RANK: tl.constexpr,
        CHUNK: tl.constexpr, BLOCK: tl.constexpr,
        FP8: tl.constexpr, EMBED_FP8: tl.constexpr,
    ):
        token = tl.arange(0, BLOCK)
        inside = token < V
        row = tl.load(RowPtr)
        bias = _transition_bias(
            Embed, EmbedScale, Head, HeadScale, row, token, inside, RANK, CHUNK, BLOCK, FP8, EMBED_FP8
        )
        tl.store(Out + token, bias, mask=inside)

    _transition_bias_driver[(1,)](
        embed_fp8.values,
        embed_fp8.scale,
        head_fp8.values,
        head_fp8.scale,
        row_ptr,
        out_bias,
        V=vocab,
        RANK=rank,
        CHUNK=64,
        BLOCK=block,
        FP8=True,
        EMBED_FP8=True,
    )


def test_markov_fp8_embedding_numeric_ownership_and_functional_release(monkeypatch):
    from hyperflare_recipes.components import markov_sampling as ms
    from ignition.preparation.tensor_metadata import NumericStorage

    packed = fp8_markov_head(torch.ones((4, 64), dtype=torch.bfloat16))
    ids = torch.tensor([0, 2], dtype=torch.int64)
    output = torch.empty((2, 64), dtype=torch.bfloat16)
    finalizers = []
    monkeypatch.setattr(ms, "register_finalizer", lambda session, cb: finalizers.append(cb))

    class FakeOp:
        def __init__(self, kernel, args, grid, options):
            self.kernel, self.args, self.grid, self.options = kernel, args, grid, options
            self.compiled = None

    monkeypatch.setattr(ms, "prepare_triton", lambda k, a, g, **o: FakeOp(k, a, g, o))
    launched = []
    monkeypatch.setattr(ms, "launch_triton", lambda k, c, a, g, **o: launched.append((k, a, g, o)))

    with NumericStorage() as numeric:
        op = ms.PreparedRowScaledFP8MarkovEmbedding(packed, ids, output, session=object(), name="markov_embed")
    ranges = numeric.ranges()
    for tensor in (packed.values, packed.scale):
        assert any(start <= tensor.data_ptr() and end >= tensor.data_ptr() + tensor.nbytes for start, end in ranges)

    op.functional(session=object(), dynamic_inputs=True)
    for cb in finalizers:
        cb()
    assert op.ids is None and op.output is None
    assert op.kernel.args == (None, packed.values, packed.scale, None)
    new_ids = torch.tensor([1, 3], dtype=torch.int64)
    out = op(token_ids=new_ids)
    assert out.shape == (2, 64) and out.dtype == torch.bfloat16
    assert len(launched) == 1
    assert launched[0][0] is ms._row_scaled_embedding_kernel
    assert launched[0][1][0] is new_ids
    assert launched[0][1][1] is packed.values
    assert launched[0][1][2] is packed.scale
    assert launched[0][1][3] is out


def test_markov_proposals_fp8_embedding_and_tile_masses_functional_run(monkeypatch):
    from hyperflare_recipes.components import markov_sampling as ms
    from ignition.components.sampling import DeviceRequestState

    class FakeOp:
        def __init__(self, kernel, args, grid, options):
            self.kernel, self.args, self.grid, self.options = kernel, args, grid, options
            self.compiled = None

        def __call__(self):
            pass

    monkeypatch.setattr(ms, "prepare_triton", lambda k, a, g, **o: FakeOp(k, a, g, o))
    launched = []
    monkeypatch.setattr(ms, "launch_triton", lambda k, c, a, g, **o: launched.append((k, a, g, o)))

    batch, depth, vocab, rank = 1, 2, 256, 64
    embed = fp8_markov_head(torch.ones((vocab, rank), dtype=torch.bfloat16))
    head = fp8_markov_head(torch.ones((vocab, rank), dtype=torch.bfloat16))
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=4)
    tile_masses = torch.empty((batch, depth, vocab // 256), dtype=torch.float32)
    op = ms.PreparedMarkovProposals(
        torch.zeros((batch, depth, vocab), dtype=torch.bfloat16),
        embed,
        head,
        torch.zeros((batch,), dtype=torch.int64),
        torch.zeros((batch, depth), dtype=torch.int64),
        torch.zeros((batch, depth, vocab), dtype=torch.float32),
        torch.zeros((batch, depth), dtype=torch.bool),
        state,
        torch.zeros((batch,), dtype=torch.int32),
        torch.zeros((batch,), dtype=torch.int64),
        torch.tensor([batch], dtype=torch.int32),
        torch.zeros((batch,), dtype=torch.int64),
        torch.zeros((batch,), dtype=torch.int64),
        tile_masses=tile_masses,
    )
    op.prepare()
    for sop in op.step_ops:
        assert sop.options["FP8"] is True
        assert sop.options["EMBED_FP8"] is True
        assert sop.options["PRE_RESOLVED"] is True
        assert sop.args[1] is embed.values
        assert sop.args[2] is embed.scale
        assert sop.args[3] is head.values
        assert sop.args[4] is head.scale
    assert op.norm_op.options["HAS_MASSES"] is True

    op.functional(session=object())
    for sop in op.step_ops:
        assert sop.args[0] is None
        assert sop.args[1:5] == (embed.values, embed.scale, head.values, head.scale)
        assert all(sop.args[i] is None for i in range(5, 17))
        assert sop.args[17] is state.histogram

    run_base = torch.zeros((batch, depth, vocab), dtype=torch.bfloat16)
    run_pending = torch.zeros((batch,), dtype=torch.int64)
    run_tokens = torch.zeros((batch, depth), dtype=torch.int64)
    run_probs = torch.zeros((batch, depth, vocab), dtype=torch.float32)
    run_valid = torch.zeros((batch, depth), dtype=torch.bool)
    run_seeds = torch.zeros((batch,), dtype=torch.int64)
    run_offsets = torch.zeros((batch,), dtype=torch.int64)
    run_masses = torch.empty((batch, depth, vocab // 256), dtype=torch.float32)
    op.run(run_base, run_pending, run_tokens, run_probs, run_valid, run_seeds, run_offsets, tile_masses=run_masses)

    step_launches = [args for kernel, args, _, _ in launched if kernel is ms._markov_step]
    assert len(step_launches) == depth
    for args in step_launches:
        assert args[0] is run_base
        assert args[1:5] == (embed.values, embed.scale, head.values, head.scale)
        assert args[5] is run_pending
        assert args[6] is run_tokens
        assert args[7] is run_probs
        assert args[15] is run_seeds
        assert args[16] is run_offsets
    norm_launches = [args for kernel, args, _, _ in launched if kernel is ms._normalize_fast]
    assert len(norm_launches) == 1
    assert norm_launches[0][0] is run_probs
    assert norm_launches[0][3] is run_valid
    assert norm_launches[0][4] is run_masses


def test_draft_token_broadcast_uses_recipe_collectives(monkeypatch):
    from hyperflare_recipes.components import collectives, markov_sampling as ms

    created = []

    class FakeBroadcast:
        def __init__(self, tensors, *, runtime, session, coordinator, name):
            created.append((tensors, runtime, session, coordinator, name))

        def functional(self, *, session):
            return self

    monkeypatch.setattr(collectives, "PreparedBroadcast", FakeBroadcast)
    tokens = torch.zeros((2, 4), dtype=torch.int64)
    valid = torch.ones((2, 4), dtype=torch.bool)
    op = ms.PreparedDraftTokenBroadcast(
        tokens, valid, None, runtime="rt", session="sess", coordinator="coord", name="bcast"
    )
    assert isinstance(op.broadcast, FakeBroadcast)
    assert len(created) == 1
    assert created[0][0] == (tokens, valid)


if __name__ == "__main__":
    _score_tiles_markov_cases()
