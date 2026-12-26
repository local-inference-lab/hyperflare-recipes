# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
# OpenAI Codex GPT-6 ported Claude's overlap schedule to b12x and wrote these checks.

"""Single-device residual mixing policy and replay of a target decoder layer."""

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41 import decoder
from hyperflare_recipes.recipes.deepseek41.bootstrap import build_forward_namespace
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, SpeculationParameters


def test_offload_mhc_policy():
    params = DeepSeek41Parameters(speculation=SpeculationParameters(7))
    offload = replace(params, tiered_moe_offload=replace(params.tiered_moe_offload, enabled=True))
    enabled = replace(offload, offload_split_mhc=True)

    def policy(config, world=1, trellis=True, **kwargs):
        return config.resolve_policy(world_size=world, trellismx=trellis, **kwargs)

    before, after = policy(offload), policy(enabled)
    assert not before.decode.offload_split_mhc
    assert after.decode.offload_split_mhc
    assert build_forward_namespace(None, before) == {}
    assert build_forward_namespace(None, after) == {"offload_split_mhc": True}
    assert before.target_weight_layout_fingerprint() == after.target_weight_layout_fingerprint()
    assert before.draft_weight_layout_fingerprint() == after.draft_weight_layout_fingerprint()
    assert not policy(replace(params, offload_split_mhc=True)).decode.offload_split_mhc
    assert not policy(enabled, world=2).decode.offload_split_mhc
    assert not policy(enabled, trellis=False).decode.offload_split_mhc
    assert not policy(enabled, is_sm121=True).decode.offload_split_mhc
    assert not policy(replace(enabled, offload_persistent_decode=True)).decode.offload_split_mhc
    serial = replace(enabled, stream_overlap=replace(enabled.stream_overlap, enabled=False))
    assert not policy(serial).decode.offload_split_mhc
    with pytest.raises(TypeError, match="offload_split_mhc"):
        replace(enabled, offload_split_mhc=1)


@pytest.mark.skipif(os.getenv("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned SM120 GPU")
def test_offload_mhc_replay():
    from b12x.preparation import PreparationSession

    from hyperflare_recipes.components.mhc import MHCScratch, MHCWeights, PreparedMHC
    from hyperflare_recipes.components.mhc_overlap import SplitLaggedMHC
    from ignition.preparation.scratch import ScratchArena

    assert torch.cuda.device_count() == 1, "assign exactly one visible SM120 device"
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(426)
    rows, hidden = 8, 5120
    residual = torch.randn(rows, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    mix = torch.rand(rows, 4, device=device)
    meta = SimpleNamespace(token_ids=torch.zeros(rows, dtype=torch.int64, device=device))
    route = SimpleNamespace(
        ids=torch.zeros(rows, 1, dtype=torch.int32, device=device),
        weights=torch.ones(rows, 1, device=device),
        selected_logits=torch.ones(rows, 1, device=device),
    )
    weights = MHCWeights(
        torch.randn(24, 4 * hidden, device=device) * 0.02,
        torch.full((3,), 0.1, device=device),
        torch.randn(24, device=device) * 0.1,
        torch.ones(hidden, dtype=torch.bfloat16, device=device),
    )
    options = dict(
        session=PreparationSession(compile_workers=0, autotune=False),
        workspace=ScratchArena(device, overlap=True),
        rms_eps=1e-6, norm_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20,
    )
    events = []

    class TracedMix(SplitLaggedMHC):
        def start_sinkhorn(self, *args, **kwargs):
            events.append("start")
            return super().start_sinkhorn(*args, **kwargs)

        def finish_sinkhorn(self, *args, **kwargs):
            events.append("join")
            return super().finish_sinkhorn(*args, **kwargs)

    def serial(op, inputs, pre):
        res, norm, values, scales = op.post_y_norm(*inputs, pre_mix=pre)
        assert values is None and scales is None
        pending = op.start_sinkhorn(res, norm)
        post, comb, predicted = op.finish_sinkhorn(pending, norm)
        return res, post, comb, norm, predicted

    def attention(y, metadata, selected, **kwargs):
        events.append("attention")
        return y * 0.25, None, selected

    def experts(y, ids, weights, **kwargs):
        events.append("experts")
        return y * 0.5

    layer = object.__new__(decoder.PreparedLayer)
    layer.mode = "verify"
    layer.engram = layer.boundary = layer.post = layer.pipelined_attn = None
    layer.pipelined_ffn = layer.pipelined_attn_hc = layer.has_valid_tokens = layer.has_image_mask = False
    layer.split_mhc = layer.overlap_mhc_sublayer = True
    layer.attention = attention
    layer.attention_reduce = layer.mlp_reduce = lambda y, **kw: y.clone()
    layer.router_projection = lambda y: y[:, :1]
    layer.router = lambda logits, **kw: route
    layer.concurrent_shared = SimpleNamespace(
        start=lambda y, **kw: y * 0.125, finish=lambda shared, routed: shared,
    )
    layer.experts = experts
    layer.attention_hc = TracedMix((residual,), weights, **options)
    res, post, comb, norm, pre = serial(layer.attention_hc, (residual,), mix)
    inputs = (norm * 0.25, res, post, comb)
    layer.ffn_hc = TracedMix(inputs, weights, **options)

    # Compare arithmetic on identical post/pre inputs before testing stream order.
    predicted = torch.empty_like(pre)
    stock = PreparedMHC(
        inputs, weights, MHCScratch.allocate(rows, hidden, device), name="post_pre",
        pre_mix=pre, pre_out=predicted, **options,
    ).functional()
    reference = stock(*inputs, pre_mix=pre, pre_out=predicted)
    names = ("residual", "post", "comb", "normalized", "pre")
    split = serial(layer.ffn_hc, inputs, pre)
    for name, actual, expected in zip(names, split, (*reference, predicted), strict=True):
        tol = 1e-2 if actual.dtype == torch.bfloat16 else 1e-4
        error = (actual.float() - expected.float()).abs()
        print(f"{name} vs stock: {error.count_nonzero().item()}/{error.numel()} differ, "
              f"max abs {error.max().item():.9g}")
        torch.testing.assert_close(actual.float(), expected.float(), atol=tol, rtol=tol)

    def step():
        events.clear()
        outputs, next_mix, _, _, observations = layer._run(
            (residual,), mix, meta, None, (route.ids, None, None)
        )
        assert events == ["start", "attention", "join", "start", "experts", "join"]
        return (*outputs, next_mix, observations["attention_hc.normalized"])

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        step()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = step()
    for _ in range(3):
        residual.normal_(std=0.5)
        mix.uniform_()
        res, post, comb, y, pre = serial(layer.attention_hc, (residual,), mix)
        res, post, comb, z, pre = serial(layer.ffn_hc, (y * 0.25, res, post, comb), pre)
        expected = (z * 0.5 + z * 0.125, res, post, comb, pre, y)
        for tensor in captured:
            tensor.fill_(float("nan"))
        graph.replay()
        for a, b in zip(captured, expected, strict=True):
            assert torch.isfinite(b).all()
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
