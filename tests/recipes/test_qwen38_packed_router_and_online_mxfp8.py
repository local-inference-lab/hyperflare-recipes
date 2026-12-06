# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Qwen3.8 packed router+gate and target online-MXFP8 paths."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.qwen38 import decoder as qwen_decoder
from hyperflare_recipes.recipes.qwen38 import moe as qwen_moe
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY
from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader


def test_moe_plan_helpers_skip_none_shared_gate_projection():
    router_plan = object()
    routing_plan = object()
    experts_plan = object()
    up_plan = object()
    down_plan = object()
    shared = SimpleNamespace(
        up_projection=SimpleNamespace(plan=up_plan),
        down_projection=SimpleNamespace(plan=down_plan),
        activation_plan=None,
        gate_projection=None,
    )
    moe = SimpleNamespace(
        router_projection=SimpleNamespace(plan=router_plan),
        routing=SimpleNamespace(plan=routing_plan),
        experts=SimpleNamespace(plan=experts_plan, scale_plan=None),
        shared=shared,
    )
    assert qwen_decoder._shared_expert_plans(shared, include_gate=True) == (up_plan, down_plan)
    assert qwen_decoder._moe_shard_plans(moe) == (router_plan, routing_plan)


def test_prepared_moe_packed_router_gate_default_and_slices():
    assert qwen_moe.PreparedQwenMoe._packed_router_gate is False

    moe = qwen_moe.PreparedQwenMoe.__new__(qwen_moe.PreparedQwenMoe)
    moe._packed_router_gate = True
    moe.num_experts = 4
    moe.concurrent_shared = None
    source = torch.randn((3, 8), dtype=torch.bfloat16)
    combined = torch.arange(3 * 20, dtype=torch.bfloat16).reshape(3, 20)
    seen = {}

    def route(logits, **kwargs):
        seen["logits"] = logits
        return SimpleNamespace(ids=torch.zeros((3, 2), dtype=torch.int32), weights=torch.ones((3, 2)))

    moe.router_projection = lambda x: combined
    moe.routing = route
    moe.shared = SimpleNamespace(
        project_mlp_runtime=lambda x: torch.ones_like(x),
        finish_runtime=lambda proj, gate, routed=None: proj * torch.sigmoid(gate) + (0 if routed is None else routed),
    )
    moe.experts = lambda x, ids, weights, **kwargs: torch.full_like(x, 2.0)

    routed, projected, gate = moe.parts_runtime(source)
    assert torch.equal(seen["logits"], combined[:, :4])
    assert gate.shape == (3, 1)
    assert gate.stride() == (20, 1)
    assert torch.equal(gate, combined[:, 4:5])
    assert torch.equal(routed, torch.full_like(source, 2.0))
    assert torch.equal(projected, torch.ones_like(source))


def test_qwen_moe_weights_load_packs_router_and_gate_without_duplication(monkeypatch):
    temporary_calls = []

    class FakeLoader:
        geometry = QWEN38_GEOMETRY
        shard = TensorParallelShard(0, 1)
        device = torch.device("cpu")
        force_moe_decode_a16 = False
        online_mxfp8 = False

        def load_tensor(self, name, *, temporary=False):
            temporary_calls.append((name, temporary))
            if name.endswith(".gate.weight"):
                return torch.ones((4, 8), dtype=torch.bfloat16)
            if name.endswith(".shared_expert_gate.weight"):
                return torch.full((1, 8), 2.0, dtype=torch.bfloat16)
            raise AssertionError(name)

        def load_linear_group(self, names, **kwargs):
            return torch.zeros((16, 8), dtype=torch.bfloat16)

        def load_linear(self, name, **kwargs):
            return torch.zeros((8, 8), dtype=torch.bfloat16)

        def load_experts(self, layer, **kwargs):
            return SimpleNamespace(num_experts=4, hidden_size=8, intermediate_size=8)

    monkeypatch.setattr(qwen_moe, "persistent_copy", lambda tensor: tensor.clone())
    loaded = qwen_moe.QwenMoeWeights.load(FakeLoader(), 0, include_replicated_shared=False)

    assert temporary_calls == [
        ("model.language_model.layers.0.mlp.gate.weight", True),
        ("model.language_model.layers.0.mlp.shared_expert_gate.weight", True),
    ]
    assert loaded.router_and_gate is not None
    assert loaded.router_and_gate.shape == (20, 8)
    assert loaded.router.data_ptr() == loaded.router_and_gate.data_ptr()
    assert loaded.shared.gate.data_ptr() == loaded.router_and_gate[4:5].data_ptr()
    assert torch.equal(loaded.router, torch.ones((4, 8), dtype=torch.bfloat16))
    assert torch.equal(loaded.shared.gate, torch.full((1, 8), 2.0, dtype=torch.bfloat16))
    assert torch.equal(loaded.router_and_gate[5:], torch.zeros((15, 8), dtype=torch.bfloat16))


def test_load_gdn_projections_online_mxfp8_uses_persistent_cat_and_checks_finite(monkeypatch):
    import importlib

    from ignition.preparation import persistent

    blockscaled = importlib.import_module("b12x.gemm.blockscaled")
    mxfp8 = importlib.import_module("b12x.quantization.mxfp8")

    cat_calls = []

    def fake_persistent_cat(tensors, dim=0):
        cat_calls.append((tuple(tuple(t.shape) for t in tensors), dim))
        return torch.cat(tensors, dim=dim)

    def fake_quantize(tensor):
        rows, cols = tensor.shape
        return SimpleNamespace(
            values=torch.zeros((rows, cols), dtype=torch.uint8),
            scale_rows=torch.zeros((rows, cols // 32), dtype=torch.uint8),
        )

    def fake_pack_weight(values, scales, *, recipe, allocate):
        return SimpleNamespace(values=values, scales=scales, recipe=recipe, allocate=allocate)

    monkeypatch.setattr(persistent, "persistent_cat", fake_persistent_cat)
    monkeypatch.setattr(mxfp8, "quantize_mxfp8_rows_torch", fake_quantize)
    monkeypatch.setattr(blockscaled, "pack_weight", fake_pack_weight)

    def make_loader(ba_tensor):
        loader = QwenWeightLoader.__new__(QwenWeightLoader)
        loader.geometry = QWEN38_GEOMETRY
        loader.shard = TensorParallelShard(0, 1)
        loader.device = torch.device("cpu")
        loader.online_mxfp8 = True

        def linear_format(name):
            return "bfloat16" if name.endswith(("in_proj_b", "in_proj_a")) else "mxfp8"

        def load_linear_group(names, *, row_ranges=None, temporary=False):
            assert temporary is True
            if names[0].endswith("in_proj_qkv"):
                return SimpleNamespace(
                    weight=SimpleNamespace(
                        values=torch.zeros((128, 128), dtype=torch.uint8),
                        scale_rows=torch.zeros((1, 128, 4), dtype=torch.uint8),
                    )
                )
            return ba_tensor

        loader.linear_format = linear_format
        loader.load_linear_group = load_linear_group
        loader.load_linear = lambda name, **kwargs: "out_proj_weight"
        return loader

    ok = make_loader(torch.ones((32, 128), dtype=torch.bfloat16))
    result = ok.load_gdn_projections("p", pack_ba=True)
    assert result["out_proj"] == "out_proj_weight"
    assert len(cat_calls) == 2
    assert result["in_proj_qkvzba"].values.shape == (160, 128)
    assert result["in_proj_qkvzba"].scales.shape == (160, 4)

    bad_ba = torch.ones((32, 128), dtype=torch.bfloat16)
    bad_ba[0, 0] = float("nan")
    bad = make_loader(bad_ba)
    with pytest.raises(ValueError, match="nonfinite BF16 weights"):
        bad.load_gdn_projections("p", pack_ba=True)


def test_launch_combine_norm_accepts_row_strided_shared_gate(monkeypatch):
    from hyperflare_recipes.components import hyperconnection_combine as hc

    launched = {}

    def fake_wrap(_kernel):
        class _Launcher:
            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    launched["grid"] = grid
                    launched["args"] = args
                    launched["kwargs"] = kwargs
                return _call
        return _Launcher()

    monkeypatch.setattr(torch.library, "wrap_triton", fake_wrap)
    tokens, hidden = 4, 512
    state = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    block = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    inj = torch.zeros((tokens, 4), dtype=torch.bfloat16)
    gain = torch.ones((4 * hidden,), dtype=torch.float32)
    packed = torch.zeros((tokens, 20), dtype=torch.bfloat16)
    strided_gate = packed[:, 4:5]
    assert not strided_gate.is_contiguous() and strided_gate.stride() == (20, 1)

    hc.launch_combine_norm(
        state,
        block,
        inj,
        gain,
        grid=(tokens * 4, 1, 1),
        options={"EPS": 1e-6, "H": hidden, "S": 4, "EVICT_RES": False, "FUSE_MLP": True},
        shared_projected=block,
        shared_gate=strided_gate,
    )
    assert launched["args"][8] == inj.stride(0)
    assert launched["args"][9] == 20

    bad_gate = torch.zeros((2, tokens), dtype=torch.bfloat16).t()[:, :1]
    assert bad_gate.stride() == (1, 4)
    # 1-column view with stride(1) != 1 must be rejected.
    bad_gate = torch.empty_strided((tokens, 1), (4, 2), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="row-contiguous BF16"):
        hc.launch_combine_norm(
            state,
            block,
            inj,
            gain,
            grid=(tokens * 4, 1, 1),
            options={"EPS": 1e-6, "H": hidden, "S": 4, "EVICT_RES": False, "FUSE_MLP": True},
            shared_projected=block,
            shared_gate=bad_gate,
        )
