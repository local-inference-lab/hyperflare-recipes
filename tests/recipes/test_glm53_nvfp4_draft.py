# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for GLM-5.3 opt-in NVFP4 draft quantization and expert scale expansion parameters."""

import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary import nvfp4_draft_head, nvfp4_draft_head_from_mxfp8
from hyperflare_recipes.recipes.glm53 import weights as glm_weights
from hyperflare_recipes.recipes.glm53.recipe import Glm53Parameters
from hyperflare_recipes.recipes.glm53.weights import MTPWeights

cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)


def test_glm53_parameters_nvfp4_draft_and_expand_defaults_and_validation():
    params = Glm53Parameters()
    assert params.expand_expert_scales is False
    assert params.nvfp4_draft_head is False
    assert params.nvfp4_draft_proj is False

    enabled = replace(
        params,
        expand_expert_scales=True,
        nvfp4_draft_head=True,
        nvfp4_draft_proj=True,
    )
    assert enabled.expand_expert_scales is True
    assert enabled.nvfp4_draft_head is True
    assert enabled.nvfp4_draft_proj is True

    for field_name in ("expand_expert_scales", "nvfp4_draft_head", "nvfp4_draft_proj"):
        with pytest.raises(TypeError, match=field_name):
            replace(params, **{field_name: 1})


def test_nvfp4_draft_head_from_mxfp8_rejects_invalid_inputs():
    with pytest.raises(TypeError, match="MXFP8LinearWeight"):
        nvfp4_draft_head_from_mxfp8(torch.zeros((64, 128), dtype=torch.bfloat16))


def _make_mxfp8_weight(rows: int, cols: int, device, seed: int):
    from b12x.gemm.blockscaled import pack_mxfp8_linear_weight
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    gen = torch.Generator(device=device).manual_seed(seed)
    bf16 = torch.randn((rows, cols), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    encoded = quantize_mxfp8_rows_torch(bf16)
    scales = encoded.scale_rows.view(torch.uint8).reshape(rows, cols // 32)
    return bf16, pack_mxfp8_linear_weight(encoded.values, scales)


@cuda
@torch.no_grad()
def test_nvfp4_draft_head_from_mxfp8_matches_reference_and_chunking():
    from b12x.gemm.blockscaled import NVFP4LinearWeight
    from hyperflare_recipes.components.linear import prepare_projection
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    rows, cols = 256, 512
    _, mxfp8_weight = _make_mxfp8_weight(rows, cols, device, seed=42)

    with pytest.raises(ValueError, match="positive chunk size"):
        nvfp4_draft_head_from_mxfp8(mxfp8_weight, rows_per_chunk=0)

    # Chunked conversion matches single-chunk conversion bit-for-bit.
    nvfp4_chunked = nvfp4_draft_head_from_mxfp8(mxfp8_weight, rows_per_chunk=96)
    nvfp4_full = nvfp4_draft_head_from_mxfp8(mxfp8_weight, rows_per_chunk=rows)
    assert isinstance(nvfp4_chunked, NVFP4LinearWeight)
    assert nvfp4_chunked.out_features == rows
    assert nvfp4_chunked.in_features == cols
    assert torch.equal(nvfp4_chunked.values, nvfp4_full.values)
    assert torch.equal(nvfp4_chunked.scale_mma.view(torch.uint8), nvfp4_full.scale_mma.view(torch.uint8))
    assert torch.equal(nvfp4_chunked.global_scale, nvfp4_full.global_scale)

    # Dequantized MXFP8 -> BF16 -> NVFP4 matches direct MXFP8 -> NVFP4 closely on matmul output.
    vals_fp8 = mxfp8_weight.weight.values
    scales_e8m0 = mxfp8_weight.weight.scale_rows.view(torch.uint8).reshape(rows, cols // 32)
    dequant = (
        vals_fp8.float().view(rows, cols // 32, 32)
        * torch.exp2(scales_e8m0.to(torch.float32) - 127.0).unsqueeze(-1)
    ).view(rows, cols)
    x = torch.randn((4, cols), device=device, dtype=torch.bfloat16)
    ref_out = (x.float() @ dequant.T).to(torch.bfloat16)

    out_nvfp4 = torch.empty((4, rows), device=device, dtype=torch.bfloat16)
    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device, checkpoint="test", workload_schema="glm-nvfp4-draft", numerical_policy="default"
    ) as session:
        session.register_scratch(arena)
        proj = prepare_projection(
            x, nvfp4_chunked, out_nvfp4, session=session, name="draft.head", workspace=arena
        )
        proj.functional(session=session)
        session.tune()
        arena.release_preparation()
        actual = proj(x)

    cos = torch.nn.functional.cosine_similarity(actual.float().flatten(), ref_out.float().flatten(), dim=0)
    assert cos.item() > 0.99


@cuda
@torch.no_grad()
def test_model_weights_load_quantizes_only_draft_weights_when_enabled(monkeypatch):
    from b12x.gemm.blockscaled import MXFP8LinearWeight, NVFP4LinearWeight
    from hyperflare_recipes.recipes.glm53 import model as glm_model

    device = torch.device("cuda", 0)
    _, mxfp8_head = _make_mxfp8_weight(256, 512, device, seed=101)
    eh_bf16 = torch.randn((256, 512), device=device, dtype=torch.bfloat16) * 0.1
    _, o_proj_mxfp8 = _make_mxfp8_weight(256, 512, device, seed=102)

    class FakeLoader:
        quantization = {}

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensor(self, name):
            return torch.zeros((4,), dtype=torch.bfloat16, device=device)

        def load_linear(self, name, rows=None):
            assert name == "lm_head"
            return mxfp8_head

        def needs_expert_scale_scratch(self, num_layers, *, mtp=False):
            return False

        def load_mtp(self, scales):
            return MTPWeights(
                tensors={"eh_proj": eh_bf16},
                attention={"o_proj": o_proj_mxfp8},
                mlp=None,
                draft_head=None,
            )

    def fake_tree(snapshot):
        lm = SimpleNamespace(
            layers=[],
            embed_tokens=SimpleNamespace(weight=None),
            norm=SimpleNamespace(weight=None),
        )
        tree = SimpleNamespace(
            lm_head=SimpleNamespace(out_features=256, weight=None),
            model=SimpleNamespace(language_model=lm),
        )
        tree.get_submodule = lambda path: lm.embed_tokens if path.endswith("embed_tokens") else lm.norm
        return tree

    monkeypatch.setattr(glm_weights, "GlmWeightLoader", FakeLoader)
    monkeypatch.setattr(glm_weights, "require_draft_experts_supported", lambda *a, **kw: None)
    monkeypatch.setattr(glm_model, "create_model_tree", fake_tree)
    manifest = SimpleNamespace(snapshot=Path("unused"))
    shard = TensorParallelShard(0, 1)

    # Default off: target and draft keep checkpoint precision.
    off = glm_weights.ModelWeights.load(
        manifest, device, shard=shard, mtp=True, language_model_only=True
    )
    assert off.head is mxfp8_head
    assert off.mtp.draft_head is None
    assert off.mtp.tensors["eh_proj"] is eh_bf16
    assert off.mtp.attention["o_proj"] is o_proj_mxfp8

    # Opt-in on: only draft weights convert; target lm_head stays untouched MXFP8.
    on = glm_weights.ModelWeights.load(
        manifest,
        device,
        shard=shard,
        mtp=True,
        nvfp4_draft_head=True,
        nvfp4_draft_proj=True,
        language_model_only=True,
    )
    assert on.head is mxfp8_head
    assert isinstance(on.head, MXFP8LinearWeight)
    assert isinstance(on.mtp.draft_head, NVFP4LinearWeight)
    assert isinstance(on.mtp.tensors["eh_proj"], NVFP4LinearWeight)
    assert isinstance(on.mtp.attention["o_proj"], NVFP4LinearWeight)


def test_recipe_prepare_forwards_expand_expert_scales_and_nvfp4_draft_flags(monkeypatch, tmp_path):
    from ignition.preparation import rank_group
    from hyperflare_recipes.recipes.glm53 import bootstrap as glm_bootstrap
    from hyperflare_recipes.recipes.glm53 import frontend as glm_frontend
    from hyperflare_recipes.recipes.glm53 import recipe as glm_recipe

    captured = {}
    monkeypatch.setattr(glm_frontend, "chat_template_asset", lambda snapshot, cache_dir=None: None)
    monkeypatch.setattr(glm_recipe, "common_preparation_kwargs", lambda plan, **kw: {"parameters": plan.parameters})
    monkeypatch.setattr(
        rank_group,
        "prepare_group",
        lambda snapshot, config, fn, **kw: captured.setdefault("config", config),
    )

    def make_plan(*, world_size, params):
        return SimpleNamespace(
            world_size=world_size,
            gpus=(SimpleNamespace(capability=(12, 1)),) * world_size,
            minimum_pages=None,
            parameters=params,
            speculation=None,
            hub_cache=None,
            checkpoint=None,
        )

    base = glm_bootstrap.PreparationConfig().parameters
    # Default at TP2 keeps expand_expert_scales off.
    captured.clear()
    glm_recipe.prepare(tmp_path, make_plan(world_size=2, params=base), compile_forwards=False, kernel_cache=None, progress=None)
    assert captured["config"].expand_expert_scales is False
    assert captured["config"].parameters.nvfp4_draft_head is False
    assert captured["config"].parameters.nvfp4_draft_proj is False

    # Opt-in at TP2 enables all three flags.
    enabled = replace(base, expand_expert_scales=True, nvfp4_draft_head=True, nvfp4_draft_proj=True)
    captured.clear()
    glm_recipe.prepare(tmp_path, make_plan(world_size=2, params=enabled), compile_forwards=False, kernel_cache=None, progress=None)
    assert captured["config"].expand_expert_scales is True
    assert captured["config"].parameters.nvfp4_draft_head is True
    assert captured["config"].parameters.nvfp4_draft_proj is True

    # Default at TP4 automatically expands expert scales.
    captured.clear()
    glm_recipe.prepare(tmp_path, make_plan(world_size=4, params=base), compile_forwards=False, kernel_cache=None, progress=None)
    assert captured["config"].expand_expert_scales is True
