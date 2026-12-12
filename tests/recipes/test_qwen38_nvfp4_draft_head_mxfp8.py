# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for --draft-head-quantization nvfp4 on native MXFP8 lm_head Qwen checkpoints."""

from __future__ import annotations

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext

from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.recipe import (
    QWEN4_35B_RECIPE,
    RECIPE,
    Qwen38Checkpoint,
    _nvfp4_draft_head_bytes,
)


@pytest.mark.parametrize(
    ("recipe", "geometry"),
    [(QWEN4_35B_RECIPE, QWEN4_35B_GEOMETRY), (RECIPE, QWEN38_GEOMETRY)],
)
def test_qwen38_nvfp4_draft_head_validation_and_byte_accounting(monkeypatch, recipe, geometry):
    from hyperflare_recipes.recipes.qwen38 import bootstrap

    base_ckpt = recipe.checkpoints[0]
    mxfp8_ckpt = Qwen38Checkpoint(
        **{f: getattr(base_ckpt, f) for f in base_ckpt.__dataclass_fields__},
        mxfp8_lm_head=True,
    )
    bf16_ckpt = Qwen38Checkpoint(
        **{f: getattr(base_ckpt, f) for f in base_ckpt.__dataclass_fields__},
        mxfp8_lm_head=False,
    )
    base_dflash = replace(
        recipe.parameters,
        speculation=replace(recipe.parameters.speculation, method="dflash2", draft_tokens=7),
    )
    nvfp4_params = replace(
        base_dflash,
        draft_quantization=replace(base_dflash.draft_quantization, draft_head_quantization="nvfp4"),
    )
    mxfp8_params = replace(
        base_dflash,
        draft_quantization=replace(base_dflash.draft_quantization, draft_head_quantization="mxfp8"),
    )
    ctx_mxfp8 = ParameterContext(
        recipe=recipe,
        checkpoint=mxfp8_ckpt,
        alias=mxfp8_ckpt.alias,
        root=nvfp4_params,
        gpus=(),
        world_size=1,
    )

    nvfp4_params.validate(ctx_mxfp8)
    nvfp4_params.validate(replace(ctx_mxfp8, checkpoint=bf16_ckpt))
    with pytest.raises(UsageError, match="--draft-head-quantization mxfp8 requires BF16"):
        mxfp8_params.validate(replace(ctx_mxfp8, root=mxfp8_params))

    for ckpt in (mxfp8_ckpt, bf16_ckpt):
        for ws in (1, 2, 4):
            got = recipe.weights_bytes(ckpt, ws, nvfp4_params)
            base_w = recipe.weights_bytes(ckpt, ws, base_dflash)
            assert got == base_w + _nvfp4_draft_head_bytes(geometry, ws)

    # Qwen4-35B TP1 [248320, 2048]: 248320*1024 + 248320*128 + 4 = 286,064,644 B (272.81 MiB).
    assert _nvfp4_draft_head_bytes(QWEN4_35B_GEOMETRY, 1) == 286_064_644

    # bootstrap.prepare_model still rejects mxfp8 draft head conversion before weight loading.
    load_called = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda _dev: None)
    monkeypatch.setattr(
        bootstrap,
        "inspect_qwen38_checkpoint",
        lambda _snap: SimpleNamespace(
            geometry=geometry,
            quantized_layers={"lm_head": {"quant_algo": "MXFP8", "group_size": 32}},
        ),
    )
    monkeypatch.setattr(
        bootstrap.ModelWeights,
        "load",
        classmethod(lambda cls, *a, **kw: load_called.append(True)),
    )
    cfg = bootstrap.PreparationConfig(
        parameters=mxfp8_params,
        geometry=geometry,
        draft_snapshot="/tmp/fake-draft",
        snapshot_budget_bytes=256 << 20,
    )
    with pytest.raises(ValueError, match="MXFP8 draft head conversion requires BF16"):
        bootstrap.prepare_model("/tmp/fake-snap", cfg)
    assert load_called == []


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_nvfp4_draft_head_bf16_parity_and_mxfp8_declared_bytes():
    from b12x.gemm.blockscaled import NVFP4LinearWeight, pack_weight
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch
    from hyperflare_recipes.components.vocabulary import nvfp4_draft_head, nvfp4_draft_projection

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(4242)
    mini_geom = replace(QWEN4_35B_GEOMETRY, vocab_size=512, hidden_size=256)
    bf16 = torch.randn(
        (mini_geom.vocab_size, mini_geom.hidden_size),
        generator=gen,
        device=device,
        dtype=torch.bfloat16,
    )
    bf16_via_head = nvfp4_draft_head(bf16)
    bf16_via_proj = nvfp4_draft_projection(bf16)
    assert torch.equal(bf16_via_head.values, bf16_via_proj.values)
    assert torch.equal(bf16_via_head.scale_mma, bf16_via_proj.scale_mma)
    assert torch.equal(bf16_via_head.global_scale, bf16_via_proj.global_scale)

    mx_rows = quantize_mxfp8_rows_torch(bf16)
    mx_weight = pack_weight(
        mx_rows.values,
        mx_rows.scale_rows.view(torch.uint8).reshape(mini_geom.vocab_size, mini_geom.hidden_size // 32),
        recipe="mxfp8",
    )
    nv_head = nvfp4_draft_projection(mx_weight)
    assert isinstance(nv_head, NVFP4LinearWeight)
    actual_bytes = nv_head.values.nbytes + nv_head.scale_mma.nbytes + nv_head.global_scale.nbytes
    assert actual_bytes == _nvfp4_draft_head_bytes(mini_geom, 1)
