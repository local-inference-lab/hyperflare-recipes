# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Qwen3.8 / Qwen4-35B-A3B online CSF expert scale compression."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch

from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from hyperflare_recipes.parameters import (
    ExpertScaleCompressionParameters,
    TieredMoeOffloadParameters,
)
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig, _identity
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import PLE_PREFIX
from hyperflare_recipes.recipes.qwen38.decoder import ModelWeights
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.recipe import (
    QWEN4_35B_RECIPE,
    RECIPE,
    inspect_replacement,
)
from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader


def _gpu(capability=(12, 0), gib=96):
    return planning.Gpu(0, "GPU", "GPU-0", gib << 30, (gib - 2) << 30, capability)


def _replacement_dir(
    directory,
    *,
    geometry,
    quant_algo=None,
    weight_scale_encoding=None,
    ple_fp8=True,
    override_layer=None,
    empty_qlayers=False,
):
    if empty_qlayers:
        qlayers = {}
    else:
        qlayers = {}
        for layer in range(geometry.num_hidden_layers):
            entry = {"quant_algo": quant_algo}
            if weight_scale_encoding is not None:
                entry["weight_scale_encoding"] = weight_scale_encoding
            qlayers[f"model.language_model.layers.{layer}.mlp.experts"] = entry
        if override_layer is not None:
            layer_idx, override_entry = override_layer
            qlayers[f"model.language_model.layers.{layer_idx}.mlp.experts"] = override_entry
        if ple_fp8:
            qlayers[f"{PLE_PREFIX}.ngram_embedding"] = {"quant_algo": "FP8"}
    cfg = {
        "architectures": [geometry.architecture],
        "model_type": geometry.model_type,
        "text_config": {
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
        },
        "quantization_config": {"quantized_layers": qlayers},
    }
    directory.joinpath("config.json").write_text(json.dumps(cfg))
    return directory


@pytest.mark.parametrize("recipe", [RECIPE, QWEN4_35B_RECIPE])
def test_default_csf_checkpoints_avoid_expansion_bytes_when_csf_enabled(recipe):
    checkpoint = recipe.checkpoints[0]
    gpu = _gpu((12, 0), gib=192)
    base_params = replace(recipe.parameters, max_concurrency=1)
    native = planning.plan(recipe, checkpoint, (gpu,), selected=(0,), parameters=base_params)
    csf = planning.plan(
        recipe,
        checkpoint,
        (gpu,),
        selected=(0,),
        parameters=replace(base_params, expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf")),
    )
    assert native.parameters.expert_scale_compression.encoding is None
    assert csf.parameters.expert_scale_compression.encoding == "csf"
    assert csf.to_dict()["expert_scale_compression"] == "csf"
    assert native.weights_bytes - csf.weights_bytes == checkpoint.expansion_bytes


@pytest.mark.parametrize("quant_algo", ["NVFP4", "W4A16_NVFP4"])
def test_inspect_replacement_computes_csf_budget_for_uncompressed_nvfp4(tmp_path, quant_algo):
    base = QWEN4_35B_RECIPE.checkpoints[0]
    ckpt_dir = tmp_path / quant_algo.lower()
    ckpt_dir.mkdir()
    _replacement_dir(ckpt_dir, geometry=QWEN4_35B_GEOMETRY, quant_algo=quant_algo)
    replacement = replace(base, stored_bytes=44_000_000_000)
    inspected = inspect_replacement(ckpt_dir, replacement)
    assert inspected is not None
    assert inspected.expansion_bytes == 0
    # 40 layers * 256 experts * 3 * 2048 * 512 / 16 = 2,013,265,920 scale bytes; 40% = 805,306,368.
    assert inspected.scale_compressed_device_bytes == {"csf": inspected.device_bytes - 805_306_368}

    gpu = _gpu((12, 0), gib=96)
    base_params = replace(QWEN4_35B_RECIPE.parameters, max_concurrency=1)
    native_plan = planning.plan(QWEN4_35B_RECIPE, inspected, (gpu,), selected=(0,), parameters=base_params)
    csf_plan = planning.plan(
        QWEN4_35B_RECIPE,
        inspected,
        (gpu,),
        selected=(0,),
        parameters=replace(base_params, expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf")),
    )
    assert native_plan.weights_bytes - csf_plan.weights_bytes == 805_306_368


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("mxfp8", {"quant_algo": "MXFP8"}),
        ("mixed_layers", {"quant_algo": "NVFP4", "override_layer": (17, {"quant_algo": "MXFP4"})}),
        ("empty_qlayers", {"empty_qlayers": True}),
    ],
)
def test_inspect_replacement_fails_closed_for_non_nvfp4_mixed_and_empty_qlayers(tmp_path, name, kwargs):
    base = QWEN4_35B_RECIPE.checkpoints[0]
    ckpt_dir = tmp_path / name
    ckpt_dir.mkdir()
    _replacement_dir(ckpt_dir, geometry=QWEN4_35B_GEOMETRY, **kwargs)
    replacement = replace(base, stored_bytes=44_000_000_000)
    inspected = inspect_replacement(ckpt_dir, replacement)
    assert inspected is not None
    assert inspected.expansion_bytes == 0
    assert inspected.scale_compressed_device_bytes == {}
    with pytest.raises(UsageError, match="does not prepare this scale encoding"):
        planning.plan(
            QWEN4_35B_RECIPE,
            inspected,
            (_gpu((12, 0), gib=96),),
            selected=(0,),
            parameters=replace(
                QWEN4_35B_RECIPE.parameters,
                max_concurrency=1,
                expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
            ),
        )


def test_validate_and_preparation_config_reject_sm103_and_tiered_offload():
    csf_params = replace(
        QWEN4_35B_RECIPE.parameters,
        max_concurrency=1,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
    )
    ctx_sm103 = ParameterContext(
        recipe=QWEN4_35B_RECIPE,
        checkpoint=QWEN4_35B_RECIPE.checkpoints[0],
        world_size=1,
        gpus=(_gpu((10, 3), gib=192),),
    )
    with pytest.raises(UsageError, match="SM120/121"):
        csf_params.validate(ctx_sm103)

    offload_csf = replace(
        csf_params,
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=True),
    )
    ctx_sm120 = ParameterContext(
        recipe=QWEN4_35B_RECIPE,
        checkpoint=QWEN4_35B_RECIPE.checkpoints[0],
        world_size=1,
        gpus=(_gpu((12, 0), gib=32),),
    )
    with pytest.raises(UsageError, match="tiered MoE offload"):
        offload_csf.validate(ctx_sm120)

    with pytest.raises(ValueError, match="tiered MoE offload"):
        PreparationConfig(
            parameters=replace(offload_csf, speculation=None),
            geometry=QWEN4_35B_GEOMETRY,
            snapshot_budget_bytes=256 << 20,
        )

    with pytest.raises(ValueError, match="expert scale compression"):
        PreparationConfig(
            parameters=replace(
                QWEN4_35B_RECIPE.parameters,
                speculation=None,
                expert_scale_compression=ExpertScaleCompressionParameters(encoding="bogus"),
            ),
            geometry=QWEN4_35B_GEOMETRY,
            snapshot_budget_bytes=256 << 20,
        )


def test_model_weights_load_and_loader_init_guards(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    with pytest.raises(ValueError, match="expert_scale_compression must be None or"):
        ModelWeights.load(SimpleNamespace(), torch.device("cuda:0"), expert_scale_compression="bogus")
    with pytest.raises(ValueError, match="SM120/121"):
        ModelWeights.load(SimpleNamespace(), torch.device("cuda:0"), expert_scale_compression="csf")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    with pytest.raises(ValueError, match="tiered MoE offload"):
        ModelWeights.load(
            SimpleNamespace(),
            torch.device("cuda:0"),
            expert_scale_compression="csf",
            tiered_packer=object(),
        )

    with pytest.raises(ValueError, match="None or .csf."):
        QwenWeightLoader(SimpleNamespace(geometry=QWEN4_35B_GEOMETRY), torch.device("cpu"), expert_scale_compression="bogus")


def test_identity_changes_with_expert_scale_compression():
    manifest = SimpleNamespace(headers_sha256="headers", metadata_sha256={"config.json": "cfg"})
    base = PreparationConfig(
        parameters=replace(QWEN4_35B_RECIPE.parameters, speculation=None),
        geometry=QWEN4_35B_GEOMETRY,
        snapshot_budget_bytes=256 << 20,
    )
    csf = PreparationConfig(
        parameters=replace(
            QWEN4_35B_RECIPE.parameters,
            speculation=None,
            expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
        ),
        geometry=QWEN4_35B_GEOMETRY,
        snapshot_budget_bytes=256 << 20,
    )
    assert _identity(manifest, config=base) != _identity(manifest, config=csf)


def test_loader_forwards_scale_compression_and_fails_closed(monkeypatch):
    calls = []

    def make_loader(compression):
        loader = QwenWeightLoader.__new__(QwenWeightLoader)
        loader._require_open = lambda: None
        loader.geometry = QWEN4_35B_GEOMETRY
        loader.shard = SimpleNamespace(world_size=1, partition=lambda n, alignment=1: (0, n))
        loader.force_moe_decode_a16 = False
        loader.expert_scale_compression = compression
        loader.quantization = {}
        loader._sources = {}
        loader.load_fp4_experts = lambda prefixes, **kw: calls.append(("fp4", kw)) or "fp4_result"
        loader.load_nvfp4_experts = lambda prefixes, **kw: calls.append(("nvfp4_csf", kw)) or "csf_result"
        return loader

    scratch = (torch.empty(1), torch.empty(1))
    monkeypatch.setattr("hyperflare_recipes.recipes.qwen38.weights._expert_scale_vectors", lambda *a, **k: ("v",) * 4)

    monkeypatch.setattr("ignition.preparation.quantization.expert_format", lambda q, p: ("nvfp4", "a4"))
    assert make_loader("csf").load_experts(0, expert_ids=(0,), scale_scratch=scratch) == "fp4_result"
    assert calls[-1][0] == "fp4"
    assert calls[-1][1]["scale_compression"] == "csf"
    assert calls[-1][1]["scale_scratch"] is scratch

    # Native mode does not forward scale_scratch into load_fp4_experts (preserves SM103 compatibility).
    assert make_loader(None).load_experts(0, expert_ids=(0,), scale_scratch=scratch) == "fp4_result"
    assert calls[-1][1]["scale_compression"] is None
    assert calls[-1][1]["scale_scratch"] is None

    monkeypatch.setattr("ignition.preparation.quantization.expert_format", lambda q, p: ("nvfp4_csf", "a4"))
    assert make_loader("csf").load_experts(0, expert_ids=(0,), scale_scratch=scratch) == "csf_result"
    assert calls[-1][0] == "nvfp4_csf"
    assert calls[-1][1]["scale_scratch"] is scratch

    # Fail closed if scale_scratch is omitted when CSF compression is requested on on-disk nvfp4_csf.
    with pytest.raises(ValueError, match="scale_scratch"):
        make_loader("csf").load_experts(0, expert_ids=(0,), scale_scratch=None)

    monkeypatch.setattr("ignition.preparation.quantization.expert_format", lambda q, p: ("mxfp4", "a4"))
    with pytest.raises(ValueError, match="NVFP4 routed experts"):
        make_loader("csf").load_experts(0, expert_ids=(0,), scale_scratch=scratch)
