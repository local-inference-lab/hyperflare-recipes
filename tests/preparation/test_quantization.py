# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the shared ModelOpt NVFP4 quantization_config parser."""

import pytest

from hyperflare_recipes.components.modelopt import matches_pattern, modelopt_nvfp4_layers
from hyperflare_recipes.recipes.gemma4.config import ModelConfig, _candidate_linear_names
from hyperflare_recipes.recipes.muse_glimmer_nvfp4.config import ModelConfig as GlimmerModelConfig
from tests.recipes.test_gemma4 import _dense_31b_raw

NVFP4_ENTRY = {"quant_algo": "NVFP4", "group_size": 16}
GLIMMER_LAYERS = 52
GLIMMER_LAYER_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.gate_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
GLIMMER_VISION_CANDIDATES = (
    "model.vision_tower.blocks.0.attn.qkv",
    "model.vision_tower.blocks.0.mlp.fc1",
    "model.vision_adapter.fc1",
    "model.vision_adapter.fc2",
    "model.vision_projection",
)


def _modelopt_group(*, input_activations=True):
    spec = {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16}
    group = {"weights": dict(spec), "targets": ["Linear"]}
    if input_activations:
        group["input_activations"] = dict(spec)
    return group


def _glimmer_raw(*, input_activations=True):
    # Quantization and text geometry of original-el8/Muse-Glimmer-30B-NVFP4 @ b47e1e9f.
    return {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": 202048,
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": GLIMMER_LAYERS,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "hidden_activation": "silu",
            "rms_norm_eps": 1e-05,
            "post_norm_eps": 1e-08,
            "tie_word_embeddings": False,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "attention_bias": False,
            "sliding_window": 2048,
            "final_logit_softcapping": 20.0,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 13,
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
        },
        "quantization_config": {
            "config_groups": {"group_0": _modelopt_group(input_activations=input_activations)},
            "ignore": ["lm_head", "model.vision_adapter*", "model.vision_projection", "model.vision_tower*"],
            "quant_algo": "NVFP4",
            "producer": {"name": "modelopt", "version": "0.47.0.dev48+g41b18a856"},
            "quant_method": "modelopt",
        },
    }


def _glimmer_candidates():
    names = ["lm_head", *GLIMMER_VISION_CANDIDATES]
    for index in range(GLIMMER_LAYERS):
        names.extend(f"model.language_model.layers.{index}.{proj}" for proj in GLIMMER_LAYER_PROJECTIONS)
    return names


def test_matches_pattern_glob_and_regex():
    assert matches_pattern("model.vision_tower.blocks.0.attn.qkv", "model.vision_tower*")
    assert not matches_pattern("model.language_model.layers.0.mlp.up_proj", "model.vision_tower*")
    assert matches_pattern("lm_head", "lm_head")
    assert not matches_pattern("lm_head.weight", "lm_head")
    assert matches_pattern("model.language_model.layers.12.self_attn.q_proj", r"re:layers\.1\d\.self_attn")
    assert not matches_pattern("model.language_model.layers.2.self_attn.q_proj", r"re:layers\.1\d\.self_attn")


def test_glimmer_config_keeps_every_text_projection_and_drops_ignored_names():
    candidates = _glimmer_candidates()
    layers = modelopt_nvfp4_layers(_glimmer_raw(), candidates)

    # The fixture passes lm_head and five vision names alongside 8 x 52 text projections; the
    # checkpoint's ignore globs remove lm_head and the vision names.
    ignored = 1 + len(GLIMMER_VISION_CANDIDATES)
    assert len(candidates) == GLIMMER_LAYERS * len(GLIMMER_LAYER_PROJECTIONS) + ignored
    assert len(layers) == len(candidates) - ignored == 416
    assert "lm_head" not in layers
    assert not any(name.startswith("model.vision_") for name in layers)
    assert all(name.startswith("model.language_model.layers.") for name in layers)
    assert set(layers) == set(candidates[ignored:])
    assert all(entry == NVFP4_ENTRY for entry in layers.values())
    assert list(layers) == candidates[ignored:]


def test_gemma_dense_config_keeps_only_the_mlp_projections():
    # Dense 31B NVFP4 checkpoints ignore lm_head, embeddings, attention, and vision; the three MLP
    # projections of each of the 60 layers remain as NVFP4 group-16 entries.
    raw = _dense_31b_raw(nvfp4=True)
    layers = modelopt_nvfp4_layers(raw, _candidate_linear_names(ModelConfig.from_dict(raw)))
    expected = {
        f"model.language_model.layers.{index}.mlp.{proj}": NVFP4_ENTRY
        for index in range(60)
        for proj in ("gate_proj", "up_proj", "down_proj")
    }
    assert layers == expected
    assert len(layers) == 60 * 3 == 180
    assert "model.language_model.layers.0.self_attn.q_proj" not in layers
    assert "lm_head" not in layers


def test_weight_only_group_returns_layer_map():
    candidates = _glimmer_candidates()
    ignored = 1 + len(GLIMMER_VISION_CANDIDATES)
    layers = modelopt_nvfp4_layers(_glimmer_raw(input_activations=False), candidates)
    assert layers == {name: NVFP4_ENTRY for name in candidates[ignored:]}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda g: g.pop("input_activations"),
        lambda g: g["input_activations"].__setitem__("num_bits", 8),
        lambda g: g["input_activations"].__setitem__("type", "int"),
        lambda g: g["input_activations"].__setitem__("dynamic", True),
        lambda g: g["input_activations"].__setitem__("group_size", 32),
    ],
)
def test_glimmer_model_config_requires_static_nvfp4_input_activations(mutate, monkeypatch):
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("layer map must not be built when input_activations is invalid")

    monkeypatch.setattr("hyperflare_recipes.recipes.muse_glimmer_nvfp4.config.modelopt_nvfp4_layers", fail_if_called)
    raw = _glimmer_raw()
    mutate(raw["quantization_config"]["config_groups"]["group_0"])
    with pytest.raises(ValueError, match="input_activations"):
        GlimmerModelConfig.from_dict(raw)
    assert not called


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda q: q.__setitem__("quant_algo", "FP8"), "expected modelopt NVFP4"),
        (lambda q: q.__setitem__("config_groups", {}), "config_groups.group_0"),
        (lambda q: q["config_groups"]["group_0"]["weights"].__setitem__("num_bits", 8), "weights"),
        (lambda q: q["config_groups"]["group_0"]["weights"].__setitem__("group_size", 32), "weights"),
        (lambda q: q.__setitem__("ignore", "lm_head"), "ignore list"),
        (lambda q: q.__setitem__("ignore", ["lm_head", 3]), "ignore list"),
    ],
)
def test_malformed_blocks_are_rejected(mutate, message):
    raw = _glimmer_raw()
    mutate(raw["quantization_config"])
    with pytest.raises(ValueError, match=message):
        modelopt_nvfp4_layers(raw, _glimmer_candidates())
