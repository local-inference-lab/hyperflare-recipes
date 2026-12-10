# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Qwen3.8 / Qwen4-35B opt-in --kv-cache-format nvfp4_4o6kv."""

from __future__ import annotations

import copy
import json
import pickle
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from google.protobuf.json_format import ParseDict
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as wire

from hyperflare_recipes.fixtures.qsa import QSABenchmarkInputs
from hyperflare_recipes.recipes import ResolvedModel, recipes
from hyperflare_recipes.recipes.qwen38 import bootstrap
from hyperflare_recipes.recipes.qwen38 import contract as qwen38_contract
from hyperflare_recipes.recipes.qwen38 import draft_config as qwen38_draft_config
from hyperflare_recipes.recipes.qwen38 import recipe as qwen38_recipe
from hyperflare_recipes.recipes.qwen38.attention import NVFP4QSAState, PreparedAttention, QSAState
from hyperflare_recipes.recipes.qwen38.draft_config import draft_spec
from hyperflare_recipes.recipes.qwen38.export import disposable_ranges
from hyperflare_recipes.recipes.qwen38.geometry import (
    QWEN4_35B_GEOMETRY,
    QWEN38_GEOMETRY,
    nvfp4_kv_page_layer_savings,
)
from hyperflare_recipes.recipes.qwen38.recipe import (
    QWEN4_35B_RECIPE,
    RECIPE,
    Qwen38Checkpoint,
    inspect_replacement,
)
from hyperflare_recipes.recipes.qwen38.state import HybridStateLayout, HybridStatePool
from tests.cli.test_planning import derive, gpu


def _nvfp4_kv_supported() -> bool:
    """Whether the installed flashinfer/b12x accepts the 64-token `nvfp4_4o6kv` QSA KV format."""
    from hyperflare_recipes.recipes.qwen38.recipe import check_nvfp4_kv_support

    try:
        check_nvfp4_kv_support()
    except ValueError:
        return False
    return True


# Locked installs before local-inference-lab/flashinfer#339 cannot allocate these caches;
# default `fp8` coverage stays unmarked and must pass on every pinned FlashInfer revision.
NVFP4_KV = pytest.mark.skipif(
    not _nvfp4_kv_supported(),
    reason="installed flashinfer/b12x lacks nvfp4_4o6kv QSA KV support (local-inference-lab/flashinfer#339)",
)


def _replacement_config(directory, geometry=QWEN4_35B_GEOMETRY):
    """Write the minimal checkpoint configuration `inspect_replacement()` accepts."""
    (directory / "config.json").write_text(
        json.dumps(
            {
                "architectures": [geometry.architecture],
                "model_type": geometry.model_type,
                "text_config": {
                    "rope_parameters": {
                        "rope_type": "default",
                        "rope_theta": 10_000_000,
                        "partial_rotary_factor": 0.25,
                        "mrope_section": [11, 11, 10],
                        "mrope_interleaved": True,
                    }
                },
            }
        )
    )


def _gpu(index: int, gib: int = 96, capability: tuple[int, int] = (12, 0)):
    return gpu(index, gib, capability=capability)


def _draft_config(geometry, tmp_path):
    draft_dir = tmp_path / f"draft_{geometry.name}"
    draft_dir.mkdir(exist_ok=True)
    expected = draft_spec(geometry).expected
    cfg = {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "layer_types": ["sliding_attention"] * expected["num_hidden_layers"],
        "is_causal": expected.get("is_causal", False),
        "max_position_embeddings": geometry.max_position_embeddings,
        **expected,
    }
    (draft_dir / "config.json").write_text(json.dumps(cfg))
    return qwen38_draft_config.load(draft_dir, geometry=geometry)


@pytest.mark.parametrize(
    "recipe_obj,geometry",
    [(RECIPE, QWEN38_GEOMETRY), (QWEN4_35B_RECIPE, QWEN4_35B_GEOMETRY)],
    ids=["qwen38", "qwen4_35b"],
)
@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("mode", ["plain", "dflash2", "mtp"])
@pytest.mark.parametrize("kv_format", [
    pytest.param("fp8", id="fp8"),
    pytest.param("nvfp4_4o6kv", id="nvfp4_4o6kv", marks=NVFP4_KV),
])
def test_rank_costs_match_exact_page_specs_and_state_row_bytes(
    recipe_obj, geometry, world_size, mode, kv_format, tmp_path
):
    model = ResolvedModel(recipe_obj, recipe_obj.checkpoints[0])
    argv = ["export", model.checkpoint.alias, "--kv-cache-format", kv_format]
    if mode == "plain":
        argv.append("--no-mtp")
    elif mode == "dflash2":
        argv.extend(["--speculative-method", "dflash2"])
    else:
        argv.extend(["--speculative-method", "mtp"])
    args = parse_args(argv, recipes=recipes())
    params = preparation.resolve_parameters(model, args)
    gpus = tuple(_gpu(i, gib=120) for i in range(world_size))
    plan = derive(model=recipe_obj, gpus=gpus, selected=tuple(range(world_size)), parameters=params)

    kv_heads = max(1, geometry.num_key_value_heads // world_size)
    has_mtp = mode == "mtp"
    draft_cfg = _draft_config(geometry, tmp_path) if mode == "dflash2" else None
    speculative_tokens = 0 if mode == "plain" else 7

    # Exact page_bytes match against QSAState allocations across all paged QSA layers.
    page_layers = (*geometry.qsa_layers, *((geometry.mtp_layer_idx,) if has_mtp else ()))
    cache = {
        layer: QSAState.allocate(
            pages=1,
            slots=2,
            device=torch.device("cpu"),
            draft_tokens=speculative_tokens,
            kv_heads=kv_heads,
            kv_format=kv_format,
        )
        for layer in page_layers
    }
    expected_page_bytes = sum(state.page_bytes for state in cache.values())
    assert plan.costs.page_bytes == expected_page_bytes

    # Exact state_row_bytes match against HybridStateLayout.build(...).row_bytes.
    layout = HybridStateLayout.build(
        speculative_tokens=speculative_tokens,
        world_size=world_size,
        draft_config=draft_cfg,
        geometry=geometry,
        kv_cache_format=kv_format,
    )
    assert plan.costs.state_row_bytes == layout.row_bytes
    assert layout.row_bytes % 256 == 0

    if mode == "dflash2":
        # DFlash2 draft context ring must remain untouched (FP8).
        dflash_regions = [r for r in layout.regions if r.name.startswith("draft") and r.name.endswith((".key", ".value"))]
        assert dflash_regions
        assert all(r.dtype == torch.float8_e4m3fn for r in dflash_regions)

    if kv_format == "nvfp4_4o6kv":
        # Check exact delta vs FP8.
        per_layer = nvfp4_kv_page_layer_savings(geometry, world_size)
        assert per_layer == (28_672 if world_size == 1 else 14_336)
        fp8_plan = derive(
            model=recipe_obj,
            gpus=gpus,
            selected=tuple(range(world_size)),
            parameters=replace(params, kv_cache_format="fp8"),
        )
        assert fp8_plan.costs.page_bytes - plan.costs.page_bytes == len(page_layers) * per_layer
        expected_state_delta = (len(geometry.qsa_layers) + (2 if has_mtp else 0)) * per_layer
        assert fp8_plan.costs.state_row_bytes - plan.costs.state_row_bytes == expected_state_delta
        assert plan.pages > fp8_plan.pages


@NVFP4_KV
def test_cli_default_is_fp8_and_parameters_are_picklable_and_compatible(tmp_path):
    sidecar = tmp_path / "steer.safetensors"
    sidecar.write_bytes(b"")
    model = ResolvedModel(QWEN4_35B_RECIPE, QWEN4_35B_RECIPE.checkpoints[0])
    default_args = parse_args(["export", model.checkpoint.alias], recipes=recipes())
    default_params = preparation.resolve_parameters(model, default_args)
    assert default_params.kv_cache_format == "fp8"

    nvfp4_args = parse_args(
        [
            "export",
            model.checkpoint.alias,
            "--speculative-method",
            "dflash2",
            "--kv-cache-format",
            "nvfp4_4o6kv",
            "--steering-sidecar",
            str(sidecar),
        ],
        recipes=recipes(),
    )
    nvfp4_params = preparation.resolve_parameters(model, nvfp4_args)
    assert nvfp4_params.kv_cache_format == "nvfp4_4o6kv"
    assert nvfp4_params.steering_sidecar == str(sidecar)
    plan = derive(model=QWEN4_35B_RECIPE, gpus=(_gpu(0, gib=32),), selected=(0,), parameters=nvfp4_params)
    assert plan.parameters.kv_cache_format == "nvfp4_4o6kv"
    assert plan.to_dict()["kv_cache_format"] == "nvfp4_4o6kv"
    assert pickle.loads(pickle.dumps(plan.parameters)) == plan.parameters
    assert copy.deepcopy(plan.parameters) == plan.parameters
    assert isinstance(hash(plan.parameters), int)

    # PreparationConfig accepts nvfp4_4o6kv with exact reduced minimum_snapshot.
    cfg = bootstrap.PreparationConfig(
        parameters=nvfp4_params,
        draft_snapshot=tmp_path,
        geometry=QWEN4_35B_GEOMETRY,
        snapshot_budget_bytes=plan.costs.state_row_bytes,
    )
    assert cfg.kv_cache_format == "nvfp4_4o6kv"


@NVFP4_KV
def test_validate_fails_closed_on_unsupported_format_arch_calibrated_scales_and_b12x(monkeypatch, tmp_path):
    model = ResolvedModel(QWEN4_35B_RECIPE, QWEN4_35B_RECIPE.checkpoints[0])
    args = parse_args(
        ["export", model.checkpoint.alias, "--speculative-method", "dflash2", "--kv-cache-format", "nvfp4_4o6kv"],
        recipes=recipes(),
    )
    nvfp4_params = preparation.resolve_parameters(model, args)

    # 1. Bogus format fails closed.
    with pytest.raises(UsageError, match="--kv-cache-format"):
        derive(
            model=QWEN4_35B_RECIPE,
            gpus=(_gpu(0),),
            selected=(0,),
            parameters=replace(nvfp4_params, kv_cache_format="bogus"),
        )

    # 2. Non-SM120/SM121 fails closed.
    with pytest.raises(UsageError, match="SM120/121"):
        derive(
            model=QWEN4_35B_RECIPE,
            gpus=(_gpu(0, capability=(10, 3)),),
            selected=(0,),
            parameters=nvfp4_params,
        )

    # 3. SM121 (GB10) is accepted.
    gb10_plan = derive(
        model=QWEN4_35B_RECIPE,
        gpus=(_gpu(0, capability=(12, 1)),),
        selected=(0,),
        parameters=nvfp4_params,
    )
    assert gb10_plan.parameters.kv_cache_format == "nvfp4_4o6kv"

    # 4. Calibrated FP8 k_scale/v_scale checkpoint fails closed via inspect_replacement + validate().
    _replacement_config(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.language_model.layers.3.self_attn.k_proj.k_scale": "model-00001.safetensors",
                    "model.language_model.layers.3.self_attn.v_proj.v_scale": "model-00001.safetensors",
                }
            }
        )
    )
    inspected = inspect_replacement(tmp_path, QWEN4_35B_RECIPE.checkpoints[0])
    assert isinstance(inspected, Qwen38Checkpoint)
    assert inspected.has_calibrated_kv_scales is True
    with pytest.raises(UsageError, match="k_scale/v_scale"):
        derive(
            model=replace(QWEN4_35B_RECIPE, checkpoints=(inspected,)),
            gpus=(_gpu(0),),
            selected=(0,),
            parameters=nvfp4_params,
        )

    # 5. Missing b12x format support fails closed during planning without binding a GPU device.
    from b12x.attention import paged_kv_write, qsa

    def no_device_plan(caps):
        raise AssertionError("planning must not run the device-bound paged_kv_write plan")

    monkeypatch.setattr(paged_kv_write, "plan", no_device_plan)
    with monkeypatch.context() as patch:

        def reject_format(**caps):
            raise TypeError("cache_requirements() got an unexpected keyword argument 'kv_format'")

        patch.setattr(qsa, "cache_requirements", reject_format)
        with pytest.raises(UsageError, match="--kv-cache-format nvfp4_4o6kv"):
            derive(model=QWEN4_35B_RECIPE, gpus=(_gpu(0),), selected=(0,), parameters=nvfp4_params)

    # 6. A b12x geometry that omits the NVFP4 scale planes fails closed.
    def reject_scale_pages(requirements):
        raise ValueError("QSA geometry lacks NVFP4 (4o6kv) page scale fields: main_scale_dtype")

    with monkeypatch.context() as patch:
        patch.setattr(qwen38_recipe, "nvfp4_page_scale_shapes", reject_scale_pages)
        with pytest.raises(UsageError, match="--kv-cache-format nvfp4_4o6kv"):
            derive(model=QWEN4_35B_RECIPE, gpus=(_gpu(0),), selected=(0,), parameters=nvfp4_params)


def test_inspect_replacement_fails_closed_on_unreadable_weight_map(tmp_path):
    _replacement_config(tmp_path)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text('{"weight_map": {')
    with pytest.raises(UsageError, match="weight map"):
        inspect_replacement(tmp_path, QWEN4_35B_RECIPE.checkpoints[0])
    index.write_text('{"weight_map": ["model.language_model.layers.3.self_attn.k_proj.k_scale"]}')
    with pytest.raises(UsageError, match="weight_map must map"):
        inspect_replacement(tmp_path, QWEN4_35B_RECIPE.checkpoints[0])
    # A missing weight map (synthetic fixtures) stays uncalibrated rather than failing preparation.
    index.write_text("{}")
    assert inspect_replacement(tmp_path, QWEN4_35B_RECIPE.checkpoints[0]).has_calibrated_kv_scales is False


@NVFP4_KV
def test_qsa_state_storage_naming_disposable_ranges_and_codec_layout():
    state_fp8 = QSAState.allocate(pages=2, slots=3, device=torch.device("cpu"), kv_heads=2, kv_format="fp8")
    assert state_fp8.main_k_cache.shape == (2, 64, 2, 256)
    assert state_fp8.main_k_cache.dtype == torch.float8_e4m3fn
    assert not hasattr(state_fp8, "main_k_scales")
    assert not hasattr(state_fp8, "main_v_scales")
    assert state_fp8.page_bytes == 69_632

    state_nv4 = QSAState.allocate(pages=2, slots=3, device=torch.device("cpu"), kv_heads=2, kv_format="nvfp4_4o6kv")
    assert isinstance(state_nv4, NVFP4QSAState)
    assert state_nv4.main_k_cache.shape == (2, 64, 2, 128)
    assert state_nv4.main_k_cache.dtype == torch.uint8
    assert state_nv4.main_v_cache.shape == (2, 64, 2, 128)
    assert state_nv4.main_k_scales is not None and state_nv4.main_k_scales.shape == (2, 64, 2, 16)
    assert state_nv4.main_k_scales.dtype == torch.uint8
    assert state_nv4.main_v_scales is not None and state_nv4.main_v_scales.shape == (2, 64, 2, 16)
    assert state_nv4.compressed_k_cache.shape == (2, 16, 128)
    assert state_nv4.compressed_k_cache.dtype == torch.bfloat16
    assert state_nv4.page_bytes == 40_960
    assert set(state_nv4.qsa_binding_tensors()) == {
        "main_k_cache",
        "main_v_cache",
        "main_k_scales",
        "main_v_scales",
        "compressed_k_cache",
        "raw_k_ring",
        "raw_logical_positions",
        "raw_rope_positions",
        "raw_interval_start_positions",
    }

    allocated = []

    class FakeStorage:
        def device_allocate(self, name, shape, dtype, *, group, maximum, units):
            allocated.append((name, shape, dtype, group, maximum, units))
            return torch.zeros(shape, dtype=dtype)

    resized = state_nv4.resize_pages_for_preparation(
        8, storage=FakeStorage(), prefix="kv-3-", backed_pages=4
    )
    by_name = {name: (shape, dtype, group, maximum, units) for name, shape, dtype, group, maximum, units in allocated}
    assert set(by_name) == {"kv-3-key", "kv-3-value", "kv-3-key-scales", "kv-3-value-scales", "kv-3-selector"}
    assert by_name["kv-3-key"] == ((8, 64, 2, 128), torch.uint8, "KV_PAGES", 8, 4)
    assert by_name["kv-3-value"] == ((8, 64, 2, 128), torch.uint8, "KV_PAGES", 8, 4)
    assert by_name["kv-3-key-scales"] == ((8, 64, 2, 16), torch.uint8, "KV_PAGES", 8, 4)
    assert by_name["kv-3-value-scales"] == ((8, 64, 2, 16), torch.uint8, "KV_PAGES", 8, 4)
    assert by_name["kv-3-selector"] == ((8, 16, 128), torch.bfloat16, "KV_PAGES", 8, 4)

    ranges = disposable_ranges(cache={3: resized})
    scale_ptrs = {resized.main_k_scales.data_ptr(), resized.main_v_scales.data_ptr()}
    assert scale_ptrs.issubset({ptr for ptr, _ in ranges})

    # Verify CodecEncoding.BYTES for NVFP4 vs CodecEncoding.FP8_PAGE_512 for FP8.
    for kv_format in ("fp8", "nvfp4_4o6kv"):
        pool = HybridStatePool.allocate(
            2, torch.device("cpu"), speculative_tokens=0, world_size=1,
            geometry=QWEN4_35B_GEOMETRY, kv_cache_format=kv_format,
        )
        cache = {
            layer: QSAState.allocate(
                pages=2, slots=2, device=torch.device("cpu"), kv_heads=2, kv_format=kv_format,
            )
            for layer in QWEN4_35B_GEOMETRY.qsa_layers
        }
        buffers = {"state_pool": pool.backing}
        regions = [
            c.history_region(
                buffers,
                f"cache.{layer}.{name}",
                getattr(value, name),
                wire.PAGED_KEY_VALUE,
                tokens_per_record=4 if name == "compressed_k_cache" else 1,
            )
            for layer, value in cache.items()
            for name in value.page_field_names
        ]
        parsed = ParseDict(
            qwen38_contract.prepare(
                {}, buffers, pool, page_tokens=64, draft_lag=None, regions=regions,
            ),
            wire.ModelContract(),
        )
        by_buffer = {f.buffer: c.CodecEncoding(f.encoding) for f in parsed.cache.codec_layout.fields if f.buffer != "state_pool"}
        for layer in QWEN4_35B_GEOMETRY.qsa_layers:
            if kv_format == "fp8":
                assert by_buffer[f"cache.{layer}.main_k_cache"] == c.CodecEncoding.FP8_PAGE_512
                assert by_buffer[f"cache.{layer}.main_v_cache"] == c.CodecEncoding.FP8_PAGE_512
                assert f"cache.{layer}.main_k_scales" not in by_buffer
            else:
                assert by_buffer[f"cache.{layer}.main_k_cache"] == c.CodecEncoding.BYTES
                assert by_buffer[f"cache.{layer}.main_v_cache"] == c.CodecEncoding.BYTES
                assert by_buffer[f"cache.{layer}.main_k_scales"] == c.CodecEncoding.BYTES
                assert by_buffer[f"cache.{layer}.main_v_scales"] == c.CodecEncoding.BYTES
            assert by_buffer[f"cache.{layer}.compressed_k_cache"] == c.CodecEncoding.BFLOAT16


@NVFP4_KV
def test_identity_preserves_fp8_and_distinguishes_nvfp4():
    manifest = SimpleNamespace(
        geometry=QWEN4_35B_GEOMETRY,
        headers_sha256="headers-sha",
        metadata_sha256={"config.json": "config-sha"},
    )
    fp8_cfg = bootstrap.PreparationConfig(geometry=QWEN4_35B_GEOMETRY)
    nvfp4_cfg = bootstrap.PreparationConfig(
        parameters=replace(fp8_cfg.parameters, kv_cache_format="nvfp4_4o6kv"),
        geometry=QWEN4_35B_GEOMETRY,
    )
    fp8_id = bootstrap._identity(manifest, 1, config=fp8_cfg)
    nvfp4_id = bootstrap._identity(manifest, 1, config=nvfp4_cfg)
    assert fp8_id != nvfp4_id


_FP8_QSA_FIELDS = (
    "main_k_cache", "main_v_cache", "compressed_k_cache", "raw_k_ring",
    "raw_logical_positions", "raw_rope_positions", "raw_interval_start_positions",
)


def _benchmark_caps(**overrides):
    from b12x.attention import qsa

    fields = {
        "device": "cuda:0", "max_batch": 1, "kv_dtype": torch.uint8, "max_raw_state_slots": 2,
        "max_q_rows": 4, "max_seq_len": 256, "num_main_cache_pages": 8,
        "num_compressed_cache_pages": 8, "main_page_size": 64, "compressed_page_size": 16,
        "max_speculative_tokens": 0, "position_axes": 3, "q_heads": 24, "kv_heads": 2,
        "mrope_sections": (11, 11, 10), "mrope_interleaved": True,
    }
    fields.update(overrides)
    return qsa.Caps(**fields)


def _benchmark_inputs(state, caps):
    binding = {
        **state.qsa_binding_tensors(),
        "main_block_table": torch.full((1, 4), -1, dtype=torch.int32),
        "compressed_block_table": torch.full((1, 4), -1, dtype=torch.int32),
        "raw_state_slot_ids": torch.full((1,), -1, dtype=torch.int64),
        "index_q_norm_weight": torch.ones(128, dtype=torch.float32),
        "index_k_norm_weight": torch.ones(128, dtype=torch.float32),
        "rope_cos": torch.ones(256, 32, dtype=torch.float32),
        "rope_sin": torch.zeros(256, 32, dtype=torch.float32),
        "output": torch.empty(4, 24, 256, dtype=torch.bfloat16),
        "selected_positions": torch.full((4, 2051), -1, dtype=torch.int32),
    }
    dynamic = {
        "query": torch.empty(4, 24, 256, dtype=torch.bfloat16),
        "index_query": torch.empty(4, 4, 128, dtype=torch.bfloat16),
        "raw_index_key": torch.empty(4, 128, dtype=torch.bfloat16),
        "request_ids": torch.full((4,), -1, dtype=torch.int64),
        "query_positions": torch.full((4,), -1, dtype=torch.int64),
        "rope_positions": torch.full((4, 3), -1, dtype=torch.int64),
        "sequence_lengths": torch.zeros(1, dtype=torch.int32),
        "query_start_loc": torch.zeros(2, dtype=torch.int32),
        "num_accepted_tokens": torch.zeros(1, dtype=torch.int32),
        "is_prefilling": torch.zeros(1, dtype=torch.bool),
    }
    return QSABenchmarkInputs(caps, binding, dynamic, max_history_pages=2)


def test_fp8_qsa_state_binding_and_benchmark_inputs_expose_only_fp8_tensors():
    state = QSAState.allocate(pages=2, slots=3, device=torch.device("cpu"), kv_heads=2, kv_format="fp8")
    assert set(state.__dataclass_fields__) == set(_FP8_QSA_FIELDS)
    assert set(state.qsa_binding_tensors()) == set(_FP8_QSA_FIELDS)
    assert all(isinstance(value, torch.Tensor) for value in state.qsa_binding_tensors().values())
    assert not hasattr(state, "main_k_scales") and not hasattr(state, "main_v_scales")
    assert state.kv_format == "fp8"
    assert state.page_field_names == ("main_k_cache", "main_v_cache", "compressed_k_cache")

    bench = _benchmark_inputs(state, _benchmark_caps(kv_dtype=torch.float8_e4m3fn))
    assert set(bench.binding) == set(_FP8_QSA_FIELDS) | {
        "main_block_table", "compressed_block_table", "raw_state_slot_ids",
        "index_q_norm_weight", "index_k_norm_weight", "rope_cos", "rope_sin",
        "output", "selected_positions",
    }
    assert all(isinstance(value, torch.Tensor) for value in bench.binding.values())
    assert bench.binding["main_k_cache"].dtype == torch.float8_e4m3fn
    assert bench.binding["main_k_cache"].shape == (3, 64, 2, 256)


@NVFP4_KV
def test_qsa_benchmark_inputs_initializes_nvfp4_caches_and_finite_scales():
    state = QSAState.allocate(pages=1, slots=2, device=torch.device("cpu"), kv_heads=2, kv_format="nvfp4_4o6kv")
    bench = _benchmark_inputs(state, _benchmark_caps(kv_format="nvfp4_4o6kv"))
    assert bench.binding["main_k_cache"].shape == (3, 64, 2, 128)
    assert bench.binding["main_k_scales"].shape == (3, 64, 2, 16)
    assert bench.binding["main_v_scales"].shape == (3, 64, 2, 16)
    for name in ("main_k_scales", "main_v_scales"):
        decoded = bench.binding[name].view(torch.float8_e4m3fn).float()
        assert torch.isfinite(decoded).all()
        assert (decoded > 0).all()


@NVFP4_KV
def test_prepared_attention_disables_fused_mrope_write_and_passes_nvfp4_scales(monkeypatch):
    from b12x.attention import paged_kv_write

    state = QSAState.allocate(pages=2, slots=2, device=torch.device("cpu"), kv_heads=2, kv_format="nvfp4_4o6kv")
    attn = object.__new__(PreparedAttention)
    attn.kv_format = "nvfp4_4o6kv"
    attn.nvfp4_kv = True
    attn.state = state
    attn.writer = object()
    attn.constants = {}
    assert attn._can_fuse_mrope_kv_write(torch.zeros((4, 1024), dtype=torch.bfloat16), SimpleNamespace()) is False

    calls = []
    monkeypatch.setattr(paged_kv_write, "run", lambda plan, **kwargs: calls.append((plan, kwargs)))
    key = torch.zeros((4, 2, 256), dtype=torch.bfloat16)
    val = torch.zeros((4, 2, 256), dtype=torch.bfloat16)
    slots = torch.zeros((4,), dtype=torch.int64)
    attn._run_kv_write_runtime(key, val, slots)
    assert len(calls) == 1
    plan, kwargs = calls[0]
    assert plan is attn.writer
    assert kwargs["k_scales"] is state.main_k_scales
    assert kwargs["v_scales"] is state.main_v_scales
    assert "k_scale" not in kwargs and "v_scale" not in kwargs
