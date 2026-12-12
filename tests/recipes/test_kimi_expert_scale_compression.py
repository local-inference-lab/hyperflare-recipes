# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Kimi K3 and K3.1 native vs CSF expert scale compression."""

from dataclasses import replace
import json
import os
from types import SimpleNamespace

import pytest
import torch

from ignition import planning
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
from hyperflare_recipes.recipes.kimi3.bootstrap import (
    PreparationConfig,
    target_tuning_identity,
)
from hyperflare_recipes.recipes.kimi3.recipe import RECIPE as KIMI3
from hyperflare_recipes.recipes.kimi3.weights import KimiWeightLoader, ModelWeights
from hyperflare_recipes.recipes.kimi31.recipe import RECIPE as KIMI31

NATIVE_SCALE_DELTA = 69_833_904_628


def _sm120_gpus(count: int, gib: int = 256):
    return tuple(
        planning.Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i:04d}", gib << 30, (gib - 2) << 30, (12, 0))
        for i in range(count)
    )


@pytest.mark.parametrize("recipe,checkpoint", [
    pytest.param(recipe, ckpt, id=ckpt.alias)
    for recipe in (KIMI3, KIMI31)
    for ckpt in recipe.checkpoints
])
def test_kimi_default_csf_and_native_scale_memory_budgets(recipe, checkpoint):
    gpus = _sm120_gpus(16)
    base_params = replace(recipe.parameters, max_concurrency=4)
    csf_plan = planning.plan(recipe, checkpoint, gpus, selected=tuple(range(16)), parameters=base_params, reserve_bytes=0)
    native_params = replace(base_params, expert_scale_compression=ExpertScaleCompressionParameters(encoding=None))
    native_plan = planning.plan(
        recipe, checkpoint, gpus, selected=tuple(range(16)), parameters=native_params, reserve_bytes=0
    )

    assert csf_plan.parameters.expert_scale_compression.encoding == "csf"
    assert csf_plan.to_dict()["expert_scale_compression"] == "csf"
    assert native_plan.parameters.expert_scale_compression.encoding is None
    assert native_plan.to_dict()["expert_scale_compression"] is None
    assert native_plan.weights_bytes - csf_plan.weights_bytes == NATIVE_SCALE_DELTA // 16
    assert "expert scales csf" in csf_plan.parameters.status_parts(csf_plan.parameter_context)
    assert "expert scales native" in native_plan.parameters.status_parts(native_plan.parameter_context)
    assert "--expert-scale-compression" in native_plan.parameters.reproduction_args(native_plan.parameter_context)
    assert "native" in native_plan.parameters.reproduction_args(native_plan.parameter_context)


def test_kimi_offload_only_native_matches_csf_resident_weight_estimate():
    ckpt = KIMI31.checkpoints[0]
    gpus = _sm120_gpus(8, gib=96)
    offload_csf = replace(
        KIMI31.parameters,
        max_concurrency=4,
        tiered_moe_offload=replace(KIMI31.parameters.tiered_moe_offload, enabled=True, offload_only=True),
    )
    offload_native = replace(
        offload_csf,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
    )
    plan_csf = planning.plan(KIMI31, ckpt, gpus, selected=tuple(range(8)), parameters=offload_csf, reserve_bytes=0)
    plan_native = planning.plan(KIMI31, ckpt, gpus, selected=tuple(range(8)), parameters=offload_native, reserve_bytes=0)
    w_csf, w_native = plan_csf.weights_bytes, plan_native.weights_bytes
    assert abs(w_native - w_csf) <= 1


def test_preparation_config_and_tuning_identity_track_expert_scale_compression():
    default_cfg = PreparationConfig()
    assert default_cfg.expert_scale_compression == "csf"

    native_cfg = PreparationConfig(
        parameters=replace(
            default_cfg.parameters,
            expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
        )
    )
    assert native_cfg.expert_scale_compression is None

    with pytest.raises(ValueError, match="expert scale compression"):
        PreparationConfig(
            parameters=replace(
                default_cfg.parameters,
                expert_scale_compression=ExpertScaleCompressionParameters(encoding="bogus"),
            )
        )

    cfg = SimpleNamespace(text={"hidden_size": 7168, "num_hidden_layers": 93}, vision={"hidden_size": 1024}, draft=None)
    headers = {"projection": {"shape": [224, 7168], "dtype": "BF16"}}
    csf_id = target_tuning_identity(cfg, headers, 16, expert_scale_compression="csf")
    native_id = target_tuning_identity(cfg, headers, 16, expert_scale_compression=None)
    assert csf_id == "a79c785a1af74005a487917102ebf1487fa5ea65de6607539be14a62ababf6d8"
    assert native_id != csf_id


@pytest.mark.parametrize("ckpt_format", ["mxfp4", "mxfp4_csf"])
@pytest.mark.parametrize("compression", ["csf", None])
def test_kimi_weight_loader_wires_expert_scale_compression_and_scale_scratch(ckpt_format, compression):
    loader = KimiWeightLoader.__new__(KimiWeightLoader)
    loader.device = torch.device("cpu")
    loader.shard = TensorParallelShard(0, 16)
    loader.peers = None
    loader.shared_columns = None
    loader.offload_packer = None
    loader.share_expert_slabs = False
    loader.replicate_routers = False
    loader.online_mxfp8 = False
    loader.online_mxfp8_scope = "all"
    loader.expert_scale_compression = compression
    loader.scale_scratch = None
    loader.config = SimpleNamespace(
        text={
            "first_k_dense_replace": 1,
            "num_experts": 128,
            "num_shared_experts": 1,
            "hidden_size": 512,
            "routed_expert_hidden_size": 256,
            "moe_intermediate_size": 512,
        },
        projection_format=lambda _name: ckpt_format,
    )
    loader._shared_reads = lambda: None
    loader.load_tensor = lambda *_args, **_kwargs: torch.zeros((4,))
    loader.score = lambda *_args, **_kwargs: torch.zeros((4,))
    loader.load_attention = lambda _index: {}
    loader.linear = lambda *_args, **_kwargs: torch.zeros((4, 4))
    loader.mlp = lambda *_args, **_kwargs: {}

    calls = []

    def fake_load_fp4(*args, **kwargs):
        calls.append(("fp4", kwargs))
        return "fp4-experts"

    def fake_load_csf(*args, **kwargs):
        calls.append(("csf", kwargs))
        return "csf-experts"

    loader.load_fp4_experts = fake_load_fp4
    loader.load_mxfp4_csf_experts = fake_load_csf

    out = loader.load_layer(1)
    assert len(calls) == 1
    kind, kwargs = calls[0]
    if ckpt_format == "mxfp4":
        assert kind == "fp4" and out["experts"] == "fp4-experts"
        assert kwargs["scale_compression"] == compression
    else:
        assert kind == "csf" and out["experts"] == "csf-experts"

    if compression == "csf":
        assert loader.scale_scratch is not None and len(loader.scale_scratch) == 2
        assert kwargs["scale_scratch"] is loader.scale_scratch
    else:
        assert loader.scale_scratch is None
        assert kwargs["scale_scratch"] is None


def test_kimi_weight_loader_and_model_weights_reject_invalid_scale_compression():
    with pytest.raises(ValueError, match="None or 'csf'"):
        KimiWeightLoader(
            SimpleNamespace(snapshot=None),
            torch.device("cpu"),
            shard=TensorParallelShard(0, 16),
            expert_scale_compression="bogus",
        )
    with pytest.raises(ValueError, match="None or 'csf'"):
        ModelWeights.load(
            SimpleNamespace(snapshot=None),
            torch.device("cpu"),
            shard=TensorParallelShard(0, 16),
            expert_scale_compression="bogus",
        )


def _write_indexed_safetensors(directory, tensors):
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(directory / shard_name))
    index = {
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
        "weight_map": {name: shard_name for name in tensors},
    }
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    return directory


@pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="CUDA test requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)
def test_mxfp4_csf_native_expansion_matches_native_and_csf_cuda(tmp_path):
    from b12x.quantization import encode_csf_source
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    torch.manual_seed(7)
    num_experts, hidden, inter = 4, 256, 256
    prefixes = tuple(f"experts.{e}" for e in range(num_experts))

    native_tensors = {}
    csf_tensors = {}
    for proj, rows, cols in (("w1", inter, hidden), ("w3", inter, hidden), ("w2", hidden, inter)):
        packed = torch.randint(0, 256, (num_experts, rows, cols // 2), dtype=torch.uint8)
        scales = torch.randint(120, 132, (num_experts, rows, cols // 32), dtype=torch.uint8)
        csf_src = encode_csf_source(scales.to(device), quantization="mxfp4")
        fixed, exc = csf_src.components
        starts = csf_src.starts.cpu()
        fixed_cpu, exc_cpu = fixed.cpu(), exc.cpu()
        for e, prefix in enumerate(prefixes):
            native_tensors[f"{prefix}.{proj}.weight_packed"] = packed[e].contiguous()
            native_tensors[f"{prefix}.{proj}.weight_scale"] = scales[e].contiguous()
            csf_tensors[f"{prefix}.{proj}.weight_packed"] = packed[e].contiguous()
            csf_tensors[f"{prefix}.{proj}.weight_scale.mxfp4_csf_fixed"] = fixed_cpu[e].reshape(-1).contiguous()
            lo, hi = int(starts[e].item()), int(starts[e + 1].item())
            csf_tensors[f"{prefix}.{proj}.weight_scale.mxfp4_csf_exceptions"] = exc_cpu[lo:hi].contiguous()

    native_dir = _write_indexed_safetensors(tmp_path / "native", native_tensors)
    csf_dir = _write_indexed_safetensors(tmp_path / "csf", csf_tensors)
    native_manifest = inspect_indexed_checkpoint(native_dir)
    csf_manifest = inspect_indexed_checkpoint(csf_dir)

    scratch = (
        torch.empty((num_experts, (2 * inter + 255) // 256 * 256, (hidden // 32 + 7) // 8 * 8), dtype=torch.uint8, device=device),
        torch.empty((num_experts, (hidden + 255) // 256 * 256, (inter // 32 + 7) // 8 * 8), dtype=torch.uint8, device=device),
    )

    with DirectWeightLoader(native_manifest, device) as loader:
        native_from_native = loader.load_fp4_experts(
            prefixes, hidden_size=hidden, intermediate_size=inter, format="mxfp4",
            activation_mode="a16", projection_names=("w1", "w3", "w2"),
            weight_name="weight_packed", activation="situ", w13_layout="w31",
            scale_compression=None, scale_scratch=None,
        )
        csf_from_native = loader.load_fp4_experts(
            prefixes, hidden_size=hidden, intermediate_size=inter, format="mxfp4",
            activation_mode="a16", projection_names=("w1", "w3", "w2"),
            weight_name="weight_packed", activation="situ", w13_layout="w31",
            scale_compression="csf", scale_scratch=scratch,
        )

    with DirectWeightLoader(csf_manifest, device) as loader:
        native_from_csf = loader.load_mxfp4_csf_experts(
            prefixes, hidden_size=hidden, intermediate_size=inter,
            projection_names=("w1", "w3", "w2"), weight_name="weight_packed",
            activation="situ", activation_mode="a16", scale_scratch=None,
        )
        csf_from_csf = loader.load_mxfp4_csf_experts(
            prefixes, hidden_size=hidden, intermediate_size=inter,
            projection_names=("w1", "w3", "w2"), weight_name="weight_packed",
            activation="situ", activation_mode="a16", scale_scratch=scratch,
        )

    assert native_from_native.plan.scale_compression is None and not native_from_native.has_csf_blocks
    assert native_from_csf.plan.scale_compression is None and not native_from_csf.has_csf_blocks
    assert csf_from_native.plan.scale_compression == "csf" and csf_from_native.has_csf_blocks
    assert csf_from_csf.has_csf_blocks

    rows = 4
    x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16) * 0.1
    ids = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], device=device, dtype=torch.int32)
    scores = torch.full((rows, 2), 0.5, device=device, dtype=torch.float32)

    results = {}
    for label, experts in (
        ("native_from_native", native_from_native),
        ("native_from_csf", native_from_csf),
        ("csf_from_native", csf_from_native),
        ("csf_from_csf", csf_from_csf),
    ):
        arena = ScratchArena(device)
        out = torch.full((rows, hidden), float("nan"), device=device, dtype=torch.bfloat16)
        with RecordedPreparationSession(
            device=device, checkpoint=f"kimi-scale-test-{label}",
            workload_schema="kimi3-scale-parity", numerical_policy="default", autotune_effort="off", compile_workers=1,
        ) as session:
            session.register_scratch(arena)
            op = PreparedRoutedExperts(x, experts, ids, scores, out, session=session, name="routed", workspace=arena)
            session.tune(show_progress=False)
            op()
            torch.cuda.synchronize(device)
            assert bool(torch.isfinite(out).all())
            results[label] = out.clone()
            if label == "native_from_csf":
                out.fill_(float("nan"))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    op()
                out.fill_(float("nan"))
                mem_before = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == mem_before
                assert torch.equal(out, results[label])

    assert torch.equal(results["native_from_csf"], results["native_from_native"])
    assert torch.equal(results["csf_from_native"], results["native_from_native"])
    assert torch.equal(results["csf_from_csf"], results["native_from_native"])
