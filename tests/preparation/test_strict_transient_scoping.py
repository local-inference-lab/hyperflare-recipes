# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify recipe bootstraps scope CoreStorage.transient() strictly around ephemeral work."""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest
import torch

RECIPES_ROOT = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes"

# DeepSeek V4.1 retains three narrow allow_pinned=True scopes wrapping third-party
# deepinfer parameter loading (load_ordinary, ReferenceExpertPreparation.load) and
# DeepGEMM stream seeding.
_ALLOWED_BOOTSTRAP_ALLOW_PINNED_COUNTS = {
    "deepseek41/bootstrap.py": 3,
}


def test_recipe_bootstraps_never_enter_transient_on_long_lived_exit_stack():
    """Model state construction must allocate in CoreStorage.pool, not an ExitStack transient pool."""
    violations: list[str] = []
    bootstraps = sorted(RECIPES_ROOT.glob("*/bootstrap.py"))
    assert len(bootstraps) >= 14
    for path in bootstraps:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "enter_context"
                and node.args
                and isinstance(node.args[0], ast.Call)
                and isinstance(node.args[0].func, ast.Attribute)
                and node.args[0].func.attr == "transient"
            ):
                violations.append(f"{path.relative_to(RECIPES_ROOT)}:{node.lineno}")
    assert violations == [], f"Long-lived ExitStack transient() scopes found: {violations}"


def test_recipe_bootstraps_disallow_direct_allow_pinned_true_outside_allowlist():
    """Recipe bootstraps must keep direct transient() calls strict outside the documented allowlist."""
    observed: dict[str, list[int]] = {}
    bootstraps = sorted(RECIPES_ROOT.glob("*/bootstrap.py"))
    assert len(bootstraps) >= 14
    for path in bootstraps:
        rel = str(path.relative_to(RECIPES_ROOT))
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        lines: list[int] = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "transient"
            ):
                for kw in node.keywords:
                    if kw.arg == "allow_pinned" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        lines.append(node.lineno)
        if lines:
            observed[rel] = sorted(lines)
    counts = {rel: len(lines) for rel, lines in observed.items()}
    assert counts == _ALLOWED_BOOTSTRAP_ALLOW_PINNED_COUNTS, (
        f"Unexpected allow_pinned=True transient() scopes in recipe bootstraps: {observed}"
    )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="explicit CUDA assignment required",
)
def test_scale_scratch_and_tuning_finalizers_exit_strict_transient_cleanly():
    """CSF scale scratch and RecordedPreparationSession.tune() finalizers exit strict transient() clean."""
    import subprocess
    import sys

    script = """
from types import SimpleNamespace
import torch
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.persistent import active_core_storage
from ignition.preparation.tuning import RecordedPreparationSession, register_finalizer
from hyperflare_recipes.recipes.qwen38.weights import allocate_expert_scale_scratch

device = torch.device("cuda", 0)
storage = CoreStorage(device=0)
try:
    with storage:
        assert active_core_storage() is storage

        # 1. Confirm strict transient() actually detects leaked raw allocations.
        leaked = None
        raised_pin_error = False
        try:
            with storage.transient():
                leaked = torch.empty((16,), dtype=torch.float32, device=device)
        except RuntimeError:
            raised_pin_error = True
        finally:
            del leaked
            torch.cuda.empty_cache()
        assert raised_pin_error, "strict CoreStorage.transient() must reject pinned allocations"

        # 2. Qwen3.8 CSF scale scratch allocated inside strict transient() lands in retained storage.
        with storage.transient():
            scratch_w13, scratch_w2 = allocate_expert_scale_scratch(
                device, shard=SimpleNamespace(world_size=1), expert_count=4
            )
            ephemeral = torch.empty((1024,), dtype=torch.float32, device=device)
            del ephemeral
        assert scratch_w13.is_cuda and scratch_w2.is_cuda
        scratch_w13.zero_()
        scratch_w2.zero_()

        # 3. Nested retained_storage() inside strict transient() routes retained buffers cleanly
        # without triggering PyTorch's duplicate use_mem_pool error, and survives transient() exit.
        with storage.transient():
            with storage.retained_storage():
                with storage.retained_storage():
                    retained = torch.ones((16,), dtype=torch.float32, device=device)
            ephemeral2 = torch.empty((1024,), dtype=torch.float32, device=device)
            del ephemeral2
        assert float(retained.sum().item()) == 16.0

        # 4. RecordedPreparationSession.tune() runs real declarations and registered finalizers
        # inside retained storage so finalizer allocations survive strict transient() exit cleanly.
        from hyperflare_recipes.components.linear import UnquantizedProjection
        from ignition.preparation.persistent import persistent_empty

        finalizer_buffers = []
        src = torch.ones((4, 128), dtype=torch.bfloat16, device=device)
        weight = persistent_empty((128, 128), dtype=torch.bfloat16, device=device).fill_(0.5)
        out = torch.empty((4, 128), dtype=torch.bfloat16, device=device)
        session = RecordedPreparationSession(
            device=device,
            checkpoint="strict-transient-test",
            workload_schema="strict-transient-test",
            numerical_policy="default",
            autotune_effort="off",
            benchmark_storage=storage,
        )
        with session:
            projection = UnquantizedProjection(src, weight, out, session=session, name="strict.proj")
            register_finalizer(
                session,
                lambda: finalizer_buffers.append(torch.full((32,), 3.0, dtype=torch.float32, device=device)),
            )
            with storage.transient():
                session.tune(show_progress=False)
        assert len(finalizer_buffers) == 1
        assert float(finalizer_buffers[0].sum().item()) == 96.0
        projection(src)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
finally:
    storage.close()
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="explicit CUDA assignment required",
)
def test_mimo_v2_vision_and_draft_load_exit_strict_transient_cleanly(tmp_path):
    """MiMo V2 VisionWeights.load and DraftWeights.load exit strict CoreStorage.transient() cleanly on CUDA."""
    import subprocess
    import sys

    script = f"""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from safetensors.torch import save_file
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.core_storage import CoreStorage
from hyperflare_recipes.recipes.mimo_v2.draft_weights import DraftWeights
from hyperflare_recipes.recipes.mimo_v2.vision_weights import VisionWeights

root = Path({str(tmp_path)!r})
vision_dir = root / "vision"
vision_dir.mkdir(parents=True, exist_ok=True)
v_tensors = {{
    "visual.patch_embed.proj.weight": torch.ones((1280, 3, 2, 16, 16), dtype=torch.bfloat16),
    "visual.blocks.0.norm1.weight": torch.ones((1280,), dtype=torch.bfloat16),
    "visual.blocks.0.norm2.weight": torch.ones((1280,), dtype=torch.bfloat16),
    "visual.blocks.0.attn.qkv.weight": torch.ones((3072, 1280), dtype=torch.bfloat16),
    "visual.blocks.0.attn.qkv.bias": torch.ones((3072,), dtype=torch.bfloat16),
    "visual.blocks.0.attn.sinks": torch.ones((32,), dtype=torch.bfloat16),
    "visual.blocks.0.attn.proj.weight": torch.ones((1280, 2048), dtype=torch.bfloat16),
    "visual.blocks.0.attn.proj.bias": torch.ones((1280,), dtype=torch.bfloat16),
    "visual.blocks.0.mlp.gate_proj.weight": torch.ones((256, 1280), dtype=torch.bfloat16),
    "visual.blocks.0.mlp.up_proj.weight": torch.ones((256, 1280), dtype=torch.bfloat16),
    "visual.blocks.0.mlp.down_proj.weight": torch.ones((1280, 256), dtype=torch.bfloat16),
    "visual.blocks.0.mlp.gate_proj.bias": torch.ones((256,), dtype=torch.bfloat16),
    "visual.blocks.0.mlp.up_proj.bias": torch.ones((256,), dtype=torch.bfloat16),
    "visual.blocks.0.mlp.down_proj.bias": torch.ones((1280,), dtype=torch.bfloat16),
    "visual.merger.ln_q.weight": torch.ones((1280,), dtype=torch.bfloat16),
    "visual.merger.mlp.0.weight": torch.ones((5120, 5120), dtype=torch.bfloat16),
    "visual.merger.mlp.2.weight": torch.ones((1280, 5120), dtype=torch.bfloat16),
}}
save_file(v_tensors, vision_dir / "model.safetensors")
(vision_dir / "model.safetensors.index.json").write_text(json.dumps({{
    "metadata": {{"total_size": sum(t.nbytes for t in v_tensors.values())}},
    "weight_map": {{k: "model.safetensors" for k in v_tensors}},
}}))

draft_dir = root / "draft"
draft_dir.mkdir(parents=True, exist_ok=True)
d_tensors = {{
    "fc.weight": torch.ones((64, 64), dtype=torch.bfloat16),
    "hidden_norm.weight": torch.ones((64,), dtype=torch.bfloat16),
    "norm.weight": torch.ones((64,), dtype=torch.bfloat16),
    "layers.0.self_attn.q_proj.weight": torch.ones((32, 64), dtype=torch.bfloat16),
    "layers.0.self_attn.k_proj.weight": torch.ones((16, 64), dtype=torch.bfloat16),
    "layers.0.self_attn.v_proj.weight": torch.ones((16, 64), dtype=torch.bfloat16),
    "layers.0.self_attn.o_proj.weight": torch.ones((64, 32), dtype=torch.bfloat16),
    "layers.0.self_attn.q_norm.weight": torch.ones((16,), dtype=torch.bfloat16),
    "layers.0.self_attn.k_norm.weight": torch.ones((16,), dtype=torch.bfloat16),
    "layers.0.self_attn.attention_sink_bias": torch.ones((2,), dtype=torch.float32),
    "layers.0.input_layernorm.weight": torch.ones((64,), dtype=torch.bfloat16),
    "layers.0.post_attention_layernorm.weight": torch.ones((64,), dtype=torch.bfloat16),
    "layers.0.mlp.gate_proj.weight": torch.ones((128, 64), dtype=torch.bfloat16),
    "layers.0.mlp.up_proj.weight": torch.ones((128, 64), dtype=torch.bfloat16),
    "layers.0.mlp.down_proj.weight": torch.ones((64, 128), dtype=torch.bfloat16),
}}
save_file(d_tensors, draft_dir / "model.safetensors")
(draft_dir / "model.safetensors.index.json").write_text(json.dumps({{
    "metadata": {{"total_size": sum(t.nbytes for t in d_tensors.values())}},
    "weight_map": {{k: "model.safetensors" for k in d_tensors}},
}}))
torch.save({{"mask_token_id": 7, "embedding": torch.full((64,), 2.0, dtype=torch.bfloat16)}}, draft_dir / "mask_embedding.pt")

shard = SimpleNamespace(
    partition=lambda width, alignment=1: (0, width),
    replicated_partition=lambda count: (0, count),
)
vision_cfg = {{
    "hidden_size": 1280,
    "vision_config": {{
        "hidden_size": 1280, "num_heads": 32, "num_key_value_heads": 8,
        "qk_channels": 64, "kv_channels": 64, "spatial_merge_size": 2,
        "temporal_patch_size": 2, "patch_size": 16, "out_hidden_size": 1280,
        "hidden_act": "silu", "intermediate_size": 256, "depth": 1,
        "use_sink": True, "fullatt_block_indexes": [],
    }},
}}
draft_cfg = SimpleNamespace(
    text={{"hidden_size": 64, "intermediate_size": 128}},
    attention=SimpleNamespace(heads=2, kv_heads=1, key_dim=16, value_dim=16, sinks=True),
    layers=1,
    noise_token=7,
)

device = torch.device("cuda", 0)
storage = CoreStorage(device=0)
try:
    with storage:
        with storage.transient():
            vw = VisionWeights.load(inspect_indexed_checkpoint(vision_dir), vision_cfg, device, shard)
            dw = DraftWeights.load(draft_dir, draft_cfg, device, shard)
        assert vw.layers[0].qkv.is_cuda and vw.layers[0].sink.dtype == torch.float32
        assert dw.context_kv.is_cuda and float(dw.mask_embedding.sum().item()) == 128.0
finally:
    storage.close()
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)
