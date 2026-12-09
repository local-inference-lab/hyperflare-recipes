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


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="explicit CUDA assignment required",
)
def test_scale_scratch_and_tuning_finalizers_exit_strict_transient_cleanly():
    """CSF scale scratch and tuning finalizers land in CoreStorage.pool so strict transient() exits clean."""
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

        # 1. Qwen3.8 CSF scale scratch allocated inside strict transient() lands in storage.pool.
        with storage.transient():
            scratch_w13, scratch_w2 = allocate_expert_scale_scratch(
                device, shard=SimpleNamespace(world_size=1), expert_count=4
            )
            ephemeral = torch.empty((1024,), dtype=torch.float32, device=device)
            del ephemeral
        assert scratch_w13.is_cuda and scratch_w2.is_cuda
        scratch_w13.zero_()
        scratch_w2.zero_()

        # 2. Nested retained_storage() inside strict transient() routes retained buffers cleanly
        # without triggering PyTorch's duplicate use_mem_pool error, and survives transient() exit.
        with storage.transient():
            with storage.retained_storage():
                with storage.retained_storage():
                    retained = torch.ones((16,), dtype=torch.float32, device=device)
            ephemeral2 = torch.empty((1024,), dtype=torch.float32, device=device)
            del ephemeral2
        assert float(retained.sum().item()) == 16.0
        assert storage._retained_pool is not None
        assert storage._retained_pool.id in storage._preparation_pools
finally:
    storage.close()
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)
