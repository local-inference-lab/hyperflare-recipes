# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer preparation bounds and the width-16 speculative catalog."""

from dataclasses import replace

import pytest
import torch

from hyperflare_recipes.recipes.muse_glimmer_nvfp4.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.muse_glimmer_nvfp4.recipe import RECIPE


def _parameters(*, speculation=True, **changes):
    """The recipe's parameters with group or field changes; `speculation` may replace or remove the group."""
    params = RECIPE.parameters
    if speculation is False:
        params = params.without_speculation()
    elif speculation is not True:
        params = replace(params, speculation=replace(params.speculation, **speculation))
    return replace(params, **changes)


def test_defaults_are_the_single_gpu_declaration(tmp_path):
    config = PreparationConfig(draft_snapshot=tmp_path)
    assert (config.device, config.context, config.max_active, config.prefill_chunk_size) == (0, 1048576, 8, 4096)
    assert not config.language_model_only and config.image_concurrency == 4
    assert config.dflash and config.speculative_widths == tuple(range(1, 17))
    plain = PreparationConfig(parameters=_parameters(speculation=False))
    assert not plain.dflash and not plain.speculative_round_shapes
    assert plain.decode_tokens == plain.decode_samples == 8 and plain.completion_token_capacity == 1
    assert PreparationConfig(parameters=_parameters(speculation=False, prefill_chunk=64)).prefill_chunk_size == 64
    assert PreparationConfig(parameters=_parameters(speculation=False, prefill_chunk=128), context=128).context == 128


def test_image_concurrency_is_bounded_by_concurrency_when_vision_is_prepared():
    def slots(**vision):
        params = _parameters(speculation=False, vision=replace(RECIPE.parameters.vision, **vision))
        return PreparationConfig(parameters=params).image_concurrency

    assert slots() == 4 and slots(image_concurrency=1) == 1
    assert PreparationConfig(parameters=_parameters(speculation=False, max_concurrency=2)).image_concurrency == 2
    assert slots(language_model_only=True, image_concurrency=2) == 0


@pytest.mark.parametrize("fault", [
    dict(device=-1), dict(context=1048576 + 128), dict(context=131000), dict(context=64),
    dict(parameters=_parameters(speculation=False, prefill_chunk=96)),
    dict(parameters=_parameters(speculation=False, prefill_chunk=8192), context=4096),
    dict(snapshot_budget_bytes=0), dict(headroom_bytes=-1),
    dict(parameters=_parameters(speculation=False, max_concurrency=0)),
    dict(parameters=_parameters()),
    dict(parameters=_parameters(speculation=dict(draft_tokens=16)), draft_snapshot="draft"),
])
def test_rejects_out_of_bounds_preparation(fault):
    with pytest.raises(ValueError):
        PreparationConfig(**{"parameters": _parameters(speculation=False), **fault})


def test_dflash_catalog_covers_width_one_and_the_full_sixteen_token_block(tmp_path):
    def catalog(**speculation):
        params = _parameters(speculation={"token_capacity": 64, **speculation}, max_concurrency=4)
        return PreparationConfig(parameters=params, draft_snapshot=tmp_path)

    config = catalog()
    shapes = config.speculative_round_shapes
    for batch in (1, 2, 4):
        assert (batch, 1, batch) in shapes
        assert (batch, 16, batch * 16) in shapes
    assert all(width in (1, 16) and packed <= 64 for _, width, packed in shapes)
    assert (4, 16, 64) in shapes and (4, 16, 6) in shapes
    assert config.decode_tokens == config.decode_samples == 64
    assert config.completion_token_capacity == 16
    # The budget bounds the packed width-16 rounds; width-one rounds per batch ride outside it.
    assert len([shape for shape in shapes if shape[1] == 16]) <= config.speculative_graph_budget
    fixed = catalog(draft_tokens=7, adaptive=False)
    assert all(width in (1, 8) for _, width, _ in fixed.speculative_round_shapes)
    with pytest.raises(ValueError):
        catalog(token_capacity=8)


@pytest.mark.parametrize("max_active, samples", [(RECIPE.concurrency, 128), (RECIPE.max_concurrency, 256)])
def test_dflash_catalog_keeps_full_depth_through_eight_requests_and_shares_rows_at_sixteen(tmp_path, max_active,
                                                                                            samples):
    from ignition.components.capacity import batch_capacities

    batches = batch_capacities(max_active)
    rows = RECIPE.speculation.token_capacity
    config = PreparationConfig(parameters=_parameters(max_concurrency=max_active), draft_snapshot=tmp_path)
    shapes = config.speculative_round_shapes
    assert (RECIPE.concurrency, RECIPE.max_concurrency, rows) == (8, 16, 128)
    assert {batch for batch, _, _ in shapes} == set(batches) and all((batch, 1, batch) in shapes for batch in batches)
    floor = 12 if max_active == 8 else 24
    assert (8, 16, 128) in shapes and (max_active, 16, floor) in shapes and (max_active, 16, 128) in shapes
    assert all(packed <= 128 for _, _, packed in shapes)
    assert len([shape for shape in shapes if shape[1] == 16]) <= config.speculative_graph_budget == 64
    # Target rows share the 128-row capacity; sampled rows are one per request and width.
    assert (config.decode_tokens, config.decode_samples) == (128, samples)


def test_recipe_prepare_runs_in_process_on_one_gpu(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    captured = {}
    monkeypatch.setitem(sys.modules, "hyperflare_recipes.recipes.muse_glimmer_nvfp4.bootstrap", SimpleNamespace(
        PreparationConfig=lambda **options: SimpleNamespace(**options),
        prepare=lambda snapshot, config, **options: captured.update(config=config, **options) or config))
    params = _parameters(speculation=False, lock_gpu_clocks=True, autotune_effort="off")
    plan = SimpleNamespace(world_size=1, speculation=None, parameters=params, tuning_replica=None,
        declared_context=131072, snapshots=2, costs=SimpleNamespace(state_row_bytes=1 << 20),
        headroom_bytes=1 << 30, reserve_bytes=1 << 30, hub_cache=tmp_path)
    storage = object()
    # Serving and benchmarking call prepare(..., core_storage=...); the recipe forwards it to its bootstrap.
    config = RECIPE.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None,
                            core_storage=storage)
    assert captured["core_storage"] is storage
    assert config.device == 0 and config.draft_snapshot is None and config.parameters.compiled_forwards
    assert config.context == 131072 and config.snapshot_budget_bytes == 2 << 20 and config.headroom_bytes == 2 << 30
    assert captured["progress"] is None
    with pytest.raises(ValueError, match="exactly one GPU"):
        RECIPE.prepare(tmp_path, SimpleNamespace(**{**plan.__dict__, "world_size": 2}), compile_forwards=True,
                       kernel_cache=None, progress=None)
    with pytest.raises(ValueError, match="exactly one GPU"):
        RECIPE.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None, ranks=object())


def _unaccepted_keywords(module):
    """Keywords this module passes to Ignition callables whose signatures do not accept them."""
    import ast
    import importlib
    import inspect

    tree = ast.parse(inspect.getsource(module))
    names = dict(vars(module))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            source = importlib.import_module("." * node.level + (node.module or ""), module.__package__)
            names.update({alias.asname or alias.name: getattr(source, alias.name) for alias in node.names})
    faults = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = node.func
        if isinstance(callee, ast.Name):
            target = names.get(callee.id)
        elif isinstance(callee, ast.Attribute) and isinstance(callee.value, ast.Name):
            target = getattr(names.get(callee.value.id), callee.attr, None)
        else:
            continue
        if not callable(target) or not getattr(target, "__module__", "").startswith("ignition."):
            continue
        parameters = inspect.signature(target).parameters
        if any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters.values()):
            continue
        faults.extend(f"{module.__name__}:{node.lineno} {getattr(target, '__qualname__', target)}({keyword.arg}=)"
                      for keyword in node.keywords if keyword.arg and keyword.arg not in parameters)
    return faults


@pytest.mark.parametrize("name", ["attention", "bootstrap", "decoder", "dflash"])
def test_recipe_passes_only_keywords_its_components_accept(name):
    """The attention, bootstrap, decoder and draft owner bind to the signatures of the components they construct.

    This reads the call sites, so it covers keyword names only; it does not execute preparation,
    which needs CUDA.
    """
    import importlib

    assert not _unaccepted_keywords(importlib.import_module("hyperflare_recipes.recipes.muse_glimmer_nvfp4." + name))
