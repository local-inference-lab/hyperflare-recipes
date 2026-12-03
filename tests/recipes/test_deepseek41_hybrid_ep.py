# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for DeepSeek V4.1 stage-split hybrid Expert Parallelism (EP x TP)."""

from dataclasses import replace

import pytest
import torch

from hyperflare_recipes.components.moe import RouterScratch, map_expert_ids
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.fixtures.fused_moe import ExpertBenchmarkInputs
from hyperflare_recipes.recipes.deepseek41 import bootstrap, recipe as ds_recipe
from hyperflare_recipes.recipes.deepseek41.weights import ExpertWeights, expert_parallel_partition
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, Plan, UsageError
from ignition.preparation.rebuild_manifest import CONTAINER_FIELDS


def _sm120_gpus(count: int) -> tuple[Gpu, ...]:
    return tuple(
        Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 90 << 30, (12, 0))
        for i in range(count)
    )


def _make_plan(world_size: int, **param_overrides) -> Plan:
    return Plan(
        recipe=ds_recipe.RECIPE,
        checkpoint=ds_recipe.RECIPE.checkpoints[0],
        gpus=_sm120_gpus(world_size),
        parameters=replace(ds_recipe.RECIPE.parameters, **param_overrides),
        cache_target=8192,
        cache_states=256,
        pages=1024,
        weights_bytes=1,
        graph_bytes=1,
    )


def test_stage_split_ep_parameters_validate_and_filter_world_sizes():
    default = ds_recipe.RECIPE.parameters
    assert (default.encoder_ep_size, default.decoder_ep_size, default.draft_ep_size) == (1, 1, 1)

    hybrid = _make_plan(
        8,
        encoder_ep_size=8,
        decoder_ep_size=2,
        draft_ep_size=2,
        row_shard_prefill=True,
        row_shard_attention=True,
        vocabulary_parallel_sampling=True,
    )
    assert hybrid.parameters.encoder_ep_size == 8
    assert hybrid.parameters.decoder_ep_size == 2
    assert hybrid.parameters.draft_ep_size == 2

    # Reproduction args include non-default EP flags and omit defaults.
    ctx_hybrid = ParameterContext(
        recipe=ds_recipe.RECIPE,
        checkpoint=ds_recipe.RECIPE.checkpoints[0],
        root=hybrid.parameters,
        defaults=default,
        gpus=_sm120_gpus(8),
        world_size=8,
    )
    repro = hybrid.parameters.reproduction_args(ctx_hybrid)
    assert "--encoder-ep-size" in repro and "8" in repro
    assert "--decoder-ep-size" in repro and "2" in repro
    assert "--draft-ep-size" in repro and "2" in repro

    ctx_default = ParameterContext(
        recipe=ds_recipe.RECIPE,
        checkpoint=ds_recipe.RECIPE.checkpoints[0],
        root=default,
        defaults=default,
        gpus=_sm120_gpus(8),
        world_size=8,
    )
    repro_default = default.reproduction_args(ctx_default)
    assert "--encoder-ep-size" not in repro_default
    assert "--decoder-ep-size" not in repro_default
    assert "--draft-ep-size" not in repro_default

    # World size filtering removes incompatible ranks.
    assert hybrid.parameters.filter_world_sizes((3, 4, 6, 8), ctx_hybrid) == (8,)
    ep2_params = replace(default, encoder_ep_size=2, decoder_ep_size=2)
    assert ep2_params.filter_world_sizes((3, 4, 6, 8), ctx_default) == (4, 6, 8)

    # Invalid EP values rejected in __post_init__.
    with pytest.raises(TypeError, match="encoder_ep_size must be an integer"):
        replace(default, encoder_ep_size=True)
    with pytest.raises(ValueError, match="decoder_ep_size must be one of"):
        replace(default, decoder_ep_size=3)

    # Divisibility against world_size rejected in validate() and PreparationConfig.
    with pytest.raises(UsageError, match="--encoder-ep-size 8 must divide world size 4"):
        _make_plan(4, encoder_ep_size=8)
    with pytest.raises(UsageError, match="--decoder-ep-size 4 must divide world size 6"):
        _make_plan(6, decoder_ep_size=4)
    with pytest.raises(UsageError, match="--draft-ep-size > 1 requires enabled speculation"):
        _make_plan(8, speculation=None, draft_ep_size=2)

    cfg = bootstrap.PreparationConfig(
        devices=tuple(range(8)),
        parameters=replace(default, encoder_ep_size=8, decoder_ep_size=2),
    )
    assert cfg.encoder_ep_size == 8
    assert cfg.decoder_ep_size == 2
    assert cfg.draft_ep_size == 1

    with pytest.raises(ValueError, match="--encoder-ep-size 8 must divide world size 4"):
        bootstrap.PreparationConfig(
            devices=(0, 1, 2, 3),
            parameters=replace(default, encoder_ep_size=8),
        )


@pytest.mark.parametrize("world_size,ep_size,total_experts", [
    (8, 1, 384),
    (8, 2, 384),
    (8, 4, 384),
    (8, 8, 384),
    (8, 2, 128),
    (8, 8, 128),
    (4, 2, 384),
    (4, 4, 384),
])
def test_expert_parallel_partition_bijection_and_weight_invariance(world_size, ep_size, total_experts):
    tp_size = world_size // ep_size
    # Track exact (expert_id, interval) coverage across all ranks.
    coverage: dict[int, list[tuple[int, int]]] = {e: [] for e in range(total_experts)}
    total_elements_per_rank = []

    for rank in range(world_size):
        shard = TensorParallelShard(rank, world_size)
        routed_shard, owned, expert_map = expert_parallel_partition(shard, total_experts, ep_size)
        assert routed_shard.world_size == tp_size
        assert routed_shard.rank == rank % tp_size
        assert len(owned) == total_experts // ep_size
        interval = routed_shard.partition(2304, alignment=32)
        local_n = interval[1] - interval[0]
        assert local_n == 2304 // tp_size
        assert local_n % 32 == 0
        total_elements_per_rank.append(len(owned) * local_n)

        if ep_size == 1:
            assert expert_map is None
            assert owned == tuple(range(total_experts))
        else:
            assert expert_map is not None
            assert len(expert_map) == total_experts
            for local_idx, global_idx in enumerate(owned):
                assert expert_map[global_idx] == local_idx
            owned_set = set(owned)
            for global_idx in range(total_experts):
                if global_idx not in owned_set:
                    assert expert_map[global_idx] == -1

        for global_idx in owned:
            coverage[global_idx].append(interval)

    # Every expert's full [0, 2304) intermediate dimension is covered disjointly and completely.
    for global_idx, intervals in coverage.items():
        intervals_sorted = sorted(intervals)
        assert len(intervals_sorted) == tp_size
        assert intervals_sorted[0][0] == 0
        assert intervals_sorted[-1][1] == 2304
        for (_, prev_end), (next_start, _) in zip(intervals_sorted, intervals_sorted[1:]):
            assert prev_end == next_start

    # Exact 1/world_size weight footprint invariance across every EP x TP split.
    expected_per_rank = (total_experts * 2304) // world_size
    assert all(count == expected_per_rank for count in total_elements_per_rank)


def test_ep2_tp4_groups_contiguous_switch_ranks():
    # Ranks 0..3 collaborate on even experts; ranks 4..7 on odd experts.
    owned_by_rank = [
        expert_parallel_partition(TensorParallelShard(r, 8), 384, 2)[1]
        for r in range(8)
    ]
    assert owned_by_rank[0] == owned_by_rank[1] == owned_by_rank[2] == owned_by_rank[3]
    assert owned_by_rank[4] == owned_by_rank[5] == owned_by_rank[6] == owned_by_rank[7]
    assert set(owned_by_rank[0]).isdisjoint(set(owned_by_rank[4]))
    assert set(owned_by_rank[0]) | set(owned_by_rank[4]) == set(range(384))


def test_map_expert_ids_handles_negative_tail_padding_and_oob():
    shard = TensorParallelShard(3, 8)
    _, _, emap_list = expert_parallel_partition(shard, 384, 8)
    emap = torch.tensor(emap_list, dtype=torch.int32)

    # Mix owned IDs (3, 11, 379), non-owned IDs (0, 2, 383), -1 padded tails, and OOB IDs (-5, 384).
    ids = torch.tensor(
        [
            [3, 0, 11, 383, 379, 2],
            [-1, -1, -1, -1, -1, -1],
            [-5, 384, 19, 27, 1, 999],
        ],
        dtype=torch.int32,
    )
    mapped = map_expert_ids(ids, emap)
    assert mapped.dtype == torch.int32
    assert mapped.shape == ids.shape
    expected = torch.tensor(
        [
            [0, -1, 1, -1, 47, -1],
            [-1, -1, -1, -1, -1, -1],
            [-1, -1, 2, 3, -1, -1],
        ],
        dtype=torch.int32,
    )
    assert torch.equal(mapped, expected)


def test_expert_weights_declares_expert_map_in_weight_container():
    key = f"{ExpertWeights.__module__}.{ExpertWeights.__qualname__}"
    assert "expert_map" in CONTAINER_FIELDS[key]
    assert "ep_size" not in CONTAINER_FIELDS[key]


def test_benchmark_inputs_produce_sparse_ep_routes():
    source = torch.zeros((256, 64), dtype=torch.bfloat16)
    dense = ExpertBenchmarkInputs(
        source, experts=48, top_k=6, allocate_router=RouterScratch.allocate, ep_size=1
    )
    assert (dense.routes >= 0).all()
    assert (dense.routes < 48).all()

    sparse_ep8 = ExpertBenchmarkInputs(
        source, experts=48, top_k=6, allocate_router=RouterScratch.allocate, ep_size=8
    )
    assert sparse_ep8.routes.dtype == torch.int32
    assert ((sparse_ep8.routes == -1) | ((sparse_ep8.routes >= 0) & (sparse_ep8.routes < 48))).all()
    active_fraction = (sparse_ep8.routes >= 0).float().mean().item()
    # Global 384 experts -> EP8 rank owns 1/8 = 12.5% of experts (statistical mix allows wide margin).
    assert 0.04 <= active_fraction <= 0.25

    sparse_ep2 = ExpertBenchmarkInputs(
        source, experts=192, top_k=6, allocate_router=RouterScratch.allocate, ep_size=2
    )
    assert ((sparse_ep2.routes == -1) | ((sparse_ep2.routes >= 0) & (sparse_ep2.routes < 192))).all()
    active_fraction_ep2 = (sparse_ep2.routes >= 0).float().mean().item()
    assert 0.35 <= active_fraction_ep2 <= 0.65


def test_tiered_moe_offload_rejects_expert_parallelism():
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    from hyperflare_recipes.parameters import TieredMoeOffloadParameters
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters

    params = DeepSeek41Parameters(
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=True),
        decoder_ep_size=2,
    )
    with pytest.raises(UsageError, match="tiered-moe-offload"):
        params.validate(ParameterContext(world_size=4))
    with pytest.raises(ValueError, match="tiered_moe_offload"):
        PreparationConfig(
            parameters=params,
            devices=(0, 1, 2, 3),
            context=8192,
        )
