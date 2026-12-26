# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Placement, reuse and per-rank planning for DSpark expert values."""

from dataclasses import fields, replace

import pytest
from ignition.cli import parse_args, preparation
from ignition.parameters import ParameterContext, ParameterScope
from ignition.planning import Gpu, UsageError, fit

from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.deepseek41.bootstrap import build_forward_namespace
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Checkpoint


def _export(*flags):
    alias = "deepseek-v4.1-flash-1214"
    model = resolve(alias)
    args = parse_args([
        "export", alias, "--enable-offload", "--offload-only",
        "--mtp-draft-tokens", "7", "--include-no-mtp", *flags,
    ], recipes=recipes())
    params = preparation.resolve_parameters(model, args)
    sidecar = 176_664_084_480
    size = model.checkpoint.device_bytes - params.tiered_moe_offload.offloaded_expert_bytes + sidecar
    metadata = {f.name: getattr(model.checkpoint, f.name) for f in fields(model.checkpoint)}
    metadata.update(device_bytes=size, scale_compressed_device_bytes={"csf": size})
    checkpoint = DeepSeek41Checkpoint(**metadata, trellismx_sidecar_bytes=sidecar)
    ctx = ParameterContext(
        recipe=model.recipe, checkpoint=checkpoint, command="export",
        world_size=1, root=params, defaults=model.recipe.parameters,
    )
    params.validate(ctx)
    return params, ctx


@pytest.mark.parametrize("count", [1, 2, 3])
def test_placement_is_a_draft_weight_parameter(count):
    params, ctx = _export("--offload-draft-experts", str(count))
    manifest = params.manifest_parameters(ctx)
    assert ("offload_draft_experts", ParameterScope.DRAFT_WEIGHT, count) in manifest
    assert ctx.defaults.from_manifest({k: v for k, _, v in manifest}).offload_draft_experts == count
    assert ctx.defaults.from_manifest({"offload_draft_experts": count}).offload_draft_experts is None
    args = params.reproduction_args(ctx)
    assert args[args.index("--offload-draft-experts") + 1] == str(count)
    assert params.without_speculation().offload_draft_experts is None

    base, base_ctx = _export()
    mapped = params.resolve_policy(ctx)
    resident = base.resolve_policy(base_ctx)
    assert mapped.memory.draft_expert_host_layers == count
    assert resident.memory.draft_expert_host_layers == 0
    assert build_forward_namespace(None, mapped)["draft_expert_host_layers"] == count
    assert "draft_expert_host_layers" not in build_forward_namespace(None, resident)
    assert "offload_draft_experts" not in {k for k, _, _ in base.manifest_parameters(base_ctx)}
    assert "draft_expert_host_layers" not in resident.draft_weight_fingerprint_fields()
    assert mapped.draft_weight_layout_fingerprint() != resident.draft_weight_layout_fingerprint()
    assert mapped.target_weight_layout_fingerprint() == resident.target_weight_layout_fingerprint()
    gpu = Gpu(0, "SM120", "GPU-0", 96 << 30, 96 << 30, (12, 0))
    original = fit(base_ctx.recipe, base_ctx.checkpoint, (gpu,), parameters=base)
    plan = fit(ctx.recipe, ctx.checkpoint, (gpu,), parameters=params)
    assert original.fits and plan.fits
    delta = original.weights_bytes - plan.weights_bytes
    assert delta == mapped.memory.host_offload_bytes - resident.memory.host_offload_bytes
    assert delta == count * (1440 + 720) * (1 << 20)


def test_miss_slots_survive_without_draft_experts():
    params, ctx = _export("--offload-miss-slots", "72", "--offload-draft-experts", "2")
    assert params.filter_world_sizes((1, 2, 3), ctx) == (1,)
    target = params.without_speculation()
    assert target.offload_miss_slots == 72
    assert target.resolve_policy(replace(ctx, root=target)).memory.draft_expert_host_layers == 0


def test_tiered_draft_uses_the_target_pool_in_dual_mode():
    flags = ("--offload-miss-slots", "96")
    params, ctx = _export("--offload-draft-experts", "tiered", *flags)
    resident, base_ctx = _export(*flags)
    mapped, mapped_ctx = _export("--offload-draft-experts", "3", *flags)
    manifest = params.manifest_parameters(ctx)
    assert ("offload_draft_experts", ParameterScope.DRAFT_WEIGHT, "tiered") in manifest
    assert ctx.defaults.from_manifest({k: v for k, _, v in manifest}).offload_draft_experts == "tiered"
    args = params.reproduction_args(ctx)
    assert args[args.index("--offload-draft-experts") + 1] == "tiered"
    assert params.without_speculation().offload_draft_experts is None

    policy = params.resolve_policy(ctx)
    base = resident.resolve_policy(base_ctx)
    host = mapped.resolve_policy(mapped_ctx)
    ns = build_forward_namespace(None, policy)
    assert ns["tiered_draft_experts"] is True
    assert "draft_expert_host_layers" not in ns
    assert policy.memory.host_offload_bytes == base.memory.host_offload_bytes
    assert policy.target_weight_layout_fingerprint() == base.target_weight_layout_fingerprint()
    assert len({p.draft_weight_layout_fingerprint() for p in (base, host, policy)}) == 3
    size = ctx.checkpoint.device_bytes + ctx.checkpoint.draft_bytes
    assert params.adjust_weights_bytes(size, ctx) == mapped.adjust_weights_bytes(size, mapped_ctx)
    with pytest.raises(ValueError, match="both mapped and tiered"):
        replace(policy.memory, draft_expert_host_layers=1)
    with pytest.raises(UsageError, match="DSpark"):
        replace(params, speculation=None).validate(ctx)
    with pytest.raises(UsageError, match="single-GPU"):
        params.validate(replace(ctx, world_size=2))


def test_tiered_draft_with_tp2_slabs():
    params, ctx = _export(
        "--tp", "2", "--offload-draft-experts", "tiered", "--offload-cross-layer-slabs",
        "--offload-grouped-demand", "--offload-resident-first", "--offload-concurrent-wait",
        "--fuse-trellis-experts", "--single-pass-trellis-experts", "--dense-l2-prefetch-nonblocking",
    )
    ctx = replace(ctx, world_size=2, lcm_shards=2)
    params.validate(ctx)
    assert params.filter_world_sizes((1, 2, 3), ctx) == (1, 2)
    policy = params.resolve_policy(ctx, trellismx=True)
    assert policy.memory.tiered_draft_experts and policy.decode.dense_l2_prefetch_nonblocking
    resident = replace(params, offload_draft_experts=None)
    size = ctx.checkpoint.device_bytes + ctx.checkpoint.draft_bytes
    difference = resident.adjust_weights_bytes(size, replace(ctx, root=resident)) - params.adjust_weights_bytes(size, ctx)
    assert difference == 3 * 128 * 3 * 5120 * 1152 // 2


@pytest.mark.parametrize("world,slots", [(1, 24), (1, 32), (2, None)])
def test_packed_slab_export(world, slots):
    model = resolve("deepseek-v4.1-flash-1214")
    flags = [
        "--gpus", "0" if world == 1 else "0,1", "--tp", str(world),
        "--enable-offload", "--offload-only", "--offload-cross-layer-slabs", "--offload-predictor", "none",
        "--offload-draft-experts", "tiered", "--expert-scale-compression", "native", "--offload-miss-slots", "128",
        "--offload-grouped-demand", "--offload-request-before-shared", "--offload-resident-first",
        "--offload-concurrent-wait", "--fuse-trellis-experts", "--single-pass-trellis-experts",
        "--dense-l2-prefetch-nonblocking", "--mtp-draft-tokens", "7", "--max-concurrency", "16",
        "--speculative-token-capacity", "64", "--packed-prefill",
        "--pack-dense-mxfp8", "qkv-down,q-up,output-down,output-up,shared-up",
        "--pack-vocabulary-head", "--draft-head-quantization", "nvfp4",
    ]
    if slots:
        flags += ["--draft-row-pricing", "--offload-draft-rcut", "1", "--prefill-ring-slots", str(slots),
                  "--prefill-tile", "8192", "--prefill-chunk-size", "32768"]
    args = parse_args(["export", model.checkpoint.alias, *flags], recipes=recipes())
    params = preparation.resolve_parameters(model, args)
    ctx = ParameterContext(
        recipe=model.recipe, checkpoint=model.checkpoint, command="export", world_size=world, lcm_shards=world,
        explicit_flags=frozenset(f for f in flags if f.startswith("--")), root=params, defaults=model.recipe.parameters,
    )
    params.validate(ctx)
    policy = params.resolve_policy(ctx, trellismx=True)
    assert policy.memory.tiered_draft_experts and policy.decode.dense_l2_prefetch_nonblocking
    assert params.pack_vocabulary_head and params.pack_dense_weights and not policy.decode.a16_qkv
    assert params.packed_prefill and params.tiered_moe_offload.cross_layer_slabs
    fused = replace(params, dense_l2_prefetch_fused=True)
    fused_ctx = replace(ctx, root=fused)
    fused.validate(fused_ctx)
    alternate = fused.resolve_policy(fused_ctx, trellismx=True)
    assert alternate.decode == replace(policy.decode, dense_l2_prefetch_fused=True)
    assert alternate.target_weight_layout_fingerprint() == policy.target_weight_layout_fingerprint()
    if slots:
        assert params.prefill_ring_slots == slots and params.draft_row_pricing and params.offload_draft_rcut == 1
    else:
        for invalid in (replace(params, draft_row_pricing=True), replace(params, offload_draft_rcut=1),
                        replace(params, prefill_tile=8192, prefill_chunk=32768)):
            with pytest.raises(UsageError):
                invalid.validate(replace(ctx, root=invalid))


def test_draft_placement_requires_single_gpu_dspark_offload():
    params, ctx = _export("--offload-draft-experts", "2")
    with pytest.raises(UsageError, match="--draft-resident-experts"):
        replace(params, draft_resident_experts=48).validate(ctx)
    for count in (0, 4):
        with pytest.raises(UsageError, match="--offload-draft-experts"):
            replace(params, offload_draft_experts=count).validate(ctx)
    with pytest.raises(TypeError, match="offload_draft_experts"):
        replace(params, offload_draft_experts=True)
    with pytest.raises(UsageError, match="--offload-draft-experts"):
        params.validate(replace(ctx, world_size=2))
    with pytest.raises(UsageError, match="--offload-draft-experts"):
        params.validate(replace(ctx, lcm_shards=2))
    gpu = Gpu(0, "GB10", "GB10-0", 128 << 30, 120 << 30, (12, 1), integrated=True)
    with pytest.raises(UsageError, match="SM120"):
        params.validate(replace(ctx, gpus=(gpu,)))
    with pytest.raises(UsageError, match="--offload-only"):
        replace(params, tiered_moe_offload=replace(params.tiered_moe_offload, offload_only=False)).validate(ctx)
    with pytest.raises(UsageError, match="DSpark"):
        replace(params, speculation=None).validate(ctx)
    with pytest.raises(UsageError, match="DSpark"):
        replace(params, speculation=replace(params.speculation, method="dfly2")).validate(ctx)
