# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
from dataclasses import replace

import pytest
import torch
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope

from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE, draft_expert_savings
from hyperflare_recipes.recipes.deepseek41.weights import _draft_gate_rows

COUNTS = (3, 16, 24, 32, 47, 48, 64, 96, 128)


def _profile(count):
    return {str(layer): [(11 * i + layer) % 128 for i in range(count)] for layer in range(3)}


def test_resident_expert_cli_and_weight_identity(tmp_path):
    context = ParameterContext()
    path = tmp_path / "profile.json"
    profile = _profile(48)
    path.write_text(json.dumps(profile))
    flags = ["--draft-resident-experts", "48", "--draft-resident-profile", str(path)]
    params = RECIPE.parameters
    parser = argparse.ArgumentParser()
    params.add_arguments(parser, context)
    parsed = params.resolve(parser.parse_args(flags), None, "deepseek41", context)
    parsed.validate(context)
    assert parsed.draft_expert_ids == tuple(tuple(sorted(v)) for v in profile.values())
    args = parsed.reproduction_args(context)
    for flag, value in zip(flags[::2], flags[1::2], strict=True):
        assert args[args.index(flag) + 1] == value

    def identity(parameters):
        return {key: value for key, scope, value in parameters.manifest_parameters(context)
                if scope is ParameterScope.DRAFT_WEIGHT}

    assert "draft_resident_experts" not in identity(params)
    original = identity(parsed)
    assert original["draft_resident_experts"] == 48
    saved = {key: value for key, _, value in parsed.manifest_parameters(context)}
    assert json.loads(saved["draft_resident_profile"]) == {k: sorted(v) for k, v in profile.items()}
    profile["0"].reverse()
    path.write_text(json.dumps(profile))
    assert identity(replace(parsed)) == original
    profile["1"][0] = 0
    path.write_text(json.dumps(profile))
    assert identity(replace(parsed)) != original
    assert identity(parsed) == original
    rebuilt = params.from_manifest(saved)
    assert rebuilt.draft_expert_ids == parsed.draft_expert_ids
    assert identity(rebuilt) == original


@pytest.mark.parametrize("bad", [None, [], {}, {"0": [1, 2, 3]}, *(
    {**_profile(3), "1": ids} for ids in ([0, 1], [1, 1, 2], [0, -1, 2], [1, 2, 128], [False, 1, 2], [0, 1.0, 2])
)])
def test_invalid_resident_profiles(tmp_path, bad):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(bad))
    params = replace(RECIPE.parameters, draft_resident_experts=3, draft_resident_profile=str(profile))
    with pytest.raises(UsageError):
        params.validate(ParameterContext())


@pytest.mark.parametrize("count", [2, 129, True, 3.5])
def test_invalid_counts(count):
    with pytest.raises(UsageError):
        _ = replace(RECIPE.parameters, draft_resident_experts=count).draft_expert_ids


def test_duplicate_layer_rejected():
    profile = '{"0":[0,1,2],"0":[2,3,4],"1":[0,1,2],"2":[0,1,2]}'
    params = replace(RECIPE.parameters, draft_resident_experts=3, draft_resident_profile=profile)
    with pytest.raises(UsageError, match="duplicate layer"):
        params.validate(ParameterContext())


def test_profile_requires_positive_dspark_depth():
    params = RECIPE.parameters
    with pytest.raises(UsageError):
        _ = replace(params, draft_resident_profile="profile.json").draft_expert_ids
    for spec in (None, replace(params.speculation, method="dfly2", draft_tokens=5)):
        with pytest.raises(UsageError):
            _ = replace(params, draft_resident_experts=32, speculation=spec).draft_expert_ids
    assert replace(params, draft_resident_experts=16).draft_expert_ids == (tuple(range(16)),) * 3


@pytest.mark.parametrize("count", COUNTS)
def test_w4a8_draft_plans_and_storage(count):
    from b12x.gemm import bf16_gemv
    from b12x.moe import fused_moe

    for world in (1, 2, 3, 4, 6):
        local = 2304 // world
        geometry = fused_moe.MoEGeometry(num_experts=count, hidden_size=5120, intermediate_size=local)
        for compression in (None, "csf"):
            plan = fused_moe.plan_weights(
                source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
                activation=fused_moe.ActivationSpec(
                    mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=10.0,
                ),
                geometry=geometry,
                constraints=fused_moe.WeightPlanConstraints(scale_compression=compression),
            )
            assert plan.quant_modes == ("w4a8_mx",)
            assert plan.geometry.num_experts == plan._impl.num_experts == count
        removed = 3 * (128 - count)
        values = sum(torch.empty((removed, n, k // 2), dtype=torch.uint8, device="meta").nbytes
                     for n, k in ((2 * local, 5120), (5120, local)))
        scales = sum(torch.empty((removed, k // 32, n), dtype=torch.uint8, device="meta").nbytes
                     for n, k in ((2 * local, 5120), (5120, local)))
        assert draft_expert_savings(count, world) == (values, scales)
        assert values * world == removed * 17_694_720
        assert scales * world == removed * 1_105_920

    for rows in (1, 16, 112):
        route = fused_moe.plan_route_topk(fused_moe.RouteTopKInvocation(
            num_tokens=rows, num_experts=count, top_k=3, logits_dtype="float32",
            score_func="sqrtsoftplus", renormalize=True, has_correction_bias=True,
            has_valid_tokens=True, routed_scaling_factor=1.5,
        ))
        route.contract.validate_query(route.query, None)
        gate = bf16_gemv.plan(bf16_gemv.query_from_call(
            torch.empty(rows, 5120, dtype=torch.bfloat16),
            torch.empty(count, 5120, dtype=torch.bfloat16),
            out=torch.empty(rows, count),
        ))
        gate.contract.validate_query(gate.query, None)
        assert gate.query.out_features == route.query.num_experts == count


def _select(scores, ranking):
    reverse = ranking.flip(1).argsort(dim=1, descending=True, stable=True)[:, :3]
    ids = scores.shape[1] - 1 - reverse
    selected = scores.gather(1, ids)
    return ids, selected / selected.sum(1, keepdim=True) * 1.5


@torch.compile(fullgraph=True, backend="eager", dynamic=True)
def _compact_routes(logits, bias):
    scores = torch.nn.functional.softplus(logits).sqrt()
    return _select(scores, scores + bias)


@pytest.mark.parametrize("count", COUNTS)
def test_compact_top3_matches_masked_checkpoint(tmp_path, count):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(_profile(count)))
    params = replace(RECIPE.parameters, draft_resident_experts=count, draft_resident_profile=str(path))
    # Include exact ties, rank changes from correction bias and removed unmasked winners.
    columns = torch.arange(128, dtype=torch.float32)
    logits = torch.stack((columns / 8, -columns / 8, torch.zeros_like(columns), columns.remainder(7)))
    bias = columns.remainder(5) / 4
    scores = torch.nn.functional.softplus(logits).sqrt()
    for layer in params.draft_expert_ids:
        ids = torch.tensor(layer)
        indices = ids if count < 128 else None
        active = torch.zeros(128, dtype=torch.bool).index_fill_(0, ids, True)
        expected = _select(scores, (scores + bias).masked_fill(~active, -torch.inf))
        compact = _draft_gate_rows(logits.T, indices).T
        compact_bias = _draft_gate_rows(bias, indices)
        local, weights = _compact_routes(compact, compact_bias)
        assert torch.equal(ids[local], expected[0])
        torch.testing.assert_close(weights, expected[1], rtol=0, atol=0)
        if count == 128:
            assert compact_bias is bias


@pytest.mark.parametrize("count", (16, 24, 32, 48, 64, 96, 128))
def test_cuda_compact_router_fullgraph(count):
    import os

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("assign a CUDA device explicitly")
    from b12x.preparation import PreparationSession

    from hyperflare_recipes.components.moe import PreparedRouter, RouterScratch

    device = torch.device("cuda:0")
    ids = torch.tensor(sorted(_profile(count)["2"]), device=device)
    columns = torch.arange(128, dtype=torch.float32, device=device)
    logits = torch.stack((columns / 16, 8 - columns / 16, columns * 0, columns))
    bias = columns.remainder(3) / 4
    compact = logits.index_select(1, ids)
    live = torch.tensor([3], device=device, dtype=torch.int32)
    with torch.inference_mode(), PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        route = RouterScratch.allocate(4, device, experts=count, top_k=3)
        router = PreparedRouter(
            compact, route, session=session, name="draft.topk", score_func="sqrtsoftplus",
            renormalize=True, routed_scaling_factor=1.5, correction_bias=_draft_gate_rows(bias, ids),
            num_valid_tokens=live,
        ).functional(session=session)
        session.freeze()
        run = torch.compile(router, fullgraph=True)
        actual = run(compact, num_valid_tokens=live)
        scores = torch.nn.functional.softplus(logits[:3]).sqrt()
        active = torch.zeros(128, dtype=torch.bool, device=device).index_fill_(0, ids, True)
        expected = _select(scores, (scores + bias).masked_fill(~active, -torch.inf))
        assert torch.equal(ids[actual.ids[:3].long()], expected[0])
        torch.testing.assert_close(actual.weights[:3], expected[1])
        assert (actual.ids[3] == -1).all()
        assert (actual.weights[3] == 0).all()
