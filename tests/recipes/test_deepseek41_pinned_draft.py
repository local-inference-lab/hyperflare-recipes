# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""The tiered draft directory and DSpark router must agree after a recipe rebuild."""

import json
from dataclasses import replace

import pytest
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.registry import resolve

from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE


def _profile():
    return {str(i): list(range(127, 127 - n, -1)) for i, n in enumerate((100, 64, 36))}


def _export(source):
    model = resolve("deepseek-v4.1-flash-1214", recipes=(RECIPE,))
    args = parse_args([
        "export", model.checkpoint.alias, "--tp", "1", "--enable-offload", "--offload-only",
        "--offload-cross-layer-slabs", "--offload-draft-experts", "tiered",
        "--mtp-draft-tokens", "7", "--offload-draft-profile", source,
    ], recipes=(RECIPE,))
    params = preparation.resolve_parameters(model, args)
    ctx = ParameterContext(
        recipe=RECIPE, checkpoint=model.checkpoint, root=params, defaults=RECIPE.parameters,
        world_size=1, lcm_shards=1, command="export",
    )
    params.validate(ctx)
    return params, ctx


def test_profile_survives_export_without_the_input_file(tmp_path):
    profile = _profile()
    path = tmp_path / "draft.json"
    path.write_text(json.dumps(profile))
    params, ctx = _export(str(path))
    expected = tuple(128 * int(i) + e for i, ids in profile.items() for e in sorted(ids))
    assert params.pinned_draft_ids == expected
    assert params.draft_expert_ids is None
    manifest = params.manifest_parameters(ctx)
    encoded = json.dumps({i: sorted(ids) for i, ids in profile.items()}, separators=(",", ":"))
    assert ("offload_draft_profile", ParameterScope.DEPLOYMENT, encoded) in manifest
    path.unlink()
    restored = RECIPE.parameters.from_manifest({key: value for key, _, value in manifest})
    restored.validate(replace(ctx, root=restored))
    assert restored.pinned_draft_ids == expected
    assert restored.without_speculation().pinned_draft_ids is None
    assert restored.filter_world_sizes((1, 2), ctx) == (1,)
    profile["2"][0] = 0
    other, other_ctx = _export(json.dumps(profile))
    assert other.pinned_draft_ids != expected
    assert other.manifest_parameters(other_ctx) != manifest


def test_reject_incompatible_draft_placement():
    params, ctx = _export(json.dumps(_profile()))
    for changes in (
        {"tiered_moe_offload": replace(params.tiered_moe_offload, cross_layer_slabs=False)},
        {"offload_draft_experts": 1},
        {"speculation": None},
        {"offload_draft_profile": None, "offload_draft_resident_first": True},
    ):
        invalid = replace(params, **changes)
        with pytest.raises(UsageError, match="draft|DSpark"):
            invalid.validate(replace(ctx, root=invalid))
    with pytest.raises(UsageError):
        params.validate(replace(ctx, world_size=2, lcm_shards=2))


def test_reject_invalid_expert_lists():
    profile = _profile()
    malformed = [
        '{"0":[],' + json.dumps(profile)[1:],
        json.dumps({"0": profile["0"], "1": profile["1"]}),
        json.dumps({**profile, "3": []}),
        json.dumps({**profile, "1": profile["1"][:-1]}),
        json.dumps({**profile, "2": "not a list"}),
    ]
    for value in (126, 128, -1, True, 0.5):
        malformed.append(json.dumps({**profile, "0": [value, *profile["0"][1:]]}))
    for source in malformed:
        with pytest.raises(UsageError):
            _export(source)


def test_compact_profile_keeps_equal_size_checkpoint_slices():
    params, _ = _export(json.dumps(_profile()))
    profile = {str(i): [127, 0, i + 1] for i in range(3)}
    compact = replace(params, offload_draft_experts=None, offload_draft_profile=None,
                      draft_resident_experts=3, draft_resident_profile=json.dumps(profile))
    assert compact.draft_expert_ids == ((0, 1, 127), (0, 2, 127), (0, 3, 127))
    assert compact.pinned_draft_ids is None
