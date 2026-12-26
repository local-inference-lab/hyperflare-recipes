# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import torch
from b12x.quantization import mxfp8
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.execution import GraphSignature

from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig, _packed_rounds
from hyperflare_recipes.recipes.deepseek41.decoder import persistent_mma_pads, share_catalog_mma_pads
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE


def _config(capacity, budget=64, *, intermediate=True):
    params = RECIPE.parameters
    return PreparationConfig(parameters=replace(
        params, max_concurrency=16, dspark_intermediate_widths=intermediate,
        speculation=replace(params.speculation, token_capacity=capacity, graph_budget=budget),
    ))


@pytest.mark.parametrize("cap", (8, 15, 16, 31, 32, 64))
def test_packed_programs_have_explicit_depth_and_bounds(cap):
    config = _config(cap)
    rounds = _packed_rounds(config)
    assert len(set(rounds)) == len(rounds) <= 64
    assert config.completion_token_capacity == 8
    assert (16, 1) in config.speculative_shapes
    for batch, width, rows, depth in rounds:
        graph = GraphSignature(
            "speculative", batch, width, ("row_slot_ids", "speculative_prefix_limits"),
            speculation_enabled=True, packed_token_capacity=rows, draft_tokens=depth, confidence_width=depth,
        )
        assert graph.token_capacity in (2, 4, 8)
        assert graph.draft_tokens == width - 1
        assert batch < graph.packed_token_capacity <= min(batch * width, cap)
    for program in ((16, 2, 32, 1), (8, 2, 16, 1), (4, 4, 16, 3), (1, 8, 8, 7)):
        assert (program in rounds) == (cap >= program[2])


def test_depth_endpoints_are_budgeted():
    with pytest.raises(ValueError, match="graph budget"):
        _config(64, 12)
    default = _packed_rounds(_config(64, intermediate=False))
    assert all(width == 8 for _, width, _, _ in default)
    assert (16, 8, 32, 7) in default


def test_catalog_reuses_only_matching_scale_padding():
    rounds = _packed_rounds(_config(64, budget=48))
    pads = {}

    def pad(mode, rows):
        shape = mxfp8.dense_rows_storage_shapes(rows, 5120)[2]
        return persistent_mma_pads(((shape, torch.uint8),), torch.device("cpu"), mode=mode, rows=rows)[0]

    with share_catalog_mma_pads():
        for batch, _, tokens, depth in rounds:
            for mode, rows in (("verify", tokens), ("draft", batch * depth)):
                tensor = pad(mode, rows)
                assert pads.setdefault((mode, rows), tensor) is tensor
        assert len(pads) < len(rounds)
        assert len({t.data_ptr() for t in pads.values()}) == len(pads)
        pads["verify", 32].fill_(127)
        assert not pads["verify", 16].any()
        assert not pads["draft", 16].any()
    with share_catalog_mma_pads():
        assert not pad("verify", 32).any()


def test_intermediate_widths_require_adaptive_dspark():
    params = replace(RECIPE.parameters, dspark_intermediate_widths=True)
    params.validate(ParameterContext())
    for spec in (None, replace(params.speculation, adaptive=False, draft_prefix_selection="cpu"),
                 replace(params.speculation, draft_tokens=0, mtp_only=False,
                         graph_budget=None, draft_prefix_selection="cpu"),
                 replace(params.speculation, method="dfly2", draft_tokens=5)):
        with pytest.raises(UsageError):
            replace(params, speculation=spec).validate(ParameterContext())
