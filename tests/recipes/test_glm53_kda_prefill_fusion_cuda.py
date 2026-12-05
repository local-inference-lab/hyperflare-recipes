# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity tests for GLM-5.3 KDA prefill MXFP8 norm fusion and zero-copy projections."""

import os

import pytest
import torch
from b12x.gemm.blockscaled import pack_mxfp8_linear_weight

from hyperflare_recipes.components.block_fp8 import BlockFP8Projection
from hyperflare_recipes.components.linear import (
    PreparedProjectionGroup,
    prepare_projection,
)
from hyperflare_recipes.components.weights import GroupedLinearWeights
from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
from hyperflare_recipes.recipes.glm53.kda import KDAScratch
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)


def _make_mxfp8_weight(out_features: int, in_features: int, device, seed: int):
    gen = torch.Generator(device=device).manual_seed(seed)
    raw = torch.randn((out_features, in_features), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    vals = raw.to(torch.float8_e4m3fn)
    scales = torch.full((out_features, in_features // 32), 127, dtype=torch.uint8, device=device)
    return pack_mxfp8_linear_weight(vals, scales)


def test_kda_scratch_shared_encoded_o_proj_scoped_to_scratch():
    device = torch.device("cuda", 0)
    sc_a = KDAScratch.allocate(256, 32, device)
    sc_b = KDAScratch.allocate(256, 32, device)
    slice_128 = sc_a.rows(128)
    slice_256 = sc_a.rows(256)

    enc_1 = slice_128.shared_encoded_o_proj(128)
    enc_2 = sc_a.shared_encoded_o_proj(128)
    assert enc_1 is enc_2
    assert enc_1.values.shape[0] == 128

    enc_256 = slice_256.shared_encoded_o_proj(256)
    assert enc_256 is not enc_1
    assert enc_256.values.shape[0] == 256

    # Distinct KDAScratch owners never share encoded buffers.
    enc_b = sc_b.shared_encoded_o_proj(128)
    assert enc_b is not enc_1
    assert enc_b.values.data_ptr() != enc_1.values.data_ptr()


@torch.no_grad()
def test_projection_group_call_parts_matches_combined_output_and_compiles():
    device = torch.device("cuda", 0)
    rows, in_features, w0, w1 = 128, 512, 768, 192
    part0 = _make_mxfp8_weight(w0, in_features, device, seed=11)
    part1 = _make_mxfp8_weight(w1, in_features, device, seed=12)
    grouped = GroupedLinearWeights((part0, part1), (w0, w1))
    alt0 = _make_mxfp8_weight(w0, in_features, device, seed=13)
    alt1 = _make_mxfp8_weight(w1, in_features, device, seed=14)
    alt_grouped = GroupedLinearWeights((alt0, alt1), (w0, w1))

    source = torch.randn((rows, in_features), device=device, dtype=torch.bfloat16)
    out_buf = torch.empty((rows, w0 + w1), device=device, dtype=torch.bfloat16)
    staging = torch.empty((rows, w0), device=device, dtype=torch.bfloat16)
    arena = ScratchArena(device, overlap=False)

    with RecordedPreparationSession(device=device, checkpoint="test", workload_schema="kda-parts",
                                    numerical_policy="default") as session:
        session.register_scratch(arena)
        group = prepare_projection(source, grouped, out_buf, session=session,
                                   name="kda.input_proj", workspace=arena,
                                   activation_mode="auto", staging=staging)
        assert isinstance(group, PreparedProjectionGroup)
        group.functional(session=session)
        session.tune()
        arena.release_preparation()

        combined = group(source)
        p0, p1 = group.call_parts(source)
        assert p0.is_contiguous() and p1.is_contiguous()
        torch.testing.assert_close(p0, combined[:, :w0], rtol=0, atol=0)
        torch.testing.assert_close(p1, combined[:, w0:], rtol=0, atol=0)

        # Runtime weight override under torch.compile(fullgraph=True).
        combined_alt = group(source, weight=alt_grouped)
        compiled_parts = torch.compile(lambda x: group.call_parts(x, weight=alt_grouped), fullgraph=True)
        ap0, ap1 = compiled_parts(source)
        torch.testing.assert_close(ap0, combined_alt[:, :w0], rtol=0, atol=0)
        torch.testing.assert_close(ap1, combined_alt[:, w0:], rtol=0, atol=0)


@torch.no_grad()
def test_fused_gated_rmsnorm_mxfp8_o_proj_matches_unfused_and_runtime_weights():
    device = torch.device("cuda", 0)
    rows, heads, head_dim, hidden = 128, 16, 128, 512
    width = heads * head_dim
    w_o = _make_mxfp8_weight(hidden, width, device, seed=21)
    w_o_alt = _make_mxfp8_weight(hidden, width, device, seed=22)

    rec = torch.randn((rows, heads, head_dim), device=device, dtype=torch.bfloat16)
    z = torch.randn((rows, heads, head_dim), device=device, dtype=torch.bfloat16)
    norm_w = torch.ones((head_dim,), device=device, dtype=torch.bfloat16)
    live = torch.tensor([rows], device=device, dtype=torch.int32)
    sc = KDAScratch.allocate(rows, heads, device)
    out_ref = torch.empty((rows, hidden), device=device, dtype=torch.bfloat16)
    out_fused = torch.empty((rows, hidden), device=device, dtype=torch.bfloat16)
    arena = ScratchArena(device, overlap=False)

    with RecordedPreparationSession(device=device, checkpoint="test", workload_schema="kda-norm-mxfp8",
                                    numerical_policy="default") as session:
        session.register_scratch(arena)
        encoded = sc.shared_encoded_o_proj(rows)
        proj_ref = prepare_projection(sc.gated, w_o, out_ref, session=session,
                                      name="o_proj_ref", workspace=arena, activation_mode="auto")
        proj_fused = prepare_projection(sc.gated, w_o, out_fused, session=session,
                                        name="o_proj_fused", workspace=arena,
                                        activation_mode="auto", encoded=encoded)
        norm_ref = PreparedGatedRMSNorm(rec, z, norm_w, sc.gated.view(rows, heads, head_dim), live, eps=1e-6)
        norm_fused = PreparedGatedRMSNorm(rec, z, norm_w, None, live, eps=1e-6, encoded=encoded)

        proj_ref.functional(session=session)
        proj_fused.functional(session=session)
        norm_ref.functional(session=session, dynamic_live=True)
        norm_fused.functional(session=session, dynamic_live=True)
        session.tune()
        arena.release_preparation()

        assert norm_fused.encoded
        assert proj_fused.encoded_layout is not None

        def run_fused(x_rec, x_z, x_live, weight=None):
            bases = tuple(torch.empty(shape, dtype=dtype, device=x_rec.device)
                          for shape, dtype in proj_fused.encoded_layout)
            norm_fused(x_rec, x_z, encoded_bases=bases, live=x_live)
            return proj_fused(x_rec.reshape(rows, -1), encoded_bases=bases, weight=weight)

        # Static weight parity (bitwise identical when o_proj uses MXFP8 quantized mode).
        gated_ref = norm_ref(rec, z, live=live)
        y_ref = proj_ref(gated_ref.reshape(rows, -1))
        y_fused = torch.compile(run_fused, fullgraph=True)(rec, z, live)
        torch.testing.assert_close(y_fused, y_ref, rtol=1e-2, atol=1e-2)

        # Runtime weight override exercises the Dynamo-safe scale_mma inverse permute under fullgraph compile.
        y_ref_alt = proj_ref(gated_ref.reshape(rows, -1), weight=w_o_alt)
        y_fused_alt = torch.compile(lambda r, g, l: run_fused(r, g, l, weight=w_o_alt), fullgraph=True)(
            rec, z, live
        )
        torch.testing.assert_close(y_fused_alt, y_ref_alt, rtol=1e-2, atol=1e-2)


def test_block_fp8_projection_avoids_copy_when_output_layout_matches(monkeypatch):
    from types import SimpleNamespace
    import hyperflare_recipes.components.block_fp8 as block_fp8_mod

    device = torch.device("cuda", 0)
    expected = torch.randn((8, 16), device=device, dtype=torch.bfloat16)
    proj = object.__new__(BlockFP8Projection)
    proj.output = None
    proj.output_layout = (tuple(expected.shape), expected.stride(), expected.dtype)
    proj.weight = SimpleNamespace(values=None, scales=None)
    proj.plan = object()
    proj.workspace_nbytes = 0
    monkeypatch.setattr(block_fp8_mod, "_project", lambda *args, **kwargs: expected)
    actual = proj(torch.empty((8, 32), device=device, dtype=torch.bfloat16))
    assert actual is expected

    # Non-contiguous target layout still copies into the prepared strided layout.
    proj.output_layout = (tuple(expected.shape), (1, 8), expected.dtype)
    strided = proj(torch.empty((8, 32), device=device, dtype=torch.bfloat16))
    assert strided is not expected
    assert strided.stride() == (1, 8)
    torch.testing.assert_close(strided, expected, rtol=0, atol=0)
