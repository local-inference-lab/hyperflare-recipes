# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and CPU validation tests for factored HC combine-norm-down and from-combined MXFP8 gate."""

from __future__ import annotations

import os

import pytest
import torch
from b12x.preparation import PreparationSession
from b12x.quantization import mxfp8

from hyperflare_recipes.components.hyperconnection_combine import (
    _combine_norm_down_factored_split4,
    _combine_norm_down_tiled_split4_no_norm,
    launch_tiled_combine_down,
    launch_tiled_combine_down_no_norm,
    warmup_tiled_combine_down,
    warmup_tiled_combine_down_no_norm,
)
from hyperflare_recipes.components.hyperconnection_gate import (
    PreparedHyperconnectionGate,
)


def _require_sm12x(rank: int):
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1 and an explicitly assigned CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda:0")
    cap = torch.cuda.get_device_capability(device)
    if cap not in ((12, 0), (12, 1)):
        pytest.skip("SM120/SM121 required")
    if cap == (12, 1) and rank != 256:
        pytest.skip("SM121 Triton hyperconnection gate is scoped to rank=256")
    return device


@pytest.mark.parametrize(
    "hidden,rank,rows,expect_factored",
    [
        (2048, 256, 256, False),
        (2048, 256, 1024, True),
        (2560, 320, 256, False),
    ],
)
@pytest.mark.parametrize("fuse_mlp", [False, True])
def test_factored_combine_down_and_from_combined_gate_match_reference(
    hidden: int, rank: int, rows: int, expect_factored: bool, fuse_mlp: bool
):
    device = _require_sm12x(rank)
    torch.manual_seed(42 + hidden + rows + int(fuse_mlp))
    streams = 4
    eps = 1e-6

    state = torch.randn((rows, streams * hidden), dtype=torch.bfloat16, device=device) * 0.5
    block = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
    inj = torch.randn((rows, streams), dtype=torch.bfloat16, device=device) * 0.25
    gain = torch.randn((streams * hidden,), dtype=torch.float32, device=device) * 0.2 + 1.0
    down_w = torch.randn((rank + 4, streams * hidden), dtype=torch.bfloat16, device=device) * 0.05
    gate_w = torch.randn((streams * hidden, rank), dtype=torch.bfloat16, device=device) * 0.05

    if fuse_mlp:
        shared_proj = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
        # Strided shared_gate (as produced by slicing packed router_and_gate)
        packed_buf = torch.randn((rows, 272), dtype=torch.bfloat16, device=device) * 0.5
        shared_gate = packed_buf[:, 256:257]
    else:
        shared_proj = None
        shared_gate = None

    comb_d = torch.empty_like(state)
    norm_d = torch.empty_like(state)
    bot_d = torch.empty((rows, rank), dtype=torch.bfloat16, device=device)
    out_d = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    ws_d = torch.empty((rows, streams * hidden), dtype=torch.bfloat16, device=device)

    ref_spec = warmup_tiled_combine_down(
        state, block, inj, gain, down_w, comb_d, norm_d, bot_d,
        eps=eps, has_next_injection=True, fuse_mlp=fuse_mlp,
    )
    nn_spec = warmup_tiled_combine_down_no_norm(
        state, block, inj, gain, down_w, comb_d, bot_d,
        eps=eps, has_next_injection=True, fuse_mlp=fuse_mlp,
    )
    expected_kernel = (
        _combine_norm_down_factored_split4 if expect_factored else _combine_norm_down_tiled_split4_no_norm
    )
    assert nn_spec[0] is expected_kernel

    ref_comb, ref_norm, ref_bot, ref_inj = launch_tiled_combine_down(
        state, block, inj, gain, down_w, spec=ref_spec,
        shared_projected=shared_proj, shared_gate=shared_gate,
    )
    nn_comb, nn_inv_rms, nn_bot, nn_inj = launch_tiled_combine_down_no_norm(
        state, block, inj, gain, down_w, spec=nn_spec,
        shared_projected=shared_proj, shared_gate=shared_gate,
    )

    torch.testing.assert_close(nn_comb, ref_comb, atol=0.0, rtol=0.0)
    reconstructed_norm = (
        nn_comb.float().view(rows, streams, hidden)
        * nn_inv_rms[:, :, None]
        * gain.view(1, streams, hidden)
    ).to(torch.bfloat16).view_as(ref_norm)
    torch.testing.assert_close(reconstructed_norm, ref_norm, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(nn_bot, ref_bot, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(nn_inj, ref_inj, atol=8e-2, rtol=2e-2)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        gate = PreparedHyperconnectionGate(
            bot_d, gate_w, norm_d, out_d, ws_d,
            session=session, name="hc_gate",
            allow_triton_gate=True, mxfp8_output_mode="mxfp8_only",
        )
        assert gate.supports_from_combined
        assert gate.outputs_mxfp8
        gate.functional(session=session)

        ref_mixed = gate(ref_bot, ref_norm)
        fc_mixed = gate.call_from_combined(ref_bot, nn_comb, nn_inv_rms, gain)
        torch.testing.assert_close(fc_mixed, ref_mixed, atol=2e-2, rtol=2e-2)

        # mxfp8_only mode -> enable_bf16_output -> bf16_and_mxfp8 mode
        _, enc_only = gate.call_from_combined_mxfp8(ref_bot, nn_comb, nn_inv_rms, gain)
        gate.enable_bf16_output()
        mx_bf16, enc_both = gate.call_from_combined_mxfp8(ref_bot, nn_comb, nn_inv_rms, gain)
        torch.cuda.synchronize(device)

        torch.testing.assert_close(mx_bf16, fc_mixed, atol=0.0, rtol=0.0)
        torch.testing.assert_close(enc_both[0].view(torch.uint8), enc_only[0].view(torch.uint8), atol=0.0, rtol=0.0)
        torch.testing.assert_close(enc_both[1], enc_only[1], atol=0.0, rtol=0.0)
        torch.testing.assert_close(enc_both[2], enc_only[2], atol=0.0, rtol=0.0)

        # Compare fused MXFP8 quantization (values, scale_rows, scale_mma) against b12x reference.
        ref_mx = mxfp8.quantize_mxfp8_rows_torch(mx_bf16)
        torch.testing.assert_close(
            enc_both[0].view(torch.uint8), ref_mx.values.view(torch.uint8), atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            enc_both[1], ref_mx.scale_rows.view(torch.uint8), atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            enc_both[2].permute(3, 4, 1, 5, 2, 0), ref_mx.scale_mma.view(torch.uint8), atol=0.0, rtol=0.0
        )


def test_no_norm_launch_and_gate_from_combined_validate_operands():
    tokens, hidden, rank = 128, 512, 256
    state = torch.zeros((tokens, 4 * hidden), dtype=torch.bfloat16)
    block = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    inj = torch.zeros((tokens, 4), dtype=torch.bfloat16)
    gain = torch.ones((4 * hidden,), dtype=torch.float32)
    down_w = torch.zeros((rank + 4, 4 * hidden), dtype=torch.bfloat16)
    bad_spec = (object(), (1, 1, 1), {"H": hidden, "S": 4, "FUSE_MLP": False}, (1, 1, 1), {"R": rank}, rank + 4, tokens)
    with pytest.raises(ValueError, match="unsupported tiled combine_down_no_norm kernel"):
        launch_tiled_combine_down_no_norm(state, block, inj, gain, down_w, spec=bad_spec)

    valid_spec = (
        _combine_norm_down_factored_split4,
        (1, 1, 1),
        {"H": hidden, "S": 4, "DOWN_ROWS": rank + 4, "FUSE_MLP": False},
        (1, 1, 1),
        {"R": rank},
        rank + 4,
        tokens,
    )
    with pytest.raises(ValueError, match="contiguous BF16"):
        launch_tiled_combine_down_no_norm(state[: tokens - 1], block, inj, gain, down_w, spec=valid_spec)

    gate = PreparedHyperconnectionGate.__new__(PreparedHyperconnectionGate)
    gate.implementation = "triton_bptr_4acc"
    gate._fc_grid = (1, 1, 1)
    gate._fc_options = {}
    gate._mxfp8_mode = "mxfp8_only"
    gate._mxfp8_options = {"WRITE_BF16": False}
    gate._mxfp8_layout = ()
    gate.rows, gate.rank, gate.hidden, gate.streams = tokens, rank, hidden, 4
    src = torch.zeros((tokens, rank), dtype=torch.bfloat16)
    inv_rms = torch.ones((tokens, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="source"):
        gate.call_from_combined(src[: tokens - 1], state, inv_rms, gain)
    with pytest.raises(ValueError, match="inv_rms"):
        gate.call_from_combined_mxfp8(src, state, inv_rms.to(torch.bfloat16), gain)
