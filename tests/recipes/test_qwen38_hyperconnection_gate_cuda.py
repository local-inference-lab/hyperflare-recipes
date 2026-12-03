# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and selection tests for the SM120 prefill hyperconnection gate."""

from __future__ import annotations

import os

import pytest
import torch


def _requires_cuda() -> None:
    if os.getenv("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")


def _reference_gate(bottleneck: torch.Tensor, weight: torch.Tensor, normalized: torch.Tensor) -> torch.Tensor:
    from b12x.norm.hyperconnection import reference

    logits = torch.nn.functional.linear(bottleneck, weight)
    return reference.gate_mean(normalized, logits, streams=4)


def _make_hc_module(device: torch.device, *, has_injection: bool, seed: int) -> torch.nn.Module:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    module = torch.nn.Module()
    module.hc_count = 4
    module.hidden_size = 2560
    module.hc_norm = torch.nn.Module()
    module.hc_norm.weight = torch.nn.Parameter((torch.randn(10240, generator=gen) * 0.05).to(device), requires_grad=False)
    module.hc_norm.eps = 1e-6
    module.input_mix_weight_down = torch.nn.Module()
    module.input_mix_weight_down.weight = torch.nn.Parameter(
        (torch.randn(320, 10240, generator=gen) * 0.01).bfloat16().to(device), requires_grad=False
    )
    module.input_mix_weight_up = torch.nn.Module()
    module.input_mix_weight_up.weight = torch.nn.Parameter(
        (torch.randn(10240, 320, generator=gen) * 0.05).bfloat16().to(device), requires_grad=False
    )
    if has_injection:
        module.block_inject_weight = torch.nn.Module()
        module.block_inject_weight.weight = torch.nn.Parameter(
            (torch.randn(4, 10240, generator=gen) * 0.01).bfloat16().to(device), requires_grad=False
        )
    else:
        module.block_inject_weight = None
    return module


def test_sm120_hyperconnection_gate_guard_rejects_sm103_and_sm121(monkeypatch):
    """The SM120 Triton hyperconnection gate helper opts out on SM103 and SM121."""
    from hyperflare_recipes.components.hyperconnection_gate import _is_sm120

    device = torch.device("cuda:0")
    for cap, expected in (((10, 3), False), ((12, 1), False), ((12, 0), True)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
        assert _is_sm120(device) is expected
    assert _is_sm120(torch.device("cpu")) is False


@pytest.mark.parametrize("rows", [1, 16, 64, 100, 128, 512, 520, 2048, 4096])
def test_prepared_hyperconnection_gate_prefill_matches_reference(rows: int):
    _requires_cuda()
    from b12x.norm.hyperconnection import reference
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate

    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(1000 + rows)
    weight = (torch.randn((10240, 320), generator=gen) * 0.05).bfloat16().to(device).contiguous()
    proj_down = (torch.randn((rows, 320), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    normalized = (torch.randn((rows, 10240), generator=gen) * 0.5).bfloat16().to(device).contiguous()

    bottleneck = reference.scaled_silu(proj_down, streams=4)
    expected = _reference_gate(bottleneck, weight, normalized)

    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-gate-prefill-{rows}",
        workload_schema="test-hc-gate",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        src_example = torch.zeros((rows, 320), dtype=torch.bfloat16, device=device)
        norm_example = torch.zeros((rows, 10240), dtype=torch.bfloat16, device=device)
        out_example = torch.zeros((rows, 2560), dtype=torch.bfloat16, device=device)
        ws_example = torch.zeros((rows, 10240), dtype=torch.bfloat16, device=device)
        gate = PreparedHyperconnectionGate(
            src_example, weight, norm_example, out_example, ws_example,
            session=session, name="gate", allow_triton_gate=True,
        )
        gate.functional(session=session)
        if gate.plan is not None:
            session.tune(show_progress=False)

        cap = torch.cuda.get_device_capability(device)
        if cap == (12, 0) and rows >= 64:
            expected_bm = 128 if rows >= 512 else 64
            assert gate.implementation == "triton_bptr_4acc"
            assert gate.plan is None
            assert gate._options["BM"] == expected_bm
            assert gate._options["CHECK_M"] is (rows % expected_bm != 0)
            assert gate._options["EVICT_NORM"] is (rows >= 4096)
        else:
            assert gate.plan is not None and gate.implementation is None

        eager_out = gate(bottleneck, normalized)
        torch.testing.assert_close(eager_out, expected, rtol=1e-2, atol=2e-2)

        def run():
            return gate(bottleneck, normalized)

        compiled = aot_forward(run)
        compiled_out = compiled(run)
        torch.testing.assert_close(compiled_out, eager_out, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("rows", [1, 64, 512])
def test_prepared_hyperconnection_gate_default_preserves_b12x(rows: int):
    _requires_cuda()
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate

    device = torch.device("cuda:0")
    weight = torch.zeros((10240, 320), dtype=torch.bfloat16, device=device)
    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-gate-default-{rows}",
        workload_schema="test-hc-gate",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        src_example = torch.zeros((rows, 320), dtype=torch.bfloat16, device=device)
        norm_example = torch.zeros((rows, 10240), dtype=torch.bfloat16, device=device)
        out_example = torch.zeros((rows, 2560), dtype=torch.bfloat16, device=device)
        ws_example = torch.zeros((rows, 10240), dtype=torch.bfloat16, device=device)
        gate = PreparedHyperconnectionGate(
            src_example, weight, norm_example, out_example, ws_example,
            session=session, name="gate",
        )
        assert gate.plan is not None
        assert gate.implementation is None


def test_prepared_hyperconnection_gate_inactive_zeros_and_live_nan():
    _requires_cuda()
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.hyperconnection_gate import PreparedHyperconnectionGate

    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120 Triton hyperconnection gate")

    rows = 520
    gen = torch.Generator(device="cpu").manual_seed(4242)
    weight = (torch.randn((10240, 320), generator=gen) * 0.05).bfloat16().to(device).contiguous()
    bottleneck = (torch.randn((rows, 320), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    normalized = (torch.randn((rows, 10240), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    # Mark trailing rows inactive (zero) and inject a NaN on a single live row.
    bottleneck[512:].zero_()
    normalized[512:].zero_()
    normalized[17, 128] = float("nan")

    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint="test-hc-gate-nan-zeros",
        workload_schema="test-hc-gate",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        src_example = torch.zeros((rows, 320), dtype=torch.bfloat16, device=device)
        norm_example = torch.zeros((rows, 10240), dtype=torch.bfloat16, device=device)
        out_example = torch.zeros((rows, 2560), dtype=torch.bfloat16, device=device)
        ws_example = torch.zeros((rows, 10240), dtype=torch.bfloat16, device=device)
        gate = PreparedHyperconnectionGate(
            src_example, weight, norm_example, out_example, ws_example,
            session=session, name="gate", allow_triton_gate=True,
        )
        gate.functional(session=session)
        assert gate.implementation == "triton_bptr_4acc"

        out = gate(bottleneck, normalized)
        assert torch.all(out[512:] == 0)
        assert torch.isnan(out[17, 128]).item()
        assert torch.isfinite(out[:17]).all()
        assert torch.isfinite(out[18:512]).all()


@pytest.mark.parametrize("rows", [1, 16, 64, 128, 512, 2048])
@pytest.mark.parametrize("has_injection", [True, False])
def test_prepared_hyperconnection_mix_runtime_compiled_parity(rows: int, has_injection: bool):
    _requires_cuda()
    from b12x.norm.hyperconnection import reference
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.qwen38.hyperconnection import (
        HyperconnectionScratch,
        PreparedHyperconnection,
    )

    device = torch.device("cuda:0")
    module = _make_hc_module(device, has_injection=has_injection, seed=2000 + rows + int(has_injection))
    gen = torch.Generator(device="cpu").manual_seed(3000 + rows)
    residual = (torch.randn((rows, 10240), generator=gen) * 0.25).bfloat16().to(device).contiguous()

    expected_norm = reference.grouped_rmsnorm(residual, module.hc_norm.weight, streams=4, eps=1e-6)
    expected_down = torch.nn.functional.linear(expected_norm, module.input_mix_weight_down.weight)
    expected_bottleneck = reference.scaled_silu(expected_down, streams=4)
    expected_logits = torch.nn.functional.linear(expected_bottleneck, module.input_mix_weight_up.weight)
    expected_mixed = reference.gate_mean(expected_norm, expected_logits, streams=4)
    expected_inj = (
        torch.nn.functional.linear(expected_norm, module.block_inject_weight.weight)
        if has_injection
        else None
    )

    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-mix-prefill-{rows}-{int(has_injection)}",
        workload_schema="test-hc-mix",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        scratch = HyperconnectionScratch.allocate(rows, device)
        priming = torch.zeros_like(scratch.normalized)
        hc = PreparedHyperconnection(
            module, scratch, priming_state=priming, session=session, name="hc",
            allow_triton_gate=True,
        )
        hc.functional(session=session)
        session.tune(show_progress=False)

        if torch.cuda.get_device_capability(device) == (12, 0) and rows >= 64:
            assert hc.gate.implementation == "triton_bptr_4acc"
        else:
            assert hc.gate.plan is not None

        out_buf = torch.empty((rows, 2560), dtype=torch.bfloat16, device=device)
        inj_buf = torch.empty((rows, 4), dtype=torch.bfloat16, device=device) if has_injection else None

        def run():
            mixed, inj = hc.mix_runtime(residual)
            out_buf.copy_(mixed)
            if inj is not None:
                inj_buf.copy_(inj)

        compiled = aot_forward(run)
        compiled(run)
        torch.testing.assert_close(out_buf, expected_mixed, rtol=2e-2, atol=2e-2)
        if has_injection:
            torch.testing.assert_close(inj_buf, expected_inj, rtol=2e-2, atol=2e-2)
