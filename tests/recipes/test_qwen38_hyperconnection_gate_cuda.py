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


def test_sm120_combine_norm_guard_and_thresholds(monkeypatch):
    """SM120 combine_norm rejects SM103/SM121 and enforces the 64/1024 token thresholds."""
    from hyperflare_recipes.components.hyperconnection_combine import supports_triton_combine_norm

    device = torch.device("cuda:0")
    for cap in ((10, 3), (12, 1)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
        assert supports_triton_combine_norm(4096, device, fuse_mlp=False) is False
        assert supports_triton_combine_norm(4096, device, fuse_mlp=True) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    assert supports_triton_combine_norm(63, device, fuse_mlp=True) is False
    assert supports_triton_combine_norm(64, device, fuse_mlp=True) is True
    assert supports_triton_combine_norm(1023, device, fuse_mlp=False) is False
    assert supports_triton_combine_norm(1024, device, fuse_mlp=False) is True
    assert supports_triton_combine_norm(4096, torch.device("cpu"), fuse_mlp=True) is False


@pytest.mark.parametrize("rows", [64, 512, 1024, 2048, 4096])
@pytest.mark.parametrize("fuse_mlp", [False, True])
def test_triton_combine_norm_compiled_parity(rows: int, fuse_mlp: bool):
    _requires_cuda()
    from b12x.norm.hyperconnection import reference
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.qwen38.hyperconnection import (
        HyperconnectionScratch,
        PreparedHyperconnection,
    )

    device = torch.device("cuda:0")
    first_mod = _make_hc_module(device, has_injection=True, seed=5000 + rows)
    second_mod = _make_hc_module(device, has_injection=True, seed=6000 + rows)
    gen = torch.Generator(device="cpu").manual_seed(7000 + rows + int(fuse_mlp))
    residual = (torch.randn((rows, 10240), generator=gen) * 0.25).bfloat16().to(device).contiguous()
    routed = (torch.randn((rows, 2560), generator=gen) * 0.25).bfloat16().to(device).contiguous()
    shared = (torch.randn((rows, 2560), generator=gen) * 0.25).bfloat16().to(device).contiguous()
    sgate = (torch.randn((rows, 1), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    packed_inj = (torch.randn((rows, 336), generator=gen) * 0.5).bfloat16().to(device).contiguous()
    injection = packed_inj[:, 320:324]

    block = routed + shared * torch.sigmoid(sgate) if fuse_mlp else routed
    expected_comb = reference.combine(residual, block, injection, streams=4)
    expected_norm = reference.grouped_rmsnorm(expected_comb, second_mod.hc_norm.weight, streams=4, eps=1e-6)

    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint=f"test-hc-cn-{rows}-{int(fuse_mlp)}",
        workload_schema="test-hc-cn",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        scratch = HyperconnectionScratch.allocate(rows, device)
        priming = torch.zeros_like(scratch.normalized)

        # Default allow_triton_combine_norm=False must stay on b12x regardless of row count.
        first_default = PreparedHyperconnection(
            first_mod, scratch, priming_state=priming, session=session, name="first_default",
        )
        second_default = PreparedHyperconnection(
            second_mod, scratch, priming_state=priming, session=session, name="second_default",
        )
        first_default.prepare_combine_norm(
            second_default, priming_state=priming, session=session, name="cn_default",
            fuse_mlp=fuse_mlp,
        )
        assert "combine_norm" in first_default.plans
        assert first_default._triton_combine_norm is None
        assert first_default._triton_combine_norm_mlp is None

        first = PreparedHyperconnection(
            first_mod, scratch, priming_state=priming, session=session, name="first",
            allow_triton_gate=True,
        )
        second = PreparedHyperconnection(
            second_mod, scratch, priming_state=priming, session=session, name="second",
            allow_triton_gate=True,
        )
        first.prepare_combine_norm(
            second, priming_state=priming, session=session, name="cn",
            fuse_mlp=fuse_mlp, allow_triton_combine_norm=True,
        )
        first.functional(session=session)
        second.functional(session=session)
        session.tune(show_progress=False)

        expect_triton = (
            torch.cuda.get_device_capability(device) == (12, 0)
            and rows >= (64 if fuse_mlp else 1024)
        )
        if expect_triton:
            assert "combine_norm" not in first.plans
            if fuse_mlp:
                assert first._triton_combine_norm_mlp is not None
                assert first._triton_combine_norm is None
            else:
                assert first._triton_combine_norm is not None
                assert first._triton_combine_norm_mlp is None
        else:
            assert "combine_norm" in first.plans

        out_comb = torch.empty_like(residual)
        out_norm = torch.empty_like(residual)

        def run():
            if fuse_mlp and first._triton_combine_norm_mlp is not None:
                c, n = first.combine_norm_mlp_runtime(residual, routed, shared, sgate, injection)
            else:
                c, n = first.combine_norm_runtime(residual, block, injection)
            out_comb.copy_(c)
            out_norm.copy_(n)

        aot_forward(run)(run)
        torch.testing.assert_close(out_comb, expected_comb, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out_norm, expected_norm, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("rows", [512, 2048])
def test_combine_norm_exact_bf16_rounding_compiled(rows: int):
    """FUSE_MLP=True matches unfused routed + shared * sigmoid(gate) bit-for-bit under aot_forward."""
    _requires_cuda()
    from ignition.preparation.aot import aot_forward
    from hyperflare_recipes.components.hyperconnection_combine import (
        launch_combine_norm,
        warmup_combine_norm,
    )

    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120 Triton combine_norm kernel")

    gen = torch.Generator(device=device).manual_seed(9000 + rows)
    state = (torch.randn((rows, 10240), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    gain = (1.0 + torch.randn(10240, generator=gen, dtype=torch.float32, device=device) * 0.05).contiguous()
    routed = (torch.randn((rows, 2560), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    shared = (torch.randn((rows, 2560), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    sgate = (torch.randn((rows, 1), generator=gen, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    inj = (torch.randn((rows, 336), generator=gen, dtype=torch.bfloat16, device=device) * 0.5)[:, 320:324]
    blk = routed + shared * torch.sigmoid(sgate)

    c_tmp, n_tmp = torch.empty_like(state), torch.empty_like(state)
    g_plain, o_plain = warmup_combine_norm(state, blk, inj, gain, c_tmp, n_tmp, eps=1e-6, fuse_mlp=False)
    g_fused, o_fused = warmup_combine_norm(state, routed, inj, gain, c_tmp, n_tmp, eps=1e-6, fuse_mlp=True)
    out_p = [torch.empty_like(state), torch.empty_like(state)]
    out_f = [torch.empty_like(state), torch.empty_like(state)]

    def run():
        cp, np_ = launch_combine_norm(state, blk, inj, gain, grid=g_plain, options=o_plain)
        cf, nf = launch_combine_norm(
            state, routed, inj, gain, grid=g_fused, options=o_fused,
            shared_projected=shared, shared_gate=sgate,
        )
        out_p[0].copy_(cp)
        out_p[1].copy_(np_)
        out_f[0].copy_(cf)
        out_f[1].copy_(nf)

    aot_forward(run)(run)
    assert torch.equal(out_f[0], out_p[0])
    assert torch.equal(out_f[1], out_p[1])


def test_triton_combine_norm_inactive_zeros_and_live_nan():
    _requires_cuda()
    from hyperflare_recipes.components.hyperconnection_combine import (
        launch_combine_norm,
        warmup_combine_norm,
    )

    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120 Triton combine_norm kernel")

    rows = 128
    gen = torch.Generator(device=device).manual_seed(9191)
    state = (torch.randn((rows, 10240), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    gain = (1.0 + torch.randn(10240, generator=gen, dtype=torch.float32, device=device) * 0.05).contiguous()
    routed = (torch.randn((rows, 2560), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    shared = (torch.randn((rows, 2560), generator=gen, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    sgate = (torch.randn((rows, 1), generator=gen, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    inj = (torch.randn((rows, 4), generator=gen, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    state[100:].zero_()
    routed[100:].zero_()
    shared[100:].zero_()
    sgate[100:].zero_()
    routed[7, 42] = float("nan")
    shared[9, 513] = float("nan")

    c_tmp, n_tmp = torch.empty_like(state), torch.empty_like(state)
    grid, options = warmup_combine_norm(state, routed, inj, gain, c_tmp, n_tmp, eps=1e-6, fuse_mlp=True)
    comb, norm = launch_combine_norm(
        state, routed, inj, gain, grid=grid, options=options,
        shared_projected=shared, shared_gate=sgate,
    )
    assert torch.all(comb[100:] == 0) and torch.all(norm[100:] == 0)
    assert torch.isnan(comb[7, 42]).item() and torch.isnan(norm[7, :2560]).all()
    assert torch.isnan(comb[9, 513]).item() and torch.isnan(norm[9, :2560]).all()
    assert torch.isfinite(comb[:7]).all() and torch.isfinite(comb[10:100]).all()


def test_combine_norm_single_row_following_stays_on_b12x():
    """Single-row following mixer (last_layer_single_row_tail) keeps b12x combine_norm."""
    _requires_cuda()
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.qwen38.hyperconnection import (
        HyperconnectionScratch,
        PreparedHyperconnection,
    )

    device = torch.device("cuda:0")
    first_mod = _make_hc_module(device, has_injection=True, seed=9201)
    second_mod = _make_hc_module(device, has_injection=True, seed=9202)
    with torch.inference_mode(), RecordedPreparationSession(
        device=device,
        checkpoint="test-hc-cn-tail1",
        workload_schema="test-hc-cn-tail1",
        numerical_policy="bf16",
        autotune_effort="off",
    ) as session:
        full_scratch = HyperconnectionScratch.allocate(2048, device)
        tail_scratch = full_scratch.rows(1)
        full_priming = torch.zeros_like(full_scratch.normalized)
        tail_priming = full_priming[:1]
        first = PreparedHyperconnection(
            first_mod, full_scratch, priming_state=full_priming, session=session, name="first",
            allow_triton_gate=True,
        )
        following = PreparedHyperconnection(
            second_mod, tail_scratch, priming_state=tail_priming, session=session, name="following",
            allow_triton_gate=True,
        )
        first.prepare_combine_norm(
            following, priming_state=tail_priming, session=session, name="cn_tail1",
            allow_triton_combine_norm=True,
        )
        assert "combine_norm" in first.plans
        assert first._triton_combine_norm is None
        assert first._triton_combine_norm_mlp is None


def test_prepared_moe_parts_runtime_preserves_num_valid_tokens():
    """PreparedQwenMoe.parts_runtime forwards num_valid_tokens and matches finish_runtime."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.qwen38.moe import PreparedQwenMoe, PreparedSharedExpert

    seen = {}
    class FakeExperts:
        reduces_into_shared = False

        def __call__(self, src, ids, weights):
            return src * 2.0

    moe = PreparedQwenMoe.__new__(PreparedQwenMoe)
    moe.concurrent_shared = None
    moe.experts = FakeExperts()
    moe.shared = SimpleNamespace(
        project_runtime=lambda src: (src * 3.0, torch.full((src.shape[0], 1), 0.5, dtype=src.dtype)),
        finish_runtime=PreparedSharedExpert.finish_runtime,
    )
    moe.router_projection = lambda src: src
    def fake_routing(logits, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(ids=torch.zeros((logits.shape[0], 1), dtype=torch.int32),
                               weights=torch.ones((logits.shape[0], 1), dtype=torch.float32))
    moe.routing = fake_routing

    src = torch.randn((4, 8), dtype=torch.bfloat16)
    valid = torch.tensor([2], dtype=torch.int32)
    routed, projected, gate = moe.parts_runtime(src, num_valid_tokens=valid)
    assert seen["num_valid_tokens"] is valid
    expected = moe(src, num_valid_tokens=valid)
    assert torch.equal(PreparedSharedExpert.finish_runtime(projected, gate, routed), expected)
