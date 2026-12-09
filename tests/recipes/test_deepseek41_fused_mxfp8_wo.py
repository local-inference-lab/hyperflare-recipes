# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU eligibility and FX graph checks for DeepSeek-V4.1 fused MLA->MXFP8 WO prefill."""

from types import SimpleNamespace

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from b12x.gemm import wo_projection
from b12x.quantization import mxfp8
from hyperflare_recipes.components import attention_output, compressed_mla
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention


def _fake_wo_weights(*, groups: int = 8, group_width: int = 4096) -> wo_projection.Weights:
    """Return a lightweight CPU wo_projection.Weights instance for eligibility checks."""
    empty_vals = torch.empty((1, 32), dtype=torch.float8_e4m3fn)
    empty_scales = torch.empty((1, 1), dtype=torch.uint8)
    rows = mxfp8.MXFP8Rows(empty_vals, empty_scales, empty_scales)
    return wo_projection.Weights(
        wo_a=rows,
        wo_b=rows,
        groups=groups,
        group_width=group_width,
        rank=1024,
        hidden=5120,
    )


def _patch_cuda_arch(monkeypatch, *, capability: tuple[int, int] = (12, 0), sm103: bool = False):
    monkeypatch.setattr(ds_attention.sm103_projection, "is_sm103", lambda _dev: sm103)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: capability)


def test_supports_fused_mxfp8_wo_eligibility_matrix(monkeypatch):
    _patch_cuda_arch(monkeypatch, capability=(12, 0), sm103=False)
    cuda0 = torch.device("cuda", 0)
    split_angles = SimpleNamespace(split=True)
    interleaved_angles = SimpleNamespace(split=False)
    w_h64 = _fake_wo_weights(groups=8, group_width=4096)
    w_tp4 = _fake_wo_weights(groups=2, group_width=4096)
    w_tp3 = _fake_wo_weights(groups=3, group_width=4096)

    # Eligible SM120 / SM121 prefill shapes.
    for heads, weights in ((64, w_h64), (16, w_tp4), (24, w_tp3)):
        assert ds_attention._supports_fused_mxfp8_wo(
            mode="prefill", mla_tokens=64, heads=heads,
            output_weight=weights, angles=split_angles, device=cuda0,
        )
    _patch_cuda_arch(monkeypatch, capability=(12, 1), sm103=False)
    assert ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=33, heads=64,
        output_weight=w_h64, angles=split_angles, device=cuda0,
    )

    # Reset to SM120 for negative cases.
    _patch_cuda_arch(monkeypatch, capability=(12, 0), sm103=False)

    # Non-prefill modes remain unfused.
    for mode in ("decode", "verify", "draft"):
        assert not ds_attention._supports_fused_mxfp8_wo(
            mode=mode, mla_tokens=64, heads=64,
            output_weight=w_h64, angles=split_angles, device=cuda0,
        )

    # Small M <= 32 stays on unfused a16_tc_gemv path.
    for tokens in (1, 16, 32):
        assert not ds_attention._supports_fused_mxfp8_wo(
            mode="prefill", mla_tokens=tokens, heads=64,
            output_weight=w_h64, angles=split_angles, device=cuda0,
        )

    # Non-divisible-by-8 heads, mismatched group_width / groups, BF16 dict weights, non-split angles.
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=64, heads=12,
        output_weight=_fake_wo_weights(groups=2, group_width=3072), angles=split_angles, device=cuda0,
    )
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=64, heads=64,
        output_weight=w_tp4, angles=split_angles, device=cuda0,
    )
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=64, heads=64,
        output_weight={"wo_a": None, "wo_b": None}, angles=split_angles, device=cuda0,
    )
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=64, heads=64,
        output_weight=w_h64, angles=None, device=cuda0,
    )
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=64, heads=64,
        output_weight=w_h64, angles=interleaved_angles, device=cuda0,
    )

    # Non-SM120/SM121 devices and CPU remain unfused.
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=64, heads=64,
        output_weight=w_h64, angles=split_angles, device=torch.device("cpu"),
    )
    for capability, sm103 in (((10, 3), True), ((10, 0), False), ((9, 0), False)):
        _patch_cuda_arch(monkeypatch, capability=capability, sm103=sm103)
        assert not ds_attention._supports_fused_mxfp8_wo(
            mode="prefill", mla_tokens=64, heads=64,
            output_weight=w_h64, angles=split_angles, device=cuda0,
        )

    # Missing b12x fused capability disables fusion.
    _patch_cuda_arch(monkeypatch, capability=(12, 0), sm103=False)
    monkeypatch.setattr(
        ds_attention.PreparedCompressedMLA, "supports_fused_mxfp8_wo", staticmethod(lambda: False)
    )
    assert not ds_attention._supports_fused_mxfp8_wo(
        mode="prefill", mla_tokens=64, heads=64,
        output_weight=w_h64, angles=split_angles, device=cuda0,
    )


def test_functional_fused_mxfp8_wo_fx_graph_elides_bf16_attended_buffer():
    """Functional tracing emits fused MLA->MXFP8 WO custom ops without a BF16 [M, H, 512] intermediate."""
    tokens, heads, groups, group_width, hidden = 64, 16, 2, 4096, 5120
    val_shape, sr_shape, sm_shape = wo_projection.input_storage_shapes(tokens, groups, group_width)

    mla_op = object.__new__(compressed_mla.PreparedCompressedMLA)
    mla_op.plan = SimpleNamespace(handle=1)
    mla_op.scale = 512 ** -0.5
    mla_op.window = torch.empty((2, 128 * 528), dtype=torch.uint8)
    mla_op.sink = torch.zeros((heads,), dtype=torch.float32)
    mla_op.indexed = None
    mla_op.inputs = None
    mla_op.fused_mxfp8_wo = True
    mla_op.mxfp8_bases_layout = (
        (val_shape, torch.float8_e4m3fn),
        (sr_shape, torch.uint8),
        (sm_shape, torch.uint8),
    )
    mla_op.scratch_layout = (((4096,), torch.uint8),)

    wo_op = object.__new__(attention_output.PreparedGroupedOutputProjection)
    wo_op.plan = SimpleNamespace(handle=2)
    wo_op.weights = _fake_wo_weights(groups=groups, group_width=group_width)
    wo_op.prequantized = True
    wo_op._fused_inv_rope = False
    wo_op.inv_rope = False
    wo_op.output = None
    wo_op.scratch = None
    wo_op.output_layout = ((tokens, hidden), (hidden, 1), torch.bfloat16)
    wo_op.scratch_layout = (((4096,), torch.uint8),)

    q = torch.empty((tokens, heads, 512), dtype=torch.bfloat16)
    window_indices = torch.zeros((tokens, 128), dtype=torch.int32)
    window_lengths = torch.full((tokens,), 128, dtype=torch.int32)
    positions = torch.arange(tokens, dtype=torch.int32)
    cos_sin_cache = torch.zeros((tokens, 64), dtype=torch.float32)

    def forward(query, w_idx, w_len, pos, cs):
        bases = mla_op(query, w_idx, w_len, positions=pos, cos_sin_cache=cs)
        return wo_op(bases)

    gm = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=True)(
        q, window_indices, window_lengths, positions, cos_sin_cache
    )
    targets = [str(node.target) for node in gm.graph.nodes if node.op == "call_function"]
    assert "flare.compressed_mla_mxfp8_wo.default" in targets
    assert "b12x.wo_projection_prequantized_out.default" in targets
    assert "flare.compressed_mla.default" not in targets
    assert "b12x.wo_projection_inv_rope_out.default" not in targets

    # Verify no BF16 [tokens, heads, 512] intermediate allocation exists in the traced graph.
    for node in gm.graph.nodes:
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor):
            assert not (
                val.dtype == torch.bfloat16
                and tuple(val.shape) == (tokens, heads, 512)
                and node.op != "placeholder"
            ), f"unexpected BF16 attended allocation in fused FX graph: {node}"
