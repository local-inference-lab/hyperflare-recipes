# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PreparedFusedNonLaggedMhcAllReduce and GLM-5.3 serial decode wiring."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components.mhc import MHCWeights
from hyperflare_recipes.components.mhc_overlap import (
    PreparedFusedNonLaggedMhcAllReduce,
    fused_nonlagged_mhc_allreduce_fits,
    link_fused_nonlagged_mhc_layers,
)
from tests.components.test_fused_mhc_allreduce_wiring import (
    _MockPCIeAllReduceRuntime,
    _mock_sentinel_params,
)


def _make_weights(hidden: int, norm_dtype: torch.dtype = torch.bfloat16) -> MHCWeights:
    return MHCWeights(
        fn=torch.randn(24, 4 * hidden, dtype=torch.float32) * 0.02,
        scale=torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32),
        base=torch.randn(24, dtype=torch.float32) * 0.05,
        norm=(torch.randn(hidden, dtype=norm_dtype) * 0.1 + 1.0).contiguous(),
    )


_NONLAGGED_PUBLIC_ATTRS = (
    "NONLAGGED_AR_MHC_MAX_TOKENS",
    "NONLAGGED_AR_MHC_PARTIAL_COLS",
    "compile_nonlagged_allreduce_mhc",
    "nonlagged_ar_mhc_partials_shape",
    "nonlagged_ar_mhc_tile_and_splits",
    "supports_nonlagged_allreduce_mhc",
)


def _install_mock_nonlagged_mhc_public_api(monkeypatch, *, supports_fn, compile_fn=None):
    from b12x.norm import mhc as _mhc_public

    def _tile_and_splits(tokens, hidden, sm_count):
        return (32, hidden // 32)

    def _partials_shape(tokens, hidden, sm_count):
        _, splits = _tile_and_splits(tokens, hidden, sm_count)
        return (int(tokens), 36, int(splits))

    monkeypatch.setattr(_mhc_public, "NONLAGGED_AR_MHC_MAX_TOKENS", 128, raising=False)
    monkeypatch.setattr(_mhc_public, "NONLAGGED_AR_MHC_PARTIAL_COLS", 36, raising=False)
    monkeypatch.setattr(
        _mhc_public, "nonlagged_ar_mhc_tile_and_splits", _tile_and_splits, raising=False
    )
    monkeypatch.setattr(
        _mhc_public, "nonlagged_ar_mhc_partials_shape", _partials_shape, raising=False
    )
    monkeypatch.setattr(
        _mhc_public, "supports_nonlagged_allreduce_mhc", supports_fn, raising=False
    )
    monkeypatch.setattr(
        _mhc_public,
        "compile_nonlagged_allreduce_mhc",
        compile_fn or (lambda *args, **kwargs: None),
        raising=False,
    )
    return _mhc_public


def test_fused_nonlagged_mhc_allreduce_missing_module_is_safe(monkeypatch):
    from b12x.norm import mhc as _mhc_public
    from hyperflare_recipes.components.mhc import MHCScratch
    from hyperflare_recipes.recipes.glm53 import decoder as glm_decoder

    rt = _MockPCIeAllReduceRuntime(world_size=2)

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "b12x.norm.mhc", None)
        assert fused_nonlagged_mhc_allreduce_fits(rt, 4, 4096, torch.bfloat16) is False

    _install_mock_nonlagged_mhc_public_api(
        monkeypatch, supports_fn=lambda dev, tok, hid, dt, ws: True
    )
    for attr in (*_NONLAGGED_PUBLIC_ATTRS, "oneshot_channel_sentinel_params"):
        with monkeypatch.context() as mp:
            mp.setattr(_mhc_public, attr, None, raising=False)
            assert fused_nonlagged_mhc_allreduce_fits(rt, 4, 4096, torch.bfloat16) is False

    for attr in _NONLAGGED_PUBLIC_ATTRS:
        monkeypatch.setattr(_mhc_public, attr, None, raising=False)
    assert fused_nonlagged_mhc_allreduce_fits(rt, 4, 4096, torch.bfloat16) is False

    mhc_calls = []

    class _StubPreparedMHC:
        def __init__(self, inputs, weights, scratch, **kwargs):
            mhc_calls.append(kwargs.get("name"))
            self.inputs = inputs
            self.weights = weights
            self.scratch = scratch

    monkeypatch.setattr(glm_decoder, "PreparedMHC", _StubPreparedMHC)
    monkeypatch.setattr(glm_decoder, "PreparedMHCPost", lambda *a, **kw: SimpleNamespace(kind="post"))
    monkeypatch.setattr(glm_decoder, "PreparedGlmKDA", lambda *a, **kw: SimpleNamespace(kind="kda"))
    monkeypatch.setattr(glm_decoder, "PreparedMLP", lambda *a, **kw: SimpleNamespace(kind="mlp"))
    monkeypatch.setattr(glm_decoder, "PreparedAllReduce", lambda *a, **kw: SimpleNamespace(kind="ar"))

    tokens, hidden = 4, 4096
    module = SimpleNamespace(
        block_type="linear_attention",
        attn_hc=SimpleNamespace(
            input_norm=SimpleNamespace(eps=1e-6),
            hc_eps=1e-6,
            hc_sinkhorn_iters=20,
        ),
        ffn_hc=SimpleNamespace(),
        input_layernorm=SimpleNamespace(variance_epsilon=1e-5),
        post_attention_layernorm=SimpleNamespace(variance_epsilon=1e-5),
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(swiglu_limit=None),
    )
    residual_weights = {
        "hc_attn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
        "hc_attn_scale": torch.zeros((3,), dtype=torch.float32),
        "hc_attn_base": torch.zeros((24,), dtype=torch.float32),
        "input_layernorm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "hc_ffn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
        "hc_ffn_scale": torch.zeros((3,), dtype=torch.float32),
        "hc_ffn_base": torch.zeros((24,), dtype=torch.float32),
        "post_attention_layernorm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
    }
    scratch = glm_decoder.LayerScratch.allocate(
        tokens, 2, torch.device("cpu"), sparse=False, block_type="linear_attention", mode="decode"
    )
    carry = MHCScratch.allocate(tokens, hidden, torch.device("cpu"))
    source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    output = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    layer = glm_decoder.PreparedGlmLayer(
        module,
        {},
        {},
        residual_weights,
        source,
        output,
        scratch,
        SimpleNamespace(),
        SimpleNamespace(),
        mode="decode",
        runtime=rt,
        coordinator=SimpleNamespace(),
        session=SimpleNamespace(),
        name="layer1",
        workspace=SimpleNamespace(overlap=False),
        carry=carry,
        prev_can_defer=True,
        prev_sparse=True,
    )
    assert layer.attn_fused_mhc is None
    assert layer.mlp_fused_mhc is None
    assert isinstance(layer.attention_hc, _StubPreparedMHC)
    assert isinstance(layer.mlp_hc, _StubPreparedMHC)
    assert layer.attention_reduce is not None
    assert mhc_calls == ["layer1.attn_hc", "layer1.ffn_hc"]


def test_prepared_glm_layer_attn_fused_mhc_rejects_non_tuple_source():
    from hyperflare_recipes.recipes.glm53.decoder import PreparedGlmLayer

    layer = object.__new__(PreparedGlmLayer)
    layer.attn_fused_mhc = object()
    layer.attention_hc = None
    layer.has_carry = True
    tokens, hidden = 4, 4096
    source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    carry = (
        torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16),
        torch.zeros((tokens, 4), dtype=torch.float32),
        torch.zeros((tokens, 4, 4), dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="tuple source"):
        layer(source, metadata=None, carry=carry)
    with pytest.raises(ValueError, match="tuple source"):
        layer((source,), metadata=None, carry=carry)


def test_fused_nonlagged_mhc_allreduce_fits_gating(monkeypatch):
    _install_mock_nonlagged_mhc_public_api(
        monkeypatch,
        supports_fn=lambda dev, tok, hid, dt, ws: (
            1 <= tok <= 128
            and hid in (4096, 5120, 7168)
            and dt in (torch.bfloat16, torch.float32)
            and ws in (2, 3, 4, 6, 8)
        ),
    )

    rt = _MockPCIeAllReduceRuntime(world_size=2)
    assert fused_nonlagged_mhc_allreduce_fits(rt, 4, 4096, torch.bfloat16) is True
    assert fused_nonlagged_mhc_allreduce_fits(rt, 128, 4096, torch.float32) is True
    assert fused_nonlagged_mhc_allreduce_fits(rt, 129, 4096, torch.bfloat16) is False
    assert fused_nonlagged_mhc_allreduce_fits(None, 4, 4096, torch.bfloat16) is False
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            _MockPCIeAllReduceRuntime(single_channel=False), 4, 4096, torch.bfloat16
        )
        is False
    )
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            _MockPCIeAllReduceRuntime(plain_payload_ready_region_packs=0),
            4,
            4096,
            torch.bfloat16,
        )
        is False
    )
    assert (
        fused_nonlagged_mhc_allreduce_fits(
            _MockPCIeAllReduceRuntime(max_size=1024), 4, 4096, torch.bfloat16
        )
        is False
    )


def test_prepared_fused_nonlagged_mhc_fx_trace_and_launch(monkeypatch):
    from b12x.norm import mhc as _mhc_public
    from b12x import preparation as compile_plan

    monkeypatch.setattr(
        _mhc_public,
        "oneshot_channel_sentinel_params",
        _mock_sentinel_params,
    )
    monkeypatch.setattr(compile_plan, "load_programs", lambda runner: None)

    compiled_variants = []
    launched = []

    def fake_compile(*args, **kwargs):
        key = (kwargs["has_addend"], kwargs["device_slot_selection"], kwargs["slot_bias"])
        compiled_variants.append(key)

        def runner(
            peer_addr,
            sig_addr,
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            scale,
            bias,
            norm_weight,
            partials,
            out,
            post_out,
            comb_out,
            y,
            *,
            shard_packs,
            payload_ready_region_packs=0,
            input_addend=None,
            stream=None,
        ):
            launched.append((key, peer_addr, shard_packs, input_addend is not None))
            out.copy_(residual)
            post_out.fill_(1.0)
            comb_out.fill_(0.25)
            y.copy_(x if input_addend is None else (x + input_addend))

        return runner

    _install_mock_nonlagged_mhc_public_api(
        monkeypatch,
        supports_fn=lambda dev, tok, hid, dt, ws: True,
        compile_fn=fake_compile,
    )

    from hyperflare_recipes.components import mhc_overlap

    finalizers = []
    monkeypatch.setattr(mhc_overlap, "register_finalizer", lambda session, cb, **kw: finalizers.append(cb))
    session = SimpleNamespace(register_finalizer=finalizers.append)
    rt = _MockPCIeAllReduceRuntime(world_size=2, rank=0)
    tokens, hidden = 4, 4096
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    addend = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    res = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16)
    pp = torch.rand(tokens, 4, dtype=torch.float32)
    pc = torch.rand(tokens, 4, 4, dtype=torch.float32)
    weights = _make_weights(hidden)

    op = PreparedFusedNonLaggedMhcAllReduce(
        (x, res, pp, pc),
        weights,
        runtime=rt,
        session=session,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-5,
        has_addend=True,
        release_dependents=True,
    )
    # Unfinalized launch fails explicitly instead of compiling during execution.
    with pytest.raises(RuntimeError, match="missing precompiled runner"):
        op(x, res, pp, pc, input_addend=addend)

    for fn_cb in finalizers:
        fn_cb()
    assert compiled_variants == [(True, False, 0), (True, True, 0), (True, True, 1)]

    # Verify FX tracing emits the custom op and contains zero float8_e8m0fnu tensors.
    gm = make_fx(lambda a, b, r, p, c: op(a, r, p, c, input_addend=b))(x, addend, res, pp, pc)
    op_targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
    assert any("nonlagged_mhc_allreduce_post_pre" in t for t in op_targets)
    for node in gm.graph.nodes:
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor):
            assert val.dtype != getattr(torch, "float8_e8m0fnu", None)

    # Verify live launch alternates eager Lamport slots and enforces addend and token-count contracts.
    launched.clear()
    rt.channel._state.device_slot_selection = False
    rt.channel._state.eager_slot = 0
    out, post_out, comb_out, y = op(x, res, pp, pc, input_addend=addend)
    out2, _, _, _ = op(x, res, pp, pc, input_addend=addend)
    assert len(launched) == 2
    assert launched[0] == ((True, False, 0), 0x100000, 262144, True)
    assert launched[1] == ((True, False, 0), 0x200000, 262144, True)
    assert torch.equal(out, res)
    assert torch.equal(out2, res)
    assert torch.equal(y, x + addend)

    # Verify both capture-phase device-slot variants launch without extra compilation.
    launched.clear()
    rt.channel._state.device_slot_selection = True
    rt.channel._state.slot_bias = 0
    op(x, res, pp, pc, input_addend=addend)
    rt.channel._state.slot_bias = 1
    op(x, res, pp, pc, input_addend=addend)
    assert launched == [
        ((True, True, 0), 0x100000, 262144, True),
        ((True, True, 1), 0x100000, 262144, True),
    ]
    assert compiled_variants == [(True, False, 0), (True, True, 0), (True, True, 1)]

    with pytest.raises(ValueError, match="requires input_addend"):
        op(x, res, pp, pc)
    with pytest.raises(ValueError, match="requires tokens == 4"):
        op(x[:2], res[:2], pp[:2], pc[:2], input_addend=addend[:2])


def test_link_fused_nonlagged_mhc_layers_boundaries():
    rt0 = _MockPCIeAllReduceRuntime(world_size=2)
    rt1 = _MockPCIeAllReduceRuntime(world_size=2)

    def mk(
        *,
        carry: bool,
        post=None,
        engram=None,
        pipelined: bool = False,
        attn_rt=rt0,
        fused_rt=rt0,
    ):
        return SimpleNamespace(
            pipelined=pipelined,
            post=post,
            engram=engram,
            has_carry=carry,
            fused_mhc_runtime=fused_rt,
            attn_fused_mhc=SimpleNamespace(runtime=attn_rt) if attn_rt is not None else None,
            defer_mlp_reduce=False,
        )

    layers = [
        mk(carry=False, attn_rt=None, fused_rt=rt0),  # L0 -> L1 linked
        mk(carry=True, attn_rt=rt0, fused_rt=rt0),    # L1 -> L2 blocked by L2 engram
        mk(carry=True, engram=object(), attn_rt=rt0, fused_rt=rt0),  # L2 -> L3 blocked by L2 engram
        mk(carry=True, attn_rt=rt0, fused_rt=rt0),    # L3 -> L4 blocked by mismatched runtime
        mk(carry=True, attn_rt=rt1, fused_rt=rt1),    # L4 -> L5 linked
        mk(carry=True, post=object(), attn_rt=rt1, fused_rt=rt1),    # L5 has post
    ]
    link_fused_nonlagged_mhc_layers(layers)
    assert [layer.defer_mlp_reduce for layer in layers] == [
        True,
        False,
        False,
        False,
        True,
        False,
    ]


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="FLARE_RUN_CUDA_TESTS=1 and CUDA required",
)
def test_glm53_kda_decode_split_input_proj_zero_copy_and_parity():
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.components.recurrent import DeltaMetadata, DeltaState
    from hyperflare_recipes.components.weights import GroupedLinearWeights
    from hyperflare_recipes.recipes.glm53.kda import KDAScratch, PreparedGlmKDA

    dev = torch.device("cuda:0")
    kda_mod = SimpleNamespace(
        num_heads=64,
        head_dim=128,
        conv_kernel_size=4,
        layer_norm_epsilon=1e-5,
        o_norm=SimpleNamespace(activation="sigmoid", weight=None),
        forget_gate=SimpleNamespace(safe_gate_lower_bound=-5.0),
    )
    tokens, heads = 4, 32
    width = heads * 128

    torch.manual_seed(123)
    w_qkv = torch.randn(3 * width, 4096, dtype=torch.bfloat16, device=dev) * 0.02
    w_bf = torch.randn(heads + 128, 4096, dtype=torch.bfloat16, device=dev) * 0.02
    w_fb = torch.randn(width, 128, dtype=torch.bfloat16, device=dev) * 0.02
    w_ga = torch.randn(128, 4096, dtype=torch.bfloat16, device=dev) * 0.02
    w_gb = torch.randn(width, 128, dtype=torch.bfloat16, device=dev) * 0.02
    w_o = torch.randn(4096, width, dtype=torch.bfloat16, device=dev) * 0.02
    w_conv = torch.randn(3 * width, 4, dtype=torch.bfloat16, device=dev) * 0.1
    w_alog = torch.randn(heads, dtype=torch.float32, device=dev) * 0.1
    w_dt = torch.randn(width, dtype=torch.bfloat16, device=dev) * 0.1
    w_onorm = torch.ones(128, dtype=torch.float32, device=dev)

    base_weights = {
        "f_b_proj": w_fb,
        "g_a_proj": w_ga,
        "g_b_proj": w_gb,
        "o_proj": w_o,
        "conv1d.weight": w_conv,
        "A_log": w_alog,
        "dt_bias": w_dt,
        "o_norm.weight": w_onorm,
    }
    split_weights = dict(
        base_weights,
        input_proj=GroupedLinearWeights((w_qkv, w_bf), (3 * width, heads + 128)),
    )
    fused_weights = dict(base_weights, input_proj=torch.cat((w_qkv, w_bf), dim=0).contiguous())

    def make_meta(live_seqs: int, live_tokens: int):
        return DeltaMetadata(
            query_start_loc=torch.tensor([0, live_tokens], dtype=torch.int32, device=dev),
            convolution_slots=torch.tensor([1], dtype=torch.int64, device=dev),
            fresh=torch.tensor([False], dtype=torch.bool, device=dev),
            accepted_tokens=torch.tensor([1], dtype=torch.int32, device=dev),
            state_indices=torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device=dev),
            initial_state_indices=torch.tensor([1], dtype=torch.int32, device=dev),
            final_state_indices=torch.tensor([1], dtype=torch.int32, device=dev),
            checkpoint_state_indices=torch.zeros(1, dtype=torch.int32, device=dev),
            checkpoint_offsets=torch.zeros(1, dtype=torch.int32, device=dev),
            num_seqs=torch.tensor([live_seqs], dtype=torch.int32, device=dev),
            num_tokens=torch.tensor([live_tokens], dtype=torch.int32, device=dev),
        )

    def make_state():
        return DeltaState(
            recurrent=torch.randn(6, heads, 128, 128, dtype=torch.float32, device=dev) * 0.05,
            convolution=torch.randn(6, 3 * width, 7, dtype=torch.bfloat16, device=dev) * 0.05,
        )

    src = torch.randn(tokens, 4096, dtype=torch.bfloat16, device=dev) * 0.25
    st_split = make_state()
    st_fused = DeltaState(
        convolution=st_split.convolution.clone(),
        recurrent=st_split.recurrent.clone(),
    )
    meta_zero = make_meta(0, 0)
    meta_live = make_meta(1, tokens)

    ws1 = ScratchArena(device=dev, overlap=False)
    sess1 = PreparationSession(device=dev, autotune=False)
    kda_split = PreparedGlmKDA(
        kda_mod, split_weights, src, KDAScratch.allocate(tokens, heads, dev), st_split, meta_zero,
        mode="decode", session=sess1, name="kda_split", workspace=ws1, overlap_gate=False,
    )
    assert kda_split._split_decode_input_proj is True
    kda_split.functional(session=sess1)

    ws2 = ScratchArena(device=dev, overlap=False)
    sess2 = PreparationSession(device=dev, autotune=False)
    kda_fused = PreparedGlmKDA(
        kda_mod, fused_weights, src, KDAScratch.allocate(tokens, heads, dev), st_fused, meta_zero,
        mode="decode", session=sess2, name="kda_fused", workspace=ws2, overlap_gate=False,
    )
    assert kda_fused._split_decode_input_proj is False
    kda_fused.functional(session=sess2)

    # Trace split decode path and confirm zero aten.zeros / aten.copy_ / aten.clone nodes.
    st_trace = DeltaState(
        convolution=st_split.convolution.clone(),
        recurrent=st_split.recurrent.clone(),
    )
    kda_split.state = st_trace
    gm = make_fx(lambda x: kda_split(x, meta_live))(src)
    targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
    assert not any("aten.zeros" in t or "aten.copy_" in t or "aten.clone" in t for t in targets), targets

    kda_split.state = st_split
    out_split = kda_split(src, meta_live)
    out_fused = kda_fused(src, meta_live)
    torch.cuda.synchronize()
    torch.testing.assert_close(out_split, out_fused, rtol=1e-2, atol=5e-3)
    torch.testing.assert_close(st_split.recurrent, st_fused.recurrent, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="FLARE_RUN_CUDA_TESTS=1 and CUDA required",
)
def test_glm53_kda_speculative_fused_verify_bit_exact():
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.components.recurrent import DeltaMetadata, DeltaState
    from hyperflare_recipes.components.weights import GroupedLinearWeights
    from hyperflare_recipes.recipes.glm53.kda import KDAScratch, PreparedGlmKDA

    dev = torch.device("cuda:0")
    from hyperflare_recipes.components import sm103
    if sm103.is_sm103(dev):
        pytest.skip("SM103 uses PreparedKDAVerification instead of fused CuTe verify")
    kda_mod = SimpleNamespace(
        num_heads=64,
        head_dim=128,
        conv_kernel_size=4,
        layer_norm_epsilon=1e-5,
        o_norm=SimpleNamespace(activation="sigmoid", weight=None),
        forget_gate=SimpleNamespace(safe_gate_lower_bound=-5.0),
    )
    tokens, heads = 4, 32
    width = heads * 128

    torch.manual_seed(456)
    w_qkv = torch.randn(3 * width, 4096, dtype=torch.bfloat16, device=dev) * 0.02
    w_bf = torch.randn(heads + 128, 4096, dtype=torch.bfloat16, device=dev) * 0.02
    weights = {
        "input_proj": GroupedLinearWeights((w_qkv, w_bf), (3 * width, heads + 128)),
        "f_b_proj": torch.randn(width, 128, dtype=torch.bfloat16, device=dev) * 0.02,
        "g_a_proj": torch.randn(128, 4096, dtype=torch.bfloat16, device=dev) * 0.02,
        "g_b_proj": torch.randn(width, 128, dtype=torch.bfloat16, device=dev) * 0.02,
        "o_proj": torch.randn(4096, width, dtype=torch.bfloat16, device=dev) * 0.02,
        "conv1d.weight": torch.randn(3 * width, 4, dtype=torch.bfloat16, device=dev) * 0.1,
        "A_log": torch.randn(heads, dtype=torch.float32, device=dev) * 0.1,
        "dt_bias": torch.randn(width, dtype=torch.bfloat16, device=dev) * 0.1,
        "o_norm.weight": torch.ones(128, dtype=torch.float32, device=dev),
    }

    def make_meta(live_seqs: int, live_tokens: int):
        return DeltaMetadata(
            query_start_loc=torch.tensor([0, live_tokens], dtype=torch.int32, device=dev),
            convolution_slots=torch.tensor([1], dtype=torch.int64, device=dev),
            fresh=torch.tensor([False], dtype=torch.bool, device=dev),
            accepted_tokens=torch.tensor([1], dtype=torch.int32, device=dev),
            state_indices=torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device=dev),
            initial_state_indices=torch.tensor([1], dtype=torch.int32, device=dev),
            final_state_indices=torch.tensor([1], dtype=torch.int32, device=dev),
            checkpoint_state_indices=torch.zeros(1, dtype=torch.int32, device=dev),
            checkpoint_offsets=torch.zeros(1, dtype=torch.int32, device=dev),
            num_seqs=torch.tensor([live_seqs], dtype=torch.int32, device=dev),
            num_tokens=torch.tensor([live_tokens], dtype=torch.int32, device=dev),
        )

    src = torch.randn(tokens, 4096, dtype=torch.bfloat16, device=dev) * 0.25
    rec0 = torch.randn(6, heads, 128, 128, dtype=torch.float32, device=dev) * 0.05
    conv0 = torch.randn(6, 3 * width, 7, dtype=torch.bfloat16, device=dev) * 0.05
    st_fused = DeltaState(convolution=conv0.clone(), recurrent=rec0.clone())
    st_unfused = DeltaState(convolution=conv0.clone(), recurrent=rec0.clone())
    rec_fused = (
        torch.zeros(6, heads, tokens, 128, dtype=torch.float32, device=dev),
        torch.zeros(6, heads, tokens, 256, dtype=torch.bfloat16, device=dev),
    )
    rec_unfused = (
        torch.zeros(6, heads, tokens, 128, dtype=torch.float32, device=dev),
        torch.zeros(6, heads, tokens, 256, dtype=torch.bfloat16, device=dev),
    )
    meta_zero = make_meta(0, 0)
    meta_live = make_meta(1, tokens)

    ws1 = ScratchArena(device=dev, overlap=False)
    sess1 = PreparationSession(device=dev, autotune=False)
    kda_fused = PreparedGlmKDA(
        kda_mod, weights, src, KDAScratch.allocate(tokens, heads, dev), st_fused, meta_zero,
        mode="decode", session=sess1, name="kda_spec_fused", workspace=ws1,
        records=rec_fused, overlap_gate=False,
    )
    assert kda_fused.fused is not None
    kda_fused.functional(session=sess1)

    ws2 = ScratchArena(device=dev, overlap=False)
    sess2 = PreparationSession(device=dev, autotune=False)
    kda_unfused = PreparedGlmKDA(
        kda_mod, weights, src, KDAScratch.allocate(tokens, heads, dev), st_unfused, meta_zero,
        mode="decode", session=sess2, name="kda_spec_unfused", workspace=ws2,
        records=rec_unfused, overlap_gate=False,
    )
    kda_unfused.fused = None
    kda_unfused.functional(session=sess2)

    out_fused = kda_fused(src, meta_live, records=rec_fused)
    out_unfused = kda_unfused(src, meta_live, records=rec_unfused)
    torch.cuda.synchronize()
    assert torch.equal(out_fused, out_unfused)
    assert torch.equal(st_fused.convolution, st_unfused.convolution)
    assert torch.equal(rec_fused[0], rec_unfused[0])
    assert torch.equal(rec_fused[1], rec_unfused[1])
