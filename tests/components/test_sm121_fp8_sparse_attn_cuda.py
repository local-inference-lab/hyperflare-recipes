# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and CPU unit tests for SM121 FP8 BQ=4 sparse attention and GDN L2-ring prefill."""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

import pytest
import torch
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import mxfp8
from b12x.sequence import gdn_prefill, short_conv
from b12x.testing.delta_prefill_cases import PrefillCase, make_inputs

from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
from hyperflare_recipes.components.gdn_l2_ring import (
    PreparedGdnL2Ring,
    _gdn_prefill_l2_ring_op,
)
from hyperflare_recipes.components.sm103_sparse_attention import PreparedSparseAttention
from hyperflare_recipes.components.sm121_fp8_sparse_attention import (
    PreparedFp8SparseAttention,
)


def _require_sm121():
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1 and an explicitly assigned CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 required")
    return device


def _ref_sparse_gqa(
    query,
    k_cache,
    v_cache,
    selected,
    block_table,
    requests,
    positions,
    gate,
    k_scale,
    v_scale,
    page_size,
    *,
    direct_groups: bool = True,
):
    rows, q_heads, dim = query.shape
    kv_heads = k_cache.shape[2]
    group = q_heads // kv_heads
    table_width = block_table.shape[1]
    out = torch.zeros((rows, q_heads, dim), dtype=torch.bfloat16, device=query.device)
    scale = 1.0 / math.sqrt(dim)
    for r in range(rows):
        req = int(requests[r].item())
        if req < 0:
            continue
        pos = int(positions[r].item())
        if direct_groups:
            g_ids = selected[r]
            g_ids = g_ids[g_ids >= 0]
            tok_list = []
            if g_ids.numel() > 0:
                base = (g_ids[:, None] * 4 + torch.arange(4, device=query.device)[None, :]).reshape(-1)
                tok_list.append(base[base <= pos])
            tail_start = ((pos + 1) // 4) * 4
            if tail_start <= pos:
                tok_list.append(torch.arange(tail_start, pos + 1, device=query.device, dtype=torch.int32))
            if not tok_list:
                continue
            toks = torch.unique(torch.cat(tok_list), sorted=True)
        else:
            sel = selected[r]
            toks = sel[(sel >= 0) & (sel <= pos)]
            if toks.numel() == 0:
                continue
        page_idx = (toks // page_size).long()
        valid = page_idx < table_width
        toks = toks[valid]
        page_idx = page_idx[valid]
        if toks.numel() == 0:
            continue
        pages = block_table[req, page_idx]
        mapped = pages >= 0
        toks = toks[mapped]
        pages = pages[mapped]
        if toks.numel() == 0:
            continue
        offs = (toks % page_size).long()
        k_tok = k_cache[pages, offs].float() * float(k_scale.item())
        v_tok = v_cache[pages, offs].float() * float(v_scale.item())
        for h in range(kv_heads):
            q_h = query[r, h * group : (h + 1) * group].float()
            logits = (q_h @ k_tok[:, h, :].T) * scale
            probs = torch.softmax(logits, dim=-1)
            att = probs @ v_tok[:, h, :]
            g_h = torch.sigmoid(gate[r, h * group : (h + 1) * group].float())
            out[r, h * group : (h + 1) * group] = (att * g_h).to(torch.bfloat16)
    return out


@pytest.mark.parametrize("rows", [512, 2048])
def test_sm121_fp8_sparse_attention_matches_fp32_reference(rows: int):
    device = _require_sm121()
    torch.manual_seed(123 + rows)
    q_heads, kv_heads, dim = 16, 2, 256
    page_size = 64
    pages_per_req = 64  # covers up to 4096 positions per request
    num_pages = 3 * pages_per_req

    query = torch.randn((rows, q_heads, dim), dtype=torch.bfloat16, device=device) * 0.5
    gate = torch.randn((rows, q_heads, dim), dtype=torch.bfloat16, device=device) * 0.5
    k_raw = torch.randn((num_pages, page_size, kv_heads, dim), dtype=torch.float32, device=device) * 0.5
    v_raw = torch.randn((num_pages, page_size, kv_heads, dim), dtype=torch.float32, device=device) * 0.5
    k_cache = k_raw.to(torch.float8_e4m3fn)
    v_cache = v_raw.to(torch.float8_e4m3fn)
    # Non-unit descales exercise K/V descaling arithmetic end-to-end.
    k_descale = torch.tensor([1.25], dtype=torch.float32, device=device)
    v_descale = torch.tensor([0.75], dtype=torch.float32, device=device)

    # Request 0: dense causal (pos 0..split-1, BlockMode=1)
    # Boundary at split (non-4-aligned -> BlockMode=2)
    # Request 1: sparse top-512 (pos 2200..2200+len1-1, BlockMode=0)
    # Request 2: all-unmapped page (-1 in block_table) verifying zero NaNs
    # Trailing rows: inactive (req_id=-1, BlockMode=2 -> exact zeroing)
    live_rows = rows - 16
    unmapped_end = rows - 12
    split = rows // 2 + 3
    requests = torch.full((rows,), -1, dtype=torch.int32, device=device)
    positions = torch.zeros((rows,), dtype=torch.int32, device=device)
    requests[:split] = 0
    positions[:split] = torch.arange(split, dtype=torch.int32, device=device)
    requests[split:live_rows] = 1
    positions[split:live_rows] = 2200 + torch.arange(live_rows - split, dtype=torch.int32, device=device)
    requests[live_rows:unmapped_end] = 2
    positions[live_rows:unmapped_end] = torch.arange(unmapped_end - live_rows, dtype=torch.int32, device=device)

    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).view(3, pages_per_req)
    block_table[2, :] = -1

    use_direct = rows >= 2048
    if use_direct:
        selected = torch.full((rows, 512), -1, dtype=torch.int32, device=device)
        for r in range(unmapped_end):
            pos = int(positions[r].item())
            max_g = (pos + 1) // 4
            if max_g <= 512:
                if max_g > 0:
                    selected[r, :max_g] = torch.arange(max_g, dtype=torch.int32, device=device)
            else:
                base_g = torch.linspace(0, max_g - 1, 512, device=device).long().to(torch.int32)
                selected[r] = base_g
    else:
        selected = torch.full((rows, 2051), -1, dtype=torch.int32, device=device)
        for r in range(unmapped_end):
            pos = int(positions[r].item())
            cnt = min(pos + 1, 64)
            selected[r, :cnt] = torch.arange(pos + 1 - cnt, pos + 1, dtype=torch.int32, device=device)

    shapes = mxfp8.dense_rows_storage_shapes(rows, q_heads * dim)
    enc_example = mxfp8.dense_rows_from_bases(
        torch.zeros(shapes[0], dtype=torch.float8_e4m3fn, device=device),
        torch.full(shapes[1], 127, dtype=torch.uint8, device=device),
        torch.full(shapes[2], 127, dtype=torch.uint8, device=device),
    )
    out_buf = torch.empty_like(query)
    sparse = PreparedFp8SparseAttention(
        query, k_cache, v_cache, selected, block_table, requests, positions, out_buf,
        gate=gate, k_descale=k_descale, v_descale=v_descale, encoded=enc_example,
    )
    assert sparse.outputs_mxfp8
    assert sparse.use_bq4 == use_direct

    o_vals, o_sr, o_sm = sparse(
        k_cache, v_cache, query=query, selected=selected, block_table=block_table,
        requests=requests, positions=positions, gate=gate, k_descale=k_descale, v_descale=v_descale,
    )
    torch.cuda.synchronize(device)

    vals_f = o_vals.float().view(rows, q_heads * dim // 32, 32)
    scales_f = torch.exp2(o_sr.float() - 127.0).unsqueeze(-1)
    got_f = (vals_f * scales_f).view(rows, q_heads, dim)
    assert torch.isfinite(got_f).all()

    # Unmapped-page rows and inactive rows must be exact zeros (no NaN poisoning).
    torch.testing.assert_close(
        got_f[live_rows:], torch.zeros_like(got_f[live_rows:]), atol=0.0, rtol=0.0
    )

    sparse_bf16 = PreparedFp8SparseAttention(
        query, k_cache, v_cache, selected, block_table, requests, positions, out_buf,
        gate=gate, k_descale=k_descale, v_descale=v_descale, encoded=None,
    )
    got_bf16 = sparse_bf16(
        k_cache, v_cache, query=query, selected=selected, block_table=block_table,
        requests=requests, positions=positions, gate=gate, k_descale=k_descale, v_descale=v_descale,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(got_bf16).all()
    torch.testing.assert_close(
        got_bf16[live_rows:], torch.zeros_like(got_bf16[live_rows:]), atol=0.0, rtol=0.0
    )
    ref_mx = mxfp8.quantize_mxfp8_rows_torch(got_bf16.flatten(1))
    torch.testing.assert_close(o_vals.view(torch.uint8), ref_mx.values.view(torch.uint8), atol=0.0, rtol=0.0)
    torch.testing.assert_close(o_sr, ref_mx.scale_rows.view(torch.uint8), atol=0.0, rtol=0.0)
    torch.testing.assert_close(o_sm.permute(3, 4, 1, 5, 2, 0), ref_mx.scale_mma.view(torch.uint8), atol=0.0, rtol=0.0)

    sample_rows = [0, 1, 3, 4, 15, split - 2, split - 1, split, split + 1, split + 8, live_rows - 1, live_rows]
    ref = _ref_sparse_gqa(
        query[sample_rows], k_cache, v_cache, selected[sample_rows], block_table,
        requests[sample_rows], positions[sample_rows], gate[sample_rows], k_descale, v_descale,
        page_size, direct_groups=use_direct,
    ).float()
    for idx, r in enumerate(sample_rows):
        if r >= live_rows:
            torch.testing.assert_close(got_bf16[r].float(), ref[idx], atol=0.0, rtol=0.0)
            continue
        cos = torch.nn.functional.cosine_similarity(
            got_bf16[r].float().flatten(), ref[idx].flatten(), dim=0
        ).item()
        assert cos > 0.996, f"row={r} pos={positions[r].item()} req={requests[r].item()} cosine={cos}"


def test_gdn_l2_ring_matches_linear_prefill_bit_exact():
    device = _require_sm121()
    torch.manual_seed(9)
    key_heads, value_heads, head_dim = 16, 32, 128
    conv_dim = (2 * key_heads + value_heads) * head_dim
    tokens = 2048
    max_seqs = 2
    state_slots = 12
    conv_len = 4

    # num_tokens = 1912 < tokens = 2048 exercises _zero_inactive_mxfp8_tail_kernel.
    case = PrefillCase(recipe="gdn", key_heads=key_heads, value_heads=value_heads, lengths=(512, 1400))
    vals = make_inputs(case, device=device)
    args = dict(vals)
    a_live, b_live = args.pop("raw_g"), args.pop("raw_beta")
    args["a"] = torch.zeros((tokens, value_heads), dtype=a_live.dtype, device=device)
    args["b"] = torch.zeros((tokens, value_heads), dtype=b_live.dtype, device=device)
    args["a"][: a_live.shape[0]] = a_live
    args["b"][: b_live.shape[0]] = b_live

    projected = torch.randn((tokens, conv_dim), dtype=torch.bfloat16, device=device) * 0.25
    z = torch.randn((tokens, value_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.25
    conv_weight = torch.randn((conv_dim, conv_len), dtype=torch.bfloat16, device=device) * 0.1
    norm_weight = torch.randn((head_dim,), dtype=torch.float32, device=device) * 0.2 + 1.0

    conv_slots = torch.arange(max_seqs, dtype=torch.int64, device=device)
    fresh = torch.ones((max_seqs,), dtype=torch.bool, device=device)
    accepted = torch.zeros((max_seqs,), dtype=torch.int32, device=device)
    conv_state_lin = torch.zeros((state_slots, conv_dim, conv_len - 1), dtype=torch.bfloat16, device=device)
    conv_state_ring = conv_state_lin.clone()

    convolved = torch.empty_like(projected)
    conv_caps = short_conv.Caps(
        device=device,
        mode="prefill",
        channels=conv_dim,
        kernel_size=conv_len,
        max_tokens=tokens,
        max_seqs=max_seqs,
        max_state_slots=state_slots,
    )
    conv_args = {
        "x": projected, "conv_weight": conv_weight, "query_start_loc": args["cu_seqlens"],
        "state_slot_ids": conv_slots, "state_is_fresh": fresh, "num_accepted_tokens": accepted,
        "conv_state": conv_state_lin, "out": convolved, "num_seqs": args["num_seqs"],
        "num_tokens": args["num_tokens"],
    }
    conv_plan = short_conv.plan(conv_caps, invocation=short_conv.invocation_from_tensors(**conv_args))

    rec_state_lin = args["recurrent_state"].clone()
    rec_state_ring = args["recurrent_state"].clone()
    out_lin = torch.empty((tokens, value_heads, head_dim), dtype=torch.bfloat16, device=device)

    rec_caps = gdn_prefill.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=int(args["cu_seqlens"].numel() - 1),
        max_state_slots=int(args["recurrent_state"].shape[0]),
        key_heads=key_heads,
        value_heads=value_heads,
        head_dim=head_dim,
        model_dtype=torch.bfloat16,
        state_dtype=args["recurrent_state"].dtype,
        intermediate_dtype=torch.bfloat16,
        qk_l2norm=True,
        checkpoint_export=True,
        null_state_index=0,
    )
    lin_rec_args = dict(
        args,
        q=convolved[:, : key_heads * head_dim].view(tokens, key_heads, head_dim),
        k=convolved[:, key_heads * head_dim : 2 * key_heads * head_dim].view(tokens, key_heads, head_dim),
        v=convolved[:, 2 * key_heads * head_dim :].view(tokens, value_heads, head_dim),
        recurrent_state=rec_state_lin,
        output=out_lin,
    )
    rec_plan = gdn_prefill.plan(rec_caps, invocation=gdn_prefill.invocation_from_tensors(**lin_rec_args))
    saved = {}

    def prep_conv(st):
        specs = conv_plan.scratch_specs()
        sc = {sp.name: torch.empty(sp.shape, dtype=sp.dtype, device=device) for sp in specs}
        b = st.bind(plan=conv_plan, **conv_args, scratch=tuple(sc.values()))
        saved["conv_b"] = b
        return PreparedCall(run=lambda: st.run(b), owners=(*sc.values(), b))

    def prep_rec(st):
        (spec,) = st.layout.scratch_specs()
        sc = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = st.bind(scratch=sc, **lin_rec_args)
        saved["rec_b"] = b
        return PreparedCall(run=lambda: st.run(b), owners=(sc, b))

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        session.prepare((
            conv_plan.request(name="conv", prepare_call=prep_conv),
            rec_plan.request(name="rec", prepare_call=prep_rec),
        ))
        conv_plan.prepared.state.run(saved["conv_b"])
        rec_plan.prepared.state.run(saved["rec_b"])

        shapes = mxfp8.dense_rows_storage_shapes(tokens, value_heads * head_dim)
        enc_lin = (
            torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device),
            torch.empty(shapes[1], dtype=torch.uint8, device=device),
            torch.empty(shapes[2], dtype=torch.uint8, device=device),
        )
        out_norm = PreparedGatedRMSNorm(
            out_lin, z, norm_weight, None, args["num_tokens"],
            eps=1e-6, round_normalized=True, activation="silu",
            encoded=mxfp8.dense_rows_from_bases(*enc_lin),
        )
        out_norm()

        ring = PreparedGdnL2Ring(
            recurrent_plan=rec_plan,
            conv_plan=conv_plan,
            key_heads=key_heads,
            value_heads=value_heads,
            tokens=tokens,
            max_seqs=int(args["cu_seqlens"].numel() - 1),
            conv_state=conv_state_ring,
            recurrent_state=rec_state_ring,
            gate_row_stride=z.view(tokens, -1).stride(0),
            norm_eps=1e-6,
            round_normalized=True,
            bf16_weight=False,
            silu_gate=True,
            norm_before_gate=True,
            weight_per_head=False,
            scale=head_dim ** -0.5,
            eps=1e-6,
            device=device,
            window_tiles=20,
        )
        ws_warm = torch.empty((ring.workspace_nbytes,), dtype=torch.uint8, device=device)
        ws_run = torch.empty((ring.workspace_nbytes,), dtype=torch.uint8, device=device)
        gathered = torch.empty(
            (int(args["cu_seqlens"].numel() - 1), ring.channels, ring.conv_state_length),
            dtype=torch.bfloat16,
            device=device,
        )
        enc_ring = (
            torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device),
            torch.empty(shapes[1], dtype=torch.uint8, device=device),
            torch.empty(shapes[2], dtype=torch.uint8, device=device),
        )
        ring.prewarm(
            projected=projected, z=z, a=args["a"], b=args["b"],
            conv_weight=conv_weight, A_log=args["A_log"], dt_bias=args["dt_bias"],
            norm_weight=norm_weight, query_start_loc=args["cu_seqlens"],
            convolution_slots=conv_slots, fresh=fresh, accepted_tokens=accepted,
            initial_state_indices=args["initial_state_indices"],
            final_state_indices=args["final_state_indices"],
            checkpoint_state_indices=args["checkpoint_state_indices"],
            checkpoint_offsets=args["checkpoint_offsets"],
            num_seqs=args["num_seqs"], num_tokens=args["num_tokens"],
            conv_state=conv_state_ring, recurrent_state=rec_state_ring,
            workspace=ws_warm, gathered_conv=gathered,
            out_values=enc_ring[0], out_scale_rows=enc_ring[1], out_scale_mma=enc_ring[2],
        )
        del ws_warm
        conv_state_ring.zero_()
        rec_state_ring.copy_(args["recurrent_state"])
        conv_ring = torch.empty(ring.conv_ring_shape, dtype=torch.bfloat16, device=device)
        o_ring = torch.empty(ring.o_ring_shape, dtype=torch.bfloat16, device=device)
        _gdn_prefill_l2_ring_op(
            projected, z, args["a"], args["b"], conv_weight, args["A_log"], args["dt_bias"],
            norm_weight, args["cu_seqlens"], conv_slots, fresh, accepted,
            args["initial_state_indices"], args["final_state_indices"],
            args["checkpoint_state_indices"], args["checkpoint_offsets"],
            args["num_seqs"], args["num_tokens"], conv_state_ring, rec_state_ring,
            ws_run, gathered, conv_ring, o_ring, enc_ring[0], enc_ring[1], enc_ring[2],
            ring.handle,
        )
        torch.cuda.synchronize(device)

    torch.testing.assert_close(rec_state_ring, rec_state_lin, atol=0.0, rtol=0.0)
    torch.testing.assert_close(conv_state_ring, conv_state_lin, atol=0.0, rtol=0.0)
    torch.testing.assert_close(enc_ring[0].view(torch.uint8), enc_lin[0].view(torch.uint8), atol=0.0, rtol=0.0)
    torch.testing.assert_close(enc_ring[1], enc_lin[1], atol=0.0, rtol=0.0)
    torch.testing.assert_close(enc_ring[2], enc_lin[2], atol=0.0, rtol=0.0)


def test_functional_qsa_only_forwards_groups_only_when_enabled(monkeypatch):
    from hyperflare_recipes.recipes.qwen38 import attention_overlap

    seen_kwargs = []

    def fake_bind(plan, *, scratch, **bindings):
        return ("bound", plan, scratch, bindings)

    def fake_run(binding, **kwargs):
        seen_kwargs.append(kwargs)

    monkeypatch.setattr(attention_overlap.qsa, "bind", fake_bind)
    monkeypatch.setattr(attention_overlap.qsa, "run", fake_run)

    for groups_only in (False, True):
        attn = SimpleNamespace(
            plan="plan",
            binding_kwargs={"k_descale": "k"},
            cache_only=False,
            sparse=object(),
            _qsa_groups_only=groups_only,
        )
        fqsa = attention_overlap.FunctionalQSA(attn)
        reads = ["k"] + list(range(len(attention_overlap._DYNAMIC_FIELDS)))
        writes = list(range(len(attention_overlap._MUTABLE_BINDING_FIELDS)))
        fqsa.run(reads, writes, "ws")

    assert "groups_only" not in seen_kwargs[0]
    assert seen_kwargs[1]["groups_only"] is True
    assert PreparedSparseAttention.fuses_gate is False
    assert PreparedSparseAttention.outputs_mxfp8 is False


def test_prepared_gdn_l2_ring_uses_tuned_window_tiles_and_checks_ring_slots(monkeypatch):
    import importlib

    from hyperflare_recipes.components import gdn_l2_ring

    contract = importlib.import_module("b12x.sequence._shared.delta_prefill.contract")
    seen_window_tiles = []

    class FakeLayout:
        def __init__(self, *, window_tiles, workspace_windows):
            self.caps = SimpleNamespace(tiles_capacity=128, max_seqs=2, heads=32)
            self.v_split = 1
            self.k_split = 1
            self.stages = 2
            self.window_tiles = window_tiles
            self.workspace_windows = workspace_windows
            self.max_windows = -(-128 // window_tiles)
            self.max_sequence_tiles = 128

        def scratch_specs(self):
            return (SimpleNamespace(nbytes=4096),)

    def fake_materialize(_caps, **kwargs):
        seen_window_tiles.append(kwargs["window_tiles"])
        return FakeLayout(
            window_tiles=kwargs["window_tiles"],
            workspace_windows=kwargs["workspace_windows"],
        )

    monkeypatch.setattr(
        gdn_l2_ring,
        "require_prepared",
        lambda _plan, _id: SimpleNamespace(algorithm="sequential", layout=FakeLayout(window_tiles=24, workspace_windows=2)),
    )
    monkeypatch.setattr(contract, "materialize_layout", fake_materialize)
    monkeypatch.setattr(gdn_l2_ring.dp_kernels, "_side_resources", lambda _dev, _w: "res")

    conv_plan = SimpleNamespace(
        query=SimpleNamespace(state_length=3, kernel_size=4, state_capacity=8, max_speculative_tokens=0)
    )
    conv_state = torch.zeros((8, 8192, 3), dtype=torch.bfloat16)
    rec_state = torch.zeros((8, 32, 128, 128), dtype=torch.float32)

    ring = PreparedGdnL2Ring(
        recurrent_plan=object(),
        conv_plan=conv_plan,
        key_heads=16,
        value_heads=32,
        tokens=2048,
        max_seqs=2,
        conv_state=conv_state,
        recurrent_state=rec_state,
        gate_row_stride=4096,
        norm_eps=1e-6,
        round_normalized=True,
        bf16_weight=False,
        silu_gate=True,
        norm_before_gate=True,
        weight_per_head=False,
        scale=128**-0.5,
        eps=1e-6,
        device=torch.device("cpu"),
    )
    assert seen_window_tiles == [24]
    assert ring.window_tiles == 24

    monkeypatch.setattr(
        contract,
        "materialize_layout",
        lambda _caps, **kwargs: FakeLayout(window_tiles=kwargs["window_tiles"], workspace_windows=3),
    )
    with pytest.raises(ValueError, match="workspace_windows <= 2"):
        PreparedGdnL2Ring(
            recurrent_plan=object(),
            conv_plan=conv_plan,
            key_heads=16,
            value_heads=32,
            tokens=2048,
            max_seqs=2,
            conv_state=conv_state,
            recurrent_state=rec_state,
            gate_row_stride=4096,
            norm_eps=1e-6,
            round_normalized=True,
            bf16_weight=False,
            silu_gate=True,
            norm_before_gate=True,
            weight_per_head=False,
            scale=128**-0.5,
            eps=1e-6,
            device=torch.device("cpu"),
        )
