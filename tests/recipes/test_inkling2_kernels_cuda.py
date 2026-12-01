# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GPU numerical reference tests for Inkling 2 Triton ring, residual, and loop kernels."""

import os

import pytest
import torch
import triton

from ignition.preparation.triton import launch_triton, prepare_triton
from hyperflare_recipes.recipes.inkling2.attention import _retain_kv_kernel, _stage_kv_kernel
from hyperflare_recipes.recipes.inkling2.loop import (
    GateWeights,
    PreparedCrossPassRouter,
    PreparedMessageGate,
    PreparedSharedQKVNormCat,
)
from hyperflare_recipes.recipes.inkling2.pool import KV_DTYPE, PAGE_TOKENS
from hyperflare_recipes.recipes.inkling2.residual import PreparedResidualMix

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires assigned CUDA device",
)


def _reference_stage(rings, values, state_rows, starts, lengths, query_start_loc, *, window, pages):
    rows, capacity = starts.numel(), pages * PAGE_TOKENS
    ring = rings[state_rows.long()].view(KV_DTYPE).view(rows, -1, *values.shape[1:])
    first = (starts - window + 1).clamp_min(0)
    positions = first[:, None] + torch.arange(capacity, device=values.device)
    previous = ring[torch.arange(rows, device=values.device)[:, None], positions.remainder(ring.shape[1])].to(values.dtype)
    index = (query_start_loc[:-1, None] + positions - starts[:, None]).clamp(0, values.shape[0] - 1)
    staged = torch.where((positions < starts[:, None])[:, :, None, None], previous, values[index])
    out_lengths = torch.where(lengths > 0, starts - first + lengths, 0).int()
    valid = (lengths[:, None] > 0) & (positions < (starts + lengths)[:, None])
    staged = torch.where(valid[:, :, None, None], staged, 0)
    return staged.clamp(-448, 448).to(KV_DTYPE).view(rows * pages, PAGE_TOKENS, *values.shape[1:]), out_lengths


def _reference_retain(rings, values, state_rows, starts, counts, query_start_loc):
    out = rings.clone()
    rows = starts.numel()
    ring = out[state_rows.long()].view(KV_DTYPE).view(rows, -1, *values.shape[1:])
    capacity = ring.shape[1]
    first = starts + counts - capacity
    positions = first[:, None] + (torch.arange(capacity, device=values.device) - first[:, None]).remainder(capacity)
    indices = (query_start_loc[:-1, None] + positions - starts[:, None]).clamp(0, values.shape[0] - 1)
    current = values[indices].clamp(-448, 448)
    keep = ((positions < starts[:, None]) | (positions < 0))[:, :, None, None]
    retained = torch.where(keep, ring.to(values.dtype), current).to(KV_DTYPE)
    retained_u8 = retained.view(torch.uint8).view(rows, -1)
    for b in range(rows):
        if int(counts[b].item()) > 0:
            out[int(state_rows[b].item())].copy_(retained_u8[b])
    return out


@torch.no_grad()
@pytest.mark.parametrize("kv_heads", [8, 2])
@pytest.mark.parametrize("mode", ["prefill_short", "prefill_wrap", "verify_mixed"])
def test_fused_kv_ring_stage_and_retain_match_reference(kv_heads, mode):
    device = torch.device("cuda:0")
    torch.manual_seed(17)
    window, ring_len = 1024, 1024 + PAGE_TOKENS
    dim = 128
    row_elems = kv_heads * dim
    state_slots = 6
    key_rings = (torch.randn(state_slots, ring_len, kv_heads, dim, device=device) * 4.0).clamp(-448, 448).to(KV_DTYPE)
    val_rings = (torch.randn(state_slots, ring_len, kv_heads, dim, device=device) * 4.0).clamp(-448, 448).to(KV_DTYPE)
    key_rings_u8 = key_rings.view(torch.uint8).view(state_slots, -1).contiguous()
    val_rings_u8 = val_rings.view(torch.uint8).view(state_slots, -1).contiguous()

    if mode == "prefill_short":
        requests, max_q, tokens = 1, 512, 512
        state_rows = torch.tensor([2], dtype=torch.int32, device=device)
        starts = torch.tensor([0], dtype=torch.int32, device=device)
        lengths = torch.tensor([317], dtype=torch.int32, device=device)
        counts = lengths.clone()
        qstart = torch.tensor([0, 317], dtype=torch.int32, device=device)
    elif mode == "prefill_wrap":
        requests, max_q, tokens = 1, 2048, 2048
        state_rows = torch.tensor([4], dtype=torch.int32, device=device)
        starts = torch.tensor([1537], dtype=torch.int32, device=device)
        lengths = torch.tensor([1400], dtype=torch.int32, device=device)
        counts = lengths.clone()
        qstart = torch.tensor([0, 1400], dtype=torch.int32, device=device)
    else:
        requests, max_q, tokens = 4, 8, 32
        state_rows = torch.tensor([5, 1, 3, 0], dtype=torch.int32, device=device)
        # Includes start=0, wrap-around start, tail start, and an inactive row (length=0).
        starts = torch.tensor([0, 1021, 2300, 1500], dtype=torch.int32, device=device)
        lengths = torch.tensor([5, 8, 3, 0], dtype=torch.int32, device=device)
        counts = torch.tensor([3, 8, 1, 0], dtype=torch.int32, device=device)
        qstart = torch.tensor([0, 5, 13, 16, 16], dtype=torch.int32, device=device)

    keys = (torch.randn(tokens, kv_heads, dim, device=device, dtype=torch.bfloat16) * 20.0)
    vals = (torch.randn(tokens, kv_heads, dim, device=device, dtype=torch.bfloat16) * 20.0)
    # Include saturation values beyond +-448 to verify clamping matches reference.
    keys[0, 0, 0] = 600.0
    vals[0, 0, 1] = -600.0

    staged_pages = -(-(window - 1 + max_q) // PAGE_TOKENS)
    cap = staged_pages * PAGE_TOKENS
    out_k = torch.empty((requests * staged_pages, PAGE_TOKENS, kv_heads, dim), dtype=KV_DTYPE, device=device)
    out_v = torch.empty_like(out_k)
    out_len = torch.empty((requests,), dtype=torch.int32, device=device)
    row_stride = key_rings_u8.stride(0)
    stage_opts = dict(
        RING_LEN=ring_len, RING_ROW_STRIDE=row_stride, WINDOW=window, CAPACITY=cap,
        ROW_ELEMS=row_elems, MAX_TOKENS=tokens, BLOCK_E=triton.next_power_of_2(row_elems), num_warps=4,
    )
    stage_args = (key_rings_u8.view(KV_DTYPE), val_rings_u8.view(KV_DTYPE), keys, vals,
                  state_rows, starts, lengths, qstart, out_k, out_v, out_len)
    stage_compiled = prepare_triton(_stage_kv_kernel, stage_args, (requests, cap, 1), **stage_opts).compiled
    launch_triton(_stage_kv_kernel, stage_compiled, stage_args, (requests, cap, 1), **stage_opts)

    ref_k, ref_len = _reference_stage(key_rings_u8, keys, state_rows, starts, lengths, qstart,
                                      window=window, pages=staged_pages)
    ref_v, _ = _reference_stage(val_rings_u8, vals, state_rows, starts, lengths, qstart,
                                window=window, pages=staged_pages)
    assert torch.equal(out_len, ref_len)
    assert torch.equal(out_k.view(torch.uint8), ref_k.view(torch.uint8))
    assert torch.equal(out_v.view(torch.uint8), ref_v.view(torch.uint8))

    ref_retained_k = _reference_retain(key_rings_u8, keys, state_rows, starts, counts, qstart)
    ref_retained_v = _reference_retain(val_rings_u8, vals, state_rows, starts, counts, qstart)
    retain_w = min(max_q, ring_len)
    retain_opts = dict(
        RING_LEN=ring_len, RING_ROW_STRIDE=row_stride, ROW_ELEMS=row_elems, MAX_TOKENS=tokens,
        BLOCK_E=triton.next_power_of_2(row_elems), num_warps=4,
    )
    retain_args = (key_rings_u8.view(KV_DTYPE), val_rings_u8.view(KV_DTYPE), keys, vals,
                   state_rows, starts, counts, qstart)
    retain_compiled = prepare_triton(_retain_kv_kernel, retain_args, (requests, retain_w, 1), **retain_opts).compiled
    launch_triton(_retain_kv_kernel, retain_compiled, retain_args, (requests, retain_w, 1), **retain_opts)
    assert torch.equal(key_rings_u8, ref_retained_k)
    assert torch.equal(val_rings_u8, ref_retained_v)


@torch.no_grad()
@pytest.mark.parametrize("hidden", [2304, 4608])
@pytest.mark.parametrize("sources,streams,addend", [(1, 1, False), (4, 3, False), (7, 1, True), (9, 3, True)])
@pytest.mark.parametrize("tokens", [1, 17, 512])
def test_fused_mixture_norm_matches_pytorch_reference(hidden, sources, streams, addend, tokens):
    device = torch.device("cuda:0")
    torch.manual_seed(29)
    eps = 1e-6
    inputs = tuple(torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16) for _ in range(sources))
    add = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16) if addend else None
    queries = torch.randn(streams, hidden, device=device, dtype=torch.float32) * (hidden ** -0.5)
    norms = tuple(torch.randn(hidden, device=device, dtype=torch.bfloat16) for _ in range(streams))

    op = PreparedResidualMix(inputs[0], queries, norms, sources=sources, eps=eps,
                             session=None, name="ref", addend=addend)
    actual_mix = op.mix(inputs, addend=add)
    actual_out = op(inputs, addend=add)

    # Pure-PyTorch FP32 reference.
    vals = [x.float() for x in inputs]
    if addend:
        vals[-1] = vals[-1] + add.float()
    normed = [v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps) for v in vals]
    stacked = torch.stack(normed, dim=1)  # [T, S, H]
    for s in range(streams):
        scores = torch.einsum("tsh,h->ts", stacked, queries[s])
        probs = torch.softmax(scores, dim=-1)
        ref_mix = torch.einsum("ts,tsh->th", probs, stacked)
        ref_norm = ref_mix * torch.rsqrt(ref_mix.square().mean(-1, keepdim=True) + eps)
        ref_out = (ref_norm * norms[s].float()).to(torch.bfloat16)
        assert (actual_mix[s] - ref_mix).abs().max().item() <= 1e-4
        torch.testing.assert_close(actual_out[s], ref_out, rtol=1e-2, atol=1e-2)
        rel_l2 = (actual_out[s].float() - ref_out.float()).norm() / ref_out.float().norm()
        assert rel_l2.item() <= 1e-4
        cos = torch.nn.functional.cosine_similarity(actual_out[s].float().flatten(), ref_out.float().flatten(), dim=0)
        assert cos.item() >= 0.99999


def _reference_controller(dest, s0, s1, query, down, gain, forget, norm, eps):
    """Exact two-source attention-residual message + vLLM Inkling2MessageController reference."""
    n0 = s0.float() * torch.rsqrt(s0.float().square().mean(-1, keepdim=True) + eps)
    n1 = s1.float() * torch.rsqrt(s1.float().square().mean(-1, keepdim=True) + eps)
    scores = torch.stack((n0 @ query, n1 @ query), dim=-1)
    probs = torch.softmax(scores, dim=-1)
    message = probs[:, :1] * n0 + probs[:, 1:] * n1

    pair = torch.stack((dest, message), dim=1)
    pair = pair * torch.rsqrt(pair.square().mean(-1, keepdim=True) + 1e-6)
    hidden = torch.nn.functional.linear(pair.to(torch.bfloat16).flatten(1), down)
    f = torch.nn.functional.linear(hidden, forget).float()
    g = torch.nn.functional.linear(hidden, gain).float()
    blend = (1.0 - torch.tanh(f)) * dest + torch.tanh(g) * message
    normalized = blend * torch.rsqrt(blend.square().mean(-1, keepdim=True) + eps)
    return (normalized * norm.float()).to(torch.bfloat16)


@torch.no_grad()
@pytest.mark.parametrize("tokens", [1, 8, 64, 512])
def test_cross_pass_router_and_fused_message_gates_match_reference(tokens):
    device = torch.device("cuda:0")
    torch.manual_seed(43)
    hidden, rank, eps = 2304, 64, 1e-6
    num_streams = 4

    s0 = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    s1 = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    queries = torch.randn(num_streams, hidden, device=device, dtype=torch.float32) * (hidden ** -0.5)
    dests = [torch.randn(tokens, hidden, device=device, dtype=torch.float32) for _ in range(num_streams)]
    shared_dest = dests[0]
    shared_norm = torch.randn(hidden, device=device, dtype=torch.bfloat16)
    norms = [torch.randn(hidden, device=device, dtype=torch.bfloat16) for _ in range(num_streams)]

    raw_weights = []
    gates = []
    for idx in range(num_streams):
        down = (torch.randn(rank, 2 * hidden, device=device) * 0.02).to(torch.bfloat16)
        gain = (torch.randn(hidden, rank, device=device) * 0.02).to(torch.bfloat16)
        forget = (torch.randn(hidden, rank, device=device) * 0.02).to(torch.bfloat16)
        raw_weights.append((down, gain, forget))
        gw = GateWeights(
            down=down,
            forget_gain=torch.cat((forget, gain), dim=0).contiguous(),
            forget_t=forget.t().contiguous(),
            gain_t=gain.t().contiguous(),
        )
        gates.append(PreparedMessageGate(
            gw, norms[idx], stream_idx=idx, num_streams=num_streams,
            tokens=tokens, hidden=hidden, eps=eps,
        ))

    router = PreparedCrossPassRouter(queries, tokens=tokens, hidden=hidden, eps=eps)
    n0, n1, probs = router(s0, s1)

    # Independent per-stream path (global loop layers and MLP controller; exercises decode and tiled prefill paths).
    for idx in range(num_streams):
        actual = gates[idx](dests[idx], n0, n1, probs)
        ref = _reference_controller(dests[idx], s0, s1, queries[idx], *raw_weights[idx], norms[idx], eps)
        cos = torch.nn.functional.cosine_similarity(actual.float().flatten(), ref.float().flatten(), dim=0)
        rel_l2 = (actual.float() - ref.float()).norm() / ref.float().norm()
        assert cos.item() >= 0.9999, f"tokens={tokens} stream={idx} cos={cos.item()}"
        assert rel_l2.item() <= 1.5e-2, f"tokens={tokens} stream={idx} rel_l2={rel_l2.item()}"

    # Shared-hidden Q/K/V path (sliding loop layers; exercises _norm_cat_qkv_shared_hidden and _gate_mix_rms_norm_qkv_shared).
    shared_gates = [
        PreparedMessageGate(
            GateWeights(
                down=raw_weights[idx][0],
                forget_gain=torch.cat((raw_weights[idx][2], raw_weights[idx][1]), dim=0).contiguous(),
                forget_t=raw_weights[idx][2].t().contiguous(),
                gain_t=raw_weights[idx][1].t().contiguous(),
            ),
            shared_norm, stream_idx=idx, num_streams=num_streams,
            tokens=tokens, hidden=hidden, eps=eps,
        )
        for idx in range(3)
    ]
    qkv_cat = PreparedSharedQKVNormCat(shared_norm, base_stream=0, num_streams=num_streams,
                                       tokens=tokens, hidden=hidden, eps=eps, device=device)
    cat_q, cat_k, cat_v = qkv_cat(shared_dest, n0, n1, probs)
    if qkv_cat.use_fused_mix:
        outs = qkv_cat.mix_qkv(shared_dest, n0, n1, probs,
                               shared_gates[0].compute_fg(cat_q),
                               shared_gates[1].compute_fg(cat_k),
                               shared_gates[2].compute_fg(cat_v))
    else:
        outs = (
            shared_gates[0].apply_with_cat(shared_dest, cat_q, n0, n1, probs),
            shared_gates[1].apply_with_cat(shared_dest, cat_k, n0, n1, probs),
            shared_gates[2].apply_with_cat(shared_dest, cat_v, n0, n1, probs),
        )
    for idx in range(3):
        ref = _reference_controller(shared_dest, s0, s1, queries[idx], *raw_weights[idx], shared_norm, eps)
        cos = torch.nn.functional.cosine_similarity(outs[idx].float().flatten(), ref.float().flatten(), dim=0)
        rel_l2 = (outs[idx].float() - ref.float()).norm() / ref.float().norm()
        assert cos.item() >= 0.9999, f"shared tokens={tokens} stream={idx} cos={cos.item()}"
        assert rel_l2.item() <= 1.5e-2, f"shared tokens={tokens} stream={idx} rel_l2={rel_l2.item()}"


@torch.no_grad()
@pytest.mark.parametrize("local", [True, False])
def test_qrs_and_key_l2_clip_kernels_match_reference(local):
    from hyperflare_recipes.recipes.inkling2.arithmetic import l2_clip, log_scaling
    from hyperflare_recipes.recipes.inkling2.attention import (
        Columns,
        RELATIVE_RANK,
        _key_l2_clip_kernel,
        _qrs_clip_kernel,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(61)
    tokens, heads, kv_heads, dim = 33, 16, 8, 128
    qk_clip, rel_clip, eps = 6.0, 4.0, 1e-6
    log_floor, log_alpha = 512.0, 0.12
    columns = Columns.of(local, heads, kv_heads, dim, 4)
    proj0 = torch.randn(tokens, columns.widths()[0], device=device, dtype=torch.bfloat16) * 2.5
    parts = columns.split([proj0] + [torch.empty((tokens, w), device=device, dtype=torch.bfloat16) for w in columns.widths()[1:]])
    q_scale = torch.randn(heads, dim, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    r_scale = torch.randn(heads, RELATIVE_RANK, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    positions = torch.tensor([-1, 0, 1, 511, 512, 4096] + [i * 19 for i in range(tokens - 6)], device=device, dtype=torch.int64)

    offsets, off = {}, 0
    for col_name, col_w in columns.streams[0]:
        offsets[col_name] = off
        off += col_w

    out_q = torch.empty((tokens, heads, dim), dtype=torch.bfloat16, device=device)
    out_r = torch.empty((tokens, heads, RELATIVE_RANK), dtype=torch.bfloat16, device=device)
    out_s = torch.empty((tokens, heads), dtype=torch.float32, device=device)
    qrs_opts = dict(
        PROJ_STRIDE=proj0.stride(0),
        Q_OFF=offsets["query"], R_OFF=offsets["relative"], S_OFF=offsets["sink"],
        HEADS=heads, DIM=dim, REL_RANK=RELATIVE_RANK,
        QS0=q_scale.stride(0), QS1=q_scale.stride(1), RS0=r_scale.stride(0), RS1=r_scale.stride(1),
        QK_CLIP=qk_clip, REL_CLIP=rel_clip, EPS=eps,
        USE_TAU=not local, LOG_FLOOR=log_floor, LOG_ALPHA=log_alpha,
        num_warps=2, enable_fp_fusion=False,
    )
    qrs_args = (proj0, q_scale, r_scale, positions, out_q, out_r, out_s)
    qrs_compiled = prepare_triton(_qrs_clip_kernel, qrs_args, (tokens, heads, 1), **qrs_opts).compiled
    launch_triton(_qrs_clip_kernel, qrs_compiled, qrs_args, (tokens, heads, 1), **qrs_opts)

    tau = None if local else log_scaling(positions, log_floor, log_alpha)
    ref_q = l2_clip(parts["query"].reshape(tokens, heads, dim), qk_clip, scale=q_scale, tau=tau)
    ref_r = l2_clip(parts["relative"].reshape(tokens, heads, RELATIVE_RANK), rel_clip, scale=r_scale, tau=tau)
    ref_s = parts["sink"].to(dtype=torch.float32, memory_format=torch.contiguous_format)
    torch.testing.assert_close(out_q, ref_q, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_r, ref_r, rtol=1e-2, atol=1e-2)
    assert torch.equal(out_s, ref_s)

    key_in = torch.randn(tokens, kv_heads * dim, device=device, dtype=torch.bfloat16) * 2.5
    key_out = torch.empty((tokens, kv_heads, dim), dtype=torch.bfloat16, device=device)
    key_opts = dict(KV_HEADS=kv_heads, DIM=dim, QK_CLIP=qk_clip, EPS=eps, num_warps=2, enable_fp_fusion=False)
    key_compiled = prepare_triton(_key_l2_clip_kernel, (key_in, key_out), (tokens, kv_heads, 1), **key_opts).compiled
    launch_triton(_key_l2_clip_kernel, key_compiled, (key_in, key_out), (tokens, kv_heads, 1), **key_opts)
    ref_k = l2_clip(key_in.reshape(tokens, kv_heads, dim), qk_clip)
    torch.testing.assert_close(key_out, ref_k, rtol=1e-2, atol=1e-2)


@torch.no_grad()
def test_local_kv_sconv_clip_norm_verify_matches_reference_with_inactive_slots():
    from types import SimpleNamespace
    from hyperflare_recipes.components.causal_convolution import PreparedCausalConvolution
    from hyperflare_recipes.recipes.inkling2.arithmetic import l2_clip
    from hyperflare_recipes.recipes.inkling2.attention import _local_kv_sconv_clip_norm_verify

    device = torch.device("cuda:0")
    torch.manual_seed(73)
    seqs, tokens, kv_heads, dim = 4, 24, 8, 128
    kv_ch = kv_heads * dim
    qk_clip, clip_eps, norm_eps = 6.0, 1e-6, 1e-6
    xk = torch.randn(tokens, kv_ch + 16, device=device, dtype=torch.bfloat16)[:, :kv_ch]
    xv = torch.randn(tokens, kv_ch + 24, device=device, dtype=torch.bfloat16)[:, :kv_ch]
    wk = torch.randn(kv_ch, 1, 4, device=device, dtype=torch.bfloat16)
    wv = torch.randn(kv_ch, 1, 4, device=device, dtype=torch.bfloat16)
    hk = torch.randn(6, 3, kv_ch, device=device, dtype=torch.bfloat16)
    hv = torch.randn(6, 3, kv_ch, device=device, dtype=torch.bfloat16)

    # Row 3 is inactive with a sentinel -1 state row; trailing tokens are padded with pos=-1.
    state_rows = torch.tensor([4, 1, 5, -1], dtype=torch.int64, device=device)
    lengths = torch.tensor([6, 5, 4, 0], dtype=torch.int32, device=device)
    starts = torch.tensor([0, 17, 1023, 0], dtype=torch.int64, device=device)
    qstart = torch.tensor([0, 6, 11, 15, 15], dtype=torch.int32, device=device)
    req_ids = torch.tensor([0] * 6 + [1] * 5 + [2] * 4 + [3] * 9, dtype=torch.int64, device=device)
    positions = torch.tensor(
        list(range(0, 6)) + list(range(17, 22)) + list(range(1023, 1027)) + [-1] * 9,
        dtype=torch.int64,
        device=device,
    )
    meta = SimpleNamespace(
        requests=req_ids, positions=positions, query_start_loc=qstart,
        state_rows=state_rows, starts=starts, lengths=lengths, max_query_tokens=8,
    )

    conv_k = PreparedCausalConvolution(wk, hk.clone(), dynamic_heads=0)
    conv_v = PreparedCausalConvolution(wv, hv.clone(), dynamic_heads=0)
    out_k = torch.empty((tokens, kv_heads, dim), dtype=torch.bfloat16, device=device)
    out_v = torch.empty((tokens, kv_heads, dim), dtype=torch.bfloat16, device=device)
    prev_k = torch.empty((seqs, 3, kv_ch), dtype=torch.bfloat16, device=device)
    prev_v = torch.empty((seqs, 3, kv_ch), dtype=torch.bfloat16, device=device)
    opts = dict(
        TOKENS=tokens, SEQS=seqs, KV_HEADS=kv_heads, DIM=dim,
        XKS=xk.stride(0), XVS=xv.stride(0),
        HKS0=hk.stride(0), HKS1=hk.stride(1),
        HVS0=hv.stride(0), HVS1=hv.stride(1),
        SCALE=float(conv_k.scale), QK_CLIP=qk_clip, CLIP_EPS=clip_eps, NORM_EPS=norm_eps,
        num_warps=2, enable_fp_fusion=False,
    )
    args = (xk, xv, conv_k.weight, conv_v.weight, hk, hv, req_ids, positions, qstart, state_rows, out_k, out_v, prev_k, prev_v)
    compiled = prepare_triton(_local_kv_sconv_clip_norm_verify, args, (max(tokens, seqs), kv_heads, 1), **opts).compiled
    launch_triton(_local_kv_sconv_clip_norm_verify, compiled, args, (max(tokens, seqs), kv_heads, 1), **opts)

    # Reference uses valid slot 0 for the inactive row because _forward reads Slots[row] unconditionally.
    ref_meta = SimpleNamespace(**{**meta.__dict__, "state_rows": torch.tensor([4, 1, 5, 0], dtype=torch.int64, device=device)})
    rk_conv, ref_pk = conv_k(xk, ref_meta, commit=False)
    rv_conv, ref_pv = conv_v(xv, ref_meta, commit=False)
    ref_k = l2_clip(rk_conv.reshape(tokens, kv_heads, dim), qk_clip)
    rv_f = rv_conv.reshape(tokens, kv_heads, dim).float()
    ref_v = (rv_f * torch.rsqrt(rv_f.square().mean(-1, keepdim=True) + norm_eps)).to(torch.bfloat16)

    torch.testing.assert_close(out_k, ref_k, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_v, ref_v, rtol=1e-2, atol=1e-2)
    assert torch.equal(prev_k[:3], ref_pk[:3])
    assert torch.equal(prev_v[:3], ref_pv[:3])
    assert torch.count_nonzero(prev_k[3]) == 0 and torch.count_nonzero(prev_v[3]) == 0


@torch.no_grad()
@pytest.mark.parametrize("is_local", [True, False])
def test_fused_layer_commit_kernel_matches_separate_commits(is_local):
    from types import SimpleNamespace
    from hyperflare_recipes.components.causal_convolution import PreparedCausalConvolution
    from hyperflare_recipes.recipes.inkling2.mini_decoder import _fused_layer_commit_kernel

    device = torch.device("cuda:0")
    torch.manual_seed(89)
    seqs, tokens, kv_heads, dim, hidden = 4, 32, 8, 128, 2304
    kv_ch = kv_heads * dim
    ring_len, retain_w = 1024 + PAGE_TOKENS, 8

    xk = torch.randn(tokens, kv_ch + 8, device=device, dtype=torch.bfloat16)[:, :kv_ch]
    xv = torch.randn(tokens, kv_ch + 16, device=device, dtype=torch.bfloat16)[:, :kv_ch]
    xa = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    xm = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    pk = torch.randn(seqs, 3, kv_ch, device=device, dtype=torch.bfloat16)
    pv = torch.randn(seqs, 3, kv_ch, device=device, dtype=torch.bfloat16)
    pa = torch.randn(seqs, 3, hidden, device=device, dtype=torch.bfloat16)
    pm = torch.randn(seqs, 3, hidden, device=device, dtype=torch.bfloat16)
    hk = torch.randn(6, 3, kv_ch, device=device, dtype=torch.bfloat16)
    hv = torch.randn(6, 3, kv_ch, device=device, dtype=torch.bfloat16)
    ha = torch.randn(6, 3, hidden, device=device, dtype=torch.bfloat16)
    hm = torch.randn(6, 3, hidden, device=device, dtype=torch.bfloat16)

    key_rings_u8 = (torch.randn(6, ring_len, kv_heads, dim, device=device) * 4.0).clamp(-448, 448).to(KV_DTYPE).view(torch.uint8).view(6, -1).contiguous()
    val_rings_u8 = (torch.randn(6, ring_len, kv_heads, dim, device=device) * 4.0).clamp(-448, 448).to(KV_DTYPE).view(torch.uint8).view(6, -1).contiguous()
    kc = torch.randn(tokens, kv_heads, dim, device=device, dtype=torch.bfloat16) * 20.0
    vn = torch.randn(tokens, kv_heads, dim, device=device, dtype=torch.bfloat16) * 20.0

    # Covers start=0, wrap-around start, short count=1, and inactive row with slot=-1.
    starts = torch.tensor([0, 1021, 2300, 1500], dtype=torch.int64, device=device)
    qstart = torch.tensor([0, 8, 16, 24, 24], dtype=torch.int32, device=device)
    state_rows = torch.tensor([5, 1, 3, -1], dtype=torch.int64, device=device)
    counts = torch.tensor([3, 8, 1, 0], dtype=torch.int32, device=device)

    hk_ref, hv_ref, ha_ref, hm_ref = hk.clone(), hv.clone(), ha.clone(), hm.clone()
    kr_ref, vr_ref = key_rings_u8.clone(), val_rings_u8.clone()

    num_kinds = 5 if is_local else 4
    n_blks = max(triton.cdiv(hidden, 128), retain_w if is_local else 1)
    opts = dict(
        TOKENS=tokens, KV_CH=kv_ch, H_CH=hidden,
        XKS=xk.stride(0), XVS=xv.stride(0), XAS=xa.stride(0), XMS=xm.stride(0),
        HKS0=hk.stride(0), HKS1=hk.stride(1),
        HVS0=hv.stride(0), HVS1=hv.stride(1),
        HAS0=ha.stride(0), HAS1=ha.stride(1),
        HMS0=hm.stride(0), HMS1=hm.stride(1),
        IS_LOCAL=is_local, RING_LEN=ring_len if is_local else 1,
        RING_ROW_STRIDE=key_rings_u8.stride(0) if is_local else 1,
        RETAIN_W=retain_w if is_local else 1,
        BLOCK=128, num_warps=4, enable_fp_fusion=False,
    )
    args = (
        pk, xk, hk, pv, xv, hv, pa, xa, ha, pm, xm, hm,
        key_rings_u8.view(KV_DTYPE), val_rings_u8.view(KV_DTYPE), kc, vn,
        starts, qstart, state_rows, counts,
    )
    compiled = prepare_triton(_fused_layer_commit_kernel, args, (seqs, num_kinds, n_blks), **opts).compiled
    launch_triton(_fused_layer_commit_kernel, compiled, args, (seqs, num_kinds, n_blks), **opts)

    meta = SimpleNamespace(starts=starts, query_start_loc=qstart, state_rows=state_rows, lengths=counts)
    w_kv = torch.zeros(kv_ch, 1, 4, device=device, dtype=torch.bfloat16)
    w_h = torch.zeros(hidden, 1, 4, device=device, dtype=torch.bfloat16)
    PreparedCausalConvolution(w_kv, hk_ref).commit(pk, xk, meta, counts=counts)
    PreparedCausalConvolution(w_kv, hv_ref).commit(pv, xv, meta, counts=counts)
    PreparedCausalConvolution(w_h, ha_ref).commit(pa, xa, meta, counts=counts)
    PreparedCausalConvolution(w_h, hm_ref).commit(pm, xm, meta, counts=counts)

    assert torch.equal(hk, hk_ref)
    assert torch.equal(hv, hv_ref)
    assert torch.equal(ha, ha_ref)
    assert torch.equal(hm, hm_ref)
    if is_local:
        ref_rows = torch.tensor([5, 1, 3, 0], dtype=torch.int32, device=device)
        assert torch.equal(key_rings_u8, _reference_retain(kr_ref, kc, ref_rows, starts.int(), counts, qstart))
        assert torch.equal(val_rings_u8, _reference_retain(vr_ref, vn, ref_rows, starts.int(), counts, qstart))
    else:
        assert torch.equal(key_rings_u8, kr_ref)
        assert torch.equal(val_rings_u8, vr_ref)


@torch.no_grad()
def test_softcap_mask_kernel_matches_reference():
    from hyperflare_recipes.recipes.inkling2.vocabulary import _softcap_mask_kernel

    device = torch.device("cuda:0")
    torch.manual_seed(97)
    tokens, width, valid_vocab = 8, 50304, 50257
    softcap = 30.0
    logits = torch.randn(tokens, width, device=device, dtype=torch.float32) * 15.0
    valid_cols = torch.arange(width, device=device) < valid_vocab
    out = torch.empty_like(logits)
    block = 1024
    opts = dict(WIDTH=width, SOFTCAP=softcap, BLOCK=block, num_warps=8, enable_fp_fusion=False)
    compiled = prepare_triton(_softcap_mask_kernel, (logits, valid_cols, out), (tokens, triton.cdiv(width, block), 1), **opts).compiled
    launch_triton(_softcap_mask_kernel, compiled, (logits, valid_cols, out), (tokens, triton.cdiv(width, block), 1), **opts)

    ref = torch.where(valid_cols, softcap * torch.tanh(logits / softcap), float("-inf"))
    torch.testing.assert_close(out[:, :valid_vocab], ref[:, :valid_vocab], rtol=1e-6, atol=1e-6)
    assert torch.isneginf(out[:, valid_vocab:]).all()
