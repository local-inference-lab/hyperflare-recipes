# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused multi-layer context K Qwen3RMSNorm, NeoX RoPE, FP8 saturation, and ring scatter tests."""

import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned GPU")


def _make_strided_pool_rings(num_layers, num_rows, window, kv_heads, head_dim, device, *, extra_row_bytes=83_712):
    """Allocate a single backing buffer with non-page-aligned row_bytes mirroring HybridStatePool."""
    ring_bytes = window * kv_heads * head_dim
    row_bytes = 2 * num_layers * ring_bytes + extra_row_bytes
    backing = torch.full((num_rows, row_bytes), 0xA5, dtype=torch.uint8, device=device)
    k_caches, v_caches = [], []
    for layer in range(num_layers):
        k_off = (2 * layer) * ring_bytes
        v_off = (2 * layer + 1) * ring_bytes
        k_caches.append(
            backing[:, k_off:k_off + ring_bytes]
            .view(torch.float8_e4m3fn)
            .as_strided((num_rows, window, kv_heads, head_dim), (row_bytes, kv_heads * head_dim, head_dim, 1))
        )
        v_caches.append(
            backing[:, v_off:v_off + ring_bytes]
            .view(torch.float8_e4m3fn)
            .as_strided((num_rows, window, kv_heads, head_dim), (row_bytes, kv_heads * head_dim, head_dim, 1))
        )
    return backing, k_caches, v_caches


@torch.no_grad()
def test_context_kv_scatter_exhaustive_bf16_to_fp8_matches_b12x_writer():
    """All 65,536 BF16 bit patterns convert to FP8 E4M3 identically to b12x paged_kv_write."""
    from b12x.attention import paged_kv_write

    from hyperflare_recipes.components.head_norm_rope import context_kv_qwen3_norm_rope_scatter

    device = torch.device("cuda:0")
    all_bf16 = torch.arange(65_536, dtype=torch.int32, device=device).to(torch.uint16).view(torch.bfloat16)
    tokens, kv_heads, head_dim, window = 64, 8, 128, 64
    v_in = all_bf16.view(tokens, kv_heads, head_dim).contiguous()
    k_in = torch.zeros_like(v_in)
    kv = torch.cat((k_in.flatten(1), v_in.flatten(1)), dim=-1).contiguous()
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    cos_sin = torch.zeros((tokens, head_dim), dtype=torch.bfloat16, device=device)
    kw = torch.ones((head_dim,), dtype=torch.bfloat16, device=device)

    ref_k = torch.zeros((1, window, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
    ref_v = torch.zeros_like(ref_k)
    plan = paged_kv_write.plan(
        paged_kv_write.Caps(
            device=device, num_kv_heads=kv_heads, head_dim_k=head_dim, head_dim_v=head_dim,
            page_size=window, kv_dtype=torch.float8_e4m3fn,
        )
    )
    unit = torch.ones((1,), dtype=torch.float32, device=device)
    paged_kv_write.run(plan, key=k_in, value=v_in, k_cache=ref_k, v_cache=ref_v,
                       slot_mapping=slots, k_scale=unit, v_scale=unit)

    cand_k = torch.zeros_like(ref_k)
    cand_v = torch.zeros_like(ref_v)
    context_kv_qwen3_norm_rope_scatter(
        kv, (kw,), cos_sin, slots, (cand_k,), (cand_v,),
        kv_heads=kv_heads, head_dim=head_dim, window=window, eps=1e-6,
    )
    assert torch.equal(cand_v.view(torch.uint8), ref_v.view(torch.uint8))


@pytest.mark.parametrize(
    "num_layers,kv_heads,head_dim,tokens,window",
    [
        (5, 8, 128, 8, 64),
        (5, 8, 128, 64, 2048),
        (5, 8, 128, 2048, 2048),
        (5, 4, 128, 32, 128),
        (5, 2, 128, 32, 128),
        (1, 1, 64, 16, 32),
        (2, 2, 96, 24, 64),
        (8, 2, 128, 16, 64),
        (2, 2, 256, 16, 64),
    ],
)
@pytest.mark.parametrize("three_axis", [False, True])
@torch.no_grad()
def test_context_kv_scatter_parity_poisoned_strided_rings_and_mrope(
    num_layers, kv_heads, head_dim, tokens, window, three_axis
):
    """Multi-layer fused scatter matches Qwen3RMSNorm + _rotary + FP8 writer and never mutates negative/OOB slots."""
    from b12x.attention import paged_kv_write

    from hyperflare_recipes.components.dflash2 import _norm, _rotary
    from hyperflare_recipes.components.head_norm_rope import (
        can_context_kv_qwen3_norm_rope_scatter,
        context_kv_qwen3_norm_rope_scatter,
        rotary_cos_sin,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(6100 + num_layers * 37 + kv_heads * 11 + head_dim + tokens + int(three_axis))
    eps = 1e-6
    num_rows = 3
    extra_pad = 1_040  # Non-page-aligned row_bytes padding to exercise strided state rows.

    cand_backing, cand_ks, cand_vs = _make_strided_pool_rings(
        num_layers, num_rows, window, kv_heads, head_dim, device, extra_row_bytes=extra_pad,
    )
    ref_backing, ref_ks, ref_vs = _make_strided_pool_rings(
        num_layers, num_rows, window, kv_heads, head_dim, device, extra_row_bytes=extra_pad,
    )

    layer_cols = 2 * kv_heads * head_dim
    total_cols = num_layers * layer_cols
    parent = (torch.randn((tokens, total_cols + 32), device=device) * 2.0).bfloat16()
    kv = parent[:, 16:16 + total_cols]
    k_weights = tuple(
        (torch.randn((head_dim,), device=device) * 1.6 + (0.3 if i % 2 == 0 else -0.4)).bfloat16().contiguous()
        for i in range(num_layers)
    )
    inverse = 1.0 / 10_000_000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)

    base_pos = torch.randint(-4, 262_144, (tokens,), dtype=torch.int64, device=device)
    base_pos[0] = -1
    if tokens > 1:
        base_pos[1] = 0
    if tokens > 2:
        base_pos[-1] = 262_143
    positions = torch.stack((base_pos, base_pos + 13, base_pos + 41), dim=1) if three_axis else base_pos

    # Mix valid slots across state rows 0..2, negative slots (-1, -17), and out-of-range slots (>= num_rows * window).
    slot_cap = num_rows * window
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    state_assign = torch.where(slots % 3 == 0, 0, torch.where(slots % 3 == 1, 1, 2))
    slots = state_assign * window + (slots % window)
    slots[0] = -1
    if tokens > 3:
        slots[2] = -17
        slots[3] = slot_cap
    if tokens > 5:
        slots[5] = slot_cap + 99

    cos_sin = rotary_cos_sin(positions, inverse, torch.bfloat16)
    assert can_context_kv_qwen3_norm_rope_scatter(
        kv, k_weights, cos_sin, slots, cand_ks, cand_vs,
        kv_heads=kv_heads, head_dim=head_dim, window=window, eps=eps,
    )
    context_kv_qwen3_norm_rope_scatter(
        kv, k_weights, cos_sin, slots, cand_ks, cand_vs,
        kv_heads=kv_heads, head_dim=head_dim, window=window, eps=eps,
    )

    # Reference path: Qwen3RMSNorm + _rotary + b12x paged_kv_write (when head_dim % 16 == 0) or FP8 clamp/cast.
    width = kv_heads * head_dim
    chunks = kv.view(tokens, num_layers, layer_cols)
    use_b12x = head_dim % 16 == 0
    plan = (
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device, num_kv_heads=kv_heads, head_dim_k=head_dim, head_dim_v=head_dim,
                page_size=window, kv_dtype=torch.float8_e4m3fn,
            )
        )
        if use_b12x else None
    )
    unit = torch.ones((1,), dtype=torch.float32, device=device)
    valid_mask = (slots >= 0) & (slots < slot_cap)
    valid_slots = slots[valid_mask]
    valid_rows = valid_slots // window
    valid_offs = valid_slots % window

    for layer in range(num_layers):
        norm = _norm(k_weights[layer], eps)
        ref_k_bf16 = _rotary(norm(chunks[:, layer, :width].reshape(tokens, kv_heads, head_dim)), positions, inverse)
        ref_v_bf16 = chunks[:, layer, width:].reshape(tokens, kv_heads, head_dim).contiguous()
        if use_b12x:
            paged_kv_write.run(
                plan, key=ref_k_bf16, value=ref_v_bf16,
                k_cache=ref_ks[layer], v_cache=ref_vs[layer],
                slot_mapping=slots, k_scale=unit, v_scale=unit,
            )
        else:
            ref_ks[layer][valid_rows, valid_offs] = ref_k_bf16[valid_mask].float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            ref_vs[layer][valid_rows, valid_offs] = ref_v_bf16[valid_mask].float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

        # V must be 100% bit-exact across the entire ring (both written and poisoned untouched slots).
        assert torch.equal(cand_vs[layer].view(torch.uint8), ref_vs[layer].view(torch.uint8))

        # Untouched K slots must remain bit-for-bit identical (0xA5 sentinel).
        touched = torch.zeros((num_rows, window), dtype=torch.bool, device=device)
        touched[valid_rows, valid_offs] = True
        assert torch.equal(cand_ks[layer][~touched].view(torch.uint8), ref_ks[layer][~touched].view(torch.uint8))
        assert bool((cand_ks[layer][~touched].view(torch.uint8) == 0xA5).all())

        # Written K FP8 bytes match within 1 BF16 pre-rotation ULP (which maps to >= 99.8% exact FP8 bytes).
        ck = cand_ks[layer][valid_rows, valid_offs]
        rk = ref_ks[layer][valid_rows, valid_offs]
        exact_rate = float((ck.view(torch.uint8) == rk.view(torch.uint8)).float().mean().item())
        assert exact_rate >= 0.998, f"layer {layer} exact FP8 byte rate {exact_rate:.6f}"
        torch.testing.assert_close(ck.float(), rk.float(), atol=0.25, rtol=0.15)

    # Non-ring row padding bytes inside the shared backing buffer must remain untouched (0xA5).
    ring_bytes = window * kv_heads * head_dim
    pad_start = 2 * num_layers * ring_bytes
    assert bool((cand_backing[:, pad_start:] == 0xA5).all())


@torch.no_grad()
def test_context_kv_scatter_zero_spills_and_mutated_tensors():
    """All target specializations compile with zero register spills and report exact active ring mutations."""
    from torch._higher_order_ops.triton_kernel_wrap import get_mutated_tensors, kernel_side_table

    from hyperflare_recipes.components.head_norm_rope import (
        _context_kv_qwen3_norm_rope_scatter,
        _context_kv_scatter_config,
        _pad_layer_args,
    )

    device = torch.device("cuda:0")
    kernel_idx = kernel_side_table.add_kernel(_context_kv_qwen3_norm_rope_scatter)
    configs = [
        (1, 8, 128, 64),
        (5, 8, 128, 8),
        (5, 8, 128, 32),
        (5, 8, 128, 64),
        (5, 8, 128, 2048),
        (5, 4, 128, 64),
        (5, 2, 128, 64),
        (1, 1, 64, 16),
        (2, 2, 96, 16),
        (8, 2, 128, 16),
        (2, 2, 256, 16),
    ]
    for num_layers, kv_heads, head_dim, tokens in configs:
        window = 2048 if tokens == 2048 else 64
        hb, h_per, nw = _context_kv_scatter_config(kv_heads, head_dim)
        kv = torch.empty((tokens, num_layers * 2 * kv_heads * head_dim), dtype=torch.bfloat16, device=device)
        cs = torch.empty((tokens, head_dim), dtype=torch.bfloat16, device=device)
        slots = torch.zeros((tokens,), dtype=torch.int64, device=device)
        kws = [torch.ones((head_dim,), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
        kcs = [torch.empty((2, window, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device) for _ in range(num_layers)]
        vcs = [torch.empty_like(kcs[0]) for _ in range(num_layers)]
        args = (
            kv, cs, slots,
            *_pad_layer_args(kws), *_pad_layer_args(kcs), *_pad_layer_args(vcs),
            kv.stride(0), cs.stride(0),
            kcs[0].stride(0), kcs[0].stride(1), kcs[0].stride(2),
            2 * window, window, num_layers, kv_heads, head_dim, head_dim // 2, hb, 1e-6, h_per,
        )
        grid = (tokens, num_layers * (kv_heads // h_per))
        compiled = _context_kv_qwen3_norm_rope_scatter[grid](*args, num_warps=nw, enable_fp_fusion=False)
        assert compiled.n_spills == 0, f"spills={compiled.n_spills} for {(num_layers, kv_heads, head_dim, tokens)}"

        if (num_layers, kv_heads, head_dim, tokens) in ((1, 8, 128, 64), (5, 8, 128, 64), (8, 2, 128, 16)):
            tensors = {
                name: val for name, val in zip(_context_kv_qwen3_norm_rope_scatter.arg_names, args, strict=True)
                if isinstance(val, torch.Tensor)
            }
            constants = {
                name: val for name, val in zip(_context_kv_qwen3_norm_rope_scatter.arg_names, args, strict=True)
                if not isinstance(val, torch.Tensor)
            }
            mutated = set(get_mutated_tensors(
                kernel_idx,
                kernel_side_table.add_constant_args(constants),
                tensors,
                {},
            ))
            expected_mutated = {f"KC{i}" for i in range(num_layers)} | {f"VC{i}" for i in range(num_layers)}
            assert mutated == expected_mutated


@torch.no_grad()
def test_context_kv_scatter_validation_guards():
    """can_context_kv_qwen3_norm_rope_scatter rejects unsupported layer counts, dtypes, and mismatched strides."""
    from hyperflare_recipes.components.head_norm_rope import (
        can_context_kv_qwen3_norm_rope_scatter,
        context_kv_qwen3_norm_rope_scatter,
    )

    device = torch.device("cuda:0")
    tokens, kv_h, d, win = 8, 2, 64, 16
    kv = torch.randn((tokens, 2 * kv_h * d), dtype=torch.bfloat16, device=device)
    cs = torch.ones((tokens, d), dtype=torch.bfloat16, device=device)
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    kw = torch.ones((d,), dtype=torch.bfloat16, device=device)
    kc = torch.zeros((2, win, kv_h, d), dtype=torch.float8_e4m3fn, device=device)
    vc = torch.zeros_like(kc)

    assert can_context_kv_qwen3_norm_rope_scatter(
        kv, (kw,), cs, slots, (kc,), (vc,), kv_heads=kv_h, head_dim=d, window=win, eps=1e-6,
    )
    assert not can_context_kv_qwen3_norm_rope_scatter(
        kv, (), cs, slots, (), (), kv_heads=kv_h, head_dim=d, window=win,
    )
    kv9 = torch.randn((tokens, 9 * 2 * kv_h * d), dtype=torch.bfloat16, device=device)
    assert not can_context_kv_qwen3_norm_rope_scatter(
        kv9, (kw,) * 9, cs, slots, (kc,) * 9, (vc,) * 9, kv_heads=kv_h, head_dim=d, window=win,
    )
    assert not can_context_kv_qwen3_norm_rope_scatter(
        kv.cpu(), (kw.cpu(),), cs.cpu(), slots.cpu(), (kc.cpu(),), (vc.cpu(),),
        kv_heads=kv_h, head_dim=d, window=win,
    )
    assert not can_context_kv_qwen3_norm_rope_scatter(
        kv, (kw,), cs, slots, (kc.bfloat16(),), (vc.bfloat16(),), kv_heads=kv_h, head_dim=d, window=win,
    )
    assert not can_context_kv_qwen3_norm_rope_scatter(
        kv, (kw,), cs, slots, (kc,), (vc,), kv_heads=kv_h, head_dim=d, value_dim=d // 2, window=win,
    )
    assert not can_context_kv_qwen3_norm_rope_scatter(
        kv, (kw,), cs, slots, (kc,), (vc,), kv_heads=kv_h, head_dim=d, window=win, eps=True,
    )
    assert not can_context_kv_qwen3_norm_rope_scatter(
        kv, (kw,), cs, slots, (kc,), (vc,), kv_heads=kv_h, head_dim=d, window=win, eps=-1e-6,
    )
    assert not can_context_kv_qwen3_norm_rope_scatter(
        kv, (kw,), cs, slots, (kc,), (vc,), kv_heads=kv_h, head_dim=d, window=win, eps=float("nan"),
    )
    # Mismatched outer strides between k_cache and v_cache must be rejected.
    parent = torch.zeros((2, win * kv_h * d + 128), dtype=torch.uint8, device=device)
    strided_vc = parent[:, :win * kv_h * d].view(torch.float8_e4m3fn).as_strided(
        (2, win, kv_h, d), (win * kv_h * d + 128, kv_h * d, d, 1),
    )
    assert not can_context_kv_qwen3_norm_rope_scatter(
        kv, (kw,), cs, slots, (kc,), (strided_vc,), kv_heads=kv_h, head_dim=d, window=win,
    )
    with pytest.raises(ValueError):
        context_kv_qwen3_norm_rope_scatter(
            kv, (kw,), cs, slots, (kc.bfloat16(),), (vc.bfloat16(),),
            kv_heads=kv_h, head_dim=d, window=win, eps=1e-6,
        )


@pytest.mark.parametrize("compact_prefill", [False, True])
@torch.no_grad()
def test_prepared_context_fused_cuda_graph_parity_and_fallback(compact_prefill):
    """PreparedContext uses fused hidden_norm + multi-layer scatter under CUDA graph replay with 0 alloc."""
    import torch.nn.functional as F
    from b12x.preparation import PreparationSession
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena

    from hyperflare_recipes.components.dflash2 import PreparedContext, _norm, _rotary
    from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.dflash import CaptureMetadata

    torch.cuda.set_device(0)
    torch.manual_seed(7741 + int(compact_prefill))
    device = torch.device("cuda:0")
    num_layers, window, hidden, kv_heads, head_dim = 5, 32, 256, 4, 64
    eps = 1e-6
    geometry = DraftAttentionGeometry(8, kv_heads, head_dim, head_dim, head_dim, 10_000_000.0, window)
    draft_cfg = SimpleNamespace(
        layers=num_layers, block_size=8, attention=geometry,
        text=dict(hidden_size=hidden, rms_norm_eps=eps),
    )
    hidden_norm_w = (torch.randn((hidden,), device=device) * 1.4 + 0.5).bfloat16().contiguous()
    layer_ws = tuple(
        SimpleNamespace(key_norm=(torch.randn((head_dim,), device=device) * 1.5 - 0.2).bfloat16().contiguous())
        for _ in range(num_layers)
    )
    proj_w = (torch.randn((hidden, hidden), device=device) * 0.05).bfloat16().contiguous()
    kv_w = (torch.randn((num_layers * 2 * kv_heads * head_dim, hidden), device=device) * 0.05).bfloat16().contiguous()
    weights = SimpleNamespace(
        shard=TensorParallelShard(0, 1),
        config=SimpleNamespace(draft=draft_cfg),
        draft=SimpleNamespace(projection=proj_w, hidden_norm=hidden_norm_w, context_kv=kv_w, layers=layer_ws),
    )

    num_rows = 4
    backing, k_caches, v_caches = _make_strided_pool_rings(
        num_layers, num_rows, window, kv_heads, head_dim, device, extra_row_bytes=2_064,
    )
    rings = {
        **{f"draft{i}.key": k_caches[i] for i in range(num_layers)},
        **{f"draft{i}.value": v_caches[i] for i in range(num_layers)},
    }
    pool = SimpleNamespace(reserved_region=rings.__getitem__)

    if compact_prefill:
        prompt_len = window + 12
        aux = (torch.randn((window, hidden), device=device) * 0.25).bfloat16()
        positions = torch.arange(prompt_len, dtype=torch.int64, device=device)
        mrope = torch.stack((positions + 260_000, positions + 10, positions + 20), dim=1)
        metadata = CaptureMetadata(
            positions=positions,
            starts=torch.tensor([0], dtype=torch.int64, device=device),
            lengths=torch.tensor([prompt_len], dtype=torch.int32, device=device),
            requests=torch.zeros(prompt_len, dtype=torch.int64, device=device),
            state_rows=torch.tensor([2], dtype=torch.int64, device=device),
            query_start_loc=torch.tensor([0, prompt_len], dtype=torch.int32, device=device),
            rotary_positions=mrope,
        )
        counts = torch.tensor([prompt_len], dtype=torch.int32, device=device)
    else:
        tokens = 16
        aux = (torch.randn((tokens, hidden), device=device) * 0.25).bfloat16()
        positions = torch.cat((
            torch.arange(2045, 2053, dtype=torch.int64, device=device),
            torch.full((8,), -1, dtype=torch.int64, device=device),
        ))
        mrope = torch.stack((positions + 260_000, positions + 3, positions + 9), dim=1)
        mrope[8:] = -1
        metadata = CaptureMetadata(
            positions=positions,
            starts=torch.tensor([2045, 0], dtype=torch.int64, device=device),
            lengths=torch.tensor([8, 0], dtype=torch.int32, device=device),
            requests=torch.tensor([0] * 8 + [1] * 8, dtype=torch.int64, device=device),
            state_rows=torch.tensor([1, 3], dtype=torch.int64, device=device),
            query_start_loc=torch.tensor([0, 8, 16], dtype=torch.int32, device=device),
            rotary_positions=mrope,
        )
        counts = torch.tensor([5, 0], dtype=torch.int32, device=device)

    with PreparationSession(device=device, autotune=False) as session:
        arena = ScratchArena(device)
        ctx = PreparedContext(
            weights, aux, metadata, pool,
            session=session, name="ctx", workspace=arena, runtime=None, coordinator=None,
            compact_prefill=compact_prefill,
        )
        arena.finalize()

        compiled = compile_forward(lambda: ctx(aux, counts, metadata))
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()

        backing.fill_(0xA5)
        before_alloc = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before_alloc
        first_snapshot = backing.clone()

        backing.fill_(0xA5)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(backing, first_snapshot)
        graph.reset()

        # Verify monkeypatched non-Qwen3RMSNorm cleanly falls back to per-layer PreparedPagedKVWriter.
        orig_norm0, writer0 = ctx.layers[0]
        ctx.layers[0] = (lambda x: orig_norm0(x), writer0)
        try:
            backing.fill_(0xA5)
            ctx(aux, counts, metadata)
            torch.cuda.synchronize()
            fb_snapshot = backing.clone()
        finally:
            ctx.layers[0] = (orig_norm0, writer0)
        # Fallback and fused paths must touch identical slots and preserve 0xA5 everywhere else.
        assert torch.equal(first_snapshot == 0xA5, fb_snapshot == 0xA5)

        # Compare fused CUDA graph output against exact PyTorch + FP8 reference.
        proj_ref = _norm(hidden_norm_w, eps)(F.linear(aux, proj_w))
        kv_ref = F.linear(proj_ref, kv_w).view(aux.shape[0], num_layers, 2 * kv_heads * head_dim)
        inverse = ctx.inverse
        if compact_prefill:
            kept = min(int(counts[0].item()), window)
            idx = torch.arange(prompt_len - kept, prompt_len, dtype=torch.int64, device=device)
            ref_rope = mrope[idx, 0]
            ref_row = 2
            ref_offs = (positions[idx] % window)
            src_rows = torch.arange(kept, dtype=torch.int64, device=device)
        else:
            kept = 5
            ref_rope = mrope[:kept, 0]
            ref_row = 1
            ref_offs = (positions[:kept] % window)
            src_rows = torch.arange(kept, dtype=torch.int64, device=device)

        # Untouched state rows must remain 0xA5 bit-for-bit.
        for row_idx in range(num_rows):
            if row_idx != ref_row:
                assert bool((first_snapshot[row_idx] == 0xA5).all())

        ring_bytes = window * kv_heads * head_dim
        width = kv_heads * head_dim
        for layer in range(num_layers):
            k_view = first_snapshot[:, (2 * layer) * ring_bytes:(2 * layer + 1) * ring_bytes].view(
                torch.float8_e4m3fn
            ).as_strided((num_rows, window, kv_heads, head_dim), k_caches[layer].stride())
            v_view = first_snapshot[:, (2 * layer + 1) * ring_bytes:(2 * layer + 2) * ring_bytes].view(
                torch.float8_e4m3fn
            ).as_strided((num_rows, window, kv_heads, head_dim), v_caches[layer].stride())
            exp_k = _rotary(
                _norm(layer_ws[layer].key_norm, eps)(kv_ref[src_rows, layer, :width].reshape(kept, kv_heads, head_dim)),
                ref_rope, inverse,
            ).float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            exp_v = kv_ref[src_rows, layer, width:].reshape(kept, kv_heads, head_dim).float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            torch.testing.assert_close(k_view[ref_row, ref_offs].float(), exp_k.float(), atol=0.1, rtol=0.1)
            torch.testing.assert_close(v_view[ref_row, ref_offs].float(), exp_v.float(), atol=0.1, rtol=0.1)


class _ContextAOTRunner:
    def __init__(self, context, auxiliary, counts, metadata):
        self.context = context
        self.auxiliary = auxiliary
        self.counts = counts
        self.metadata = metadata

    def __call__(self):
        self.context(self.auxiliary, self.counts, self.metadata)


def _run_context_aot(runner):
    runner()


@torch.no_grad()
def test_prepared_context_fused_tp_aot_guards_match_across_ranks():
    """Fused PreparedContext compiled via aot_compile shares guards cleanly across distinct TP ranks."""
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena
    from torch._dynamo.aot_compile_types import GraphModuleSerializableCallable

    from hyperflare_recipes.components.dflash2 import PreparedContext
    from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.dflash import CaptureMetadata

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    num_layers, window, hidden, total_kv_heads, head_dim, tokens = 5, 64, 128, 8, 64, 16
    geometry = DraftAttentionGeometry(16, total_kv_heads, head_dim, head_dim, head_dim, 10_000_000.0, window)
    draft_cfg = SimpleNamespace(
        layers=num_layers, block_size=8, attention=geometry,
        text=dict(hidden_size=hidden, rms_norm_eps=1e-6),
    )

    def build_rank(rank):
        torch.manual_seed(9500 + rank)
        local_kv = total_kv_heads // 2
        local_geom = DraftAttentionGeometry(8, local_kv, head_dim, head_dim, head_dim, 10_000_000.0, window)
        local_cfg = SimpleNamespace(
            layers=num_layers, block_size=8, attention=local_geom,
            text=dict(hidden_size=hidden, rms_norm_eps=1e-6),
        )
        shard = TensorParallelShard(0, 1)
        weights = SimpleNamespace(
            shard=shard,
            config=SimpleNamespace(draft=local_cfg),
            draft=SimpleNamespace(
                projection=(torch.randn((hidden, hidden), device=device) * 0.05).bfloat16().contiguous(),
                hidden_norm=torch.ones((hidden,), dtype=torch.bfloat16, device=device),
                context_kv=(torch.randn((num_layers * 2 * local_kv * head_dim, hidden), device=device) * 0.05).bfloat16().contiguous(),
                layers=tuple(
                    SimpleNamespace(key_norm=torch.ones((head_dim,), dtype=torch.bfloat16, device=device))
                    for _ in range(num_layers)
                ),
            ),
        )
        _, k_caches, v_caches = _make_strided_pool_rings(
            num_layers, 3, window, local_kv, head_dim, device, extra_row_bytes=512,
        )
        rings = {
            **{f"draft{i}.key": k_caches[i] for i in range(num_layers)},
            **{f"draft{i}.value": v_caches[i] for i in range(num_layers)},
        }
        pool = SimpleNamespace(reserved_region=rings.__getitem__)
        aux = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
        positions = torch.arange(tokens, dtype=torch.int64, device=device)
        metadata = CaptureMetadata(
            positions=positions,
            starts=torch.tensor([0, 8], dtype=torch.int64, device=device),
            lengths=torch.tensor([8, 8], dtype=torch.int32, device=device),
            requests=torch.tensor([0] * 8 + [1] * 8, dtype=torch.int64, device=device),
            state_rows=torch.tensor([1, 2], dtype=torch.int64, device=device),
            query_start_loc=torch.tensor([0, 8, 16], dtype=torch.int32, device=device),
            rotary_positions=torch.stack((positions, positions, positions), dim=1),
        )
        counts = torch.tensor([8, 8], dtype=torch.int32, device=device)
        with PreparationSession(device=device, autotune=False) as session:
            arena = ScratchArena(device)
            ctx = PreparedContext(
                weights, aux, metadata, pool,
                session=session, name=f"ctx_r{rank}", workspace=arena, runtime=None, coordinator=None,
            )
            ctx.project = _IdentityHiddenProj(hidden)
            ctx.gather = _IdentityPass()
            ctx.project_kv = _LinearKVProj(weights.draft.context_kv)
            arena.finalize()
        return _ContextAOTRunner(ctx, aux, counts, metadata)

    r0, r1 = build_rank(0), build_rank(1)
    aot = torch.compile(
        _run_context_aot,
        backend=lambda graph, inputs: GraphModuleSerializableCallable(graph),
        fullgraph=True,
        dynamic=False,
    ).aot_compile(((r0,), {}))
    assert aot.guard_check(r0)
    assert aot.guard_check(r1)


class _IdentityHiddenProj:
    def __init__(self, hidden):
        self.hidden = hidden

    def __call__(self, x):
        return x


class _IdentityPass:
    def __call__(self, x):
        return x


class _LinearKVProj:
    def __init__(self, weight):
        self.weight = weight

    def __call__(self, x):
        return torch.nn.functional.linear(x, self.weight)
