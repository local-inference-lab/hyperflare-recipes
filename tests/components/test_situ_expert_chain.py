# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""The SiTU expert chain selects, prepares, and reduces on the drawn grid.

The shipped expert path executes one launch per bookkeeping step, one per
activation quantizer, one per projection, and an eager ``where``/``sum`` chain
over the per-route rows. These tests pin the launch plan of the one-launch
preparation, fused epilogue, route selection, and column-checked route
reduction, and compare every buffer those launches write against the b12x
sequence and the recipe arithmetic they replace.
"""

import math
import os

import pytest
import torch

DEVICE = "cuda"
needs_cuda = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                                reason="requires an explicitly assigned CUDA device")

SHIPPED_STEPS = ("clear", "pack", "tasks", "quantize_first", "gemm_first", "activate",
                 "quantize_second", "gemm_second", "reduce_routes")
FUSED_STEPS = ("prepare_experts", "gemm_first", "activate_quantize", "gemm_second",
               "reduce_routes")
ROUTED_STEPS = ("route_prepare_experts", "gemm_first", "activate_quantize", "gemm_second",
                "reduce_routes")


def test_the_fused_plan_removes_four_launches_per_layer_visit():
    from hyperflare_recipes.components.moe_glue import expert_step_names

    fused = expert_step_names(fused=True, fuse_activate=True)
    shipped = expert_step_names(fused=False, fuse_activate=False)
    assert fused == FUSED_STEPS
    assert shipped == SHIPPED_STEPS
    assert len(shipped) - len(fused) == 4


def test_the_fused_router_moves_the_selection_into_the_preparation_launch():
    """The visit keeps its five expert launches and loses the router's own launch."""
    from hyperflare_recipes.components.moe_glue import expert_step_names

    routed = expert_step_names(fused=True, fuse_activate=True, fuse_router=True)
    fused = expert_step_names(fused=True, fuse_activate=True)
    assert routed == ROUTED_STEPS
    assert len(routed) == len(fused) == 5
    assert routed[0] == "route_prepare_experts" and fused[0] == "prepare_experts"


def test_each_epilogue_choice_has_one_plan():
    from hyperflare_recipes.components.moe_glue import expert_step_names

    assert expert_step_names(fused=True, fuse_activate=False) == (
        "prepare_experts", "gemm_first", "activate", "quantize_second", "gemm_second",
        "reduce_routes")
    assert expert_step_names(fused=False, fuse_activate=True) == (
        "clear", "pack", "tasks", "quantize_first", "gemm_first", "activate_quantize",
        "gemm_second", "reduce_routes")


@pytest.mark.parametrize("rows,experts,expected", [
    (1, 256, True),      # one decode token, one expert per id
    (8, 256, True),      # widest prepared decode graph
    (64, 256, True),
    (4096, 256, False),
    (8192, 256, False),  # prefill keeps b12x's atomic pack
    (0, 256, False),
    (8, 0, False),
])
def test_glue_supported_covers_exactly_the_prepared_row_budget(rows, experts, expected):
    from hyperflare_recipes.components.moe_glue import GLUE_ROW_BUDGET, glue_supported

    assert glue_supported(rows, experts) is expected
    assert glue_supported(rows, experts) is (rows > 0 and experts > 0
                                             and rows * experts <= GLUE_ROW_BUDGET)


@pytest.mark.parametrize("tokens,expected", [(1, True), (2, False), (8, False), (0, False)])
def test_route_fusion_covers_exactly_the_single_row_visit(tokens, expected):
    from hyperflare_recipes.components.moe_glue import ROUTE_FUSION_ROWS, route_fusion_supported

    assert route_fusion_supported(tokens) is expected
    assert ROUTE_FUSION_ROWS == 1


@pytest.mark.parametrize("hidden,chunk,subs", [
    (2304, 128, 18),
    (1152, 128, 9),
    (128, 128, 1),
    (32, 32, 1),
])
def test_the_fc1_quantizer_chunk_covers_whole_blocks(hidden, chunk, subs):
    from hyperflare_recipes.components.moe_glue import prepare_chunks

    assert prepare_chunks(hidden) == (chunk, subs)
    assert chunk % 32 == 0


@pytest.mark.parametrize("hidden,block,grid", [(2304, 256, 9), (1152, 256, 5), (256, 256, 1),
                                              (128, 128, 1)])
def test_the_route_reduction_covers_its_column_grid(hidden, block, grid):
    from hyperflare_recipes.components.moe_glue import reduce_blocks

    assert reduce_blocks(hidden) == (block, grid)


@pytest.mark.parametrize("width", [0, -8])
def test_the_grid_helpers_reject_empty_widths(width):
    from hyperflare_recipes.components.moe_glue import prepare_chunks, reduce_blocks

    with pytest.raises(ValueError):
        prepare_chunks(width)
    with pytest.raises(ValueError):
        reduce_blocks(width)


@pytest.mark.parametrize("tokens,top_k,experts,expected", [
    (1, 8, 128, 8),      # the served decode geometry: one task per routed row
    (1, 8, 8, 8),
    (4, 8, 8, 10),       # 32 routed rows: one expert slot plus two row tiles
    (32, 8, 128, 144),   # 256 routed rows: one expert slot plus sixteen row tiles
])
def test_the_expert_grid_is_the_task_table_bound(tokens, top_k, experts, expected):
    from hyperflare_recipes.components.situ_experts import task_grid

    rows, bm = tokens * top_k, 16
    loose = math.ceil(rows / bm) + experts
    tight = min(loose, rows, experts * math.ceil(rows / bm))
    assert task_grid(rows, bm, experts) == tight == expected


@pytest.mark.parametrize("routing", ["distinct", "single", "padding", "random"])
def test_the_task_table_bound_covers_every_routing(routing):
    """No routing produces more task-table entries than the grid dispatches."""
    from hyperflare_recipes.components.situ_experts import task_grid

    experts, tokens, top_k, bm = 8, 2, 8, 16
    rows = tokens * top_k
    if routing == "distinct":
        ids = [[0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0]]
    elif routing == "single":
        ids = [[3] * top_k] * tokens
    elif routing == "padding":
        ids = [[0, 1, -1, -1, -1, -1, -1, -1], [-1] * top_k]
    else:
        generator = torch.Generator().manual_seed(7)
        ids = torch.randint(0, experts, (tokens, top_k), generator=generator).tolist()
    counts = [0] * experts
    for row in ids:
        for expert in row:
            if expert >= 0:
                counts[expert] += 1
    produced = sum(math.ceil(count / bm) for count in counts)
    assert produced <= task_grid(rows, bm, experts)


def _experts(experts=8, hidden=256, intermediate=128):
    from hyperflare_recipes.recipes.inkling2.mini_experts import MiniExperts

    generator = torch.Generator(device=DEVICE).manual_seed(11)
    def random(shape, dtype):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device=DEVICE, generator=generator).to(dtype)
    two = (experts, 2,)
    return MiniExperts(
        w13=random((experts, 2 * intermediate, hidden // 2), torch.uint8),
        s13=torch.ones((experts, 2 * intermediate, hidden // 16), device=DEVICE).to(torch.float8_e4m3fn),
        g13=torch.ones(two, device=DEVICE),
        w2=random((experts, hidden, intermediate // 2), torch.uint8),
        s2=torch.ones((experts, hidden, intermediate // 16), device=DEVICE).to(torch.float8_e4m3fn),
        g2=torch.ones(two, device=DEVICE),
        nvfp4=True)


def _mxfp8_experts(experts=8, hidden=256, intermediate=128):
    """An MXFP8 expert container with the block scales of `_quantize`'s FP8 path."""
    from hyperflare_recipes.recipes.inkling2.mini_experts import MiniExperts

    generator = torch.Generator(device=DEVICE).manual_seed(19)
    def values(shape):
        return torch.randn(shape, device=DEVICE, generator=generator).to(torch.float8_e4m3fn)
    two = (experts, 2,)
    return MiniExperts(
        w13=values((experts, 2 * intermediate, hidden)),
        s13=torch.ones((experts, 2 * intermediate, hidden // 32), dtype=torch.uint8, device=DEVICE),
        g13=torch.ones(two, device=DEVICE),
        w2=values((experts, hidden, intermediate)),
        s2=torch.ones((experts, hidden, intermediate // 32), dtype=torch.uint8, device=DEVICE),
        g2=torch.ones(two, device=DEVICE),
        nvfp4=False)


@needs_cuda
@pytest.mark.parametrize("precision", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens,top_k", [(1, 8), (2, 4), (8, 8)])
@torch.no_grad()
def test_the_fused_plan_reproduces_the_shipped_expert_output_bitwise(precision, tokens, top_k):
    """Both checkpoint precisions return the unfused plan's output on every plan."""
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

    container = _experts() if precision == "nvfp4" else _mxfp8_experts()
    generator = torch.Generator(device=DEVICE).manual_seed(5)
    ids = torch.randint(0, container.w13.shape[0], (tokens, top_k), dtype=torch.int32,
                        device=DEVICE, generator=generator)
    ids[-1, -1] = -1  # the padding slot every prepared graph carries
    routes = torch.rand((tokens, top_k), device=DEVICE, generator=generator) * 0.5
    source = torch.randn((tokens, 256), dtype=torch.bfloat16, device=DEVICE, generator=generator)
    shipped = PreparedSiTUExperts(container, tokens=tokens, top_k=top_k, fuse_glue=False,
                                  fuse_activate=False)
    fused = PreparedSiTUExperts(container, tokens=tokens, top_k=top_k)
    expected = shipped(source, ids, routes)
    actual = fused(source, ids, routes)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert fused.launches == list(FUSED_STEPS)
    assert shipped.launches == list(SHIPPED_STEPS)


@needs_cuda
@torch.no_grad()
def test_the_tight_task_grid_produces_the_loose_grid_output():
    """A grid of the task-table bound computes the expert rows of one slot per expert."""
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

    weights = _experts(experts=8)
    tokens, top_k = 2, 8
    generator = torch.Generator(device=DEVICE).manual_seed(7)
    ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, -1]],
                       dtype=torch.int32, device=DEVICE)
    routes = torch.rand((tokens, top_k), device=DEVICE, generator=generator) * 0.5
    source = torch.randn((tokens, 256), dtype=torch.bfloat16, device=DEVICE, generator=generator)
    tight = PreparedSiTUExperts(weights, tokens=tokens, top_k=top_k)
    expected = tight(source, ids, routes)
    assert tight.launches == list(FUSED_STEPS)

    loose = PreparedSiTUExperts(weights, tokens=tokens, top_k=top_k)
    loose.tasks = math.ceil(loose.rows / loose.bm) + loose.experts
    loose.programs.clear()
    loose._declare()
    actual = loose(source, ids, routes)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@needs_cuda
@pytest.mark.parametrize("fp4", [True, False])
@torch.no_grad()
def test_the_prepared_buffers_match_the_b12x_preparation(fp4):
    """The one-launch preparation writes the buffers of the b12x sequence.

    The row order inside one expert's window is the documented exception: the
    b12x pack places rows with atomics, while the fused kernel stores ascending
    route indices. Every buffer the expert GEMM reads is compared exactly.
    """
    import triton
    from b12x.moe.fused_moe import token_outer_clear, token_outer_pack, token_outer_tasks
    from hyperflare_recipes.components.moe_glue import _prepare_experts, prepare_chunks
    from hyperflare_recipes.components.situ_experts import _quantize

    experts, hidden, tokens, top_k = 8, 256, 2, 8
    rows, bm = tokens * top_k, 16
    tasks = triton.cdiv(rows, bm) + experts
    be = triton.next_power_of_2(experts)
    bt = triton.next_power_of_2(triton.cdiv(rows, bm))
    generator = torch.Generator(device=DEVICE).manual_seed(17)
    ids = torch.randint(0, experts, (tokens, top_k), dtype=torch.int32, device=DEVICE,
                        generator=generator)
    ids[0, -1] = -1  # padding slot; its route enters no window and no task
    ids[1, 0] = experts + 3  # out-of-range id; invalid like the padding slot
    source = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=DEVICE, generator=generator)

    def buffers():
        empty = lambda shape, dtype: torch.zeros(shape, dtype=dtype, device=DEVICE)
        return dict(counts=empty((experts,), torch.int32), rows=empty((experts, rows), torch.int32),
                    valid=empty((rows,), torch.uint8), expert=empty((tasks,), torch.int32),
                    begin=empty((tasks,), torch.int32),
                    q=empty((tokens, hidden // 2 if fp4 else hidden),
                            torch.uint8 if fp4 else torch.float8_e4m3fn),
                    s=empty((tokens, hidden // (16 if fp4 else 32)),
                            torch.float8_e4m3fn if fp4 else torch.uint8),
                    outer=empty((tokens,), torch.float32))

    shipped = buffers()
    token_outer_clear[(triton.cdiv(max(experts, tasks), 256),)](
        shipped["counts"], shipped["expert"], E=experts, Tasks=tasks, B=256)
    token_outer_pack[(triton.cdiv(rows, 256),)](
        ids, shipped["counts"], shipped["rows"], shipped["valid"], rows, E=experts,
        Capacity=rows, B=256)
    token_outer_tasks[(experts,)](
        shipped["counts"], shipped["expert"], shipped["begin"], E=experts, BM=bm, BE=be, BT=bt)
    _quantize[(tokens,)](source, shipped["q"], shipped["s"], shipped["outer"], K=hidden, FP4=fp4,
                         B=triton.next_power_of_2(hidden), enable_fp_fusion=False)

    chunk, subs = prepare_chunks(hidden)
    fused = buffers()
    _prepare_experts[(tokens * subs + experts + 1,)](
        source, fused["q"], fused["s"], fused["outer"], ids, fused["counts"], fused["rows"],
        fused["valid"], fused["expert"], fused["begin"], T=tokens, R=rows, K=hidden,
        B=triton.next_power_of_2(hidden), E=experts, Capacity=rows, BM=bm, BE=be, BT=bt,
        TASKS=tasks, RB=triton.next_power_of_2(rows), TASK_BLOCK=256, FP4=fp4, CHUNK=chunk,
        SUBS=subs, enable_fp_fusion=False)
    torch.cuda.synchronize()

    for name in ("counts", "valid", "expert", "begin", "q", "s", "outer"):
        torch.testing.assert_close(fused[name], shipped[name], rtol=0, atol=0)
    for expert in range(experts):
        count = int(shipped["counts"][expert])
        expected = shipped["rows"][expert, :count].sort().values
        actual = fused["rows"][expert, :count].sort().values
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@needs_cuda
@pytest.mark.parametrize("fp4", [True, False])
@pytest.mark.parametrize("intermediate", [128, 1152])
@pytest.mark.parametrize("routes", [1, 8])
@torch.no_grad()
def test_the_quantizer_chunk_grid_writes_the_whole_row_bytes(fp4, intermediate, routes):
    """The chunked epilogue writes the bytes of the one-program-per-row launch.

    A chunk starts on a quantizer block and its bytes depend on its own columns
    and the row scalars, so the column grid only adds programs. The last route is
    a padding route, whose bytes stay untouched by both grids.
    """
    import triton
    from hyperflare_recipes.components.situ_experts import _activate_quantize, activate_chunks

    generator = torch.Generator(device=DEVICE).manual_seed(29)
    pair = (torch.randn((routes, 2 * intermediate), device=DEVICE, generator=generator) * 2).to(torch.bfloat16)
    weights = torch.rand((routes,), device=DEVICE, generator=generator)
    ids = torch.randint(0, 8, (routes,), dtype=torch.int32, device=DEVICE, generator=generator)
    ids[-1] = -1

    def buffers():
        if fp4:
            return (torch.full((routes, intermediate // 2), 255, dtype=torch.uint8, device=DEVICE),
                    torch.full((routes, intermediate // 16), 3.0, device=DEVICE).to(torch.float8_e4m3fn),
                    torch.full((routes,), 7.0, device=DEVICE))
        return (torch.full((routes, intermediate), 255, dtype=torch.uint8, device=DEVICE).to(torch.float8_e4m3fn),
                torch.full((routes, intermediate // 32), 255, dtype=torch.uint8, device=DEVICE),
                torch.full((routes,), 7.0, device=DEVICE))

    chunk, subs = activate_chunks(intermediate)
    whole = buffers()
    _activate_quantize[(routes, 1)](pair, weights, ids, *whole, I=intermediate,
                                    B=triton.next_power_of_2(intermediate), FP4=fp4,
                                    CHUNK=triton.next_power_of_2(intermediate),
                                    enable_fp_fusion=False)
    chunked = buffers()
    _activate_quantize[(routes, subs)](pair, weights, ids, *chunked, I=intermediate,
                                       B=triton.next_power_of_2(intermediate), FP4=fp4,
                                       CHUNK=chunk, enable_fp_fusion=False)
    torch.cuda.synchronize()
    for index, name in enumerate(("q", "s", "outer")):
        if index == 2:
            torch.testing.assert_close(chunked[index], whole[index], rtol=0, atol=0)
        else:
            torch.testing.assert_close(chunked[index].view(torch.uint8), whole[index].view(torch.uint8),
                                       rtol=0, atol=0)


@needs_cuda
@pytest.mark.parametrize("hidden", [256, 2304])
@torch.no_grad()
def test_the_route_reduction_matches_the_recipe_chain(hidden):
    """Every column block of the reduction reproduces the ``where``/``sum`` chain."""
    import triton
    from hyperflare_recipes.components.moe_glue import _reduce_routes, reduce_blocks

    tokens, top_k = 2, 8
    generator = torch.Generator(device=DEVICE).manual_seed(23)
    ids = torch.randint(0, 8, (tokens, top_k), dtype=torch.int32, device=DEVICE, generator=generator)
    ids[0, 1] = -1  # padding route contributes nothing
    ids[1, 0] = -1  # a token whose leading slot is a padding route
    output = torch.randn((tokens * top_k, hidden), dtype=torch.bfloat16, device=DEVICE,
                         generator=generator)
    expected = torch.where((ids >= 0)[:, :, None], output.view(tokens, top_k, hidden).float(),
                           0).sum(1).to(torch.bfloat16)
    block, subs = reduce_blocks(hidden)
    actual = torch.empty_like(expected)
    _reduce_routes[(tokens, subs)](output, ids, actual, N=hidden, TopK=top_k, B=block,
                                  enable_fp_fusion=False)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@needs_cuda
@pytest.mark.parametrize("hidden", [256, 2304])
@torch.no_grad()
def test_the_route_reduction_column_grid_writes_the_whole_row_bytes(hidden):
    """A column grid writes the bytes of the whole-row launch."""
    import triton
    from hyperflare_recipes.components.moe_glue import _reduce_routes, reduce_blocks

    tokens, top_k = 1, 8
    generator = torch.Generator(device=DEVICE).manual_seed(24)
    ids = torch.randint(0, 8, (tokens, top_k), dtype=torch.int32, device=DEVICE, generator=generator)
    ids[0, -1] = -1
    output = torch.randn((tokens * top_k, hidden), dtype=torch.bfloat16, device=DEVICE,
                         generator=generator)
    whole = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=DEVICE)
    _reduce_routes[(tokens, 1)](output, ids, whole, N=hidden, TopK=top_k,
                                B=triton.next_power_of_2(hidden), enable_fp_fusion=False)
    block, subs = reduce_blocks(hidden)
    grid = torch.empty_like(whole)
    _reduce_routes[(tokens, subs)](output, ids, grid, N=hidden, TopK=top_k, B=block,
                                   enable_fp_fusion=False)
    torch.cuda.synchronize()
    torch.testing.assert_close(grid.view(torch.uint8), whole.view(torch.uint8), rtol=0, atol=0)


def _router_invocation(experts, top_k, bias, tokens=1):
    """The selection invocation a fused expert preparation performs."""
    import triton
    from hyperflare_recipes.components.moe import RouterInvocation

    rows, columns = (tokens, top_k), (top_k, 1)
    return RouterInvocation(
        logits=((tokens, experts), (experts, 1), torch.bfloat16), top_k=top_k,
        outputs=((rows, columns, torch.float32), (rows, columns, torch.int32),
                 (rows, columns, torch.float32)),
        selection=dict(BLOCK_E=triton.next_power_of_2(experts), TOP_K=top_k,
                       TOPK_BLOCK=triton.next_power_of_2(top_k), RENORMALIZE=True,
                       SCORE_FUNC="sigmoid", HAS_CORRECTION_BIAS=True, HAS_IMAGE_BIAS=False,
                       HAS_VALID_TOKENS=True),
        block_experts=triton.next_power_of_2(experts), correction_bias=bias,
        image_correction_bias=None, routed_scaling_factor=8.0,
        dynamic=("num_valid_tokens",))


def test_the_router_invocation_carries_the_prepared_selection():
    """A functional router describes the launch a fused preparation performs."""
    import triton
    from types import SimpleNamespace

    from hyperflare_recipes.components.moe import PreparedRouter, RouterScratch

    tokens, experts, top_k = 1, 128, 8
    logits = torch.zeros((tokens, experts), dtype=torch.bfloat16)
    scratch = RouterScratch.allocate(tokens, "cpu", experts=experts, top_k=top_k)
    bias = torch.zeros((experts,), dtype=torch.float32)
    live = torch.zeros((1,), dtype=torch.int32)
    session = SimpleNamespace(prepare=lambda batch: None)
    router = PreparedRouter(logits, scratch, session=session, name="router",
                            score_func="sigmoid", routed_scaling_factor=8.0,
                            correction_bias=bias, num_valid_tokens=live).functional(session=session)
    invocation = router.fused_invocation()
    assert invocation.logits == ((tokens, experts), (experts, 1), torch.bfloat16)
    assert invocation.top_k == top_k
    assert [layout[2] for layout in invocation.outputs] == [torch.float32, torch.int32,
                                                           torch.float32]
    assert invocation.selection == dict(BLOCK_E=128, TOP_K=top_k, TOPK_BLOCK=8,
                                        RENORMALIZE=True, SCORE_FUNC="sigmoid",
                                        HAS_CORRECTION_BIAS=True, HAS_IMAGE_BIAS=False,
                                        HAS_VALID_TOKENS=True)
    assert invocation.dynamic == ("num_valid_tokens",)
    assert invocation.warps == 4
    selected, ids, weights = (torch.empty_strided(shape, stride, dtype=dtype)
                              for shape, stride, dtype in invocation.outputs)
    operands = invocation.arguments(logits, selected, ids, weights, num_valid_tokens=live)
    assert operands[0] is logits and operands[1] is selected
    assert operands[2] is ids and operands[3] is weights and operands[4] is bias
    assert operands[5] is None and operands[6] is None
    # the bias row stride is that of the prepared 1-D correction tensor
    assert operands[7:14] == (experts, top_k, top_k, top_k, 1, 0, 0)
    assert operands[14] == 8.0 and operands[15] == experts and operands[16] is live
    with pytest.raises(ValueError, match="fused router requires num_valid_tokens"):
        invocation.arguments(logits, selected, ids, weights)
    with pytest.raises(ValueError, match="fused router was prepared without image_mask"):
        invocation.arguments(logits, selected, ids, weights, num_valid_tokens=live,
                             image_mask=torch.zeros(tokens, dtype=torch.bool))


def test_a_router_that_is_not_functional_cannot_be_fused():
    from types import SimpleNamespace

    from hyperflare_recipes.components.moe import PreparedRouter, RouterScratch

    scratch = RouterScratch.allocate(1, "cpu", experts=8, top_k=4)
    router = PreparedRouter(torch.zeros((1, 8), dtype=torch.bfloat16), scratch,
                            session=SimpleNamespace(prepare=lambda batch: None), name="router")
    with pytest.raises(ValueError, match="call functional"):
        router.fused_invocation()


def _shipped_routes(logits, bias, live, experts, top_k):
    """The router's own launch, as the shipped recipe runs it."""
    import triton
    from b12x.moe._shared.routing import _route_topk_kernel

    tokens = logits.shape[0]
    selected = torch.zeros((tokens, top_k), dtype=torch.float32, device=DEVICE)
    ids = torch.full((tokens, top_k), -7, dtype=torch.int32, device=DEVICE)
    weights = torch.zeros((tokens, top_k), dtype=torch.float32, device=DEVICE)
    _route_topk_kernel[(tokens, 1, 1)](
        logits, selected, ids, weights, bias, bias, logits, logits.stride(0),
        selected.stride(0), ids.stride(0), weights.stride(0), bias.stride(0), 0, 0, 8.0,
        experts, live, triton.next_power_of_2(experts), top_k,
        triton.next_power_of_2(top_k), True, "sigmoid", True, False, True, num_warps=4)
    torch.cuda.synchronize()
    return selected, ids, weights


@needs_cuda
@torch.no_grad()
def test_the_fused_router_writes_the_router_and_preparation_buffers():
    """The fused launch reproduces b12x's router outputs and its preparation bytes."""
    import triton
    from b12x.moe.fused_moe import token_outer_clear, token_outer_pack, token_outer_tasks
    from hyperflare_recipes.components.moe_glue import _route_prepare_experts, prepare_chunks
    from hyperflare_recipes.components.situ_experts import _quantize

    experts, hidden, tokens, top_k = 8, 256, 1, 8
    rows, bm = tokens * top_k, 16
    tasks = triton.cdiv(rows, bm) + experts
    be, bt = triton.next_power_of_2(experts), triton.next_power_of_2(triton.cdiv(rows, bm))
    generator = torch.Generator(device=DEVICE).manual_seed(43)
    logits = (torch.rand((tokens, experts), device=DEVICE, generator=generator) * 4).to(torch.bfloat16)
    bias = torch.rand((experts,), device=DEVICE, generator=generator) * 0.1
    source = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=DEVICE, generator=generator)
    live = torch.full((1,), tokens, dtype=torch.int32, device=DEVICE)

    def buffers():
        empty = lambda shape, dtype: torch.zeros(shape, dtype=dtype, device=DEVICE)
        return dict(q=empty((tokens, hidden // 2), torch.uint8),
                    s=empty((tokens, hidden // 16), torch.float8_e4m3fn),
                    outer=empty((tokens,), torch.float32),
                    counts=empty((experts,), torch.int32),
                    rows=empty((experts, rows), torch.int32),
                    valid=empty((rows,), torch.uint8),
                    expert=empty((tasks,), torch.int32), begin=empty((tasks,), torch.int32))

    selected, ids, weights = _shipped_routes(logits, bias, live, experts, top_k)
    shipped = buffers()
    token_outer_clear[(triton.cdiv(max(experts, tasks), 256),)](
        shipped["counts"], shipped["expert"], E=experts, Tasks=tasks, B=256)
    token_outer_pack[(triton.cdiv(rows, 256),)](
        ids, shipped["counts"], shipped["rows"], shipped["valid"], rows, E=experts,
        Capacity=rows, B=256)
    token_outer_tasks[(experts,)](
        shipped["counts"], shipped["expert"], shipped["begin"], E=experts, BM=bm, BE=be, BT=bt)
    _quantize[(tokens,)](source, shipped["q"], shipped["s"], shipped["outer"], K=hidden,
                         FP4=True, B=triton.next_power_of_2(hidden), enable_fp_fusion=False)

    fused = buffers()
    fused_selected = torch.zeros((tokens, top_k), dtype=torch.float32, device=DEVICE)
    fused_ids = torch.full((tokens, top_k), -7, dtype=torch.int32, device=DEVICE)
    fused_weights = torch.zeros((tokens, top_k), dtype=torch.float32, device=DEVICE)
    chunk, subs = prepare_chunks(hidden)
    _route_prepare_experts[(tokens * subs + tokens + experts + 1,)](
        logits, fused_selected, fused_ids, fused_weights, bias, bias, logits,
        logits.stride(0), fused_selected.stride(0), fused_ids.stride(0),
        fused_weights.stride(0), bias.stride(0), 0, 0, 8.0, experts, live,
        source, fused["q"], fused["s"], fused["outer"], fused["counts"], fused["rows"],
        fused["valid"], fused["expert"], fused["begin"], T=tokens, R=rows, K=hidden,
        B=triton.next_power_of_2(hidden), E=experts, Capacity=rows, BM=bm, BE=be, BT=bt,
        TASKS=tasks, RB=triton.next_power_of_2(rows), TASK_BLOCK=256, FP4=True, CHUNK=chunk,
        SUBS=subs, RBLOCK=triton.next_power_of_2(rows), BLOCK_E=be, TOP_K=top_k,
        TOPK_BLOCK=triton.next_power_of_2(top_k), RENORMALIZE=True, SCORE_FUNC="sigmoid",
        HAS_CORRECTION_BIAS=True, HAS_IMAGE_BIAS=False, HAS_VALID_TOKENS=True,
        enable_fp_fusion=False)
    torch.cuda.synchronize()

    torch.testing.assert_close(fused_selected, selected, rtol=0, atol=0)
    torch.testing.assert_close(fused_ids, ids, rtol=0, atol=0)
    torch.testing.assert_close(fused_weights, weights, rtol=0, atol=0)
    for name in ("counts", "valid", "expert", "begin", "q", "s", "outer"):
        torch.testing.assert_close(fused[name], shipped[name], rtol=0, atol=0)
    for expert in range(experts):
        count = int(shipped["counts"][expert])
        torch.testing.assert_close(fused["rows"][expert, :count].sort().values,
                                   shipped["rows"][expert, :count].sort().values,
                                   rtol=0, atol=0)


@needs_cuda
@torch.no_grad()
def test_the_fused_router_reproduces_the_shipped_expert_output_bitwise():
    """A fused plan with the router invocation returns the unfused plan's output."""
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

    weights = _experts()
    generator = torch.Generator(device=DEVICE).manual_seed(47)
    logits = (torch.rand((1, 8), device=DEVICE, generator=generator) * 4).to(torch.bfloat16)
    bias = torch.rand((8,), device=DEVICE, generator=generator) * 0.1
    live = torch.full((1,), 1, dtype=torch.int32, device=DEVICE)
    source = torch.randn((1, 256), dtype=torch.bfloat16, device=DEVICE, generator=generator)
    _selected, ids, routes = _shipped_routes(logits, bias, live, 8, 8)

    shipped = PreparedSiTUExperts(weights, tokens=1, top_k=8, fuse_glue=False,
                                  fuse_activate=False)
    expected = shipped(source, ids, routes)
    fused = PreparedSiTUExperts(weights, tokens=1, top_k=8,
                                router=_router_invocation(8, 8, bias))
    actual = fused(source, logits=logits, num_valid_tokens=live)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert fused.fused_router
    assert fused.launches == list(ROUTED_STEPS)
    assert shipped.launches == list(SHIPPED_STEPS)


@needs_cuda
@torch.no_grad()
def test_a_row_beyond_the_valid_count_keeps_the_padding_routes():
    """A row outside the device-side valid count receives no selection."""
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

    weights = _experts()
    generator = torch.Generator(device=DEVICE).manual_seed(51)
    logits = (torch.rand((1, 8), device=DEVICE, generator=generator) * 4).to(torch.bfloat16)
    bias = torch.rand((8,), device=DEVICE, generator=generator) * 0.1
    source = torch.randn((1, 256), dtype=torch.bfloat16, device=DEVICE, generator=generator)
    padding = torch.zeros((1, 8), dtype=torch.int32, device=DEVICE)
    routes = torch.zeros((1, 8), dtype=torch.float32, device=DEVICE)
    shipped = PreparedSiTUExperts(weights, tokens=1, top_k=8, fuse_glue=False,
                                  fuse_activate=False)
    expected = shipped(source, padding, routes)
    fused = PreparedSiTUExperts(weights, tokens=1, top_k=8,
                                router=_router_invocation(8, 8, bias))
    actual = fused(source, logits=logits,
                   num_valid_tokens=torch.zeros((1,), dtype=torch.int32, device=DEVICE))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@needs_cuda
@torch.no_grad()
def test_the_fused_plan_replays_in_a_captured_graph():
    """The five-launch plan captures and replays against eager execution."""
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

    weights = _experts()
    tokens, top_k = 1, 8
    generator = torch.Generator(device=DEVICE).manual_seed(3)
    logits = (torch.rand((tokens, 8), device=DEVICE, generator=generator) * 4).to(torch.bfloat16)
    bias = torch.rand((8,), device=DEVICE, generator=generator) * 0.1
    live = torch.full((1,), 1, dtype=torch.int32, device=DEVICE)
    source = torch.randn((tokens, 256), dtype=torch.bfloat16, device=DEVICE, generator=generator)
    fused = PreparedSiTUExperts(weights, tokens=tokens, top_k=top_k,
                                router=_router_invocation(8, 8, bias))
    fused(source, logits=logits, num_valid_tokens=live)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused(source, logits=logits, num_valid_tokens=live)
    for _ in range(2):
        source.normal_()
        expected = fused(source, logits=logits, num_valid_tokens=live)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)


@needs_cuda
def test_a_fused_plan_rejects_routes_it_would_select_itself():
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

    weights = _experts()
    bias = torch.zeros((8,), device=DEVICE)
    fused = PreparedSiTUExperts(weights, tokens=1, top_k=8,
                                router=_router_invocation(8, 8, bias))
    ids = torch.zeros((1, 8), dtype=torch.int32, device=DEVICE)
    routes = torch.zeros((1, 8), dtype=torch.float32, device=DEVICE)
    with pytest.raises(ValueError, match="fused router selects the ids and weights"):
        fused(torch.zeros((1, 256), dtype=torch.bfloat16, device=DEVICE), ids, routes)


@needs_cuda
def test_the_router_geometry_must_match_the_prepared_rows():
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

    weights = _experts()
    bias = torch.zeros((8,), device=DEVICE)
    with pytest.raises(ValueError, match="router geometry"):
        PreparedSiTUExperts(weights, tokens=1, top_k=8, router=_router_invocation(8, 4, bias))


@needs_cuda
@torch.no_grad()
@pytest.mark.parametrize("nvfp4", [True, False], ids=["nvfp4", "mxfp8"])
def test_prefill_4096_tokens_fallback_nvfp4_and_mxfp8(nvfp4):
    """Verify Layer-2 prefill (4096 tokens, glue_supported=False, rows > 128) parity."""
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

    device = torch.device("cuda:0")
    tokens, hidden, intermediate, experts, top_k = 4096, 256, 1152, 16, 4
    weights = _experts(experts, hidden, intermediate) if nvfp4 else _mxfp8_experts(experts, hidden, intermediate)
    gen = torch.Generator(device=device).manual_seed(99)
    x = (torch.randn((tokens, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.25).contiguous()
    ids = torch.randint(0, experts, (tokens, top_k), generator=gen, device=device, dtype=torch.int32)
    scales = torch.rand((tokens, top_k), generator=gen, device=device, dtype=torch.float32)

    ref = PreparedSiTUExperts(weights, tokens=tokens, top_k=top_k, fuse_glue=False, fuse_activate=False)
    fused = PreparedSiTUExperts(weights, tokens=tokens, top_k=top_k, fuse_glue=True, fuse_activate=True)
    assert not fused.fuse_glue
    assert fused.fuse_activate
    out_ref = ref(x, ids, scales)
    out_fused = fused(x, ids, scales)
    torch.cuda.synchronize()
    assert torch.equal(out_fused, out_ref)
