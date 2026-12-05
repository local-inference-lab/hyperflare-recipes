# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for fused RoCE reduce-scatter addend dispatch, priming reuse, and fallback."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.collectives import (
    PreparedReduceScatter,
    ordered_reduce_scatter_addend,
)
from hyperflare_recipes.recipes.glm53.decoder import PreparedGlmLayer


class _Session:
    pass


def _roce_runtime(*, world=2, supports_addend=True, pipe_bytes=1 << 26):
    calls = []

    if supports_addend:
        def reduce_scatter(inp, *, out, addend=None, plan=None):
            calls.append(("reduce_scatter", inp.clone(), None if addend is None else addend.clone(), out.shape))
            src = inp if addend is None else inp + addend
            out.copy_(src[: out.shape[0]])
    else:
        def reduce_scatter(inp, *, out, plan=None):
            calls.append(("reduce_scatter", inp.clone(), None, out.shape))
            out.copy_(inp[: out.shape[0]])

    group = object()
    return SimpleNamespace(
        world_size=world,
        pipe_bytes=pipe_bytes,
        group=group,
        _group=group,
        should_reduce_scatter=lambda inp: True,
        should_gather_shards=lambda inp: True,
        reduce_scatter=reduce_scatter,
        calls=calls,
    )


@pytest.fixture
def patched_roce(monkeypatch):
    from b12x.comm import roce as roce_mod

    monkeypatch.setattr(roce_mod, "PROXY_ABI_VERSION", 11)
    monkeypatch.setattr(collectives, "_roce", lambda runtime: True)
    monkeypatch.setattr(collectives, "_dma", lambda runtime: False)
    monkeypatch.setattr(collectives, "_island_row_shard", lambda runtime: False)
    declared = []
    plan = SimpleNamespace(request=lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(collectives, "_roce_plan", lambda runtime, coordinator, surface: plan)
    monkeypatch.setattr(collectives, "declare", lambda session, requests, **kwargs: declared.extend(requests))
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: [0, 1])
    return declared, plan


def test_roce_reduce_scatter_fuses_addend_and_shares_priming_buffer(patched_roce):
    declared, _ = patched_roce
    runtime = _roce_runtime(world=2, supports_addend=True)
    session = _Session()
    coordinator = SimpleNamespace(hosts=())
    source_a = torch.randn((8, 64), dtype=torch.bfloat16)
    shard_a = torch.empty((4, 64), dtype=torch.bfloat16)
    source_b = torch.randn((4, 64), dtype=torch.bfloat16)
    shard_b = torch.empty((2, 64), dtype=torch.bfloat16)

    op_a = PreparedReduceScatter(
        source_a, shard_a, runtime=runtime, session=session, coordinator=coordinator,
        name="layer0.mlp_reduce", has_addend=True,
    )
    op_b = PreparedReduceScatter(
        source_b, shard_b, runtime=runtime, session=session, coordinator=coordinator,
        name="layer1.mlp_reduce", has_addend=True,
    )
    assert op_a.fused_addend is True
    assert op_b.fused_addend is True

    # Priming uses the session-scoped shared zero buffer rather than allocating per layer.
    call_a = declared[0].prepare_call(runtime)
    call_b = declared[1].prepare_call(runtime)
    zero_a = call_a.owners[-1]
    zero_b = call_b.owners[-1]
    assert zero_a.untyped_storage().data_ptr() == zero_b.untyped_storage().data_ptr()
    call_a.run()
    assert runtime.calls[-1][2] is not None
    assert torch.count_nonzero(runtime.calls[-1][2]) == 0

    # Direct, dependency-ordered, and channel-ordered calls pass addend straight through.
    addend = torch.randn_like(source_a)
    dep = torch.zeros(1, dtype=torch.int32)
    out = op_a(source_a, addend=addend)
    torch.testing.assert_close(out, (source_a + addend)[:4], rtol=0, atol=0)
    assert torch.equal(runtime.calls[-1][2], addend)

    out_dep = op_a(source_a, addend=addend, dependencies=[dep])
    torch.testing.assert_close(out_dep, (source_a + addend)[:4], rtol=0, atol=0)
    assert torch.equal(runtime.calls[-1][2], addend)

    channel = torch.zeros(1, dtype=torch.int32)
    out_sync = PreparedGlmLayer._sync_reduce(op_a, source_a, channel, addend=addend)
    torch.testing.assert_close(out_sync, (source_a + addend)[:4], rtol=0, atol=0)
    assert torch.equal(runtime.calls[-1][2], addend)


def test_roce_reduce_scatter_falls_back_when_runtime_lacks_addend_kwarg(patched_roce):
    declared, _ = patched_roce
    runtime = _roce_runtime(world=2, supports_addend=False)
    source = torch.randn((8, 64), dtype=torch.bfloat16)
    shard = torch.empty((4, 64), dtype=torch.bfloat16)
    addend = torch.randn_like(source)

    op = PreparedReduceScatter(
        source, shard, runtime=runtime, session=_Session(),
        coordinator=SimpleNamespace(hosts=()), name="layer0.mlp_reduce", has_addend=True,
    )
    assert op.fused_addend is False

    # Priming omits addend on runtimes that do not accept it.
    declared[0].prepare_call(runtime).run()
    assert runtime.calls[-1][2] is None

    # Direct and ordered calls fall back to source + addend before reduce_scatter.
    out = op(source, addend=addend)
    torch.testing.assert_close(out, (source + addend)[:4], rtol=0, atol=0)
    assert runtime.calls[-1][2] is None

    channel = torch.zeros(1, dtype=torch.int32)
    out_sync = PreparedGlmLayer._sync_reduce(op, source, channel, addend=addend)
    torch.testing.assert_close(out_sync, (source + addend)[:4], rtol=0, atol=0)
    assert runtime.calls[-1][2] is None


def test_single_rank_reduce_scatter_with_addend_adds_in_place():
    source = torch.randn((4, 16), dtype=torch.bfloat16)
    addend = torch.randn((4, 16), dtype=torch.bfloat16)
    output = torch.empty_like(source)
    op = PreparedReduceScatter(
        source, output, runtime=None, session=None, coordinator=None, name="single", has_addend=True,
    )
    assert op.single is True
    assert op.fused_addend is False

    torch.testing.assert_close(op(source, addend=addend), source + addend, rtol=0, atol=0)

    channel = torch.zeros(1, dtype=torch.int32)
    output.zero_()
    ordered_reduce_scatter_addend(source, addend, output, channel, [], op.handle)
    torch.testing.assert_close(output, source + addend, rtol=0, atol=0)


def test_roce_reduce_scatter_addend_ops_trace_under_fullgraph_compile(patched_roce):
    runtime = _roce_runtime(world=2, supports_addend=True)
    source = torch.randn((8, 64), dtype=torch.bfloat16)
    addend = torch.randn_like(source)
    shard = torch.empty((4, 64), dtype=torch.bfloat16)
    op = PreparedReduceScatter(
        source, shard, runtime=runtime, session=_Session(),
        coordinator=SimpleNamespace(hosts=()), name="layer0.mlp_reduce", has_addend=True,
    )
    op.functional(session=SimpleNamespace())
    channel = torch.zeros(1, dtype=torch.int32)

    @torch.compile(backend="eager", fullgraph=True)
    def run(x, y, tok):
        a = op(x, addend=y)
        b = op(x, addend=y, dependencies=[a])
        c = PreparedGlmLayer._sync_reduce(op, x, tok, dependencies=[b], addend=y)
        return a, b, c

    a, b, c = run(source, addend, channel)
    expected = (source + addend)[:4]
    torch.testing.assert_close(a, expected, rtol=0, atol=0)
    torch.testing.assert_close(b, expected, rtol=0, atol=0)
    torch.testing.assert_close(c, expected, rtol=0, atol=0)
