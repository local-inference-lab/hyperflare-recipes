# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for host-embedding staging and Copy Engine H2D contract."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components.host_embedding import (
    HOST_EMBED_CONSUMED_BUFFER,
    HOST_EMBED_READY_EVENT,
    HOST_EMBED_STAGE_BUFFER,
    HOST_EMBED_TABLE_BUFFER,
    HostEmbedStaging,
    PreparedHostEmbedStage,
    _dispatch_host_embed_h2d_copy,
    full_layout,
    gather_sharded_rows_cpu,
    sharded_half_pair_layout,
)


def _fake_host_allocator(*, host_vmm: bool = False):
    """Minimal CPU stand-in for ``CoreStorage.host_allocate(name, shape, dtype)``."""
    allocations = []
    cursor = [0x0C00_0000_0000]

    def allocate(name: str, shape: tuple[int, ...], dtype: torch.dtype):
        tensor = torch.full(shape, 7, dtype=dtype, device="cpu")
        nbytes = tensor.numel() * tensor.element_size()
        extent = ((nbytes + 4095) // 4096) * 4096
        address = cursor[0]
        cursor[0] += extent + 4096
        region = SimpleNamespace(
            name=name,
            address=address,
            extent=extent,
            nbytes=nbytes,
            host_view=tensor,
            device_view=tensor,
            host_vmm=host_vmm,
        )
        allocations.append(region)
        return region

    return allocate, allocations


def test_host_embed_staging_allocation_contract():
    allocator, allocated = _fake_host_allocator()
    table = torch.arange(16 * 8, dtype=torch.bfloat16).reshape(16, 8)
    sequence = torch.tensor([42], dtype=torch.int64)
    ready = SimpleNamespace(cuda_event=0xDEAD_BEEF)

    staging = HostEmbedStaging.allocate(
        table, 6, sequence, host_allocator=allocator, ready=ready,
    )

    assert [r.name for r in allocated] == [HOST_EMBED_STAGE_BUFFER, HOST_EMBED_CONSUMED_BUFFER]
    assert staging.stage.shape == (6, 8)
    assert staging.stage.dtype == torch.bfloat16
    assert torch.count_nonzero(staging.stage) == 0
    assert staging.consumed.shape == (1,)
    assert staging.consumed.dtype == torch.int64
    assert int(staging.consumed.item()) == 0
    assert staging.host_vmm is False

    buffers = staging.buffers()
    assert set(buffers) == {
        HOST_EMBED_TABLE_BUFFER,
        HOST_EMBED_STAGE_BUFFER,
        HOST_EMBED_CONSUMED_BUFFER,
    }
    assert buffers[HOST_EMBED_TABLE_BUFFER] is table
    assert buffers[HOST_EMBED_STAGE_BUFFER] is staging.stage
    assert buffers[HOST_EMBED_CONSUMED_BUFFER] is staging.consumed

    assert staging.events() == {HOST_EMBED_READY_EVENT: 0xDEAD_BEEF}
    assert staging.zero_ranges() == (
        (allocated[0].address, allocated[0].extent),
        (allocated[1].address, allocated[1].extent),
    )
    assert staging.export_zero_ranges() == staging.zero_ranges()

    binding = staging.manifest_binding(
        rank=1,
        world=3,
        layouts=[sharded_half_pair_layout(18432, 3), None, full_layout(6)],
    )
    assert binding == {
        "rank": 1,
        "world": 3,
        "ready_event": 0xDEAD_BEEF,
        "layouts": [
            {"kind": "sharded_half_pair", "token_capacity": 18432, "shard_rows": 3072},
            None,
            {"kind": "full", "rows": 6},
        ],
    }

    with pytest.raises(ValueError):
        HostEmbedStaging.allocate(table.to(torch.int32), 4, sequence, host_allocator=allocator)
    with pytest.raises(ValueError):
        HostEmbedStaging.allocate(table, 0, sequence, host_allocator=allocator)
    with pytest.raises(ValueError):
        HostEmbedStaging.allocate(table, 4, torch.zeros((1,), dtype=torch.int32), host_allocator=allocator)


def test_host_embed_h2d_copy_dispatches_on_host_vmm_flag():
    """Verify H2D copy branches on runtime host_vmm rather than host OS."""
    calls: list[tuple] = []

    class _FakeDriver:
        @staticmethod
        def CUstream(handle):
            return ("stream", handle)

        @staticmethod
        def CUevent(handle):
            return ("event", handle)

        @staticmethod
        def CUdeviceptr(ptr):
            return ("devptr", ptr)

        @staticmethod
        def cuStreamWaitEvent(stream, event, flags):
            calls.append(("wait", stream, event, flags))
            return (0,)

        @staticmethod
        def cuMemcpyAsync(dst, src, nbytes, stream):
            calls.append(("cuMemcpyAsync", dst, src, nbytes, stream))
            return (0,)

        @staticmethod
        def cuMemcpyHtoDAsync(dst, src, nbytes, stream):
            calls.append(("cuMemcpyHtoDAsync", dst, src, nbytes, stream))
            return (0,)

    _dispatch_host_embed_h2d_copy(
        _FakeDriver, 11, 0x1000, 0x2000, 256, 99,
        wait_ready=True, is_capturing=True, host_vmm=True, copy_error_label="copy",
    )
    assert calls == [
        ("wait", ("stream", 11), ("event", 99), 1),
        ("cuMemcpyAsync", ("devptr", 0x2000), ("devptr", 0x1000), 256, ("stream", 11)),
    ]

    calls.clear()
    _dispatch_host_embed_h2d_copy(
        _FakeDriver, 12, 0x3000, 0x4000, 512, 77,
        wait_ready=False, is_capturing=False, host_vmm=False, copy_error_label="slice",
    )
    assert calls == [
        ("cuMemcpyHtoDAsync", ("devptr", 0x4000), 0x3000, 512, ("stream", 12)),
    ]

    vmm_allocator, _ = _fake_host_allocator(host_vmm=True)
    table = torch.zeros((8, 4), dtype=torch.bfloat16)
    sequence = torch.tensor([1], dtype=torch.int64)
    vmm_staging = HostEmbedStaging.allocate(
        table, 4, sequence, host_allocator=vmm_allocator, ready=SimpleNamespace(cuda_event=5),
    )
    assert vmm_staging.host_vmm is True
    assert PreparedHostEmbedStage(vmm_staging, rows=4).host_vmm is True


def test_start_host_embed_half_copy_linux_host_vmm_uses_cu_memcpy_async(monkeypatch):
    """Verify _start_host_embed_half_copy dispatches on host_vmm rather than os.name on Linux."""
    import sys
    from types import ModuleType

    from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder

    calls: list[tuple] = []

    class _FakeDriver:
        @staticmethod
        def CUstream(handle):
            return ("stream", handle)

        @staticmethod
        def CUevent(handle):
            return ("event", handle)

        @staticmethod
        def CUdeviceptr(ptr):
            return ("devptr", ptr)

        @staticmethod
        def cuStreamWaitEvent(stream, event, flags):
            calls.append(("wait", stream, event, flags))
            return (0,)

        @staticmethod
        def cuMemcpyAsync(dst, src, nbytes, stream):
            calls.append(("cuMemcpyAsync", dst, src, nbytes, stream))
            return (0,)

        @staticmethod
        def cuMemcpyHtoDAsync(dst, src, nbytes, stream):
            calls.append(("cuMemcpyHtoDAsync", dst, src, nbytes, stream))
            return (0,)

    class _FakeStream:
        def __init__(self, handle: int, device=None):
            self.cuda_stream = handle
            self.device = device
            self.waited: list[int] = []

        def wait_stream(self, other):
            self.waited.append(other.cuda_stream)

    class _FakeCudaTensor:
        def __init__(self, ptr: int, nbytes: int):
            self.device = torch.device("cuda", 0)
            self._ptr = ptr
            self._nbytes = nbytes

        def data_ptr(self) -> int:
            return self._ptr

        def numel(self) -> int:
            return self._nbytes // 2

        def element_size(self) -> int:
            return 2

    fake_cuda_pkg = ModuleType("cuda")
    fake_bindings = ModuleType("cuda.bindings")
    fake_bindings.driver = _FakeDriver
    fake_cuda_pkg.bindings = fake_bindings
    monkeypatch.setitem(sys.modules, "cuda", fake_cuda_pkg)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_bindings)

    created_streams: list[_FakeStream] = []

    def _fake_external_stream(handle, device=None):
        s = _FakeStream(handle, device=device)
        created_streams.append(s)
        return s

    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: _FakeStream(101, device=dev))
    monkeypatch.setattr(torch.cuda, "ExternalStream", _fake_external_stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    stage = _FakeCudaTensor(0x5000, 256)
    dst = _FakeCudaTensor(0x6000, 256)
    anchor = _FakeCudaTensor(0x7000, 8)
    # Call the underlying Python implementation directly with fake CUDA tensors (CPU-only test).
    impl = ds41_decoder._start_host_embed_half_copy._init_fn

    impl(stage, dst, anchor, 0xCAFE, 202, True, True)
    assert created_streams[-1].waited == [101]
    assert calls == [
        ("wait", ("stream", 202), ("event", 0xCAFE), 1),
        ("cuMemcpyAsync", ("devptr", 0x6000), ("devptr", 0x5000), 256, ("stream", 202)),
    ]

    calls.clear()
    impl(stage, dst, anchor, 0xCAFE, 202, False, False)
    assert calls == [
        ("cuMemcpyHtoDAsync", ("devptr", 0x6000), 0x5000, 256, ("stream", 202)),
    ]


def test_staged_host_embed_copy_cpu_and_fake_tensor():
    allocator, _ = _fake_host_allocator()
    table = torch.randn((16, 16), dtype=torch.bfloat16)
    sequence = torch.tensor([123], dtype=torch.int64)
    staging = HostEmbedStaging.allocate(
        table, 8, sequence, host_allocator=allocator, ready=SimpleNamespace(cuda_event=77),
    )
    staging.stage[:4].copy_(table[:4])

    dst = torch.empty((4, 16), dtype=torch.bfloat16)
    torch.ops.flare.staged_host_embed_copy(
        staging.stage[:4], dst, staging.consumed, staging.sequence, 77,
    )
    assert torch.equal(dst, table[:4])
    assert int(staging.consumed.item()) == 123

    # FakeTensorMode with unbacked SymInt event must not specialize or error.
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    stage_slice = staging.stage[:4]
    with FakeTensorMode(shape_env=ShapeEnv()) as mode:
        fake_stage = mode.from_tensor(stage_slice)
        fake_dst = torch.empty_like(fake_stage)
        fake_consumed = mode.from_tensor(staging.consumed)
        fake_seq = mode.from_tensor(staging.sequence)
        sym_event = mode.shape_env.create_unbacked_symint()
        torch.ops.flare.staged_host_embed_copy(
            fake_stage, fake_dst, fake_consumed, fake_seq, sym_event,
        )


def test_prepared_host_embed_stage_aot_handle_and_sharded_outputs():
    # Match ignition/preparation/aot.py unbacked_sources regex so rank-0 AOT graphs
    # cleanly rebind per-rank CUDA event handles on ranks 1..world-1.
    aot_unbacked_regex = r".*\.(?:_?handle|stream_handle|launch_order|plans\[\d+\])$"
    assert re.match(aot_unbacked_regex, "L['forward'].staged_host_rows.handle") is not None

    allocator, _ = _fake_host_allocator()
    table = torch.arange(32 * 8, dtype=torch.bfloat16).reshape(32, 8)
    sequence = torch.tensor([9], dtype=torch.int64)
    staging = HostEmbedStaging.allocate(
        table, 8, sequence, host_allocator=allocator, ready=SimpleNamespace(cuda_event=0x1234),
    )
    prepared = PreparedHostEmbedStage(staging, rows=8)
    assert prepared.handle == 0x1234

    # Fill staged rows for TP3 rank 1 over 24 tokens (shard_tokens = 4, staged = 8).
    tokens = torch.tensor([i % 32 for i in range(24)], dtype=torch.int64)
    staged_ref = gather_sharded_rows_cpu(table, tokens, live=18, rank=1, world=3, token_capacity=24)
    staging.stage[:8].copy_(staged_ref)

    # streams == 1
    out_a, out_b = prepared.gather_sharded(4, streams=1)
    assert out_a.shape == (4, 8)
    assert out_b.shape == (4, 8)
    assert torch.equal(out_a, staged_ref[:4])
    assert torch.equal(out_b, staged_ref[4:])
    assert int(staging.consumed.item()) == 9

    # streams == 4 (multi-stream residual)
    res_a, res_b = prepared.gather_sharded(4, streams=4)
    assert res_a.shape == (4, 4, 8)
    assert res_b.shape == (4, 4, 8)
    for s in range(4):
        assert torch.equal(res_a[:, s, :], staged_ref[:4])
        assert torch.equal(res_b[:, s, :], staged_ref[4:])

    # Rejected-batch GPU live_counts == 0 masking zeroes both halves cleanly.
    zero_live = torch.tensor([0], dtype=torch.int32)
    masked_a, masked_b = prepared.gather_sharded(
        4, streams=4, live_counts=zero_live, offset_a=4, offset_b=16,
    )
    assert torch.count_nonzero(masked_a) == 0
    assert torch.count_nonzero(masked_b) == 0

    # Unsharded full copy_stage with live_counts masking.
    full_out = prepared.copy_stage(live_counts=torch.tensor([3], dtype=torch.int32))
    assert full_out.shape == (8, 8)
    assert torch.equal(full_out[:3], staged_ref[:3])
    assert torch.count_nonzero(full_out[3:]) == 0


def test_split_host_embed_copy_slice_and_signal_consumed_cpu_and_fake_tensor():
    allocator, _ = _fake_host_allocator()
    table = torch.randn((16, 16), dtype=torch.bfloat16)
    sequence = torch.tensor([321], dtype=torch.int64)
    staging = HostEmbedStaging.allocate(
        table, 8, sequence, host_allocator=allocator, ready=SimpleNamespace(cuda_event=88),
    )
    staging.stage[:8].copy_(table[:8])

    dst_a = torch.empty((4, 16), dtype=torch.bfloat16)
    dst_b = torch.empty((4, 16), dtype=torch.bfloat16)
    torch.ops.flare.staged_host_embed_copy_slice(staging.stage[:4], dst_a, 88, True)
    assert torch.equal(dst_a, table[:4])
    assert int(staging.consumed.item()) == 0

    torch.ops.flare.staged_host_embed_copy_slice(staging.stage[4:8], dst_b, 88, False)
    assert torch.equal(dst_b, table[4:8])
    assert int(staging.consumed.item()) == 0

    torch.ops.flare.signal_host_embed_consumed(staging.consumed, staging.sequence)
    assert int(staging.consumed.item()) == 321

    # FakeTensorMode with unbacked SymInt event must trace cleanly without specializing.
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    with FakeTensorMode(shape_env=ShapeEnv()) as mode:
        fake_stage = mode.from_tensor(staging.stage)
        fake_a = torch.empty((4, 16), dtype=torch.bfloat16)
        fake_b = torch.empty((4, 16), dtype=torch.bfloat16)
        fake_consumed = mode.from_tensor(staging.consumed)
        fake_seq = mode.from_tensor(staging.sequence)
        sym_event = mode.shape_env.create_unbacked_symint()
        torch.ops.flare.staged_host_embed_copy_slice(fake_stage[:4], fake_a, sym_event, True)
        torch.ops.flare.staged_host_embed_copy_slice(fake_stage[4:8], fake_b, sym_event, False)
        torch.ops.flare.signal_host_embed_consumed(fake_consumed, fake_seq)


@pytest.mark.parametrize("streams", [1, 4])
@pytest.mark.parametrize("live", [0, 5, 18, 24])
def test_prepared_host_embed_stage_split_halves_bit_identical_to_gather_sharded(
    streams: int, live: int,
):
    allocator, _ = _fake_host_allocator()
    table = torch.arange(32 * 8, dtype=torch.bfloat16).reshape(32, 8)
    sequence = torch.tensor([17], dtype=torch.int64)
    staging = HostEmbedStaging.allocate(
        table, 8, sequence, host_allocator=allocator, ready=SimpleNamespace(cuda_event=0x5678),
    )
    prepared = PreparedHostEmbedStage(staging, rows=8)

    tokens = torch.tensor([i % 32 for i in range(24)], dtype=torch.int64)
    staged_ref = gather_sharded_rows_cpu(table, tokens, live=live, rank=1, world=3, token_capacity=24)
    staging.stage[:8].copy_(staged_ref)
    live_counts = torch.tensor([live], dtype=torch.int32)

    # Reference combined path.
    ref_a, ref_b = prepared.gather_sharded(
        4, streams=streams, live_counts=live_counts, offset_a=4, offset_b=16, device=table.device,
    )
    assert int(staging.consumed.item()) == 17

    # Reset consumed and verify split Half-A / Half-B + deferred release path.
    staging.consumed.zero_()
    raw_a = prepared.copy_half_a(4, device=table.device)
    assert int(staging.consumed.item()) == 0, "copy_half_a must not release stage early"
    out_a = prepared.expand_half(raw_a, streams=streams, live_counts=live_counts, offset=4)

    raw_b = prepared.copy_half_b(4, device=table.device)
    assert int(staging.consumed.item()) == 0, "copy_half_b must not release stage before signal_consumed"
    out_b = prepared.expand_half(raw_b, streams=streams, live_counts=live_counts, offset=16)

    prepared.signal_consumed()
    assert int(staging.consumed.item()) == 17

    assert torch.equal(out_a, ref_a)
    assert torch.equal(out_b, ref_b)


@pytest.mark.parametrize("world", [1, 2, 3])
@pytest.mark.parametrize("live", [0, 1, 5, 11, 12, 17, 24, 99])
def test_sharded_row_gather_matches_host_embedding_reference(world: int, live: int):
    """Cross-check exact Half-A / Half-B row mapping, clamping, and zero-fill vs host_embedding.py."""
    token_capacity = 24
    half = token_capacity // 2
    shard_rows = half // world
    vocab, hidden = 37, 16
    table = (torch.arange(vocab * hidden, dtype=torch.float32).reshape(vocab, hidden) * 0.25).to(torch.bfloat16)

    # Include negative, in-range, boundary, and out-of-range/vision sentinel token IDs.
    tokens = torch.tensor(
        [-5, 0, 1, 36, 37, 999999, 12, 3, -1, 18, 22, 35,
         7, 8, 9, 10, 40, 11, -100, 14, 15, 16, 17, 36],
        dtype=torch.int64,
    )

    for rank in range(world):
        got = gather_sharded_rows_cpu(
            table, tokens, live=live, rank=rank, world=world, token_capacity=token_capacity,
        )
        # Exact mathematical reference of hyperflare_recipes/components/host_embedding.py::_gather_host_rows_sharded
        offset_a = rank * shard_rows
        offset_b = half + rank * shard_rows
        expected_rows = []
        for base in (offset_a, offset_b):
            for local in range(shard_rows):
                g = base + local
                if g < min(max(live, 0), token_capacity):
                    tid = int(tokens[g].clamp(0, vocab - 1).item())
                    expected_rows.append(table[tid])
                else:
                    expected_rows.append(torch.zeros((hidden,), dtype=table.dtype))
        expected = torch.stack(expected_rows, dim=0)
        assert torch.equal(got, expected), f"mismatch for world={world} rank={rank} live={live}"


def test_layout_helpers_validation():
    assert sharded_half_pair_layout(18432, 3) == {
        "kind": "sharded_half_pair",
        "token_capacity": 18432,
        "shard_rows": 3072,
    }
    assert full_layout(1024) == {"kind": "full", "rows": 1024}

    with pytest.raises(ValueError):
        sharded_half_pair_layout(18432, 1)
    with pytest.raises(ValueError):
        sharded_half_pair_layout(100, 3)
    with pytest.raises(ValueError):
        full_layout(0)


def test_heliopause_host_embed_manifest_parsing():
    """Verify compiled flare_heliopause parses and validates optional host_embed manifest bindings."""
    flare_heliopause = pytest.importorskip("flare_heliopause")
    from ignition.components.completion import VECTOR_TOKENS_FIELD

    completion_cols = VECTOR_TOKENS_FIELD + 1
    base_manifest = {
        "abi_version": 6,
        "completion_token_capacity": 1,
        "context": 1,
        "device": 0,
        "max_active": 1,
        "input_frame_bytes": 16 + 24 * 8,
        "buffers": [
            {"name": "frame_index", "address": 0x10_0000, "nbytes": 4, "dtype": "int32", "shape": [1], "strides": [1]},
            {"name": "submission_sequence", "address": 0x10_1000, "nbytes": 8, "dtype": "int64", "shape": [1], "strides": [1]},
            {
                "name": "completion_records",
                "address": 0x10_2000,
                "nbytes": 2 * 1 * completion_cols * 8,
                "dtype": "int64",
                "shape": [2, 1, completion_cols],
                "strides": [completion_cols, completion_cols, 1],
            },
            {"name": "token_ids", "address": 0x20_0000, "nbytes": 24 * 8, "dtype": "int64", "shape": [24], "strides": [1]},
            {"name": HOST_EMBED_TABLE_BUFFER, "address": 0x40_0000, "nbytes": 128 * 16 * 2, "dtype": "bfloat16", "shape": [128, 16], "strides": [16, 1]},
            {"name": HOST_EMBED_STAGE_BUFFER, "address": 0x80_0000, "nbytes": 8 * 16 * 2, "dtype": "bfloat16", "shape": [8, 16], "strides": [16, 1]},
            {"name": HOST_EMBED_CONSUMED_BUFFER, "address": 0x90_0000, "nbytes": 8, "dtype": "int64", "shape": [1], "strides": [1]},
        ],
        "graphs": [
            {
                "name": "prefill24",
                "kind": "prefill",
                "handle": 1,
                "sampling_mode": "general",
                "batch_capacity": 1,
                "token_capacity": 24,
                "prefill_capacity": 0,
                "confidence_width": 0,
                "estimated_duration_ns": 0,
                "input_bindings": [
                    {"buffer_name": "frame_index", "host_offset": 0, "nbytes": 4},
                    {"buffer_name": "submission_sequence", "host_offset": 8, "nbytes": 8},
                    {"buffer_name": "token_ids", "host_offset": 16, "nbytes": 24 * 8},
                ],
                "tuned_bindings": [],
            }
        ],
        "tuning_graphs": [],
        "persistent_workers": [],
    }

    bad_kind = {
        **base_manifest,
        "host_embed": {
            "rank": 0,
            "world": 3,
            "ready_event": 0xDEAD_BEEF,
            "layouts": [{"kind": "bogus_layout"}],
        },
    }
    try:
        flare_heliopause.GraphExecutor(object(), bad_kind)
    except (ValueError, RuntimeError) as exc:
        if "host_embed" not in str(exc):
            pytest.skip(
                f"installed flare_heliopause does not support host_embed ABI v6 ({exc})"
            )
        assert re.search("unsupported host_embed layout kind", str(exc)), (
            f"unexpected host_embed error: {exc}"
        )
    else:
        pytest.fail("expected ValueError for unsupported host_embed layout kind")

    bad_rank = {
        **base_manifest,
        "host_embed": {
            "rank": 3,
            "world": 3,
            "ready_event": 0xDEAD_BEEF,
            "layouts": [sharded_half_pair_layout(24, 3)],
        },
    }
    with pytest.raises((ValueError, RuntimeError), match="invalid host_embed rank/world geometry"):
        flare_heliopause.GraphExecutor(object(), bad_rank)
