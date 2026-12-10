# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vectorized 16-byte host-table embedding gather for decode, verification, draft, and row-sharded prefill.

When ``embed_host`` parks the 1.23 GiB BF16 embedding table in device-visible mapped host memory,
``HostRowGather`` issues coalesced 16-byte loads per row and reads the DSpark noise token from a
10 KiB persistent GPU copy instead of serializing concurrent reads of the same host row over PCIe.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_copy

DEFAULT_HOST_EMBED_MAX_CTAS = 128

HOST_EMBED_TABLE_BUFFER = "host_embed_table"
HOST_EMBED_STAGE_BUFFER = "host_embed_stage"
HOST_EMBED_CONSUMED_BUFFER = "host_embed_consumed"
HOST_EMBED_READY_EVENT = "host_embed_ready"

_SUPPORTED_STAGED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def should_stage_host_embed(policy) -> bool:
    """Return True when policy enables both host-mapped embeddings and CPU-DMA prefill staging."""
    if policy is None:
        return False
    memory = getattr(policy, "memory", policy)
    return bool(getattr(memory, "embed_host", False) and getattr(memory, "host_embed_cpu_dma", False))


def sharded_gather_grid_size(shard_tokens: int, *, max_ctas: int = DEFAULT_HOST_EMBED_MAX_CTAS) -> int:
    """Return the bounded persistent grid size for ``_gather_host_rows_sharded``."""
    total_rows = 2 * int(shard_tokens)
    cap = int(max_ctas)
    return total_rows if cap <= 0 else min(total_rows, cap)


@triton.jit
def _gather_host_rows(
    table,
    ids,
    count,
    noise_row,
    out,
    capacity,
    table_rows,
    noise_token,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_COUNT: tl.constexpr,
    HAS_NOISE: tl.constexpr,
):
    row = tl.program_id(0)
    live = capacity
    if HAS_COUNT:
        live = tl.minimum(tl.maximum(tl.load(count).to(tl.int32), 0), capacity)
    active = row < live
    token = tl.load(ids + row).to(tl.int64)
    token = tl.minimum(tl.maximum(token, 0), table_rows - 1)
    cols = tl.arange(0, BLOCK)
    inside = cols < WIDTH
    if HAS_NOISE:
        noise = token == noise_token
        real = token != noise_token
        values = tl.load(table + token * STRIDE + cols, mask=inside & active & real, other=0.0)
        copies = tl.load(noise_row + cols, mask=inside & active & noise, other=0.0)
        values = tl.where(noise, copies, values)
    else:
        values = tl.load(table + token * STRIDE + cols, mask=inside & active, other=0.0)
    tl.store(out + row.to(tl.int64) * WIDTH + cols, values, mask=inside)


@triton.jit
def _gather_host_rows_sharded(
    table,
    ids,
    count,
    offset_a,
    offset_b,
    out_a,
    out_b,
    capacity,
    table_rows,
    SHARD_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    STREAMS: tl.constexpr,
    HAS_COUNT: tl.constexpr,
    GRID_SIZE: tl.constexpr,
):
    """Bounded persistent 16-byte streaming (.cs) host embedding gather for one rank's (Half A, Half B) shard rows."""
    pid = tl.program_id(0)
    total_rows = 2 * SHARD_ROWS
    live = capacity
    if HAS_COUNT:
        live = tl.minimum(tl.maximum(tl.load(count).to(tl.int32), 0), capacity)
    off_a_val = tl.load(offset_a)
    off_b_val = tl.load(offset_b)
    for row_idx in range(pid, total_rows, GRID_SIZE):
        is_b = row_idx >= SHARD_ROWS
        local_row = tl.where(is_b, row_idx - SHARD_ROWS, row_idx)
        off = tl.where(is_b, off_b_val, off_a_val)
        global_row = off + local_row
        active = (global_row >= 0) & (global_row < live)
        safe_row = tl.minimum(tl.maximum(global_row, 0), capacity - 1)
        token = tl.load(ids + safe_row).to(tl.int64)
        token = tl.minimum(tl.maximum(token, 0), table_rows - 1)
        out_ptr = tl.where(is_b, out_b, out_a)
        row_out_base = local_row.to(tl.int64) * (STREAMS * WIDTH)
        src_base = token * STRIDE
        for col0 in tl.static_range(0, WIDTH, BLOCK):
            cols = col0 + tl.arange(0, BLOCK)
            inside = cols < WIDTH
            values = tl.load(
                table + src_base + cols,
                mask=inside & active,
                other=0.0,
                eviction_policy="evict_first",
            )
            for s in tl.static_range(STREAMS):
                tl.store(
                    out_ptr + row_out_base + s * WIDTH + cols,
                    values,
                    mask=inside,
                    eviction_policy="evict_first",
                )


def device_noise_row(table: torch.Tensor, token: int) -> torch.Tensor:
    """Allocate a persistent device copy of ``table[token]`` (10 KiB at hidden=5120)."""
    return persistent_copy(table[token:token + 1].contiguous())


class HostRowGather:
    """Gather ``table`` rows into a contiguous ``(rows, width)`` tensor inside a traced forward."""

    NUM_WARPS = 4

    def __init__(
        self,
        table: torch.Tensor,
        *,
        rows: int,
        noise_token: int | None = None,
        max_ctas: int = DEFAULT_HOST_EMBED_MAX_CTAS,
    ):
        if table.ndim != 2 or table.stride(1) != 1 or table.stride(0) < table.shape[1]:
            raise ValueError("host row gather needs a [table_rows, width] table with contiguous rows")
        if table.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError("host row gather copies BF16 or FP32 rows")
        if type(rows) is not int or rows <= 0:
            raise ValueError("host row gather needs a positive row capacity")
        if noise_token is not None and not 0 <= noise_token < table.shape[0]:
            raise ValueError("noise token outside the embedding table")
        self.table = table
        self.rows = rows
        self.noise_token = noise_token
        self.max_ctas = int(max_ctas)
        self.noise_row = None if noise_token is None else device_noise_row(table, int(noise_token))

    def run_into(self, ids: torch.Tensor, num_rows: torch.Tensor | None, out: torch.Tensor) -> torch.Tensor:
        """Run host row gather into a caller-allocated ``(rows, width)`` buffer (safe on a side stream)."""
        if ids.ndim != 1 or ids.numel() != self.rows or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"host row gather expects {self.rows} flat Int32/Int64 ids")
        table = self.table
        width = table.shape[1]
        if out.shape != (self.rows, width) or out.dtype != table.dtype or not out.is_contiguous():
            raise ValueError(f"host row gather output must be contiguous ({self.rows}, {width}) {table.dtype}")
        if out.is_cuda:
            noise = table if self.noise_row is None else self.noise_row
            count = ids if num_rows is None else num_rows
            _gather_host_rows[(self.rows,)](
                table,
                ids,
                count,
                noise,
                out,
                self.rows,
                table.shape[0],
                -1 if self.noise_token is None else self.noise_token,
                WIDTH=width,
                STRIDE=table.stride(0),
                BLOCK=triton.next_power_of_2(width),
                HAS_COUNT=num_rows is not None,
                HAS_NOISE=self.noise_row is not None,
                num_warps=self.NUM_WARPS,
            )
            return out
        live = self.rows if num_rows is None else int(num_rows.reshape(-1)[0].clamp(0, self.rows))
        tokens = ids.long().clamp(0, table.shape[0] - 1)
        out.zero_()
        values = table[tokens[:live]]
        if self.noise_row is not None:
            values = torch.where((tokens[:live] == self.noise_token)[:, None], self.noise_row, values)
        out[:live] = values
        return out

    def __call__(self, ids: torch.Tensor, num_rows: torch.Tensor | None = None) -> torch.Tensor:
        if ids.ndim != 1 or ids.numel() != self.rows or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"host row gather expects {self.rows} flat Int32/Int64 ids")
        table = self.table
        width = table.shape[1]
        out = torch.empty((self.rows, width), dtype=table.dtype, device=ids.device)
        if out.is_cuda:
            noise = table if self.noise_row is None else self.noise_row
            count = ids if num_rows is None else num_rows
            torch.library.wrap_triton(_gather_host_rows)[(self.rows,)](
                table,
                ids,
                count,
                noise,
                out,
                self.rows,
                table.shape[0],
                -1 if self.noise_token is None else self.noise_token,
                WIDTH=width,
                STRIDE=table.stride(0),
                BLOCK=triton.next_power_of_2(width),
                HAS_COUNT=num_rows is not None,
                HAS_NOISE=self.noise_row is not None,
                num_warps=self.NUM_WARPS,
            )
            return out
        live = self.rows if num_rows is None else int(num_rows.reshape(-1)[0].clamp(0, self.rows))
        tokens = ids.long().clamp(0, table.shape[0] - 1)
        out.zero_()
        values = table[tokens[:live]]
        if self.noise_row is not None:
            values = torch.where((tokens[:live] == self.noise_token)[:, None], self.noise_row, values)
        out[:live] = values
        return out

    def gather_sharded(
        self,
        ids: torch.Tensor,
        num_rows: torch.Tensor | None,
        offset_a: torch.Tensor,
        offset_b: torch.Tensor,
        shard_tokens: int,
        *,
        streams: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather only this rank's ``(Half A, Half B)`` shard rows directly over PCIe (16B vectorized)."""
        if ids.ndim != 1 or ids.numel() != self.rows or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"host row gather expects {self.rows} flat Int32/Int64 ids")
        if streams not in (1, 4):
            raise ValueError(f"sharded host row gather supports streams in (1, 4), got {streams}")
        table = self.table
        width = table.shape[1]
        out_shape = (shard_tokens, width) if streams == 1 else (shard_tokens, streams, width)
        out_a = torch.empty(out_shape, dtype=table.dtype, device=ids.device)
        out_b = torch.empty(out_shape, dtype=table.dtype, device=ids.device)
        if out_a.is_cuda:
            count = ids if num_rows is None else num_rows
            block = 1024 if width >= 1024 else triton.next_power_of_2(width)
            grid_size = sharded_gather_grid_size(shard_tokens, max_ctas=self.max_ctas)
            torch.library.wrap_triton(_gather_host_rows_sharded)[(grid_size,)](
                table,
                ids,
                count,
                offset_a,
                offset_b,
                out_a,
                out_b,
                self.rows,
                table.shape[0],
                SHARD_ROWS=shard_tokens,
                WIDTH=width,
                STRIDE=table.stride(0),
                BLOCK=block,
                STREAMS=streams,
                HAS_COUNT=num_rows is not None,
                GRID_SIZE=grid_size,
                num_warps=self.NUM_WARPS,
            )
            return out_a, out_b
        live = self.rows if num_rows is None else int(num_rows.reshape(-1)[0].clamp(0, self.rows))
        for off_t, out_t in ((offset_a, out_a), (offset_b, out_b)):
            off = int(off_t.reshape(-1)[0].item())
            rows_idx = torch.arange(off, off + shard_tokens, dtype=torch.int64, device=ids.device)
            active = (rows_idx >= 0) & (rows_idx < live)
            safe_idx = rows_idx.clamp(0, self.rows - 1)
            toks = ids[safe_idx].long().clamp(0, table.shape[0] - 1)
            vals = table[toks]
            vals = torch.where(active[:, None], vals, torch.zeros_like(vals))
            if streams == 1:
                out_t.copy_(vals)
            else:
                out_t.copy_(vals[:, None, :].expand(-1, streams, -1))
        return out_a, out_b


@triton.jit
def _signal_host_embed_consumed(consumed, sequence):
    """Release-store the current submission sequence into pinned mapped-host memory.

    System-scope release ordering guarantees the preceding stream-ordered H2D copy
    from ``host_embed_stage`` has finished reading every staged row before the host
    gather thread reuses ``host_embed_stage`` for the next pipelined chunk.
    """
    value = tl.load(sequence)
    tl.atomic_xchg(consumed, value, sem="release", scope="sys")


def _dispatch_host_embed_h2d_copy(
    driver: Any,
    stream_handle: int,
    stage_ptr: int,
    dst_ptr: int,
    nbytes: int,
    event: int,
    *,
    wait_ready: bool,
    is_capturing: bool,
    host_vmm: bool,
    copy_error_label: str,
) -> None:
    """Optionally wait on ``host_embed_ready`` and enqueue the Copy Engine H2D copy.

    Selects ``cuMemcpyAsync`` whenever the staging buffer is backed by host CUDA VMM
    (``host_vmm=True``, including Linux devices without host-pointer registration) and
    ``cuMemcpyHtoDAsync`` for host-registered mapped memory (``host_vmm=False``).
    """
    stream = driver.CUstream(stream_handle)
    if wait_ready:
        status, = driver.cuStreamWaitEvent(
            stream,
            driver.CUevent(event),
            int(is_capturing),
        )
        if int(status):
            raise RuntimeError(f"host embedding readiness wait failed: {status}")

    if nbytes:
        if host_vmm:
            status, = driver.cuMemcpyAsync(
                driver.CUdeviceptr(dst_ptr),
                driver.CUdeviceptr(stage_ptr),
                nbytes,
                stream,
            )
        else:
            status, = driver.cuMemcpyHtoDAsync(
                driver.CUdeviceptr(dst_ptr),
                int(stage_ptr),
                nbytes,
                stream,
            )
        if int(status):
            raise RuntimeError(f"{copy_error_label} failed: {status}")


def _copy_staged_host_embed(
    op_name: str,
    stage_label: str,
    stage: torch.Tensor,
    dst: torch.Tensor,
    event: int,
    *,
    wait_ready: bool,
    host_vmm: bool,
    copy_error_label: str,
) -> bool:
    """Validate shapes/dtypes/contiguity and perform CPU fallback or CUDA H2D staged copy.

    Returns ``True`` when the CUDA path executed and ``False`` on the CPU fallback path.
    """
    if stage.ndim != 2 or dst.ndim != 2 or stage.shape != dst.shape:
        raise ValueError(
            f"{op_name} requires matching 2D {stage_label}/dst shapes, got {stage.shape} vs {dst.shape}"
        )
    if stage.dtype != dst.dtype or stage.dtype not in _SUPPORTED_STAGED_DTYPES:
        raise ValueError(
            f"{op_name} requires matching BF16/FP16/FP32 dtypes, got {stage.dtype} vs {dst.dtype}"
        )
    if not stage.is_contiguous() or not dst.is_contiguous():
        raise ValueError(f"{op_name} requires contiguous {stage_label} and dst tensors")

    if dst.device.type != "cuda":
        dst.copy_(stage)
        return False

    from cuda.bindings import driver

    stream = torch.cuda.current_stream(dst.device)
    _dispatch_host_embed_h2d_copy(
        driver,
        stream.cuda_stream,
        stage.data_ptr(),
        dst.data_ptr(),
        dst.numel() * dst.element_size(),
        event,
        wait_ready=wait_ready,
        is_capturing=torch.cuda.is_current_stream_capturing(),
        host_vmm=host_vmm,
        copy_error_label=copy_error_label,
    )
    return True


def _validate_consumed_and_sequence(consumed: torch.Tensor, sequence: torch.Tensor) -> None:
    if consumed.shape != (1,) or consumed.dtype != torch.int64:
        raise ValueError("host_embed_consumed must be a contiguous int64[1] tensor")
    if sequence.shape != (1,) or sequence.dtype != torch.int64:
        raise ValueError("submission_sequence must be a contiguous int64[1] tensor")


@torch.library.custom_op("flare::staged_host_embed_copy", mutates_args=("dst", "consumed"))
def staged_host_embed_copy(
    stage: torch.Tensor,
    dst: torch.Tensor,
    consumed: torch.Tensor,
    sequence: torch.Tensor,
    event: int,
    host_vmm: bool = False,
) -> None:
    """Wait on ``host_embed_ready``, H2D-copy ``stage -> dst`` on the Copy Engine, and release ``stage``."""
    _validate_consumed_and_sequence(consumed, sequence)
    if not _copy_staged_host_embed(
        "staged_host_embed_copy",
        "stage",
        stage,
        dst,
        event,
        wait_ready=True,
        host_vmm=host_vmm,
        copy_error_label="host embedding H2D copy",
    ):
        consumed.copy_(sequence)
        return

    _signal_host_embed_consumed[(1,)](consumed, sequence, num_warps=1)


@staged_host_embed_copy.register_fake
def _staged_host_embed_copy_fake(stage, dst, consumed, sequence, event, host_vmm=False):
    pass


@torch.library.custom_op("flare::staged_host_embed_copy_slice", mutates_args=("dst",))
def staged_host_embed_copy_slice(
    stage_slice: torch.Tensor,
    dst: torch.Tensor,
    event: int,
    wait_ready: bool,
    host_vmm: bool = False,
) -> None:
    """Optionally wait on ``host_embed_ready`` and H2D-copy ``stage_slice -> dst`` without releasing ``stage``."""
    _copy_staged_host_embed(
        "staged_host_embed_copy_slice",
        "stage_slice",
        stage_slice,
        dst,
        event,
        wait_ready=wait_ready,
        host_vmm=host_vmm,
        copy_error_label="host embedding H2D slice copy",
    )


@staged_host_embed_copy_slice.register_fake
def _staged_host_embed_copy_slice_fake(stage_slice, dst, event, wait_ready, host_vmm=False):
    pass


@torch.library.custom_op("flare::signal_host_embed_consumed", mutates_args=("consumed",))
def signal_host_embed_consumed(
    consumed: torch.Tensor,
    sequence: torch.Tensor,
) -> None:
    """Release ``host_embed_stage`` by storing ``sequence`` into ``consumed`` with system release ordering."""
    _validate_consumed_and_sequence(consumed, sequence)

    if consumed.device.type != "cuda":
        consumed.copy_(sequence)
        return

    _signal_host_embed_consumed[(1,)](consumed, sequence, num_warps=1)


@signal_host_embed_consumed.register_fake
def _signal_host_embed_consumed_fake(consumed, sequence):
    pass


def sharded_half_pair_layout(token_capacity: int, world: int) -> dict[str, Any]:
    """Build a manifest layout entry for TP row-sharded Half-A / Half-B prefill staging."""
    if type(token_capacity) is not int or token_capacity <= 0:
        raise ValueError("token_capacity must be a positive integer")
    if type(world) is not int or world < 2 or token_capacity % (2 * world) != 0:
        raise ValueError(f"sharded_half_pair requires world >= 2 and 2*world dividing token_capacity={token_capacity}")
    return {
        "kind": "sharded_half_pair",
        "token_capacity": token_capacity,
        "shard_rows": token_capacity // (2 * world),
    }


def full_layout(rows: int) -> dict[str, Any]:
    """Build a manifest layout entry for unsharded full-chunk staging."""
    if type(rows) is not int or rows <= 0:
        raise ValueError("rows must be a positive integer")
    return {"kind": "full", "rows": rows}


def gather_sharded_rows_cpu(
    table: torch.Tensor,
    token_ids: torch.Tensor,
    live: int,
    *,
    rank: int,
    world: int,
    token_capacity: int,
) -> torch.Tensor:
    """Reference CPU gather matching ``helios/src/host_embed.rs::plan_gather_ids`` bit-for-bit.

    Produces a ``[2 * shard_rows, hidden]`` tensor where:
    - rows ``0..shard_rows`` hold Half A ``[rank * shard_rows .. (rank + 1) * shard_rows)``
    - rows ``shard_rows..2 * shard_rows`` hold Half B
      ``[token_capacity // 2 + rank * shard_rows .. token_capacity // 2 + (rank + 1) * shard_rows)``
    Active rows (``global_row < min(max(live, 0), token_capacity)``) clamp ``token_ids`` to
    ``[0, table.shape[0] - 1]``; inactive rows are filled with zeros.
    """
    if table.ndim != 2 or table.shape[0] == 0:
        raise ValueError("table must be a nonempty 2D tensor")
    if world < 1 or not 0 <= rank < world:
        raise ValueError(f"invalid rank={rank} for world={world}")
    if token_capacity <= 0 or token_capacity % (2 * world) != 0:
        raise ValueError(f"token_capacity={token_capacity} must be divisible by 2 * world ({2 * world})")
    half = token_capacity // 2
    shard_rows = half // world
    live_clamped = max(0, min(int(live), token_capacity))
    max_id = table.shape[0] - 1
    flat_tokens = token_ids.reshape(-1).to(dtype=torch.int64, device="cpu")
    table_cpu = table.to(device="cpu")
    out = torch.zeros((2 * shard_rows, table.shape[1]), dtype=table.dtype, device="cpu")

    offsets = (rank * shard_rows, half + rank * shard_rows)
    for half_idx, base in enumerate(offsets):
        dst_base = half_idx * shard_rows
        for local_row in range(shard_rows):
            global_row = base + local_row
            if global_row < live_clamped:
                tid = int(flat_tokens[global_row].item()) if global_row < flat_tokens.numel() else 0
                tid = max(0, min(tid, max_id))
                out[dst_base + local_row].copy_(table_cpu[tid])
    return out


@dataclass(frozen=True)
class HostEmbedStaging:
    """Rank-local pinned mapped-host staging resources for CPU DDR5 embedding gather."""

    table: torch.Tensor
    stage: torch.Tensor
    consumed: torch.Tensor
    sequence: torch.Tensor
    ready: Any
    stage_region: Any
    consumed_region: Any
    host_vmm: bool = False

    @classmethod
    def allocate(
        cls,
        table: torch.Tensor,
        max_stage_rows: int,
        sequence: torch.Tensor,
        *,
        host_allocator,
        ready: Any = None,
        host_vmm: bool | None = None,
    ) -> HostEmbedStaging:
        """Allocate mapped-host staging and release-word regions for ``table`` (0 B GPU VRAM).

        ``host_allocator`` matches ``CoreStorage.host_allocate(name, shape, dtype)`` and returns
        an object exposing ``.address``, ``.extent``, ``.host_view``, and ``.device_view``.
        """
        if not isinstance(table, torch.Tensor) or table.ndim != 2 or not table.is_contiguous():
            raise ValueError("host embedding table must be a contiguous 2D tensor")
        if table.dtype not in _SUPPORTED_STAGED_DTYPES:
            raise ValueError(f"host embedding table dtype must be BF16/FP16/FP32, got {table.dtype}")
        if type(max_stage_rows) is not int or max_stage_rows <= 0:
            raise ValueError("max_stage_rows must be a positive integer")
        if not isinstance(sequence, torch.Tensor) or sequence.shape != (1,) or sequence.dtype != torch.int64:
            raise ValueError("submission_sequence must be an int64[1] tensor")

        stage_region = host_allocator(HOST_EMBED_STAGE_BUFFER, (max_stage_rows, table.shape[1]), table.dtype)
        consumed_region = host_allocator(HOST_EMBED_CONSUMED_BUFFER, (1,), torch.int64)
        stage_region.host_view.zero_()
        consumed_region.host_view.zero_()

        if host_vmm is None:
            resolved_host_vmm = bool(
                getattr(stage_region, "host_vmm", type(stage_region).__name__ == "HostVmmRegion")
            )
        else:
            resolved_host_vmm = bool(host_vmm)

        if ready is None:
            if table.device.type == "cuda":
                ready = torch.cuda.Event(external=True)
                ready.record(torch.cuda.current_stream(table.device))
            else:
                ready = SimpleNamespace(cuda_event=1)

        return cls(
            table=table,
            stage=stage_region.device_view,
            consumed=consumed_region.device_view,
            sequence=sequence,
            ready=ready,
            stage_region=stage_region,
            consumed_region=consumed_region,
            host_vmm=resolved_host_vmm,
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        """Execution buffer descriptors to merge into ``PreparedExecution(buffers=...)``."""
        return {
            HOST_EMBED_TABLE_BUFFER: self.table,
            HOST_EMBED_STAGE_BUFFER: self.stage,
            HOST_EMBED_CONSUMED_BUFFER: self.consumed,
        }

    def events(self) -> dict[str, int]:
        """External CUDA event mapping to merge into ``PreparedExecution(export_events=...)``."""
        return {HOST_EMBED_READY_EVENT: int(self.ready.cuda_event)}

    def zero_ranges(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Disposable mapped-host address spans so ``.flare`` export stores 0 B for staging."""
        return (
            (int(self.stage_region.address), int(self.stage_region.extent)),
            (int(self.consumed_region.address), int(self.consumed_region.extent)),
        )

    export_zero_ranges = zero_ranges

    def manifest_binding(
        self,
        *,
        rank: int,
        world: int,
        layouts: Sequence[Mapping[str, Any] | None],
    ) -> dict[str, Any]:
        """Build an explicit ``host_embed`` binding dict for in-process ``PreparedExecution``."""
        if type(world) is not int or world <= 0 or type(rank) is not int or not 0 <= rank < world:
            raise ValueError(f"invalid host_embed rank={rank} for world={world}")
        return {
            "rank": rank,
            "world": world,
            "ready_event": int(self.ready.cuda_event),
            "layouts": [None if entry is None else dict(entry) for entry in layouts],
        }


class PreparedHostEmbedStage:
    """Graph-scoped handle for copying CPU-staged host embeddings via Copy Engine H2D DMA.

    Stores the external readiness event on ``self.handle`` so AOT multi-rank forward
    compilation (``ignition/preparation/aot.py`` ``unbacked_sources``) rebinds per-rank
    CUDA event handles automatically without guard mismatches.
    """

    def __init__(self, staging: HostEmbedStaging, rows: int) -> None:
        if type(rows) is not int or not 0 < rows <= staging.stage.shape[0]:
            raise ValueError(f"staged rows ({rows}) must be in [1, {staging.stage.shape[0]}]")
        self.stage = staging.stage[:rows]
        self.consumed = staging.consumed
        self.sequence = staging.sequence
        self.handle = int(staging.ready.cuda_event)
        self.host_vmm = bool(staging.host_vmm)
        self.rows = rows

    def copy_stage(
        self,
        *,
        live_counts: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Copy ``self.rows`` staged embedding rows into a transient GPU buffer (``0 B`` persistent VRAM)."""
        target_device = self.stage.device if device is None else torch.device(device)
        dst = torch.empty(self.stage.shape, dtype=self.stage.dtype, device=target_device)
        torch.ops.flare.staged_host_embed_copy(
            self.stage, dst, self.consumed, self.sequence, self.handle, self.host_vmm,
        )
        if live_counts is not None:
            row = torch.arange(self.rows, dtype=torch.int32, device=target_device)
            dst = torch.where((row < live_counts[0])[:, None], dst, 0)
        return dst

    def gather_sharded(
        self,
        shard_tokens: int,
        *,
        streams: int = 1,
        live_counts: torch.Tensor | None = None,
        offset_a: int | torch.Tensor | None = None,
        offset_b: int | torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy this rank's ``2 * shard_tokens`` staged rows via CE H2D and materialize ``(res_a, res_b)``.

        Matches ``HostRowGather.gather_sharded``:
        - ``streams == 1``: returns ``([shard_tokens, hidden], [shard_tokens, hidden])``
        - ``streams > 1``: returns ``([shard_tokens, streams, hidden], [shard_tokens, streams, hidden])``
        """
        if type(shard_tokens) is not int or shard_tokens <= 0:
            raise ValueError("shard_tokens must be a positive integer")
        if self.rows != 2 * shard_tokens:
            raise ValueError(f"PreparedHostEmbedStage rows ({self.rows}) must equal 2 * shard_tokens ({2 * shard_tokens})")
        if type(streams) is not int or streams <= 0:
            raise ValueError("streams must be a positive integer")

        target_device = self.stage.device if device is None else torch.device(device)
        dst = torch.empty(self.stage.shape, dtype=self.stage.dtype, device=target_device)
        torch.ops.flare.staged_host_embed_copy(
            self.stage, dst, self.consumed, self.sequence, self.handle, self.host_vmm,
        )
        half_a = dst[:shard_tokens]
        half_b = dst[shard_tokens:]
        if live_counts is not None and offset_a is not None and offset_b is not None:
            row = torch.arange(shard_tokens, dtype=torch.int32, device=target_device)
            live = live_counts[0]
            half_a = torch.where((row + offset_a < live)[:, None], half_a, 0)
            half_b = torch.where((row + offset_b < live)[:, None], half_b, 0)
        if streams == 1:
            return half_a.contiguous(), half_b.contiguous()
        res_a = half_a[:, None, :].expand(-1, streams, -1).contiguous()
        res_b = half_b[:, None, :].expand(-1, streams, -1).contiguous()
        return res_a, res_b

    def copy_half_a(
        self,
        half_rows: int,
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Wait on ``host_embed_ready`` and H2D-copy Half A (``stage[:half_rows]``) without releasing ``stage``."""
        if type(half_rows) is not int or half_rows <= 0:
            raise ValueError("half_rows must be a positive integer")
        if self.rows != 2 * half_rows:
            raise ValueError(
                f"PreparedHostEmbedStage rows ({self.rows}) must equal 2 * half_rows ({2 * half_rows})"
            )
        target_device = self.stage.device if device is None else torch.device(device)
        dst = torch.empty((half_rows, self.stage.shape[1]), dtype=self.stage.dtype, device=target_device)
        torch.ops.flare.staged_host_embed_copy_slice(
            self.stage[:half_rows], dst, self.handle, True, self.host_vmm,
        )
        return dst

    def copy_half_b(
        self,
        half_rows: int,
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """H2D-copy Half B (``stage[half_rows:2*half_rows]``) without waiting or releasing ``stage``."""
        if type(half_rows) is not int or half_rows <= 0:
            raise ValueError("half_rows must be a positive integer")
        if self.rows != 2 * half_rows:
            raise ValueError(
                f"PreparedHostEmbedStage rows ({self.rows}) must equal 2 * half_rows ({2 * half_rows})"
            )
        target_device = self.stage.device if device is None else torch.device(device)
        dst = torch.empty((half_rows, self.stage.shape[1]), dtype=self.stage.dtype, device=target_device)
        torch.ops.flare.staged_host_embed_copy_slice(
            self.stage[half_rows : 2 * half_rows], dst, self.handle, False, self.host_vmm,
        )
        return dst

    def signal_consumed(self) -> None:
        """Emit the deferred system-release store releasing ``host_embed_stage`` for the next chunk."""
        torch.ops.flare.signal_host_embed_consumed(self.consumed, self.sequence)

    def expand_half(
        self,
        raw_half: torch.Tensor,
        *,
        streams: int = 1,
        live_counts: torch.Tensor | None = None,
        offset: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse ``live_counts`` zero-fill and ``1 -> streams`` expand for one half (bit-identical to ``gather_sharded``)."""
        if raw_half.ndim != 2:
            raise ValueError(f"expand_half requires a 2D [half_rows, hidden] tensor, got {raw_half.shape}")
        if type(streams) is not int or streams <= 0:
            raise ValueError("streams must be a positive integer")
        half = raw_half
        if live_counts is not None and offset is not None:
            row = torch.arange(raw_half.shape[0], dtype=torch.int32, device=raw_half.device)
            live = live_counts[0]
            half = torch.where((row + offset < live)[:, None], half, 0)
        if streams == 1:
            return half.contiguous()
        return half[:, None, :].expand(-1, streams, -1).contiguous()
