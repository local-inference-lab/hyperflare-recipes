# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Run independent prepared work on a dedicated side stream inside captured graphs.

A *task* is a Python callable registered once at preparation (``register``) that launches prepared kernels on the
current stream, reading ``inputs`` and writing only ``outputs`` (every buffer it touches is allocated by the traced
forward on the main stream and passed in, never allocated inside the task). The traced forward calls ``launch``: the
side stream waits for the main stream (fork), the task runs there, and an event is recorded after it. ``join`` makes
the main stream wait for that event only (not the side stream's tail, so later tasks on the same stream keep
running). Both operators take every input and output, so Inductor keeps all of them alive until the join and orders
every reader of an output after it; a tensor listed in ``join``'s outputs that the task never touched (an anchor) is
only declared written, which orders its later readers after the join too.

Streams are created with ``cuStreamCreate`` (non-blocking), one per device and purpose, never from PyTorch's
round-robin pool (it can alias a later capture stream; same reason as ``ScratchArena.auxiliary_stream``).
"""

import itertools

import torch

_STREAMS = {}  # (device index, purpose, low_priority, high_priority) -> torch.cuda.ExternalStream
_TASKS = {}    # handle -> Task
_EVENTS = {}   # handle -> torch.cuda.Event recorded after the task's last launch
_HANDLES = itertools.count(1)
# Test hook: launch order as ("launch" | "join" | "wait_on", handle, purpose) tuples; None = not recorded.
TRACE = None


def side_stream(device, purpose, *, low_priority: bool = False, high_priority: bool = False):
    """Return the dedicated side stream of ``purpose`` on ``device`` (created on first use)."""
    if low_priority and high_priority:
        raise ValueError("side_stream cannot set both low_priority and high_priority")
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, purpose, bool(low_priority), bool(high_priority))
    stream = _STREAMS.get(key)
    if stream is None:
        from cuda.bindings import driver as cuda

        with torch.cuda.device(index):
            handle = None
            if (
                (low_priority or high_priority)
                and hasattr(cuda, "cuCtxGetStreamPriorityRange")
                and hasattr(cuda, "cuStreamCreateWithPriority")
            ):
                try:
                    p_status, least_prio, greatest_prio = cuda.cuCtxGetStreamPriorityRange()
                    if p_status == cuda.CUresult.CUDA_SUCCESS:
                        target_prio = int(greatest_prio) if high_priority else int(least_prio)
                        c_status, c_handle = cuda.cuStreamCreateWithPriority(
                            cuda.CUstream_flags.CU_STREAM_NON_BLOCKING, target_prio
                        )
                        if c_status == cuda.CUresult.CUDA_SUCCESS:
                            handle = c_handle
                except Exception:
                    handle = None
            if handle is None:
                status, handle = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
                if status != cuda.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"cannot create the {purpose} side stream: {status}")
            stream = torch.cuda.ExternalStream(int(handle), device=torch.device("cuda", index))
        _STREAMS[key] = stream
    return stream


def streams_on(device, purposes=None):
    """Return registered side streams created on ``device`` (optionally filtered by ``purposes``)."""
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    allowed = None if purposes is None else frozenset(purposes)
    return tuple(
        stream
        for (dev_idx, purpose, _, _), stream in _STREAMS.items()
        if dev_idx == index and (allowed is None or purpose in allowed)
    )


class Task:
    """A registered side-stream task: ``run(inputs, outputs)`` on the stream named ``purpose`` of ``device``."""

    def __init__(self, run, purpose, device, *, low_priority: bool = False, high_priority: bool = False):
        if not callable(run) or not isinstance(purpose, str) or not purpose:
            raise ValueError("a side-stream task needs a callable and a purpose name")
        self.run, self.purpose = run, purpose
        self.low_priority = bool(low_priority)
        self.high_priority = bool(high_priority)
        self.stream_handle = int(
            side_stream(device, purpose, low_priority=self.low_priority, high_priority=self.high_priority).cuda_stream
        )
        self.handle = next(_HANDLES)
        _TASKS[self.handle] = self

    def launch(self, anchor, inputs, outputs):
        """Traced: fork after ``anchor`` (read only) and the inputs' producers; run the task on the side stream."""
        _check_disjoint(anchor, inputs, outputs)
        _launch(anchor, list(inputs), list(outputs), self.handle, self.stream_handle)
        return outputs

    def join(self, dependency, inputs, outputs):
        """Traced: the main stream waits for this task; ``dependency`` (read only) pins the join after its producer."""
        _check_disjoint(dependency, inputs, outputs)
        _join(dependency, list(inputs), list(outputs), self.handle)
        return outputs

    def wait_on(self, target_stream_handle: int, dependency, outputs):
        """Traced: ``target_stream_handle`` waits for this task's completion event without stalling main stream."""
        _check_disjoint(dependency, (), outputs)
        _wait_on(dependency, list(outputs), self.handle, target_stream_handle)
        return outputs


def register(run, purpose, device, *, low_priority: bool = False, high_priority: bool = False):
    return Task(run, purpose, device, low_priority=low_priority, high_priority=high_priority)


def _check_disjoint(anchor, inputs, outputs):
    # A mutated operand may not alias another operand of the same call (functionalization); fail at trace time.
    seen = {}
    for role, group in (("anchor", (anchor,)), ("input", inputs), ("output", outputs)):
        for tensor in group:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"side-stream {role} must be a tensor")
            key = id(tensor)
            if key in seen and "output" in (seen[key], role):
                raise ValueError("a side-stream output may not also be passed as another operand")
            seen[key] = role


def _record(kind, handle):
    if TRACE is not None:
        TRACE.append((kind, handle, _TASKS[handle].purpose))


@torch.library.custom_op("flare::side_stream_launch", mutates_args=("outputs",))
def _launch(anchor: torch.Tensor, inputs: list[torch.Tensor], outputs: list[torch.Tensor],
            handle: int, stream: int) -> None:
    device = anchor.device
    task = _TASKS[handle]
    side = torch.cuda.ExternalStream(stream, device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    _record("launch", handle)
    with torch.cuda.stream(side):
        task.run(inputs, outputs)
        event = torch.cuda.Event()
        event.record(side)
    _EVENTS[handle] = event


@_launch.register_fake
def _fake_launch(anchor, inputs, outputs, handle, stream):
    pass


@torch.library.custom_op("flare::side_stream_join", mutates_args=("outputs",))
def _join(dependency: torch.Tensor, inputs: list[torch.Tensor], outputs: list[torch.Tensor], handle: int) -> None:
    event = _EVENTS.pop(handle, None)
    if event is None:
        raise RuntimeError("side-stream join without a preceding launch of the same task")
    _record("join", handle)
    torch.cuda.current_stream(dependency.device).wait_event(event)


@_join.register_fake
def _fake_join(dependency, inputs, outputs, handle):
    pass


@torch.library.custom_op("flare::side_stream_wait_on", mutates_args=("outputs",))
def _wait_on(dependency: torch.Tensor, outputs: list[torch.Tensor], handle: int, target_stream: int) -> None:
    event = _EVENTS.get(handle)
    if event is None:
        raise RuntimeError("side-stream wait_on without a preceding launch of the same task")
    _record("wait_on", handle)
    if target_stream != 0 and dependency.is_cuda:
        torch.cuda.ExternalStream(target_stream, device=dependency.device).wait_event(event)


@_wait_on.register_fake
def _fake_wait_on(dependency, outputs, handle, target_stream):
    pass
