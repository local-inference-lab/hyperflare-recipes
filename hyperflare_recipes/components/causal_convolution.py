# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed causal depthwise convolutions with explicit raw-history snapshots."""

import torch
import triton
import triton.language as tl

from ignition.preparation.tensor_metadata import record_numeric_tensor


@triton.jit
def _forward(X, Weight, Dynamic, History, Requests, Positions, QueryStarts, Slots, Y, Previous,
             TOKENS: tl.constexpr, SEQS: tl.constexpr, CHANNELS: tl.constexpr, WIDTH: tl.constexpr,
             XS: tl.constexpr, WS0: tl.constexpr, WS1: tl.constexpr,
             DS0: tl.constexpr, DS1: tl.constexpr, DS2: tl.constexpr,
             HS0: tl.constexpr, HS1: tl.constexpr, DYNAMIC: tl.constexpr,
             GROUP: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    column_live = channel < CHANNELS
    if row < SEQS:
        slot = tl.load(Slots + row).to(tl.int64)
        for lag in tl.static_range(WIDTH - 1):
            value = tl.load(History + slot * HS0 + lag * HS1 + channel,
                            column_live, other=0)
            tl.store(Previous + (row * (WIDTH - 1) + lag) * CHANNELS + channel,
                     value, column_live)
    if row < TOKENS:
        request = tl.load(Requests + row).to(tl.int32)
        position = tl.load(Positions + row)
        live = (position >= 0) & (request >= 0) & (request < SEQS)
        begin = tl.load(QueryStarts + request, live, other=0)
        slot = tl.load(Slots + request, live, other=0).to(tl.int64)
        current = tl.load(X + row.to(tl.int64) * XS + channel, column_live & live, other=0).to(tl.float32)
        total = tl.full((BLOCK,), 0., tl.float32)
        for tap in tl.static_range(WIDTH):
            lag = tap if DYNAMIC else WIDTH - 1 - tap
            relative = row - begin - lag
            from_batch = relative >= 0
            valid = live & (position - lag >= 0)
            value = tl.load(X + (row.to(tl.int64) - lag) * XS + channel,
                            column_live & valid & from_batch, other=0).to(tl.float32)
            old = tl.load(History + slot * HS0 + (WIDTH - 1 + relative) * HS1 + channel,
                          column_live & valid & ~from_batch, other=0).to(tl.float32)
            value = tl.where(from_batch, value, old)
            if DYNAMIC:
                weight = tl.load(Weight + tap * WS0 + channel * WS1, column_live, other=0).to(tl.float32)
                delta = tl.load(Dynamic + row.to(tl.int64) * DS0 + (channel // GROUP) * DS1 + tap * DS2,
                                column_live & live, other=0).to(tl.float32)
                weight = weight + delta
            else:
                weight = tl.load(Weight + channel * WS0 + tap * WS1, column_live, other=0).to(tl.float32)
            product = value * weight
            if tap == 0:
                total = product
            else:
                total = total + product
        result = (total + current) * SCALE
        tl.store(Y + row.to(tl.int64) * CHANNELS + channel, tl.where(live, result, 0.), column_live)


@triton.jit
def _commit(Previous, X, Starts, QueryStarts, Slots, Counts, History,
            TOKENS: tl.constexpr, CHANNELS: tl.constexpr, LENGTH: tl.constexpr,
            XS: tl.constexpr, HS0: tl.constexpr, HS1: tl.constexpr, BLOCK: tl.constexpr):
    request = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(Counts + request)
    slot = tl.load(Slots + request).to(tl.int64)
    live = (count > 0) & (slot >= 0)
    start = tl.load(Starts + request)
    begin = tl.load(QueryStarts + request)
    for lag in tl.static_range(LENGTH):
        relative = count - LENGTH + lag
        token = begin + relative
        from_batch = relative >= 0
        value = tl.load(X + token.to(tl.int64) * XS + channel,
                        (channel < CHANNELS) & live & from_batch & (token < TOKENS), other=0)
        old = tl.load(Previous + (request * LENGTH + LENGTH + relative) * CHANNELS + channel,
                      (channel < CHANNELS) & live & ~from_batch, other=0)
        value = tl.where(start + relative >= 0, tl.where(from_batch, value, old), 0.)
        tl.store(History + slot * HS0 + lag * HS1 + channel, value, (channel < CHANNELS) & live)


@triton.jit
def _forward_commit(X, Weight, Dynamic, History, Requests, Positions, Starts, Slots, Counts, Y,
                    TOKENS: tl.constexpr, SEQS: tl.constexpr, CHANNELS: tl.constexpr,
                    XS: tl.constexpr, WS0: tl.constexpr, WS1: tl.constexpr,
                    DS0: tl.constexpr, DS1: tl.constexpr, DS2: tl.constexpr,
                    HS0: tl.constexpr, HS1: tl.constexpr, DYNAMIC: tl.constexpr,
                    GROUP: tl.constexpr, SCALE: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    row = tile * ROWS + tl.arange(0, ROWS)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if SEQS == 1:
        # The first tile owns all three history-dependent outputs and the history write.
        request = 0
        begin = 0
        owner = tile == 0
        present = True
    else:
        # One packed token per live request. Padded tokens own no slot, even if Requests aliases one.
        request = tl.load(Requests + tile).to(tl.int32)
        present = (tl.load(Positions + tile) >= 0) & (request >= 0) & (request < SEQS)
        owner = present
        begin = tile
    slot = tl.load(Slots + request, present, other=0).to(tl.int64)
    count = tl.load(Counts + request, present, other=0)
    start = tl.load(Starts + request, present, other=0)
    pos = tl.load(Positions + row, row < TOKENS, other=-1)
    rel = row - begin
    live = (pos >= 0) & (rel < count) & present & (slot >= 0)
    cols = c < CHANNELS
    offset = row.to(tl.int64)[:, None] * XS + c[None, :]
    current = tl.load(X + offset, live[:, None] & cols[None, :], other=0).to(tl.float32)
    total = tl.full((ROWS, BLOCK), 0., tl.float32)
    for tap in tl.static_range(4):
        lag = tap if DYNAMIC else 3 - tap
        if lag == 0:
            value = current
        else:
            valid = live & (pos >= lag)
            batch = rel >= lag
            value = tl.load(X + offset - lag * XS, (valid & batch)[:, None] & cols[None, :], other=0)
            prior = tl.load(History + slot * HS0 + (3 + rel - lag)[:, None] * HS1 + c[None, :],
                            (valid & ~batch)[:, None] & cols[None, :], other=0)
            value = tl.where(batch[:, None], value, prior).to(tl.float32)
        if DYNAMIC:
            base = tl.load(Weight + tap * WS0 + c * WS1, cols, other=0).to(tl.float32)
            delta = tl.load(Dynamic + row.to(tl.int64)[:, None] * DS0 + (c // GROUP)[None, :] * DS1 + tap * DS2,
                            live[:, None] & cols[None, :], other=0).to(tl.float32)
            weight = base[None, :] + delta
        else:
            weight = tl.load(Weight + c * WS0 + tap * WS1, cols, other=0).to(tl.float32)[None, :]
        product = value * weight
        total = product if tap == 0 else total + product
    tl.store(Y + row.to(tl.int64)[:, None] * CHANNELS + c[None, :],
             tl.where(live[:, None], (total + current) * SCALE, 0.), (row < TOKENS)[:, None] & cols[None, :])
    if owner & (count > 0) & (slot >= 0):
        h = tl.arange(0, 4)
        tail = count - 3 + h
        mask = (h < 3)[:, None] & cols[None, :]
        new = tl.load(X + (begin + tail).to(tl.int64)[:, None] * XS + c[None, :],
                      mask & (tail >= 0)[:, None], other=0)
        old = tl.load(History + slot * HS0 + (3 + tail)[:, None] * HS1 + c[None, :],
                      mask & (tail < 0)[:, None], other=0)
        updated = tl.where((start + tail >= 0)[:, None], tl.where((tail >= 0)[:, None], new, old), 0.)
        # Finish every lane's old-history reads before reusing this request/channel slice.
        tl.debug_barrier()
        tl.store(History + slot * HS0 + h[:, None] * HS1 + c[None, :], updated, mask)


class PreparedCausalConvolution:
    """Residual-scaled convolution and accepted-prefix raw-history commits.

    Static weights are ``[channels, 1, W]`` or ``[channels, W]`` in oldest-first
    order. With positive ``dynamic_heads``, weights are ``[W, channels]`` in
    current-first order, and calls supply BF16 ``[tokens, heads, W]`` additive
    coefficients. Multiplication and ordered accumulation use FP32 without FMA;
    only the output rounds to BF16. The residual scales are ``1/sqrt(W+1)`` and
    ``1/sqrt(2W+1)`` respectively.

    History is BF16 ``[slots, W-1, channels]``, oldest first, with a possibly
    padded slot stride. Forward returns an independent history snapshot and
    leaves persistent history unchanged. Retain that snapshot and the raw input
    until ``commit`` consumes the accepted counts. Active destination slots must
    be unique. With ``commit=True`` forward commits all live inputs and returns
    no snapshot. Verification uses a separate accepted-count commit.
    """

    def __init__(self, weight, history, *, dynamic_heads=0):
        if (type(dynamic_heads) is not int or dynamic_heads < 0 or weight.device.type != "cuda"
                or history.device != weight.device or weight.dtype not in (torch.bfloat16, torch.float32)
                or history.dtype != torch.bfloat16 or history.ndim != 3
                or min(history.shape) <= 0 or history.stride(2) != 1 or history.stride(1) != history.shape[2]
                or history.stride(0) < history.shape[1] * history.shape[2]):
            raise ValueError("causal convolution requires CUDA FP32/BF16 weights and dense BF16 history rows")
        self.channels = history.shape[2]
        self.width = history.shape[1] + 1
        if dynamic_heads:
            if weight.shape != (self.width, self.channels) or self.channels % dynamic_heads:
                raise ValueError("dynamic convolution weights and head groups must match history geometry")
        else:
            if weight.shape not in ((self.channels, self.width), (self.channels, 1, self.width)):
                raise ValueError("static convolution weights must match history channels and width")
            weight = weight.view(self.channels, self.width)
        self.weight, self.history, self.dynamic_heads = weight, history, dynamic_heads
        self.scale = (self.width * (2 if dynamic_heads else 1) + 1) ** -.5
        self.fuse_commit = (
            self.width == 4
            and weight.device.type == "cuda"
            and torch.cuda.get_device_capability(weight.device) in ((12, 0), (12, 1))
        )
        record_numeric_tensor(weight)

    def _source(self, source):
        if (source.ndim != 2 or source.shape[1] != self.channels or source.dtype != torch.bfloat16
                or source.device != self.history.device or source.stride(1) != 1 or source.stride(0) < self.channels):
            raise ValueError("causal convolution input requires BF16 token rows with contiguous channels")

    def __call__(self, source, metadata, *, dynamic=None, commit=False):
        self._source(source)
        if self.dynamic_heads:
            if (dynamic is None or dynamic.shape != (source.shape[0], self.dynamic_heads, self.width)
                    or dynamic.dtype != torch.bfloat16 or dynamic.device != source.device):
                raise ValueError("dynamic convolution requires matching BF16 per-head tap coefficients")
            ds = dynamic.stride()
        else:
            if dynamic is not None:
                raise ValueError("static convolution does not consume dynamic tap coefficients")
            ds = (0, 0, 0)
        tokens, requests = source.shape[0], metadata.state_rows.numel()
        output = torch.empty_like(source, memory_format=torch.contiguous_format)
        if commit and self.fuse_commit and (requests == 1 or metadata.max_query_tokens == 1):
            rows, block = (8, 64) if requests == 1 and tokens > 1 else (1, 128)
            torch.library.wrap_triton(_forward_commit)[(triton.cdiv(tokens, rows), triton.cdiv(self.channels, block))](
                source, self.weight, dynamic, self.history, metadata.requests, metadata.positions, metadata.starts,
                metadata.state_rows, metadata.lengths, output, tokens, requests, self.channels, source.stride(0),
                *self.weight.stride(), *ds, self.history.stride(0), self.history.stride(1), bool(self.dynamic_heads),
                self.channels // self.dynamic_heads if self.dynamic_heads else 1, self.scale, rows, block,
                enable_fp_fusion=False)
            return output, None
        previous = torch.empty((requests, self.width - 1, self.channels), dtype=source.dtype, device=source.device)
        torch.library.wrap_triton(_forward)[(max(tokens, requests), triton.cdiv(self.channels, 128))](
            source, self.weight, dynamic, self.history, metadata.requests, metadata.positions,
            metadata.query_start_loc, metadata.state_rows, output, previous,
            tokens, requests, self.channels, self.width, source.stride(0), *self.weight.stride(),
            *ds, self.history.stride(0), self.history.stride(1), bool(self.dynamic_heads),
            self.channels // self.dynamic_heads if self.dynamic_heads else 1, self.scale, 128,
            enable_fp_fusion=False)
        if commit:
            self.commit(previous, source, metadata)
            return output, None
        return output, previous

    def commit(self, previous, source, metadata, *, counts=None):
        """Commit raw inputs through each request's accepted count; zero counts preserve bytes."""
        self._source(source)
        if (previous.shape != (metadata.state_rows.numel(), self.width - 1, self.channels)
                or previous.dtype != torch.bfloat16 or previous.device != source.device or not previous.is_contiguous()):
            raise ValueError("convolution commit requires its matching contiguous raw-history snapshot")
        counts = metadata.lengths if counts is None else counts
        if (counts.shape != metadata.state_rows.shape or counts.device != source.device
                or counts.dtype not in (torch.int32, torch.int64) or not counts.is_contiguous()):
            raise ValueError("convolution commit counts must match the request rows")
        torch.library.wrap_triton(_commit)[(counts.numel(), triton.cdiv(self.channels, 128))](
            previous, source, metadata.starts, metadata.query_start_loc, metadata.state_rows, counts, self.history,
            source.shape[0], self.channels, self.width - 1, source.stride(0),
            self.history.stride(0), self.history.stride(1), 128, enable_fp_fusion=False)
