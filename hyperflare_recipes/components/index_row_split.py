# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Rank-symmetric indexer row split for long prefill chunks.

Each rank runs the sparse-attention indexer over a contiguous share of 128-row
selector blocks and exchanges the int32 winners via the FP32 vocabulary
all-gather channel so every rank recovers the full ``[rows, 512]`` selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Default prefill capacities split when indexer row-splitting is requested.
ROW_SPLIT_DEFAULT = (3072, 3584, 4096)
# DS41 index_topk: winners per row.
SELECTED_WIDTH = 512
# Rows per selector launch.
BLOCK_ROWS = 128


@dataclass(frozen=True)
class RowSplit:
    """Contiguous uneven ownership of a chunk's 128-row selector blocks."""

    capacity: int
    world: int
    block_rows: int = BLOCK_ROWS

    def __post_init__(self):
        if (
            type(self.capacity) is not int
            or type(self.world) is not int
            or type(self.block_rows) is not int
            or self.capacity <= 0
            or self.world < 2
            or self.block_rows <= 0
        ):
            raise ValueError("an indexer row split needs a positive capacity, two or more ranks and positive blocks")
        if self.capacity % self.block_rows:
            raise ValueError(
                f"an indexer row split needs whole {self.block_rows}-row selector blocks (capacity {self.capacity})"
            )
        if self.blocks < self.world:
            raise ValueError(
                f"an indexer row split of {self.capacity} rows has fewer {self.block_rows}-row blocks "
                f"than {self.world} ranks"
            )

    @property
    def blocks(self) -> int:
        return self.capacity // self.block_rows

    def owned_blocks(self, rank: int) -> range:
        """Blocks whose winners this rank publishes."""
        if type(rank) is not int or not 0 <= rank < self.world:
            raise ValueError("rank outside the row split's world")
        base, extra = divmod(self.blocks, self.world)
        first = rank * base + min(rank, extra)
        return range(first, first + base + (rank < extra))

    def rows(self, rank: int) -> tuple[int, int]:
        """[first, last) chunk rows this rank owns."""
        owned = self.owned_blocks(rank)
        return owned.start * self.block_rows, owned.stop * self.block_rows

    def row_counts(self) -> tuple[int, ...]:
        return tuple(last - first for first, last in map(self.rows, range(self.world)))

    @property
    def window_blocks(self) -> int:
        """Selector launches per rank: the largest share, identical across ranks."""
        return -(-self.blocks // self.world)

    @property
    def window_rows_count(self) -> int:
        return self.window_blocks * self.block_rows

    def window_start(self, rank: int) -> int:
        """First block of this rank's window."""
        return min(self.owned_blocks(rank).start, self.blocks - self.window_blocks)

    def window_offsets(self) -> tuple[int, ...]:
        """Per rank: rows from the start of its window to its first owned row."""
        return tuple(
            (self.owned_blocks(rank).start - self.window_start(rank)) * self.block_rows
            for rank in range(self.world)
        )

    def window_rows(self, rank: int, device=None) -> torch.Tensor:
        """Chunk row ids [window_rows_count] int64 of this rank's window."""
        first = self.window_start(rank) * self.block_rows
        return torch.arange(first, first + self.window_rows_count, dtype=torch.int64, device=device)

    @property
    def max_rows(self) -> int:
        return max(self.row_counts())


@dataclass(frozen=True)
class ExchangeLayout:
    """How one rank's window of winners rides a column gather of ``lanes`` BF16 lanes per rank and row."""

    split: RowSplit
    lanes: int
    width: int = SELECTED_WIDTH
    check: bool = False

    def __post_init__(self):
        if type(self.lanes) is not int or self.lanes <= 0 or self.lanes % 2:
            raise ValueError("an index exchange needs a positive, even lane count per rank (int32 = two BF16 lanes)")

    @property
    def check_words(self) -> int:
        return self.split.window_rows_count if self.check else 0

    @property
    def channel_rows(self) -> int:
        return -(-(self.split.window_rows_count * self.width + self.check_words) * 2 // self.lanes)

    @property
    def payload_bytes(self) -> int:
        return self.channel_rows * self.lanes * 2


def channel_lanes(world: int, vocabulary: int = 129280) -> int:
    """BF16 lanes per rank and row of the FP32 vocabulary all-gather channel."""
    from hyperflare_recipes.components.parallel import TensorParallelShard

    first, last = TensorParallelShard(0, world).padded_partition(vocabulary, alignment=64)
    return (last - first) * 2


def exchange_rows(capacities, world: int, *, lanes: int | None = None, check: bool = False) -> int:
    """Channel rows the widest split capacity needs (0 when nothing is split)."""
    lanes = channel_lanes(world) if lanes is None else lanes
    return max(
        (ExchangeLayout(RowSplit(capacity, world), lanes, check=check).channel_rows for capacity in capacities),
        default=0,
    )


def split_capacities(requested, prefill_capacities, *, chunk) -> tuple[int, ...]:
    """Return sorted prefill capacities that split indexer rows, validating membership."""
    if not requested:
        return ()
    missing = [capacity for capacity in requested if capacity not in prefill_capacities]
    if missing:
        raise ValueError(
            f"index_row_split {','.join(map(str, requested))}: "
            f"{','.join(map(str, missing))} not captured prefill capacities "
            f"(ladder {','.join(map(str, prefill_capacities))} for chunk {chunk})"
        )
    return tuple(sorted(requested))


_CHECK_MODULUS = 2**31 - 1


def row_checksums(rows: torch.Tensor) -> torch.Tensor:
    """[n, width] int32 -> [n] int32 position-weighted checksums (traceable; integer-exact)."""
    weights = torch.arange(1, 2 * rows.shape[1], 2, dtype=torch.int64, device=rows.device)
    unsigned = rows.to(torch.int64) & 0xFFFFFFFF
    return torch.remainder((unsigned * weights).sum(dim=1), _CHECK_MODULUS).to(torch.int32)


def pack(window: torch.Tensor, layout: ExchangeLayout) -> torch.Tensor:
    """Pack a rank's [window_rows_count, 512] int32 winners into [channel_rows, lanes / 2] int32."""
    rows = layout.split.window_rows_count
    if window.dtype != torch.int32 or tuple(window.shape) != (rows, layout.width):
        raise ValueError(
            f"an index exchange packs [{rows}, {layout.width}] int32 winners, "
            f"not {tuple(window.shape)} {window.dtype}"
        )
    columns = layout.lanes // 2
    flat = window.reshape(-1)
    parts = (flat, row_checksums(window)) if layout.check else (flat,)
    used = flat.numel() + layout.check_words
    padding = flat.new_full((layout.channel_rows * columns - used,), -1)
    return torch.cat((*parts, padding)).view(layout.channel_rows, columns)


def unpack(gathered: torch.Tensor, layout: ExchangeLayout) -> torch.Tensor:
    """Unpack [channel_rows, world * lanes / 2] int32 -> [capacity, 512] int32."""
    split, rows, columns = layout.split, layout.channel_rows, layout.lanes // 2
    if gathered.dtype != torch.int32 or tuple(gathered.shape) != (rows, split.world * columns):
        raise ValueError("an index exchange unpacks [channel_rows, world * lanes / 2] int32")
    parts = []
    for rank, (count, offset) in enumerate(zip(split.row_counts(), split.window_offsets(), strict=True)):
        partition = gathered[:, rank * columns : (rank + 1) * columns].reshape(-1)
        parts.append(partition[offset * layout.width : (offset + count) * layout.width].view(count, layout.width))
    result = torch.cat(parts)
    if gathered.is_cuda:
        from ignition.preparation import compilation as _compilation  # noqa: F401

        return torch.ops.flare.snapshot(result)
    return result


def emulate_gather(partitions) -> torch.Tensor:
    """CPU stand-in for the channel's column gather."""
    return torch.cat(tuple(partitions), dim=1)


@torch.library.custom_op("flare::index_row_exchange", mutates_args=("output",))
def _exchange(source: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    """Column gather of int32 partitions through a PreparedAllGather BF16 channel."""
    from hyperflare_recipes.components import collectives

    collectives._gather_columns(source.view(torch.bfloat16), output.view(torch.bfloat16), handle)


@_exchange.register_fake
def _exchange_fake(source, output, handle):
    pass


@dataclass(frozen=True)
class IndexRowSplitContext:
    """Geometry and channel passed to full-row prefill layers when indexer rows are split."""

    split: RowSplit
    rank: int
    runtime: object
    coordinator: object
    examples: dict | None = None
    check: bool = False

    def layout(self, lanes: int) -> ExchangeLayout:
        return ExchangeLayout(self.split, lanes, check=self.check)


CONTEXT_VARIANT_MARK = "-split-ctx"


def context_variant_name(base: str, min_context: int) -> str:
    if CONTEXT_VARIANT_MARK in base or min_context <= 0:
        raise ValueError(f"no context variant of {base!r} at {min_context}")
    return f"{base}{CONTEXT_VARIANT_MARK}{min_context}"


def parse_context_variant(name: str) -> tuple[str, int] | None:
    base, mark, tail = name.rpartition(CONTEXT_VARIANT_MARK)
    if not mark or not base or not tail.isdigit() or int(tail) <= 0:
        return None
    return base, int(tail)


def split_variants(
    index_row_split: tuple[int, ...] = (),
    *,
    mode: str,
    capacity: int,
    scoring,
    world: int,
    min_context: int | None = None,
    variant_graphs: tuple[str, ...] | None = None,
    graph: str = "prefill",
) -> tuple[bool | None, ...]:
    """Return the split variants a prefill capacity builds: ``(None,)``, ``(False,)``, or ``(False, True)``."""
    listed = (
        mode == "prefill"
        and scoring is None
        and bool(index_row_split)
        and capacity in index_row_split
        and world >= 2
    )
    if listed and min_context is not None:
        if variant_graphs is None or graph in variant_graphs or (graph == "prefill" and "encoder_prefill" in variant_graphs):
            return (False, True)
        return (False,)
    return (None,)


def prefill_split_context(
    *,
    mode: str,
    capacity: int,
    scoring,
    shard,
    runtime,
    coordinator,
    index_row_split: tuple[int, ...] = (),
    min_context: int | None = None,
    examples=None,
    variant: bool | None = None,
    check: bool = False,
) -> IndexRowSplitContext | None:
    """Return an :class:`IndexRowSplitContext` for full-row prefill layers when indexer rows are split, else ``None``."""
    if (
        mode != "prefill"
        or scoring is not None
        or not index_row_split
        or capacity not in index_row_split
        or shard.world_size < 2
    ):
        if variant:
            raise ValueError(f"no indexer row split for a {mode} graph of {capacity} rows")
        return None
    if variant is False or (variant is None and min_context is not None):
        return None
    return IndexRowSplitContext(
        RowSplit(capacity, shard.world_size),
        shard.rank,
        runtime,
        coordinator,
        examples,
        check=check,
    )


class PreparedIndexExchange:
    """Per-rank window gather and vocabulary-channel all-gather of indexer winners."""

    def __init__(self, context: IndexRowSplitContext, device, *, session, name, layer=0):
        from hyperflare_recipes.components.collectives import PreparedAllGather, _roce
        from ignition.preparation.examples import declaration_tensor
        from ignition.preparation.persistent import persistent_copy

        runtime = context.runtime
        if runtime is None or _roce(runtime):
            raise ValueError("the indexer row split exchanges over a single-host PCIe vocabulary channel")
        if runtime.world_size != context.split.world:
            raise ValueError("the indexer row split's world must match the vocabulary channel's")
        lanes = runtime.heads_per_rank * runtime.query_head_dim
        self.layout = context.layout(lanes)
        rows = self.layout.channel_rows
        if rows > runtime.max_batch_size:
            raise ValueError(
                f"the indexer row split needs {rows} vocabulary channel rows, the channel has "
                f"{runtime.max_batch_size}"
            )
        self.first_block = context.split.window_start(context.rank)
        self.window_blocks = context.split.window_blocks
        self.first_row = self.first_block * context.split.block_rows
        self.window_rows_count = context.split.window_rows_count
        self.rows = persistent_copy(context.split.window_rows(context.rank, device=device))
        self.blocks = persistent_copy(
            torch.arange(self.first_block, self.first_block + self.window_blocks, dtype=torch.int64, device=device)
        )
        send = declaration_tensor(
            context.examples, "attention.index_exchange_send", (rows, lanes // 2), torch.int32, device
        )
        receive = declaration_tensor(
            context.examples,
            "attention.index_exchange_receive",
            (rows, lanes // 2 * context.split.world),
            torch.int32,
            device,
        )
        self.gather = PreparedAllGather(
            send.view(torch.bfloat16),
            receive.view(torch.bfloat16),
            runtime=runtime,
            session=session,
            coordinator=context.coordinator,
            name=name,
        )
        self.receive_shape = tuple(receive.shape)
        self.layer, self.lanes = layer, lanes

    def functional(self, *, session):
        self.gather.functional(session=session)
        return self

    def window(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.stride(0) == 0:
            return tensor[: self.rows.shape[0]]
        return tensor.index_select(0, self.rows)

    def window_encoded_bases(self, bases):
        values, scale_rows, scale_mma = bases
        return (
            values.index_select(0, self.rows),
            scale_rows.index_select(1, self.rows),
            scale_mma.index_select(1, self.blocks),
        )

    def window_slice(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor[self.first_row : self.first_row + self.window_rows_count]

    def window_encoded_bases_slice(self, bases):
        values, scale_rows, scale_mma = bases
        r0, r1 = self.first_row, self.first_row + self.window_rows_count
        b0, b1 = self.first_block, self.first_block + self.window_blocks
        return (values[r0:r1], scale_rows[0, r0:r1].unsqueeze(0), scale_mma[0, b0:b1].unsqueeze(0))

    def __call__(self, window: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        del lengths
        source = pack(window, self.layout)
        output = torch.empty(self.receive_shape, dtype=torch.int32, device=window.device)
        _exchange(source, output, self.gather.handle)
        return unpack(output, self.layout)
