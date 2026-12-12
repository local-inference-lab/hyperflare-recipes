# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""The fused decode-visit preparation: bit-exact equivalence, serialization and one captured node.

`PreparedDecodeVisit` replaces the per-visit Inductor chain of a decode layer
visit — the relative-logit matmul, the cache slots and ring page table, and the
FP32 copy of the row sinks — with one launch. These tests pin the claims the
recipe relies on:

* every output tensor of the fused launch is bit-identical to the eager
  expression the recipe runs without it, for a sliding loop layer (ring) and a
  global layer (paged), for one and for several requests, for signed and
  wrapped positions, and for a relative-row buffer whose rows are a column
  slice of a wider projection result;
* a captured graph of one visit's preparation holds one node with the fused
  launch instead of the five the eager chain captures;
* the prepared visit rejects a declaration, a device, a row order and a
  contraction stride the launch cannot read;
* the prepared visit survives pickling and AOT export: the launch handle is not
  serialized, and the first eager call after unpickling prepares it again;
* a decode-mode `PreparedAttention` of this repository's recipe runs the fused
  visit and produces the same attended output as the same module without it.

The eager node count is an upper bound, not the compiled forward's count: the
eager form captures one node per ATen kernel, while the compiled forward lowers
the same expressions into Triton kernels, several of which fold together.
"""

import os
import pickle
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

pytestmark = pytest.mark.skipif(os.getenv("FLARE_RUN_CUDA_TESTS") != "1",
                                reason="requires an explicitly assigned CUDA device")

PAGE_TOKENS = 128
HEADS = 24
EXTENT = 1024
RANK = 16


def _device():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    return torch.device("cuda:0")


def _metadata(tokens, device, *, ring, seed=0):
    """One visit's live request rows with signed and wrapped positions."""
    generator = torch.Generator(device=device).manual_seed(seed)
    starts = torch.randint(0, ring, (tokens,), generator=generator, device=device, dtype=torch.int64)
    lengths = torch.randint(1, 7, (tokens,), generator=generator, device=device, dtype=torch.int32)
    positions = starts + torch.randint(0, 3, (tokens,), generator=generator, device=device)
    if tokens > 2:
        positions[1] = -1
        positions[2] = ring + 3
    if tokens > 3:
        lengths[3] = 0
        positions[3] = -1
    return SimpleNamespace(
        lengths=lengths,
        starts=starts,
        state_rows=torch.arange(tokens, dtype=torch.int64, device=device) * 3,
        requests=torch.arange(tokens, dtype=torch.int64, device=device),
        positions=positions,
        token_page_table=torch.zeros((tokens, 1), dtype=torch.int64, device=device),
    )


def _relative(tokens, device, *, strided, heads=HEADS):
    """The visit's relative rows, contiguous or as a column slice of a wider buffer."""
    generator = torch.Generator(device=device).manual_seed(11)
    if not strided:
        return torch.randn((tokens, heads, RANK), generator=generator, device=device,
                           dtype=torch.bfloat16)
    buffer = torch.randn((tokens, heads, 2 * RANK), generator=generator, device=device,
                         dtype=torch.bfloat16)
    return buffer[:, :, RANK:]


SINK_OFFSET = 3 * HEADS


def _sink_source(tokens, device, heads=HEADS):
    """The visit's projection result, whose columns from 3*heads hold the sinks."""
    generator = torch.Generator(device=device).manual_seed(13)
    return torch.randn((tokens, 4 * heads), generator=generator, device=device,
                       dtype=torch.bfloat16)


def _sink_columns(source, offset=SINK_OFFSET, heads=HEADS):
    """The sink columns of a projection result, as the eager expression slices them."""
    return source[:, offset:offset + heads]


def _prepared(tokens, device, *, local, ring, window, row_pages, metadata, heads=HEADS):
    from hyperflare_recipes.components.decode_visit import PreparedDecodeVisit

    sink_offset = 3 * heads
    prepared = PreparedDecodeVisit.prepare(
        tokens=tokens, heads=heads, extent=EXTENT, ring=ring, window=window,
        row_pages=row_pages, requests=tokens, local=local, sink_offset=sink_offset,
        device=device)
    if prepared is None:
        pytest.skip("the fused decode visit does not cover this geometry")
    return prepared.warm(
        relative=_relative(tokens, device, strided=False, heads=heads),
        projection=torch.zeros((RANK, EXTENT), dtype=torch.bfloat16, device=device),
        positions=metadata.positions, state_rows=metadata.state_rows,
        requests=metadata.requests, starts=metadata.starts, lengths=metadata.lengths,
        token_pages=metadata.token_page_table,
        sink=torch.zeros((tokens, 4 * heads), dtype=torch.bfloat16, device=device))


def _eager_visit(relative, projection, sink_source, metadata, *, local, ring, window, row_pages,
                 sink_offset=None):
    """The eager expressions the recipe runs without the fused launch."""
    from hyperflare_recipes.recipes.inkling2.attention import ring_slots, rotated_ring, _page_slots

    heads = relative.shape[1]
    if sink_offset is None:
        sink_offset = 3 * heads

    if local:
        slots = ring_slots(metadata.positions, metadata.state_rows[metadata.requests],
                           ring, row_pages)
        pages, lengths = rotated_ring(metadata, ring, window, row_pages)
    else:
        slots = _page_slots(metadata)
        pages = metadata.page_table
        lengths = torch.where(metadata.lengths > 0, metadata.starts + metadata.lengths, 0).int()
    tokens = relative.shape[0]
    bias = relative.reshape(tokens * heads, RANK) @ projection
    sink = _sink_columns(sink_source, sink_offset, heads=heads).to(
        dtype=torch.float32, memory_format=torch.contiguous_format)
    return bias, slots, pages, lengths, sink


def _engine_artifacts(relative, projection, sink_source, metadata, *, local, ring, window,
                      row_pages, prepared):
    """Run the eager chain and the prepared visit on one visit and return both results."""
    from hyperflare_recipes.recipes.inkling2.attention import _page_slots

    if local:
        expected_slots = _eager_ring_slots(metadata, ring, row_pages)
        expected_pages, expected_lengths = _eager_ring_pages(metadata, ring, window, row_pages)
    else:
        expected_slots = _page_slots(metadata)
        expected_lengths = torch.where(metadata.lengths > 0, metadata.starts + metadata.lengths,
                                       0).int()
        expected_pages = None
    tokens, heads = relative.shape[0], relative.shape[1]
    expected_bias = relative.reshape(tokens * heads, RANK) @ projection
    expected_sink = _sink_columns(sink_source, offset=3 * heads, heads=heads).to(
        dtype=torch.float32, memory_format=torch.contiguous_format)
    bias, slots, pages, lengths, sink = prepared(
        relative, projection, sink_source, metadata.positions, metadata.state_rows,
        metadata.requests, metadata.starts, metadata.lengths, metadata.token_page_table)
    torch.cuda.synchronize()
    return (expected_bias, expected_slots, expected_pages, expected_lengths, expected_sink,
            bias, slots, pages, lengths, sink)


def _eager_ring_slots(metadata, ring, row_pages):
    from hyperflare_recipes.recipes.inkling2.attention import ring_slots

    return ring_slots(metadata.positions, metadata.state_rows[metadata.requests], ring, row_pages)


def _eager_ring_pages(metadata, ring, window, row_pages):
    from hyperflare_recipes.recipes.inkling2.attention import rotated_ring

    return rotated_ring(metadata, ring, window, row_pages)


def _strict_equal(actual, expected):
    return torch.equal(actual, expected)


@pytest.mark.parametrize("tokens,heads", [(1, 24), (2, 12), (4, 8)])
def test_ring_visit_is_bit_identical_to_the_eager_chain(tokens, heads):
    device = _device()
    ring, window, row_pages = 1152, 1024, 12
    metadata = _metadata(tokens, device, ring=ring, seed=tokens)
    prepared = _prepared(tokens, device, local=True, ring=ring, window=window,
                         row_pages=row_pages, metadata=metadata, heads=heads)
    relative = _relative(tokens, device, strided=False, heads=heads)
    projection = torch.randn((RANK, EXTENT), generator=torch.Generator(device=device).manual_seed(5),
                             device=device, dtype=torch.bfloat16)
    sink_source = _sink_source(tokens, device, heads=heads)
    expected_bias, expected_slots, expected_pages, expected_lengths, expected_sink, \
        bias, slots, pages, lengths, sink = _engine_artifacts(
            relative, projection, sink_source, metadata, local=True, ring=ring, window=window,
            row_pages=row_pages, prepared=prepared)
    assert _strict_equal(slots, expected_slots)
    assert _strict_equal(pages, expected_pages)
    assert _strict_equal(lengths, expected_lengths)
    assert _strict_equal(bias, expected_bias), _bias_difference(bias, expected_bias)
    assert _strict_equal(sink, expected_sink)


@pytest.mark.parametrize("tokens,heads", [(1, 24), (2, 12), (4, 8)])
def test_global_visit_is_bit_identical_to_the_eager_chain(tokens, heads):
    device = _device()
    ring, window = 1152, 1024
    metadata = _metadata(tokens, device, ring=ring, seed=17 + tokens)
    if tokens > 2:
        # Keep wrapped position inside the 9-page table for eager _page_slots comparison.
        metadata.positions[2] = 7 * 128 + 3
    generator = torch.Generator(device=device).manual_seed(29)
    live = torch.randint(0, 40, (1, 9), generator=generator, device=device, dtype=torch.int32)
    live[0, 0] = -1
    metadata.token_page_table = live.expand(tokens, -1).contiguous()
    metadata.page_table = live
    prepared = _prepared(tokens, device, local=False, ring=ring, window=window,
                         row_pages=0, metadata=metadata, heads=heads)
    relative = _relative(tokens, device, strided=True, heads=heads)
    projection = torch.randn((RANK, EXTENT), generator=torch.Generator(device=device).manual_seed(7),
                             device=device, dtype=torch.bfloat16)
    sink_source = _sink_source(tokens, device, heads=heads)
    expected_bias, expected_slots, _, expected_lengths, expected_sink, \
        bias, slots, fused_pages, lengths, sink = _engine_artifacts(
            relative, projection, sink_source, metadata, local=False, ring=ring, window=window,
            row_pages=0, prepared=prepared)
    assert _strict_equal(slots, expected_slots)
    assert _strict_equal(lengths, expected_lengths)
    assert _strict_equal(bias, expected_bias), _bias_difference(bias, expected_bias)
    assert _strict_equal(sink, expected_sink)
    assert fused_pages is None


def test_visit_rejects_a_mismatched_declaration():
    device = _device()
    ring, window, row_pages = 1152, 1024, 12
    metadata = _metadata(1, device, ring=ring, seed=5)
    prepared = _prepared(1, device, local=True, ring=ring, window=window, row_pages=row_pages,
                         metadata=metadata)
    relative = _relative(1, device, strided=False)
    projection = torch.zeros((RANK, EXTENT), dtype=torch.bfloat16, device=device)
    sink_source = _sink_source(1, device)
    with pytest.raises(ValueError, match="prepared for"):
        prepared(relative.to(torch.float32), projection, sink_source, metadata.positions,
                 metadata.state_rows, metadata.requests, metadata.starts, metadata.lengths,
                 metadata.token_page_table)


def test_visit_rejects_a_strided_metadata_row():
    """The kernel reads a one-dimensional argument as one contiguous row; a stride is rejected."""
    from hyperflare_recipes.components.decode_visit import PreparedDecodeVisit

    device = _device()
    heads, tokens, ring, window, row_pages = 8, 4, 1152, 1024, 12
    metadata = _metadata(tokens, device, ring=ring, seed=tokens)
    prepared = PreparedDecodeVisit.prepare(
        tokens=tokens, heads=heads, extent=EXTENT, ring=ring, window=window, row_pages=row_pages,
        requests=tokens, local=True, sink_offset=3 * heads, device=device)
    assert prepared is not None
    relative = torch.zeros((tokens, heads, RANK), dtype=torch.bfloat16, device=device)
    projection = torch.zeros((RANK, EXTENT), dtype=torch.bfloat16, device=device)
    sink_source = torch.zeros((tokens, 4 * heads), dtype=torch.bfloat16, device=device)
    prepared.warm(relative=relative, projection=projection, positions=metadata.positions,
                  state_rows=metadata.state_rows, requests=metadata.requests,
                  starts=metadata.starts, lengths=metadata.lengths,
                  token_pages=metadata.token_page_table, sink=sink_source)
    strided = torch.zeros(2 * tokens, dtype=torch.int64, device=device)[::2]
    strided.copy_(metadata.positions)
    assert not strided.is_contiguous()
    with pytest.raises(ValueError, match="contiguous row"):
        prepared(relative, projection, sink_source, strided, metadata.state_rows,
                 metadata.requests, metadata.starts, metadata.lengths,
                 metadata.token_page_table)


def test_visit_requires_one_projection_row_block():
    from hyperflare_recipes.components.decode_visit import PreparedDecodeVisit

    device = _device()
    def prepare(**overrides):
        arguments = dict(tokens=1, heads=HEADS, extent=EXTENT, ring=1152, window=1024,
                         row_pages=12, requests=1, local=True, sink_offset=SINK_OFFSET,
                         device=device)
        arguments.update(overrides)
        return PreparedDecodeVisit.prepare(**arguments)

    assert prepare() is not None
    assert prepare(tokens=4, requests=4) is None
    assert prepare(extent=EXTENT - 8) is None


@torch.no_grad()
def test_captured_visit_costs_one_node():
    device = _device()
    ring, window, row_pages = 1152, 1024, 12
    metadata = _metadata(1, device, ring=ring, seed=5)
    prepared = _prepared(1, device, local=True, ring=ring, window=window, row_pages=row_pages,
                         metadata=metadata)
    relative = _relative(1, device, strided=False)
    projection = torch.randn((RANK, EXTENT), generator=torch.Generator(device=device).manual_seed(3),
                             device=device, dtype=torch.bfloat16)
    sink_source = _sink_source(1, device)

    def eager():
        _eager_visit(relative, projection, sink_source, metadata, local=True, ring=ring,
                     window=window, row_pages=row_pages)

    def fused():
        prepared(relative, projection, sink_source, metadata.positions, metadata.state_rows,
                 metadata.requests, metadata.starts, metadata.lengths, metadata.token_page_table)

    stream = torch.cuda.Stream()
    for target in (eager, fused):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            target()
        torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    captured = {}
    for name, target in (("eager", eager), ("fused", fused)):
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            target()
        captured[name] = _nodes(graph)
    assert captured["eager"] >= 4
    assert captured["fused"] == 1


@torch.no_grad()
def test_visit_pickles_and_restores_its_launch():
    """Ignition serializes forwards for AOT workers; the launch handle is rebuilt on the next eager call."""
    device = _device()
    ring, window, row_pages = 1152, 1024, 12
    metadata = _metadata(1, device, ring=ring, seed=5)
    prepared = _prepared(1, device, local=True, ring=ring, window=window, row_pages=row_pages,
                         metadata=metadata)
    relative = _relative(1, device, strided=False)
    projection = torch.randn((RANK, EXTENT), generator=torch.Generator(device=device).manual_seed(5),
                             device=device, dtype=torch.bfloat16)
    sink_source = _sink_source(1, device)
    expected = _eager_visit(relative, projection, sink_source, metadata, local=True, ring=ring,
                            window=window, row_pages=row_pages)
    restored = pickle.loads(pickle.dumps(prepared))
    assert restored.compiled is None
    outputs = restored(relative, projection, sink_source, metadata.positions, metadata.state_rows,
                       metadata.requests, metadata.starts, metadata.lengths,
                       metadata.token_page_table)
    torch.cuda.synchronize()
    assert restored.compiled is not None
    for actual, want in zip(outputs, expected, strict=True):
        assert _strict_equal(actual, want)


class _VisitForward:
    """One visit's preparation as an exportable forward, with the visit and its operands as state."""

    def __init__(self, prepared, relative, projection, sink_source, metadata):
        self.prepared = prepared
        self.relative, self.projection, self.sink_source = relative, projection, sink_source
        self.metadata = metadata

    def __call__(self):
        m = self.metadata
        return self.prepared(self.relative, self.projection, self.sink_source, m.positions,
                             m.state_rows, m.requests, m.starts, m.lengths, m.token_page_table)


@torch.no_grad()
def test_visit_exports_a_compiled_function(tmp_path):
    """AOT export traces the launch instead of the prepared handle and reloads from a saved artifact."""
    from ignition.preparation.aot import aot_forward

    device = _device()
    ring, window, row_pages = 1152, 1024, 12
    metadata = _metadata(1, device, ring=ring, seed=5)
    prepared = _prepared(1, device, local=True, ring=ring, window=window, row_pages=row_pages,
                         metadata=metadata)
    relative = _relative(1, device, strided=False)
    projection = torch.randn((RANK, EXTENT), generator=torch.Generator(device=device).manual_seed(5),
                             device=device, dtype=torch.bfloat16)
    sink_source = _sink_source(1, device)
    expected = _eager_visit(relative, projection, sink_source, metadata, local=True, ring=ring,
                            window=window, row_pages=row_pages)
    owner = _VisitForward(prepared, relative, projection, sink_source, metadata)
    compiled = aot_forward(owner)
    for outputs in (compiled(owner), _saved_call(compiled, owner, tmp_path)):
        torch.cuda.synchronize()
        for actual, want in zip(outputs, expected, strict=True):
            assert _strict_equal(actual, want)


def _saved_call(compiled, owner, tmp_path):
    path = tmp_path / "decode-visit.bin"
    compiled.save_compiled_function(str(path))
    with path.open("rb") as source:
        restored = torch.compiler.load_compiled_function(source)
    return restored(owner)


@torch.no_grad()
@pytest.mark.parametrize("local", [True, False])
def test_decode_attention_matches_the_eager_route(local):
    """A decode-mode PreparedAttention runs the fused visit and attends the same output without it."""
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.decode_visit import PreparedDecodeVisit

    device = _device()
    with RecordedPreparationSession(device=device, checkpoint="inkling2-decode-visit",
                                    workload_schema="decode-attention",
                                    numerical_policy="default", autotune_effort="off") as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        fixture = _decode_fixture(device, local)
        fused = _decode_operation(fixture, session, arena, "attention.visit")
        with mock.patch.object(PreparedDecodeVisit, "prepare", return_value=None):
            eager = _decode_operation(fixture, session, arena, "attention.eager")
        session.tune()
        assert fused.visit is not None
        assert eager.visit is None
        fixture.reset()
        attended, partial, values = fused.attend(fixture.streams, fixture.metadata)
        visit = fused.visit(values["relative"], fused.weights.relative_projection,
                            values["sink_source"], fixture.metadata.positions, fixture.metadata.state_rows,
                            fixture.metadata.requests, fixture.metadata.starts,
                            fixture.metadata.lengths, fixture.metadata.token_page_table)
        expected = _eager_visit(values["relative"], fused.weights.relative_projection,
                                values["sink_source"], fixture.metadata, local=local,
                                ring=fixture.ring, window=fixture.window,
                                row_pages=fixture.row_pages, sink_offset=_sink_offset(fused))
        for actual, want in zip(visit, expected, strict=True):
            if not local and actual is None:
                # A global layer's visit keeps the metadata page table; the recipe
                # passes that table to the attention instead of a kernel output.
                assert want is fixture.metadata.page_table
                continue
            assert _strict_equal(actual, want)
        fixture.reset()
        eager_attended, eager_partial, eager_values = eager.attend(fixture.streams, fixture.metadata)
        torch.cuda.synchronize()
        assert _strict_equal(values["sink"], eager_values["sink"])
        assert _strict_equal(attended, eager_attended)
        assert _strict_equal(partial, eager_partial)


@torch.no_grad()
def test_lifecycle_guards_and_global_oob_page_masking():
    """Verify unwarmed/capture guards, covered() bounds, and global TokenPages column masking."""
    import pickle
    from hyperflare_recipes.components.decode_visit import PreparedDecodeVisit

    device = _device()
    # covered() rejects non-positive / unaligned / negative sink_offset geometries.
    assert not PreparedDecodeVisit.covered(
        tokens=0, heads=24, extent=1024, ring=1152, window=1024, row_pages=12, requests=1, local=True, sink_offset=0)
    assert not PreparedDecodeVisit.covered(
        tokens=1, heads=24, extent=1024, ring=100, window=1024, row_pages=12, requests=1, local=True, sink_offset=0)
    assert not PreparedDecodeVisit.covered(
        tokens=1, heads=24, extent=1024, ring=1152, window=1024, row_pages=12, requests=1, local=True, sink_offset=-1)

    ring, window = 1152, 1024
    metadata = _metadata(2, device, ring=ring, seed=55)
    metadata.token_page_table = torch.tensor([[10, 11], [20, 21]], device=device, dtype=torch.int32)
    metadata.page_table = metadata.token_page_table
    # Position 2 * 128 + 5 = 261 has page_col = 2 >= TOKEN_PAGE_COLS (2) -> must mask to -1.
    metadata.positions = torch.tensor([5, 2 * 128 + 5], device=device, dtype=torch.int64)

    unwarmed = PreparedDecodeVisit.prepare(
        tokens=2, heads=12, extent=EXTENT, ring=ring, window=window,
        row_pages=0, requests=2, local=False, sink_offset=36, device=device)
    assert unwarmed is not None
    relative = _relative(2, device, strided=False, heads=12)
    projection = torch.zeros((RANK, EXTENT), dtype=torch.bfloat16, device=device)
    sink_source = _sink_source(2, device, heads=12)
    with pytest.raises(RuntimeError, match="must be warmed"):
        unwarmed(relative, projection, sink_source, metadata.positions, metadata.state_rows,
                 metadata.requests, metadata.starts, metadata.lengths, metadata.token_page_table)

    warmed = unwarmed.warm(
        relative=relative, projection=projection, positions=metadata.positions,
        state_rows=metadata.state_rows, requests=metadata.requests, starts=metadata.starts,
        lengths=metadata.lengths, token_pages=metadata.token_page_table, sink=sink_source)
    _, slots, pages, _, _ = warmed(
        relative, projection, sink_source, metadata.positions, metadata.state_rows,
        metadata.requests, metadata.starts, metadata.lengths, metadata.token_page_table)
    assert pages is None
    assert slots[0].item() == 10 * 128 + 5
    assert slots[1].item() == -1

    # Unpickled visit must refuse lazy compilation inside CUDA graph capture.
    restored = pickle.loads(pickle.dumps(warmed))
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="cannot lazily compile during CUDA graph capture"):
        with torch.cuda.graph(graph):
            restored(relative, projection, sink_source, metadata.positions, metadata.state_rows,
                     metadata.requests, metadata.starts, metadata.lengths, metadata.token_page_table)


def _decode_fixture(device, local):
    """A decode layer's prepared inputs of the recipe's own attention module."""
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.inkling2.attention import LayerCache, attention_weights

    hidden, width, kv_heads, dim = 256, 4, 8, 128
    ring, row_pages, rows = 384, 12, 4
    window = ring - PAGE_TOKENS
    generator = torch.Generator(device=device).manual_seed(0)
    def rows_of(*shape):
        return torch.randn(shape, generator=generator, device=device, dtype=torch.bfloat16)
    placed = {
        "query": rows_of(HEADS * dim, hidden),
        "output_gate": rows_of(HEADS * dim, hidden),
        "key": rows_of(kv_heads * dim, hidden),
        "value": rows_of(kv_heads * dim, hidden),
        "relative_query": rows_of(HEADS * RANK, hidden),
        "sink": rows_of(HEADS, hidden),
        "key_convolution": rows_of(kv_heads * dim, 1, width),
        "value_convolution": rows_of(kv_heads * dim, 1, width),
        "key_convolution_static": rows_of(width, kv_heads * dim),
        "value_convolution_static": rows_of(width, kv_heads * dim),
        "key_convolution_dynamic": rows_of(kv_heads * width, hidden),
        "value_convolution_dynamic": rows_of(kv_heads * width, hidden),
        "relative_projection": rows_of(RANK, EXTENT),
        "query_clip_scale": torch.ones(HEADS, 1, device=device),
        "relative_clip_scale": torch.ones((), device=device),
        "output": rows_of(hidden, HEADS * dim),
    }
    weights = attention_weights(placed, local=local, heads=HEADS, kv_heads=kv_heads, dim=dim,
                                width=width)
    def cache_pages():
        return torch.zeros((rows * row_pages + ring // PAGE_TOKENS, PAGE_TOKENS, kv_heads, dim),
                           dtype=torch.float8_e4m3fn, device=device)
    cache = LayerCache(
        key=cache_pages(), value=cache_pages(),
        key_history=rows_of(rows, width - 1, kv_heads * dim),
        value_history=rows_of(rows, width - 1, kv_heads * dim),
        ring_row_pages=row_pages)
    metadata = Metadata.allocate(1, 1, ring // PAGE_TOKENS, device, samples=1, max_query_tokens=1)
    metadata.positions.copy_(torch.tensor([4], dtype=torch.int64, device=device))
    metadata.state_rows.zero_()
    metadata.starts.zero_()
    metadata.lengths.copy_(torch.tensor([3], dtype=torch.int32, device=device))
    metadata.requests.zero_()
    metadata.query_start_loc.copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
    metadata.live_counts.copy_(torch.tensor([1, 1], dtype=torch.int32, device=device))
    if not local:
        metadata.page_table.zero_()
        metadata.token_page_table.zero_()
    fixture = SimpleNamespace(
        weights=weights, cache=cache, metadata=metadata, ring=ring, window=window,
        row_pages=row_pages, streams=(rows_of(1, hidden),),
        state=(cache.key.clone(), cache.value.clone(),
               cache.key_history.clone(), cache.value_history.clone()))
    fixture.text = SimpleNamespace(hidden=hidden, head_dim=dim, window=window, eps=1e-6,
                                   qk_clip=22.627416997969522, relative_clip=8.0,
                                   convolution_width=width, log_scaling_floor=8192,
                                   log_scaling_alpha=0.1, local=lambda layer: local)

    def reset():
        key, value, key_history, value_history = fixture.state
        cache.key.copy_(key)
        cache.value.copy_(value)
        cache.key_history.copy_(key_history)
        cache.value_history.copy_(value_history)
    fixture.reset = reset
    return fixture


def _sink_offset(operation):
    """The column where the recipe's fused projection result starts its sink rows."""
    offset = 0
    for column, width in operation.columns.streams[0]:
        if column == "sink":
            break
        offset += width
    return offset


def _decode_operation(fixture, session, arena, name):
    from hyperflare_recipes.recipes.inkling2.attention import PreparedAttention

    return PreparedAttention(0, fixture.weights, fixture.text, fixture.cache, fixture.metadata,
                             mode="decode", tokens=1, session=session, workspace=arena,
                             name=name, tuning_page_count=4)


def _bias_difference(actual, expected):
    """Describe a bias mismatch in BF16 steps of the largest differing element."""
    steps = (actual.to(torch.float64) - expected.to(torch.float64)).abs().max().item()
    scale = expected.to(torch.float64).abs().max().item()
    return f"max absolute difference {steps:.6g} on a scale of {scale:.6g}"


def _nodes(graph):
    from cuda.bindings import driver

    status, _, count = driver.cuGraphGetNodes(driver.CUgraph(graph.raw_cuda_graph()))
    assert status == driver.CUresult.CUDA_SUCCESS
    return count
