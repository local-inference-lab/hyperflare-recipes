# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
# Codex (GPT-6) tested Claude's paired vocabulary format and projection.

"""Check all residuals, full-vocabulary logits, output guards and replay."""

import json
import os
from pathlib import Path

import pytest
import torch
from ignition.preparation.compilation import compile_forward
from b12x.preparation import PreparationSession

from hyperflare_recipes.components import residual_head as h
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection, nvfp4_draft_head

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not os.environ.get("FLARE_TEST_DS41_CHECKPOINT"),
    reason="requires an assigned SM12x device and DeepSeek V4.1 checkpoint",
)


@pytest.fixture(scope="module", params=[(0, 1), (0, 2), (1, 2)])
@torch.no_grad()
def heads(request):
    from safetensors import safe_open

    if torch.cuda.get_device_capability(0) not in ((12, 0), (12, 1)):
        pytest.skip("requires an assigned SM120 or SM121 device")
    checkpoint = Path(os.environ["FLARE_TEST_DS41_CHECKPOINT"])
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    rank, world = request.param
    rows = h.VOCAB // world
    with safe_open(checkpoint / index["weight_map"]["head.weight"], framework="pt") as file:
        target = file.get_slice("head.weight")[rank * rows:(rank + 1) * rows].to("cuda:0")
    draft = nvfp4_draft_head(target)
    packed = h.pack_head(target, draft)
    assert isinstance(packed, h.ResidualHead)
    assert packed.draft is draft
    assert (target.nbytes - packed.residual.nbytes) * world == 579174400
    return target, packed


@torch.no_grad()
def test_paired_head_bytes(heads):
    """Read the logical MMA coordinates and reconstruct the whole stored row on CPU."""
    target, packed = heads
    draft = packed.draft
    gain = draft.global_scale.cpu()
    edges = torch.tensor([0.25, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    bias = torch.tensor([252] + [2] * 7)
    for row in (0, 31, 32, 127, 128, packed.out_features - 1):
        codes = draft.values[row].cpu().int()
        codes = torch.stack((codes % 16, codes // 16), dim=1).flatten()
        # scale_mma axes: lane, row in quad, row tile, piece, K tile, batch.
        scale = draft.scale_mma[row % 32, row // 32 % 4, row // 128, :, :, 0]
        scale = scale.view(torch.uint8).T.cpu().flatten().int().repeat_interleave(16)
        m = codes % 8
        edge = ((8 + scale % 8) / 1024 * gain) * edges[m]
        base = edge.bfloat16().view(torch.int16).int() + 128 * (scale // 8 % 16) - bias[m]
        words = target[row].cpu().view(torch.int16)
        delta = words.int() % 32768 - base % 65536
        mask = ((words < 0) != (codes >= 8)) | (delta < 0) | (delta >= 255)
        counts = mask.view(-1, 16).sum(1)
        extra = torch.zeros(h.CAPACITY, dtype=torch.int16)
        extra[:mask.sum()] = words[mask]
        expected = torch.cat((delta.masked_fill(mask, 255).byte(),
                              (counts.cumsum(0) - counts).byte(), extra.view(torch.uint8)))
        assert torch.equal(packed.residual[row].cpu(), expected)


@torch.no_grad()
def test_paired_head_overflow(heads):
    target, packed = heads
    draft = packed.draft
    # Flipping signs on non-exceptions forces exactly 160, then 161 exceptions.
    shifted = target.clone()
    mask = packed.residual[-1, :h.WIDTH] == 255
    cols = (~mask).nonzero().flatten()
    n = h.CAPACITY - int(mask.sum())
    words = shifted.view(torch.int16)
    words[-1, cols[:n]] ^= -32768
    full = h.pack_head(shifted, draft)
    assert isinstance(full, h.ResidualHead)
    assert (full.residual[-1, :h.WIDTH] == 255).sum() == h.CAPACITY
    words[-1, cols[n]] ^= -32768
    assert h.pack_head(shifted, draft) is None
    assert torch.equal(h.persist_head(shifted, draft), shifted)


@pytest.mark.parametrize("rows", [1, 8, 16, 17, 32, 33, 64])
@torch.no_grad()
def test_checkpoint_residual_logits(heads, rows):
    target, packed = heads
    device = target.device
    source = target.new_empty((rows, h.WIDTH))
    generator = torch.Generator(device=device).manual_seed(56281)
    source.normal_(generator=generator, std=0.125)
    storage = torch.full((rows + 2, packed.out_features), -99.0, device=device)
    output = storage[1:-1]
    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    graphs = []
    try:
        with PreparationSession(device=device, autotune=False, compile_workers=2) as session:
            for weight in (target, packed):
                head = PreparedVocabularyProjection(
                    source, weight, output, output, gather=False, runtime=None, session=session,
                    coordinator=None, name="vocabulary_target" if weight is target else "vocabulary_residual",
                ).functional(session=session)

                def forward():
                    output.copy_(head(source))

                call = compile_forward(forward)
                call()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(graph):
                    call()
                graphs.append(graph)
            session.freeze()
            for _ in range(3):
                source.normal_(generator=generator, std=0.125)
                # The stock and packed reductions sum in different orders.
                # Use FP64 for both references; chunk the vocabulary to avoid
                # allocating a second full matrix of double precision weights.
                reference = torch.cat([source.double() @ part.double().T
                                       for part in target.split(8192)], dim=1)
                for graph in graphs:
                    output.fill_(float("nan"))
                    before = torch.cuda.memory_stats()
                    graph.replay()
                    torch.cuda.synchronize()
                    after = torch.cuda.memory_stats()
                    for key in ("allocation.all.allocated", "allocation.all.freed",
                                "segment.all.allocated", "segment.all.freed"):
                        assert before[key] == after[key]
                    relative = (output - reference).norm() / reference.norm()
                    assert relative < 1e-5
                    if graph is graphs[1]:
                        torch.testing.assert_close(output.double(), reference, rtol=0, atol=1e-5)
                        assert relative < 1e-6
                    assert (storage[[0, -1]] == -99).all()
                if rows > 16:
                    split = torch.empty_like(output)
                    for piece, part in zip(source.split(16), split.split(16), strict=True):
                        h.ResidualProjection(piece, packed, part, session=None, name="slice")(piece)
                    assert torch.equal(output, split)

            # Single nonzero features expose exact checkpoint columns. Include
            # the final BF16 pair, a scale boundary and both halves of a tile.
            for start in (0, 15, 127, 511, h.WIDTH - rows):
                source.zero_()
                source[:, start:start + rows].fill_diagonal_(1)
                output.fill_(float("nan"))
                graphs[1].replay()
                torch.testing.assert_close(output, target[:, start:start + rows].T.float(), rtol=0, atol=0)
    finally:
        for graph in graphs:
            graph.reset()
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_residual_logits_strided_passes(heads, dtype):
    target, packed = heads
    gen = torch.Generator(device=target.device).manual_seed(911)
    source = target.new_empty((145, h.WIDTH + 8)).normal_(generator=gen)[:, :h.WIDTH]
    output = torch.empty((len(source), packed.out_features), dtype=dtype, device=target.device)
    project = h.ResidualProjection(source, packed, output, session=None, name="strided")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        project(source)
    for _ in range(2):
        source.normal_(generator=gen)
        output.fill_(float("nan"))
        graph.replay()
        for x, y in zip(source.split(16), output.split(16), strict=True):
            expected = torch.empty_like(y)
            h.ResidualProjection(x, packed, expected, session=None, name="slice")(x)
            assert torch.equal(y, expected)


@torch.no_grad()
def test_modified_residual(heads):
    target, packed = heads
    source = target.new_zeros((1, h.WIDTH))
    source[0, 0] = 1
    output = torch.empty((1, packed.out_features), dtype=torch.float32, device=source.device)
    head = h.ResidualProjection(source, packed, output, session=None, name="sensitivity")
    row = int((packed.residual[:, 0] < 253).nonzero()[0, 0])
    value = packed.residual[row, 0].clone()
    try:
        packed.residual[row, 0] += 2
        assert head(source)[0, row] != target[row, 0].float()
    finally:
        packed.residual[row, 0] = value
    assert head(source)[0, row] == target[row, 0].float()


class HeadForward:
    def __init__(self, source, head):
        self.source, self.head = source, head

    def __call__(self):
        return self.head(self.source)


@torch.no_grad()
def test_residual_head_compiles_in_worker(heads, tmp_path):
    """An export compiles its forwards in processes that never packed the head."""
    from ignition.preparation.compile_pool import CompilePool

    target, packed = heads
    source = torch.randn((2, h.WIDTH), device=target.device).bfloat16()
    output = torch.empty((2, packed.out_features), dtype=torch.float32, device=source.device)
    forward = HeadForward(source, h.ResidualProjection(source, packed, output, session=None, name="worker"))
    expected = forward().clone()
    path = tmp_path / "head.bin"
    with CompilePool(target.device, compile_workers=1) as pool:
        pool.submit(forward, path).result()
    with path.open("rb") as file:
        compiled = torch.compiler.load_compiled_function(file)
    output.fill_(float("nan"))
    compiled(forward)
    assert torch.equal(output, expected)
