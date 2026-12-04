# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch.overrides import TorchFunctionMode

from hyperflare_recipes.components import collectives as recipe_collectives
from hyperflare_recipes.components.collectives import (
    ConcurrentGatherShards,
    PreparedGatherShards,
)
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import decoder
from ignition.preparation.scratch import ScratchArena


class _FakeRoceRuntime:
    def __init__(
        self,
        *,
        world_size: int = 4,
        ring: bool = False,
        ring_rs_ag: bool = False,
        pipe_bytes: int = 160 << 20,
    ):
        self.world_size = world_size
        self.ring = ring
        self.ring_rs_ag = ring_rs_ag
        self.pipe_bytes = pipe_bytes
        self.group = object()

    def should_reduce_scatter(self, tensor):
        return tensor.numel() * tensor.element_size() <= self.pipe_bytes

    def should_gather_shards(self, tensor):
        return (
            tensor.numel() * tensor.element_size() * self.world_size <= self.pipe_bytes
        )

    def should_allreduce(self, tensor):
        return True

    def plan_gather_shards(self, source, *, out):
        return SimpleNamespace(
            memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0)
        )


class _CudaDeviceMetaMode(TorchFunctionMode):
    """Redirect CUDA tensor factory calls to meta storage during CPU-only capability tests."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else dict(kwargs)
        dev = kwargs.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            kwargs["device"] = "meta"
        elif isinstance(dev, str) and dev.startswith("cuda"):
            kwargs["device"] = "meta"
        return func(*args, **kwargs)


class _CudaDeviceTensorProxy:
    """Expose a CUDA device attribute on a meta tensor for CPU-only capability checks."""

    def __init__(self, tensor: torch.Tensor, cuda_device: torch.device):
        self._tensor = tensor
        self.device = cuda_device

    @property
    def ndim(self):
        return self._tensor.ndim

    @property
    def shape(self):
        return self._tensor.shape

    @property
    def dtype(self):
        return self._tensor.dtype

    def numel(self):
        return self._tensor.numel()

    def element_size(self):
        return self._tensor.element_size()

    def __getitem__(self, item):
        return _CudaDeviceTensorProxy(self._tensor[item], self.device)

    def __getattr__(self, name):
        return getattr(self._tensor, name)


def _build_decoder(
    monkeypatch,
    *,
    runtime,
    tokens: int = 1024,
    overlap: bool = True,
    encoder_only: bool = False,
    with_engram_full: bool = True,
    device_capability: tuple[int, int] | None = None,
    with_engram_overlap: bool = False,
):
    monkeypatch.setattr(
        recipe_collectives, "_roce", lambda rt: isinstance(rt, _FakeRoceRuntime)
    )
    monkeypatch.setattr(
        recipe_collectives,
        "row_shard_surfaces",
        lambda rt: isinstance(rt, _FakeRoceRuntime),
    )
    monkeypatch.setattr(
        decoder, "row_shard_surfaces", recipe_collectives.row_shard_surfaces
    )
    if with_engram_overlap:
        monkeypatch.setattr(recipe_collectives, "declare", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            recipe_collectives, "register_finalizer", lambda *args, **kwargs: None
        )
        monkeypatch.setattr(
            torch.distributed,
            "get_process_group_ranks",
            lambda group: list(range(runtime.world_size)),
        )
        monkeypatch.setattr(
            recipe_collectives,
            "_roce_plan",
            lambda rt, coord, surface: SimpleNamespace(
                request=lambda **kw: None,
                memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0),
            ),
        )
    if device_capability is not None:
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda dev: device_capability
        )

    built_layers = []
    built_boundaries = []

    class FakeComponent:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, *args, **kwargs):
            return None

    class FakeLayer:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.pipelined_ffn = kwargs["pipelined_ffn"]
            self.row_shard_dma = kwargs["row_shard_dma"]
            self.row_shard_roce = kwargs["row_shard_roce"]
            self.defer_engram_reduce = kwargs["defer_engram_reduce"]
            self.engram_min_gather_chunks = kwargs["engram_min_gather_chunks"]
            self.boundary = kwargs["boundary"]
            self.ffn_compute_plans = (
                (SimpleNamespace(name=f"ffn_plan_{index}"),)
                if with_engram_overlap
                else ()
            )
            self.engram = None
            if with_engram_overlap and index in (1, 14):
                world = runtime.world_size
                local_cols = 6144 // world
                chunks = kwargs["engram_min_gather_chunks"]
                step = (tokens + chunks - 1) // chunks
                bounds = tuple(
                    (start, min(start + step, tokens))
                    for start in range(0, tokens, step)
                )
                parts = tuple(
                    PreparedGatherShards(
                        torch.zeros(end - begin, local_cols, dtype=torch.bfloat16),
                        torch.zeros(
                            world * (end - begin), local_cols, dtype=torch.bfloat16
                        ),
                        runtime=runtime,
                        session=kwargs["session"],
                        coordinator=SimpleNamespace(hosts=()),
                        name=f"layer{index}.engram.gather.{part_idx}",
                    )
                    for part_idx, (begin, end) in enumerate(bounds)
                )
                self.engram = SimpleNamespace(
                    use_all_gather=True,
                    use_all_to_all=False,
                    gather_parts=parts,
                    gather_bounds=bounds,
                    projection=SimpleNamespace(
                        plan=SimpleNamespace(name=f"engram_proj_{index}"),
                        quantizer_plan=None,
                    ),
                    mix_plan=None,
                    reduce=None,
                )
            self.attention = SimpleNamespace(selectors=[object()], plans=lambda: ())
            self.post = None if kwargs["defer_post"] else object()
            self.cr_mlp_1 = SimpleNamespace(
                reduce=SimpleNamespace(plan=SimpleNamespace(name=f"mlp1_rs_{index}"))
            )
            self.attention_hc = SimpleNamespace(plan=None)
            built_layers.append(self)

    class FakeBoundary:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.row_shard_dma = kwargs.get("row_shard_dma", False)
            self.row_shard_roce = kwargs.get("row_shard_roce", False)
            built_boundaries.append(self)

    monkeypatch.setattr(decoder, "PreparedTableRequests", FakeComponent)
    monkeypatch.setattr(decoder, "PreparedEmbedding", FakeComponent)
    monkeypatch.setattr(decoder, "Rotary", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "AttentionIndices", FakeComponent)
    monkeypatch.setattr(decoder, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", FakeBoundary)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        decoder.PreparedDecoder,
        "_prepare_head",
        lambda self, *args, **kwargs: setattr(
            self, "head", lambda h, **kw: torch.zeros((1, 16))
        ),
    )

    @dataclass(frozen=True)
    class FakeLayerWeights:
        engram: object
        attention: dict

    def make_attn(i):
        return {"compressor": object()} if i in (2, 8, 14, 20) else {}

    def make_engram(i):
        if i not in (1, 14):
            return None
        return (
            {"projection_full": object(), "projection": object()}
            if with_engram_full
            else {"projection": object()}
        )

    layers = tuple(
        FakeLayerWeights(engram=make_engram(i), attention=make_attn(i))
        for i in range(40)
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=20,
            sources=(
                SimpleNamespace(layer=2),
                SimpleNamespace(layer=8),
                SimpleNamespace(layer=14),
                SimpleNamespace(layer=20),
            ),
            text={
                "compress_ratios": [0, 0, *([2] * 18), *([1] * 20)],
                "rms_norm_eps": 1e-6,
            },
            draft=SimpleNamespace(target_layers=(37, 38, 39)),
        ),
        draft=None,
        layers=layers,
        replicated_attention={
            i: {"q_b_full": object(), "output_full": object(), "sink_full": object()}
            for i in range(20)
        },
        shard=TensorParallelShard(1, runtime.world_size),
        embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
        norm=torch.ones(5120, dtype=torch.bfloat16),
        head=torch.zeros((16, 5120), dtype=torch.bfloat16),
    )

    scratch_dev = "meta" if device_capability is not None else "cpu"
    residual = torch.empty((tokens, 4, 5120), dtype=torch.bfloat16, device=scratch_dev)
    if device_capability is not None:
        residual = _CudaDeviceTensorProxy(residual, torch.device("cuda", 0))
    scratch = SimpleNamespace(
        embedding=torch.empty((tokens, 5120), dtype=torch.bfloat16, device=scratch_dev),
        residual=residual,
        attention=SimpleNamespace(
            output=torch.empty(
                (tokens, 5120), dtype=torch.bfloat16, device=scratch_dev
            ),
            window_values=torch.empty(
                (tokens, 512), dtype=torch.bfloat16, device=scratch_dev
            ),
        ),
        attention_output=torch.empty(
            (tokens, 5120), dtype=torch.bfloat16, device=scratch_dev
        ),
        attention_hc=SimpleNamespace(
            normalized=torch.empty(
                (tokens, 5120), dtype=torch.bfloat16, device=scratch_dev
            )
        ),
        hidden=torch.empty((1, 5120), dtype=torch.bfloat16, device=scratch_dev),
        local_logits=torch.empty((1, 16), dtype=torch.float32, device=scratch_dev),
        logits=torch.empty((1, 16), dtype=torch.float32, device=scratch_dev),
    )
    metadata = Metadata.allocate(tokens, 1, max(2, tokens // 128 + 2), "cpu")
    metadata.lengths.fill_(tokens)
    metadata.live_counts.copy_(torch.tensor([tokens, 1], dtype=torch.int32))
    workspace = ScratchArena("cpu", overlap=overlap)
    if with_engram_overlap:
        workspace._auxiliary_stream = SimpleNamespace(cuda_stream=17)

    ctx = _CudaDeviceMetaMode() if device_capability is not None else nullcontext()
    with ctx:
        dec = decoder.PreparedDecoder(
            weights,
            None,
            scratch,
            metadata,
            None,
            mode="prefill",
            runtime=runtime,
            vocabulary_runtime=None,
            coordinator=None,
            session=object(),
            name=f"test_roce_overlap_{tokens}",
            workspace=workspace,
            encoder_only=encoder_only,
            row_shard_prefill=True,
            row_shard_attention=True,
        )
    return dec, built_layers, built_boundaries, workspace


def test_min_roce_overlap_tokens_by_device_capability(monkeypatch):
    calls = []

    def fake_capability(device):
        calls.append(device)
        return current_cap

    monkeypatch.setattr(torch.cuda, "get_device_capability", fake_capability)

    current_cap = (12, 1)
    assert decoder._min_roce_overlap_tokens(torch.device("cuda", 0)) == 16384

    current_cap = (12, 0)
    assert decoder._min_roce_overlap_tokens(torch.device("cuda", 0)) == 1024

    current_cap = (10, 3)
    assert decoder._min_roce_overlap_tokens(torch.device("cuda", 0)) == 1024
    assert len(calls) == 3

    assert decoder._min_roce_overlap_tokens(torch.device("cpu")) == 1024
    assert len(calls) == 3


@pytest.mark.parametrize(
    ("ring", "ring_rs_ag"),
    [
        pytest.param(False, False, id="switched-roce"),
        pytest.param(True, True, id="closed-ring-roce"),
    ],
)
def test_prepared_decoder_roce_enables_half_chunk_overlap_for_switched_and_ring(
    monkeypatch, ring, ring_rs_ag
):
    rt_overlap = _FakeRoceRuntime(world_size=4, ring=ring, ring_rs_ag=ring_rs_ag)
    dec, layers, boundaries, _ = _build_decoder(
        monkeypatch, runtime=rt_overlap, tokens=1024, encoder_only=False
    )

    assert dec.row_shard_dma is True
    assert dec.row_shard_roce is False
    assert dec.shard_tokens == 128
    assert all(layer.row_shard_dma and layer.pipelined_ffn for layer in layers[:20])
    assert all(
        not layer.row_shard_dma and not layer.pipelined_ffn for layer in layers[20:]
    )
    assert len(boundaries) == 1 and boundaries[0].row_shard_dma is True


def test_prepared_decoder_roce_sm121_bandwidth_threshold(monkeypatch):
    rt = _FakeRoceRuntime(world_size=4, ring=False, ring_rs_ag=False)

    # SM121 (GB10): <= 8192 keeps single-pass row_shard_roce to avoid 2x4096 MoE weight reads.
    dec_sm121_8k, layers_sm121_8k, _, _ = _build_decoder(
        monkeypatch,
        runtime=rt,
        tokens=8192,
        encoder_only=True,
        device_capability=(12, 1),
    )
    assert dec_sm121_8k.row_shard_dma is False
    assert dec_sm121_8k.row_shard_roce is True
    assert dec_sm121_8k.row_shard_roce_attn is True
    assert dec_sm121_8k.shard_tokens == 2048
    assert all(
        not layer.row_shard_dma and layer.row_shard_roce for layer in layers_sm121_8k
    )

    # SM121 (GB10): >= 16384 enables half-chunk row_shard_dma overlap (each half is 8192).
    dec_sm121_16k, layers_sm121_16k, _, _ = _build_decoder(
        monkeypatch,
        runtime=rt,
        tokens=16384,
        encoder_only=True,
        device_capability=(12, 1),
    )
    assert dec_sm121_16k.row_shard_dma is True
    assert dec_sm121_16k.row_shard_roce is False
    assert dec_sm121_16k.row_shard_attention is True
    assert dec_sm121_16k.shard_tokens == 2048
    assert all(
        layer.row_shard_dma and layer.pipelined_ffn and not layer.row_shard_roce
        for layer in layers_sm121_16k
    )

    # SM120 (GDDR7): 8192 enables half-chunk row_shard_dma overlap directly.
    dec_sm120_8k, layers_sm120_8k, _, _ = _build_decoder(
        monkeypatch,
        runtime=rt,
        tokens=8192,
        encoder_only=True,
        device_capability=(12, 0),
    )
    assert dec_sm120_8k.row_shard_dma is True
    assert dec_sm120_8k.row_shard_roce is False
    assert dec_sm120_8k.row_shard_attention is True
    assert dec_sm120_8k.shard_tokens == 1024
    assert all(
        layer.row_shard_dma and layer.pipelined_ffn and not layer.row_shard_roce
        for layer in layers_sm120_8k
    )


@pytest.mark.parametrize(
    ("tokens", "overlap"),
    [
        pytest.param(1024, False, id="overlap-disabled"),
        pytest.param(512, True, id="below-half-chunk-min-tokens"),
    ],
)
def test_prepared_decoder_roce_falls_back_to_serial_row_shard(
    monkeypatch, tokens, overlap
):
    rt = _FakeRoceRuntime(world_size=4, ring=False, ring_rs_ag=False)
    dec, layers, _, _ = _build_decoder(
        monkeypatch, runtime=rt, tokens=tokens, overlap=overlap, encoder_only=True
    )

    assert dec.row_shard_dma is False
    assert dec.row_shard_roce is True
    assert all(not layer.row_shard_dma and layer.row_shard_roce for layer in layers)


def test_prepared_decoder_roce_overlap_requires_replicated_engram_projection(
    monkeypatch,
):
    rt_overlap = _FakeRoceRuntime(world_size=4, ring=False, ring_rs_ag=False)
    dec, layers, _, _ = _build_decoder(
        monkeypatch,
        runtime=rt_overlap,
        tokens=1024,
        encoder_only=True,
        with_engram_full=False,
    )

    assert dec.row_shard_dma is False
    assert dec.row_shard_roce is False
    assert all(not layer.row_shard_dma and not layer.row_shard_roce for layer in layers)


def test_prepared_decoder_roce_row_shard_dma_activates_engram_gather_overlap(
    monkeypatch,
):
    rt = _FakeRoceRuntime(world_size=4, ring=False, ring_rs_ag=False)
    dec, layers, _, workspace = _build_decoder(
        monkeypatch,
        runtime=rt,
        tokens=1024,
        encoder_only=True,
        with_engram_overlap=True,
    )

    assert dec.row_shard_dma is True
    assert dec.row_shard_roce is False
    assert layers[1].defer_engram_reduce is True
    assert layers[1].engram_min_gather_chunks == 2
    assert layers[14].defer_engram_reduce is True
    assert layers[14].engram_min_gather_chunks == 4

    assert dec.engram_consumers == {1: (2, True), 14: (4, True)}
    assert sorted(dec.ffn_engram_overlaps) == [0, 9, 10, 11, 12]
    assert len(dec.ffn_engram_overlaps[0]) == 2
    for target in (9, 10, 11, 12):
        assert len(dec.ffn_engram_overlaps[target]) == 1

    scheduled = [
        entry for entries in dec.ffn_engram_overlaps.values() for entry in entries
    ]
    assert len(scheduled) == 6
    for _, _, cr_part, _, use_gather in scheduled:
        assert use_gather is True
        assert isinstance(cr_part, ConcurrentGatherShards)
        assert cr_part.gather.roce is True
        assert cr_part.gather.pcie is False

    assert set(dec.engram_projects) == {0, 13}
    assert dec.engram_projects[0][0] == 1
    assert dec.engram_projects[13][0] == 14
    assert (
        layers[0].cr_mlp_1.reduce.plan,
        layers[1].engram.projection.plan,
    ) in workspace._parallel_plans
    assert (
        layers[13].cr_mlp_1.reduce.plan,
        layers[14].engram.projection.plan,
    ) in workspace._parallel_plans
