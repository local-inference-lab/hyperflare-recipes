# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Qwen3.8 / Qwen4-35B RoCE sharded QSA preparation."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from b12x.comm import roce

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.qwen38 import (
    bootstrap as qwen_bootstrap,
    qsa_sharded,
)
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.qwen38.geometry import (
    QWEN4_35B_GEOMETRY,
    QWEN38_GEOMETRY,
    QwenGeometry,
)
from ignition.preparation.scratch import ScratchArena


class _FakeRoceRuntime(roce.AllReduce):
    """Minimal RoCE runtime double satisfying isinstance(..., roce.AllReduce)."""

    def __init__(self, world_size: int = 2) -> None:
        self.world_size = world_size


class _StopAfterDecoders(Exception):
    pass


def _run_bootstrap_until_decoders(
    monkeypatch,
    *,
    geometry: QwenGeometry,
    world_size: int,
    max_active: int,
    prefill_chunk: int,
    context: int = 8192,
    spans_hosts: bool = True,
):
    """Run qwen38.bootstrap.prepare_model on CPU until PreparedDecoder construction finishes."""
    import hyperflare_recipes.components.collectives as collectives_mod
    import hyperflare_recipes.components.tiered_moe_offload as tiered_mod
    import hyperflare_recipes.recipes.qwen38.vision_state as vision_state_mod
    import ignition.components.readiness as readiness_mod
    import transformers.models.qwen4_exp.modeling_qwen4_exp as qwen4_mod

    recorded = {
        "roce_kwargs": None,
        "all_gather_calls": [],
        "decoder_calls": [],
    }
    fake_roce = _FakeRoceRuntime(world_size=world_size)

    def fake_create_roce_runtime(group, device, **kwargs):
        recorded["roce_kwargs"] = kwargs
        return fake_roce

    def fake_create_all_gather_runtime(group, device, **kwargs):
        runtime = SimpleNamespace(kind="pcie_all_gather", **kwargs)
        recorded["all_gather_calls"].append((kwargs, runtime))
        return runtime

    class FakeCoordinator:
        def __init__(self, group):
            self.spans_hosts = spans_hosts

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def close(self):
            pass

    class FakeScratch:
        sample_hidden = torch.zeros((max_active, geometry.hidden_size), dtype=torch.bfloat16)
        logits = torch.zeros((max_active, 32), dtype=torch.bfloat16)
        local_logits = None

        def rows(self, capacity, rows):
            return SimpleNamespace(
                embedding=torch.zeros((capacity, geometry.hidden_size), dtype=torch.bfloat16)
            )

    class FakeInputs:
        vision_token_indices = torch.zeros(prefill_chunk, dtype=torch.int64)
        vision_feature_slot = torch.zeros(1, dtype=torch.int64)
        row_slot_ids = torch.zeros(1, dtype=torch.int64)
        row_generations = torch.zeros(1, dtype=torch.int64)
        query_lengths = torch.zeros(1, dtype=torch.int64)
        live_rows = torch.zeros(1, dtype=torch.int32)

        def buffers(self):
            return {"input_ids": torch.zeros(1, dtype=torch.int64)}

    class FakeDecoder:
        def __init__(self, *args, **kwargs):
            state_meta = args[2]
            recorded["decoder_calls"].append({
                "name": kwargs["name"],
                "mode": state_meta.mode,
                "capacity": state_meta.tokens,
                "qsa_gather_runtime": kwargs.get("qsa_gather_runtime"),
                "qsa_shard_mode": kwargs.get("qsa_shard_mode"),
            })

        def functional(self, *, session):
            return self

        def release_outputs(self):
            pass

    monkeypatch.setattr(qwen_bootstrap, "CollectivePreparation", FakeCoordinator)
    monkeypatch.setattr(qwen_bootstrap, "create_roce_runtime", fake_create_roce_runtime)
    monkeypatch.setattr(qwen_bootstrap, "create_all_reduce_runtime", lambda *a, **kw: SimpleNamespace(kind="pcie_ar"))
    monkeypatch.setattr(qwen_bootstrap, "create_dma_all_reduce_runtime", lambda *a, **kw: SimpleNamespace(kind="dma_ar"))
    monkeypatch.setattr(qwen_bootstrap, "create_all_gather_runtime", fake_create_all_gather_runtime)
    monkeypatch.setattr(
        qwen_bootstrap, "create_result_broadcast_runtime", lambda *a, **kw: SimpleNamespace(kind="pcie_bcast")
    )
    monkeypatch.setattr(
        qwen_bootstrap,
        "inspect_qwen38_checkpoint",
        lambda snapshot: SimpleNamespace(
            snapshot=snapshot,
            geometry=geometry,
            headers_sha256="hdr",
            metadata_sha256={"config.json": "cfg"},
            shard_paths=(),
        ),
    )
    monkeypatch.setattr(
        tiered_mod,
        "TieredMoeAttachment",
        SimpleNamespace(
            configure=lambda *a, **kw: SimpleNamespace(
                packer=None,
                bind_weights=lambda *ba, **bkw: None,
                identity_fields=lambda: {},
                register_buffers=lambda buffers: None,
                close=lambda: None,
            )
        ),
    )
    monkeypatch.setattr(
        qwen_bootstrap,
        "ModelWeights",
        SimpleNamespace(
            load=lambda *a, **kw: SimpleNamespace(
                shard=TensorParallelShard(0, world_size),
                tree=SimpleNamespace(
                    config=SimpleNamespace(text_config=SimpleNamespace(), vision_config=SimpleNamespace()),
                    lm_head=SimpleNamespace(weight=None),
                ),
                vision=SimpleNamespace(),
                allocated_bytes=0,
            )
        ),
    )
    monkeypatch.setattr(
        qwen_bootstrap,
        "PLETable",
        SimpleNamespace(
            load=lambda *a, **kw: SimpleNamespace(close=lambda: None, buffers=lambda: {}, prefetch_mailbox=None)
        ),
    )
    monkeypatch.setattr(qwen_bootstrap, "_validate_rotary_context", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (64 << 30, 128 << 30))
    monkeypatch.setattr(collectives_mod, "packed_broadcast_layout", lambda vals: ((), 64))
    monkeypatch.setattr(qwen_bootstrap, "preparation_session", lambda **kw: FakeSession())
    monkeypatch.setattr(
        qwen_bootstrap,
        "HybridStateLayout",
        SimpleNamespace(build=lambda **kw: SimpleNamespace(snapshot_capacity=lambda budget: 4, row_bytes=1024)),
    )
    monkeypatch.setattr(
        qwen_bootstrap,
        "HybridStatePool",
        SimpleNamespace(
            allocate=lambda *a, **kw: SimpleNamespace(
                gdn={0: SimpleNamespace(recurrent=torch.zeros(1))},
                backing=torch.zeros(1),
                reset_for_preparation=lambda: None,
                memory_capacity=torch.zeros(2, dtype=torch.int64),
            )
        ),
    )
    monkeypatch.setattr(qwen_bootstrap, "register_benchmark_state", lambda *a, **kw: None)
    monkeypatch.setattr(
        qwen_bootstrap,
        "DeviceRequestState",
        SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(grammar_mask=torch.zeros(1, dtype=torch.uint8))),
    )
    monkeypatch.setattr(qwen_bootstrap, "DecoderInputs", SimpleNamespace(allocate=lambda *a, **kw: FakeInputs()))
    monkeypatch.setattr(qwen_bootstrap, "DecoderScratch", SimpleNamespace(allocate=lambda *a, **kw: FakeScratch()))
    monkeypatch.setattr(qwen_bootstrap, "ScratchArena", lambda *a, **kw: SimpleNamespace(overlap=True))
    monkeypatch.setattr(qwen_bootstrap, "RotaryTables", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(
        qwen_bootstrap,
        "QSAState",
        SimpleNamespace(
            allocate=lambda *a, **kw: SimpleNamespace(
                main_k_cache=torch.zeros(16, dtype=torch.uint8),
                main_v_cache=torch.zeros(16, dtype=torch.uint8),
                compressed_k_cache=torch.zeros(16, dtype=torch.uint8),
            )
        ),
    )
    monkeypatch.setattr(qwen_bootstrap, "minimum_across_ranks", lambda val, group: val)
    monkeypatch.setattr(
        qwen_bootstrap,
        "AdmissionBuffers",
        SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(__dataclass_fields__={})),
    )
    monkeypatch.setattr(
        qwen_bootstrap,
        "StateTransferMetadata",
        SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(__dataclass_fields__={})),
    )
    monkeypatch.setattr(readiness_mod, "ReadinessTimings", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(
        qwen_bootstrap,
        "CompletionOutputs",
        SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(buffers=lambda: {})),
    )
    monkeypatch.setattr(
        vision_state_mod, "VisionFeatureState", SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace())
    )
    monkeypatch.setattr(
        vision_state_mod,
        "VisionInputs",
        SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(__dataclass_fields__={})),
    )
    monkeypatch.setattr(
        vision_state_mod,
        "PreparedVisionHandoff",
        lambda *a, **kw: SimpleNamespace(metadata=SimpleNamespace(), prepare=lambda: None, functional=lambda: None),
    )
    monkeypatch.setattr(vision_state_mod, "PreparedVisionGeneration", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(
        vision_state_mod, "PreparedEmbeddingInjection", lambda *a, **kw: SimpleNamespace(prepare=lambda: None)
    )
    monkeypatch.setattr(
        qwen_bootstrap,
        "VisionScratch",
        SimpleNamespace(allocate=lambda *a, **kw: SimpleNamespace(output=None, patches=None)),
    )
    monkeypatch.setattr(
        qwen4_mod,
        "Qwen4ExpVisionModel",
        lambda cfg: SimpleNamespace(eval=lambda: SimpleNamespace(requires_grad_=lambda flag: None)),
    )
    monkeypatch.setattr(
        qwen_bootstrap, "PreparedVision", lambda *a, **kw: SimpleNamespace(functional=lambda **fkw: None)
    )
    monkeypatch.setattr(qwen_bootstrap, "PromptScoring", SimpleNamespace(allocate=lambda *a, **kw: None))
    monkeypatch.setattr(
        qwen_bootstrap,
        "PreparedDecoderState",
        lambda *a, **kw: SimpleNamespace(tokens=kw["tokens"], rows=kw["rows"], mode=kw["mode"]),
    )
    monkeypatch.setattr(qwen_bootstrap, "PreparedDecoder", FakeDecoder)
    monkeypatch.setattr(
        qwen_bootstrap, "PreparedResume", lambda *a, **kw: (_ for _ in ()).throw(_StopAfterDecoders())
    )
    orig_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: orig_zeros(*a, **{**kw, "device": "cpu"}))

    cfg = PreparationConfig(
        context=context,
        geometry=geometry,
        parameters=replace(
            qwen_bootstrap._default_parameters(),
            max_concurrency=max_active,
            prefill_chunk=prefill_chunk,
        ),
        devices=(0,) * world_size if spans_hosts else tuple(range(world_size)),
        hosts=tuple(f"h{i}" for i in range(world_size)) if spans_hosts else None,
    )
    with pytest.raises(_StopAfterDecoders):
        qwen_bootstrap.prepare_model(snapshot=SimpleNamespace(), config=cfg, rank=0, group=object())
    return cfg, fake_roce, recorded


@pytest.mark.parametrize("geometry", [QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY], ids=["qwen38", "qwen4_35b"])
@pytest.mark.parametrize(
    "world_size,max_active,prefill_chunk",
    [
        (2, 2, 8192),   # small concurrency: QSA prefill gather (8 MiB) dominates gather_bytes
        (2, 16, 8192),  # TP2 8K prefill
        (4, 2, 8192),   # TP4 small concurrency: QSA prefill gather (4 MiB) dominates gather_bytes
        (4, 16, 4096),  # TP4 4K prefill
    ],
)
def test_roce_sharded_qsa_bootstrap_gather_bytes_and_wiring(
    monkeypatch, geometry, world_size, max_active, prefill_chunk
):
    """RoCE multi-host bootstrap sizes gather_bytes for QSA and wires decode/prefill collectives."""
    cfg, fake_roce, recorded = _run_bootstrap_until_decoders(
        monkeypatch,
        geometry=geometry,
        world_size=world_size,
        max_active=max_active,
        prefill_chunk=prefill_chunk,
        spans_hosts=True,
    )

    assert recorded["roce_kwargs"] is not None
    assert recorded["all_gather_calls"] == []
    expected_qsa_prefill = (prefill_chunk // world_size) * 1024 * 2
    expected_qsa_decode = min(128, cfg.request_capacity) * 2048 * 2
    expected_vocab = cfg.request_capacity * (geometry.vocab_size // world_size) * 2
    assert recorded["roce_kwargs"]["gather_bytes"] == max(
        expected_vocab, expected_qsa_prefill, expected_qsa_decode, 64
    )
    if max_active == 2 and prefill_chunk == 8192:
        assert recorded["roce_kwargs"]["gather_bytes"] == expected_qsa_prefill

    calls = recorded["decoder_calls"]
    eligible_prefill = [
        c for c in calls
        if c["mode"] == "prefill" and c["capacity"] >= 512 and c["capacity"] % (32 * world_size) == 0
    ]
    ineligible_prefill = [
        c for c in calls
        if c["mode"] == "prefill" and (c["capacity"] < 512 or c["capacity"] % (32 * world_size) != 0)
    ]
    eligible_decode = [c for c in calls if c["mode"] == "decode" and c["capacity"] <= 128]
    assert eligible_prefill
    assert ineligible_prefill
    assert eligible_decode
    for call in eligible_prefill:
        assert call["qsa_gather_runtime"] is fake_roce
        assert call["qsa_shard_mode"] == "row"
    for call in ineligible_prefill:
        assert call["qsa_gather_runtime"] is None
        assert call["qsa_shard_mode"] is None
    for call in eligible_decode:
        assert call["qsa_gather_runtime"] is fake_roce
        assert call["qsa_shard_mode"] == "group"


def test_roce_sharded_qsa_eligibility_guards(monkeypatch):
    """Unaligned context, short prefill chunks, and unsupported world sizes skip the matching QSA collective."""
    # Context not divisible by 64 * world_size disables decode QSA sharding while preserving prefill row sharding.
    cfg_ctx, fake_roce_ctx, rec_ctx = _run_bootstrap_until_decoders(
        monkeypatch,
        geometry=QWEN38_GEOMETRY,
        world_size=2,
        max_active=2,
        prefill_chunk=4096,
        context=8192 + 64,
        spans_hosts=True,
    )
    assert all(
        c["qsa_gather_runtime"] is None and c["qsa_shard_mode"] is None
        for c in rec_ctx["decoder_calls"]
        if c["mode"] == "decode"
    )
    assert any(
        c["qsa_gather_runtime"] is fake_roce_ctx and c["qsa_shard_mode"] == "row"
        for c in rec_ctx["decoder_calls"]
        if c["mode"] == "prefill" and c["capacity"] >= 512
    )
    assert rec_ctx["roce_kwargs"]["gather_bytes"] == max(
        cfg_ctx.request_capacity * (QWEN38_GEOMETRY.vocab_size // 2) * 2,
        (4096 // 2) * 1024 * 2,
        64,
    )

    # Prefill chunk < 512 disables prefill QSA sharding while preserving decode group sharding.
    cfg_short, fake_roce_short, rec_short = _run_bootstrap_until_decoders(
        monkeypatch,
        geometry=QWEN4_35B_GEOMETRY,
        world_size=2,
        max_active=2,
        prefill_chunk=256,
        context=8192,
        spans_hosts=True,
    )
    assert all(
        c["qsa_gather_runtime"] is None and c["qsa_shard_mode"] is None
        for c in rec_short["decoder_calls"]
        if c["mode"] == "prefill"
    )
    assert any(
        c["qsa_gather_runtime"] is fake_roce_short and c["qsa_shard_mode"] == "group"
        for c in rec_short["decoder_calls"]
        if c["mode"] == "decode"
    )
    assert rec_short["roce_kwargs"]["gather_bytes"] == max(
        cfg_short.request_capacity * (QWEN4_35B_GEOMETRY.vocab_size // 2) * 2,
        min(128, cfg_short.request_capacity) * 2048 * 2,
        64,
    )

    # Prefill chunk >= 512 not divisible by 32 * world_size disables prefill QSA sharding.
    cfg_unaligned, fake_roce_unaligned, rec_unaligned = _run_bootstrap_until_decoders(
        monkeypatch,
        geometry=QWEN38_GEOMETRY,
        world_size=4,
        max_active=2,
        prefill_chunk=576,  # 576 % 128 != 0
        context=8192,
        spans_hosts=True,
    )
    assert all(
        c["qsa_gather_runtime"] is None and c["qsa_shard_mode"] is None
        for c in rec_unaligned["decoder_calls"]
        if c["mode"] == "prefill"
    )
    assert any(
        c["qsa_gather_runtime"] is fake_roce_unaligned and c["qsa_shard_mode"] == "group"
        for c in rec_unaligned["decoder_calls"]
        if c["mode"] == "decode"
    )
    assert rec_unaligned["roce_kwargs"]["gather_bytes"] == max(
        cfg_unaligned.request_capacity * (QWEN38_GEOMETRY.vocab_size // 4) * 2,
        min(128, cfg_unaligned.request_capacity) * 2048 * 2,
        64,
    )


@pytest.mark.parametrize("geometry", [QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY], ids=["qwen38", "qwen4_35b"])
def test_pcie_single_host_qsa_collectives_unchanged(monkeypatch, geometry):
    """Single-host PCIe bootstrap allocates dedicated QSA decode/prefill all-gather runtimes."""
    cfg, _, recorded = _run_bootstrap_until_decoders(
        monkeypatch,
        geometry=geometry,
        world_size=2,
        max_active=4,
        prefill_chunk=4096,
        spans_hosts=False,
    )

    assert recorded["roce_kwargs"] is None
    by_cols = {kwargs["columns"]: (kwargs, rt) for kwargs, rt in recorded["all_gather_calls"]}
    assert geometry.vocab_size in by_cols
    assert 2048 * 2 in by_cols
    assert 1024 * 2 in by_cols
    decode_kwargs, decode_rt = by_cols[2048 * 2]
    prefill_kwargs, prefill_rt = by_cols[1024 * 2]
    assert decode_kwargs["max_rows"] == min(128, cfg.request_capacity)
    assert prefill_kwargs["max_rows"] == 4096 // 2

    eligible_prefill = [c for c in recorded["decoder_calls"] if c["mode"] == "prefill" and c["capacity"] >= 512]
    eligible_decode = [c for c in recorded["decoder_calls"] if c["mode"] == "decode" and c["capacity"] <= 128]
    assert eligible_prefill and all(
        c["qsa_gather_runtime"] is prefill_rt and c["qsa_shard_mode"] == "row"
        for c in eligible_prefill
    )
    assert eligible_decode and all(
        c["qsa_gather_runtime"] is decode_rt and c["qsa_shard_mode"] == "group"
        for c in eligible_decode
    )


@pytest.mark.parametrize("geometry", [QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY], ids=["qwen38", "qwen4_35b"])
@pytest.mark.parametrize("world_size", [2, 4])
def test_prepared_sharded_qsa_disables_overlap_on_roce_preserves_pcie(monkeypatch, geometry, world_size):
    """PreparedShardedQSA disables aux-stream overlap for RoCE runtimes while preserving PCIe overlap."""

    class FakeArena(ScratchArena):
        def __init__(self):
            self.overlap = True

        @property
        def auxiliary_stream(self):
            return SimpleNamespace(cuda_stream=12345)

    class StopAfterOverlap(Exception):
        pass

    monkeypatch.setattr(qsa_sharded, "persistent_copy", lambda t: (_ for _ in ()).throw(StopAfterOverlap()))

    q_heads = geometry.num_attention_heads // world_size
    fake_attn = SimpleNamespace(
        tokens=8,
        q_heads=q_heads,
        scratch=SimpleNamespace(query=torch.zeros((8, q_heads, geometry.head_dim), dtype=torch.bfloat16)),
        plan=SimpleNamespace(query=SimpleNamespace(max_speculative_tokens=7)),
        sparse=None,
        metadata=SimpleNamespace(main_block_table=torch.zeros((1, 8), dtype=torch.int32)),
        state=SimpleNamespace(main_k_cache=torch.zeros((1, 64, 1, geometry.head_dim), dtype=torch.bfloat16)),
    )
    arena = FakeArena()
    roce_rt = _FakeRoceRuntime(world_size=world_size)
    pcie_rt = SimpleNamespace(world_size=world_size)

    roce_group = qsa_sharded.PreparedShardedQSA.__new__(qsa_sharded.PreparedShardedQSA)
    with pytest.raises(StopAfterOverlap):
        roce_group.__init__(
            fake_attn,
            mode="group",
            rank=0,
            world_size=world_size,
            gather_runtime=roce_rt,
            coordinator=None,
            session=None,
            name="qsa",
            workspace=arena,
        )
    assert roce_group.overlap is False
    assert roce_group.stream is None
    assert roce_group.stream_handle == 0

    pcie_group = qsa_sharded.PreparedShardedQSA.__new__(qsa_sharded.PreparedShardedQSA)
    with pytest.raises(StopAfterOverlap):
        pcie_group.__init__(
            fake_attn,
            mode="group",
            rank=0,
            world_size=world_size,
            gather_runtime=pcie_rt,
            coordinator=None,
            session=None,
            name="qsa",
            workspace=arena,
        )
    assert pcie_group.overlap is True
    assert pcie_group.stream is not None
    assert pcie_group.stream_handle == 12345

    pcie_row = qsa_sharded.PreparedShardedQSA.__new__(qsa_sharded.PreparedShardedQSA)
    with pytest.raises(StopAfterOverlap):
        pcie_row.__init__(
            fake_attn,
            mode="row",
            rank=0,
            world_size=world_size,
            gather_runtime=pcie_rt,
            coordinator=None,
            session=None,
            name="qsa",
            workspace=arena,
        )
    assert pcie_row.overlap is False
    assert pcie_row.stream is None
    assert pcie_row.stream_handle == 0
