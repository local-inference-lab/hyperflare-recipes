# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for cooperative SM reservation contracts across MoE builders and collectives."""

from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.scratch import ScratchArena
from hyperflare_recipes.components import collectives, moe, moe_sm103
from hyperflare_recipes.recipes.glm53.weight_gather import AttentionWeightGatherer


def test_prepared_routed_experts_inherits_arena_floor_and_fails_closed_on_collective_overlap(monkeypatch):
    seen_capacities = []
    plans = []

    def fake_plan_execution(*, experts, capacity, **kwargs):
        seen_capacities.append(capacity)
        plan = SimpleNamespace(
            capacity=capacity,
            request=lambda **kw: SimpleNamespace(**kw),
            scratch_specs=lambda: (),
        )
        plans.append(plan)
        return plan

    monkeypatch.setattr(moe.fused_moe, "plan_execution", fake_plan_execution)
    monkeypatch.setattr(moe, "declare", lambda session, requests: None)
    monkeypatch.setattr(moe, "register_finalizer", lambda session, cb, **kwargs: None)
    monkeypatch.setattr(moe, "record_numeric_tensor", lambda tensor: None)

    experts = SimpleNamespace(
        num_experts=8,
        has_csf_blocks=False,
        representation=None,
        nvfp4_csf=None,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="tensor")),
        w1_fp4=None,
        w2_fp4=None,
        w1_blockscale=None,
        w2_blockscale=None,
        w1_alphas=None,
        w2_alphas=None,
        a1_gscale=None,
        a2_gscale=None,
        _impl=SimpleNamespace(w1_fp4=None, w2_fp4=None),
    )
    source = torch.empty((4, 16), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.ones((4, 2), dtype=torch.float32)
    output = torch.empty((4, 16), dtype=torch.bfloat16)

    # Active arena floor propagates when reserve_sms=0 is passed.
    arena = ScratchArena("cpu", min_reserve_sms=4)
    owner = moe.PreparedRoutedExperts(
        source, experts, ids, weights, output,
        session=SimpleNamespace(), name="moe0", workspace=arena,
    )
    assert seen_capacities[-1].reserve_sms == 4
    # A subsequent parallel collective needing 4 SMs succeeds; needing 8 SMs fails closed.
    arena.register_parallel(SimpleNamespace(name="collective"), owner.plan, reserve_sms=4)
    with pytest.raises(ValueError, match="requires at least 8 reserved SMs"):
        arena.register_parallel(SimpleNamespace(name="roce"), owner.plan, reserve_sms=8)

    # Zero-floor arena registers reserve_sms=0; overlapping a concurrent collective fails closed.
    arena_zero = ScratchArena("cpu")
    owner_zero = moe.PreparedRoutedExperts(
        source, experts, ids, weights, output,
        session=SimpleNamespace(), name="moe1", workspace=arena_zero,
    )
    assert seen_capacities[-1].reserve_sms == 0
    with pytest.raises(ValueError, match="registered with reserve_sms=0"):
        arena_zero.register_parallel(SimpleNamespace(name="pcie_ar"), owner_zero.plan, reserve_sms=2)


def test_sm103_routed_experts_contract_forwards_reserve_sms_and_enforces_limits(monkeypatch):
    assert moe_sm103.TRTLLM_CONTRACT.semantic_version == 4
    assert moe_sm103.W4A16_CONTRACT.semantic_version == 4

    seen_queries = []

    def fake_native_plan(*, contract, query, device, scratch_bytes, materialize, compile_jobs):
        seen_queries.append((contract, query))
        return SimpleNamespace(
            contract=contract,
            query=query,
            request=lambda **kw: SimpleNamespace(**kw),
            memory_requirements=lambda: SimpleNamespace(scratch=()),
            scratch_specs=lambda: (),
            component_id=contract.component_id,
        )

    monkeypatch.setattr(moe_sm103, "native_plan", fake_native_plan)
    monkeypatch.setattr(moe_sm103, "declare", lambda session, requests: None)
    monkeypatch.setattr(moe_sm103, "register_finalizer", lambda session, cb, **kwargs: None)
    monkeypatch.setattr(moe_sm103, "record_numeric_tensor", lambda tensor: None)

    w13 = torch.empty((4, 128, 32), dtype=torch.uint8)
    w2 = torch.empty((4, 64, 32), dtype=torch.uint8)
    dummy = torch.empty((4,), dtype=torch.float32)
    cute_experts = moe_sm103.CuteW4A16Experts(
        w13=w13, w13_scale=dummy, w13_alpha=dummy,
        w2=w2, w2_scale=dummy, w2_alpha=dummy,
        scale_storage=(dummy, dummy),
    )

    for bad in (-1, True, False, 1.5):
        with pytest.raises(ValueError, match="non-negative integer"):
            moe_sm103.plan_routed_experts(cute_experts, tokens=2, top_k=2, reserve_sms=bad)

    arena = ScratchArena("cpu", min_reserve_sms=6)
    source = torch.empty((2, 64), dtype=torch.bfloat16)
    ids = torch.zeros((2, 2), dtype=torch.int32)
    weights = torch.ones((2, 2), dtype=torch.float32)
    output = torch.empty((2, 64), dtype=torch.bfloat16)

    sm103_owner = moe_sm103.Sm103RoutedExperts(
        source, cute_experts, ids, weights, output,
        session=SimpleNamespace(), name="sm103_moe", workspace=arena,
    )
    assert seen_queries[-1][0] is moe_sm103.W4A16_CONTRACT
    assert seen_queries[-1][1].reserve_sms == 6
    with pytest.raises(ValueError, match="requires at least 8 reserved SMs"):
        arena.register_parallel(SimpleNamespace(name="roce"), sm103_owner.plan, reserve_sms=8)

    # _CuteW4A16State.run forwards query.reserve_sms into launch_w4a16_moe.
    launch_calls = []
    state = moe_sm103._CuteW4A16State.__new__(moe_sm103._CuteW4A16State)
    state.experts = cute_experts
    state.query = moe_sm103.RoutedExpertsQuery("cute_w4a16", 2, 4, 64, 64, 2, reserve_sms=6)
    state.tactic = (((128, 128, 128), (1, 1), 1),)
    state.sort_names = ()
    state.launch = lambda *args, **kwargs: launch_calls.append(kwargs)
    state.run(source, ids, weights, output, torch.empty(0, dtype=torch.uint8))
    assert launch_calls[-1]["reserve_sms"] == 6

    # _TrtllmNvfp4State rejects reserve_sms above trtllm-gen's 8-SM default reservation.
    trtllm_experts = moe_sm103.TrtllmNvfp4Experts(
        w13=w13, w13_scale=dummy, w2=w2, w2_scale=dummy,
        input_global_scale=dummy[:1], output1_scale=dummy, output1_gate_scale=dummy,
        output2_scale=dummy, gate_alpha=dummy,
    )
    bad_query = moe_sm103.RoutedExpertsQuery("trtllm_nvfp4", 2, 4, 64, 64, 2, reserve_sms=9)
    with pytest.raises(ValueError, match="reserves at most 8 SMs"):
        moe_sm103._TrtllmNvfp4State(trtllm_experts, bad_query, (128, 0))


def test_collective_reserve_sms_and_concurrent_all_reduce_enforce_arena_floor(monkeypatch):
    monkeypatch.setattr(collectives, "_roce", lambda rt: getattr(rt, "is_roce", False))
    assert collectives._collective_reserve_sms(SimpleNamespace(is_roce=False)) == 2
    assert collectives._collective_reserve_sms(SimpleNamespace(is_roce=True, pipe_blocks=6)) == 6
    assert collectives._collective_reserve_sms(SimpleNamespace(is_roce=True)) == 4

    monkeypatch.setattr(collectives, "register_finalizer", lambda session, cb, **kwargs: None)
    arena = ScratchArena("cpu")
    # Avoid CUDA stream creation on CPU test host.
    monkeypatch.setattr(ScratchArena, "auxiliary_stream", property(lambda self: SimpleNamespace(cuda_stream=1)))

    reduce_op = SimpleNamespace(
        single=False,
        runtime=SimpleNamespace(is_roce=False),
        plan=SimpleNamespace(name="ar_plan"),
    )
    coop_zero = SimpleNamespace(name="coop_zero")
    arena.register_cooperative_plan(coop_zero, reserve_sms=0)
    with pytest.raises(ValueError, match="requires at least 2 reserved SMs"):
        collectives.ConcurrentAllReduce(
            reduce_op,
            send_buffer=torch.empty(4),
            parallel_plans=(coop_zero,),
            workspace=arena,
            session=SimpleNamespace(),
        )

    coop_ok = SimpleNamespace(name="coop_ok")
    arena.register_cooperative_plan(coop_ok, reserve_sms=2)
    collectives.ConcurrentAllReduce(
        reduce_op,
        send_buffer=torch.empty(4),
        parallel_plans=(coop_ok,),
        workspace=arena,
        session=SimpleNamespace(),
    )
    assert arena.reserve_sms_floor == 2


def test_glm53_weight_gatherer_register_parallel_enforces_reserve_sms(monkeypatch):
    from hyperflare_recipes.recipes.glm53 import weight_gather

    monkeypatch.setattr(weight_gather, "_roce_reserve_sms", lambda rt: rt.pipe_blocks)
    gatherer = AttentionWeightGatherer.__new__(AttentionWeightGatherer)
    gatherer.pipelined = False
    gatherer.async_roce = True
    gatherer.is_roce = True
    gatherer.runtime = SimpleNamespace(pipe_blocks=6)
    gatherer._gathers = (SimpleNamespace(single=False, plan=SimpleNamespace(name="wg_plan")),)

    arena = ScratchArena("cpu")
    undersized = SimpleNamespace(name="moe_plan")
    arena.register_cooperative_plan(undersized, reserve_sms=4)
    with pytest.raises(ValueError, match="requires at least 6 reserved SMs"):
        gatherer.register_parallel(arena, (undersized,))

    sized = SimpleNamespace(name="moe_plan_ok")
    arena.register_cooperative_plan(sized, reserve_sms=6)
    gatherer.register_parallel(arena, (sized,))
    assert arena.reserve_sms_floor == 6


@pytest.mark.parametrize(
    ("pipelined", "split_moe", "is_roce", "pipe_blocks", "expected_reserve"),
    [
        (False, False, False, 4, 0),
        (True, False, False, 4, 2),
        (True, True, False, 4, 4),
        (True, False, True, 6, 6),
        (True, True, True, 6, 6),
    ],
)
def test_kimi3_pipelined_latent_moe_reserves_sms_without_split_moe(
    monkeypatch, pipelined, split_moe, is_roce, pipe_blocks, expected_reserve,
):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.kimi3 import decoder as kimi_decoder

    captured = {}

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.output = torch.empty((2, 8), dtype=torch.bfloat16)
            self.plan = SimpleNamespace(name="stub_plan")
            self.parts = [SimpleNamespace(plan=self.plan)]
            self.bounds = (0, 2)

        def functional(self, **kwargs):
            return self

        def enable_concurrent(self, **kwargs):
            return self

        @staticmethod
        def fits(*args, **kwargs):
            return True

    class _StubMLP(_StubOp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.gate_up = _StubOp()
            self.down = _StubOp()

    class _StubExperts(_StubOp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured["reserve_sms"] = kwargs.get("reserve_sms")

    monkeypatch.setattr(kimi_decoder, "prepare_projection", lambda *a, **kw: _StubOp())
    monkeypatch.setattr(kimi_decoder, "UnquantizedProjection", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedChunkedAllReduce", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedChunkedAllGather", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedColumnPairGather", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedRowToColAllToAll", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedRouter", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedMLP", _StubMLP)
    monkeypatch.setattr(kimi_decoder, "PreparedRoutedExperts", _StubExperts)
    monkeypatch.setattr(kimi_decoder, "ConcurrentReduceScatter", _StubOp)
    monkeypatch.setattr(kimi_decoder, "ConcurrentAllReduce", _StubOp)
    monkeypatch.setattr(kimi_decoder, "ConcurrentChunkedAllReduce", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedReduceScatter", _StubOp)
    monkeypatch.setattr(kimi_decoder, "_runtime_accepts_chunk", lambda *a, **kw: True)
    monkeypatch.setattr(kimi_decoder, "_collective_reserve_sms", lambda rt: pipe_blocks if is_roce else 2)

    shard = TensorParallelShard(rank=0, world_size=2)
    config = SimpleNamespace(
        text={
            "routed_expert_hidden_size": 8,
            "num_experts": 8,
            "num_experts_per_token": 2,
            "routed_scaling_factor": 1.0,
            "rms_norm_eps": 1e-6,
        }
    )
    weights = {
        "router": torch.empty((4, 16), dtype=torch.float32),
        "latent_down": object(),
        "latent_down_rows": object(),
        "latent_up": object(),
        "latent_norm": torch.ones((8,), dtype=torch.bfloat16),
        "correction": object(),
        "experts": object(),
        "shared": object(),
    }
    source = torch.empty((4, 16), dtype=torch.bfloat16)
    storage = SimpleNamespace(hidden_columns=None, latent_begin=0, row_tuning=None)
    workspace = ScratchArena("cpu")
    runtime = SimpleNamespace(world_size=2, rank=0)
    kimi_decoder.PreparedLatentMoE(
        weights,
        source,
        config,
        shard,
        runtime=runtime,
        router_runtime=runtime,
        coordinator=None,
        session=SimpleNamespace(),
        name="kimi_moe",
        workspace=workspace,
        storage=storage,
        prefill_route_runtime=runtime if pipelined else None,
        chunk_rows=2 if pipelined else None,
        row_shard_prefill=split_moe,
        split_moe=split_moe,
    )
    assert captured["reserve_sms"] == expected_reserve
