# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist

from ignition.components.sampling import DeviceRequestState, RUNNING
from ignition.preparation.aot import aot_forward

from hyperflare_recipes.components.speculation import SpeculativeRngState
from hyperflare_recipes.components.vocabulary_sampling import (
    PreparedVocabularyBlockVerification,
    PreparedVocabularySoftmax,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


class _StepGateFwd:
    def __init__(self, op_eager, verify_op, logits, pending, seeds, offsets, limits,
                 target_p, target_v, target_tm, out_q, out_v, out_t, out_tm, out_conf,
                 out_acc_valid, out_acc_offered):
        self.op_eager, self.verify_op = op_eager, verify_op
        self.logits, self.pending, self.seeds, self.offsets, self.limits = logits, pending, seeds, offsets, limits
        self.target_p, self.target_v, self.target_tm = target_p, target_v, target_tm
        self.out_q, self.out_v, self.out_t, self.out_tm, self.out_conf = out_q, out_v, out_t, out_tm, out_conf
        self.out_acc_valid, self.out_acc_offered = out_acc_valid, out_acc_offered

    def __call__(self):
        self.op_eager.run(
            self.logits, self.out_t, pending=self.pending, seeds=self.seeds, offsets=self.offsets,
            probabilities=self.out_q, valid=self.out_v, tokens=self.out_t,
            tile_masses=self.out_tm, token_limits=self.limits, confidence=self.out_conf,
        )
        acc = self.verify_op.run(
            self.out_q, self.out_t, self.target_p, self.out_v, self.target_v,
            token_limits=self.limits, draft_tile_masses=self.out_tm, target_tile_masses=self.target_tm,
        )
        self.out_acc_valid.copy_(acc.valid)
        self.out_acc_offered.copy_(acc.offered_drafts)


@pytest.mark.parametrize("batch,width,fp8", [(1, 7, True), (4, 7, True), (16, 7, False)])
@torch.no_grad()
def test_proposal_step_gates_skip_inactive_steps_0ulp_and_cudagraph(batch, width, fp8):
    """Per-step proposal gating skips steps >= max(limits - 1) with 0-ULP parity under CUDAGraph."""
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.speculation import DRAFT_RNG_DOMAIN

    torch._dynamo.reset()
    device = torch.device("cuda:0")
    vocab = 1024
    rank = 64
    blocks = (vocab + 255) // 256
    gen = torch.Generator(device="cpu").manual_seed(777 + batch * 17 + int(fp8))

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=max(16, batch))
    state.status.fill_(RUNNING)
    state.generation.fill_(11)
    state.seed[:batch].copy_(torch.arange(batch, dtype=torch.int64) + 9001)
    state.parameters[:batch].copy_(torch.tensor([0.8, 1.0, 0.0, 1.0, 0.0, 0.0]))
    state.top_k.fill_(-1)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    epochs = torch.full((batch,), 11, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)

    emb = (torch.randn((vocab, rank), generator=gen) * 0.1).to(device=device, dtype=torch.bfloat16)
    head_bf16 = (torch.randn((vocab, rank), generator=gen) * 0.1).to(device=device, dtype=torch.bfloat16)
    head = fp8_markov_head(head_bf16) if fp8 else head_bf16
    logits = (torch.randn((batch, width, vocab), generator=gen) * 0.5).to(device=device, dtype=torch.bfloat16)
    pending = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64).to(device)
    seeds = state.seed[:batch].view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 123, dtype=torch.int64, device=device)
    limits = torch.full((batch,), 3, dtype=torch.int32, device=device)

    # Eager check: verify step_gates tensor values and skipped-step storage preservation.
    e_probs = torch.full((batch, width, vocab), -99.0, dtype=torch.float32, device=device)
    e_valid = torch.ones((batch, width), dtype=torch.bool, device=device)
    e_tokens = torch.full((batch, width), -7, dtype=torch.int64, device=device)
    e_masses = torch.full((batch, width, blocks), -55.0, dtype=torch.float32, device=device)
    e_conf = torch.full((batch, width), -33.0, dtype=torch.float32, device=device)
    op_eager = PreparedVocabularySoftmax(
        logits, e_probs, e_valid, state, slots, epochs, live, e_tokens,
        start=0, runtime=None, session=None, coordinator=None, name="stepgate.eager",
        embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
        tokens=e_tokens, tile_masses=e_masses, token_limits=limits, confidence=e_conf,
    )
    assert op_eager.step_gated
    op_eager.prepare()
    # Reference without token_limits (computes all steps unconditionally).
    ref_probs = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
    ref_valid = torch.empty((batch, width), dtype=torch.bool, device=device)
    ref_tokens = torch.zeros((batch, width), dtype=torch.int64, device=device)
    ref_masses = torch.empty((batch, width, blocks), dtype=torch.float32, device=device)
    ref_conf = torch.empty((batch, width), dtype=torch.float32, device=device)
    op_ref = PreparedVocabularySoftmax(
        logits, ref_probs, ref_valid, state, slots, epochs, live, ref_tokens,
        start=0, runtime=None, session=None, coordinator=None, name="stepgate.ref",
        embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
        tokens=ref_tokens, tile_masses=ref_masses, token_limits=None, confidence=ref_conf,
    )
    assert not op_ref.step_gated
    op_ref.prepare()

    op_eager()
    op_ref()
    torch.cuda.synchronize()
    # max(limits - 1) == 2 -> steps 0, 1 open; steps 2..6 closed.
    gates = op_eager.scratch["step_gates"][:, 0].tolist()
    assert gates == [1, 1] + [0] * (width - 2)
    assert e_valid[:, :2].all() and not e_valid[:, 2:].any()
    assert (e_tokens[:, 2:] == 0).all()
    assert (e_conf[:, 2:] == 0.0).all()
    assert torch.equal(e_tokens[:, :2], ref_tokens[:, :2])
    assert torch.equal(e_probs[:, :2].view(torch.int32), ref_probs[:, :2].view(torch.int32))
    assert torch.equal(e_masses[:, :2].view(torch.int32), ref_masses[:, :2].view(torch.int32))
    assert torch.equal(e_conf[:, :2].view(torch.int32), ref_conf[:, :2].view(torch.int32))
    # Inactive steps >= max_drafts did NOT touch tile_masses (sentinel preserved).
    assert (e_masses[:, 2:] == -55.0).all()

    # Functional + AOT + CUDAGraph replay across varying dynamic token_limits + BlockVerification.
    rng_g = SpeculativeRngState.allocate(device, capacity=max(16, batch))
    rng_g.generation.fill_(11)
    target_p = torch.full((batch, width + 1, vocab), 1.0 / vocab, dtype=torch.float32, device=device)
    target_tm = torch.full((batch, width + 1, blocks), 256.0 / vocab, dtype=torch.float32, device=device)
    target_v = torch.ones((batch, width + 1), dtype=torch.bool, device=device)

    verify_op = PreparedVocabularyBlockVerification(
        e_probs, e_tokens, target_p, state, slots, epochs, live,
        start=0, runtime=None, session=None, coordinator=None, name="stepgate.verify",
        rng=rng_g, draft_valid=e_valid, target_valid=target_v, token_limits=limits,
        draft_tile_masses=e_masses, target_tile_masses=target_tm,
    )
    verify_op.prepare()
    op_eager.functional(session=None)
    verify_op.functional(session=None)

    out_q = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
    out_v = torch.empty((batch, width), dtype=torch.bool, device=device)
    out_t = torch.empty((batch, width), dtype=torch.int64, device=device)
    out_tm = torch.empty((batch, width, blocks), dtype=torch.float32, device=device)
    out_conf = torch.empty((batch, width), dtype=torch.float32, device=device)
    out_acc_valid = torch.empty((batch,), dtype=torch.bool, device=device)
    out_acc_offered = torch.empty((batch,), dtype=torch.int32, device=device)

    fwd = _StepGateFwd(
        op_eager, verify_op, logits, pending, seeds, offsets, limits,
        target_p, target_v, target_tm, out_q, out_v, out_t, out_tm, out_conf,
        out_acc_valid, out_acc_offered,
    )
    compiled = aot_forward(fwd)
    compiled(fwd)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(fwd)
    try:
        # Test dynamic limit transitions: 1 (0 drafts), mixed [4, 2, ...], full 8 (7 drafts).
        test_schedules = [
            [1] * batch,
            [min(width + 1, 2 + (r % 4)) for r in range(batch)],
            [width + 1] * batch,
        ]
        for sched in test_schedules:
            limits.copy_(torch.tensor(sched, dtype=torch.int32, device=device))
            out_tm.fill_(float("nan"))
            out_v.fill_(True)
            out_t.fill_(-1)
            out_conf.fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            assert out_acc_valid.all()
            for r, lim in enumerate(sched):
                nd = lim - 1
                assert int(out_acc_offered[r].item()) == nd
                if nd > 0:
                    assert out_v[r, :nd].all()
                    assert torch.equal(out_t[r, :nd], ref_tokens[r, :nd])
                    assert torch.equal(out_q[r, :nd].view(torch.int32), ref_probs[r, :nd].view(torch.int32))
                    assert torch.equal(out_conf[r, :nd].view(torch.int32), ref_conf[r, :nd].view(torch.int32))
                if nd < width:
                    assert not out_v[r, nd:].any()
                    assert (out_t[r, nd:] == 0).all()
                    assert (out_conf[r, nd:] == 0.0).all()
    finally:
        graph.reset()


class _RunStepGateFwd:
    def __init__(self, op, verify_op, width, logits, pending, seeds, offsets, limits,
                 target_p, target_v, target_tm, out_q, out_v, out_t, out_tm, out_conf,
                 out_acc_valid, out_acc_offered):
        self.op, self.verify_op, self.width = op, verify_op, width
        self.logits, self.pending, self.seeds, self.offsets, self.limits = logits, pending, seeds, offsets, limits
        self.target_p, self.target_v, self.target_tm = target_p, target_v, target_tm
        self.out_q, self.out_v, self.out_t, self.out_tm, self.out_conf = out_q, out_v, out_t, out_tm, out_conf
        self.out_acc_valid, self.out_acc_offered = out_acc_valid, out_acc_offered

    def __call__(self):
        step_gates = self.op.prepare_proposal_step_gates(
            self.limits, valid=self.out_v, tokens=self.out_t, confidence=self.out_conf,
        )
        for step in range(self.width):
            self.op.run_step(
                step, self.logits, self.out_t, pending=self.pending, seeds=self.seeds, offsets=self.offsets,
                probabilities=self.out_q, valid=self.out_v, tokens=self.out_t,
                tile_masses=self.out_tm, token_limits=self.limits, confidence=self.out_conf,
                step_gates=step_gates,
            )
        acc = self.verify_op.run(
            self.out_q, self.out_t, self.target_p, self.out_v, self.target_v,
            token_limits=self.limits, draft_tile_masses=self.out_tm, target_tile_masses=self.target_tm,
        )
        self.out_acc_valid.copy_(acc.valid)
        self.out_acc_offered.copy_(acc.offered_drafts)


@torch.no_grad()
def test_proposal_step_gates_run_step_once_per_round_cudagraph(monkeypatch):
    """prepare_proposal_step_gates + run_step launches gate prep once per round under CUDAGraph."""
    from hyperflare_recipes.components import vocabulary_sampling as vs
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.speculation import DRAFT_RNG_DOMAIN

    torch._dynamo.reset()
    device = torch.device("cuda:0")
    batch, width, vocab, rank = 4, 7, 1024, 64
    blocks = (vocab + 255) // 256
    gen = torch.Generator(device="cpu").manual_seed(911)

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=16)
    state.status.fill_(RUNNING)
    state.generation.fill_(5)
    state.seed[:batch].copy_(torch.arange(batch, dtype=torch.int64) + 301)
    state.parameters[:batch].copy_(torch.tensor([0.7, 1.0, 0.0, 1.0, 0.0, 0.0]))
    state.top_k.fill_(-1)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    epochs = torch.full((batch,), 5, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)

    emb = (torch.randn((vocab, rank), generator=gen) * 0.1).to(device=device, dtype=torch.bfloat16)
    head = fp8_markov_head((torch.randn((vocab, rank), generator=gen) * 0.1).to(device=device, dtype=torch.bfloat16))
    logits = (torch.randn((batch, width, vocab), generator=gen) * 0.5).to(device=device, dtype=torch.bfloat16)
    pending = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64).to(device)
    seeds = state.seed[:batch].view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 77, dtype=torch.int64, device=device)
    limits = torch.full((batch,), width + 1, dtype=torch.int32, device=device)

    ref_probs = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
    ref_valid = torch.empty((batch, width), dtype=torch.bool, device=device)
    ref_tokens = torch.zeros((batch, width), dtype=torch.int64, device=device)
    ref_masses = torch.empty((batch, width, blocks), dtype=torch.float32, device=device)
    ref_conf = torch.empty((batch, width), dtype=torch.float32, device=device)
    op_ref = PreparedVocabularySoftmax(
        logits, ref_probs, ref_valid, state, slots, epochs, live, ref_tokens,
        start=0, runtime=None, session=None, coordinator=None, name="runstep.ref",
        embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
        tokens=ref_tokens, tile_masses=ref_masses, token_limits=None, confidence=ref_conf,
    )
    op_ref.prepare()
    op_ref()
    torch.cuda.synchronize()

    e_probs = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
    e_valid = torch.empty((batch, width), dtype=torch.bool, device=device)
    e_tokens = torch.zeros((batch, width), dtype=torch.int64, device=device)
    e_masses = torch.empty((batch, width, blocks), dtype=torch.float32, device=device)
    e_conf = torch.empty((batch, width), dtype=torch.float32, device=device)
    op = PreparedVocabularySoftmax(
        logits, e_probs, e_valid, state, slots, epochs, live, e_tokens,
        start=0, runtime=None, session=None, coordinator=None, name="runstep.gated",
        embedding=emb, head=head, pending=pending, seeds=seeds, offsets=offsets,
        tokens=e_tokens, tile_masses=e_masses, token_limits=limits, confidence=e_conf,
    )
    assert op.step_gated
    op.prepare()

    rng_g = SpeculativeRngState.allocate(device, capacity=16)
    rng_g.generation.fill_(5)
    target_p = torch.full((batch, width + 1, vocab), 1.0 / vocab, dtype=torch.float32, device=device)
    target_tm = torch.full((batch, width + 1, blocks), 256.0 / vocab, dtype=torch.float32, device=device)
    target_v = torch.ones((batch, width + 1), dtype=torch.bool, device=device)
    verify_op = PreparedVocabularyBlockVerification(
        e_probs, e_tokens, target_p, state, slots, epochs, live,
        start=0, runtime=None, session=None, coordinator=None, name="runstep.verify",
        rng=rng_g, draft_valid=e_valid, target_valid=target_v, token_limits=limits,
        draft_tile_masses=e_masses, target_tile_masses=target_tm,
    )
    verify_op.prepare()
    op.functional(session=None)
    verify_op.functional(session=None)

    out_q = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
    out_v = torch.empty((batch, width), dtype=torch.bool, device=device)
    out_t = torch.empty((batch, width), dtype=torch.int64, device=device)
    out_tm = torch.empty((batch, width, blocks), dtype=torch.float32, device=device)
    out_conf = torch.empty((batch, width), dtype=torch.float32, device=device)
    out_acc_valid = torch.empty((batch,), dtype=torch.bool, device=device)
    out_acc_offered = torch.empty((batch,), dtype=torch.int32, device=device)

    gate_prep_launches = []
    orig_launch = vs.launch_triton

    def _counting_launch(kernel, compiled, args, grid, **options):
        if kernel is vs._prepare_proposal_step_gates:
            gate_prep_launches.append(1)
        return orig_launch(kernel, compiled, args, grid, **options)

    fwd = _RunStepGateFwd(
        op, verify_op, width, logits, pending, seeds, offsets, limits,
        target_p, target_v, target_tm, out_q, out_v, out_t, out_tm, out_conf,
        out_acc_valid, out_acc_offered,
    )
    # Verify eager functional execution launches _prepare_proposal_step_gates exactly ONCE across all 7 run_step calls.
    monkeypatch.setattr(vs, "launch_triton", _counting_launch)
    fwd()
    torch.cuda.synchronize()
    assert len(gate_prep_launches) == 1
    monkeypatch.undo()

    # Verify the traced FX graph also contains exactly ONE _prepare_proposal_step_gates kernel launch.
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
    from torch.fx.experimental.proxy_tensor import make_fx

    traced = make_fx(fwd)()
    traced_gate_prep = sum(
        1
        for node in traced.graph.nodes
        if node.op == "call_function"
        and "triton_kernel_wrapper" in str(node.target)
        and (
            kernel_side_table.get_kernel(node.kwargs["kernel_idx"]) is vs._prepare_proposal_step_gates
            or getattr(kernel_side_table.get_kernel(node.kwargs["kernel_idx"]), "fn", None)
            is vs._prepare_proposal_step_gates
        )
    )
    assert traced_gate_prep == 1

    compiled = aot_forward(fwd)
    compiled(fwd)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(fwd)
    try:
        schedules = [
            ([0, 0, 0, 0], batch, [RUNNING] * batch),
            ([1, 1, 1, 1], batch, [RUNNING] * batch),
            ([5, 2, 1, 0], batch, [RUNNING] * batch),
            ([width + 1] * batch, batch, [RUNNING] * batch),
            # Non-live rows with stale nonzero limits: row 1 not RUNNING, rows 2..3 >= live_rows.
            ([3, 8, 8, 8], 2, [RUNNING, 0, RUNNING, RUNNING]),
        ]
        for sched, nlive, statuses in schedules:
            limits.copy_(torch.tensor(sched, dtype=torch.int32, device=device))
            live.fill_(nlive)
            state.status[:batch].copy_(torch.tensor(statuses, dtype=torch.int32, device=device))
            out_tm.fill_(-42.0)
            out_v.fill_(True)
            out_t.fill_(-1)
            out_conf.fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            eff_drafts = [
                max(0, lim - 1) if (r < nlive and statuses[r] == RUNNING) else 0
                for r, lim in enumerate(sched)
            ]
            max_d = max(eff_drafts)
            if max_d < width:
                assert (out_tm[:, max_d:] == -42.0).all()
            for r, (lim, nd) in enumerate(zip(sched, eff_drafts)):
                row_live = r < nlive and statuses[r] == RUNNING
                assert bool(out_acc_valid[r].item()) == (row_live and lim >= 1)
                if nd > 0:
                    assert out_v[r, :nd].all()
                    assert torch.equal(out_t[r, :nd], ref_tokens[r, :nd])
                    assert torch.equal(out_q[r, :nd].view(torch.int32), ref_probs[r, :nd].view(torch.int32))
                    assert torch.equal(out_tm[r, :nd].view(torch.int32), ref_masses[r, :nd].view(torch.int32))
                    assert torch.equal(out_conf[r, :nd].view(torch.int32), ref_conf[r, :nd].view(torch.int32))
                if nd < width:
                    assert not out_v[r, nd:].any()
                    assert (out_t[r, nd:] == 0).all()
                    assert (out_conf[r, nd:] == 0.0).all()
    finally:
        graph.reset()


class _TempZeroFwd:
    def __init__(self, proposal_op, target_op, verify_op, draft_logits, target_logits, pending,
                 seeds, offsets, limits, out_q, out_qv, out_qt,
                 out_qtm, out_conf, out_pv, out_acc_valid, out_acc_tokens, out_acc_offered):
        self.proposal_op, self.target_op, self.verify_op = proposal_op, target_op, verify_op
        self.draft_logits, self.target_logits = draft_logits, target_logits
        self.pending, self.seeds, self.offsets, self.limits = pending, seeds, offsets, limits
        self.out_q, self.out_qv, self.out_qt = out_q, out_qv, out_qt
        self.out_qtm, self.out_conf, self.out_pv = out_qtm, out_conf, out_pv
        self.out_acc_valid = out_acc_valid
        self.out_acc_tokens = out_acc_tokens
        self.out_acc_offered = out_acc_offered

    def __call__(self):
        self.proposal_op.run(
            self.draft_logits, self.out_qt, pending=self.pending, seeds=self.seeds, offsets=self.offsets,
            probabilities=self.out_q, valid=self.out_qv, tokens=self.out_qt,
            tile_masses=self.out_qtm, token_limits=self.limits, confidence=self.out_conf,
        )
        target_tm = torch.empty(
            (self.target_logits.shape[0], self.target_logits.shape[1], self.out_qtm.shape[2]),
            dtype=torch.float32, device=self.target_logits.device,
        )
        target_p, target_v, _ = self.target_op.run(
            self.target_logits, self.out_qt, tile_masses=target_tm, token_limits=self.limits,
        )
        self.out_pv.copy_(target_v)
        acc = self.verify_op.run(
            self.out_q, self.out_qt, target_p, self.out_qv, target_v,
            token_limits=self.limits, draft_tile_masses=self.out_qtm, target_tile_masses=target_tm,
        )
        self.out_acc_valid.copy_(acc.valid)
        self.out_acc_tokens.copy_(acc.token_ids)
        self.out_acc_offered.copy_(acc.offered_drafts)


@torch.no_grad()
def test_proposal_step_gates_temperature_zero_cudagraph():
    """Step gating preserves 0-ULP parity with temperature=0 and all-zero limits."""
    from hyperflare_recipes.components.speculation import DRAFT_RNG_DOMAIN

    torch._dynamo.reset()
    device = torch.device("cuda:0")
    batch, width, vocab = 4, 7, 1024
    blocks = (vocab + 255) // 256
    gen = torch.Generator(device="cpu").manual_seed(2026)

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=16)
    state.status.fill_(RUNNING)
    state.generation.fill_(19)
    state.seed[:batch].copy_(torch.arange(batch, dtype=torch.int64) + 555)
    # Rows 0, 1, 2 greedy (temperature=0.0); row 3 stochastic (temperature=0.8).
    temps = [0.0, 0.0, 0.0, 0.8]
    for r, t in enumerate(temps):
        state.parameters[r].copy_(torch.tensor([t, 1.0, 0.0, 1.0, 0.0, 0.0]))
    state.top_k.fill_(-1)
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    epochs = torch.full((batch,), 19, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)

    draft_logits = (torch.randn((batch, width, vocab), generator=gen) * 0.7).to(device=device, dtype=torch.bfloat16)
    target_logits = (torch.randn((batch, width + 1, vocab), generator=gen) * 1.5).to(device=device, dtype=torch.float32)
    pending = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64).to(device)
    seeds = state.seed[:batch].view(torch.int64) ^ DRAFT_RNG_DOMAIN
    offsets = torch.full((batch,), 41, dtype=torch.int64, device=device)
    limits = torch.full((batch,), width + 1, dtype=torch.int32, device=device)

    # Ungated reference (token_limits=None).
    ref_q = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
    ref_qv = torch.empty((batch, width), dtype=torch.bool, device=device)
    ref_qt = torch.zeros((batch, width), dtype=torch.int64, device=device)
    ref_qtm = torch.empty((batch, width, blocks), dtype=torch.float32, device=device)
    ref_conf = torch.empty((batch, width), dtype=torch.float32, device=device)
    ref_proposal = PreparedVocabularySoftmax(
        draft_logits, ref_q, ref_qv, state, slots, epochs, live, ref_qt,
        start=0, runtime=None, session=None, coordinator=None, name="tzc.ref",
        pending=pending, seeds=seeds, offsets=offsets, tokens=ref_qt,
        tile_masses=ref_qtm, token_limits=None, confidence=ref_conf,
    )
    assert not ref_proposal.step_gated
    ref_proposal.prepare()

    # Step-gated proposal + target + verification.
    g_q = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
    g_qv = torch.empty((batch, width), dtype=torch.bool, device=device)
    g_qt = torch.zeros((batch, width), dtype=torch.int64, device=device)
    g_qtm = torch.empty((batch, width, blocks), dtype=torch.float32, device=device)
    g_conf = torch.empty((batch, width), dtype=torch.float32, device=device)
    g_proposal = PreparedVocabularySoftmax(
        draft_logits, g_q, g_qv, state, slots, epochs, live, g_qt,
        start=0, runtime=None, session=None, coordinator=None, name="tzc.gated",
        pending=pending, seeds=seeds, offsets=offsets, tokens=g_qt,
        tile_masses=g_qtm, token_limits=limits, confidence=g_conf,
    )
    assert g_proposal.step_gated
    g_proposal.prepare()

    t_p = torch.empty((batch, width + 1, vocab), dtype=torch.float32, device=device)
    t_v = torch.empty((batch, width + 1), dtype=torch.bool, device=device)
    t_tm = torch.empty((batch, width + 1, blocks), dtype=torch.float32, device=device)
    g_target = PreparedVocabularySoftmax(
        target_logits, t_p, t_v, state, slots, epochs, live, g_qt,
        start=0, runtime=None, session=None, coordinator=None, name="tzc.target",
        tile_masses=t_tm, token_limits=limits,
    )
    g_target.prepare()

    rng_g = SpeculativeRngState.allocate(device, capacity=16)
    rng_g.generation.fill_(19)
    g_verify = PreparedVocabularyBlockVerification(
        g_q, g_qt, t_p, state, slots, epochs, live,
        start=0, runtime=None, session=None, coordinator=None, name="tzc.verify",
        rng=rng_g, draft_valid=g_qv, target_valid=t_v, token_limits=limits,
        draft_tile_masses=g_qtm, target_tile_masses=t_tm,
    )
    g_verify.prepare()
    g_proposal.functional(session=None)
    g_target.functional(session=None)
    g_verify.functional(session=None)

    out_q = torch.empty((batch, width, vocab), dtype=torch.float32, device=device)
    out_qv = torch.empty((batch, width), dtype=torch.bool, device=device)
    out_qt = torch.empty((batch, width), dtype=torch.int64, device=device)
    out_qtm = torch.empty((batch, width, blocks), dtype=torch.float32, device=device)
    out_conf = torch.empty((batch, width), dtype=torch.float32, device=device)
    out_pv = torch.empty((batch, width + 1), dtype=torch.bool, device=device)
    out_acc_valid = torch.empty((batch,), dtype=torch.bool, device=device)
    out_acc_tokens = torch.empty((batch, width + 1), dtype=torch.int64, device=device)
    out_acc_offered = torch.empty((batch,), dtype=torch.int32, device=device)

    fwd = _TempZeroFwd(
        g_proposal, g_target, g_verify, draft_logits, target_logits, pending,
        seeds, offsets, limits, out_q, out_qv, out_qt,
        out_qtm, out_conf, out_pv, out_acc_valid, out_acc_tokens, out_acc_offered,
    )
    compiled = aot_forward(fwd)
    compiled(fwd)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(fwd)
    try:
        cases = [
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [5, 3, 1, 4],
            [width + 1] * batch,
        ]
        for sched in cases:
            limits.copy_(torch.tensor(sched, dtype=torch.int32, device=device))
            ref_proposal()
            torch.cuda.synchronize()

            out_qtm.fill_(-77.0)
            out_qv.fill_(True)
            out_qt.fill_(-1)
            out_conf.fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before

            max_d = max(max(0, lim - 1) for lim in sched)
            if max_d < width:
                assert (out_qtm[:, max_d:] == -77.0).all()
            for r, lim in enumerate(sched):
                nd = max(0, lim - 1)
                assert bool(out_acc_valid[r].item()) == (lim >= 1)
                assert int(out_acc_offered[r].item()) == nd
                if nd > 0:
                    assert out_qv[r, :nd].all()
                    assert torch.equal(out_qt[r, :nd], ref_qt[r, :nd])
                    assert torch.equal(out_q[r, :nd].view(torch.int32), ref_q[r, :nd].view(torch.int32))
                    assert torch.equal(out_conf[r, :nd].view(torch.int32), ref_conf[r, :nd].view(torch.int32))
                if nd < width:
                    assert not out_qv[r, nd:].any()
                    assert (out_qt[r, nd:] == 0).all()
                    assert (out_conf[r, nd:] == 0.0).all()
                # For greedy rows with lim == 1 (0 drafts), emitted token 0 must be exact argmax of target_logits.
                if temps[r] == 0.0 and lim == 1:
                    expected_tok = int(target_logits[r, 0].argmax().item())
                    assert int(out_acc_tokens[r, 0].item()) == expected_tok
    finally:
        graph.reset()


class _TP4StepGatePipeline:
    def __init__(self, proposal, target, verify, width, base, target_logits, pending, seeds, offsets, limits,
                 out_q, out_qv, out_qt, out_qtm, out_conf, out_p, out_pv, out_ptm,
                 out_acc_tokens, out_acc_valid, out_acc_offered, out_acc_accepted):
        self.proposal, self.target, self.verify, self.width = proposal, target, verify, width
        self.base, self.target_logits = base, target_logits
        self.pending, self.seeds, self.offsets, self.limits = pending, seeds, offsets, limits
        self.out_q, self.out_qv, self.out_qt, self.out_qtm, self.out_conf = out_q, out_qv, out_qt, out_qtm, out_conf
        self.out_p, self.out_pv, self.out_ptm = out_p, out_pv, out_ptm
        self.out_acc_tokens = out_acc_tokens
        self.out_acc_valid = out_acc_valid
        self.out_acc_offered = out_acc_offered
        self.out_acc_accepted = out_acc_accepted

    def __call__(self):
        step_gates = self.proposal.prepare_proposal_step_gates(
            self.limits, valid=self.out_qv, tokens=self.out_qt, confidence=self.out_conf,
        )
        for step in range(self.width):
            self.proposal.run_step(
                step, self.base, self.out_qt, pending=self.pending, seeds=self.seeds, offsets=self.offsets,
                probabilities=self.out_q, valid=self.out_qv, tokens=self.out_qt,
                tile_masses=self.out_qtm, token_limits=self.limits, confidence=self.out_conf,
                step_gates=step_gates,
            )
        self.target.run(
            self.target_logits, self.out_qt, probabilities=self.out_p, valid=self.out_pv,
            tile_masses=self.out_ptm, token_limits=self.limits,
        )
        acc = self.verify.run(
            self.out_q, self.out_qt, self.out_p, self.out_qv, self.out_pv,
            token_limits=self.limits, draft_tile_masses=self.out_qtm, target_tile_masses=self.out_ptm,
        )
        self.out_acc_tokens.copy_(acc.token_ids)
        self.out_acc_valid.copy_(acc.valid)
        self.out_acc_offered.copy_(acc.offered_drafts)
        self.out_acc_accepted.copy_(acc.accepted_drafts)


def _tp4_step_gate_rank(rank, rendezvous):
    from hyperflare_recipes.components.collectives import create_all_gather_runtime
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.speculation import DRAFT_RNG_DOMAIN
    from ignition.preparation.collectives import CollectivePreparation
    from ignition.preparation.tuning import RecordedPreparationSession

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(minutes=3)
    )
    runtime = None
    graph = None
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        batch, width, vocab, local, features = 4, 7, 1024, 256, 64
        blocks = (local + 255) // 256
        # SUMMARY_WORDS=32 FP32 == 64 BF16 columns per rank -> 256 BF16 columns at TP4.
        runtime = create_all_gather_runtime(
            dist.group.WORLD, device, max_rows=batch * (width + 1), columns=256
        )
        gen = torch.Generator().manual_seed(4040)
        full_base = (torch.randn(batch, width, vocab, generator=gen) * 0.5).to(device, torch.bfloat16)
        full_target = (torch.randn(batch, width + 1, vocab, generator=gen) * 0.5).to(device, torch.float32)
        embedding = (torch.randn(vocab, features, generator=gen) * 0.1).to(device, torch.bfloat16)
        full_head_bf16 = (torch.randn(vocab, features, generator=gen) * 0.1).to(device, torch.bfloat16)
        start = rank * local
        base = full_base[:, :, start:start + local].contiguous()
        target_logits = full_target[:, :, start:start + local].contiguous()
        local_head = fp8_markov_head(full_head_bf16[start:start + local].contiguous())
        full_fp8 = fp8_markov_head(full_head_bf16)
        full_head_deq = (full_fp8.values.float() * full_fp8.scale[:, None]).contiguous()

        state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=16)
        state.status.fill_(RUNNING)
        state.generation.fill_(13)
        state.seed[:batch].copy_(torch.arange(batch, device=device, dtype=torch.int64) + 700)
        state.parameters[:batch].copy_(torch.tensor([0.9, 1.0, 0.0, 1.0, 0.0, 0.0], device=device))
        state.top_k.fill_(-1)
        slots = torch.arange(batch, device=device, dtype=torch.int32)
        epochs = torch.full((batch,), 13, device=device, dtype=torch.int64)
        live = torch.tensor([batch], device=device, dtype=torch.int32)
        pending = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64).to(device)
        seeds = state.seed[:batch].view(torch.int64) ^ DRAFT_RNG_DOMAIN
        offsets = torch.full((batch,), 512, device=device, dtype=torch.int64)
        limits = torch.full((batch,), width + 1, device=device, dtype=torch.int32)
        rng = SpeculativeRngState.allocate(device, capacity=16)
        rng.generation.fill_(13)

        q = torch.empty((batch, width, local), dtype=torch.float32, device=device)
        qv = torch.empty((batch, width), dtype=torch.bool, device=device)
        qt = torch.zeros((batch, width), dtype=torch.int64, device=device)
        qtm = torch.empty((batch, width, blocks), dtype=torch.float32, device=device)
        qconf = torch.empty((batch, width), dtype=torch.float32, device=device)
        p = torch.empty((batch, width + 1, local), dtype=torch.float32, device=device)
        pv = torch.empty((batch, width + 1), dtype=torch.bool, device=device)
        ptm = torch.empty((batch, width + 1, blocks), dtype=torch.float32, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint="tp4-step-gates-dcp",
            workload_schema="tp4-gated-proposal",
            numerical_policy="fp32",
            coordinator=coordinator,
            compile_workers=4,
            autotune_effort="off",
        ) as session:
            opts = dict(start=start, runtime=runtime, session=session, coordinator=coordinator)
            proposal = PreparedVocabularySoftmax(
                base, q, qv, state, slots, epochs, live, qt,
                **opts, name="tp4.proposal",
                embedding=embedding, head=local_head, pending=pending,
                seeds=seeds, offsets=offsets, tokens=qt,
                tile_masses=qtm, token_limits=limits, confidence=qconf,
            )
            assert proposal.step_gated
            assert proposal.gather.gated
            target = PreparedVocabularySoftmax(
                target_logits, p, pv, state, slots, epochs, live, qt,
                **opts, name="tp4.target",
                tile_masses=ptm, token_limits=limits,
            )
            assert not target.step_gated
            assert not target.gather.gated
            verify = PreparedVocabularyBlockVerification(
                q, qt, p, state, slots, epochs, live,
                **opts, name="tp4.verify", rng=rng,
                draft_valid=qv, target_valid=pv, token_limits=limits,
                draft_tile_masses=qtm, target_tile_masses=ptm,
            )
            proposal.prepare()
            target.prepare()
            verify.prepare()
            session.tune(show_progress=False)
            proposal.functional(session=session)
            target.functional(session=session)
            verify.functional(session=session)

            out_q = torch.empty_like(q)
            out_qv = torch.empty_like(qv)
            out_qt = torch.empty_like(qt)
            out_qtm = torch.empty_like(qtm)
            out_conf = torch.empty_like(qconf)
            out_p = torch.empty_like(p)
            out_pv = torch.empty_like(pv)
            out_ptm = torch.empty_like(ptm)
            out_acc_tokens = torch.empty((batch, width + 1), dtype=torch.int64, device=device)
            out_acc_valid = torch.empty((batch,), dtype=torch.bool, device=device)
            out_acc_offered = torch.empty((batch,), dtype=torch.int32, device=device)
            out_acc_accepted = torch.empty((batch,), dtype=torch.int32, device=device)

            pipe = _TP4StepGatePipeline(
                proposal, target, verify, width, base, target_logits, pending, seeds, offsets, limits,
                out_q, out_qv, out_qt, out_qtm, out_conf, out_p, out_pv, out_ptm,
                out_acc_tokens, out_acc_valid, out_acc_offered, out_acc_accepted,
            )
            compiled = aot_forward(pipe)
            compiled(pipe)
            torch.cuda.synchronize()
            dist.barrier()

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph, stream=stream):
                compiled(pipe)
            torch.cuda.synchronize()
            dist.barrier()

            # Alternating gated/ungated schedules sharing the same DcpAllToAll channel.
            schedules = [
                ([1, 1, 1, 1], 4, [RUNNING] * 4),
                ([0, 0, 0, 0], 4, [RUNNING] * 4),
                ([4, 2, 1, 0], 4, [RUNNING] * 4),
                ([8, 8, 8, 8], 4, [RUNNING] * 4),
                ([2, 1, 1, 1], 4, [RUNNING] * 4),
                ([1, 1, 1, 1], 4, [RUNNING] * 4),
                ([6, 3, 5, 2], 4, [RUNNING] * 4),
                # Stale nonzero limits on non-live rows (rows 1..3 >= live_rows or not RUNNING).
                ([3, 8, 8, 8], 2, [RUNNING, 0, RUNNING, RUNNING]),
                ([8, 8, 8, 8], 4, [RUNNING] * 4),
            ]
            expected_p_all = (full_target.double() / 0.9).softmax(-1)
            for idx, (sched, nlive, statuses) in enumerate(schedules):
                limits.copy_(torch.tensor(sched, dtype=torch.int32, device=device))
                live.fill_(nlive)
                state.status[:batch].copy_(torch.tensor(statuses, dtype=torch.int32, device=device))
                offsets.fill_(512 + idx * 32)
                rng.target_offset.fill_(idx * verify.draw_reservation)
                out_q.fill_(float("nan"))
                out_qtm.fill_(-55.0)
                out_qv.fill_(True)
                out_qt.fill_(-1)
                out_conf.fill_(float("nan"))
                torch.cuda.synchronize()
                dist.barrier()

                before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before

                # Verify exact cross-rank agreement (no DcpAllToAll epoch desync or corruption).
                payload = (
                    out_qt.cpu().tolist(),
                    out_qv.cpu().tolist(),
                    out_acc_tokens.cpu().tolist(),
                    out_acc_valid.cpu().tolist(),
                    out_acc_offered.cpu().tolist(),
                    out_acc_accepted.cpu().tolist(),
                )
                peers = [None] * 4
                dist.all_gather_object(peers, payload)
                for peer in peers[1:]:
                    assert peer == peers[0], f"rank mismatch at schedule {idx}: {sched}"

                eff_drafts = [
                    max(0, lim - 1) if (r < nlive and statuses[r] == RUNNING) else 0
                    for r, lim in enumerate(sched)
                ]
                max_d = max(eff_drafts)
                if max_d < width:
                    assert (out_qtm[:, max_d:] == -55.0).all()

                for r, (lim, nd) in enumerate(zip(sched, eff_drafts)):
                    row_live = r < nlive and statuses[r] == RUNNING
                    assert bool(out_acc_valid[r].item()) == (row_live and lim >= 1)
                    if row_live and lim >= 1:
                        torch.testing.assert_close(
                            out_p[r, :lim].double(),
                            expected_p_all[r, :lim, start:start + local],
                            rtol=3e-6, atol=1e-8,
                        )
                    prev = pending[r]
                    for s in range(nd):
                        assert bool(out_qv[r, s].item())
                        score = (full_base[r, s].double() + embedding[prev].double() @ full_head_deq.double().T) / 0.9
                        expected_q = score.softmax(-1)
                        torch.testing.assert_close(
                            out_q[r, s].double(),
                            expected_q[start:start + local],
                            rtol=3e-5, atol=1e-7,
                        )
                        prev = out_qt[r, s]
                    if nd < width:
                        assert not out_qv[r, nd:].any()
                        assert (out_qt[r, nd:] == 0).all()
                        assert (out_conf[r, nd:] == 0.0).all()
            dist.barrier()
    finally:
        if graph is not None:
            graph.reset()
        if runtime is not None:
            runtime.close()
        dist.destroy_process_group()


def test_proposal_step_gates_tp4_dcp_all_to_all_cudagraph(tmp_path):
    """Live 4-GPU TP4 test: gated DcpAllToAll never desyncs or corrupts epochs across transitions."""
    if torch.cuda.device_count() < 4:
        pytest.skip("requires 4 explicitly assigned CUDA devices")
    rendezvous = (tmp_path / "rendezvous").as_uri()
    script = str(Path(__file__).resolve())
    procs = [
        subprocess.Popen(
            [sys.executable, script, str(rank), rendezvous],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rank in range(4)
    ]
    failures = []
    for rank, proc in enumerate(procs):
        out, err = proc.communicate(timeout=240)
        if proc.returncode != 0:
            failures.append(f"rank {rank} (rc={proc.returncode}):\n{out}\n{err}")
    assert not failures, "\n---\n".join(failures)


if __name__ == "__main__":
    _tp4_step_gate_rank(int(sys.argv[1]), sys.argv[2])
