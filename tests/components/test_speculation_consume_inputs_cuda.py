# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bit-exact parity for fused Triton probability validation and in-place masking."""

import os

import pytest
import torch

from ignition.components.sampling import DeviceRequestState, RequestAdmission
from ignition.preparation.compilation import compile_forward
from hyperflare_recipes.components.speculation import (
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from tests.components.probability_mask_reference import FunctionalVerificationReference

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("vocab", [256, 4097, 8192])
@torch.no_grad()
def test_consume_inputs_matches_reference_compiled_and_captured(limited, vocab):
    batch, width = 4, 4
    device = torch.device("cuda:0")
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    for row in range(batch):
        state.admit(
            row,
            RequestAdmission(generation=7, seed=101 + row, max_new_tokens=20, eos_token_ids=()),
            [1, 2],
        )
    generator = torch.Generator(device=device).manual_seed(73)
    q = torch.rand((batch, width - 1, vocab), generator=generator, device=device)
    q[..., 0] = -0.0
    q /= q.sum(-1, keepdim=True)
    p = torch.rand((batch, width, vocab), generator=generator, device=device)
    p[..., 1] = -0.0
    p /= p.sum(-1, keepdim=True)
    # Place invalid entries in the final validation block to exercise multi-block reduction.
    q[1, 1, vocab - 1] = float("nan")
    p[2, 0, vocab - 2] = -1e-5
    if limited:
        q[3, 1:] = float("nan")
        p[3, 2:] = float("inf")
    ids = torch.randint(0, vocab, (batch, width - 1), device=device, dtype=torch.int64)
    slots = torch.arange(batch, device=device, dtype=torch.int32)
    epochs = torch.full((batch,), 7, device=device, dtype=torch.int64)
    live = torch.tensor([batch], device=device, dtype=torch.int32)
    limits = torch.tensor([width, width, width, 2], device=device, dtype=torch.int32) if limited else None
    rng = SpeculativeRngState.allocate(device, capacity=batch)
    rng.generation.fill_(7)
    rng.target_offset.fill_(44)

    ref = FunctionalVerificationReference(
        q.clone(), ids, p.clone(), state, slots, epochs, live, rng=rng, token_limits=limits
    )
    ref.prepare()
    torch._dynamo.reset()

    def ref_forward():
        ref()

    ref_call = compile_forward(ref_forward)
    ref_call()
    torch.cuda.synchronize()
    expected = {name: tensor.cpu().clone() for name, tensor in vars(ref.output).items()}

    op = PreparedStochasticVerification(
        q.clone(), ids, p.clone(), state, slots, epochs, live, rng=rng, token_limits=limits
    )
    op.prepare()
    op.functional()
    scratch = {
        name: torch.empty(shape, device=device, dtype=dtype)
        for name, (shape, dtype) in PreparedStochasticVerification.scratch_layout(
            batch, width, vocab, consume_inputs=True
        ).items()
    }
    q_in = q.clone()
    p_in = p.clone()
    q_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device)
    p_valid = torch.ones((batch, width), dtype=torch.bool, device=device)
    out_buf = {
        name: torch.empty_like(tensor, device=device)
        for name, tensor in expected.items()
    }

    def forward():
        res = op.run(
            scratch,
            q_in,
            p_in,
            p_valid,
            drafts=ids,
            draft_valid=q_valid,
            disjoint=True,
            consume_inputs=True,
        )
        for name, tensor in out_buf.items():
            tensor.copy_(getattr(res, name))

    torch._dynamo.reset()
    call = compile_forward(forward)
    q_in.copy_(q)
    p_in.copy_(p)
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    q_in.copy_(q)
    p_in.copy_(p)
    with torch.cuda.graph(graph):
        call()
    q_in.copy_(q)
    p_in.copy_(p)
    torch.cuda.synchronize()
    alloc = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc
    for name, expected_tensor in expected.items():
        assert torch.equal(
            out_buf[name].cpu().contiguous().view(torch.uint8),
            expected_tensor.contiguous().view(torch.uint8),
        ), (limited, vocab, name)
    graph.reset()


@torch.no_grad()
def test_consume_inputs_rejects_aliased_draft_and_target_probs():
    batch, width, vocab = 1, 3, 64
    device = torch.device("cuda:0")
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.admit(0, RequestAdmission(generation=1, seed=17, max_new_tokens=8, eos_token_ids=()), [1])
    p = torch.full((batch, width, vocab), 1.0 / vocab, device=device, dtype=torch.float32)
    q = p[:, :-1]
    ids = torch.zeros((batch, width - 1), device=device, dtype=torch.int64)
    slots = torch.zeros((batch,), device=device, dtype=torch.int32)
    epochs = torch.ones((batch,), device=device, dtype=torch.int64)
    live = torch.tensor([batch], device=device, dtype=torch.int32)
    rng = SpeculativeRngState.allocate(device, capacity=batch)
    op = PreparedStochasticVerification(
        q.clone(), ids, p.clone(), state, slots, epochs, live, rng=rng,
    )
    op.prepare()
    op.functional()
    scratch = {
        name: torch.empty(shape, device=device, dtype=dtype)
        for name, (shape, dtype) in PreparedStochasticVerification.scratch_layout(
            batch, width, vocab, consume_inputs=True
        ).items()
    }
    with pytest.raises(ValueError, match="non-aliasing"):
        op.run(
            scratch,
            q,
            p,
            torch.ones((batch, width), dtype=torch.bool, device=device),
            drafts=ids,
            draft_valid=torch.ones((batch, width - 1), dtype=torch.bool, device=device),
            disjoint=False,
            consume_inputs=True,
        )


@torch.no_grad()
def test_consume_inputs_traced_fake_tensors_allow_disjoint_and_reject_alias():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.speculation import _tensors_share_storage

    # 1. FakeTensorMode / ForwardTracer: data_ptr() is 0 for every FakeTensor,
    #    so storage-identity comparison must accept disjoint FakeTensors and
    #    still reject views of the same storage (including real+fake views).
    p_real = torch.ones((1, 3, 64))
    q_real = torch.ones((1, 2, 64))
    mode = FakeTensorMode(allow_non_fake_inputs=True, static_shapes=True)
    with mode:
        q_fake = torch.empty((1, 2, 64))
        p_fake = torch.empty((1, 3, 64))
        assert not _tensors_share_storage(q_fake, p_fake)
        assert _tensors_share_storage(p_fake[:, :-1], p_fake)
        assert not _tensors_share_storage(q_real, p_fake)
        assert not _tensors_share_storage(q_fake, p_real)
        assert _tensors_share_storage(p_real[:, :-1], p_real)

    # 2. Full-graph Dynamo tracing skips UntypedStorage.data_ptr() cleanly.
    @torch.compile(fullgraph=True, backend="eager")
    def check_under_dynamo(a, b):
        assert not _tensors_share_storage(a, b)
        return a.sum() + b.sum()

    torch._dynamo.reset()
    check_under_dynamo(q_real, p_real)

    # 3. End-to-end compile_forward with intermediate FakeTensor draft/target
    #    buffers produced inside the traced forward (matching ignition export).
    batch, width, vocab = 2, 3, 64
    device = torch.device("cuda:0")
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    for row in range(batch):
        state.admit(row, RequestAdmission(generation=1, seed=29 + row, max_new_tokens=8, eos_token_ids=()), [1])
    q_src = torch.full((batch, width - 1, vocab), 1.0 / vocab, device=device, dtype=torch.float32)
    p_src = torch.full((batch, width, vocab), 1.0 / vocab, device=device, dtype=torch.float32)
    ids = torch.zeros((batch, width - 1), device=device, dtype=torch.int64)
    slots = torch.arange(batch, device=device, dtype=torch.int32)
    epochs = torch.ones((batch,), device=device, dtype=torch.int64)
    live = torch.tensor([batch], device=device, dtype=torch.int32)
    rng = SpeculativeRngState.allocate(device, capacity=batch)
    op = PreparedStochasticVerification(
        q_src.clone(), ids, p_src.clone(), state, slots, epochs, live, rng=rng,
    )
    op.prepare()
    op.functional()
    scratch = {
        name: torch.empty(shape, device=device, dtype=dtype)
        for name, (shape, dtype) in PreparedStochasticVerification.scratch_layout(
            batch, width, vocab, consume_inputs=True
        ).items()
    }
    q_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device)
    p_valid = torch.ones((batch, width), dtype=torch.bool, device=device)

    def disjoint_traced_forward():
        q_inner = q_src.clone()
        p_inner = p_src.clone()
        res = op.run(
            scratch,
            q_inner,
            p_inner,
            p_valid,
            drafts=ids,
            draft_valid=q_valid,
            disjoint=True,
            consume_inputs=True,
        )
        return res.valid.clone()

    torch._dynamo.reset()
    compiled = compile_forward(disjoint_traced_forward)
    valid_out = compiled()
    torch.cuda.synchronize()
    assert bool(valid_out.all().item())

    def aliased_traced_forward():
        p_inner = p_src.clone()
        q_inner = p_inner[:, :-1]
        return op.run(
            scratch,
            q_inner,
            p_inner,
            p_valid,
            drafts=ids,
            draft_valid=q_valid,
            disjoint=False,
            consume_inputs=True,
        ).valid

    torch._dynamo.reset()
    with pytest.raises(ValueError, match="non-aliasing"):
        compile_forward(aliased_traced_forward)
