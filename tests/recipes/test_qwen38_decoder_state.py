# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device metadata and exact consumed endpoints through native replay."""

import os

import pytest
import torch

from ignition.preparation.graphs import PreparedGraphBundle
from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState, RequestAdmission
from hyperflare_recipes.recipes.qwen38.state import HybridStatePool


def test_input_contract():
    inputs = DecoderInputs.allocate("cpu", context=256)
    assert inputs.page_tables.shape == (4, 4)
    assert inputs.prefill_positions.shape == (512, 3)
    assert (inputs.row_slot_ids == -1).all()
    assert inputs.live_rows.item() == 0
    with pytest.raises(ValueError):
        DecoderInputs.allocate("cpu", context=65)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="explicit CUDA assignment required")
@pytest.mark.parametrize("compile_forward", [False, True])
@torch.no_grad()
def test_native_metadata_exact_endpoints_and_terminal_guards(compile_forward):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda", 0)
    pool = HybridStatePool.allocate(5, device)
    requests = DeviceRequestState.allocate(device,
        consumed_tokens=pool.consumed_tokens[1:5, 0], ple_history=pool.ple_history[1:5])
    inputs = DecoderInputs.allocate(device, context=256)
    inputs.request_state_rows[:, 0] = torch.arange(1, 5, device=device)
    metadata = PreparedDecoderState(inputs, requests, pool, tokens=128, rows=1, mode="prefill")
    decode = PreparedDecoderState(inputs, requests, pool, tokens=4, rows=4, mode="decode")
    source = torch.arange(128, device=device, dtype=torch.float32).bfloat16()[:, None].expand(128, 10240).contiguous()
    hidden = source[:, :2560].contiguous()
    sample = torch.zeros((4, 2560), dtype=torch.bfloat16, device=device)
    metadata.prepare_hidden(hidden, sample[:1])
    decode.prepare_hidden(hidden[:4], sample)

    prefill_gdn, prefill_qsa = metadata.gdn, metadata.qsa
    decode_gdn, decode_qsa = decode.gdn, decode.qsa
    metadata.functional()
    decode.functional()

    def prefill():
        runtime = metadata.begin_runtime()
        sample[:1].copy_(metadata.finish_runtime(runtime, hidden, source))
        for name in ("checkpoint_offsets", "initial_state_indices", "final_state_indices"):
            getattr(prefill_gdn, name).copy_(getattr(runtime.gdn, name))
        prefill_qsa.slot_mapping.copy_(runtime.qsa.slot_mapping)
        prefill_qsa.request_ids.copy_(runtime.qsa.request_ids)

    def step():
        runtime = decode.begin_runtime()
        sample.copy_(decode.finish_runtime(runtime, hidden[:4], source[:4]))
        decode_qsa.rope_positions.copy_(runtime.qsa.rope_positions)
        decode_gdn.num_tokens.copy_(runtime.gdn.num_tokens)

    graphs = {}
    compiled_calls = []
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    for name, function in (("prefill", prefill), ("decode", step)):
        if compile_forward:
            from ignition.preparation.compilation import compile_forward as compile_model

            function = compile_model(function)
            compiled_calls.append(function)
        with torch.cuda.stream(stream):
            function()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            function()
        graphs[name] = graph
    worker = PreparedGraphBundle(device=0, graphs=graphs, buffers={"sample": sample},
        resources=(pool, requests, inputs, metadata, decode, source, hidden, compiled_calls)).start_worker()

    def replay(index):
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        ticket = worker.submit(index)
        completion = worker.poll(30000)
        assert completion.ticket == ticket
        assert completion.error is None
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before

    try:
        tokens = list(range(65))
        requests.admit(2, RequestAdmission(11, 9), tokens)
        inputs.row_slot_ids[0] = 2
        inputs.row_generations[0] = 11
        inputs.live_rows.fill_(1)
        inputs.query_lengths[0] = 65
        inputs.token_ids[:65].copy_(torch.tensor(tokens, device=device))
        inputs.prefill_positions[:65].copy_((torch.arange(65, device=device) + 17)[:, None].expand(65, 3))
        inputs.page_tables[2].copy_(torch.tensor([5, 3, 1, 7], dtype=torch.int32, device=device))
        pool.rope_delta[3] = 17
        replay(0)
        assert prefill_gdn.checkpoint_offsets.tolist() == [0]
        assert prefill_gdn.initial_state_indices.tolist() == [0]
        assert prefill_gdn.final_state_indices.tolist() == [3]
        assert pool.consumed_tokens[3].item() == 65
        assert pool.ple_history[3].tolist() == [63, 64]
        assert pool.last_hidden[3, 0].item() == 64
        assert prefill_qsa.slot_mapping[:65].tolist() == list(range(320, 384)) + [192]
        assert (prefill_qsa.request_ids[65:] == -1).all()

        # Consume the pending token at its exact position.
        requests.consumed_tokens[2] = 63
        requests.pending_token[2] = 901
        pool.gdn[0].recurrent[3].fill_(.25)
        replay(1)
        assert inputs.token_ids[0].item() == 901
        assert decode_qsa.rope_positions[0].tolist() == [80, 80, 80]
        assert requests.consumed_tokens[2].item() == 64

        # Replaying decode without a new sample rejects before any model write.
        before_state = pool.backing.clone()
        replay(1)
        assert requests.status[2].item() == 3
        assert requests.error_code[2].item() == 32
        assert decode_gdn.num_tokens.item() == 0
        assert torch.equal(before_state, pool.backing)

        requests.admit(2, RequestAdmission(12, 9), list(range(65)), consumed_tokens=65)
        inputs.row_generations[0] = 12
        inputs.prefill_positions[:65].copy_((torch.arange(65, 130, device=device) + 17)[:, None].expand(65, 3))
        before_state.copy_(pool.backing)
        replay(0)
        assert requests.error_code[2].item() == 0
        assert requests.consumed_tokens[2].item() == 130
        assert prefill_gdn.initial_state_indices.tolist() == [3]
        assert prefill_gdn.checkpoint_offsets.tolist() == [0]
    finally:
        worker.close()
        for graph in graphs.values():
            graph.reset()


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="explicit CUDA assignment required")
@torch.no_grad()
def test_packed_prefill_slot_mapping_and_endpoints():
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY as geometry

    device = torch.device("cuda", 0)
    pool = HybridStatePool.allocate(5, device, geometry=geometry)
    requests = DeviceRequestState.allocate(device, consumed_tokens=pool.consumed_tokens[1:5, 0],
                                           ple_history=pool.ple_history[1:5])
    inputs = DecoderInputs.allocate(device, context=256, tokens=512, vision=False)
    inputs.request_state_rows[:, 0] = torch.arange(1, 5, device=device)
    with pytest.raises(ValueError, match="packed prefill"):
        PreparedDecoderState(inputs, requests, pool, tokens=256, rows=4, mode="prefill",
                             maintain_draft_state=False, packed_width=128)
    metadata = PreparedDecoderState(inputs, requests, pool, tokens=512, rows=4, mode="prefill",
                                    maintain_draft_state=False, packed_width=128)
    hidden = torch.arange(512, device=device).bfloat16()[:, None].expand(512, geometry.hidden_size).contiguous()
    sample = torch.zeros((4, geometry.hidden_size), dtype=torch.bfloat16, device=device)
    metadata.prepare_hidden(hidden, sample)
    metadata.functional()
    mapping = torch.empty(512, dtype=torch.int64, device=device)

    def step():
        runtime = metadata.begin_runtime()
        sample.copy_(metadata.finish_runtime(runtime, hidden, None))
        mapping.copy_(runtime.qsa.slot_mapping)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    inputs.page_tables.copy_(torch.arange(16, device=device).view(4, 4))
    inputs.live_rows.fill_(3)
    pool.last_hidden[2].fill_(11)
    for i, (slot, count, offset) in enumerate(((2, 65, 0), (0, 128, 65), (3, 7, 193))):
        tokens = list(range(1000 + offset, 1000 + offset + count))
        requests.admit(slot, RequestAdmission(11 + slot, 9), tokens)
        inputs.row_slot_ids[i] = slot
        inputs.row_generations[i] = 11 + slot
        inputs.query_lengths[i] = count
        inputs.token_ids[offset:offset + count].copy_(torch.tensor(tokens, device=device))
    graph.replay()
    assert pool.consumed_tokens[1:5, 0].tolist() == [128, 0, 65, 7]
    assert pool.last_hidden[1:5, 0].tolist() == [192, 11, 64, 199]
    assert sample[:, 0].tolist() == [64, 192, 199, 0]
    assert mapping[:200].tolist() == list(range(512, 577)) + list(range(128)) + list(range(768, 775))
    assert pool.ple_history[3].tolist() == [1063, 1064]
    assert pool.ple_history[1].tolist() == [1191, 1192]
    assert pool.ple_history[4].tolist() == [1198, 1199]

    # Continue across a page boundary with two short tails and a one-token row.
    inputs.query_lengths[:3].copy_(torch.tensor([1, 3, 61], device=device))
    inputs.token_ids[:65].copy_(torch.arange(3000, 3065, device=device))
    graph.replay()
    assert pool.consumed_tokens[1:5, 0].tolist() == [131, 0, 66, 68]
    assert pool.ple_history[3].tolist() == [1064, 3000]
    assert pool.ple_history[1].tolist() == [3002, 3003]
    assert pool.ple_history[4].tolist() == [3063, 3064]
    assert mapping[:65].tolist() == [577, 128, 129, 130] + list(range(775, 836))

    # A stale middle upload must leave its replacement and all committed state intact.
    inputs.row_generations[1] -= 1
    inputs.token_ids[:65].fill_(999)
    graph.replay()
    assert requests.status.tolist() == [1, 0, 3, 3]
    assert requests.error_code.tolist() == [0, 0, 32, 32]
    assert pool.consumed_tokens[1:5, 0].tolist() == [131, 0, 66, 68]
    assert pool.ple_history[4].tolist() == [3063, 3064]
    assert pool.last_hidden[1:5, 0].tolist() == [3, 11, 0, 64]
    assert sample[:, 0].tolist() == [0, 0, 0, 0]
