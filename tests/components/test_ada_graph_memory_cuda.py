# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires CUDA graph capture")
def test_sm89_speculative_copy_and_clear_preserve_dependencies(tmp_path):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires an SM89 GPU")
    from cuda.bindings import driver as cu
    from hyperflare_recipes.components.ada_graph_memory import prepare_speculative_graph_memory

    source, saved, result = (torch.full((1027,), 255, device="cuda", dtype=torch.uint8) for _ in range(3))
    size = source.numel() - 2
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        assert cu.cuMemcpyDtoDAsync(saved.data_ptr() + 1, source.data_ptr() + 1, size, stream.cuda_stream) == (0,)
        assert cu.cuMemsetD8Async(source.data_ptr() + 1, 0, size, stream.cuda_stream) == (0,)
        assert cu.cuMemcpyDtoDAsync(result.data_ptr() + 1, saved.data_ptr() + 1, size, stream.cuda_stream) == (0,)
    graph.instantiate()
    prepare_speculative_graph_memory([graph], tmp_path)

    template = cu.CUgraph(graph.raw_cuda_graph())
    status, nodes, count = cu.cuGraphGetNodes(template, 3)
    assert status == 0 and count == 3
    for node in nodes:
        assert cu.cuGraphNodeGetType(node) == (0, cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL)
    for value in (17, 91):
        source[1:-1].fill_(value)
        graph.replay()
        assert torch.all(source[1:-1] == 0)
        assert torch.all(result[1:-1] == value)
        for tensor in (source, saved, result):
            assert tensor[0].item() == tensor[-1].item() == 255
