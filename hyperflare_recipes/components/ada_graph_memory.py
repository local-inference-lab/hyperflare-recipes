# SPDX-License-Identifier: Apache-2.0
"""Prepare speculative CUDA graphs that leave the copy engine available for expert transfers."""

import ctypes
import os
from pathlib import Path
from weakref import finalize

from cuda.bindings import driver as cu
from ignition.preparation.cubin import compile_cubin


def _call(function, *args):
    status, *values = function(*args)
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{function.__name__} failed with {status}")
    return values


class _Kernels:
    def __init__(self, cache_dir):
        path = compile_cubin(Path(__file__).with_suffix(".cu"), (8, 9), cache_dir, "ada_graph_memory")
        module, = _call(cu.cuModuleLoad, os.fsencode(path))
        finalize(self, cu.cuModuleUnload, module)
        self.copy, = _call(cu.cuModuleGetFunction, module, b"copy_local_bytes")
        self.clear, = _call(cu.cuModuleGetFunction, module, b"clear_local_bytes")


def _kernel_node(graph, function, *arguments):
    size = arguments[-1]
    if size <= 0:
        raise ValueError("empty speculative graph memory operation")
    values = (ctypes.c_uint64 * len(arguments))(*arguments)
    pointers = (ctypes.c_void_p * len(arguments))(*(
        ctypes.addressof(values) + i * ctypes.sizeof(ctypes.c_uint64) for i in range(len(arguments))
    ))
    params = cu.CUDA_KERNEL_NODE_PARAMS()
    params.func = function
    params.gridDimX = min(256, (size + 127) // 128)
    params.blockDimX = 128
    params.gridDimY = params.gridDimZ = params.blockDimY = params.blockDimZ = 1
    params.kernelParams = ctypes.addressof(pointers)
    replacement, = _call(cu.cuGraphAddKernelNode, graph, [], 0, params)
    return replacement


def _replace_memory_nodes(graph, kernels):
    template = cu.CUgraph(graph.raw_cuda_graph())
    _, count = _call(cu.cuGraphGetNodes, template)
    nodes, _ = _call(cu.cuGraphGetNodes, template, count)
    replacements = {}
    for node in nodes:
        kind, = _call(cu.cuGraphNodeGetType, node)
        if kind == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMCPY:
            copy, = _call(cu.cuGraphMemcpyNodeGetParams, node)
            device = cu.CUmemorytype.CU_MEMORYTYPE_DEVICE
            if (copy.srcMemoryType != device or copy.dstMemoryType != device or copy.Height != 1
                    or copy.Depth != 1 or copy.srcY or copy.dstY or copy.srcZ or copy.dstZ):
                raise ValueError("SM89 speculative export requires one-dimensional device copies")
            src = int(copy.srcDevice) + copy.srcXInBytes
            dst = int(copy.dstDevice) + copy.dstXInBytes
            if src != dst and abs(src - dst) < copy.WidthInBytes:
                raise ValueError("overlapping speculative graph copy")
            replacements[int(node)] = _kernel_node(template, kernels.copy, dst, src, copy.WidthInBytes)
        elif kind == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMSET:
            fill, = _call(cu.cuGraphMemsetNodeGetParams, node)
            if fill.height != 1 or fill.value != 0 or fill.elementSize not in (1, 2, 4):
                raise ValueError("SM89 speculative export requires one-dimensional zero fills")
            replacements[int(node)] = _kernel_node(template, kernels.clear, int(fill.dst), fill.width * fill.elementSize)
    if not replacements:
        return
    _, _, _, count = _call(cu.cuGraphGetEdges, template)
    sources, targets, attributes, _ = _call(cu.cuGraphGetEdges, template, count)
    edges = [
        (replacements.get(int(src), src), replacements.get(int(dst), dst), attr)
        for src, dst, attr in zip(sources, targets, attributes, strict=True)
        if int(src) in replacements or int(dst) in replacements
    ]
    for node in replacements:
        _call(cu.cuGraphDestroyNode, cu.CUgraphNode(node))
    if edges:
        sources, targets, attributes = zip(*edges, strict=True)
        _call(cu.cuGraphAddDependencies, template, sources, targets, attributes, len(edges))
    graph.retain_object(kernels, synchronize_before_release=True)
    graph.instantiate()


def prepare_speculative_graph_memory(graphs, cache_dir):
    """Replace DMA copies and zero fills before Ignition serializes the captured templates."""
    if graphs:
        kernels = _Kernels(cache_dir)
        for graph in graphs:
            _replace_memory_nodes(graph, kernels)
