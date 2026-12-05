"""Prepared paired circular KV staging into caller-owned FP8 or BF16 buffers."""

from dataclasses import dataclass

import torch
from b12x.attention import paged, paged_kv_write
from b12x.preparation import (
    CompileJob,
    PreparedCall,
    attach_programs,
    load_programs,
    program_cache,
)
from b12x.preparation.types import plan_from_handle, require_prepared

from ignition.preparation.tuning import declare

from .native_operator import native_contract, native_plan


@dataclass(frozen=True)
class Query:
    heads: int
    dim: int
    capacity: int
    window: int
    history_dtype: str
    first_position: int
    output_dtype: str = "float8_e4m3fn"


CONTRACT = native_contract(component_id="flare.window_stage", query_type=Query, tactics=lambda q: (0,))


def _operands(history_dtype, output_dtype="float8_e4m3fn"):
    import cutlass

    history = cutlass.Float8E4M3FN if history_dtype == "float8_e4m3fn" else cutlass.BFloat16
    output = cutlass.Uint8 if output_dtype == "float8_e4m3fn" else cutlass.BFloat16
    return ((4, history), (4, history), (3, cutlass.BFloat16), (3, cutlass.BFloat16),
            (4, output), (4, output), (1, cutlass.Int64), (1, cutlass.Int64),
            (1, cutlass.Int32), (1, cutlass.Int32), (1, cutlass.Int32))


def _make_bf16_staging_kernel(*, heads, dim, capacity, window, first_position, history_is_bf16):
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Int32, Int64, Uint32
    from b12x._lib.intrinsics.memory import get_ptr_as_int64, ld_global_v2_u32, st_global_v2_u32
    from b12x.attention._window_stage import _invalid_row_trap

    class WindowStageBF16Kernel:
        def __init__(self):
            self.heads, self.dim = heads, dim
            self.capacity, self.window = capacity, window
            self.first_position = first_position
            self.history_is_bf16 = history_is_bf16

        @cute.jit
        def __call__(
            self,
            hk: cute.Tensor,
            hv: cute.Tensor,
            key: cute.Tensor,
            value: cute.Tensor,
            ok: cute.Tensor,
            ov: cute.Tensor,
            starts: cute.Tensor,
            states: cute.Tensor,
            offsets: cute.Tensor,
            lengths: cute.Tensor,
            counts: cute.Tensor,
            rows: Int32,
            stream: cuda.CUstream,
        ):
            vectors = rows * self.capacity * self.heads * (self.dim // 4)
            self.kernel(
                hk, hv, key, value, ok, ov, starts, states, offsets, lengths, counts, rows
            ).launch(
                grid=(cute.ceil_div(vectors, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

        @cute.kernel
        def kernel(
            self,
            hk: cute.Tensor,
            hv: cute.Tensor,
            key: cute.Tensor,
            value: cute.Tensor,
            ok: cute.Tensor,
            ov: cute.Tensor,
            starts: cute.Tensor,
            states: cute.Tensor,
            offsets: cute.Tensor,
            lengths: cute.Tensor,
            counts: cute.Tensor,
            rows: Int32,
        ):
            tx, _, _ = cute.arch.thread_idx()
            bx, _, _ = cute.arch.block_idx()
            vector = Int64(bx) * 128 + Int64(tx)
            width = self.heads * self.dim
            element = vector * 4
            row = element // (self.capacity * width)
            if row < Int64(rows):
                position = (element // width) % self.capacity
                channel = element % width
                head = channel // self.dim
                col = channel % self.dim
                start = Int64(starts[row])
                state = Int64(states[row])
                state = cutlass.select_(state < 0, state + Int64(hk.shape[0]), state)
                if (state < 0) | (state >= Int64(hk.shape[0])):
                    _invalid_row_trap()
                first = cutlass.max(start - self.window, Int64(self.first_position))
                absolute = first + position
                ring = absolute % self.window
                ring = cutlass.select_(ring < 0, ring + self.window, ring)
                current = cutlass.min(
                    cutlass.max(Int64(offsets[row]) + absolute - start, Int64(0)),
                    Int64(key.shape[0]) - 1,
                )
                valid = (lengths[row] > 0) & (absolute < start + Int64(counts[row]))
                if cutlass.const_expr(self.history_is_bf16):
                    k0 = Uint32(0)
                    k1 = Uint32(0)
                    v0 = Uint32(0)
                    v1 = Uint32(0)
                    if valid:
                        if absolute < start:
                            hk_off = (
                                state * Int64(hk.stride[0])
                                + ring * Int64(hk.stride[1])
                                + head * Int64(hk.stride[2])
                                + col
                            ) * 2
                            hv_off = (
                                state * Int64(hv.stride[0])
                                + ring * Int64(hv.stride[1])
                                + head * Int64(hv.stride[2])
                                + col
                            ) * 2
                            k0, k1 = ld_global_v2_u32(get_ptr_as_int64(hk, 0) + hk_off)
                            v0, v1 = ld_global_v2_u32(get_ptr_as_int64(hv, 0) + hv_off)
                        else:
                            ck_off = (
                                current * Int64(key.stride[0])
                                + head * Int64(key.stride[1])
                                + col
                            ) * 2
                            cv_off = (
                                current * Int64(value.stride[0])
                                + head * Int64(value.stride[1])
                                + col
                            ) * 2
                            k0, k1 = ld_global_v2_u32(get_ptr_as_int64(key, 0) + ck_off)
                            v0, v1 = ld_global_v2_u32(get_ptr_as_int64(value, 0) + cv_off)
                    ok_off = (
                        row * Int64(ok.stride[0])
                        + position * Int64(ok.stride[1])
                        + head * Int64(ok.stride[2])
                        + col
                    ) * 2
                    ov_off = (
                        row * Int64(ov.stride[0])
                        + position * Int64(ov.stride[1])
                        + head * Int64(ov.stride[2])
                        + col
                    ) * 2
                    st_global_v2_u32(get_ptr_as_int64(ok, 0) + ok_off, k0, k1)
                    st_global_v2_u32(get_ptr_as_int64(ov, 0) + ov_off, v0, v1)
                else:
                    for i in cutlass.range_constexpr(4):
                        k = BFloat16(0.0)
                        v = BFloat16(0.0)
                        if valid:
                            if absolute < start:
                                k = BFloat16(hk[state, ring, head, col + i])
                                v = BFloat16(hv[state, ring, head, col + i])
                            else:
                                k = key[current, head, col + i]
                                v = value[current, head, col + i]
                        ok[row, position, head, col + i] = k
                        ov[row, position, head, col + i] = v

    return WindowStageBF16Kernel()


@program_cache(scope="preparation")
def compile_staging(payload, ordinal):
    q = Query(**dict(payload))
    if q.output_dtype != "bfloat16":
        return paged.compile_window_stage(
            heads=q.heads,
            dim=q.dim,
            capacity=q.capacity,
            window=q.window,
            history_dtype=q.history_dtype,
            first_position=q.first_position,
            device_ordinal=ordinal,
        )
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_tensor
    from b12x._lib.compiler import KernelCompileSpec, compile as compile_kernel
    from b12x._lib.utils.device import current_cuda_stream

    operands = tuple(make_fake_tensor(dtype, tuple(cute.sym_int(32) for _ in range(rank)),
        tuple(cute.sym_int(64) for _ in range(rank - 1)) + (1,),
        assumed_align=8 if index < 6 and dtype == cutlass.BFloat16 else 4)
        for index, (rank, dtype) in enumerate(_operands(q.history_dtype, q.output_dtype)))
    with torch.cuda.device(ordinal):
        kernel = _make_bf16_staging_kernel(
            heads=q.heads, dim=q.dim, capacity=q.capacity, window=q.window,
            first_position=q.first_position, history_is_bf16=q.history_dtype == "bfloat16",
        )
        spec = KernelCompileSpec.from_key(
            "hyperflare_recipes.attention.window_stage_bf16", 1,
            (q.heads, q.dim, q.capacity, q.window, q.history_dtype, q.output_dtype, q.first_position),
        )
        return compile_kernel(kernel, *operands, cutlass.Int32(1), current_cuda_stream(), compile_spec=spec)


@dataclass(frozen=True)
class State:
    query: Query
    program: object


def _run(arguments, state):
    if state.query.output_dtype != "bfloat16":
        paged.run_window_stage(
            state.program, arguments, history_dtype=state.query.history_dtype
        )
        return
    import cutlass
    from cutlass.cute.runtime import from_dlpack
    from b12x._lib.compiler import run_compiled
    from b12x._lib.utils.device import current_cuda_stream

    converted = []
    for index, (tensor, (_, dtype)) in enumerate(
        zip(arguments, _operands(state.query.history_dtype, state.query.output_dtype), strict=True)
    ):
        storage = tensor.view(torch.uint8) if tensor.dtype == torch.float8_e4m3fn else tensor
        value = from_dlpack(storage, assumed_align=8 if index < 6 and tensor.dtype == torch.bfloat16 else 4)
        value.element_type = dtype
        converted.append(value.mark_layout_dynamic(leading_dim=tensor.ndim - 1))
    run_compiled(state.program, (*converted, cutlass.Int32(arguments[6].numel()), current_cuda_stream()))


@torch.library.custom_op("flare::window_stage", mutates_args=("output_key", "output_value"))
def _execute(history_key: torch.Tensor, history_value: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
             output_key: torch.Tensor, output_value: torch.Tensor, starts: torch.Tensor, states: torch.Tensor,
             offsets: torch.Tensor, lengths: torch.Tensor, counts: torch.Tensor, handle: int) -> None:
    plan = plan_from_handle(handle)
    _run((history_key, history_value, key, value, output_key, output_value, starts, states, offsets, lengths, counts),
         require_prepared(plan, plan.component_id, key.device))


@_execute.register_fake
def _fake(history_key, history_value, key, value, output_key, output_value, starts, states, offsets, lengths, counts, handle):
    pass


def _row_spans(tensor):
    inner = tensor.element_size() * (1 + sum((n - 1) * s for n, s in zip(tensor.shape[1:], tensor.stride()[1:])))
    base, step = tensor.data_ptr(), tensor.stride(0) * tensor.element_size()
    return tuple((base + i * step, base + i * step + inner) for i in range(tensor.shape[0]))


def _overlap(left, right):
    a, b = sorted(_row_spans(left)), sorted(_row_spans(right))
    if a[-1][1] <= b[0][0] or b[-1][1] <= a[0][0]:
        return False
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i][0] < b[j][1] and b[j][0] < a[i][1]:
            return True
        if a[i][1] <= b[j][0]:
            i += 1
        else:
            j += 1
    return False


class PreparedWindowStaging:
    """Gather paired history and candidates into BF16 or FP8 staged windows."""

    def __init__(self, history_key, history_value, key, value, output_key, output_value, metadata, *,
                 counts=None, first_position=0, session, name):
        _check_layout = paged_kv_write.check_layout

        m = metadata
        rows = m.starts.numel()
        if (key.device.type != "cuda" or rows <= 0 or key.ndim != 3 or key.shape[0] <= 0 or key.shape != value.shape
                or key.dtype != torch.bfloat16 or value.dtype != key.dtype
                or history_key.ndim != 4 or history_key.shape != history_value.shape
                or history_key.shape[0] <= 0 or history_key.shape[1] <= 0
                or history_key.shape[2:] != key.shape[1:] or min(key.shape[1:]) <= 0 or key.shape[-1] % 4
                or history_key.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
                or history_value.dtype != history_key.dtype or output_key.shape != output_value.shape
                or output_key.ndim != 4 or output_key.shape[2:] != key.shape[1:]
                or output_key.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
                or output_value.dtype != output_key.dtype
                or output_key.shape[0] * output_key.shape[1] % rows or output_key.numel() == 0
                or type(first_position) is not int):
            raise ValueError("window staging requires matching positive BF16 candidates and BF16/FP8 history/output geometry")
        capacity = output_key.shape[0] * output_key.shape[1] // rows
        self.page_shapes = tuple(output_key.shape), tuple(output_value.shape)
        outputs = tuple(t.view(rows, capacity, *key.shape[1:]) for t in (output_key, output_value))
        counts = m.lengths if counts is None else counts
        self.arguments = (history_key, history_value, key, value, *outputs,
                          m.starts, m.state_rows, m.query_start_loc, m.lengths, counts)
        history_dtype = str(history_key.dtype).removeprefix("torch.")
        output_dtype = str(output_key.dtype).removeprefix("torch.")
        for index, tensor in enumerate(self.arguments):
            rank, _ = _operands(history_dtype, output_dtype)[index]
            align = 8 if index < 6 and tensor.dtype == torch.bfloat16 else 4
            _check_layout(f"window staging operand {index}", tensor, device=key.device, rank=rank, align=align)
        for tensor, dtype, size in ((m.starts, torch.int64, rows), (m.state_rows, torch.int64, rows),
                (m.query_start_loc, torch.int32, rows + 1), (m.lengths, torch.int32, rows), (counts, torch.int32, rows)):
            if tensor.dtype != dtype or tensor.numel() != size:
                raise ValueError("window staging metadata has incompatible dtype or row count")
        for output in outputs:
            if any(_overlap(output, source) for source in (*self.arguments[:4], *self.arguments[6:])):
                raise ValueError("window staging output must not overlap inputs")
        if _overlap(*outputs):
            raise ValueError("window staging outputs must not overlap")
        q = Query(key.shape[1], key.shape[2], capacity, history_key.shape[1],
                  history_dtype, first_position, output_dtype)
        payload = CONTRACT.encode_query(q)
        arguments = self.arguments
        device_index = key.device.index

        def materialize(tactic):
            program = compile_staging(payload, device_index)
            load_programs({"stage": program})
            return attach_programs(State(q, program), program)

        self.plan = native_plan(contract=CONTRACT, query=q, device=key.device, scratch_bytes=lambda t: 0,
            materialize=materialize, compile_jobs=lambda t, d: (CompileJob.create(
                "hyperflare_recipes.components.window_staging:compile_staging", payload, d.ordinal),))
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: _run(arguments, state))),))
        self._functional_layout = None

    def functional(self, *, session):
        """Allocate staged cache windows inside the compiled forward."""
        del session
        if self._functional_layout is None:
            a = self.arguments
            output_key, output_value = a[4], a[5]
            self._functional_layout = (
                tuple(a[0].shape), tuple(a[1].shape), tuple(a[2].shape), tuple(a[3].shape),
                tuple(output_key.shape), output_key.dtype, tuple(output_value.shape), output_value.dtype,
                tuple(a[6].shape), tuple(a[7].shape), tuple(a[8].shape), tuple(a[9].shape),
            )
            self.history_key, self.history_value = a[:2]
            self.key_shape, self.key_dtype = tuple(a[2].shape), a[2].dtype
            self.value_shape, self.value_dtype = tuple(a[3].shape), a[3].dtype
            self.metadata_shapes = tuple(tuple(t.shape) for t in a[6:10])
            self.rows = a[6].numel()
            self.metadata = None
            self.counts = None
            self.plan_handle = self.plan.handle
            self.arguments = None
        return self

    def __call__(self, key=None, value=None, counts=None, metadata=None):
        if self._functional_layout is None:
            _execute(*self.arguments, self.plan.handle)
            return self.arguments[4], self.arguments[5]
        if key is None or value is None or tuple(key.shape) != self.key_shape or tuple(value.shape) != self.value_shape:
            raise ValueError("functional window staging requires candidate tensors with prepared geometry")
        if metadata is None:
            metadata = self.metadata
        if metadata is None:
            raise ValueError("functional window staging requires runtime metadata")
        starts, states, offsets, lengths = (metadata.starts, metadata.state_rows,
                                            metadata.query_start_loc, metadata.lengths)
        if tuple(tuple(t.shape) for t in (starts, states, offsets, lengths)) != self.metadata_shapes:
            raise ValueError("functional window staging metadata differs from prepared geometry")
        for tensor, dtype in ((starts, torch.int64), (states, torch.int64),
                              (offsets, torch.int32), (lengths, torch.int32)):
            if tensor.device != key.device or tensor.dtype != dtype:
                raise ValueError("functional window staging metadata has incompatible device or dtype")
        (_, _, _, _, out_key_shape, out_dtype, out_value_shape, out_value_dtype,
         _, _, _, _) = self._functional_layout
        rows = self.rows
        capacity = out_key_shape[1]
        output_key = torch.empty(self.page_shapes[0], dtype=out_dtype, device=key.device)
        output_value = torch.empty(self.page_shapes[1], dtype=out_value_dtype, device=value.device)
        selected_counts = lengths if counts is None else counts
        if (selected_counts.device != key.device or selected_counts.dtype != torch.int32
                or selected_counts.numel() != rows):
            raise ValueError("functional window staging counts differ from prepared geometry")
        _execute(self.history_key, self.history_value, key, value,
                 output_key.view(rows, capacity, *key.shape[1:]),
                 output_value.view(rows, capacity, *value.shape[1:]),
                 starts, states, offsets, lengths, selected_counts, self.plan_handle)
        return output_key, output_value
