# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-Nano preparation session: state allocation, graph capture, and export."""

import contextlib
import hashlib
import json
from dataclasses import dataclass, fields as dataclass_fields
from pathlib import Path

import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.capacity import (
    batch_capacities, prefill_capacities, request_capacity,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.capture import capture_forwards
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase
from ignition.preparation.bootstrap import BasePreparationConfig
from hyperflare_recipes.components.prompt_logprobs import prefill_modes, prefill_graph_count
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state

from .config import PAGE_TOKENS, ModelConfig
from .contract import prepare as prepare_contract
from .decoder import PreparedDecoder, Scratch
from .pool import ContinuationPool, continuation_layout, page_bytes
from .weights import ModelWeights


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    device: int = 0
    stream_overlap: bool = True

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    def __post_init__(self):
        request_capacity(self.max_active)
        if type(self.stream_overlap) is not bool:
            raise ValueError("stream_overlap must be a boolean")
        if not PAGE_TOKENS <= self.context <= 131072 or self.context % PAGE_TOKENS:
            raise ValueError("nemotron_nano context must be 128-aligned in [128,131072]")
        if not 128 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 128:
            raise ValueError("nemotron_nano prefill chunk must be 128-aligned and fit the context")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")

    @property
    def preparation_pages(self):
        return self.prefill_chunk_size // PAGE_TOKENS + 2 * request_capacity(self.max_active)


@torch.no_grad()
@with_autotune_effort
def prepare(snapshot, config: PreparationConfig, *, progress=None, core_storage):
    from .recipe import RECIPE

    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
    transient = contextlib.ExitStack()
    transient.enter_context(core_storage.transient())
    weights = ModelWeights.load(
        manifest, device, shard=TensorParallelShard(0, 1), progress=progress)
    release_unused()
    layout = continuation_layout(weights.config)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold a complete Nemotron-Nano continuation")
    slots, blocks = request_capacity(config.max_active), config.context // PAGE_TOKENS
    state_rows = slots + snapshots
    pages = config.preparation_pages
    total_memory = torch.cuda.mem_get_info(device)[1]
    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.for_model(
            weights.config, state_rows + 1, pages, device,
            storage=core_storage,
            maximum_pages=total_memory // page_bytes(weights.config),
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + 2 * slots))
        vocabulary = weights.config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(
            config.prefill_chunk_size, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
        coordinator = None
        identity = hashlib.sha256(json.dumps({
            "config": weights.config.text,
            "headers": [s.header_sha256 for s in manifest.shards],
            "contract": "nemotron-nano.graph-inputs.v1"}, sort_keys=True).encode()).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks, device=device, checkpoint=identity,
            workload_schema="nemotron-nano", numerical_policy="default",
            coordinator=coordinator, headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage)
        session.__enter__()
        register_benchmark_state(session, pool.reserved_backing, storage=pool.reserved_backing,
                                 restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        examples = {}
        buffers = dict(
            inputs.buffers(), **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers())
    forwards, signatures, metadata = {}, {}, {}
    prefill_sizes, batch_sizes = (
        prefill_capacities(config.prefill_chunk_size),
        batch_capacities(config.max_active))
    count = prefill_graph_count(prefill_sizes, None) + 4 * len(batch_sizes)
    with phase(progress, "Construct graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields):
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields))
            stage.update(advance=1)

        for kind, mode, sizes in prefill_modes(
                prefill_sizes, reversed(batch_sizes), None):
            for capacity in sizes:
                rows = 1 if mode == "prefill" else capacity
                name = f"{kind}{capacity}"
                m = metadata[name] = Metadata.allocate(capacity, rows, blocks, device)
                scratch = Scratch.allocate(
                    capacity, rows, weights.config, device, examples=examples)
                decoder = PreparedDecoder(
                    weights, scratch, m, pool, mode=mode,
                    vocabulary_runtime=None, coordinator=coordinator,
                    session=session, name=name, workspace=arena, examples=examples)
                batch = PreparedBatch(
                    inputs, requests, m, mode=mode, shard=weights.shard, pool=pool)
                forward = PreparedGeneration(
                    decoder, batch, completion, frame, sequence, runtime=None,
                    coordinator=coordinator, session=session,
                    name=name + ".generation", workspace=arena)
                add(name, forward, kind, rows,
                    capacity if mode == "prefill" else 1,
                    (*inputs.buffers(), "sampling_grammar_mask"))
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for capacity in reversed(batch_sizes):
            name = f"resume{capacity}"
            forward = PreparedResume(
                weights, requests, pool, inputs, completion, frame, sequence,
                rows=capacity, runtime=None, vocabulary_runtime=None,
                coordinator=coordinator, session=session, name=name,
                activation_mode="auto", workspace=arena)
            add(name, forward, "resume", capacity, 1,
                (*row_inputs, "sampling_grammar_mask"))
            for mode in ("init", "restore", "snapshot"):
                name = f"{mode}{capacity}"
                forward = PreparedMaintenance(
                    mode, requests, pool, commands, inputs, completion, frame, sequence,
                    runtime=None, coordinator=coordinator, session=session, name=name,
                    capacity=capacity, admission_buffers=admission, draft_state=False)
                fields = (row_inputs if mode == "snapshot"
                         else ("request_state_rows", *admission.__dataclass_fields__))
                add(name, forward, mode, capacity, 1,
                    (*fields, "page_tables", *commands.buffers()))
    with phase(progress, "Prepare and tune kernels") as stage, transient:
        tuning = session.tune(
            progress=progress, show_progress=progress is not None, console=stage.console)
    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
    metadata.clear()
    examples.clear()
    scratch = m = None
    arena.release_preparation()

    def materialize():
        pool.clear_for_preparation()

    graphs, compiled = capture_forwards(
        forwards, signatures, session=session, device=device,
        stream=stream, pool=graph_pool, collective=None, coordinator=coordinator,
        compile_decoder=config.compile_decoder, progress=progress,
        cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
        materialize=materialize, warmup_storage=core_storage,
        compile_kinds=("prefill", "decode", "resume", "init", "restore", "snapshot"))
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()
    assets = {"tokenizer": {"path": str(snapshot / "tokenizer.json")}}
    # Insert message-boundary marks if the template lacks them (required by the
    # engine's frontend template compiler at serve time).
    _tpl = (snapshot / "chat_template.jinja").read_text()
    _mark = "{%- mark -%}"
    if _mark not in _tpl:
        _loop = "{%- for message in messages %}"
        _idx = _tpl.find(_loop)
        if _idx != -1:
            _tpl = _tpl[:_idx] + _mark + _tpl[_idx:]
        _endfor_gen = "{%- endfor -%}{%- if add_generation_prompt -%}"
        _idx2 = _tpl.find(_endfor_gen)
        if _idx2 != -1:
            _ins = _idx2 + len("{%- endfor -%}")
            _tpl = _tpl[:_ins] + _mark + _tpl[_ins:]
    assets["chat_template"] = {"text": _tpl, "sha256": hashlib.sha256(_tpl.encode()).hexdigest()}
    eos = weights.config.raw.get("eos_token_id", 0)
    eos_ids = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    server_config = dict(
        identity=identity, model_id=snapshot.name,
        max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages, state_rows=state_rows, snapshots=snapshots,
        page_tokens=PAGE_TOKENS,
        frontend=prepare_frontend(snapshot, eos_token_ids=eos_ids),
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        assets=assets,
        model_contract=prepare_contract(
            signatures, buffers, pool, vocabulary=vocabulary))
    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=0, world_size=1, device=config.device,
        weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=0, offloaded_bytes=0,
        continuation_bytes=pool.backing.nbytes, state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages, page_bytes=page_bytes(weights.config), page_tokens=PAGE_TOKENS,
        kv_bytes=pages * page_bytes(weights.config),
        completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=arena.nbytes, graphs=len(graphs),
        prefill_capacities=prefill_sizes,
        free_device_bytes=free, total_device_bytes=total,
        headroom_bytes=config.headroom_bytes, tuning=tuning,
        compiled_decoder=config.compile_decoder)
    return PreparedModel(
        rebuild_weights=declare_weights(
            weights, components=("embedding", "norm", "head")),
        device=config.device, graphs=graphs, buffers=buffers,
        signatures=signatures, max_active=config.max_active,
        session=session, server_config=server_config, memory_report=memory,
        export_zero_ranges=(
            *storage_ranges([arena.tensor]), *completion.zero_ranges()),
        resources=(weights, pool, requests, inputs, admission, commands,
                   arena, forwards, compiled, stream, graph_pool, session))
