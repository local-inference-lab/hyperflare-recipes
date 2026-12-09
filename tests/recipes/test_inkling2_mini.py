# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Mini checkpoint geometry, independent loop histories, and expert replay."""

from dataclasses import fields
import json
import os
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.recipes.inkling2.config import ModelConfig


class ExpertForward:
    def __init__(self, operation, source, ids, routes):
        self.operation, self.source, self.ids, self.routes = operation, source, ids, routes
        self.output = torch.empty_like(source)

    def __call__(self):
        self.output.copy_(self.operation(self.source, self.ids, self.routes))


_FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def mini_config_dir(tmp_path):
    (tmp_path / "config.json").write_text((_FIXTURES / "inkling2_mini_config.json").read_text())
    (tmp_path / "hf_quant_config.json").write_text((_FIXTURES / "inkling2_mini_quant_config.json").read_text())
    return tmp_path


@pytest.fixture
def snapshot():
    path = os.environ.get("FLARE_INKLING2_MINI_SNAPSHOT")
    if path is None:
        pytest.skip("requires FLARE_INKLING2_MINI_SNAPSHOT")
    return Path(path)


def test_mini_visits_and_cache_storage(mini_config_dir):
    from hyperflare_recipes.recipes.inkling2.pool import continuation_layout, RankGeometry, page_specs
    config = ModelConfig.load(mini_config_dir)
    t = config.text
    assert len(t.visits) == 48
    assert t.visits[6:18] == tuple((i, 0) for i in range(6, 18))
    assert t.visits[18:30] == tuple((i, 1) for i in range(6, 18))
    assert t.visits[30:42] == tuple((i, 2) for i in range(6, 18))
    assert t.visits[42:] == tuple((i, 0) for i in range(18, 24))
    cache = t.cache_config
    geometry = RankGeometry.of(cache, 1)
    layout = continuation_layout(cache, geometry)
    histories = [layout.region(f"layer{i}.attention_convolution") for i in (6, 18, 30)]
    assert len({r.offset for r in histories}) == 3
    assert cache.global_layers == (5, 11, 17, 23, 29, 35, 41, 47)
    assert sum(s[0] for _, s in page_specs(cache, geometry)) == 2097152
    nvfp4_geometry = RankGeometry.of(cache, 1, kv_format="nvfp4_4o6k")
    assert sum(s[0] for _, s in page_specs(cache, nvfp4_geometry)) == 1_179_648
    assert sum(s[0] for _, s in page_specs(cache, nvfp4_geometry, config.draft)) == 1_441_792
    assert continuation_layout(cache, nvfp4_geometry).row_bytes == 97_517_568
    assert continuation_layout(cache, nvfp4_geometry, config.draft).row_bytes == 101_974_016
    assert config.draft.taps == (5, 23, 41, 48)
    draft_layout = continuation_layout(cache, geometry, config.draft)
    assert draft_layout.row_bytes == 102_891_520
    assert sum(s[0] for _, s in page_specs(cache, geometry, config.draft)) == 2_359_296
    for layer in sorted(config.draft.local_layers):
        for kind in ("key", "value"):
            region = draft_layout.region(f"draft{layer}.{kind}")
            assert region.shape == (config.draft.window, geometry.kv_heads, geometry.head_dim)
            assert region.dtype == torch.float8_e4m3fn


def test_public_release_configuration(mini_config_dir):
    raw = json.loads((mini_config_dir / "config.json").read_text())
    precision = json.loads((mini_config_dir / "hf_quant_config.json").read_text())
    raw.update(architectures=["Inkling2LoopForConditionalGeneration"], dtype="bfloat16",
               quantization_config=precision)
    raw["text_config"]["model_type"] = "inkling2_loop_text"
    raw["vision_config"].update(model_type="inkling2_vision", text_hidden_size=2304)
    for flag in ("pre_norm_pre_affine", "final_norm_pre_affine"):
        raw["text_config"].pop(flag, None)
    model = ModelConfig.from_dict(raw)
    assert model.text.hidden == 2304 and len(model.text.visits) == 48
    assert model.quantization == precision


def test_public_precision_summary_loads_layer_map(mini_config_dir, tmp_path):
    target = tmp_path / "summary"
    target.mkdir()
    raw = json.loads((mini_config_dir / "config.json").read_text())
    raw["quantization_config"] = dict(quant_method="modelopt", quant_algo="NVFP4")
    (target / "config.json").write_text(json.dumps(raw))
    precision = (mini_config_dir / "hf_quant_config.json").read_text()
    (target / "hf_quant_config.json").write_text(precision)
    assert ModelConfig.load(target).quantization == json.loads(precision)


def test_varloop_release_configuration(mini_config_dir):
    # Adapt the reduced local Mini fixture to match the public varloop checkpoint's schema differences
    # (no top-level dtype, explicit sub-config model_type/text_hidden_size, and loop_config.is_varloop=True).
    raw = json.loads((mini_config_dir / "config.json").read_text())
    precision = json.loads((mini_config_dir / "hf_quant_config.json").read_text())
    raw.pop("dtype", None)
    raw.update(architectures=["Inkling2LoopForConditionalGeneration"], quantization_config=precision)
    raw["text_config"]["model_type"] = "inkling2_loop_text"
    raw["text_config"]["loop_config"]["is_varloop"] = True
    raw["vision_config"].update(model_type="inkling2_vision", text_hidden_size=2304)
    for flag in ("pre_norm_pre_affine", "final_norm_pre_affine"):
        raw["text_config"].pop(flag, None)
    model = ModelConfig.from_dict(raw)
    assert model.text.hidden == 2304 and len(model.text.visits) == 48
    assert model.quantization == precision


def test_mini_preparation_identity(mini_config_dir):
    from hyperflare_recipes.recipes.inkling2.config import LoopConfig, MiniTextConfig

    mini = ModelConfig.load(mini_config_dir)
    assert type(mini.text) is MiniTextConfig
    assert type(mini.text.loop) is LoopConfig
    assert tuple(f.name for f in fields(LoopConfig)) == ("core_start", "core_end", "num_passes", "gate_rank")
    raw = json.loads((mini_config_dir / "config.json").read_text())
    raw["quantization_config"] = json.loads((mini_config_dir / "hf_quant_config.json").read_text())
    raw["text_config"]["loop_config"]["is_varloop"] = True
    varloop = ModelConfig.from_dict(raw)
    assert varloop.text == mini.text
    assert varloop.text.loop == mini.text.loop


@pytest.mark.parametrize("field,value", [("num_passes", 0), ("core_start", 7), ("core_end", 30), ("is_varloop", "true")])
def test_invalid_loop_geometry(mini_config_dir, field, value):
    raw = json.loads((mini_config_dir / "config.json").read_text())
    raw["quantization_config"] = json.loads((mini_config_dir / "hf_quant_config.json").read_text())
    raw["text_config"]["loop_config"][field] = value
    with pytest.raises(ValueError):
        ModelConfig.from_dict(raw)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@pytest.mark.parametrize("layer", [0, 20])
def test_expert_checkpoint_replay(snapshot, layer):
    from ignition import runtime_patches
    runtime_patches.apply()
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.recipes.inkling2.mini_weights import MiniWeightLoader
    from hyperflare_recipes.recipes.inkling2.mini_experts import load_experts
    with MiniWeightLoader(inspect_indexed_checkpoint(snapshot), "cuda:0", shard=TensorParallelShard(0, 1), vision=False) as loader:
        experts = load_experts(loader, layer, shard=loader.shard)
    operation = PreparedSiTUExperts(experts, tokens=4, top_k=8)
    torch.manual_seed(917)
    x = torch.randn(4, 2304, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(32, device="cuda", dtype=torch.int32).reshape(4, 8)
    ids[-1] = -1
    weights = torch.softmax(torch.randn(4, 8, device="cuda"), -1) * 8
    expected = operation(x, ids, weights)
    assert torch.isfinite(expected).all()
    assert torch.count_nonzero(expected[-1]) == 0
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = operation(x, ids, weights)
    for _ in range(3):
        x.normal_()
        expected = operation(x, ids, weights)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@pytest.mark.parametrize("layer", [0, 20])
def test_expert_vllm_agreement(snapshot, layer):
    reference = os.environ.get("FLARE_INKLING2_MINI_REFERENCE")
    if not reference:
        pytest.skip("requires independently generated vLLM expert fixtures")
    from safetensors.torch import load_file
    from ignition import runtime_patches
    runtime_patches.apply()
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.recipes.inkling2.mini_weights import MiniWeightLoader
    from hyperflare_recipes.recipes.inkling2.mini_experts import load_experts
    tensors = load_file(reference, device="cuda")
    with MiniWeightLoader(inspect_indexed_checkpoint(snapshot), "cuda:0", shard=TensorParallelShard(0, 1), vision=False) as loader:
        experts = load_experts(loader, layer, shard=loader.shard)
    for tokens in (1, 4, 8, 32, 128, 4096, 8192):
        prefix = f"layer{layer}.{tokens}."
        operation = PreparedSiTUExperts(experts, tokens=tokens, top_k=8)
        actual = operation(tensors[prefix + "input"], tensors[prefix + "ids"].int(), tensors[prefix + "routes"])
        expected = tensors[prefix + "output"]
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        print(f"layer={layer} tokens={tokens} relative_l2={error.item():.6g}")
        # GB10 fixtures measure at most 3.93e-7; allow FP32 reduction-order variation.
        assert torch.isfinite(actual).all() and error <= 1e-6


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@pytest.mark.parametrize("layer", [0, 20])
@torch.no_grad()
def test_expert_compiled_catalog_restore(snapshot, tmp_path, layer):
    from ignition import runtime_patches
    runtime_patches.apply()
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts
    from ignition.preparation.aot import ForwardCache
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.execution import GraphSignature
    from hyperflare_recipes.recipes.inkling2.mini_weights import MiniWeightLoader
    from hyperflare_recipes.recipes.inkling2.mini_experts import load_experts
    with MiniWeightLoader(inspect_indexed_checkpoint(snapshot), "cuda:0", shard=TensorParallelShard(0, 1), vision=False) as loader:
        weights = load_experts(loader, layer, shard=loader.shard)
    operation = PreparedSiTUExperts(weights, tokens=4, top_k=8)
    source = torch.randn(4, 2304, dtype=torch.bfloat16, device="cuda")
    ids = torch.arange(32, dtype=torch.int32, device="cuda").reshape(4, 8)
    ids[-1] = -1
    routes = torch.softmax(torch.randn(4, 8, device="cuda"), -1) * 8
    forward = ExpertForward(operation, source, ids, routes)
    cache = ForwardCache(namespace={"model": "mini-experts", "layer": layer}, device="cuda:0",
                         root=tmp_path, compile_workers=1)
    signature = {"decode": GraphSignature("decode", 4, 1)}
    for _ in range(2):
        compiled = cache.prepare_many({"decode": forward}, signature, materialize=lambda: None)["decode"]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled()
        source.normal_()
        expected = operation(source, ids, routes)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(forward.output, expected, rtol=0, atol=0)
        graph.reset()


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@pytest.mark.parametrize("endpoint", [127, 128, 129, 1025, 4122, 8191, 8192, 8193])
@pytest.mark.parametrize("drafting", [False, True])
@torch.no_grad()
def test_loop_histories_snapshot_branch_restore(snapshot, endpoint, drafting):
    from ignition import runtime_patches
    runtime_patches.apply()
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.state_transfer import PreparedStateTransfer, StateCommands
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, RankGeometry

    config = ModelConfig.load(snapshot)
    text = config.text.cache_config
    pool = ContinuationPool.allocate(text, RankGeometry.of(text, 1), 8, 5, "cuda:0",
                                     draft=config.draft if drafting else None)
    commands = StateCommands.allocate("cuda:0", capacity=4)
    tables = torch.full((4, endpoint // 128 + 1), 3, dtype=torch.int32, device="cuda")
    tables[1].fill_(2)
    tables[2].fill_(1)
    consumed = pool.region("consumed_tokens")
    requests = DeviceRequestState.allocate("cuda:0", vocab_size=128, capacity=4,
                                          consumed_tokens=consumed[1:5, 0])
    rows = torch.arange(1, 5, device="cuda")[:, None].expand(4, 8).contiguous()
    transfer = PreparedStateTransfer(pool, commands, tables, pages=pool.partial_pages(),
                                    page_tokens=128, state_rows=rows, requests=requests)
    transfer.prepare()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        transfer.validate()
        transfer.apply()

    def replay(operations):
        commands.num_ops.fill_(len(operations))
        for index, (source, destination, slot) in enumerate(operations):
            commands.source_slots[index] = source
            commands.destination_slots[index] = destination
            commands.operation[index] = 0
            commands.expected_consumed[index] = endpoint
            commands.request_slots[index] = slot
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()
        graph.replay()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
        for key in ("allocation.all.allocated", "allocation.all.freed", "segment.all.allocated", "segment.all.freed"):
            assert before[key] == after[key]
        assert not commands.errors.count_nonzero()

    # Distinct bytes cover every visit's rings and convolution histories.
    pool.backing[1].random_(0, 256)
    consumed[1] = endpoint
    for cache in pool.pages.values():
        cache.random_(0, 256)
    tails = {name: cache[3].clone() for name, cache in pool.partial_pages()} if endpoint % 128 else {}
    expected = pool.backing[1].clone()
    for name, value in tails.items():
        region = pool.layout.region(name)
        expected[region.offset:region.offset + region.nbytes].copy_(value)
    replay([(1, 5, 0)])
    assert torch.equal(pool.backing[5], expected)
    pool.backing[1].fill_(255)
    for cache in pool.pages.values():
        cache.zero_()
    replay([(5, 2, 1), (5, 3, 2)])
    for row in (2, 3, 5):
        assert torch.equal(pool.backing[row], expected)
    for name, cache in pool.partial_pages():
        if tails:
            assert torch.equal(cache[1], tails[name])
            assert torch.equal(cache[2], tails[name])
        assert not cache[3:].count_nonzero()
    graph.reset()


def test_prepared_residual_mix_tracks_triton_prepared_boolean(monkeypatch):
    """PreparedResidualMix checks boolean triton_prepared rather than CompiledKernel attributes."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.inkling2 import residual

    calls = []

    def fake_launch(kernel, compiled, arguments, grid, **options):
        calls.append((kernel, compiled))

    monkeypatch.setattr(residual, "launch_triton", fake_launch)

    mix = residual.PreparedResidualMix.__new__(residual.PreparedResidualMix)
    mix.tokens = 2
    mix.hidden = 4
    mix.streams = 1
    mix.sources = 1
    mix.addend = False
    mix.split_streams = False
    mix.eps = 1e-6
    mix.use_sm103_cuda = False
    mix._sm103_ext = None
    mix.options = {}
    mix.queries = torch.zeros((1, 4), dtype=torch.bfloat16)
    mix.norms = (torch.ones(4, dtype=torch.bfloat16),)
    mix.triton_prepared = True
    # Even if compiled handles are replaced with None or _Unavailable, triton_prepared
    # prevents re-entering _prepare_triton_kernels and avoids Dynamo type guards on CompiledKernel.
    mix.compiled = None
    mix.fused_compiled = None
    mix._prepare_triton_kernels = lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("_prepare_triton_kernels must not run when triton_prepared is True")
    )

    src = (torch.zeros((2, 4), dtype=torch.bfloat16),)
    out_mix = mix.mix(src)
    out_fused = mix(src)
    assert len(out_mix) == 1 and out_mix[0].dtype == torch.float32
    assert len(out_fused) == 1 and out_fused[0].dtype == torch.bfloat16
    assert len(calls) == 2

    # When triton_prepared is False, lazy preparation runs and sets triton_prepared = True.
    prepared = []

    def fake_prepare(kernel, args, grid, **opts):
        token = SimpleNamespace(compiled=f"compiled:{kernel.__name__}")
        prepared.append(token)
        return token

    monkeypatch.setattr(residual, "prepare_triton", fake_prepare)
    mix2 = residual.PreparedResidualMix.__new__(residual.PreparedResidualMix)
    mix2.tokens = 2
    mix2.hidden = 4
    mix2.streams = 1
    mix2.sources = 1
    mix2.addend = False
    mix2.split_streams = False
    mix2.eps = 1e-6
    mix2.use_sm103_cuda = False
    mix2._sm103_ext = None
    mix2.options = {}
    mix2._examples = {}
    mix2.queries = torch.zeros((1, 4), dtype=torch.bfloat16)
    mix2.norms = (torch.ones(4, dtype=torch.bfloat16),)
    mix2.compiled = None
    mix2.fused_compiled = None
    mix2.triton_prepared = False
    mix2.mix(src)
    assert mix2.triton_prepared is True
    assert len(prepared) == 2


def test_mini_loop_decoder_non_sampling_prefill_captures_dflash2_taps():
    from types import SimpleNamespace
    from hyperflare_recipes.components.dflash2 import PreparedContextCapture
    from hyperflare_recipes.recipes.inkling2.mini_decoder import PreparedLoopDecoder

    tokens, hidden = 6, 4
    metadata = SimpleNamespace(
        token_ids=torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.int64),
        positions=torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64),
        starts=torch.tensor([0], dtype=torch.int32),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        sample_indices=torch.tensor([tokens - 1], dtype=torch.int64),
    )
    target_layers = (1, 3, 4)
    decoder = object.__new__(PreparedLoopDecoder)
    decoder.mode = "prefill"
    decoder.sample = False
    decoder.need_output = True
    decoder.vision_state = None
    decoder.vocabulary_parallel = False
    decoder.reduction_dtype = torch.bfloat16
    decoder.reduce = lambda x: x
    decoder.embedding_norm = lambda x: x
    decoder.first_token = torch.tensor([0], dtype=torch.int64)
    decoder.visits = ((0, 0), (1, 0), (2, 0), (3, 0))
    decoder.context_capture = PreparedContextCapture(
        metadata, hidden * len(target_layers), window=4, compact_prefill=True,
    ).functional()
    decoder.logits = None
    decoder.gather = None

    def make_layer(step):
        def layer(state, _m, _cross_pass=None):
            return SimpleNamespace(blocks=state.blocks, partial=state.partial + step), None
        return layer

    decoder.layers = [make_layer(i + 1) for i in range(4)]
    decoder.output_mix = lambda sources: (sources[-1] * 2.0,)
    decoder.weights = SimpleNamespace(
        embedding=torch.arange(4 * hidden, dtype=torch.bfloat16).view(4, hidden),
        draft=object(),
        config=SimpleNamespace(
            text=SimpleNamespace(hidden=hidden, loop=None, valid_vocabulary=4),
            draft=SimpleNamespace(target_layers=target_layers),
        ),
    )

    sampled_hidden, logits, auxiliary, records = decoder(metadata)
    assert sampled_hidden is None
    assert logits is None
    assert records == ()
    assert auxiliary.shape == (4, hidden * len(target_layers))
    # Compact prefill keeps the last 4 live rows (indices 2..5).
    base = decoder.weights.embedding[metadata.token_ids[2:]]
    # Before visit 1: +1; before visit 3: +1+2+3=+6; after visit 3 & output_mix (*2): (base+10)*2.
    assert torch.equal(auxiliary[:, 0:hidden], base + 1)
    assert torch.equal(auxiliary[:, hidden:2 * hidden], base + 6)
    assert torch.equal(auxiliary[:, 2 * hidden:3 * hidden], (base + 10) * 2.0)


def test_prepared_ring_window_tracks_stage_prepared_boolean(monkeypatch):
    """PreparedRingWindow checks boolean _stage_prepared rather than _stage_compiled."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.inkling2 import attention

    prepared_kernels = []

    def fake_prepare(kernel, args, grid, **opts):
        token = SimpleNamespace(compiled=f"compiled:{kernel.__name__}")
        prepared_kernels.append(token)
        return token

    launched = []

    def fake_launch(kernel, compiled, arguments, grid, **options):
        launched.append((kernel, compiled))

    monkeypatch.setattr(attention, "prepare_triton", fake_prepare)
    monkeypatch.setattr(attention, "launch_triton", fake_launch)

    requests = 2
    tokens = 4
    kv_heads = 2
    dim = 16
    window = 64
    ring = window - 1
    row_elems = kv_heads * dim
    key_rings = torch.zeros((requests, ring * row_elems), dtype=attention.KV_DTYPE)
    value_rings = torch.zeros((requests, ring * row_elems), dtype=attention.KV_DTYPE)
    key = torch.zeros((tokens, kv_heads, dim), dtype=attention.KV_DTYPE)
    value = torch.zeros((tokens, kv_heads, dim), dtype=attention.KV_DTYPE)
    counts = torch.zeros((requests,), dtype=torch.int32)
    metadata = SimpleNamespace(
        max_query_tokens=tokens,
        state_rows=torch.arange(requests, dtype=torch.int32),
        starts=torch.zeros((requests,), dtype=torch.int32),
        lengths=torch.full((requests,), 2, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
    )

    verify_ring = attention.PreparedRingWindow(
        key_rings, value_rings, key, value, metadata,
        ring=ring, window=window, tokens=tokens, counts=counts, mode="verify",
    )
    assert verify_ring._stage_prepared is False
    with pytest.raises(RuntimeError, match="prefill mode"):
        verify_ring.stage(key, value, metadata)

    staged_pages = attention.PreparedRingWindow.staged_page_count(window, tokens)
    staged_key = torch.zeros(
        (requests * staged_pages, attention.PAGE_TOKENS, kv_heads, dim),
        dtype=attention.KV_DTYPE,
    )
    staged_value = torch.zeros_like(staged_key)
    staged_lengths = torch.zeros((requests,), dtype=torch.int32)
    prefill_ring = attention.PreparedRingWindow(
        key_rings, value_rings, key, value, metadata,
        ring=ring, window=window, tokens=tokens, counts=counts, mode="prefill",
        staged_key=staged_key, staged_value=staged_value, staged_lengths=staged_lengths,
    )
    assert prefill_ring._stage_prepared is True
    # Replacing _stage_compiled with None simulates worker-serialized _Unavailable:
    # stage() must branch only on _stage_prepared and never guard on _stage_compiled.
    prefill_ring._stage_compiled = None
    out_k, out_v, out_l = prefill_ring.stage(key, value, metadata)
    assert out_k.shape == staged_key.shape
    assert out_v.shape == staged_value.shape
    assert out_l.shape == staged_lengths.shape
    assert len(launched) == 1
    assert launched[0][0] is attention._stage_kv_kernel


_NVFP4_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _dequantize_nvfp4_4o6k(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_NVFP4_E2M1_LUT, dtype=torch.float32, device=packed.device)
    lo = lut[(packed & 0x0F).long()]
    hi = lut[((packed >> 4) & 0x0F).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    sf = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return vals * sf


def _nvfp4_reference_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor,
    pages: torch.Tensor,
    lengths: torch.Tensor,
    cu: torch.Tensor,
    sink: torch.Tensor,
    *,
    relative_bias: torch.Tensor | None = None,
    relative_bias_factors: torch.Tensor | None = None,
    relative_bias_projection: torch.Tensor | None = None,
) -> torch.Tensor:
    k_full = _dequantize_nvfp4_4o6k(k_cache, k_scales)
    v_full = _dequantize_nvfp4_4o6k(v_cache, v_scales)
    starts = cu.tolist()
    num_q_heads, head_dim = q.shape[1], q.shape[2]
    num_kv_heads = k_full.shape[2]
    group = num_q_heads // num_kv_heads
    if relative_bias is None and relative_bias_factors is not None:
        relative_bias = torch.einsum(
            "thr,dr->thd", relative_bias_factors.float(), relative_bias_projection.float()
        )
    expected = torch.zeros_like(q, dtype=torch.float64)
    for request, length in enumerate(lengths.tolist()):
        begin, end = starts[request:request + 2]
        if begin == end:
            continue
        k = k_full[pages[request].long()].reshape(-1, num_kv_heads, head_dim)[:length].double().repeat_interleave(group, 1)
        v = v_full[pages[request].long()].reshape(-1, num_kv_heads, head_dim)[:length].double().repeat_interleave(group, 1)
        distance = (
            length - (end - begin)
            + torch.arange(end - begin, device=q.device)[:, None]
            - torch.arange(length, device=q.device)[None]
        )
        logits = torch.einsum("thd,khd->thk", q[begin:end].double(), k) / (head_dim ** 0.5)
        if relative_bias is not None:
            extent = relative_bias.shape[-1]
            in_extent = (distance >= 0) & (distance < extent)
            indices = distance.clamp(0, extent - 1)[:, None].expand(-1, num_q_heads, -1)
            logits += relative_bias[begin:end].double().gather(2, indices) * in_extent[:, None]
        logits.masked_fill_(distance[:, None] < 0, -float("inf"))
        row_sink = sink[begin:end].double()
        positive = torch.isposinf(row_sink)
        logits = torch.cat((logits, row_sink.masked_fill(positive, 0)[:, :, None]), dim=-1)
        probs = logits.softmax(-1)[..., :-1].masked_fill(positive[:, :, None], 0)
        expected[begin:end] = torch.einsum("thk,khd->thd", probs, v)
    return expected


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@pytest.mark.parametrize("mode,batch,width", [("decode", 4, 1), ("verify", 4, 8), ("extend", 4, 64)])
@torch.no_grad()
def test_nvfp4_paged_attention_component_modes_and_inactive_rows(mini_config_dir, mode, batch, width):
    from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, PAGE_TOKENS, RankGeometry
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    torch.manual_seed(707 + batch * 11 + width)
    config = ModelConfig.load(mini_config_dir)
    text = config.text.cache_config
    geometry = RankGeometry.of(text, 1, kv_format="nvfp4_4o6k")
    pool = ContinuationPool.allocate(text, geometry, 4, 16, device, draft=config.draft)
    layer = text.global_layers[0]
    k_cache, k_scales = pool.cache(layer, "key"), pool.cache_scales(layer, "key")
    v_cache, v_scales = pool.cache(layer, "value"), pool.cache_scales(layer, "value")
    assert k_cache.shape[1:] == (PAGE_TOKENS, geometry.kv_heads, geometry.head_dim // 2)
    assert k_scales.shape[1:] == (PAGE_TOKENS, geometry.kv_heads, geometry.head_dim // 16)

    total_q = batch * width
    q = (torch.randn(total_q, geometry.heads, geometry.head_dim, device=device) * 0.5).to(torch.bfloat16)
    out = torch.empty_like(q)
    pages = torch.zeros((batch, 4), dtype=torch.int32, device=device)
    lengths = torch.zeros((batch,), dtype=torch.int32, device=device)
    cu = torch.arange(0, total_q + 1, width, dtype=torch.int32, device=device)
    sink = torch.randn(total_q, geometry.heads, dtype=torch.float32, device=device) * 0.5
    key_in = (torch.randn(total_q, geometry.kv_heads, geometry.head_dim, device=device) * 0.5).to(torch.bfloat16)
    val_in = (torch.randn(total_q, geometry.kv_heads, geometry.head_dim, device=device) * 0.5).to(torch.bfloat16)
    slots = torch.full((total_q,), -1, dtype=torch.int64, device=device)

    bias_kw = (
        dict(
            relative_bias_factors=(torch.randn(total_q, geometry.heads, 16, device=device) * 0.25).to(torch.bfloat16),
            relative_bias_projection=(torch.randn(1024, 16, device=device) * 0.25).to(torch.bfloat16),
        )
        if mode == "extend"
        else dict(relative_bias=(torch.randn(total_q, geometry.heads, 1024, device=device) * 0.1).to(torch.bfloat16))
    )

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="test", workload_schema="inkling2", numerical_policy="default", autotune_effort="off"
    ) as session:
        session.register_scratch(arena)
        if mode == "extend":
            dense_bias = torch.zeros(total_q, geometry.heads, 1024, dtype=torch.bfloat16, device=device)
            with pytest.raises(ValueError, match="dense relative_bias"):
                PreparedPagedAttention(
                    q, k_cache, v_cache, pages, lengths, cu, out, sink=sink, mode=mode, width=width,
                    kv_format="nvfp4_4o6k", k_scales=k_scales, v_scales=v_scales,
                    relative_bias=dense_bias, session=session, workspace=arena, name="test_nvfp4_reject_dense",
                )
        attn = PreparedPagedAttention(
            q, k_cache, v_cache, pages, lengths, cu, out, sink=sink, mode=mode, width=width,
            kv_format="nvfp4_4o6k", k_scales=k_scales, v_scales=v_scales,
            session=session, workspace=arena, name=f"test_nvfp4_{mode}", **bias_kw,
        )
        writer = PreparedPagedKVWriter(
            key_in, val_in, k_cache, v_cache, slots, kv_format="nvfp4_4o6k",
            k_scales=k_scales, v_scales=v_scales,
            session=session, name=f"test_nvfp4_{mode}_write",
        ).functional()
        fn = attn.functional(
            session=session, cache_seqlens=None, page_table=None, cu_seqlens_q=None, sink=None,
            **({"relative_bias_factors": None, "relative_bias_projection": None}
               if mode == "extend" else {"relative_bias": None}),
        )
        session.tune()

        # Exercise multi-page request 0, an interior inactive hole at request 1, active request 2, and inactive tail request 3.
        seq0 = 140
        pages[0, 0], pages[0, 1] = 0, 1
        lengths[0] = seq0
        lengths[1] = 0
        pages[2, 0] = 3
        lengths[2] = width
        lengths[3] = 0
        counts = [width, 0, width, 0]
        cu.copy_(torch.tensor([0, counts[0], counts[0] + counts[1], sum(counts[:3]), sum(counts)],
                              dtype=torch.int32, device=device))
        k_hist = (torch.randn(seq0, geometry.kv_heads, geometry.head_dim, device=device) * 0.5).to(torch.bfloat16)
        v_hist = (torch.randn(seq0, geometry.kv_heads, geometry.head_dim, device=device) * 0.5).to(torch.bfloat16)
        writer(k_hist, v_hist, torch.arange(seq0, dtype=torch.int64, device=device))
        k_req2 = (torch.randn(width, geometry.kv_heads, geometry.head_dim, device=device) * 0.5).to(torch.bfloat16)
        v_req2 = (torch.randn(width, geometry.kv_heads, geometry.head_dim, device=device) * 0.5).to(torch.bfloat16)
        writer(k_req2, v_req2, torch.arange(3 * PAGE_TOKENS, 3 * PAGE_TOKENS + width, dtype=torch.int64, device=device))
        # Also write with -1 slots on the inactive tail rows.
        slots[:width] = torch.arange(seq0 - width, seq0, dtype=torch.int64, device=device)
        writer(key_in, val_in, slots)

        # Verify dequantized KV pages match the quantized sources (catches scale/stride mismatches).
        deq_req2_k = _dequantize_nvfp4_4o6k(k_cache[3, :width], k_scales[3, :width])
        assert torch.nn.functional.cosine_similarity(
            deq_req2_k.reshape(-1), k_req2.float().reshape(-1), dim=0
        ).item() > 0.985

        min_cos = 0.998 if mode == "extend" else 0.999
        max_rel_l2 = 0.06 if mode == "extend" else 0.04

        def assert_matches_reference(actual: torch.Tensor, active_rows: int) -> None:
            assert torch.isfinite(actual[:active_rows]).all()
            expected = _nvfp4_reference_attention(
                q, k_cache, k_scales, v_cache, v_scales, pages, lengths, cu, sink, **bias_kw
            )
            act_f = actual[:active_rows].double().reshape(-1)
            exp_f = expected[:active_rows].reshape(-1)
            cos = torch.nn.functional.cosine_similarity(act_f, exp_f, dim=0).item()
            rel_l2 = ((act_f - exp_f).norm() / exp_f.norm().clamp_min(1e-12)).item()
            assert cos > min_cos, f"{mode}: cosine={cos:.6f} <= {min_cos}"
            assert rel_l2 < max_rel_l2, f"{mode}: rel_l2={rel_l2:.6f} >= {max_rel_l2}"
            assert actual[active_rows:].abs().max().item() == 0.0

        result = fn(q, sink=sink, cache_seqlens=lengths, page_table=pages, cu_seqlens_q=cu, **bias_kw)
        torch.cuda.synchronize()
        assert_matches_reference(result, sum(counts))

        # Capture & replay under CUDA graph across varying cu_seqlens_q with zero allocations.
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            captured_out = fn(q, sink=sink, cache_seqlens=lengths, page_table=pages, cu_seqlens_q=cu, **bias_kw)
        session.freeze()
        arena.release_preparation()

        replay_patterns = (
            [width, 0, width, 0],
            [0, 0, 1, 0] if width == 1 else [max(1, width // 2), 0, 1, 0],
        )
        for pattern in replay_patterns:
            cu.copy_(torch.tensor([0, *torch.tensor(pattern).cumsum(0).tolist()], dtype=torch.int32, device=device))
            q.normal_(std=0.5)
            sink.normal_(std=0.5)
            for tensor in bias_kw.values():
                tensor.normal_(std=0.2)
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()
            graph.replay()
            torch.cuda.synchronize()
            after = torch.cuda.memory_stats()
            for key in ("allocation.all.allocated", "allocation.all.freed", "segment.all.allocated", "segment.all.freed"):
                assert before[key] == after[key], f"CUDA graph replay mutated {key}: {before[key]} -> {after[key]}"
            eager = fn(q, sink=sink, cache_seqlens=lengths, page_table=pages, cu_seqlens_q=cu, **bias_kw)
            torch.cuda.synchronize()
            assert torch.equal(captured_out, eager)
            assert_matches_reference(captured_out, sum(pattern))
        graph.reset()


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@pytest.mark.parametrize("endpoint", [127, 128, 129])
@torch.no_grad()
def test_nvfp4_scale_partial_pages_snapshot_branch_restore(mini_config_dir, endpoint):
    from ignition import runtime_patches
    runtime_patches.apply()
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.state_transfer import PreparedStateTransfer, StateCommands
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, RankGeometry

    config = ModelConfig.load(mini_config_dir)
    text = config.text.cache_config
    pool = ContinuationPool.allocate(
        text, RankGeometry.of(text, 1, kv_format="nvfp4_4o6k"), 8, 5, "cuda:0", draft=config.draft
    )
    partial_names = [name for name, _ in pool.partial_pages()]
    assert any(name.endswith(".key_scales") for name in partial_names)
    assert any(name.endswith(".value_scales") for name in partial_names)

    commands = StateCommands.allocate("cuda:0", capacity=4)
    tables = torch.full((4, endpoint // 128 + 1), 3, dtype=torch.int32, device="cuda")
    tables[1].fill_(2)
    tables[2].fill_(1)
    consumed = pool.region("consumed_tokens")
    requests = DeviceRequestState.allocate("cuda:0", vocab_size=128, capacity=4, consumed_tokens=consumed[1:5, 0])
    rows = torch.arange(1, 5, device="cuda")[:, None].expand(4, 8).contiguous()
    transfer = PreparedStateTransfer(
        pool, commands, tables, pages=pool.partial_pages(), page_tokens=128, state_rows=rows, requests=requests
    )
    transfer.prepare()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        transfer.validate()
        transfer.apply()

    def replay(operations):
        commands.num_ops.fill_(len(operations))
        for index, (source, destination, slot) in enumerate(operations):
            commands.source_slots[index] = source
            commands.destination_slots[index] = destination
            commands.operation[index] = 0
            commands.expected_consumed[index] = endpoint
            commands.request_slots[index] = slot
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()
        graph.replay()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
        for key in ("allocation.all.allocated", "allocation.all.freed", "segment.all.allocated", "segment.all.freed"):
            assert before[key] == after[key]
        assert not commands.errors.count_nonzero()

    pool.backing[1].random_(0, 256)
    consumed[1] = endpoint
    for cache in pool.pages.values():
        cache.random_(0, 256)
    tails = {name: cache[3].clone() for name, cache in pool.partial_pages()} if endpoint % 128 else {}
    expected = pool.backing[1].clone()
    for name, value in tails.items():
        region = pool.layout.region(name)
        expected[region.offset:region.offset + region.nbytes].copy_(value)
    replay([(1, 5, 0)])
    assert torch.equal(pool.backing[5], expected)
    pool.backing[1].fill_(255)
    for cache in pool.pages.values():
        cache.zero_()
    replay([(5, 2, 1), (5, 3, 2)])
    for row in (2, 3, 5):
        assert torch.equal(pool.backing[row], expected)
    for name, cache in pool.partial_pages():
        if tails:
            assert torch.equal(cache[1], tails[name])
            assert torch.equal(cache[2], tails[name])
        assert not cache[3:].count_nonzero()
    graph.reset()
