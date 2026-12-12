# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for GLM-5.3 per-request rank-K subspace steering sidecars."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import STEERING_BUFFER, STEERING_PARAMETER
from hyperflare_recipes.recipes.glm53 import contract as glm_contract
from hyperflare_recipes.recipes.glm53 import decoder as glm_decoder
from hyperflare_recipes.recipes.glm53 import stack as glm_stack
from hyperflare_recipes.recipes.glm53.batch import BatchInputs, PreparedBatch
from hyperflare_recipes.recipes.glm53.speculative import PreparedRound
from hyperflare_recipes.recipes.glm53.steering import (
    MAX_SUBSPACE_RANK,
    LayerSteering,
    SteeringSidecar,
    steer_attention,
)
from ignition.components.sampling import DeviceRequestState
from ignition.components.state import StateLayout
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import declare_weights, declared_views


def _orthonormal_basis(rank: int, hidden_size: int, *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((hidden_size, rank), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q.T.contiguous()


def _write_sidecar(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    save_file(tensors, str(path))
    return path


def test_glm53_recipe_imports_without_torch_or_safetensors() -> None:
    script = (
        "import sys\n"
        "from hyperflare_recipes.recipes.glm53.recipe import RECIPE, Glm53Parameters\n"
        "assert RECIPE.name == 'glm53'\n"
        "assert isinstance(RECIPE.parameters, Glm53Parameters)\n"
        "assert RECIPE.parameters.steering_sidecar is None\n"
        "forbidden = {'torch', 'triton', 'safetensors'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports in glm53/recipe.py: {sorted(loaded)}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_glm53_cli_help_exposes_steering_sidecar_without_torch() -> None:
    script = (
        "import contextlib, io, sys\n"
        "from ignition.cli import main\n"
        "from hyperflare_recipes.recipes.glm53.recipe import RECIPE\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    for alias in ('glm-5.3-flash', 'glm-5.3-flash-nvfp4'):\n"
        "        try:\n"
        "            main(['export', alias, '--help'], recipes=(RECIPE,))\n"
        "        except SystemExit as err:\n"
        "            assert err.code == 0\n"
        "assert '--steering-sidecar' in buf.getvalue()\n"
        "forbidden = {'torch', 'transformers', 'flare_heliopause', 'huggingface_hub', 'pynvml', 'safetensors', 'triton'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports during glm53 --help: {sorted(loaded)}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_glm53_parameters_validate_steering_sidecar(tmp_path: Path) -> None:
    from hyperflare_recipes.recipes.glm53.recipe import RECIPE, Glm53Parameters

    ckpt = RECIPE.checkpoints[0]
    ctx = ParameterContext(recipe=RECIPE, checkpoint=ckpt)

    # Default unsteered validates cleanly.
    Glm53Parameters().validate(ctx)

    # Existing sidecar file validates cleanly.
    sidecar_file = tmp_path / "glm53-duo.safetensors"
    sidecar_file.write_bytes(b"placeholder")
    params = Glm53Parameters(steering_sidecar=str(sidecar_file))
    params.validate(ctx)

    # Missing path fails closed with UsageError.
    with pytest.raises(UsageError, match="--steering-sidecar file does not exist"):
        Glm53Parameters(steering_sidecar=str(tmp_path / "missing.safetensors")).validate(ctx)

    # Blank string fails fast in __post_init__.
    with pytest.raises(ValueError, match="non-empty path string"):
        Glm53Parameters(steering_sidecar="   ")


@pytest.mark.parametrize("rank", [1, 2, 4, MAX_SUBSPACE_RANK])
@pytest.mark.parametrize("basis_dtype", [torch.float32, torch.bfloat16])
def test_glm53_steering_sidecar_load_and_projection(
    tmp_path: Path,
    rank: int,
    basis_dtype: torch.dtype,
) -> None:
    hidden = 64
    basis = _orthonormal_basis(rank, hidden, seed=10 + rank).to(basis_dtype)
    sidecar_path = _write_sidecar(
        tmp_path / f"rank{rank}_{basis_dtype}.safetensors",
        {
            "layers.5.strength": torch.tensor(1.0, dtype=torch.float32),
            "layers.5.basis": basis,
            "layers.12.strength": torch.tensor(0.5, dtype=torch.float32),
            "layers.12.basis": _orthonormal_basis(rank, hidden, seed=99 + rank).to(basis_dtype),
        },
    )
    loaded = SteeringSidecar.load(sidecar_path, torch.device("cpu"), hidden_size=hidden, layer_count=45)
    assert sorted(loaded.layers) == [5, 12]
    assert loaded.sha256 == hashlib.sha256(sidecar_path.read_bytes()).digest()
    assert loaded.layers[5].basis.dtype == torch.float32
    assert loaded.layers[5].basis.shape == (rank, hidden)

    # Verify declare_weights discovers SteeringSidecar basis tensors under the steering component.
    @dataclass(frozen=True)
    class _StubWeights:
        steering: SteeringSidecar
    decl = declare_weights(_StubWeights(steering=loaded), components={"steering": "steering"})
    views = list(declared_views(decl))
    assert len(views) == 2
    assert all(v[0].startswith("weights.steering.layers[") and v[0].endswith("].basis") for v in views)

    # Verify alpha=0 is bitwise pristine and alpha=1 erases the rank-K subspace.
    torch.manual_seed(7)
    x = torch.randn((4, hidden), dtype=torch.bfloat16)
    zero_scales = torch.zeros((4, 1), dtype=torch.float32)
    out_zero = steer_attention(x, loaded.layers[5], zero_scales)
    assert torch.equal(out_zero, x)

    mixed_scales = torch.tensor([[0.0], [0.5], [1.0], [1.0]], dtype=torch.float32)
    out_mixed = steer_attention(x, loaded.layers[5], mixed_scales)
    assert torch.equal(out_mixed[0], x[0])

    b_f32 = loaded.layers[5].basis
    # Full removal (scale=1, strength=1) zeroes projection onto the orthonormal basis.
    proj_full = (out_mixed[2:].float() @ b_f32.T).abs().max().item()
    assert proj_full < 5e-2 if basis_dtype == torch.bfloat16 else proj_full < 1e-2

    # Half removal (scale=0.5, strength=1) halves the projection component.
    orig_proj = x[1:2].float() @ b_f32.T
    half_proj = out_mixed[1:2].float() @ b_f32.T
    torch.testing.assert_close(half_proj, 0.5 * orig_proj, atol=2e-2, rtol=5e-2)


def test_glm53_steering_sidecar_validation_rejects_malformed(tmp_path: Path) -> None:
    hidden = 32
    valid_b = _orthonormal_basis(2, hidden, seed=1)

    # Out-of-range layer index.
    p = _write_sidecar(
        tmp_path / "oob.safetensors",
        {"layers.45.strength": torch.tensor(1.0), "layers.45.basis": valid_b},
    )
    with pytest.raises(ValueError, match="outside the GLM-5.3 decoder"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Rank > MAX_SUBSPACE_RANK.
    p = _write_sidecar(
        tmp_path / "big_rank.safetensors",
        {
            "layers.0.strength": torch.tensor(1.0),
            "layers.0.basis": _orthonormal_basis(MAX_SUBSPACE_RANK + 1, hidden, seed=2),
        },
    )
    with pytest.raises(ValueError, match="1 <= rank <="):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Non-orthogonal rows.
    non_orth = torch.stack([valid_b[0], valid_b[0]], dim=0)
    p = _write_sidecar(
        tmp_path / "non_orth.safetensors",
        {"layers.1.strength": torch.tensor(1.0), "layers.1.basis": non_orth},
    )
    with pytest.raises(ValueError, match="must be orthogonal"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Non-unit-norm row.
    bad_norm = valid_b.clone()
    bad_norm[0] *= 2.0
    p = _write_sidecar(
        tmp_path / "bad_norm.safetensors",
        {"layers.1.strength": torch.tensor(1.0), "layers.1.basis": bad_norm},
    )
    with pytest.raises(ValueError, match="zero or unit-norm"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Negative strength.
    p = _write_sidecar(
        tmp_path / "neg.safetensors",
        {"layers.1.strength": torch.tensor(-0.1), "layers.1.basis": valid_b},
    )
    with pytest.raises(ValueError, match="negative-strength"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Positive strength with all-zero basis.
    p = _write_sidecar(
        tmp_path / "zero_basis.safetensors",
        {"layers.1.strength": torch.tensor(1.0), "layers.1.basis": torch.zeros((2, hidden))},
    )
    with pytest.raises(ValueError, match="all-zero basis"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)

    # Zero effective layers.
    p = _write_sidecar(
        tmp_path / "zero_strength.safetensors",
        {"layers.1.strength": torch.tensor(0.0), "layers.1.basis": valid_b},
    )
    with pytest.raises(ValueError, match="at least one positive-strength layer"):
        SteeringSidecar.load(p, torch.device("cpu"), hidden_size=hidden, layer_count=45)


def test_glm53_batch_inputs_speculative_metadata_and_contract_bindings() -> None:
    dev = torch.device("cpu")

    # Unsteered omits steering_scales buffer and core_parameters.
    plain_inputs = BatchInputs.allocate(8, 4, dev, capacity=4, steering=False)
    assert plain_inputs.steering_scales is None
    assert STEERING_BUFFER not in plain_inputs.buffers()

    # Steered exposes steering_scales buffer.
    steered_inputs = BatchInputs.allocate(8, 4, dev, capacity=4, steering=True)
    assert steered_inputs.steering_scales is not None
    assert steered_inputs.steering_scales.shape == (4,)
    assert steered_inputs.steering_scales.dtype == torch.float32
    assert STEERING_BUFFER in steered_inputs.buffers()

    # PreparedBatch.begin gathers per-token steering_scale with 0.0 on padded tail tokens.
    requests = DeviceRequestState.allocate(dev, vocab_size=154880, capacity=4)
    requests.generation[0] = 1
    requests.generation[1] = 1
    requests.consumed_tokens[0] = 0
    requests.consumed_tokens[1] = 0
    steered_inputs.live_rows.fill_(1)
    steered_inputs.row_slot_ids[0] = 0
    steered_inputs.row_generations[0] = 1
    steered_inputs.query_lengths[0] = 5
    steered_inputs.steering_scales.copy_(torch.tensor([0.75, 0.25, 0.5, 1.0]))
    steered_inputs.page_tables[0, 0] = 0

    batch = object.__new__(PreparedBatch)
    batch.inputs = steered_inputs
    batch.requests = requests
    batch.capacity = requests.capacity
    batch.rows = 1
    batch.tokens = 8
    batch.blocks = 4
    batch.mode = "prefill"
    batch.shard = TensorParallelShard(0, 1)
    batch.sample_count = 1
    batch.verification_columns = 1
    batch.shards = SimpleNamespace(token_slots=lambda pos, _pages: pos)
    batch.token_state = SimpleNamespace(
        gather=lambda: (
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
        )
    )
    val_sum = torch.zeros((1, 8), dtype=torch.bfloat16)
    val_sum[0, 4] = 1
    present = torch.tensor([True, False, False, False])
    out_meta = batch.begin(val_sum, present)
    assert out_meta.steering_scale is not None
    assert out_meta.steering_scale.shape == (8, 1)
    assert out_meta.steering_scale.squeeze(1).tolist() == pytest.approx([0.75] * 5 + [0.0] * 3)

    # PreparedRound.target_metadata gathers per-token steering scales for speculative [B * W] tokens.
    round_stub = object.__new__(PreparedRound)
    round_stub.batch = 2
    round_stub.width = 3
    round_stub.owner = SimpleNamespace(
        inputs=steered_inputs,
        requests=requests,
        shards=SimpleNamespace(token_slots=lambda pos, _bt: pos),
    )
    slots = torch.tensor([0, 1], dtype=torch.int64)
    limits = torch.tensor([2, 3], dtype=torch.int32)
    active = torch.tensor([True, True], dtype=torch.bool)
    before = torch.tensor([0, 0], dtype=torch.int32)
    candidates = torch.arange(6, dtype=torch.int64).view(2, 3)
    spec_meta = round_stub.target_metadata(slots, limits, active, before, candidates)
    assert spec_meta.steering_scale is not None
    assert spec_meta.steering_scale.shape == (6, 1)
    assert spec_meta.steering_scale.squeeze(1).tolist() == pytest.approx([0.75, 0.75, 0.25, 0.25, 0.25, 0.0])

    # Contract preparation binds steering_scale ONLY when steering=True and ONLY on text-forward kinds.
    layout = StateLayout.from_specs([("consumed_tokens", (1,), torch.int64)])
    pool = SimpleNamespace(layout=layout)
    base_fields = tuple(steered_inputs.buffers())
    sigs = {
        "prefill8": GraphSignature("prefill", 1, 8, base_fields),
        "decode2": GraphSignature("decode", 2, 1, tuple(f for f in base_fields if f not in ("token_ids", "query_lengths"))),
        "spec2x3": GraphSignature("speculative", 2, 3, base_fields),
        "resume2": GraphSignature("resume", 2, 1, ("request_state_rows", "row_slot_ids", "row_generations", "live_rows", STEERING_BUFFER)),
        "snapshot2": GraphSignature("snapshot", 2, 1, ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")),
    }
    plain_sigs = {
        k: GraphSignature(v.kind, v.batch_capacity, v.token_capacity, tuple(f for f in v.inputs if f != STEERING_BUFFER))
        for k, v in sigs.items()
    }
    plain_contract = glm_contract.prepare(plain_sigs, {"page_tables": torch.zeros(1)}, pool, page_tokens=256, draft_lag=None, steering=False)
    assert not plain_contract.get("core_parameters")

    steered_contract = glm_contract.prepare(sigs, {"page_tables": torch.zeros(1)}, pool, page_tokens=256, draft_lag=None, steering=True)
    core_params = steered_contract["core_parameters"]
    assert len(core_params) == 1
    assert core_params[0]["name"] == STEERING_PARAMETER
    assert core_params[0]["default_value"] == 0.0
    assert core_params[0]["range"] == {"min": 0.0, "max": 1.0}
    by_name = {g["graph"]: g for g in steered_contract["graphs"]}
    for gname in ("prefill8", "decode2", "spec2x3", "resume2"):
        assert any(inp["buffer"] == STEERING_BUFFER for inp in by_name[gname]["inputs"])
    assert not any(inp["buffer"] == STEERING_BUFFER for inp in by_name["snapshot2"]["inputs"])


@pytest.mark.parametrize("sharded", [False, True])
def test_glm53_decoder_serial_and_sharded_steering_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    sharded: bool,
) -> None:
    """PreparedDecoder passes full or shard-indexed token_scale to steered layers and fails closed if missing."""
    hidden = 16
    basis = _orthonormal_basis(2, hidden, seed=5)
    steering = SteeringSidecar(
        layers={1: LayerSteering(strength=1.0, basis=basis)},
        sha256=b"\x01" * 32,
    )
    recorded: list[tuple[int, list[float]]] = []

    class _StubLayer:
        def __init__(self, idx: int, layer_steering: LayerSteering | None) -> None:
            self.idx = idx
            self.steering = layer_steering
            self.module = SimpleNamespace(block_type="linear_attention")
            self.row_shard_kda = False
            self.row_shard_mla = False

        def __call__(self, source, _meta, _carry=None, *, token_scale=None, **_kw):
            if self.steering is not None:
                att = glm_decoder.PreparedGlmLayer._apply_attention_steering(self, source[:, 0, :], token_scale)
                recorded.append((self.idx, token_scale.squeeze(1).tolist()))
                source = att[:, None, :].expand(-1, 4, -1).contiguous()
            return source, None

    dec = object.__new__(glm_stack.PreparedDecoder)
    dec.weights = SimpleNamespace(
        tree=SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace())),
        steering=steering,
    )
    dec.embedding = lambda token_ids, num_rows: torch.ones((token_ids.numel(), hidden), dtype=torch.bfloat16)
    dec._tiered_moe = None
    dec.mode = "prefill"
    dec.vision = None
    dec.pipelined = False
    dec.shard_rows = torch.tensor([1, 3, 5], dtype=torch.int64) if sharded else None
    dec.weight_gather = None
    dec.device = torch.device("cpu")
    dec.layers = [_StubLayer(0, None), _StubLayer(1, steering.layers[1]), _StubLayer(2, None)]
    dec.need_final_norm = False

    scales = torch.tensor([[0.0], [0.2], [0.4], [0.6], [0.8], [1.0]], dtype=torch.float32)
    meta = SimpleNamespace(
        token_ids=torch.zeros(6, dtype=torch.int64),
        recurrent=SimpleNamespace(num_tokens=torch.tensor([6], dtype=torch.int32)),
        indexed=SimpleNamespace(positions=torch.arange(6, dtype=torch.int32)),
        steering_scale=scales,
    )
    dec(meta)
    expected = [0.2, 0.6, 1.0] if sharded else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    assert len(recorded) == 1
    assert recorded[0][0] == 1
    assert recorded[0][1] == pytest.approx(expected)

    # Fail closed if steering_scale is omitted when weights.steering is enabled.
    meta_missing = SimpleNamespace(
        token_ids=torch.zeros(6, dtype=torch.int64),
        recurrent=SimpleNamespace(num_tokens=torch.tensor([6], dtype=torch.int32)),
        indexed=SimpleNamespace(positions=torch.arange(6, dtype=torch.int32)),
        steering_scale=None,
    )
    with pytest.raises(ValueError, match="requires per-token scale metadata"):
        dec(meta_missing)


@pytest.mark.parametrize("mlp_quarters", [False, True])
def test_glm53_decoder_pipelined_passes_exact_shard_scales(
    monkeypatch: pytest.MonkeyPatch,
    mlp_quarters: bool,
) -> None:
    """_call_pipelined indexes scale_a/scale_b with shard_rows_a/shard_rows_b across halves and quarters."""
    hidden = 16
    basis = _orthonormal_basis(2, hidden, seed=13)
    steering = SteeringSidecar(
        layers={0: LayerSteering(strength=1.0, basis=basis)},
        sha256=b"\x02" * 32,
    )
    recorded_halves: list[tuple[list[float], list[float]]] = []

    class _StubPipeLayer:
        def __init__(self, layer_steering: LayerSteering | None) -> None:
            self.steering = layer_steering
            self.module = SimpleNamespace(block_type="linear_attention")
            self.row_shard_kda = False
            self.row_shard_mla = False

        def forward_pipelined(self, incoming, _meta, *, scale_a=None, scale_b=None, **_kw):
            if self.steering is not None:
                assert scale_a is not None and scale_b is not None
                recorded_halves.append((scale_a.squeeze(1).tolist(), scale_b.squeeze(1).tolist()))
                if mlp_quarters:
                    q = scale_a.shape[0] // 2
                    q_scales = (*scale_a.split(q, dim=0), *scale_b.split(q, dim=0))
                    for idx, inc in enumerate(incoming):
                        _ = glm_decoder.PreparedGlmLayer._apply_attention_steering(self, inc[:, 0, :], q_scales[idx])
                else:
                    _ = glm_decoder.PreparedGlmLayer._apply_attention_steering(self, incoming[0][:, 0, :], scale_a)
                    _ = glm_decoder.PreparedGlmLayer._apply_attention_steering(self, incoming[1][:, 0, :], scale_b)
            return incoming, None

    monkeypatch.setattr(glm_stack, "_split_recurrent_metadata", lambda m, _h: (m, m))
    monkeypatch.setattr(glm_stack, "order_barrier", lambda *_a, **_kw: None)

    dec = object.__new__(glm_stack.PreparedDecoder)
    dec.weights = SimpleNamespace(
        tree=SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace())),
        steering=steering,
    )
    dec.embedding = lambda token_ids, num_rows: torch.ones((token_ids.numel(), hidden), dtype=torch.bfloat16)
    dec._tiered_moe = None
    dec.mode = "prefill"
    dec.vision = None
    dec.pipelined = True
    dec.mlp_quarters = mlp_quarters
    dec.half_tokens = 4
    dec.shard_rows_a = torch.tensor([0, 2], dtype=torch.int64)
    dec.shard_rows_b = torch.tensor([5, 7], dtype=torch.int64)
    dec.weight_gather = None
    dec.device = torch.device("cpu")
    dec.layers = [_StubPipeLayer(steering.layers[0]), _StubPipeLayer(None)]
    dec.need_final_norm = False

    scales = torch.tensor([[0.1], [0.2], [0.3], [0.4], [0.5], [0.6], [0.7], [0.8]], dtype=torch.float32)
    meta = SimpleNamespace(
        token_ids=torch.zeros(8, dtype=torch.int64),
        recurrent=SimpleNamespace(num_tokens=torch.tensor([8], dtype=torch.int32)),
        indexed=SimpleNamespace(positions=torch.arange(8, dtype=torch.int32)),
        steering_scale=scales,
    )
    dec(meta)
    assert len(recorded_halves) == 1
    assert recorded_halves[0][0] == pytest.approx([0.1, 0.3])
    assert recorded_halves[0][1] == pytest.approx([0.6, 0.8])
