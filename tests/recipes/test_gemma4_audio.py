# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU unit tests for Gemma 4 USM Conformer audio config, loader, and encoder."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest
import torch

from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature
from hyperflare_recipes.components.paged_batch import BatchInputs
from hyperflare_recipes.recipes.gemma4.audio import (
    AudioGraphInputs,
    Gemma4AudioEncoder,
    Gemma4AudioWeights,
    PreparedAudioGeneration,
)
from hyperflare_recipes.recipes.gemma4.config import (
    AUDIO_FRAME_CAPACITIES,
    AUDIO_MAX_CLIPS,
    AUDIO_MAX_TOKENS,
    AUDIO_TOKEN_ID,
    AudioConfig,
    ModelConfig,
    expected_audio_tensor_specs,
)
from hyperflare_recipes.recipes.gemma4.contract import FRONTEND, prepare as prepare_contract
from hyperflare_recipes.recipes.gemma4.frontend import audio_frontend_settings
from hyperflare_recipes.recipes.gemma4.pool import ContinuationPool
from hyperflare_recipes.recipes.gemma4.recipe import RECIPE

from tests.recipes.test_gemma4 import _e2b_raw, _e4b_raw

CUDA = pytest.mark.skipif(
    not (os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)

_BOA_TOKEN_ID = 256000
_EOA_TOKEN_ID = 258883


def _audio_config_raw() -> dict:
    return {
        "model_type": "gemma4_audio",
        "hidden_size": 1024,
        "num_hidden_layers": 12,
        "num_attention_heads": 8,
        "hidden_act": "silu",
        "subsampling_conv_channels": [128, 32],
        "conv_kernel_size": 5,
        "residual_weight": 0.5,
        "attention_chunk_size": 12,
        "attention_context_left": 13,
        "attention_context_right": 0,
        "attention_logit_cap": 50.0,
        "attention_invalid_logits_value": -1.0e9,
        "use_clipped_linears": True,
        "rms_norm_eps": 1e-6,
        "gradient_clipping": 1e10,
        "output_proj_dims": 1536,
    }


def _with_audio(raw: dict) -> dict:
    return {
        **raw,
        "audio_config": _audio_config_raw(),
        "audio_token_id": AUDIO_TOKEN_ID,
        "boa_token_id": _BOA_TOKEN_ID,
        "eoa_token_id": _EOA_TOKEN_ID,
    }


def _tiny_audio_config(
    *,
    text_hidden_size: int = 48,
    use_clipped_linears: bool = True,
    conv_channels: tuple[int, int] = (8, 4),
) -> AudioConfig:
    return AudioConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        subsampling_conv_channels=conv_channels,
        conv_kernel_size=5,
        residual_weight=0.5,
        attention_chunk_size=4,
        attention_context_left=5,
        attention_logit_cap=50.0,
        attention_invalid_logits_value=-1.0e9,
        use_clipped_linears=use_clipped_linears,
        rms_norm_eps=1e-6,
        gradient_clipping=1e10,
        output_proj_dims=24,
        text_hidden_size=text_hidden_size,
        audio_token_id=AUDIO_TOKEN_ID,
        boa_token_id=_BOA_TOKEN_ID,
        eoa_token_id=_EOA_TOKEN_ID,
        input_mel_bins=32,
    )


def _make_audio_state(tokens: int, features: int, hidden: int, *, device: torch.device | str = "cpu"):
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.vision_state import AudioState, PrefillAudioInputs

    inputs = BatchInputs.allocate(tokens, 1, device, capacity=2)
    requests = DeviceRequestState.allocate(device, vocab_size=300000, capacity=2)
    prefill = PrefillAudioInputs.allocate(tokens, device)
    state = AudioState(
        inputs,
        prefill,
        requests,
        audio_token=AUDIO_TOKEN_ID,
        features=features,
        hidden=hidden,
        audio_slots=2,
    )
    return inputs, requests, prefill, state


def _synthetic_state_dict(
    config: AudioConfig,
    *,
    seed: int = 7,
    dtype: torch.dtype = torch.float32,
    tight_clip: float = 2.0,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    state: dict[str, torch.Tensor] = {}
    for name, shape in expected_audio_tensor_specs(config).items():
        if name.endswith(".input_min") or name.endswith(".output_min"):
            state[name] = torch.tensor(-tight_clip, dtype=dtype)
        elif name.endswith(".input_max") or name.endswith(".output_max"):
            state[name] = torch.tensor(tight_clip, dtype=dtype)
        elif name.endswith(".weight") and len(shape) == 1:
            state[name] = (1.0 + 0.05 * torch.randn(shape, generator=gen)).to(dtype)
        elif name.endswith(".per_dim_scale"):
            state[name] = (0.1 * torch.randn(shape, generator=gen)).to(dtype)
        else:
            state[name] = (0.05 * torch.randn(shape, generator=gen)).to(dtype)
    return state


def _weights_from_state_dict(state_dict: dict[str, torch.Tensor], config: AudioConfig) -> Gemma4AudioWeights:
    def fetch(name: str, expected: tuple[int, ...]) -> torch.Tensor:
        tensor = state_dict[name]
        assert tuple(tensor.shape) == expected, f"{name}: expected {expected}, got {tuple(tensor.shape)}"
        return tensor

    return Gemma4AudioWeights._assemble(config, fetch)


def _read_audio_state_dict(snapshot: Path, config: AudioConfig) -> dict[str, torch.Tensor]:
    """Read only the audio tower and embedder tensors from a snapshot on CPU."""
    from safetensors import safe_open

    manifest = inspect_indexed_checkpoint(snapshot)
    shard_to_keys: dict[Path, list[str]] = {}
    for name in expected_audio_tensor_specs(config):
        shard_to_keys.setdefault(snapshot / manifest.tensors[name].shard, []).append(name)
    state: dict[str, torch.Tensor] = {}
    for shard_path, keys in shard_to_keys.items():
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for name in keys:
                state[name] = f.get_tensor(name)
    return state


def test_audio_config_parses_e2b_and_e4b_and_text_only():
    e2b = ModelConfig.from_dict(_with_audio(_e2b_raw()))
    e4b = ModelConfig.from_dict(_with_audio(_e4b_raw()))

    assert e2b.audio is not None and e4b.audio is not None
    assert e2b.audio.audio_token_id == 258881
    assert e2b.audio.boa_token_id == 256000
    assert e2b.audio.eoa_token_id == 258883
    assert e2b.audio.text_hidden_size == 1536
    assert e4b.audio.text_hidden_size == 2560
    assert e2b.audio.output_proj_dims == 1536
    assert e4b.audio.output_proj_dims == 1536
    assert e2b.audio.head_dim == 128
    assert e2b.audio.context_size == 24
    assert e2b.audio.subsample_proj_input_dim == 1024

    # Explicit JSON null eoa_token_id falls back to eoa_token_index.
    null_eoa_raw = {**_with_audio(_e2b_raw()), "eoa_token_id": None, "eoa_token_index": _EOA_TOKEN_ID}
    assert ModelConfig.from_dict(null_eoa_raw).audio.eoa_token_id == _EOA_TOKEN_ID

    e2b_specs = expected_audio_tensor_specs(e2b.audio)
    e4b_specs = expected_audio_tensor_specs(e4b.audio)
    assert len(e2b_specs) == 752
    assert len(e4b_specs) == 752
    assert e2b_specs["model.embed_audio.embedding_projection.weight"] == (1536, 1536)
    assert e4b_specs["model.embed_audio.embedding_projection.weight"] == (2560, 1536)

    text_only = ModelConfig.from_dict(_e2b_raw())
    assert text_only.audio is None


def test_audio_config_rejects_invalid_fields():
    base = _with_audio(_e2b_raw())

    unsupported = copy.deepcopy(base)
    unsupported["audio_config"]["model_type"] = "whisper"
    assert ModelConfig.from_dict(unsupported).audio is None
    with pytest.raises(ValueError, match="model_type"):
        AudioConfig.from_dict(unsupported)

    for key, bad_val, match in (
        ("input_feat_size", True, "input_feat_size"),
        ("input_feat_size", 0, "input_feat_size"),
        ("hidden_size", 15, "even"),
        ("num_attention_heads", 7, "divisible"),
        ("subsampling_conv_channels", [128], "subsampling_conv_channels"),
        ("attention_context_left", 1, "attention_context_left"),
        ("attention_context_right", 1, "attention_context_right"),
        ("attention_chunk_size", 8, "attention_chunk_size"),
    ):
        bad = copy.deepcopy(base)
        bad["audio_config"][key] = bad_val
        with pytest.raises(ValueError, match=match):
            ModelConfig.from_dict(bad)

    dup_tokens = copy.deepcopy(base)
    dup_tokens["boa_token_id"] = dup_tokens["audio_token_id"]
    with pytest.raises(ValueError, match="pairwise distinct"):
        ModelConfig.from_dict(dup_tokens)

    oob_token = copy.deepcopy(base)
    oob_token["eoa_token_id"] = oob_token["text_config"]["vocab_size"]
    with pytest.raises(ValueError, match="vocab_size"):
        ModelConfig.from_dict(oob_token)

    for key in ("attention_logit_cap", "rms_norm_eps", "gradient_clipping", "residual_weight"):
        for bad_val in (None, float("inf"), float("nan"), True):
            bad_float = copy.deepcopy(base)
            bad_float["audio_config"][key] = bad_val
            with pytest.raises(ValueError, match=key):
                ModelConfig.from_dict(bad_float)

    for bad_bool in (None, "false", 1):
        bad_clip = copy.deepcopy(base)
        bad_clip["audio_config"]["use_clipped_linears"] = bad_bool
        with pytest.raises(ValueError, match="use_clipped_linears"):
            ModelConfig.from_dict(bad_clip)

    for omitted_key in ("boa_token_id", "eoa_token_id"):
        half_pair = copy.deepcopy(base)
        half_pair[omitted_key] = None
        with pytest.raises(ValueError, match="boa_token_id and eoa_token_id"):
            ModelConfig.from_dict(half_pair)


def test_mel_frame_and_token_count_helpers():
    cfg = _tiny_audio_config()
    assert AUDIO_FRAME_CAPACITIES == (256, 1000, 3000)
    assert AUDIO_MAX_TOKENS == 750
    assert AUDIO_MAX_CLIPS == 4
    assert cfg.output_tokens_for_frames(0) == 0
    assert cfg.output_tokens_for_frames(1) == 1
    assert cfg.output_tokens_for_frames(49) == 13
    assert cfg.output_tokens_for_frames(50) == 13
    assert cfg.output_tokens_for_frames(52) == 13
    assert cfg.output_tokens_for_frames(53) == 14


@pytest.mark.parametrize("text_hidden_size", (32, 48))
@pytest.mark.parametrize("valid_frames", (17, 18, 19, 20, 37))
def test_static_bucket_padding_invariance_and_exact_length_agreement(text_hidden_size: int, valid_frames: int):
    config = _tiny_audio_config(text_hidden_size=text_hidden_size, use_clipped_linears=True)
    weights = _weights_from_state_dict(_synthetic_state_dict(config, seed=11), config)

    bucket_frames = 64
    bucket_encoder = Gemma4AudioEncoder(weights, frame_capacity=bucket_frames)
    eager = Gemma4AudioEncoder(weights, frame_capacity=valid_frames)

    gen = torch.Generator().manual_seed(100 + valid_frames)
    valid_mel = torch.randn((1, valid_frames, config.input_mel_bins), generator=gen)

    # 1. Exact-length eager forward
    exact_out = eager(valid_mel)
    expected_tokens = config.output_tokens_for_frames(valid_frames)
    assert exact_out.shape == (1, expected_tokens, text_hidden_size)

    # 2. Static bucket forward with zero padding
    padded_mel = torch.zeros((1, bucket_frames, config.input_mel_bins), dtype=valid_mel.dtype)
    padded_mel[0, :valid_frames].copy_(valid_mel[0])
    frame_count = torch.tensor([valid_frames], dtype=torch.int32)
    bucket_clean = bucket_encoder(padded_mel, frame_count=frame_count).clone()
    assert torch.equal(bucket_clean[0, expected_tokens:], torch.zeros_like(bucket_clean[0, expected_tokens:]))

    # 3. Mutate padded trailing mel frames with extreme values; valid outputs must be bit-identical
    padded_mel[0, valid_frames:].fill_(1e4)
    padded_mel[0, valid_frames::2].fill_(-1e4)
    bucket_mutated = bucket_encoder(padded_mel, frame_count=frame_count).clone()
    assert torch.equal(bucket_clean, bucket_mutated)

    # 4. Static bucket valid tokens must match unpadded exact-length tokens
    torch.testing.assert_close(bucket_clean[0, :expected_tokens], exact_out[0], atol=1e-6, rtol=1e-6)


def test_padded_frames_with_nan_and_inf_never_poison_live_audio_tokens():
    config = _tiny_audio_config(text_hidden_size=48, use_clipped_linears=True)
    weights = _weights_from_state_dict(_synthetic_state_dict(config, seed=17), config)
    encoder = Gemma4AudioEncoder(weights, frame_capacity=16)

    for valid_frames in (2, 5):
        gen = torch.Generator().manual_seed(200 + valid_frames)
        clean_mel = torch.zeros((1, 16, config.input_mel_bins))
        clean_mel[0, :valid_frames] = torch.randn((valid_frames, config.input_mel_bins), generator=gen)
        fc = torch.tensor([valid_frames], dtype=torch.int32)
        clean_out = encoder(clean_mel, frame_count=fc)

        poisoned_mel = clean_mel.clone()
        poisoned_mel[0, valid_frames::2] = float("nan")
        poisoned_mel[0, valid_frames + 1 :: 2] = float("inf")
        poisoned_out = encoder(poisoned_mel, frame_count=fc)
        assert torch.isfinite(poisoned_out).all()
        assert torch.equal(clean_out, poisoned_out)


def test_clipped_linears_actively_clamp_activations():
    config_clipped = _tiny_audio_config(text_hidden_size=48, use_clipped_linears=True)
    config_unclipped = _tiny_audio_config(text_hidden_size=48, use_clipped_linears=False)

    sd_clipped = _synthetic_state_dict(config_clipped, seed=23, tight_clip=0.05)
    sd_unclipped = {k: v for k, v in sd_clipped.items() if k in expected_audio_tensor_specs(config_unclipped)}

    enc_clipped = Gemma4AudioEncoder(_weights_from_state_dict(sd_clipped, config_clipped), frame_capacity=24)
    enc_unclipped = Gemma4AudioEncoder(_weights_from_state_dict(sd_unclipped, config_unclipped), frame_capacity=24)

    mel = 5.0 * torch.randn((1, 24, config_clipped.input_mel_bins), generator=torch.Generator().manual_seed(5))
    out_clipped = enc_clipped(mel)
    out_unclipped = enc_unclipped(mel)
    assert not torch.allclose(out_clipped, out_unclipped)
    assert torch.isfinite(out_clipped).all()


def test_audio_weights_load_enforces_prefixes_and_bf16_dtype(monkeypatch):
    from hyperflare_recipes.recipes.gemma4 import audio as audio_mod

    config = _tiny_audio_config(text_hidden_size=48, use_clipped_linears=True)
    bf16_sd = _synthetic_state_dict(config, seed=37, dtype=torch.bfloat16)
    seen_prefixes = []
    batch_calls = []

    class StubDirectWeightLoader:
        def __init__(self, manifest, device, *, prefixes=None, progress=None, progress_label=None):
            seen_prefixes.append(prefixes)
            self._tensors = manifest

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def load_tensors(self, names):
            batch_calls.append(tuple(names))
            return tuple(self._tensors[name] for name in names)

    monkeypatch.setattr(audio_mod, "DirectWeightLoader", StubDirectWeightLoader)
    loaded = Gemma4AudioWeights.load(bf16_sd, config, torch.device("cpu"))
    assert seen_prefixes[-1] == ("model.audio_tower.", "model.embed_audio.")
    assert len(batch_calls) == 1
    assert set(batch_calls[0]) == set(expected_audio_tensor_specs(config))
    assert loaded.dtype == torch.bfloat16

    fp32_sd = dict(bf16_sd)
    first_key = next(iter(fp32_sd))
    fp32_sd[first_key] = fp32_sd[first_key].float()
    with pytest.raises(ValueError, match="expected BF16"):
        Gemma4AudioWeights.load(fp32_sd, config, torch.device("cpu"))


def _processor_config_raw() -> dict:
    return {
        "audio_ms_per_token": 40,
        "audio_seq_length": 750,
        "feature_extractor": {
            "dither": 0.0,
            "feature_extractor_type": "Gemma4AudioFeatureExtractor",
            "feature_size": 128,
            "fft_length": 512,
            "frame_length": 320,
            "hop_length": 160,
            "input_scale_factor": 1.0,
            "max_frequency": 8000.0,
            "mel_floor": 0.001,
            "min_frequency": 0.0,
            "per_bin_mean": None,
            "per_bin_stddev": None,
            "preemphasis": 0.0,
            "sampling_rate": 16000,
        },
    }


def test_audio_frontend_settings_extracts_and_validates_processor_config(tmp_path: Path):
    model_cfg = ModelConfig.from_dict(_with_audio(_e2b_raw()))
    assert model_cfg.audio is not None

    with pytest.raises(ValueError, match="processor_config.json"):
        audio_frontend_settings(tmp_path, model_cfg.audio)

    proc_path = tmp_path / "processor_config.json"
    proc_path.write_text(json.dumps(_processor_config_raw()))
    settings = audio_frontend_settings(tmp_path, model_cfg.audio)
    assert settings == {
        "gemma4": {
            "sample_rate_hz": 16000,
            "frame_length": 320,
            "hop_length": 160,
            "fft_length": 512,
            "n_mels": 128,
            "min_frequency": 0.0,
            "max_frequency": 8000.0,
            "mel_floor": 0.001,
            "max_audio_tokens": 750,
        }
    }

    for key in ("preemphasis", "dither", "input_scale_factor"):
        for bad_val in (None, float("inf"), True):
            bad = _processor_config_raw()
            bad["feature_extractor"][key] = bad_val
            proc_path.write_text(json.dumps(bad, allow_nan=True))
            with pytest.raises(ValueError, match=key):
                audio_frontend_settings(tmp_path, model_cfg.audio)

    for section, key, bad_val, match in (
        ("feature_extractor", "preemphasis", 0.97, "preemphasis"),
        ("feature_extractor", "feature_size", 80, "feature_size"),
        ("feature_extractor", "feature_size", 128.0, "feature_size"),
        (None, "audio_seq_length", AUDIO_MAX_TOKENS + 1, "audio_seq_length"),
    ):
        bad = _processor_config_raw()
        (bad[section] if section else bad)[key] = bad_val
        proc_path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=match):
            audio_frontend_settings(tmp_path, model_cfg.audio)

    for bad_feat_size in (80, 128.0, True):
        bad_raw = _with_audio(_e2b_raw())
        bad_raw["audio_config"]["input_feat_size"] = bad_feat_size
        with pytest.raises(ValueError, match="input_feat_size"):
            AudioConfig.from_dict(bad_raw)


def test_audio_graph_inputs_match_helios_tensor_layout():
    audio_inputs = AudioGraphInputs.allocate(3000, "cpu", mel_bins=128)
    bufs = audio_inputs.buffers()
    assert set(bufs) == {
        "audio_mel_features",
        "audio_num_frames",
        "audio_num_features",
        "audio_feature_offset",
        "audio_slot",
        "audio_generation",
    }
    assert bufs["audio_mel_features"].dtype == torch.float32
    assert tuple(bufs["audio_mel_features"].shape) == (3000, 128)
    for name in ("audio_num_frames", "audio_num_features", "audio_feature_offset", "audio_slot"):
        assert bufs[name].dtype == torch.int32
        assert tuple(bufs[name].shape) == (1,)
    assert int(bufs["audio_slot"].item()) == -1
    assert bufs["audio_generation"].dtype == torch.int64
    assert tuple(bufs["audio_generation"].shape) == (1,)


def _build_audio_contract_fixture():
    model_cfg = ModelConfig.from_dict(_with_audio(_e2b_raw()))
    assert model_cfg.audio is not None
    pool = ContinuationPool.for_model(model_cfg, 4, 4, "cpu")
    inputs = BatchInputs.allocate(128, 4, "cpu", capacity=4)
    audio_inputs = AudioGraphInputs.allocate(3000, "cpu", mel_bins=128)
    buffers = {
        **inputs.buffers(),
        **audio_inputs.buffers(),
        "audio_token_indices": torch.full((128,), -1, dtype=torch.int32),
        "audio_feature_slot": torch.full((1,), -1, dtype=torch.int32),
        "prompt_target_tokens": torch.zeros(128, dtype=torch.int32),
        "state_pool": pool.backing,
    }
    decode_fields = tuple(inputs.buffers())
    prefill_fields = (*decode_fields, "audio_token_indices", "audio_feature_slot")
    scored_fields = (*prefill_fields, "prompt_target_tokens")
    audio_fields = (*audio_inputs.buffers(), "audio_feature_slot")
    signatures = {
        "prefill128": GraphSignature("prefill", 1, 128, prefill_fields, speculation_enabled=False),
        "terminal_prefill128": GraphSignature("terminal_prefill", 1, 128, prefill_fields, speculation_enabled=False),
        "scored_prefill128": GraphSignature("scored_prefill", 1, 128, scored_fields, speculation_enabled=False),
        "decode1": GraphSignature("decode", 1, 1, decode_fields, speculation_enabled=False),
        "audio256": GraphSignature("audio", 1, 256, audio_fields, speculation_enabled=None),
        "audio1000": GraphSignature("audio", 1, 1000, audio_fields, speculation_enabled=None),
        "audio3000": GraphSignature("audio", 1, 3000, audio_fields, speculation_enabled=None),
    }
    return model_cfg, pool, buffers, signatures, decode_fields


def test_audio_contract_emission_and_non_audio_backward_compatibility():
    model_cfg, pool, buffers, signatures, decode_fields = _build_audio_contract_fixture()

    contract_buffers = dict(buffers)
    contract = prepare_contract(
        signatures,
        contract_buffers,
        pool,
        vocabulary=model_cfg.vocabulary,
        audio_config=model_cfg.audio,
        audio_slots=4,
    )
    assert contract["audio"] == {
        "feature_slots": 4,
        "features_per_request": 750,
        "max_clips": 4,
        "frames_per_feature": 4,
        "frame_capacities": [256, 1000, 3000],
        "mel_bins": 128,
    }
    assert contract["frontend"]["audio_preparation"] == p.GEMMA4_AUDIO_PREPARATION
    assert contract["frontend"]["audio_tokens"] == {
        "feature_token": AUDIO_TOKEN_ID,
        "start_token": _BOA_TOKEN_ID,
        "end_token": _EOA_TOKEN_ID,
    }

    by_name = {g["graph"]: g for g in contract["graphs"]}
    assert by_name["audio3000"]["kind"] == p.AUDIO
    assert by_name["audio3000"]["state"] == []
    assert by_name["audio3000"]["pending_token"] is None
    audio_sources = {entry["buffer"]: entry["source"] for entry in by_name["audio3000"]["inputs"]}
    assert audio_sources["audio_mel_features"] == p.AUDIO_TENSOR
    assert audio_sources["audio_num_frames"] == p.AUDIO_TENSOR
    assert audio_sources["audio_num_features"] == p.AUDIO_TENSOR
    assert audio_sources["audio_feature_offset"] == p.AUDIO_TENSOR
    assert audio_sources["audio_slot"] == p.REQUEST_SLOT
    assert audio_sources["audio_generation"] == p.REQUEST_GENERATION
    assert audio_sources["audio_feature_slot"] == p.AUDIO_FEATURE_SLOT

    for prefill_name in ("prefill128", "terminal_prefill128", "scored_prefill128"):
        sources = {entry["buffer"]: entry["source"] for entry in by_name[prefill_name]["inputs"]}
        assert sources["audio_token_indices"] == p.AUDIO_FEATURE_INDEX
        assert sources["audio_feature_slot"] == p.AUDIO_FEATURE_SLOT

    decode_buffers = {entry["buffer"] for entry in by_name["decode1"]["inputs"]}
    assert "audio_token_indices" not in decode_buffers
    assert "audio_feature_slot" not in decode_buffers

    with pytest.raises(ValueError, match="audio graphs require"):
        prepare_contract(signatures, dict(buffers), pool, vocabulary=model_cfg.vocabulary)

    # Non-audio contract omits all audio fields and matches legacy FRONTEND.
    text_only_sigs = {
        "prefill128": GraphSignature("prefill", 1, 128, decode_fields, speculation_enabled=False),
        "decode1": GraphSignature("decode", 1, 1, decode_fields, speculation_enabled=False),
    }
    text_contract = prepare_contract(text_only_sigs, dict(buffers), pool, vocabulary=model_cfg.vocabulary)
    assert "audio" not in text_contract
    assert "audio_preparation" not in text_contract["frontend"]
    assert "audio_tokens" not in text_contract["frontend"]
    assert text_contract["frontend"] == FRONTEND

    # Verify Checkpoint.device_bytes stays language-model-only (replicated audio is accounted per-rank).
    checkpoints = {cp.alias: cp for cp in RECIPE.checkpoints}
    assert checkpoints["gemma-4-e2b"].device_bytes == 9_414_698_574
    assert checkpoints["gemma-4-e4b"].device_bytes == 15_085_159_516
    assert checkpoints["gemma-4-e4b-nvfp4"].device_bytes == 7_311_277_052
    assert checkpoints["gemma-4-26b-a4b"].device_bytes == 51_305_706_052
    assert checkpoints["gemma-4-31b"].device_bytes == 62_333_727_872


def test_decoder_audio_injection_masks_ple_token_ids_and_projects_injected_hidden():
    from types import SimpleNamespace

    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.gemma4.decoder import PreparedDecoder

    hidden_dim = 4
    ple_dim = 2
    inputs, _requests, prefill, audio_state = _make_audio_state(6, 4, hidden_dim)
    audio_state.arena[0, 0].fill_(7.0)
    audio_state.arena[0, 1].fill_(9.0)
    prefill.audio_feature_slot.fill_(0)
    # Include stale nonnegative indices in padded inactive rows 4..6 to verify m.positions >= 0 guard.
    prefill.audio_token_indices.copy_(torch.tensor([-1, 0, 1, -1, 0, 1], dtype=torch.int32))

    seen_ple_ids = []
    seen_ple_hidden = []

    decoder = PreparedDecoder.__new__(PreparedDecoder)
    decoder.mode = "prefill"
    decoder.audio_state = audio_state
    decoder.config = SimpleNamespace(
        text={"pad_token_id": 7},
        ple_vocabulary=262144,
        num_layers=1,
        ple_dim=ple_dim,
    )
    decoder.sliding_inv_freq = decoder.full_inv_freq = torch.ones(1)
    decoder.embedding = lambda *, token_ids, num_rows: torch.ones((token_ids.numel(), hidden_dim), dtype=torch.bfloat16)
    decoder.embed_scale = torch.tensor(1.0, dtype=torch.bfloat16)

    def fake_ple_embed(*, token_ids, num_rows):
        seen_ple_ids.append(token_ids.clone())
        return torch.zeros((token_ids.numel(), ple_dim), dtype=torch.bfloat16)

    def fake_ple_proj(hidden):
        seen_ple_hidden.append(hidden.clone())
        return torch.zeros((hidden.shape[0], ple_dim), dtype=torch.bfloat16)

    decoder.ple_embedding = fake_ple_embed
    decoder.ple_pad_token_id = 7
    decoder.ple_model_proj = fake_ple_proj
    decoder.ple_embed_scale = torch.tensor(1.0, dtype=torch.bfloat16)
    decoder.ple_input_scale = torch.tensor(1.0, dtype=torch.bfloat16)
    decoder.ple_combine_scale = torch.tensor(1.0, dtype=torch.bfloat16)
    decoder.weights = SimpleNamespace(
        norm=torch.ones(hidden_dim, dtype=torch.bfloat16),
        ple=SimpleNamespace(norm=torch.ones(ple_dim, dtype=torch.bfloat16)),
    )
    decoder.layers = []
    decoder.eps = 1e-6
    decoder.softcap = None
    decoder.scoring = None
    decoder.sample = True
    decoder.head = lambda source: source.clone()

    token_ids = torch.tensor([[_BOA_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, _EOA_TOKEN_ID]], dtype=torch.int64)
    m = Metadata.pack(
        torch.tensor([0]),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([0]),
        torch.zeros((1, 1), dtype=torch.int32),
        token_ids,
        torch.tensor([1], dtype=torch.int32),
        token_capacity=6,
        sample_count=1,
    )
    assert (m.positions[4:] < 0).all()
    decoder(m)

    assert len(seen_ple_ids) == 1
    assert seen_ple_ids[0].tolist()[:4] == [_BOA_TOKEN_ID, 7, 7, _EOA_TOKEN_ID]
    assert len(seen_ple_hidden) == 1
    assert torch.equal(seen_ple_hidden[0][0], torch.ones(hidden_dim, dtype=torch.bfloat16))
    assert torch.equal(seen_ple_hidden[0][1], torch.full((hidden_dim,), 7.0, dtype=torch.bfloat16))
    assert torch.equal(seen_ple_hidden[0][2], torch.full((hidden_dim,), 9.0, dtype=torch.bfloat16))
    assert torch.equal(seen_ple_hidden[0][3], torch.ones(hidden_dim, dtype=torch.bfloat16))
    # Inactive padded rows (m.positions < 0) must never inject audio features.
    assert torch.equal(seen_ple_hidden[0][4], torch.ones(hidden_dim, dtype=torch.bfloat16))
    assert torch.equal(seen_ple_hidden[0][5], torch.ones(hidden_dim, dtype=torch.bfloat16))

    # Text-only prefill (audio_feature_slot == -1) must skip audio injection and PLE audio masking.
    prefill.audio_feature_slot.fill_(-1)
    decoder(m)
    assert seen_ple_ids[-1].tolist()[:4] == [_BOA_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, _EOA_TOKEN_ID]
    assert torch.equal(seen_ple_hidden[-1], torch.ones((6, hidden_dim), dtype=torch.bfloat16))

    # Exercise AudioState.validate_prefill (valid audio tokens, out-of-range index, wrong token ID,
    # mismatched generation, and text-only -1 slot).
    inputs.row_slot_ids[0] = 0
    inputs.row_generations[0] = 5
    audio_state.generation[0] = 5
    audio_state.count[0] = 2
    prefill.audio_feature_slot.fill_(0)
    prefill.audio_token_indices.copy_(torch.tensor([-1, 0, 1, -1, -1, -1], dtype=torch.int32))
    live_tokens = torch.tensor([_BOA_TOKEN_ID, AUDIO_TOKEN_ID, AUDIO_TOKEN_ID, _EOA_TOKEN_ID, 0, 0], dtype=torch.int64)
    lengths = torch.tensor([4], dtype=torch.int32)
    assert bool(audio_state.validate_prefill(live_tokens, lengths))
    prefill.audio_token_indices[2] = 2  # out of range (>= count[0] == 2)
    assert not bool(audio_state.validate_prefill(live_tokens, lengths))
    prefill.audio_token_indices[2] = 1
    bad_tok = live_tokens.clone()
    bad_tok[1] = 123  # non-audio token with nonnegative feature index
    assert not bool(audio_state.validate_prefill(bad_tok, lengths))
    audio_state.generation[0] = 4  # mismatched generation
    assert not bool(audio_state.validate_prefill(live_tokens, lengths))
    audio_state.generation[0] = 5
    prefill.audio_feature_slot.fill_(-1)
    prefill.audio_token_indices.fill_(-1)  # text-only -1 slot
    assert bool(audio_state.validate_prefill(live_tokens, lengths))


def test_prepared_audio_generation_forward_validation_and_multi_clip_offsets():
    from ignition.components.completion import CompletionOutputs

    config = _tiny_audio_config(text_hidden_size=48, use_clipped_linears=True)
    weights = _weights_from_state_dict(_synthetic_state_dict(config, seed=41), config)
    encoder = Gemma4AudioEncoder(weights, frame_capacity=32)

    _inputs, requests, prefill, state = _make_audio_state(16, 16, 48)
    audio_inputs = AudioGraphInputs.allocate(32, "cpu", mel_bins=config.input_mel_bins)
    completion = CompletionOutputs.allocate((2, 2, 17), device="cpu")
    gen = PreparedAudioGeneration(
        encoder,
        audio_inputs,
        state,
        completion=completion,
        frame=torch.zeros(1, dtype=torch.int32),
        sequence=torch.zeros(1, dtype=torch.int64),
    )
    assert gen.publish._slot is audio_inputs.audio_slot
    assert gen.publish._generation is audio_inputs.audio_generation
    assert gen.publish._offset is audio_inputs.audio_feature_offset

    # PreparedFeaturePublication dispatches Triton kernels (exercised unmocked in the CUDA-gated
    # PreparedAudioGeneration test below); capture its arguments here for CPU guard coverage.
    published = []
    gen.publish = lambda output, live_features, errors: published.append(
        (output.clone(), int(live_features.item()), int(errors.item()))
    )
    mel_seed = torch.randn((32, config.input_mel_bins), generator=torch.Generator().manual_seed(13))

    def reset_valid(generation: int = 9):
        requests.generation[0] = generation
        requests.status[0] = 1
        state.generation[0] = 0
        state.count[0] = 0
        prefill.audio_feature_slot.fill_(0)
        audio_inputs.audio_slot.fill_(0)
        audio_inputs.audio_generation.fill_(generation)
        audio_inputs.audio_num_frames.fill_(12)
        audio_inputs.audio_num_features.fill_(3)
        audio_inputs.audio_feature_offset.fill_(0)
        audio_inputs.audio_mel_features.copy_(mel_seed)

    # 1. Clip 0 on fresh generation (offset=0, 12 frames -> 3 features): succeeds with errors == 0.
    reset_valid(generation=7)
    _, errs = gen.forward()
    assert int(errs.item()) == 0
    assert published[-1][1] == 3 and published[-1][2] == 0

    # 2. Clip 1 in same generation (same_epoch=True, offset == state.count[0] == 3): succeeds.
    state.generation[0] = 7
    state.count[0] = 3
    audio_inputs.audio_num_frames.fill_(16)
    audio_inputs.audio_num_features.fill_(4)
    audio_inputs.audio_feature_offset.fill_(3)
    _, errs = gen.forward()
    assert int(errs.item()) == 0
    assert published[-1][1] == 4 and published[-1][2] == 0

    # 3. Non-zero offset on a fresh generation (same_epoch=False) must fail validation (error bit 1).
    requests.generation[0] = 8
    audio_inputs.audio_generation.fill_(8)
    audio_inputs.audio_feature_offset.fill_(3)
    _, errs = gen.forward()
    assert int(errs.item()) == 1
    assert published[-1][1] == 0 and published[-1][2] == 1

    # 4. Non-finite Mel value in padded tail (>= frames) stays valid, but in live frames fails
    #    while sanitizing the encoder input so published outputs remain finite.
    audio_inputs.audio_feature_offset.fill_(0)
    audio_inputs.audio_mel_features[20, 0] = float("nan")
    _, errs = gen.forward()
    assert int(errs.item()) == 0
    audio_inputs.audio_mel_features[2, 0] = float("inf")
    _, errs = gen.forward()
    assert int(errs.item()) == 1
    assert torch.isfinite(published[-1][0]).all()

    # 5. All remaining pure-PyTorch validation guards: frames <= 0, frames > capacity,
    #    features != expected_features, offset < 0, offset + features > arena.shape[1],
    #    inactive r.status[slot] != 1, bad audio_slot, bad feature_slot.
    reset_valid()
    assert int(gen.forward()[1].item()) == 0

    for mutate in (
        lambda: audio_inputs.audio_num_frames.fill_(0),
        lambda: audio_inputs.audio_num_frames.fill_(33),
        lambda: audio_inputs.audio_num_features.fill_(4),
        lambda: audio_inputs.audio_feature_offset.fill_(-1),
        lambda: (state.generation.__setitem__(0, 9), state.count.__setitem__(0, 14), audio_inputs.audio_feature_offset.fill_(14)),
        lambda: requests.status.__setitem__(0, 0),
        lambda: audio_inputs.audio_slot.fill_(-1),
        lambda: audio_inputs.audio_slot.fill_(2),
        lambda: prefill.audio_feature_slot.fill_(-1),
        lambda: prefill.audio_feature_slot.fill_(2),
    ):
        reset_valid()
        mutate()
        _, errs = gen.forward()
        assert int(errs.item()) == 1 and published[-1][1] == 0

    # 6. Non-finite encoder output sets error bit 64 ONLY for live rows, not padded rows.
    reset_valid()
    orig_encoder = gen.encoder
    for bad_slice, expected_err in ((slice(3, None), 0), (1, 64)):
        stub_out = torch.zeros((1, 8, 48))
        stub_out[0, bad_slice] = float("nan")
        gen.encoder = lambda mel, *, frame_count=None, _out=stub_out: _out
        gen.encoder.frame_capacity = orig_encoder.frame_capacity
        gen.encoder.token_capacity = orig_encoder.token_capacity
        gen.encoder.weights = orig_encoder.weights
        _, errs = gen.forward()
        assert int(errs.item()) == expected_err


def test_decoder_ple_pad_token_id_validation(monkeypatch):
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.gemma4 import decoder as decoder_mod

    monkeypatch.setattr(decoder_mod, "cache_bindings", lambda m: None)
    monkeypatch.setattr(decoder_mod, "persistent_copy", lambda t: t)

    class _DummyEmbed:
        def __init__(self, *a, **kw):
            pass

        def functional(self, *a, **kw):
            pass

    monkeypatch.setattr(decoder_mod, "PreparedEmbedding", _DummyEmbed)

    class _StopAfterPadCheck(RuntimeError):
        pass

    monkeypatch.setattr(decoder_mod, "declaration_tensor", lambda *a, **kw: (_ for _ in ()).throw(_StopAfterPadCheck()))

    def make_decoder(pad_val):
        cfg = SimpleNamespace(
            text={"pad_token_id": pad_val},
            hidden=4,
            rms_norm_eps=1e-6,
            final_logit_softcapping=None,
            num_layers=1,
            ple_dim=2,
            ple_vocabulary=100,
        )
        weights = SimpleNamespace(
            config=cfg,
            embedding=torch.zeros((100, 4)),
            ple=SimpleNamespace(embedding=torch.zeros((100, 2)), model_proj=torch.zeros((2, 4))),
        )
        scratch = SimpleNamespace(activations=torch.zeros((2, 4)))
        meta = SimpleNamespace(token_ids=torch.zeros(2, dtype=torch.int64), live_counts=torch.ones(1, dtype=torch.int32))
        return decoder_mod.PreparedDecoder(
            weights, scratch, meta, None, mode="prefill", session=None, name="t", workspace=None, examples={},
        )

    # JSON null pad_token_id must fall back to 0 without raising TypeError.
    with pytest.raises(_StopAfterPadCheck):
        make_decoder(None)
    # Valid in-range int succeeds past pad check.
    with pytest.raises(_StopAfterPadCheck):
        make_decoder(42)
    # Out-of-bounds or non-int pad_token_id must raise ValueError.
    for bad in (-1, 100, True, "0"):
        with pytest.raises(ValueError, match="pad_token_id"):
            make_decoder(bad)


def test_gemma4_language_model_only_parameter_and_config(monkeypatch, tmp_path, capsys):
    from dataclasses import replace
    from types import SimpleNamespace

    from ignition import planning
    from ignition.cli import main as cli_main, parse_args
    from ignition.cli.preparation import resolve_parameters
    from ignition.parameters import ParameterContext, UsageError
    from hyperflare_recipes.recipes import recipes, resolve
    from hyperflare_recipes.recipes.gemma4 import bootstrap
    from hyperflare_recipes.recipes.gemma4.recipe import Gemma4Checkpoint, Gemma4Parameters, inspect_replacement

    default_cfg = bootstrap.PreparationConfig()
    assert default_cfg.language_model_only is False

    # Drive the real Ignition CLI parser + resolve_parameters for --language-model-only,
    # --packed-prefill, --mixed-prefill, and --help across export and debug-serve.
    model = resolve("gemma-4-e2b")
    all_recipes = recipes()
    args = parse_args(["export", "gemma-4-e2b", "--language-model-only"], recipes=all_recipes)
    parsed = resolve_parameters(model, args)
    assert isinstance(parsed, Gemma4Parameters)
    assert parsed.language_model_only is True

    for cmd in ("export", "debug-serve"):
        for alias in ("gemma-4-e2b", "gemma-4-e4b", "gemma-4-e4b-nvfp4"):
            with pytest.raises(SystemExit) as exc:
                cli_main([cmd, alias, "--help"], recipes=all_recipes)
            assert exc.value.code == 0
            assert "--language-model-only" in capsys.readouterr().out
        for alias in (
            "gemma-4-12b",
            "gemma-4-12b-nvfp4",
            "gemma-4-26b-a4b",
            "gemma-4-26b-a4b-nvfp4",
            "gemma-4-31b",
            "gemma-4-31b-nvfp4",
        ):
            with pytest.raises(SystemExit) as exc:
                cli_main([cmd, alias, "--help"], recipes=all_recipes)
            assert exc.value.code == 0
            assert "--language-model-only" not in capsys.readouterr().out

    with pytest.raises(UsageError, match="not supported by gemma-4-31b"):
        parse_args(["export", "gemma-4-31b", "--language-model-only"], recipes=all_recipes)
    assert cli_main(["export", "gemma-4-31b", "--language-model-only"], recipes=all_recipes) == 2
    capsys.readouterr()

    for bad_flag in ("--packed-prefill", "--mixed-prefill"):
        bad_args = parse_args(["export", "gemma-4-e2b", bad_flag], recipes=all_recipes)
        with pytest.raises(UsageError, match="does not support"):
            resolve_parameters(model, bad_args)

    # Planning accounts for replicated per-rank audio storage on TP1 and TP2, and --language-model-only reclaims it.
    gpu = planning.Gpu(0, "NVIDIA GeForce RTX 5090", "GPU-0", 32 << 30, 31 << 30, (12, 0))
    def fit(m, params, gpus=(gpu,)):
        return planning.fit(m.recipe, m.checkpoint, gpus, parameters=params, reserve_bytes=0)
    plan_default = fit(model, model.recipe.parameters)
    plan_lmo = fit(model, parsed)
    assert plan_default.language_model_only is False
    assert plan_lmo.language_model_only is True
    assert plan_default.weights_bytes - plan_lmo.weights_bytes == 614_368_768
    assert plan_default.graph_bytes - plan_lmo.graph_bytes == 4 * 750 * 1536 * 2
    assert plan_default.fixed_bytes - plan_lmo.fixed_bytes == 623_584_768
    assert plan_lmo.pages > plan_default.pages

    # E4B and E4B-NVFP4 account for E4B audio weights + 4 * 750 * 2560 * 2 arena (632_874_496 bytes).
    for e4b_alias in ("gemma-4-e4b", "gemma-4-e4b-nvfp4"):
        e4b_model = resolve(e4b_alias)
        e4b_def = fit(e4b_model, e4b_model.recipe.parameters)
        e4b_lmo = fit(e4b_model, parsed)
        assert e4b_def.weights_bytes - e4b_lmo.weights_bytes == 617_514_496
        assert e4b_def.graph_bytes - e4b_lmo.graph_bytes == 4 * 750 * 2560 * 2
        assert e4b_def.fixed_bytes - e4b_lmo.fixed_bytes == 632_874_496

    # On TP2, replicated per-rank audio weights and arena are NOT divided by world_size.
    plan_tp2 = fit(model, model.recipe.parameters, gpus=(gpu, gpu))
    plan_tp2_lmo = fit(model, parsed, gpus=(gpu, gpu))
    assert plan_tp2.weights_bytes - plan_tp2_lmo.weights_bytes == 614_368_768
    assert plan_tp2.graph_bytes - plan_tp2_lmo.graph_bytes == 4 * 750 * 1536 * 2

    # On a VRAM-tight GPU where E2B only fits without audio, capacity_relief_options suggests --language-model-only.
    c1_default = replace(model.recipe.parameters, max_concurrency=1, speculation=None)
    c1_lmo = replace(parsed, max_concurrency=1, speculation=None)
    plan_c1_def = fit(model, c1_default)
    plan_c1_lmo = fit(model, c1_lmo)
    tight_free = (
        plan_c1_lmo.fixed_bytes
        + plan_c1_lmo.minimum_pages * plan_c1_lmo.costs.page_bytes
        + plan_c1_lmo.headroom_bytes
        + (64 << 20)
    )
    assert tight_free < (
        plan_c1_def.fixed_bytes
        + plan_c1_def.minimum_pages * plan_c1_def.costs.page_bytes
        + plan_c1_def.headroom_bytes
    )
    tight_gpu = planning.Gpu(0, "Tight GPU", "GPU-0", tight_free, tight_free, (12, 0))
    with pytest.raises(planning.CapacityError) as exc_info:
        planning.plan(
            model.recipe,
            model.checkpoint,
            (tight_gpu,),
            selected=(0,),
            parameters=c1_default,
            reserve_bytes=0,
        )
    assert "--language-model-only" in str(exc_info.value)

    # Non-audio checkpoints omit language_model_only from PreparationManifest and reject programmatic use.
    for non_audio_alias in (
        "gemma-4-12b",
        "gemma-4-12b-nvfp4",
        "gemma-4-26b-a4b",
        "gemma-4-26b-a4b-nvfp4",
        "gemma-4-31b",
        "gemma-4-31b-nvfp4",
    ):
        na_model = resolve(non_audio_alias)
        na_default_ctx = ParameterContext(
            recipe=na_model.recipe, checkpoint=na_model.checkpoint, root=na_model.recipe.parameters
        )
        manifest_names = {entry[0] for entry in na_model.recipe.parameters.manifest_parameters(na_default_ctx)}
        assert "language_model_only" not in manifest_names
        na_ctx = ParameterContext(recipe=na_model.recipe, checkpoint=na_model.checkpoint, root=parsed)
        with pytest.raises(UsageError, match="no separable audio encoder"):
            parsed.validate(na_ctx)

    # --kv-cache-dtype bf16 composes with audio budgeting (both with and without --language-model-only).
    bf16_args = parse_args(["export", "gemma-4-e2b", "--kv-cache-dtype", "bf16"], recipes=all_recipes)
    bf16_params = resolve_parameters(model, bf16_args)
    plan_bf16 = fit(model, bf16_params)
    plan_bf16_lmo = fit(model, replace(bf16_params, language_model_only=True))
    assert plan_bf16.costs.page_bytes == 786_432
    assert plan_bf16.costs.state_row_bytes == 7_081_216
    assert plan_bf16.weights_bytes - plan_bf16_lmo.weights_bytes == 614_368_768
    assert plan_bf16.graph_bytes - plan_bf16_lmo.graph_bytes == 4 * 750 * 1536 * 2

    # inspect_replacement derives audio bytes strictly from config.json (never alias/repository substrings)
    # and stays torch-free.
    import subprocess
    import sys

    unreg_31b = tmp_path / "unreg_31b"
    unreg_31b.mkdir()
    (unreg_31b / "config.json").write_text(json.dumps(_e4b_raw()))
    # Replacement cloned from gemma-4-e2b (first Gemma4ForConditionalGeneration entry) gets 0 audio bytes when config has no audio_config.
    inspected_31b = inspect_replacement(unreg_31b, model.checkpoint)
    assert isinstance(inspected_31b, Gemma4Checkpoint)
    assert inspected_31b.audio_weight_bytes == 0
    assert inspected_31b.audio_slot_bytes == 0

    # Both Gemma 4 12B variants declare audio_config.model_type == "gemma4_unified_audio";
    # ModelConfig.from_dict, inspect_replacement, and planning must ignore it cleanly for text export.
    from tests.recipes.test_gemma4 import _gemma4_12b_raw

    raw_12b = _gemma4_12b_raw()
    assert raw_12b["audio_config"]["model_type"] == "gemma4_unified_audio"
    cfg_12b = ModelConfig.from_dict(raw_12b)
    assert cfg_12b.audio is None
    unreg_12b = tmp_path / "unreg_12b"
    unreg_12b.mkdir()
    (unreg_12b / "config.json").write_text(json.dumps(raw_12b))
    for alias_12b in ("gemma-4-12b", "gemma-4-12b-nvfp4"):
        m12 = resolve(alias_12b)
        assert inspect_replacement(unreg_12b, m12.checkpoint) is None
    inspected_12b_from_e2b = inspect_replacement(unreg_12b, model.checkpoint)
    assert isinstance(inspected_12b_from_e2b, Gemma4Checkpoint)
    assert inspected_12b_from_e2b.audio_weight_bytes == 0
    assert inspected_12b_from_e2b.audio_slot_bytes == 0

    # All 9 pinned Gemma 4 checkpoints plan cleanly on a 96 GiB SM120 GPU.
    big_gpu = planning.Gpu(0, "Test 96G GPU", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    assert len(RECIPE.checkpoints) == 9
    for cp in RECIPE.checkpoints:
        plan_cp = planning.fit(RECIPE, cp, (big_gpu,), parameters=RECIPE.parameters, reserve_bytes=0)
        assert plan_cp.pages > 0

    unreg_e4b = tmp_path / "unreg_e4b"
    unreg_e4b.mkdir()
    (unreg_e4b / "config.json").write_text(json.dumps(_with_audio(_e4b_raw())))
    inspected_e4b = inspect_replacement(unreg_e4b, model.checkpoint)
    assert isinstance(inspected_e4b, Gemma4Checkpoint)
    assert inspected_e4b.audio_weight_bytes == 617_514_496
    assert inspected_e4b.audio_slot_bytes == 750 * 2560 * 2
    torch_check = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from pathlib import Path; "
                "from hyperflare_recipes.recipes.gemma4.recipe import RECIPE, inspect_replacement; "
                f"r = inspect_replacement(Path({str(unreg_e4b)!r}), RECIPE.checkpoints[0]); "
                "assert r.audio_weight_bytes == 617_514_496; "
                "assert 'torch' not in sys.modules, 'inspect_replacement must stay torch-free'"
            ),
        ],
        capture_output=True,
        text=True,
    )
    assert torch_check.returncode == 0, torch_check.stderr

    seen_cfgs = []
    monkeypatch.setattr(
        bootstrap,
        "prepare",
        lambda snapshot, config, **kw: seen_cfgs.append(config) or "ok",
    )
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **kw: str(tmp_path / "draft"))
    assert model.recipe.prepare(tmp_path, plan_lmo, compile_forwards=True, kernel_cache=None, progress=None) == "ok"
    assert len(seen_cfgs) == 1
    assert seen_cfgs[0].language_model_only is True

    # Verify prepare_rank forwards language_model_only to ModelWeights.load.
    class _StopAfterLoad(RuntimeError):
        pass

    seen_lmo = []

    def fake_load(*a, language_model_only=False, **kw):
        seen_lmo.append(language_model_only)
        raise _StopAfterLoad()

    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(bootstrap, "inspect_indexed_checkpoint", lambda _p: SimpleNamespace(shards=(), shard_paths=()))
    monkeypatch.setattr(bootstrap.ModelWeights, "load", staticmethod(fake_load))

    for flag in (False, True):
        cfg = bootstrap.PreparationConfig(
            parameters=bootstrap.replace(model.recipe.parameters, language_model_only=flag, speculation=None),
            devices=(0,),
        )
        with pytest.raises(_StopAfterLoad):
            bootstrap.prepare_rank(tmp_path, cfg, rank=0, group=None)
        assert seen_lmo[-1] is flag


def _build_hf_audio_reference(config: AudioConfig, state_dict: dict[str, torch.Tensor]):
    from transformers.models.gemma4.configuration_gemma4 import Gemma4AudioConfig, Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioModel, Gemma4MultimodalEmbedder

    hf_audio_cfg = Gemma4AudioConfig(
        hidden_size=config.hidden_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        subsampling_conv_channels=list(config.subsampling_conv_channels),
        conv_kernel_size=config.conv_kernel_size,
        residual_weight=config.residual_weight,
        attention_chunk_size=config.attention_chunk_size,
        attention_context_left=config.attention_context_left,
        attention_context_right=0,
        attention_logit_cap=config.attention_logit_cap,
        attention_invalid_logits_value=config.attention_invalid_logits_value,
        use_clipped_linears=config.use_clipped_linears,
        rms_norm_eps=config.rms_norm_eps,
        gradient_clipping=config.gradient_clipping,
        output_proj_dims=config.output_proj_dims,
    )
    hf_text_cfg = Gemma4TextConfig(hidden_size=config.text_hidden_size, rms_norm_eps=config.rms_norm_eps)
    audio_model = Gemma4AudioModel(hf_audio_cfg).eval().requires_grad_(False)
    embedder = Gemma4MultimodalEmbedder(hf_audio_cfg, hf_text_cfg).eval().requires_grad_(False)

    audio_sd = {
        k.removeprefix("model.audio_tower."): v
        for k, v in state_dict.items()
        if k.startswith("model.audio_tower.")
    }
    embed_sd = {
        k.removeprefix("model.embed_audio."): v
        for k, v in state_dict.items()
        if k.startswith("model.embed_audio.")
    }
    audio_model.load_state_dict(audio_sd, strict=True)
    embedder.load_state_dict(embed_sd, strict=True)
    return audio_model, embedder


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_audio_encoder_matches_huggingface_reference_synthetic(dtype: torch.dtype):
    # HF Gemma4AudioSubSampleConvProjection sizes input_proj from (subsampling_conv_channels[0] // 4) * c1.
    config = _tiny_audio_config(text_hidden_size=48, use_clipped_linears=True, conv_channels=(32, 4))
    sd = _synthetic_state_dict(config, seed=53, dtype=dtype)
    hf_audio, hf_embed = _build_hf_audio_reference(config, sd)
    hf_audio = hf_audio.to(dtype=dtype)
    hf_embed = hf_embed.to(dtype=dtype)

    weights = _weights_from_state_dict(sd, config)
    encoder = Gemma4AudioEncoder(weights, frame_capacity=64)

    valid_frames = 37
    gen = torch.Generator().manual_seed(77)
    valid_mel = torch.randn((1, valid_frames, config.input_mel_bins), generator=gen).to(dtype)
    padded_mel = torch.zeros((1, 64, config.input_mel_bins), dtype=dtype)
    padded_mel[0, :valid_frames].copy_(valid_mel[0])
    # HF Gemma4AudioModel attention_mask marks valid frames as True.
    hf_mask = torch.ones((1, valid_frames), dtype=torch.bool)
    with torch.no_grad():
        hf_soft = hf_audio(valid_mel, hf_mask).last_hidden_state
        hf_out = hf_embed(inputs_embeds=hf_soft)
        our_out = encoder(padded_mel, frame_count=torch.tensor([valid_frames], dtype=torch.int32))

    expected_tokens = config.output_tokens_for_frames(valid_frames)
    atol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(our_out[0, :expected_tokens], hf_out[0, :expected_tokens], atol=atol, rtol=atol)


def test_audio_encoder_matches_huggingface_reference_e2b_checkpoint():
    from hyperflare_recipes.recipes import resolve

    hub = Path(os.environ.get("HF_HUB_CACHE") or (Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))
    snap = resolve("gemma-4-e2b").snapshot(hub)
    if snap is None or not (snap / "config.json").is_file():
        pytest.skip("Gemma 4 E2B checkpoint is not cached")
    model_cfg = ModelConfig.load(snap)
    assert model_cfg.audio is not None
    sd = _read_audio_state_dict(snap, model_cfg.audio)
    weights = _weights_from_state_dict(sd, model_cfg.audio)

    valid_frames = 85
    gen = torch.Generator().manual_seed(99)
    valid_mel_f32 = torch.randn((1, valid_frames, model_cfg.audio.input_mel_bins), generator=gen)
    hf_mask = torch.ones((1, valid_frames), dtype=torch.bool)
    expected_tokens = model_cfg.audio.output_tokens_for_frames(valid_frames)

    # 1. FP32 exact-length parity against Hugging Face within operator tolerance across CPU ISAs.
    sd_f32 = {k: v.float() for k, v in sd.items()}
    hf_audio_f32, hf_embed_f32 = _build_hf_audio_reference(model_cfg.audio, sd_f32)
    eager_f32 = Gemma4AudioEncoder(_weights_from_state_dict(sd_f32, model_cfg.audio), frame_capacity=valid_frames)
    with torch.no_grad():
        hf_out_f32 = hf_embed_f32(inputs_embeds=hf_audio_f32(valid_mel_f32, hf_mask).last_hidden_state)
        our_out_f32 = eager_f32(valid_mel_f32)
    torch.testing.assert_close(
        our_out_f32[0, :expected_tokens],
        hf_out_f32[0, :expected_tokens],
        atol=1e-5,
        rtol=1e-5,
    )

    # 2. Native BF16 static bucket matches HF closely and is bit-exact invariant to extreme / NaN / +Inf tail noise.
    hf_audio, hf_embed = _build_hf_audio_reference(model_cfg.audio, sd)
    hf_audio = hf_audio.to(dtype=torch.bfloat16)
    hf_embed = hf_embed.to(dtype=torch.bfloat16)
    encoder = Gemma4AudioEncoder(weights, frame_capacity=256)
    valid_mel = valid_mel_f32.to(torch.bfloat16)
    padded_mel = torch.zeros((1, 256, model_cfg.audio.input_mel_bins), dtype=torch.bfloat16)
    padded_mel[0, :valid_frames].copy_(valid_mel[0])
    fc = torch.tensor([valid_frames], dtype=torch.int32)
    with torch.no_grad():
        hf_out = hf_embed(inputs_embeds=hf_audio(valid_mel, hf_mask).last_hidden_state)
        our_out = encoder(padded_mel, frame_count=fc)
        padded_mel[0, valid_frames:] = 1000.0
        padded_mel[0, valid_frames::2] = -1000.0
        our_noisy = encoder(padded_mel, frame_count=fc)
        padded_mel[0, valid_frames::2] = float("nan")
        padded_mel[0, valid_frames + 1 :: 2] = float("inf")
        our_nan_inf = encoder(padded_mel, frame_count=fc)
    assert torch.equal(our_out, our_noisy)
    assert torch.equal(our_out, our_nan_inf)
    diff = (our_out[0, :expected_tokens].float() - hf_out[0, :expected_tokens].float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        our_out[0, :expected_tokens].float().flatten(),
        hf_out[0, :expected_tokens].float().flatten(),
        dim=0,
    ).item()
    assert diff.max().item() < 0.25
    assert diff.mean().item() < 0.02
    assert cos > 0.9999


@CUDA
@torch.no_grad()
def test_audio_encoder_compiled_cuda_graph_matches_eager():
    from types import SimpleNamespace

    from ignition.components.completion import CompletionOutputs
    from ignition.preparation.compilation import compile_forward
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.gemma4.decoder import PreparedDecoder

    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("assign a CUDA device explicitly")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    hidden_dim = 48
    config = _tiny_audio_config(text_hidden_size=hidden_dim, use_clipped_linears=True, conv_channels=(32, 4))
    sd = {k: v.to(device=device) for k, v in _synthetic_state_dict(config, seed=67, dtype=torch.bfloat16).items()}
    weights = _weights_from_state_dict(sd, config)
    bucket_frames = 64
    encoder = Gemma4AudioEncoder(weights, frame_capacity=bucket_frames)

    inputs, requests, prefill, state = _make_audio_state(32, 32, hidden_dim, device=device)
    audio_inputs = AudioGraphInputs.allocate(bucket_frames, device, mel_bins=config.input_mel_bins)
    completion = CompletionOutputs.allocate((2, 2, 17), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    gen = PreparedAudioGeneration(encoder, audio_inputs, state, completion, frame, sequence)

    clip0_frames = 37
    clip0_tokens = config.output_tokens_for_frames(clip0_frames)
    clip1_frames = 16
    clip1_tokens = config.output_tokens_for_frames(clip1_frames)

    g_cpu = torch.Generator(device="cpu").manual_seed(89)
    mel0_f32 = torch.zeros((bucket_frames, config.input_mel_bins), dtype=torch.float32)
    mel0_f32[:clip0_frames].copy_(torch.randn((clip0_frames, config.input_mel_bins), generator=g_cpu))
    mel0_f32[clip0_frames::2] = float("nan")
    mel0_f32[clip0_frames + 1 :: 2] = float("inf")
    mel0_cuda = mel0_f32.to(device=device)

    mel1_f32 = torch.zeros((bucket_frames, config.input_mel_bins), dtype=torch.float32)
    mel1_f32[:clip1_frames].copy_(torch.randn((clip1_frames, config.input_mel_bins), generator=g_cpu))
    mel1_cuda = mel1_f32.to(device=device)

    eager_clip0 = encoder(
        torch.where(
            (torch.arange(bucket_frames, device=device) < clip0_frames)[:, None],
            mel0_cuda,
            0.0,
        ).to(torch.bfloat16).unsqueeze(0),
        frame_count=torch.tensor([clip0_frames], dtype=torch.int32, device=device),
    )[0].clone()
    eager_clip1 = encoder(
        mel1_cuda.to(torch.bfloat16).unsqueeze(0),
        frame_count=torch.tensor([clip1_frames], dtype=torch.int32, device=device),
    )[0].clone()

    def load_inputs(*, generation: int, frames: int, features: int, offset: int, mel: torch.Tensor, seq: int):
        requests.generation[0] = generation
        requests.status[0] = 1
        requests.error_code[0] = 0
        prefill.audio_feature_slot.fill_(0)
        audio_inputs.audio_slot.fill_(0)
        audio_inputs.audio_generation.fill_(generation)
        audio_inputs.audio_num_frames.fill_(frames)
        audio_inputs.audio_num_features.fill_(features)
        audio_inputs.audio_feature_offset.fill_(offset)
        audio_inputs.audio_mel_features.copy_(mel)
        frame.fill_(0)
        sequence.fill_(seq)

    # Compile and capture unmocked PreparedAudioGeneration (encoder + Triton PreparedFeaturePublication).
    compiled = compile_forward(gen)
    load_inputs(generation=1, frames=clip0_frames, features=clip0_tokens, offset=0, mel=mel0_cuda, seq=1)
    compiled()
    torch.cuda.synchronize(device)

    state.generation.zero_()
    state.count.zero_()
    state.arena.fill_(float("nan"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    torch.cuda.synchronize(device)

    # 1. Replay Clip 0 on fresh generation 7 (offset 0, NaN/+Inf padded tail).
    state.generation.zero_()
    state.count.zero_()
    state.arena.fill_(float("nan"))
    load_inputs(generation=7, frames=clip0_frames, features=clip0_tokens, offset=0, mel=mel0_cuda, seq=10)
    graph.replay()
    torch.cuda.synchronize(device)
    assert int(state.generation[0].item()) == 7
    assert int(state.count[0].item()) == clip0_tokens
    assert int(completion.records[0, 0, 5].item()) == 1
    assert int(completion.records[0, 0, 6].item()) == 0
    assert torch.isfinite(state.arena[0, :clip0_tokens]).all()
    torch.testing.assert_close(state.arena[0, :clip0_tokens], eager_clip0[:clip0_tokens], atol=2e-2, rtol=2e-2)
    clip0_saved = state.arena[0, :clip0_tokens].clone()

    # 2. Replay Clip 1 on same generation 7 (offset == clip0_tokens).
    load_inputs(generation=7, frames=clip1_frames, features=clip1_tokens, offset=clip0_tokens, mel=mel1_cuda, seq=11)
    graph.replay()
    torch.cuda.synchronize(device)
    total_tokens = clip0_tokens + clip1_tokens
    assert int(state.generation[0].item()) == 7
    assert int(state.count[0].item()) == total_tokens
    assert int(completion.records[0, 0, 5].item()) == 1
    assert int(completion.records[0, 0, 6].item()) == 0
    assert torch.equal(state.arena[0, :clip0_tokens], clip0_saved)
    torch.testing.assert_close(
        state.arena[0, clip0_tokens:total_tokens], eager_clip1[:clip1_tokens], atol=2e-2, rtol=2e-2
    )
    arena_saved = state.arena[0, :total_tokens].clone()

    # 3. Validate prefill and inject features from both Clip 0 and Clip 1 into PreparedDecoder on CUDA.
    inputs.row_slot_ids[0] = 0
    inputs.row_generations[0] = 7
    prefill.audio_feature_slot.fill_(0)
    prefill.audio_token_indices.fill_(-1)
    prefill.audio_token_indices[1] = 0
    prefill.audio_token_indices[2] = clip0_tokens
    prefill.audio_token_indices[3] = total_tokens - 1
    live_tokens = torch.zeros(32, dtype=torch.int64, device=device)
    live_tokens[0] = _BOA_TOKEN_ID
    live_tokens[1:4] = AUDIO_TOKEN_ID
    live_tokens[4] = _EOA_TOKEN_ID
    assert bool(state.validate_prefill(live_tokens, torch.tensor([5], dtype=torch.int32, device=device)))

    seen_hidden = []
    seen_ple_ids = []
    decoder = PreparedDecoder.__new__(PreparedDecoder)
    decoder.mode = "prefill"
    decoder.audio_state = state
    decoder.config = SimpleNamespace(text={"pad_token_id": 0}, ple_vocabulary=262144, num_layers=1, ple_dim=2)
    decoder.sliding_inv_freq = decoder.full_inv_freq = torch.ones(1, device=device)
    decoder.embedding = lambda *, token_ids, num_rows: torch.ones((token_ids.numel(), hidden_dim), dtype=torch.bfloat16, device=device)
    decoder.embed_scale = torch.tensor(1.0, dtype=torch.bfloat16, device=device)
    decoder.ple_embedding = lambda *, token_ids, num_rows: (
        seen_ple_ids.append(token_ids.clone()) or torch.zeros((token_ids.numel(), 2), dtype=torch.bfloat16, device=device)
    )
    decoder.ple_model_proj = lambda h: (
        seen_hidden.append(h.clone()) or torch.zeros((h.shape[0], 2), dtype=torch.bfloat16, device=device)
    )
    decoder.ple_embed_scale = torch.tensor(1.0, dtype=torch.bfloat16, device=device)
    decoder.ple_input_scale = torch.tensor(1.0, dtype=torch.bfloat16, device=device)
    decoder.ple_combine_scale = torch.tensor(1.0, dtype=torch.bfloat16, device=device)
    decoder.weights = SimpleNamespace(
        norm=torch.ones(hidden_dim, dtype=torch.bfloat16, device=device),
        ple=SimpleNamespace(norm=torch.ones(2, dtype=torch.bfloat16, device=device)),
    )
    decoder.layers = []
    decoder.eps = 1e-6
    decoder.softcap = None
    decoder.scoring = None
    decoder.sample = True
    decoder.head = lambda source: source.clone()

    m = Metadata.pack(
        torch.tensor([0], device=device),
        torch.tensor([5], dtype=torch.int32, device=device),
        torch.tensor([0], device=device),
        torch.zeros((1, 1), dtype=torch.int32, device=device),
        live_tokens[:5].unsqueeze(0),
        torch.tensor([1], dtype=torch.int32, device=device),
        token_capacity=32,
        sample_count=1,
    )
    decoder(m)
    assert seen_ple_ids[0][:5].tolist() == [_BOA_TOKEN_ID, 0, 0, 0, _EOA_TOKEN_ID]
    assert torch.equal(seen_hidden[0][1], arena_saved[0])
    assert torch.equal(seen_hidden[0][2], arena_saved[clip0_tokens])
    assert torch.equal(seen_hidden[0][3], arena_saved[total_tokens - 1])

    # 4. Replay an invalid input (non-finite live Mel frame): arena/count stay intact and completion latches error 129.
    bad_mel = mel1_cuda.clone()
    bad_mel[2, 0] = float("inf")
    load_inputs(generation=7, frames=clip1_frames, features=clip1_tokens, offset=total_tokens, mel=bad_mel, seq=12)
    graph.replay()
    torch.cuda.synchronize(device)
    assert int(state.count[0].item()) == total_tokens
    assert torch.equal(state.arena[0, :total_tokens], arena_saved)
    assert int(requests.status[0].item()) == 3
    assert int(requests.error_code[0].item()) == 129
    assert int(completion.records[0, 0, 5].item()) == 3
    assert int(completion.records[0, 0, 6].item()) == 129
