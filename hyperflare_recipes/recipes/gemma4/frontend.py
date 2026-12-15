# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fetch and annotate the canonical Google frontend and extract Gemma 4 audio settings."""

import json
from pathlib import Path

from ignition.preparation.frontend import audio_settings, downloaded_template_asset

from .config import AUDIO_MAX_TOKENS, AudioConfig


def chat_template_asset(hidden_size: int, *, cache_dir=None):
    """Use Google's canonical template for the model size across quantization publishers."""
    if hidden_size in (1536, 2560):
        filename = "chat_template.google-e2b-e4b.patch.json"
    elif hidden_size in (2816, 3840, 5376):
        filename = "chat_template.google.patch.json"
    else:
        raise ValueError(f"unsupported Gemma 4 chat template hidden size: {hidden_size}")
    path = Path(__file__).with_name("assets").joinpath(filename).resolve()
    return downloaded_template_asset(path, cache_dir=cache_dir)


def audio_frontend_settings(snapshot: str | Path, audio_config: AudioConfig) -> dict:
    """Validate and extract Gemma 4 ``FrontendSettings.audio`` from ``processor_config.json``."""
    processor_path = Path(snapshot) / "processor_config.json"
    if not processor_path.is_file():
        raise ValueError(f"Gemma 4 audio preparation requires {processor_path.name}")
    processor = json.loads(processor_path.read_text(encoding="utf-8"))
    if not isinstance(processor, dict):
        raise ValueError("Gemma 4 processor_config.json must be a JSON object")
    fe = processor.get("feature_extractor")
    if not isinstance(fe, dict):
        raise ValueError("Gemma 4 processor_config.json requires a feature_extractor object")
    fe_type = fe.get("feature_extractor_type")
    if fe_type != "Gemma4AudioFeatureExtractor":
        raise ValueError(f"unsupported Gemma 4 audio feature_extractor_type: {fe_type!r}")
    for key, expected in (("preemphasis", 0.0), ("dither", 0.0), ("input_scale_factor", 1.0)):
        value = fe.get(key, expected)
        if type(value) not in (int, float) or float(value) != expected:
            raise ValueError(f"Gemma 4 audio frontend requires {key} == {expected}, got {value!r}")
    if fe.get("per_bin_mean") is not None or fe.get("per_bin_stddev") is not None:
        raise ValueError("Gemma 4 audio frontend requires per_bin_mean and per_bin_stddev to be null")
    n_mels = fe.get("feature_size")
    if type(n_mels) is not int or n_mels != audio_config.input_mel_bins:
        raise ValueError(
            f"Gemma 4 audio feature_size {n_mels!r} differs from configured mel bins {audio_config.input_mel_bins}"
        )
    max_audio_tokens = processor.get("audio_seq_length", AUDIO_MAX_TOKENS)
    if type(max_audio_tokens) is not int or not 1 <= max_audio_tokens <= AUDIO_MAX_TOKENS:
        raise ValueError(
            f"Gemma 4 audio_seq_length {max_audio_tokens!r} must be an integer in 1..={AUDIO_MAX_TOKENS}"
        )
    payload = {
        "sample_rate_hz": fe.get("sampling_rate"),
        "frame_length": fe.get("frame_length"),
        "hop_length": fe.get("hop_length"),
        "fft_length": fe.get("fft_length"),
        "n_mels": n_mels,
        "min_frequency": fe.get("min_frequency"),
        "max_frequency": fe.get("max_frequency"),
        "mel_floor": fe.get("mel_floor"),
        "max_audio_tokens": max_audio_tokens,
    }
    return audio_settings("gemma4", payload)
