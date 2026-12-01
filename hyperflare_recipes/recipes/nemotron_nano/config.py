# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-Nano flat configuration and layer geometry."""

from __future__ import annotations

import json
from dataclasses import dataclass


PAGE_TOKENS = 128


@dataclass(frozen=True)
class ModelConfig:
    raw: dict

    @classmethod
    def load(cls, snapshot) -> "ModelConfig":
        return cls(json.loads((snapshot / "config.json").read_text()))

    @classmethod
    def from_dict(cls, raw: dict) -> "ModelConfig":
        if raw.get("model_type") != "nemotron_h":
            raise ValueError(f"nemotron_nano requires model_type=nemotron_h, got {raw.get('model_type')!r}")
        if raw.get("architectures") != ["NemotronHForCausalLM"]:
            raise ValueError(f"nemotron_nano requires NemotronHForCausalLM, got {raw.get('architectures')!r}")

        for key in ("mamba_hidden_act", "mlp_hidden_act", "use_bias", "mlp_bias",
                     "attention_bias", "use_conv_bias", "conv_kernel", "residual_in_fp32",
                     "tie_word_embeddings", "sliding_window", "use_mamba_kernels"):
            expected = {"mamba_hidden_act": "silu", "mlp_hidden_act": "relu2", "use_bias": False,
                        "mlp_bias": False, "attention_bias": False, "use_conv_bias": True,
                        "conv_kernel": 4, "residual_in_fp32": False, "tie_word_embeddings": False,
                        "sliding_window": None, "use_mamba_kernels": True}[key]
            if raw.get(key) != expected:
                raise ValueError(f"unsupported nemotron_nano {key}: {raw.get(key)!r}")

        for key in ("hidden_size", "vocab_size", "mamba_num_heads", "mamba_head_dim",
                     "ssm_state_size", "mamba_num_groups", "num_attention_heads",
                     "num_key_value_heads", "head_dim", "intermediate_size",
                     "max_position_embeddings", "num_hidden_layers"):
            if not isinstance(raw.get(key), int) or raw[key] <= 0:
                raise ValueError(f"nemotron_nano requires positive {key}")

        if (raw["mamba_head_dim"] not in (64, 80, 128)
                or raw["ssm_state_size"] not in (64, 128)
                or raw["mamba_num_heads"] % raw["mamba_num_groups"]
                or raw["num_attention_heads"] % raw["num_key_value_heads"]):
            raise ValueError("unsupported nemotron_nano attention or state geometry")

        pattern = raw.get("hybrid_override_pattern")
        if not pattern:
            raise ValueError("nemotron_nano requires hybrid_override_pattern")
        layers = tuple(pattern)
        if set(layers) - {"M", "*", "-"}:
            raise ValueError(f"unsupported layer type in pattern: {set(layers) - {'M', '*', '-'}}")
        if len(layers) != raw["num_hidden_layers"]:
            raise ValueError(f"hybrid_override_pattern length {len(layers)} != num_hidden_layers {raw['num_hidden_layers']}")
        return cls(raw)

    @property
    def hidden(self) -> int:
        return self.raw["hidden_size"]

    @property
    def vocabulary(self) -> int:
        return self.raw["vocab_size"]

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(self.raw["hybrid_override_pattern"])

    @property
    def mamba_head_dim(self) -> int:
        return self.raw["mamba_head_dim"]

    @property
    def padded_mamba_head_dim(self) -> int:
        """The b12x mamba_ssd kernel requires head_dim in (64, 128). Nano's native
        dim is 80, which is zero-padded to 128 (mathematically exact: the padded
        channels stay zero through the Mamba-2 recurrence because B/C padded
        channels are 0, so update=0 and decay*0=0)."""
        dim = self.raw["mamba_head_dim"]
        return dim if dim in (64, 128) else 128

    @property
    def mamba_width(self) -> int:
        return self.raw["mamba_num_heads"] * self.raw["mamba_head_dim"]

    @property
    def convolution_width(self) -> int:
        raw = self.raw
        return raw["mamba_num_heads"] * raw["mamba_head_dim"] + 2 * raw["mamba_num_groups"] * raw["ssm_state_size"]

    @property
    def text(self) -> dict:
        raw = dict(self.raw)
        raw["n_groups"] = raw["mamba_num_groups"]
        return raw

    def validate_shard(self, shard) -> None:
        if shard.world_size != 1:
            raise ValueError("nemotron_nano preparation requires one GPU")
