# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Structural checkpoint configuration for the Gemma 4 model family."""

from dataclasses import dataclass
import fnmatch
import json
import math
from pathlib import Path
import re

from ignition.preparation.quantization import quantized_layers

ARCHITECTURES = (
    "Gemma4ForConditionalGeneration",
    "Gemma4UnifiedForConditionalGeneration",
)
DRAFT_ARCHITECTURES = (
    "Gemma4AssistantForCausalLM",
    "Gemma4UnifiedAssistantForCausalLM",
)
ASSISTANT_REPOSITORIES = {
    5376: ("google/gemma-4-31B-it-assistant", "627c5ec1458b9086b841a91e0512fd31fd2fbbf1"),
    2816: ("google/gemma-4-26B-A4B-it-assistant", "6e5aaaf4c42b98394530b8fda2e95cadd65c151c"),
    3840: ("google/gemma-4-12B-it-assistant", "46d4c6f13f0ac0ad827b915669b8df9b81c64c51"),
    2560: ("google/gemma-4-E4B-it-assistant", "8d0031ea8c2109e2b1e86bb9368a4539b537f80a"),
    1536: ("google/gemma-4-E2B-it-assistant", "2d874ef7d29f9a30599a1e4b3c1cbc9595f005df"),
}
DRAFT_DIRECTORY = "assistant"
PAGE_TOKENS = 128
AUDIO_MEL_BINS = 128
AUDIO_TOKEN_ID = 258881
AUDIO_MAX_TOKENS = 750
AUDIO_MAX_CLIPS = 4
AUDIO_FRAME_CAPACITIES = (256, 1000, 3000)
AUDIO_WEIGHT_PREFIX = "model.audio_tower"
EMBED_AUDIO_WEIGHT_PREFIX = "model.embed_audio"


_PER_LAYER_OVERRIDE_KEYS = frozenset({"head_dim", "num_key_value_heads"})


def _parse_layer_index(key, num_layers: int, *, kind_label: str) -> int:
    if type(key) is int:
        index = key
    elif isinstance(key, str) and key.isascii() and key.isdigit() and str(int(key)) == key:
        index = int(key)
    else:
        raise ValueError(f"{kind_label} per_layer_config key {key!r} must be a non-negative integer layer index")
    if not 0 <= index < num_layers:
        raise ValueError(f"{kind_label} per_layer_config layer index {index} is outside [0, {num_layers})")
    return index


def _normalize_per_layer_text_config(text: dict, *, kind_label: str) -> dict:
    """Fold uniform Transformers >= 5.24 ``per_layer_config`` global geometry into legacy keys."""
    if "per_layer_config" not in text or text["per_layer_config"] is None:
        return text
    raw_per_layer = text["per_layer_config"]
    if not isinstance(raw_per_layer, dict):
        raise ValueError(f"{kind_label} per_layer_config must be a mapping")
    if not raw_per_layer:
        return text

    num_layers = text.get("num_hidden_layers")
    layers = text.get("layer_types")
    if (
        type(num_layers) is not int
        or num_layers <= 0
        or not isinstance(layers, list)
        or len(layers) != num_layers
        or any(kind not in ("sliding_attention", "full_attention") for kind in layers)
    ):
        raise ValueError(f"{kind_label} layer_types must describe every layer when per_layer_config is set")

    base_head_dim = text.get("head_dim")
    base_kv_heads = text.get("num_key_value_heads")
    if type(base_head_dim) is not int or base_head_dim <= 0 or type(base_kv_heads) is not int or base_kv_heads <= 0:
        raise ValueError(f"{kind_label} requires positive integer head_dim and num_key_value_heads")

    parsed_layers: dict[int, dict] = {}
    for raw_key, entry in raw_per_layer.items():
        index = _parse_layer_index(raw_key, num_layers, kind_label=kind_label)
        if index in parsed_layers:
            raise ValueError(f"{kind_label} per_layer_config contains duplicate layer index {index}")
        if not isinstance(entry, dict):
            raise ValueError(f"{kind_label} per_layer_config[{raw_key!r}] must be a mapping")
        for key, value in entry.items():
            if key in _PER_LAYER_OVERRIDE_KEYS:
                if type(value) is not int or value <= 0:
                    raise ValueError(f"{kind_label} per_layer_config[{raw_key!r}].{key} must be a positive integer")
            elif value != text.get(key):
                raise ValueError(f"{kind_label} per_layer_config[{raw_key!r}].{key} override is unsupported")
        parsed_layers[index] = entry

    full_head_dims: set[int] = set()
    full_kv_heads: set[int] = set()
    full_kv_overridden = False
    for index, layer_kind in enumerate(layers):
        entry = parsed_layers.get(index, {})
        eff_head_dim = entry.get("head_dim", base_head_dim)
        eff_kv_heads = entry.get("num_key_value_heads", base_kv_heads)
        if layer_kind == "sliding_attention":
            if eff_head_dim != base_head_dim or eff_kv_heads != base_kv_heads:
                raise ValueError(f"{kind_label} per_layer_config cannot override sliding_attention layer {index}")
        else:
            full_head_dims.add(eff_head_dim)
            full_kv_heads.add(eff_kv_heads)
            if "num_key_value_heads" in entry:
                full_kv_overridden = True

    if len(full_head_dims) > 1 or len(full_kv_heads) > 1:
        raise ValueError(f"{kind_label} per_layer_config must assign uniform geometry across full_attention layers")

    normalized = dict(text)
    if full_head_dims:
        derived_global_head_dim = next(iter(full_head_dims))
        existing_global_head_dim = text.get("global_head_dim")
        if existing_global_head_dim is not None and existing_global_head_dim != derived_global_head_dim:
            raise ValueError(f"{kind_label} global_head_dim conflicts with per_layer_config")
        normalized["global_head_dim"] = derived_global_head_dim

    if full_kv_heads:
        derived_global_kv_heads = next(iter(full_kv_heads))
        existing_global_kv_heads = text.get("num_global_key_value_heads")
        if existing_global_kv_heads is not None:
            if existing_global_kv_heads != derived_global_kv_heads:
                raise ValueError(f"{kind_label} num_global_key_value_heads conflicts with per_layer_config")
        elif full_kv_overridden:
            k_eq_v = bool(text.get("attention_k_eq_v", False))
            if derived_global_kv_heads != base_kv_heads and not k_eq_v:
                raise ValueError(f"{kind_label} distinct global num_key_value_heads requires attention_k_eq_v=True")
            if k_eq_v:
                normalized["num_global_key_value_heads"] = derived_global_kv_heads
    return normalized


def validate_modeling_overrides(raw: dict) -> None:
    """Reject checkpoint modeling semantics that the causal Gemma 4 recipe cannot preserve."""
    overrides = raw.get("baseten_modeling_overrides")
    if overrides is None or overrides == {}:
        return
    raise ValueError(
        "Gemma 4 preparation does not support baseten_modeling_overrides; "
        "the checkpoint requires modeling behavior unavailable in the causal recipe"
    )


@dataclass(frozen=True)
class DraftConfig:
    architecture: str
    backbone_hidden_size: int
    use_ordered_embeddings: bool
    num_centroids: int
    centroid_intermediate_top_k: int
    text: dict
    sliding_donor_layer: int = 0
    full_donor_layer: int = 0

    @classmethod
    def load(cls, snapshot, target: "ModelConfig") -> "DraftConfig":
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()), target)

    @classmethod
    def from_dict(cls, raw: dict, target: "ModelConfig") -> "DraftConfig":
        architectures = raw.get("architectures")
        if not isinstance(architectures, list) or len(architectures) != 1 or architectures[0] not in DRAFT_ARCHITECTURES:
            raise ValueError(f"Gemma 4 Assistant requires one of {DRAFT_ARCHITECTURES}")
        if raw.get("model_type") not in ("gemma4_assistant", "gemma4_unified_assistant"):
            raise ValueError(f"unsupported Gemma 4 Assistant model_type: {raw.get('model_type')!r}")
        backbone_hidden = raw.get("backbone_hidden_size")
        if backbone_hidden != target.hidden:
            raise ValueError(f"Gemma 4 Assistant backbone_hidden_size {backbone_hidden!r} != {target.hidden}")
        text = raw.get("text_config")
        if not isinstance(text, dict) or text.get("model_type") not in ("gemma4_text", "gemma4_unified_text"):
            raise ValueError("Gemma 4 Assistant requires a gemma4_text text_config")
        text = _normalize_per_layer_text_config(text, kind_label="Gemma 4 Assistant")
        if text.get("vocab_size") != target.vocabulary:
            raise ValueError("Gemma 4 Assistant vocab_size must match target vocabulary")
        if text.get("head_dim") != target.text["head_dim"] or text.get("global_head_dim") != target.text["global_head_dim"]:
            raise ValueError("Gemma 4 Assistant head dimensions must match target")
        if text.get("sliding_window") != target.sliding_window:
            raise ValueError("Gemma 4 Assistant sliding_window must match target")
        if text.get("num_key_value_heads") != target.text["num_key_value_heads"]:
            raise ValueError("Gemma 4 Assistant num_key_value_heads must match target")
        if text.get("num_global_key_value_heads") != target.text.get("num_global_key_value_heads"):
            raise ValueError("Gemma 4 Assistant num_global_key_value_heads must match target")
        if bool(text.get("attention_k_eq_v", False)) != target.attention_k_eq_v:
            raise ValueError("Gemma 4 Assistant attention_k_eq_v must match target")
        if text.get("hidden_size_per_layer_input", 0) != 0 or bool(text.get("enable_moe_block", False)):
            raise ValueError("Gemma 4 Assistant cannot enable PLE or MoE blocks")
        layers = text.get("layer_types")
        if (
            not isinstance(layers, list)
            or len(layers) != text.get("num_hidden_layers")
            or not layers
            or any(kind not in ("sliding_attention", "full_attention") for kind in layers)
        ):
            raise ValueError("Gemma 4 Assistant layer_types must describe every layer")
        ordered = bool(raw.get("use_ordered_embeddings", False))
        centroids = int(raw.get("num_centroids", 2048))
        top_k = int(raw.get("centroid_intermediate_top_k", 32))
        if ordered and (centroids <= 0 or target.vocabulary % centroids != 0 or not 0 < top_k <= centroids):
            raise ValueError("Gemma 4 Assistant ordered embeddings require valid centroid geometry")
        return cls(
            architectures[0],
            backbone_hidden,
            ordered,
            centroids,
            top_k,
            text,
            sliding_donor_layer=target.sliding_donor_layer,
            full_donor_layer=target.full_donor_layer,
        )

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(self.text["layer_types"])

    @property
    def num_layers(self) -> int:
        return int(self.text["num_hidden_layers"])

    @property
    def hidden(self) -> int:
        return int(self.text["hidden_size"])

    @property
    def intermediate_size(self) -> int:
        return int(self.text["intermediate_size"])

    @property
    def vocabulary(self) -> int:
        return int(self.text["vocab_size"])

    @property
    def cluster_size(self) -> int:
        return self.vocabulary // self.num_centroids

    @property
    def heads(self) -> int:
        return int(self.text["num_attention_heads"])

    @property
    def rms_norm_eps(self) -> float:
        return float(self.text["rms_norm_eps"])

    @property
    def sliding_window(self) -> int:
        return int(self.text["sliding_window"])

    @property
    def final_logit_softcapping(self) -> float | None:
        value = self.text.get("final_logit_softcapping")
        return None if value is None else float(value)

    @property
    def enable_moe(self) -> bool:
        return False

    @property
    def ple_dim(self) -> int:
        return 0

    @property
    def attention_k_eq_v(self) -> bool:
        return bool(self.text.get("attention_k_eq_v", False))

    def is_sliding(self, layer: int) -> bool:
        return self.layers[layer] == "sliding_attention"

    def is_kv_shared(self, layer: int) -> bool:
        return True

    def kv_source_layer(self, layer: int) -> int:
        return self.sliding_donor_layer if self.is_sliding(layer) else self.full_donor_layer

    def layer_head_dim(self, layer: int) -> int:
        return self.text["head_dim"] if self.is_sliding(layer) else self.text["global_head_dim"]

    def layer_kv_heads(self, layer: int) -> int:
        if not self.is_sliding(layer) and self.attention_k_eq_v:
            override = self.text.get("num_global_key_value_heads")
            if override is not None:
                return override
        return self.text["num_key_value_heads"]

    def local_heads(self, shard) -> int:
        return self.heads // shard.world_size

    def local_kv_heads(self, layer: int, shard) -> int:
        first, last = shard.replicated_partition(self.layer_kv_heads(layer))
        return last - first

    def q_range(self, layer: int, shard) -> tuple[int, int]:
        dim = self.layer_head_dim(layer)
        return shard.partition(self.heads * dim, alignment=dim)

    def layer_intermediate_size(self, layer: int) -> int:
        return self.intermediate_size

    def intermediate_range(self, layer: int, shard) -> tuple[int, int]:
        return shard.partition(self.intermediate_size, alignment=16)

    def rotary_inverse(self, layer_type: str, device):
        import torch

        dim = self.text["head_dim"] if layer_type == "sliding_attention" else self.text["global_head_dim"]
        spec = self.text["rope_parameters"][layer_type]
        theta = float(spec["rope_theta"])
        if spec["rope_type"] == "proportional":
            proportion = float(spec.get("partial_rotary_factor", 1.0))
            factor = float(spec.get("factor", 1.0))
            rope_angles = int(proportion * dim // 2)
            rotated = 1.0 / (
                theta ** (torch.arange(0, 2 * rope_angles, 2, device=device, dtype=torch.float32) / dim)
            )
            nope = torch.zeros(dim // 2 - rope_angles, device=device, dtype=torch.float32)
            return torch.cat((rotated, nope), dim=0) / factor
        return 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))


def _finite_float(value, name: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"Gemma 4 audio {name} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result) or (positive and not result > 0.0):
        qualifier = "positive finite" if positive else "finite"
        raise ValueError(f"Gemma 4 audio {name} must be {qualifier}, got {value!r}")
    return result


@dataclass(frozen=True)
class AudioConfig:
    """Structural configuration for the Gemma 4 USM Conformer audio tower and projector."""

    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    subsampling_conv_channels: tuple[int, int]
    conv_kernel_size: int
    residual_weight: float
    attention_chunk_size: int
    attention_context_left: int
    attention_logit_cap: float
    attention_invalid_logits_value: float
    use_clipped_linears: bool
    rms_norm_eps: float
    gradient_clipping: float
    output_proj_dims: int
    text_hidden_size: int
    audio_token_id: int = AUDIO_TOKEN_ID
    boa_token_id: int | None = None
    eoa_token_id: int | None = None
    input_mel_bins: int = AUDIO_MEL_BINS

    @classmethod
    def from_dict(cls, raw: dict) -> "AudioConfig":
        """Parse ``audio_config`` and audio token metadata from a checkpoint ``config.json`` dict."""
        audio = raw.get("audio_config")
        if not isinstance(audio, dict):
            raise ValueError("Gemma 4 audio preparation requires an audio_config dictionary")
        text = raw.get("text_config")
        if not isinstance(text, dict) or type(text.get("hidden_size")) is not int or text["hidden_size"] <= 0:
            raise ValueError("Gemma 4 audio_config requires a text_config with positive integer hidden_size")
        text_hidden_size = text["hidden_size"]
        vocab_size = text.get("vocab_size")
        if audio.get("model_type") != "gemma4_audio":
            raise ValueError(f"unsupported Gemma 4 audio model_type: {audio.get('model_type')!r}")
        hidden_act = audio.get("hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(f"unsupported Gemma 4 audio hidden_act: {hidden_act!r}")
        for name in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "conv_kernel_size",
            "attention_chunk_size",
            "output_proj_dims",
        ):
            value = audio.get(name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Gemma 4 audio_config requires a positive integer {name}")
        if audio["hidden_size"] % 2 != 0:
            raise ValueError("Gemma 4 audio hidden_size must be even")
        if audio["hidden_size"] % audio["num_attention_heads"] != 0:
            raise ValueError("Gemma 4 audio hidden_size must be divisible by num_attention_heads")
        input_feat_size = audio.get("input_feat_size")
        if input_feat_size is not None and (
            type(input_feat_size) is not int or input_feat_size != AUDIO_MEL_BINS
        ):
            raise ValueError(
                f"unsupported Gemma 4 audio input_feat_size: {input_feat_size!r} (expected {AUDIO_MEL_BINS})"
            )
        channels = audio.get("subsampling_conv_channels")
        if (
            not isinstance(channels, (list, tuple))
            or len(channels) != 2
            or any(type(c) is not int or c <= 0 for c in channels)
        ):
            raise ValueError("Gemma 4 audio subsampling_conv_channels must contain two positive integers")
        context_left = audio.get("attention_context_left", 13)
        context_right = audio.get("attention_context_right", 0)
        if type(context_left) is not int or context_left < 2:
            raise ValueError("Gemma 4 audio attention_context_left must be an integer >= 2")
        if type(context_right) is not int or context_right != 0:
            raise ValueError(
                f"Gemma 4 audio requires causal attention_context_right == 0, got {context_right!r}"
            )
        if audio["attention_chunk_size"] != context_left - 1:
            raise ValueError(
                "Gemma 4 audio requires attention_chunk_size == attention_context_left - 1 "
                f"(got chunk_size={audio['attention_chunk_size']}, context_left={context_left})"
            )
        logit_cap = _finite_float(audio.get("attention_logit_cap", 50.0), "attention_logit_cap", positive=True)
        rms_norm_eps = _finite_float(audio.get("rms_norm_eps", 1e-6), "rms_norm_eps", positive=True)
        gradient_clipping = _finite_float(audio.get("gradient_clipping", 1e10), "gradient_clipping", positive=True)
        residual_weight = _finite_float(audio.get("residual_weight", 0.5), "residual_weight")
        invalid_logits_value = _finite_float(
            audio.get("attention_invalid_logits_value", -1.0e9), "attention_invalid_logits_value"
        )
        audio_token_id = raw.get("audio_token_id", AUDIO_TOKEN_ID)
        boa_token_id = raw.get("boa_token_id")
        eoa_token_id = raw["eoa_token_id"] if raw.get("eoa_token_id") is not None else raw.get("eoa_token_index")
        if type(audio_token_id) is not int or audio_token_id < 0:
            raise ValueError("Gemma 4 audio_token_id must be a nonnegative integer")
        if boa_token_id is not None and (type(boa_token_id) is not int or boa_token_id < 0):
            raise ValueError("Gemma 4 boa_token_id must be a nonnegative integer when set")
        if eoa_token_id is not None and (type(eoa_token_id) is not int or eoa_token_id < 0):
            raise ValueError("Gemma 4 eoa_token_id must be a nonnegative integer when set")
        if (boa_token_id is None) != (eoa_token_id is None):
            raise ValueError("Gemma 4 boa_token_id and eoa_token_id must either both be set or both be omitted")
        token_ids = (audio_token_id,) if boa_token_id is None else (audio_token_id, boa_token_id, eoa_token_id)
        if len(set(token_ids)) != len(token_ids):
            raise ValueError("Gemma 4 audio_token_id, boa_token_id, and eoa_token_id must be pairwise distinct")
        if type(vocab_size) is int and vocab_size > 0 and any(tid >= vocab_size for tid in token_ids):
            raise ValueError("Gemma 4 audio token IDs must be strictly less than text_config.vocab_size")
        use_clipped_linears = audio.get("use_clipped_linears", True)
        if type(use_clipped_linears) is not bool:
            raise ValueError("Gemma 4 audio use_clipped_linears must be a boolean")
        return cls(
            hidden_size=audio["hidden_size"],
            num_hidden_layers=audio["num_hidden_layers"],
            num_attention_heads=audio["num_attention_heads"],
            subsampling_conv_channels=(channels[0], channels[1]),
            conv_kernel_size=audio["conv_kernel_size"],
            residual_weight=residual_weight,
            attention_chunk_size=audio["attention_chunk_size"],
            attention_context_left=context_left,
            attention_logit_cap=logit_cap,
            attention_invalid_logits_value=invalid_logits_value,
            use_clipped_linears=use_clipped_linears,
            rms_norm_eps=rms_norm_eps,
            gradient_clipping=gradient_clipping,
            output_proj_dims=audio["output_proj_dims"],
            text_hidden_size=text_hidden_size,
            audio_token_id=audio_token_id,
            boa_token_id=boa_token_id,
            eoa_token_id=eoa_token_id,
        )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def max_past_horizon(self) -> int:
        return self.attention_context_left - 1

    @property
    def context_size(self) -> int:
        return self.attention_chunk_size + self.max_past_horizon

    @property
    def subsample_proj_input_dim(self) -> int:
        return (self.input_mel_bins // 4) * self.subsampling_conv_channels[1]

    def output_tokens_for_frames(self, mel_frames: int) -> int:
        """Return the subsampled soft-token length produced by two stride-2 Conv2d layers."""
        if mel_frames <= 0:
            return 0
        return (mel_frames + 3) // 4


def has_supported_audio_config(raw: dict) -> bool:
    """Return True iff ``raw`` declares a supported Gemma 4 Conformer ``gemma4_audio`` tower."""
    audio = raw.get("audio_config")
    return isinstance(audio, dict) and audio.get("model_type") == "gemma4_audio"


def walk_audio_weights(config: AudioConfig, emit) -> dict:
    """Walk the Gemma 4 audio tower and embedder weight layout once, calling ``emit(name, shape)``."""
    h = config.hidden_size
    c0, c1 = config.subsampling_conv_channels
    k = config.conv_kernel_size
    ap = AUDIO_WEIGHT_PREFIX
    ep = EMBED_AUDIO_WEIGHT_PREFIX

    def clipped(prefix: str, out_features: int, in_features: int) -> dict:
        weight = emit(f"{prefix}.linear.weight", (out_features, in_features))
        if not config.use_clipped_linears:
            return {"weight": weight}
        return {
            "weight": weight,
            "input_min": emit(f"{prefix}.input_min", ()),
            "input_max": emit(f"{prefix}.input_max", ()),
            "output_min": emit(f"{prefix}.output_min", ()),
            "output_max": emit(f"{prefix}.output_max", ()),
        }

    def ffn(prefix: str) -> dict:
        return {
            "pre_norm": emit(f"{prefix}.pre_layer_norm.weight", (h,)),
            "ffw1": clipped(f"{prefix}.ffw_layer_1", h * 4, h),
            "ffw2": clipped(f"{prefix}.ffw_layer_2", h, h * 4),
            "post_norm": emit(f"{prefix}.post_layer_norm.weight", (h,)),
        }

    subsample = {
        "conv0_weight": emit(f"{ap}.subsample_conv_projection.layer0.conv.weight", (c0, 1, 3, 3)),
        "norm0_weight": emit(f"{ap}.subsample_conv_projection.layer0.norm.weight", (c0,)),
        "conv1_weight": emit(f"{ap}.subsample_conv_projection.layer1.conv.weight", (c1, c0, 3, 3)),
        "norm1_weight": emit(f"{ap}.subsample_conv_projection.layer1.norm.weight", (c1,)),
        "input_proj_weight": emit(
            f"{ap}.subsample_conv_projection.input_proj_linear.weight",
            (h, config.subsample_proj_input_dim),
        ),
    }

    layers = []
    for layer_idx in range(config.num_hidden_layers):
        lp = f"{ap}.layers.{layer_idx}"
        sp = f"{lp}.self_attn"
        cp = f"{lp}.lconv1d"
        layers.append(
            {
                "ffn1": ffn(f"{lp}.feed_forward1"),
                "norm_pre_attn": emit(f"{lp}.norm_pre_attn.weight", (h,)),
                "attn": {
                    "q_proj": clipped(f"{sp}.q_proj", h, h),
                    "k_proj": clipped(f"{sp}.k_proj", h, h),
                    "v_proj": clipped(f"{sp}.v_proj", h, h),
                    "post_proj": clipped(f"{sp}.post", h, h),
                    "relative_k_proj": emit(f"{sp}.relative_k_proj.weight", (h, h)),
                    "per_dim_scale": emit(f"{sp}.per_dim_scale", (config.head_dim,)),
                },
                "norm_post_attn": emit(f"{lp}.norm_post_attn.weight", (h,)),
                "lconv1d": {
                    "pre_norm": emit(f"{cp}.pre_layer_norm.weight", (h,)),
                    "linear_start": clipped(f"{cp}.linear_start", h * 2, h),
                    "depthwise_conv": emit(f"{cp}.depthwise_conv1d.weight", (h, 1, k)),
                    "conv_norm": emit(f"{cp}.conv_norm.weight", (h,)),
                    "linear_end": clipped(f"{cp}.linear_end", h, h),
                },
                "ffn2": ffn(f"{lp}.feed_forward2"),
                "norm_out": emit(f"{lp}.norm_out.weight", (h,)),
            }
        )

    return {
        "subsample": subsample,
        "layers": layers,
        "output_proj_weight": emit(f"{ap}.output_proj.weight", (config.output_proj_dims, h)),
        "output_proj_bias": emit(f"{ap}.output_proj.bias", (config.output_proj_dims,)),
        "embed_projection_weight": emit(
            f"{ep}.embedding_projection.weight",
            (config.text_hidden_size, config.output_proj_dims),
        ),
    }


def expected_audio_tensor_specs(config: AudioConfig) -> dict[str, tuple[int, ...]]:
    """Return the exact checkpoint safetensors key-to-shape map for ``config`` without importing torch."""
    specs: dict[str, tuple[int, ...]] = {}
    walk_audio_weights(config, lambda name, shape: specs.__setitem__(name, shape))
    return specs


@dataclass(frozen=True)
class ModelConfig:
    architecture: str
    text_prefix: str
    text: dict
    quantization: dict
    draft: DraftConfig | None = None
    audio: AudioConfig | None = None

    @classmethod
    def load(cls, snapshot):
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()))

    @classmethod
    def from_dict(cls, raw: dict):
        validate_modeling_overrides(raw)
        architectures = raw.get("architectures")
        if not isinstance(architectures, list) or len(architectures) != 1 or architectures[0] not in ARCHITECTURES:
            raise ValueError(f"Gemma 4 preparation requires one of {ARCHITECTURES}")
        architecture = architectures[0]
        if architecture == "Gemma4UnifiedForConditionalGeneration":
            text = raw.get("text_config")
            text_prefix = "model.language_model"
            expected_model_types = ("gemma4_unified_text",)
        else:
            text = raw.get("text_config")
            text_prefix = "model.language_model"
            expected_model_types = ("gemma4_text",)
        if not isinstance(text, dict) or text.get("model_type") not in expected_model_types:
            raise ValueError(
                f"unsupported Gemma 4 text model_type: {None if not isinstance(text, dict) else text.get('model_type')!r}"
            )
        text = _normalize_per_layer_text_config(text, kind_label="Gemma 4")
        required = {
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "head_dim": 256,
            "global_head_dim": 512,
        }
        for name, expected in required.items():
            if text.get(name) != expected:
                raise ValueError(f"unsupported Gemma 4 {name}: {text.get(name)!r}")
        for name in (
            "hidden_size",
            "intermediate_size",
            "vocab_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "sliding_window",
            "max_position_embeddings",
        ):
            if type(text.get(name)) is not int or text[name] <= 0:
                raise ValueError(f"Gemma 4 requires a positive integer {name}")
        layers = text.get("layer_types", ())
        if (
            not isinstance(layers, list)
            or len(layers) != text["num_hidden_layers"]
            or any(kind not in ("sliding_attention", "full_attention") for kind in layers)
            or layers[-1] != "full_attention"
        ):
            raise ValueError("Gemma 4 layer_types must describe every layer and end with full_attention")
        if text["num_attention_heads"] % text["num_key_value_heads"]:
            raise ValueError("Gemma 4 attention heads must be divisible by key/value heads")
        global_kv_heads = text.get("num_global_key_value_heads")
        if global_kv_heads is not None and (
            type(global_kv_heads) is not int
            or global_kv_heads <= 0
            or text["num_attention_heads"] % global_kv_heads
        ):
            raise ValueError("Gemma 4 global key/value heads must divide attention heads")
        shared_layers = text.get("num_kv_shared_layers", 0)
        if type(shared_layers) is not int or not 0 <= shared_layers < text["num_hidden_layers"]:
            raise ValueError("Gemma 4 num_kv_shared_layers must be in [0, num_hidden_layers)")
        if shared_layers > 0:
            non_shared = layers[: text["num_hidden_layers"] - shared_layers]
            for kind in set(layers[text["num_hidden_layers"] - shared_layers :]):
                if kind not in non_shared:
                    raise ValueError(f"Gemma 4 KV-shared layer type {kind!r} has no non-shared donor layer")
        ple_dim = text.get("hidden_size_per_layer_input", 0)
        if type(ple_dim) is not int or ple_dim < 0:
            raise ValueError("Gemma 4 hidden_size_per_layer_input must be a nonnegative integer")
        if ple_dim > 0:
            ple_vocab = text.get("vocab_size_per_layer_input")
            if type(ple_vocab) is not int or not 0 < ple_vocab <= text["vocab_size"]:
                raise ValueError("Gemma 4 vocab_size_per_layer_input must be in (0, vocab_size]")
        if bool(text.get("enable_moe_block", bool(text.get("num_experts")))):
            for name in ("num_experts", "top_k_experts", "moe_intermediate_size"):
                if type(text.get(name)) is not int or text[name] <= 0:
                    raise ValueError(f"Gemma 4 MoE requires a positive integer {name}")
            if text["top_k_experts"] > text["num_experts"]:
                raise ValueError("Gemma 4 top_k_experts cannot exceed num_experts")
        rope = text.get("rope_parameters")
        if not isinstance(rope, dict):
            raise ValueError("Gemma 4 requires rope_parameters for sliding_attention and full_attention")
        for kind in ("sliding_attention", "full_attention"):
            spec = rope.get(kind)
            if not isinstance(spec, dict) or spec.get("rope_type") not in ("default", "proportional"):
                raise ValueError(f"unsupported Gemma 4 RoPE configuration for {kind}: {spec!r}")
            if not 0 < float(spec.get("rope_theta", 0)):
                raise ValueError(f"Gemma 4 rope_theta for {kind} must be positive")
            proportion = float(spec.get("partial_rotary_factor", 1.0))
            if not 0 < proportion <= 1.0:
                raise ValueError(f"Gemma 4 partial_rotary_factor for {kind} must be in (0, 1]")
        if not 0 < float(text.get("rms_norm_eps", 0)):
            raise ValueError("Gemma 4 rms_norm_eps must be positive")
        softcap = text.get("final_logit_softcapping")
        if softcap is not None and not 0 < float(softcap):
            raise ValueError("Gemma 4 final_logit_softcapping must be positive when set")
        audio = AudioConfig.from_dict(raw) if has_supported_audio_config(raw) else None
        provisional = cls(architecture, text_prefix, text, {}, audio=audio)
        return cls(architecture, text_prefix, text, _parse_quantization(raw, provisional), audio=audio)

    def validate_shard(self, shard) -> None:
        if shard.world_size not in (1, 2, 4):
            raise ValueError("Gemma 4 supports tensor-parallel world_size in (1, 2, 4)")
        if self.heads % shard.world_size != 0:
            raise ValueError("Gemma 4 attention heads must be divisible by world_size")
        if self.vocabulary % (shard.world_size * 64) != 0:
            raise ValueError("Gemma 4 vocabulary must partition into 64-aligned rank shards")
        for index in range(self.num_layers):
            if self.layer_intermediate_size(index) % (shard.world_size * 16) != 0:
                raise ValueError("Gemma 4 MLP intermediate_size must divide into 16-aligned rank shards")
        if self.enable_moe and self.moe_intermediate_size % (shard.world_size * 16) != 0:
            raise ValueError("Gemma 4 MoE intermediate_size must divide into 16-aligned rank shards")
        if self.draft is not None:
            if self.draft.heads % shard.world_size != 0:
                raise ValueError("Gemma 4 Assistant attention heads must be divisible by world_size")
            if self.draft.intermediate_size % (16 * shard.world_size) != 0:
                raise ValueError("Gemma 4 Assistant MLP intermediate_size must divide into 16-aligned rank shards")

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(self.text["layer_types"])

    @property
    def num_layers(self) -> int:
        return self.text["num_hidden_layers"]

    @property
    def hidden(self) -> int:
        return self.text["hidden_size"]

    @property
    def vocabulary(self) -> int:
        return self.text["vocab_size"]

    @property
    def heads(self) -> int:
        return self.text["num_attention_heads"]

    @property
    def rms_norm_eps(self) -> float:
        return float(self.text["rms_norm_eps"])

    @property
    def sliding_window(self) -> int:
        return self.text["sliding_window"]

    @property
    def final_logit_softcapping(self) -> float | None:
        value = self.text.get("final_logit_softcapping")
        return None if value is None else float(value)

    @property
    def ple_dim(self) -> int:
        return int(self.text.get("hidden_size_per_layer_input", 0))

    @property
    def ple_vocabulary(self) -> int:
        return int(self.text.get("vocab_size_per_layer_input", self.vocabulary))

    @property
    def enable_moe(self) -> bool:
        return bool(self.text.get("enable_moe_block", bool(self.text.get("num_experts"))))

    @property
    def attention_k_eq_v(self) -> bool:
        return bool(self.text.get("attention_k_eq_v", False))

    @property
    def num_experts(self) -> int:
        return int(self.text.get("num_experts", 0))

    @property
    def top_k_experts(self) -> int:
        return int(self.text.get("top_k_experts", 0))

    @property
    def moe_intermediate_size(self) -> int:
        return int(self.text.get("moe_intermediate_size", 0))

    @property
    def first_kv_shared_layer(self) -> int:
        return self.num_layers - int(self.text.get("num_kv_shared_layers", 0))

    @property
    def sliding_donor_layer(self) -> int:
        non_shared = self.layers[: self.first_kv_shared_layer]
        return len(non_shared) - 1 - non_shared[::-1].index("sliding_attention")

    @property
    def full_donor_layer(self) -> int:
        non_shared = self.layers[: self.first_kv_shared_layer]
        return len(non_shared) - 1 - non_shared[::-1].index("full_attention")

    def is_sliding(self, layer: int) -> bool:
        return self.layers[layer] == "sliding_attention"

    def is_kv_shared(self, layer: int) -> bool:
        return layer >= self.first_kv_shared_layer

    def kv_source_layer(self, layer: int) -> int:
        if not self.is_kv_shared(layer):
            return layer
        return self.sliding_donor_layer if self.is_sliding(layer) else self.full_donor_layer

    def layer_head_dim(self, layer: int) -> int:
        return self.text["head_dim"] if self.is_sliding(layer) else self.text["global_head_dim"]

    def layer_kv_heads(self, layer: int) -> int:
        if not self.is_sliding(layer) and self.attention_k_eq_v:
            override = self.text.get("num_global_key_value_heads")
            if override is not None:
                return override
        return self.text["num_key_value_heads"]

    def local_heads(self, shard) -> int:
        return self.heads // shard.world_size

    def local_kv_heads(self, layer: int, shard) -> int:
        first, last = shard.replicated_partition(self.layer_kv_heads(layer))
        return last - first

    def q_range(self, layer: int, shard) -> tuple[int, int]:
        dim = self.layer_head_dim(layer)
        return shard.partition(self.heads * dim, alignment=dim)

    def kv_range(self, layer: int, shard) -> tuple[int, int]:
        dim = self.layer_head_dim(layer)
        first, last = shard.replicated_partition(self.layer_kv_heads(layer))
        return first * dim, last * dim

    def intermediate_range(self, layer: int, shard) -> tuple[int, int]:
        return shard.partition(self.layer_intermediate_size(layer), alignment=16)

    def moe_intermediate_range(self, shard) -> tuple[int, int]:
        return shard.partition(self.moe_intermediate_size, alignment=16)

    def vocabulary_partition(self, shard) -> tuple[int, int, int]:
        start, end = shard.partition(self.vocabulary, alignment=64)
        return start, end, end - start

    def layer_has_v_proj(self, layer: int) -> bool:
        if self.is_kv_shared(layer):
            return False
        return not (self.attention_k_eq_v and not self.is_sliding(layer))

    def layer_intermediate_size(self, layer: int) -> int:
        double_wide = bool(self.text.get("use_double_wide_mlp", False)) and self.is_kv_shared(layer)
        return self.text["intermediate_size"] * (2 if double_wide else 1)

    def rotary_inverse(self, layer_type: str, device):
        import torch

        dim = self.text["head_dim"] if layer_type == "sliding_attention" else self.text["global_head_dim"]
        spec = self.text["rope_parameters"][layer_type]
        theta = float(spec["rope_theta"])
        if spec["rope_type"] == "proportional":
            proportion = float(spec.get("partial_rotary_factor", 1.0))
            factor = float(spec.get("factor", 1.0))
            rope_angles = int(proportion * dim // 2)
            rotated = 1.0 / (
                theta ** (torch.arange(0, 2 * rope_angles, 2, device=device, dtype=torch.float32) / dim)
            )
            nope = torch.zeros(dim // 2 - rope_angles, device=device, dtype=torch.float32)
            return torch.cat((rotated, nope), dim=0) / factor
        return 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))


def _candidate_linear_names(config: ModelConfig) -> list[str]:
    names = ["lm_head"]
    prefix = config.text_prefix
    if config.ple_dim > 0:
        names.extend((
            f"{prefix}.embed_tokens_per_layer",
            f"{prefix}.per_layer_model_projection",
        ))
    for index in range(config.num_layers):
        layer_prefix = f"{prefix}.layers.{index}"
        names.extend((
            f"{layer_prefix}.self_attn.q_proj",
            f"{layer_prefix}.self_attn.o_proj",
            f"{layer_prefix}.mlp.gate_proj",
            f"{layer_prefix}.mlp.up_proj",
            f"{layer_prefix}.mlp.down_proj",
        ))
        if not config.is_kv_shared(index):
            names.append(f"{layer_prefix}.self_attn.k_proj")
            if config.layer_has_v_proj(index):
                names.append(f"{layer_prefix}.self_attn.v_proj")
        if config.ple_dim > 0:
            names.extend((
                f"{layer_prefix}.per_layer_input_gate",
                f"{layer_prefix}.per_layer_projection",
            ))
        if config.enable_moe:
            names.append(f"{layer_prefix}.router.proj")
            for expert in range(config.num_experts):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    names.append(f"{layer_prefix}.experts.{expert}.{proj}")
    return names


def _matches_pattern(name: str, pattern: str) -> bool:
    if pattern.startswith("re:"):
        return bool(re.search(pattern[3:], name))
    return fnmatch.fnmatchcase(name, pattern)


def _parse_quantization(raw: dict, config: ModelConfig) -> dict:
    quant = raw.get("quantization_config")
    if quant is None:
        return {}
    if isinstance(quant, dict) and "quantized_layers" in quant:
        return dict(quantized_layers(raw))
    if not isinstance(quant, dict):
        raise ValueError(f"unsupported Gemma 4 quantization_config: {quant!r}")
    method = quant.get("quant_method")
    if method == "modelopt" and quant.get("quant_algo") == "NVFP4":
        groups = quant.get("config_groups")
        group_0 = groups.get("group_0") if isinstance(groups, dict) else None
        weights = group_0.get("weights") if isinstance(group_0, dict) else None
        if not isinstance(weights, dict) or weights.get("num_bits") != 4 or weights.get("group_size") != 16:
            raise ValueError("Gemma 4 NVFP4 quantization requires 4-bit group_size=16 weights")
        ignore = quant.get("ignore", ())
        if not isinstance(ignore, list) or any(not isinstance(pattern, str) for pattern in ignore):
            raise ValueError("Gemma 4 NVFP4 ignore list must contain glob strings")
        entry = {"quant_algo": "NVFP4", "group_size": 16}
        return {
            name: entry
            for name in _candidate_linear_names(config)
            if not any(_matches_pattern(name, pattern) for pattern in ignore)
        }
    if method == "compressed-tensors":
        groups = quant.get("config_groups")
        ignore = quant.get("ignore", ())
        if not isinstance(groups, dict) or not isinstance(ignore, list):
            raise ValueError("Gemma 4 compressed-tensors requires config_groups and ignore")
        group_specs = []
        for group in groups.values():
            if not isinstance(group, dict):
                raise ValueError("invalid compressed-tensors group")
            fmt = group.get("format")
            weights = group.get("weights") if isinstance(group.get("weights"), dict) else {}
            targets = group.get("targets", ())
            if not isinstance(targets, list) or any(not isinstance(t, str) for t in targets):
                raise ValueError("compressed-tensors targets must be strings")
            if fmt == "float-quantized" and weights.get("num_bits") == 8 and weights.get("strategy") == "channel":
                spec = {"quant_algo": "FP8_CHANNEL", "group_size": 0}
            elif (
                fmt == "pack-quantized"
                and weights.get("num_bits") == 8
                and weights.get("strategy") == "channel"
                and weights.get("type") == "int"
            ):
                spec = {"quant_algo": "INT8_PACK_CHANNEL", "group_size": 0}
            elif fmt == "nvfp4-pack-quantized" and weights.get("num_bits") == 4 and weights.get("group_size") == 16:
                spec = {"quant_algo": "COMPRESSED_NVFP4", "group_size": 16}
            else:
                raise ValueError(f"unsupported compressed-tensors group format: {fmt!r}")
            group_specs.append((tuple(targets), spec))
        result = {}
        for name in _candidate_linear_names(config):
            if any(_matches_pattern(name, pattern) for pattern in ignore):
                continue
            for targets, spec in group_specs:
                if any(_matches_pattern(name, pattern) for pattern in targets):
                    result[name] = spec
                    break
        return result
    raise ValueError(f"unsupported Gemma 4 quantization_config: {quant!r}")
