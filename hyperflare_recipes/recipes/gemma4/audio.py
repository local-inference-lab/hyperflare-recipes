# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 USM Conformer audio encoder, checkpoint loader, and static-shape wrapper."""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.weights import DirectWeightLoader
from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container

from .config import (
    AUDIO_MEL_BINS,
    AUDIO_WEIGHT_PREFIX as _AUDIO_PREFIX,
    EMBED_AUDIO_WEIGHT_PREFIX as _EMBED_AUDIO_PREFIX,
    AudioConfig,
    expected_audio_tensor_specs,
    walk_audio_weights,
)


@weight_container(("weight", "input_min", "input_max", "output_min", "output_max"))
@dataclass(frozen=True)
class ClippedLinearWeights:
    weight: torch.Tensor
    input_min: torch.Tensor | None = None
    input_max: torch.Tensor | None = None
    output_min: torch.Tensor | None = None
    output_max: torch.Tensor | None = None


@weight_container(("conv0_weight", "norm0_weight", "conv1_weight", "norm1_weight", "input_proj_weight"))
@dataclass(frozen=True)
class SubsampleConvWeights:
    conv0_weight: torch.Tensor
    norm0_weight: torch.Tensor
    conv1_weight: torch.Tensor
    norm1_weight: torch.Tensor
    input_proj_weight: torch.Tensor


@weight_container(("pre_norm", "ffw1", "ffw2", "post_norm"))
@dataclass(frozen=True)
class ConformerFFNWeights:
    pre_norm: torch.Tensor
    ffw1: ClippedLinearWeights
    ffw2: ClippedLinearWeights
    post_norm: torch.Tensor


@weight_container(("q_proj", "k_proj", "v_proj", "post_proj", "relative_k_proj", "per_dim_scale"))
@dataclass(frozen=True)
class ConformerAttentionWeights:
    q_proj: ClippedLinearWeights
    k_proj: ClippedLinearWeights
    v_proj: ClippedLinearWeights
    post_proj: ClippedLinearWeights
    relative_k_proj: torch.Tensor
    per_dim_scale: torch.Tensor


@weight_container(("pre_norm", "linear_start", "depthwise_conv", "conv_norm", "linear_end"))
@dataclass(frozen=True)
class ConformerConvWeights:
    pre_norm: torch.Tensor
    linear_start: ClippedLinearWeights
    depthwise_conv: torch.Tensor
    conv_norm: torch.Tensor
    linear_end: ClippedLinearWeights


@weight_container(("ffn1", "norm_pre_attn", "attn", "norm_post_attn", "lconv1d", "ffn2", "norm_out"))
@dataclass(frozen=True)
class ConformerLayerWeights:
    ffn1: ConformerFFNWeights
    norm_pre_attn: torch.Tensor
    attn: ConformerAttentionWeights
    norm_post_attn: torch.Tensor
    lconv1d: ConformerConvWeights
    ffn2: ConformerFFNWeights
    norm_out: torch.Tensor


@weight_container(("subsample", "layers", "output_proj_weight", "output_proj_bias", "embed_projection_weight"))
@dataclass(frozen=True)
class Gemma4AudioWeights:
    """Validated weights for the Gemma 4 audio tower and multimodal audio embedder."""

    config: AudioConfig
    subsample: SubsampleConvWeights
    layers: tuple[ConformerLayerWeights, ...]
    output_proj_weight: torch.Tensor
    output_proj_bias: torch.Tensor
    embed_projection_weight: torch.Tensor

    @property
    def device(self) -> torch.device:
        return self.output_proj_weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.output_proj_weight.dtype

    @classmethod
    def _assemble(cls, config: AudioConfig, fetch) -> "Gemma4AudioWeights":
        raw = walk_audio_weights(config, fetch)

        def ffn(d: dict) -> ConformerFFNWeights:
            return ConformerFFNWeights(
                pre_norm=d["pre_norm"],
                ffw1=ClippedLinearWeights(**d["ffw1"]),
                ffw2=ClippedLinearWeights(**d["ffw2"]),
                post_norm=d["post_norm"],
            )

        layers = tuple(
            ConformerLayerWeights(
                ffn1=ffn(layer["ffn1"]),
                norm_pre_attn=layer["norm_pre_attn"],
                attn=ConformerAttentionWeights(
                    q_proj=ClippedLinearWeights(**layer["attn"]["q_proj"]),
                    k_proj=ClippedLinearWeights(**layer["attn"]["k_proj"]),
                    v_proj=ClippedLinearWeights(**layer["attn"]["v_proj"]),
                    post_proj=ClippedLinearWeights(**layer["attn"]["post_proj"]),
                    relative_k_proj=layer["attn"]["relative_k_proj"],
                    per_dim_scale=layer["attn"]["per_dim_scale"],
                ),
                norm_post_attn=layer["norm_post_attn"],
                lconv1d=ConformerConvWeights(
                    pre_norm=layer["lconv1d"]["pre_norm"],
                    linear_start=ClippedLinearWeights(**layer["lconv1d"]["linear_start"]),
                    depthwise_conv=layer["lconv1d"]["depthwise_conv"],
                    conv_norm=layer["lconv1d"]["conv_norm"],
                    linear_end=ClippedLinearWeights(**layer["lconv1d"]["linear_end"]),
                ),
                ffn2=ffn(layer["ffn2"]),
                norm_out=layer["norm_out"],
            )
            for layer in raw["layers"]
        )
        return cls(
            config=config,
            subsample=SubsampleConvWeights(**raw["subsample"]),
            layers=layers,
            output_proj_weight=raw["output_proj_weight"],
            output_proj_bias=raw["output_proj_bias"],
            embed_projection_weight=raw["embed_projection_weight"],
        )

    @classmethod
    def load(cls, manifest, config: AudioConfig, device, *, progress=None) -> "Gemma4AudioWeights":
        """Load BF16 audio tower and embedder weights from an indexed checkpoint manifest."""
        names = tuple(expected_audio_tensor_specs(config))
        prefixes = (_AUDIO_PREFIX + ".", _EMBED_AUDIO_PREFIX + ".")
        with DirectWeightLoader(
            manifest,
            device,
            prefixes=prefixes,
            progress=progress,
            progress_label="Load audio weights",
        ) as loader:
            tensors = dict(zip(names, loader.load_tensors(names), strict=True))

        def fetch(name: str, expected: tuple[int, ...]) -> torch.Tensor:
            tensor = tensors[name]
            if tensor.dtype != torch.bfloat16:
                raise ValueError(f"Gemma 4 audio {name}: expected BF16 tensor, got {tensor.dtype}")
            if tuple(tensor.shape) != expected:
                raise ValueError(f"Gemma 4 audio {name}: expected shape {expected}, got {tuple(tensor.shape)}")
            return tensor

        return cls._assemble(config, fetch)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    # Match Gemma4RMSNorm: accumulate mean-square in FP32 and use pow(-0.5).
    x_fp32 = x.float()
    mean_squared = x_fp32.pow(2).mean(-1, keepdim=True) + eps
    normed = x_fp32 * torch.pow(mean_squared, -0.5)
    if weight is not None:
        normed = normed * weight.float()
    return normed.to(x.dtype)


def _clipped_linear(x: torch.Tensor, weights: ClippedLinearWeights) -> torch.Tensor:
    if weights.input_min is not None:
        x = torch.clamp(x, weights.input_min, weights.input_max)
    out = F.linear(x, weights.weight)
    if weights.output_min is not None:
        out = torch.clamp(out, weights.output_min, weights.output_max)
    return out


def _build_rel_pos_embed(config: AudioConfig, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Precompute sinusoidal relative position embeddings matching ``Gemma4AudioRelPositionalEncoding``."""
    num_timescales = config.hidden_size // 2
    log_inc = math.log(10000.0) / max(num_timescales - 1, 1)
    inv_timescales = torch.exp(
        torch.arange(num_timescales, device=device, dtype=torch.float32) * -log_inc
    )
    position_ids = torch.arange(config.context_size // 2, -1, -1, device=device, dtype=torch.float32)
    scaled_time = position_ids[:, None] * inv_timescales[None, :]
    pos_embed = torch.cat((torch.sin(scaled_time), torch.cos(scaled_time)), dim=-1).unsqueeze(0)
    return pos_embed.to(dtype=dtype)


def _build_static_attention_geometry(
    config: AudioConfig,
    seq_len: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the 5D static local-window validity mask and clamped KV gather indices.

    Matches ``create_bidirectional_mask`` with ``sliding_window_mask_function((left - 1, right))``
    followed by ``Gemma4AudioModel._convert_4d_mask_to_blocked_5d``, in O(seq_len * context_size)
    memory without constructing an O(seq_len^2) 4D mask.
    """
    chunk_size = config.attention_chunk_size
    max_past = config.max_past_horizon
    context_size = config.context_size
    num_blocks = (seq_len + chunk_size - 1) // chunk_size

    block_starts = torch.arange(num_blocks, device=device, dtype=torch.long) * chunk_size
    q_idx = (block_starts[:, None] + torch.arange(chunk_size, device=device, dtype=torch.long)[None, :]).unsqueeze(-1)
    kv_idx = (
        block_starts[:, None]
        + (torch.arange(context_size, device=device, dtype=torch.long) - max_past)[None, :]
    ).unsqueeze(1)

    dist = q_idx - kv_idx
    in_window = (dist >= 0) & (dist < max_past)
    q_in_bounds = q_idx < seq_len
    kv_in_bounds = (kv_idx >= 0) & (kv_idx < seq_len)
    static_valid = (q_in_bounds & kv_in_bounds & in_window).unsqueeze(0).unsqueeze(0)
    kv_gather_idx = kv_idx.squeeze(1).clamp(0, max(seq_len - 1, 0))
    return static_valid, kv_gather_idx


def _rel_shift(x: torch.Tensor, context_size: int) -> torch.Tensor:
    """Apply Transformer-XL relative shift across each chunked local attention block."""
    batch_size, num_heads, num_blocks, block_size, position_length = x.shape
    x = F.pad(x, (0, context_size + 1 - position_length))
    x = x.view(batch_size, num_heads, num_blocks, block_size * (context_size + 1))
    x = x[..., : block_size * context_size]
    return x.view(batch_size, num_heads, num_blocks, block_size, context_size)


class Gemma4AudioEncoder:
    """Capture-ready Gemma 4 USM Conformer audio encoder plus multimodal projector.

    All positional and blocked-attention index tables are precomputed at initialization
    for the fixed ``frame_capacity`` bucket so ``forward`` executes with fixed shapes and
    zero Python data-dependent control flow.
    """

    def __init__(
        self,
        weights: Gemma4AudioWeights,
        *,
        frame_capacity: int,
    ) -> None:
        if type(frame_capacity) is not int or frame_capacity <= 0:
            raise ValueError("frame_capacity must be a positive integer")
        self.weights = weights
        self.config = weights.config
        self.frame_capacity = frame_capacity
        self.token_capacity = self.config.output_tokens_for_frames(frame_capacity)

        self.q_scale = (self.config.head_dim ** -0.5) / math.log(2.0)
        self.k_scale = math.log(1.0 + math.e) / math.log(2.0)
        self.softcap = float(self.config.attention_logit_cap)
        self.invalid_logits_value = float(self.config.attention_invalid_logits_value)
        self.grad_clip = min(self.config.gradient_clipping, float(torch.finfo(weights.dtype).max))
        self.conv_left_pad = self.config.conv_kernel_size - 1

        device = weights.device
        dtype = weights.dtype
        self._rel_pos_embed = persistent_copy(_build_rel_pos_embed(self.config, device=device, dtype=dtype))
        static_valid, kv_gather_idx = _build_static_attention_geometry(
            self.config,
            self.token_capacity,
            device=device,
        )
        self._static_valid = persistent_copy(static_valid)
        self._kv_gather_idx = persistent_copy(kv_gather_idx)

    def _subsample(
        self,
        input_features: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sub = self.weights.subsample
        c0, c1 = self.config.subsampling_conv_channels
        eps = self.config.rms_norm_eps

        hidden = input_features.unsqueeze(1)
        for conv_w, norm_w, channels in (
            (sub.conv0_weight, sub.norm0_weight, c0),
            (sub.conv1_weight, sub.norm1_weight, c1),
        ):
            hidden = hidden.masked_fill(~mask[:, None, :, None], 0.0)
            hidden = F.conv2d(hidden.to(conv_w.dtype), conv_w, bias=None, stride=2, padding=1)
            hidden = F.layer_norm(hidden.permute(0, 2, 3, 1), (channels,), weight=norm_w, bias=None, eps=eps)
            hidden = F.relu(hidden).permute(0, 3, 1, 2).contiguous()
            mask = mask[:, ::2]

        batch_size, _, seq_len, _ = hidden.shape
        hidden = hidden.permute(0, 2, 3, 1).contiguous().reshape(batch_size, seq_len, -1)
        return F.linear(hidden, sub.input_proj_weight), mask

    def _clipped_norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _rms_norm(torch.clamp(x, -self.grad_clip, self.grad_clip), weight, self.config.rms_norm_eps)

    def _feed_forward(self, hidden: torch.Tensor, ffn: ConformerFFNWeights) -> torch.Tensor:
        residual = hidden
        h = self._clipped_norm(hidden, ffn.pre_norm)
        h = _clipped_linear(h, ffn.ffw1)
        h = F.silu(h)
        h = _clipped_linear(h, ffn.ffw2)
        h = self._clipped_norm(h, ffn.post_norm)
        return residual + h * self.config.residual_weight

    def _attention(
        self,
        hidden: torch.Tensor,
        attn: ConformerAttentionWeights,
        invalid_5d: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden.shape
        num_heads = self.config.num_attention_heads
        head_dim = self.config.head_dim
        chunk_size = self.config.attention_chunk_size
        max_past = self.config.max_past_horizon
        context_size = self.config.context_size
        num_blocks = (seq_len + chunk_size - 1) // chunk_size
        pad_q = num_blocks * chunk_size - seq_len

        shape = (batch_size, seq_len, num_heads, head_dim)
        q = _clipped_linear(hidden, attn.q_proj).float().view(shape)
        k = _clipped_linear(hidden, attn.k_proj).float().view(shape)
        v = _clipped_linear(hidden, attn.v_proj).float().view(shape)

        q = q * self.q_scale * F.softplus(attn.per_dim_scale)
        k = k * self.k_scale

        def pad_ctx(t: torch.Tensor) -> torch.Tensor:
            return (
                F.pad(t, (0, 0, 0, 0, max_past, chunk_size - 1))
                .unfold(1, context_size, chunk_size)
                .movedim(-1, 2)
            )

        q_blk = F.pad(q, (0, 0, 0, 0, 0, pad_q)).reshape(batch_size, num_blocks, chunk_size, num_heads, head_dim)
        k_ctx = pad_ctx(k)
        v_ctx = pad_ctx(v)

        rel_k = F.linear(self._rel_pos_embed, attn.relative_k_proj).view(-1, num_heads, head_dim).float()

        queries = q_blk.permute(0, 3, 1, 2, 4)
        matrix_ac = queries @ k_ctx.permute(0, 3, 1, 4, 2)

        queries_flat = queries.reshape(batch_size, num_heads, -1, head_dim)
        matrix_bd = queries_flat @ rel_k.permute(1, 2, 0)
        matrix_bd = matrix_bd.reshape(batch_size, num_heads, num_blocks, chunk_size, -1)
        matrix_bd = _rel_shift(matrix_bd, context_size)

        scores = torch.tanh((matrix_ac + matrix_bd) / self.softcap) * self.softcap
        scores = scores.masked_fill(invalid_5d, self.invalid_logits_value)

        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        out = probs @ v_ctx.permute(0, 3, 1, 2, 4)
        out = out.permute(0, 2, 3, 1, 4).reshape(batch_size, num_blocks * chunk_size, num_heads * head_dim)
        out = out[:, :seq_len].contiguous()
        return _clipped_linear(out.to(hidden.dtype), attn.post_proj)

    def _light_conv1d(self, hidden: torch.Tensor, conv: ConformerConvWeights) -> torch.Tensor:
        residual = hidden

        h = _rms_norm(hidden, conv.pre_norm, self.config.rms_norm_eps)
        h = _clipped_linear(h, conv.linear_start)
        h = F.glu(h, dim=-1)

        h = F.pad(h.transpose(1, 2), (self.conv_left_pad, 0))
        h = F.conv1d(h, conv.depthwise_conv, bias=None, stride=1, padding=0, dilation=1, groups=self.config.hidden_size)
        h = h.transpose(1, 2)

        h = self._clipped_norm(h, conv.conv_norm)
        h = F.silu(h)
        h = _clipped_linear(h, conv.linear_end)
        return residual + h

    def _conformer_layer(
        self,
        hidden: torch.Tensor,
        layer: ConformerLayerWeights,
        invalid_5d: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self._feed_forward(hidden, layer.ffn1)
        residual = hidden
        h = self._clipped_norm(hidden, layer.norm_pre_attn)
        h = self._attention(h, layer.attn, invalid_5d)
        h = self._clipped_norm(h, layer.norm_post_attn)
        hidden = residual + h

        hidden = self._light_conv1d(hidden, layer.lconv1d)
        hidden = self._feed_forward(hidden, layer.ffn2)
        return self._clipped_norm(hidden, layer.norm_out)

    def forward(
        self,
        input_features: torch.Tensor,
        *,
        frame_count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode mel spectrograms ``[B, T_mel, 128]`` into text-space embeddings ``[B, T_tok, H_text]``."""
        if input_features.ndim != 3 or input_features.shape[2] != self.config.input_mel_bins:
            raise ValueError(
                f"expected input_features shape [B, T_mel, {self.config.input_mel_bins}], "
                f"got {tuple(input_features.shape)}"
            )
        batch_size, num_frames, _ = input_features.shape
        if num_frames != self.frame_capacity:
            raise ValueError(
                f"static encoder expects {self.frame_capacity} mel frames, got {num_frames}"
            )

        if frame_count is not None:
            positions = torch.arange(num_frames, device=input_features.device, dtype=torch.int64)
            mask = positions.unsqueeze(0) < frame_count.to(device=input_features.device, dtype=torch.int64).unsqueeze(1)
        else:
            mask = torch.ones((batch_size, num_frames), device=input_features.device, dtype=torch.bool)

        hidden, output_mask = self._subsample(input_features, mask)
        kv_valid = output_mask[:, self._kv_gather_idx]
        invalid_5d = ~(self._static_valid & kv_valid[:, None, :, None, :])

        for layer in self.weights.layers:
            hidden = self._conformer_layer(hidden, layer, invalid_5d)

        soft_tokens = F.linear(hidden, self.weights.output_proj_weight, self.weights.output_proj_bias)
        embeddings = F.linear(
            _rms_norm(soft_tokens, None, self.config.rms_norm_eps),
            self.weights.embed_projection_weight,
        )
        return embeddings.masked_fill(~output_mask.unsqueeze(-1), 0.0)

    __call__ = forward


@dataclass(frozen=True)
class AudioGraphInputs:
    """Shared host-upload input buffers for captured ``GraphKind::Audio`` graphs."""

    audio_mel_features: torch.Tensor
    audio_num_frames: torch.Tensor
    audio_num_features: torch.Tensor
    audio_feature_offset: torch.Tensor
    audio_slot: torch.Tensor
    audio_generation: torch.Tensor

    @classmethod
    def allocate(
        cls,
        max_frames: int,
        device: torch.device | str,
        *,
        mel_bins: int = AUDIO_MEL_BINS,
    ) -> "AudioGraphInputs":
        if type(max_frames) is not int or max_frames <= 0:
            raise ValueError("max_frames must be a positive integer")
        return cls(
            audio_mel_features=torch.zeros((max_frames, mel_bins), dtype=torch.float32, device=device),
            audio_num_frames=torch.zeros((1,), dtype=torch.int32, device=device),
            audio_num_features=torch.zeros((1,), dtype=torch.int32, device=device),
            audio_feature_offset=torch.zeros((1,), dtype=torch.int32, device=device),
            audio_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            audio_generation=torch.zeros((1,), dtype=torch.int64, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class PreparedAudioGeneration:
    """Validate uploaded Mel frames, run ``Gemma4AudioEncoder``, and publish audio features."""

    def __init__(
        self,
        encoder: Gemma4AudioEncoder,
        inputs: AudioGraphInputs,
        state,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
    ) -> None:
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence, prefix="audio")

    def __call__(self):
        self.forward()

    def forward(self):
        e, i, s = self.encoder, self.inputs, self.state
        r = s.requests
        capacity = e.frame_capacity
        token_capacity = e.token_capacity
        slot = i.audio_slot.long().clamp(0, r.capacity - 1)
        frames = i.audio_num_frames
        features = i.audio_num_features
        offset = i.audio_feature_offset
        expected_features = (frames + 3) // 4
        current = (i.audio_slot >= 0) & (i.audio_slot < r.capacity)
        current &= (i.audio_generation > 0) & (i.audio_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (frames > 0) & (frames <= capacity) & (features == expected_features)
        same_epoch = s.generation[slot] == i.audio_generation
        valid &= (offset >= 0) & (offset.long() + features.long() <= s.arena.shape[1])
        valid &= offset == torch.where(same_epoch, s.count[slot], 0)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])
        live = torch.arange(capacity, device=frames.device) < frames
        mel = i.audio_mel_features[:capacity]
        valid &= (~live[:, None] | torch.isfinite(mel)).all()
        errors = (~valid).to(torch.int32)
        safe_frames = torch.where(valid, frames, 0)
        safe_mel = torch.where(valid.view(1, 1) & live[:, None], mel, 0.0).to(e.weights.dtype).unsqueeze(0)
        output = e(safe_mel, frame_count=safe_frames)[0].contiguous()
        live_features = torch.where(valid, features, 0)
        feature_live = torch.arange(token_capacity, device=frames.device) < live_features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).to(torch.int32) * 64
        self.publish(output, live_features, errors)
        return output, errors
