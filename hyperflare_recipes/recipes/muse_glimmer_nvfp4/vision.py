# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Muse Glimmer windowed vision tower, GELU adapter, and text-space projection."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.scratch import ScratchArena

PATCH_CAPACITIES = (1024, 4096, 16384)
PIXEL_WIDTH = 1176
POSITION_TABLE = 1024
WINDOW_PATCHES = 1024
VISION_HIDDEN = 1536
VISION_HEADS = 16
VISION_HEAD_DIM = 96
VISION_INTERMEDIATE = 8960
MERGED_HIDDEN = 6144
ADAPTER_HIDDEN = 4096
WIDTH = 6656
PERCEPTION_NORM_EPS = 1e-5
TOWER_PREFIX = "model.vision_tower."
ADAPTER_PREFIX = "model.vision_adapter."
PROJECTION_NAME = "model.vision_projection.weight"


def window_capacity(patches: int, images: int = 1) -> int:
    """Upper bound on 32x32-patch window segments across ``images`` even-sided patch grids."""
    if type(patches) is not int or patches <= 0 or patches % 4 or type(images) is not int or images <= 0:
        raise ValueError("vision window capacity requires positive image count and four-patch-aligned capacity")
    return patches // 64 + images


@dataclass(frozen=True)
class VisionMetadata:
    interpolation_indices: torch.Tensor
    interpolation_weights: torch.Tensor
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    cu_window_seqlens: torch.Tensor
    reverse_index: torch.Tensor
    num_patches: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, images: int, device: torch.device | str, *, buffers=None) -> VisionMetadata:
        windows = window_capacity(patches, images)

        def zeros(shape, dtype):
            if buffers is not None:
                return buffers.zeros(shape, dtype)
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            zeros((patches, 4), torch.int64),
            zeros((patches, 4), torch.float32),
            zeros((patches, 2), torch.int64),
            zeros((images + 1,), torch.int32),
            zeros((windows + 1,), torch.int32),
            zeros((patches,), torch.int64),
            zeros((1,), torch.int32),
        )


@dataclass(frozen=True)
class VisionScratch:
    patches: torch.Tensor
    hidden: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    projected: torch.Tensor
    intermediate: torch.Tensor
    merged: torch.Tensor
    adapter_intermediate: torch.Tensor
    adapted: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, device: torch.device | str, *, buffers=None) -> VisionScratch:
        if type(patches) is not int or patches <= 0 or patches % 4:
            raise ValueError("vision patch capacity must be a positive integer divisible by four")

        def zeros(*shape):
            if buffers is not None:
                return buffers.zeros(shape, torch.bfloat16)
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        features = patches // 4
        return cls(
            zeros(patches, PIXEL_WIDTH),
            zeros(patches, VISION_HIDDEN),
            zeros(patches, 3 * VISION_HIDDEN),
            zeros(patches, VISION_HEADS, VISION_HEAD_DIM),
            zeros(patches, VISION_HEADS, VISION_HEAD_DIM),
            zeros(patches, VISION_HEADS, VISION_HEAD_DIM),
            zeros(patches, VISION_HIDDEN),
            zeros(patches, VISION_HIDDEN),
            zeros(patches, VISION_INTERMEDIATE),
            zeros(features, MERGED_HIDDEN),
            zeros(features, ADAPTER_HIDDEN),
            zeros(features, ADAPTER_HIDDEN),
            zeros(features, WIDTH),
        )

    def rows(self, patches: int) -> VisionScratch:
        if type(patches) is not int or patches <= 0 or patches % 4 or patches > self.patches.shape[0]:
            raise ValueError("vision scratch view exceeds its patch capacity")
        features = patches // 4
        feature_fields = ("merged", "adapter_intermediate", "adapted", "output")
        return type(self)(*(
            getattr(self, name)[:features if name in feature_fields else patches]
            for name in self.__dataclass_fields__
        ))


@weight_container(("parameters", "projections"))
@dataclass(frozen=True)
class VisionWeights:
    parameters: dict[str, torch.Tensor]
    projections: dict[str, torch.Tensor]

    @classmethod
    def load(cls, module, loader) -> VisionWeights:
        parameter_paths = []
        projection_paths = []
        qkv_paths = []
        for path, _ in module.named_parameters():
            kind = path.split(".")[-2]
            if kind in ("q_proj", "k_proj", "v_proj"):
                qkv_paths.append(path)
            elif kind in ("patch_embedding", "proj", "fc1", "fc2"):
                projection_paths.append(path)
            else:
                parameter_paths.append(path)

        extra_names = (
            ADAPTER_PREFIX + "fc1.weight",
            ADAPTER_PREFIX + "fc2.weight",
            PROJECTION_NAME,
        )
        names = (
            *(TOWER_PREFIX + path for path in parameter_paths),
            *(TOWER_PREFIX + path for path in projection_paths),
            *(TOWER_PREFIX + path for path in qkv_paths),
            *extra_names,
        )
        loaded = dict(zip(names, loader.load_tensors(names), strict=True))
        if any(tensor.dtype != torch.bfloat16 for tensor in loaded.values()):
            raise ValueError("Muse Glimmer vision weights require BF16 storage")

        parameters = {path: loaded[TOWER_PREFIX + path] for path in parameter_paths}
        projections = {path: loaded[TOWER_PREFIX + path] for path in projection_paths}
        for index in range(len(module.layers)):
            for part in ("weight", "bias"):
                projections[f"layers.{index}.attn.qkv.{part}"] = torch.cat([
                    loaded[f"{TOWER_PREFIX}layers.{index}.attn.{proj}_proj.{part}"]
                    for proj in ("q", "k", "v")
                ], dim=0).contiguous()
        projections["adapter.fc1.weight"] = loaded[ADAPTER_PREFIX + "fc1.weight"]
        projections["adapter.fc2.weight"] = loaded[ADAPTER_PREFIX + "fc2.weight"]
        projections["projection.weight"] = loaded[PROJECTION_NAME]
        return cls(parameters, projections)


class _Linear(torch.nn.Module):
    def __init__(self, source, weight, output, *, session, name, bias=None):
        super().__init__()
        self.operation = UnquantizedProjection(
            source, weight, output, session=session, name=name, bias=bias,
        ).functional(session=session)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        return self.operation(source)


class _VisionAttention(torch.nn.Module):
    def __init__(self, scratch: VisionScratch, weights: dict[str, torch.Tensor], attention,
                 rope, *, session: PreparationSession, name: str):
        super().__init__()
        self.qkv = _Linear(
            scratch.hidden, weights["qkv.weight"], scratch.qkv,
            session=session, name=name + ".qkv", bias=weights["qkv.bias"],
        )
        self.proj = _Linear(
            scratch.attended, weights["proj.weight"], scratch.projected,
            session=session, name=name + ".proj", bias=weights["proj.bias"],
        )
        self.attention = attention
        self.rope = rope

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor,
                position_embeddings=None, **kwargs) -> torch.Tensor:
        qkv = self.qkv(hidden_states).view(-1, 3, VISION_HEADS, VISION_HEAD_DIM)
        cos, sin = position_embeddings
        q, k = self.rope(qkv[:, 0], qkv[:, 1], cos, sin)
        attended = self.attention(q.contiguous(), k.contiguous(), qkv[:, 2].contiguous(), cu_seqlens)
        return self.proj(attended.reshape(-1, VISION_HIDDEN))


class PreparedVision:
    """Prepared Muse Glimmer vision graph for one patch capacity."""

    def __init__(self, module, scratch: VisionScratch, metadata: VisionMetadata,
                 weights: VisionWeights, *, session: PreparationSession, name: str = "vision",
                 attention_workspace: ScratchArena | torch.Tensor | None = None):
        from transformers.activations import ACT2FN
        from transformers.models.muse_glimmer.modeling_muse_glimmer import (
            MuseGlimmerRMSNorm,
            MuseGlimmerVisionRotaryEmbedding,
            apply_rotary_pos_emb_vision,
        )

        config = module.config
        if (
            config.hidden_size != VISION_HIDDEN
            or config.num_attention_heads != VISION_HEADS
            or config.intermediate_size != VISION_INTERMEDIATE
            or config.patch_size != 14
            or config.patch_temporal != 2
            or config.merge_size != 2
            or config.pos_emb_height != 32
            or config.pos_emb_width != 32
            or config.hidden_act != "gelu"
            or config.num_hidden_layers <= 0
            or len(config.layer_types) != config.num_hidden_layers
            or any(kind not in ("window_attention", "full_attention") for kind in config.layer_types)
        ):
            raise ValueError("Muse Glimmer vision configuration differs from the prepared geometry")
        capacity = scratch.patches.shape[0]
        device = scratch.patches.device
        if metadata.interpolation_indices.shape[0] != capacity:
            raise ValueError("vision metadata and scratch capacities differ")
        if (
            metadata.num_patches.item() != 0
            or bool(metadata.cu_seqlens.any().item())
            or bool(metadata.cu_window_seqlens.any().item())
        ):
            raise ValueError("vision preparation requires inactive metadata")

        self.module = module
        self.scratch = scratch
        self.metadata = metadata
        self.capacity = capacity

        for path, tensor in weights.parameters.items():
            parent, _, attribute = path.rpartition(".")
            target = module.get_submodule(parent) if parent else module
            setattr(target, attribute, torch.nn.Parameter(tensor, requires_grad=False))

        module.rotary_emb = MuseGlimmerVisionRotaryEmbedding(config).to(device)
        self.patch_embedding = _Linear(
            scratch.patches, weights.projections["patch_embedder.patch_embedding.weight"], scratch.hidden,
            session=session, name=name + ".patch_embedding",
        )

        attentions = {}
        if "window_attention" in config.layer_types:
            attentions["window_attention"] = PreparedVarlenAttention(
                scratch.query, scratch.key, scratch.value, metadata.cu_window_seqlens,
                scratch.attended.view_as(scratch.query), session=session, workspace=attention_workspace,
                name=name + ".window_attn", max_seqlen=min(capacity, WINDOW_PATCHES),
            ).functional(session=session)
        if "full_attention" in config.layer_types:
            attentions["full_attention"] = PreparedVarlenAttention(
                scratch.query, scratch.key, scratch.value, metadata.cu_seqlens,
                scratch.attended.view_as(scratch.query), session=session, workspace=attention_workspace,
                name=name + ".full_attn", max_seqlen=capacity,
            ).functional(session=session)

        for index, (layer, kind) in enumerate(zip(module.layers, config.layer_types, strict=True)):
            prefix = f"layers.{index}"
            layer.attn = _VisionAttention(
                scratch,
                {
                    key: weights.projections[f"{prefix}.attn.{key}"]
                    for key in ("qkv.weight", "qkv.bias", "proj.weight", "proj.bias")
                },
                attentions[kind],
                apply_rotary_pos_emb_vision,
                session=session,
                name=f"{name}.layers.{index}.attn",
            )
            layer.mlp.fc1 = _Linear(
                scratch.hidden, weights.projections[f"{prefix}.mlp.fc1.weight"], scratch.intermediate,
                session=session, name=f"{name}.layers.{index}.mlp.fc1",
                bias=weights.projections[f"{prefix}.mlp.fc1.bias"],
            )
            layer.mlp.fc2 = _Linear(
                scratch.intermediate, weights.projections[f"{prefix}.mlp.fc2.weight"], scratch.projected,
                session=session, name=f"{name}.layers.{index}.mlp.fc2",
                bias=weights.projections[f"{prefix}.mlp.fc2.bias"],
            )

        self.adapter_act = ACT2FN["gelu"]
        self.adapter_fc1 = _Linear(
            scratch.merged, weights.projections["adapter.fc1.weight"], scratch.adapter_intermediate,
            session=session, name=name + ".adapter.fc1",
        )
        self.adapter_fc2 = _Linear(
            scratch.adapter_intermediate, weights.projections["adapter.fc2.weight"], scratch.adapted,
            session=session, name=name + ".adapter.fc2",
        )
        self.projection = _Linear(
            scratch.adapted, weights.projections["projection.weight"], scratch.output,
            session=session, name=name + ".projection",
        )
        self.perception_norm = MuseGlimmerRMSNorm(eps=PERCEPTION_NORM_EPS, with_scale=False)

    def __call__(self, pixels: torch.Tensor) -> torch.Tensor:
        m = self.metadata
        module = self.module
        embeddings = self.patch_embedding(pixels.to(torch.bfloat16))
        pos_embeds = (
            module.patch_embedder.position_embedding_table(m.interpolation_indices)
            * m.interpolation_weights[:, :, None]
        ).sum(dim=1)
        hidden = module.ln_pre(embeddings + pos_embeds.to(embeddings.dtype))

        position_ids = m.position_ids.flip(-1) + 1
        rope = module.rotary_emb(hidden, position_ids)
        cu_mapping = {
            "window_attention": m.cu_window_seqlens,
            "full_attention": m.cu_seqlens,
        }
        for kind, layer in zip(module.config.layer_types, module.layers, strict=True):
            hidden = layer(hidden, cu_seqlens=cu_mapping[kind], position_embeddings=rope)

        raster = module.ln_post(hidden[m.reverse_index])
        blocks_w = (m.position_ids[:, 1].amax() // 2 + 1).clamp_min(1)
        grid_w = blocks_w * 2
        features = torch.arange(self.capacity // 4, device=pixels.device)
        by, bx = features // blocks_w, features % blocks_w
        base = (2 * by) * grid_w + 2 * bx
        offsets = torch.stack((base, base + 1, base + grid_w, base + grid_w + 1), dim=1).clamp(0, self.capacity - 1)
        merged = raster[offsets].permute(0, 2, 1).reshape(self.capacity // 4, MERGED_HIDDEN)

        adapted = self.adapter_act(self.adapter_fc2(self.adapter_act(self.adapter_fc1(merged))))
        projected = self.perception_norm(self.projection(adapted))
        live = (features < m.num_patches // 4)[:, None]
        self.scratch.output.copy_(torch.where(live, projected, 0))
        return self.scratch.output


__all__ = [
    "PATCH_CAPACITIES",
    "PERCEPTION_NORM_EPS",
    "PIXEL_WIDTH",
    "POSITION_TABLE",
    "PreparedVision",
    "VisionMetadata",
    "VisionScratch",
    "VisionWeights",
    "WIDTH",
    "WINDOW_PATCHES",
    "window_capacity",
]
