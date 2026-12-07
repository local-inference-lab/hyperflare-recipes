# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Predictor checkpoint schema, configuration, slab layout, and external extent packer."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from safetensors.torch import load as decode_tensors, save as encode_tensors

from b12x.moe import fused_moe
from hyperflare_recipes.components.tiered_moe.ops import temporary_expert_loading
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

if TYPE_CHECKING:
    from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeRuntime

ALIGN_4K = 4096
DEFAULT_RING_CAPACITY = 1024
DEFAULT_COMPLETION_SLOTS = 8192
SEGMENT_TARGET_BYTES = 4 << 30  # ~4 GiB per 4 KiB-aligned external extent shard

DEFAULT_PREDICTOR_REPOSITORY = "local-inference-lab/hyperflare-offload-predictors"
DEFAULT_PREDICTOR_REVISION = "1ce9d152dbce94db317fa7314e11530b0d27520d"
DEFAULT_PREDICTOR_MODELS: frozenset[str] = frozenset({"glm53", "qwen38", "deepseek41"})

MAX_SUPPORTED_EXPERTS = 1024
MAX_SHADOW_LAYERS = 128
SHADOW_ATTN_DIM = 256

SHADOW_SHARED_KEYS: tuple[str, ...] = (
    "shared.p_in", "shared.e_up",
    "shared.gru_ns", "shared.gru_nu",
    "shared.gru_gz_w", "shared.gru_gz_b",
    "shared.gru_gr_w", "shared.gru_gr_b",
    "shared.gru_gc_w", "shared.gru_gc_b",
    "shared.da_nw", "shared.da_qw", "shared.da_kvw", "shared.da_ow",
    *(
        f"shared.b{bi}.{suf}"
        for bi in range(4)
        for suf in ("nw", "gw", "gb", "uw", "ub", "dw")
    ),
    *(f"shared.nv.{suf}" for suf in ("nw", "gw", "gb", "uw", "ub", "dw")),
)
SHADOW_LAYER_REQUIRED_KEYS: tuple[str, ...] = (
    "lora_a", "lora_b", "p_in_b", "e_emb", "film_g", "film_b", "q_dma_w", "q_dma_b",
)
SHADOW_LAYER_NVME_KEYS: tuple[str, ...] = (
    "nv_film_g", "nv_film_b", "q_nvme_w", "q_nvme_b",
)
SHADOW_LAYER_KEYS: tuple[str, ...] = (*SHADOW_LAYER_REQUIRED_KEYS, *SHADOW_LAYER_NVME_KEYS)
SHADOW_LAYER_QUANT_KEYS: frozenset[str] = frozenset({"lora_a", "lora_b", "e_emb", "q_dma_w", "q_nvme_w"})
EMBED_RESHAPER_KEYS: tuple[str, ...] = ("fc1_w", "fc1_b", "fc2_w", "fc2_b")

ROUTER_SCORE_MODES: dict[str, int] = {
    "softmax": 0,
    "sigmoid": 1,
    "sqrtsoftplus": 2,
}


def _round_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def parse_hf_weights_uri(spec: str) -> tuple[str, str, str | None] | None:
    """Parse ``hf://<owner>/<repo>/<filename>[@<revision>]`` into ``(repo_id, filename, revision)``.

    Returns ``None`` for ordinary filesystem paths that do not start with ``hf://``.
    """
    if not spec.startswith("hf://"):
        return None
    rest = spec[len("hf://"):]
    revision: str | None = None
    if "@" in rest:
        rest, rev = rest.rsplit("@", 1)
        if not rev:
            raise ValueError(f"empty revision in Hugging Face predictor URI {spec!r}")
        revision = rev
    parts = [p for p in rest.split("/") if p]
    if len(parts) < 3:
        raise ValueError(
            f"Hugging Face predictor URI {spec!r} must have the form "
            "'hf://<owner>/<repo>/<filename>[@<revision>]'"
        )
    repo_id = f"{parts[0]}/{parts[1]}"
    filename = "/".join(parts[2:])
    return repo_id, filename, revision


def resolve_predictor_weights(
    predictor_mode: str,
    predictor_weights: str | Path | None,
    *,
    model_tag: str | None = None,
    hub_cache: Path | str | None = None,
) -> Path | None:
    """Resolve local or Hugging Face predictor weights into a local safetensors path.

    - Explicit local paths are returned as-is without network access.
    - Explicit ``hf://<owner>/<repo>/<filename>[@<revision>]`` URIs download the named
      file into ``hub_cache``.
    - When ``predictor_weights`` is omitted and ``predictor_mode == "learned"``, fetches
      ``{model_tag}/model.safetensors`` from :data:`DEFAULT_PREDICTOR_REPOSITORY` at
      :data:`DEFAULT_PREDICTOR_REVISION`.
    - When ``predictor_weights`` is omitted and ``predictor_mode`` is ``"direct"`` or
      ``"none"``, returns ``None`` without network access.
    """
    if predictor_weights is not None:
        spec_str = str(predictor_weights)
        parsed = parse_hf_weights_uri(spec_str)
        if parsed is None:
            return Path(spec_str)
        repo_id, filename, revision = parsed
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            cache_dir=None if hub_cache is None else str(hub_cache),
        )
        return Path(downloaded)
    if predictor_mode == "learned":
        if model_tag is None or model_tag not in DEFAULT_PREDICTOR_MODELS:
            raise ValueError(
                f"no published offload predictor for model {model_tag!r}; "
                "pass --offload-predictor-weights PATH"
            )
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=DEFAULT_PREDICTOR_REPOSITORY,
            filename=f"{model_tag}/model.safetensors",
            revision=DEFAULT_PREDICTOR_REVISION,
            cache_dir=None if hub_cache is None else str(hub_cache),
        )
        return Path(downloaded)
    return None


def quantize_rowwise_int8_packed(weight: torch.Tensor) -> torch.Tensor:
    """Quantize a 2D matrix ``[M, K]`` (``K % 16 == 0``) into ``[M, K + 16]`` int8 with FP32 row scales.

    Bytes ``[0..K)`` hold symmetric signed int8 weights and bytes ``[K..K+4)`` hold the
    little-endian float32 scale for each row, keeping every row 16-byte aligned for ``uint4`` loads.
    """
    if weight.ndim != 2 or weight.shape[1] < 16 or (weight.shape[1] % 16) != 0:
        raise ValueError(f"rowwise INT8 packing requires 2D tensor with K % 16 == 0, got {tuple(weight.shape)}")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    wf = weight.float()
    scale = (wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0).contiguous()
    q = torch.round(wf / scale).clamp(-127.0, 127.0).to(torch.int8)
    packed = torch.zeros((rows, cols + 16), dtype=torch.int8, device=weight.device)
    packed[:, :cols] = q
    packed[:, cols : cols + 4] = scale.view(torch.int8)
    return packed


def validate_offload_checkpoint(
    raw: Mapping[str, torch.Tensor],
    *,
    num_layers: int,
    num_experts: int,
    hidden_size: int,
    require_shadow_recur: bool,
) -> dict[str, int]:
    """Validate knapsack and ShadowRecurDepthAttn checkpoint keys and tensor shapes."""
    def _expect_shape(key: str, expected: tuple[int, ...]) -> None:
        actual = tuple(raw[key].shape)
        if actual != expected:
            raise ValueError(f"predictor checkpoint tensor {key!r} has shape {actual}, expected {expected}")

    allowed_keys: set[str] = {
        "knapsack.layer_weights",
        "knapsack.priority_order",
        "predictor.k_dma",
        "predictor.k_nvme",
    }
    if "knapsack.layer_weights" in raw:
        _expect_shape("knapsack.layer_weights", (num_layers,))
    if "knapsack.priority_order" in raw:
        _expect_shape("knapsack.priority_order", (num_layers, num_experts))
    for horizon_key in ("predictor.k_dma", "predictor.k_nvme"):
        if horizon_key in raw and raw[horizon_key].numel() < 1:
            raise ValueError(f"predictor checkpoint tensor {horizon_key!r} must have at least 1 element")

    if not require_shadow_recur:
        return {"d_model": 0, "e_dim": 0, "d_attn": 0, "max_embed_r": 0}

    if num_layers <= 1 or num_layers > MAX_SHADOW_LAYERS:
        raise ValueError(f"ShadowRecurDepthAttn requires 2 <= num_layers <= {MAX_SHADOW_LAYERS}, got {num_layers}")
    if num_experts <= 0 or num_experts > MAX_SUPPORTED_EXPERTS:
        raise ValueError(
            f"ShadowRecurDepthAttn requires 1 <= num_experts <= {MAX_SUPPORTED_EXPERTS}, got {num_experts}"
        )
    if hidden_size <= 0 or (hidden_size % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn requires hidden_size to be a positive multiple of 8, got {hidden_size}")

    missing_shared = [k for k in SHADOW_SHARED_KEYS if k not in raw]
    if missing_shared:
        preview = ", ".join(missing_shared[:5])
        suffix = f" (+{len(missing_shared) - 5} more)" if len(missing_shared) > 5 else ""
        raise ValueError(
            f"predictor checkpoint is not a valid ShadowRecurDepthAttn file; missing shared tensors: {preview}{suffix}"
        )
    allowed_keys.update(SHADOW_SHARED_KEYS)

    p_in_shape = tuple(raw["shared.p_in"].shape)
    if len(p_in_shape) != 2 or p_in_shape[1] != hidden_size:
        raise ValueError(
            f"predictor checkpoint tensor 'shared.p_in' has shape {p_in_shape}, expected (D, {hidden_size})"
        )
    d_model = int(p_in_shape[0])
    if d_model <= 0 or d_model > 1024 or (d_model % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn d_model must be a multiple of 8 in (0, 1024], got {d_model}")

    e_up_shape = tuple(raw["shared.e_up"].shape)
    if len(e_up_shape) != 2 or e_up_shape[0] != d_model:
        raise ValueError(
            f"predictor checkpoint tensor 'shared.e_up' has shape {e_up_shape}, expected ({d_model}, E_dim)"
        )
    e_dim = int(e_up_shape[1])
    if e_dim <= 0 or e_dim > 512 or (e_dim % 8) != 0:
        raise ValueError(f"ShadowRecurDepthAttn e_dim must be a multiple of 8 in (0, 512], got {e_dim}")

    for k in ("shared.gru_ns", "shared.gru_nu", "shared.gru_gz_b", "shared.gru_gr_b", "shared.gru_gc_b", "shared.da_nw"):
        _expect_shape(k, (d_model,))
    for k in ("shared.gru_gz_w", "shared.gru_gr_w", "shared.gru_gc_w"):
        _expect_shape(k, (d_model, 2 * d_model))
    _expect_shape("shared.da_qw", (SHADOW_ATTN_DIM, d_model))
    _expect_shape("shared.da_kvw", (2 * SHADOW_ATTN_DIM, d_model))
    _expect_shape("shared.da_ow", (d_model, SHADOW_ATTN_DIM))
    for prefix in ("shared.b0", "shared.b1", "shared.b2", "shared.b3", "shared.nv"):
        for suf in ("nw", "gb", "ub"):
            _expect_shape(f"{prefix}.{suf}", (d_model,))
        for suf in ("gw", "uw", "dw"):
            _expect_shape(f"{prefix}.{suf}", (d_model, d_model))

    for l in range(num_layers - 1):
        missing_req = [f"L{l}.{k}" for k in SHADOW_LAYER_REQUIRED_KEYS if f"L{l}.{k}" not in raw]
        if missing_req:
            raise ValueError(
                f"predictor checkpoint missing required ShadowRecurDepthAttn layer tensors for L{l}: "
                f"{', '.join(missing_req)}"
            )
        allowed_keys.update(f"L{l}.{k}" for k in SHADOW_LAYER_REQUIRED_KEYS)
        allowed_keys.add(f"L{l}.meta")

        lora_a_shape = tuple(raw[f"L{l}.lora_a"].shape)
        if len(lora_a_shape) != 2 or lora_a_shape[1] != hidden_size:
            raise ValueError(
                f"predictor checkpoint tensor 'L{l}.lora_a' has shape {lora_a_shape}, expected (R_in, {hidden_size})"
            )
        r_in = int(lora_a_shape[0])
        if r_in <= 0 or r_in > 512 or (r_in % 8) != 0:
            raise ValueError(f"ShadowRecurDepthAttn L{l}.lora_a rank must be a multiple of 8 in (0, 512], got {r_in}")
        _expect_shape(f"L{l}.lora_b", (d_model, r_in))
        _expect_shape(f"L{l}.p_in_b", (d_model,))
        _expect_shape(f"L{l}.e_emb", (num_experts, e_dim))
        _expect_shape(f"L{l}.film_g", (4, d_model))
        _expect_shape(f"L{l}.film_b", (4, d_model))
        _expect_shape(f"L{l}.q_dma_w", (num_experts, d_model))
        _expect_shape(f"L{l}.q_dma_b", (num_experts,))

        nvme_present = [k for k in SHADOW_LAYER_NVME_KEYS if f"L{l}.{k}" in raw]
        if nvme_present and len(nvme_present) != len(SHADOW_LAYER_NVME_KEYS):
            missing_nv = [f"L{l}.{k}" for k in SHADOW_LAYER_NVME_KEYS if f"L{l}.{k}" not in raw]
            raise ValueError(
                f"predictor checkpoint has partial NVMe horizon tensors for L{l}; missing: {', '.join(missing_nv)}"
            )
        if nvme_present:
            allowed_keys.update(f"L{l}.{k}" for k in SHADOW_LAYER_NVME_KEYS)
            _expect_shape(f"L{l}.nv_film_g", (d_model,))
            _expect_shape(f"L{l}.nv_film_b", (d_model,))
            _expect_shape(f"L{l}.q_nvme_w", (num_experts, d_model))
            _expect_shape(f"L{l}.q_nvme_b", (num_experts,))

        meta_k = f"L{l}.meta"
        if meta_k in raw and (raw[meta_k].ndim != 1 or raw[meta_k].numel() < 6):
            raise ValueError(
                f"predictor checkpoint tensor {meta_k!r} has shape {tuple(raw[meta_k].shape)}, expected 1D with >= 6 elements"
            )

    max_embed_r = 0
    for el in (0, 1, 2, 3):
        if el >= num_layers:
            continue
        prefix = f"embed_L{el}."
        if not any(k.startswith(prefix) for k in raw):
            continue
        missing_emb = [f"{prefix}{k}" for k in EMBED_RESHAPER_KEYS if f"{prefix}{k}" not in raw]
        if missing_emb:
            raise ValueError(f"predictor checkpoint missing Embed-Reshaper tensors: {', '.join(missing_emb)}")
        allowed_keys.update(f"{prefix}{k}" for k in EMBED_RESHAPER_KEYS)
        allowed_keys.add(f"{prefix}meta")

        fc1_shape = tuple(raw[f"{prefix}fc1_w"].shape)
        if len(fc1_shape) != 2 or fc1_shape[1] != hidden_size:
            raise ValueError(
                f"predictor checkpoint tensor '{prefix}fc1_w' has shape {fc1_shape}, expected (R_e, {hidden_size})"
            )
        r_e = int(fc1_shape[0])
        if r_e <= 0 or r_e > 1024 or (r_e % 8) != 0:
            raise ValueError(f"Embed-Reshaper '{prefix}fc1_w' rank must be a multiple of 8 in (0, 1024], got {r_e}")
        _expect_shape(f"{prefix}fc1_b", (r_e,))
        _expect_shape(f"{prefix}fc2_w", (num_experts, r_e))
        _expect_shape(f"{prefix}fc2_b", (num_experts,))
        if f"{prefix}meta" in raw and (raw[f"{prefix}meta"].ndim != 1 or raw[f"{prefix}meta"].numel() < 3):
            raise ValueError(
                f"predictor checkpoint tensor '{prefix}meta' has shape {tuple(raw[f'{prefix}meta'].shape)}, "
                f"expected 1D with >= 3 elements"
            )
        max_embed_r = max(max_embed_r, r_e)

    unexpected = sorted(set(raw.keys()) - allowed_keys)
    if unexpected:
        preview = ", ".join(unexpected[:5])
        suffix = f" (+{len(unexpected) - 5} more)" if len(unexpected) > 5 else ""
        raise ValueError(f"predictor checkpoint contains unsupported tensors: {preview}{suffix}")

    return {"d_model": d_model, "e_dim": e_dim, "d_attn": SHADOW_ATTN_DIM, "max_embed_r": max_embed_r}


@dataclass(frozen=True)
class TieredMoeConfig:
    """Model-agnostic geometry and predictor configuration for 3-tier MoE offload."""

    num_layers: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    extents_dir: Path
    predictor_mode: str = "none"  # "learned", "direct", or "none"
    predictor_weights_path: Path | None = None
    s_active_decode: int = 96
    s_active_prefill: int = 128
    max_decode_tokens: int = 8
    is_sigmoid_router: bool = False
    router_score_mode: str | None = None  # "softmax", "sigmoid", or "sqrtsoftplus"
    k_dma: int = 2
    k_nvme: int = 4
    rank: int = 0
    world_size: int = 1
    ring_capacity: int = DEFAULT_RING_CAPACITY
    completion_slots: int = DEFAULT_COMPLETION_SLOTS
    max_host_pool_bytes: int = 0
    channel_name: str = "tiered_moe"
    max_bg_inflight: int = 48

    def __post_init__(self) -> None:
        if self.predictor_mode not in ("learned", "direct", "none"):
            raise ValueError(f"unsupported predictor_mode {self.predictor_mode!r}")
        if self.predictor_mode == "learned" and self.predictor_weights_path is None:
            raise ValueError("predictor_mode='learned' requires predictor_weights_path")
        if self.router_score_mode is None:
            object.__setattr__(self, "router_score_mode", "sigmoid" if self.is_sigmoid_router else "softmax")
        elif self.router_score_mode not in ROUTER_SCORE_MODES:
            raise ValueError(f"unsupported router_score_mode {self.router_score_mode!r}")
        if self.world_size <= 0 or not (0 <= self.rank < self.world_size):
            raise ValueError(f"invalid tensor-parallel rank/world_size: rank={self.rank}, world_size={self.world_size}")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.num_experts <= 0 or self.num_experts > MAX_SUPPORTED_EXPERTS:
            raise ValueError(f"num_experts must be in [1, {MAX_SUPPORTED_EXPERTS}], got {self.num_experts}")
        if self.s_active_decode <= 0 or self.s_active_prefill <= 0:
            raise ValueError("staging capacities must be positive")
        if self.s_active_max > 256:
            raise ValueError("staging capacity must not exceed 256")
        if self.max_decode_tokens <= 0:
            raise ValueError("max_decode_tokens must be positive")

    @property
    def router_score_code(self) -> int:
        assert self.router_score_mode is not None
        return ROUTER_SCORE_MODES[self.router_score_mode]

    @property
    def s_active_max(self) -> int:
        return max(self.s_active_decode, self.s_active_prefill)


@dataclass(frozen=True)
class _RepresentationSpec:
    """Metadata needed to reconstruct a b12x repacked representation on the shared staging buffer."""

    rep_cls: type
    quant_mode: str
    layout: Any
    val_cls: type
    field_names: tuple[str, str, str, str]  # (w1, w2, w1s, w2s) attribute names on val_cls
    has_global_scales: bool
    workspace_spec: tuple[tuple[int, ...], torch.dtype] | None
    scalar_meta: dict[str, Any]


@dataclass(frozen=True)
class ExpertSlabLayout:
    """Byte geometry of one 4 KiB-aligned packed 4-tensor b12x FP4 expert slab."""

    b_w1: int
    b_w2: int
    b_w1s: int
    b_w2s: int
    slab_bytes: int
    w1_shape: tuple[int, ...]
    w2_shape: tuple[int, ...]
    w1s_shape: tuple[int, ...]
    w2s_shape: tuple[int, ...]
    w1_dtype: torch.dtype
    w2_dtype: torch.dtype
    w1s_dtype: torch.dtype
    w2s_dtype: torch.dtype
    template_outer_plan: Any
    template_impl_plan: Any
    template_impl_type: type
    template_rep_spec: _RepresentationSpec | None = None


@weight_container(("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas"))
@dataclass(frozen=True)
class OffloadedLayerScales:
    """Tiny resident per-expert FP32 scales kept in VRAM (~8 KiB per layer).

    Carries its MoE layer index and a private back-reference to the bound
    :class:`TieredMoeRuntime` so shared ``PreparedRoutedExperts`` dispatches
    automatically without threading offload handles through recipe layers.
    """

    _is_offloaded_layer_scales: ClassVar[bool] = True

    a1_gscale: torch.Tensor
    w1_alphas: torch.Tensor
    a2_gscale: torch.Tensor
    w2_alphas: torch.Tensor
    num_experts: int
    hidden_size: int
    intermediate_size: int
    layer: int = -1

    @property
    def runtime(self) -> TieredMoeRuntime | None:
        return getattr(self, "_runtime", None)

    def bind_runtime(self, runtime: TieredMoeRuntime) -> None:
        object.__setattr__(self, "_runtime", runtime)


def _verify_extent(path: Path) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != path.stem:
            raise ValueError(f"expert extent digest differs: {path}")


def _publish_extent(directory: Path, payload: bytes | memoryview) -> Path:
    """Share identical bytes across exports without changing any published file."""
    path = directory / (hashlib.sha256(payload).hexdigest() + ".bin")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            temporary = Path(scratch) / "extent"
            temporary.write_bytes(payload)
            os.replace(temporary, path)
            return path
    _verify_extent(path)
    return path


class TieredExpertExtentPacker:
    """Pack each layer into an immutable segment with 4 KiB-aligned expert slabs."""

    _scale_fields = ("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas")

    def __init__(self, config: TieredMoeConfig) -> None:
        self.config = config
        self.extents_dir = Path(config.extents_dir)
        self.extents_dir.mkdir(parents=True, exist_ok=True)
        self.layout: ExpertSlabLayout | None = None
        self.layer_scales: list[OffloadedLayerScales] = []
        self._seg_paths: list[Path] = []
        self._resident_layers: list[fused_moe.PreparedExperts] = []

    def can_reuse_cached_scales(self, layer_idx: int) -> bool:
        """Rank negotiation without checkpoint content identity always selects cold loading."""
        return False

    def _layout_digest(self) -> bytes:
        def encode(value):
            if isinstance(value, type):
                return {"type": [value.__module__, value.__qualname__]}
            if is_dataclass(value):
                return [type(value), {field.name: getattr(value, field.name) for field in fields(value)}]
            if isinstance(value, frozenset):
                return sorted(value)
            if isinstance(value, torch.dtype):
                return str(value)
            raise TypeError(f"unsupported expert layout field: {type(value).__qualname__}")

        assert self.layout is not None
        descriptor = (self.config.num_experts, self.layout)
        return hashlib.sha256(json.dumps(descriptor, default=encode, sort_keys=True, separators=(",", ":")).encode()).digest()

    def _restore_record(self, record, layer_idx, device):
        template = self.layer_scales[0]
        max_size = 96 + 4096 + sum(getattr(template, name).nbytes for name in self._scale_fields)
        with record.open("rb") as stream:
            saved = stream.read(max_size + 1)
        if len(saved) > max_size:
            raise ValueError(f"expert scale record size exceeds layer zero payload and header budget: {record}")
        checksum, body = saved[:32], saved[32:]
        if len(body) <= 64 or hashlib.sha256(record.name.encode() + body).digest() != checksum:
            raise ValueError(f"invalid expert scale record: {record}")
        segment = self.extents_dir / (body[:32].hex() + ".bin")
        if not segment.is_file():
            return None
        if body[32:64] != self._layout_digest():
            raise ValueError(f"expert scale record layout differs: {record}")
        assert self.layout is not None
        if segment.stat().st_size != self.config.num_experts * self.layout.slab_bytes:
            raise ValueError(f"expert segment length differs from staging layout: {segment}")
        _verify_extent(segment)
        saved_tensors = decode_tensors(body[64:])
        if saved_tensors.keys() != set(self._scale_fields) or any(
            tensor.dtype != torch.float32 or tensor.shape != getattr(template, name).shape
            for name, tensor in saved_tensors.items()
        ):
            raise ValueError(f"expert scale tensors differ from layer zero: {record}")
        tensors = {name: persistent_copy(saved_tensors[name].to(device=device)) for name in self._scale_fields}
        for tensor in tensors.values():
            record_numeric_tensor(tensor)
        scales = OffloadedLayerScales(**tensors, num_experts=template.num_experts,
                                      hidden_size=template.hidden_size, intermediate_size=template.intermediate_size,
                                      layer=layer_idx)
        return scales, segment, self.layout

    def _save_record(self, record, scales, segment):
        tensors = {name: getattr(scales, name).detach().cpu().contiguous().clone()
                   for name in self._scale_fields}
        body = bytes.fromhex(segment.stem) + self._layout_digest() + encode_tensors(tensors)
        with tempfile.TemporaryDirectory(dir=self.extents_dir) as scratch:
            temporary = Path(scratch) / "record"
            temporary.write_bytes(hashlib.sha256(record.name.encode() + body).digest() + body)
            os.replace(temporary, record)

    def load_or_ingest(
        self,
        layer_idx: int,
        load_fn: Callable[[], fused_moe.PreparedExperts],
        *,
        device: torch.device,
        source_identity: Callable[[], str | None] | None = None,
    ) -> OffloadedLayerScales:
        """Stream-load the checkpoint scales and packed planes for one layer."""
        self._check_offload_layer(layer_idx)
        identity = source_identity() if layer_idx and source_identity is not None else None
        record = None
        if identity is not None:
            key = hashlib.sha256(bytes.fromhex(identity) + struct.pack("<I", layer_idx)).hexdigest()
            record = self.extents_dir / f"source-v3-{key}.cache"
            if record.is_file():
                restored = self._restore_record(record, layer_idx, device)
                if restored is not None:
                    if source_identity() != identity:
                        raise ValueError("expert source identity changed during restore")
                    return self._commit_layer(*restored)
        with temporary_expert_loading():
            full_experts = load_fn()
        try:
            scales, segment, layout = self._pack_layer(layer_idx, full_experts, device=device)
            if record is not None:
                if source_identity() != identity:
                    raise ValueError("expert source identity changed during packing")
                self._save_record(record, scales, segment)
            return self._commit_layer(scales, segment, layout)
        finally:
            del full_experts
            torch.cuda.empty_cache()

    def ingest_layer(
        self, layer_idx: int, prepared: fused_moe.PreparedExperts, *, device: torch.device,
    ) -> OffloadedLayerScales:
        """Extract resident scales, write packed 4 KiB-aligned slabs for one layer, and let caller free GPU weights."""
        return self._commit_layer(*self._pack_layer(layer_idx, prepared, device=device))

    def _check_offload_layer(self, layer_idx: int) -> None:
        if self._resident_layers:
            raise ValueError("resident and offloaded layers require separate packers")
        if layer_idx != len(self.layer_scales):
            raise ValueError(f"layers must be ingested in order: expected {len(self.layer_scales)}, got {layer_idx}")

    def _pack_layer(
        self, layer_idx: int, prepared: fused_moe.PreparedExperts, *, device: torch.device,
    ) -> tuple[OffloadedLayerScales, Path, ExpertSlabLayout]:
        self._check_offload_layer(layer_idx)
        impl = prepared._impl
        rep_spec: _RepresentationSpec | None = None
        if impl.representation is not None:
            rep = impl.representation
            rep_val = getattr(rep, "value", None)
            field_names: tuple[str, str, str, str] | None = None
            for candidate in (("w13_rp", "w2_rp", "w13_sfb", "w2_sfb"), ("w13", "w2", "w13_scale", "w2_scale")):
                if rep_val is not None and all(hasattr(rep_val, attr) for attr in candidate):
                    field_names = candidate
                    break
            if field_names is None:
                raise ValueError(
                    f"unsupported prepared expert representation {type(rep_val).__name__}; "
                    "expected 4-tensor repacked weights aliasing w1_fp4/w2_fp4/w1_blockscale/w2_blockscale"
                )
            if (
                getattr(rep_val, field_names[0]).data_ptr() != impl.w1_fp4.data_ptr()
                or getattr(rep_val, field_names[1]).data_ptr() != impl.w2_fp4.data_ptr()
                or getattr(rep_val, field_names[2]).data_ptr() != impl.w1_blockscale.data_ptr()
                or getattr(rep_val, field_names[3]).data_ptr() != impl.w2_blockscale.data_ptr()
            ):
                raise ValueError(
                    "repacked expert representation must alias w1_fp4, w2_fp4, w1_blockscale, and w2_blockscale"
                )
            has_global_scales = (
                hasattr(rep_val, "w13_global_scale")
                and hasattr(rep_val, "w2_global_scale")
                and isinstance(rep_val.w13_global_scale, torch.Tensor)
                and isinstance(rep_val.w2_global_scale, torch.Tensor)
            )
            ws = getattr(rep_val, "workspace", None)
            workspace_spec = (tuple(ws.shape), ws.dtype) if isinstance(ws, torch.Tensor) else None
            skip_fields = {*field_names, "num_experts", "w13_global_scale", "w2_global_scale", "workspace"}
            scalar_meta = {
                k: v for k, v in vars(rep_val).items()
                if k not in skip_fields and not isinstance(v, torch.Tensor)
            }
            rep_spec = _RepresentationSpec(
                rep_cls=type(rep),
                quant_mode=rep.quant_mode,
                layout=rep.layout,
                val_cls=type(rep_val),
                field_names=field_names,
                has_global_scales=has_global_scales,
                workspace_spec=workspace_spec,
                scalar_meta=scalar_meta,
            )

        segment, layout = self._pack_planes(layer_idx, prepared, rep_spec)
        scales = OffloadedLayerScales(
            a1_gscale=persistent_copy(impl.a1_gscale.detach().to(device=device, dtype=torch.float32).contiguous()),
            w1_alphas=persistent_copy(impl.w1_alphas.detach().to(device=device, dtype=torch.float32).contiguous()),
            a2_gscale=persistent_copy(impl.a2_gscale.detach().to(device=device, dtype=torch.float32).contiguous()),
            w2_alphas=persistent_copy(impl.w2_alphas.detach().to(device=device, dtype=torch.float32).contiguous()),
            num_experts=prepared.num_experts,
            hidden_size=prepared.hidden_size,
            intermediate_size=prepared.intermediate_size,
            layer=layer_idx,
        )
        for t in (scales.a1_gscale, scales.w1_alphas, scales.a2_gscale, scales.w2_alphas):
            record_numeric_tensor(t)
        return scales, segment, layout

    def _pack_planes(
        self, layer_idx: int, prepared: fused_moe.PreparedExperts,
        rep_spec: _RepresentationSpec | None = None, *, resident: bool = False,
    ) -> tuple[Path, ExpertSlabLayout]:
        impl = prepared._impl
        if (
            impl.nvfp4_csf is not None
            or getattr(impl, "mxfp4_csf", None) is not None
            or getattr(impl, "mxfp4_csf_inline", None) is not None
        ):
            raise ValueError("tiered MoE packer requires unpacked 4-tensor b12x FP4 PreparedExperts (no CSF scales)")

        w1 = impl.w1_fp4.contiguous()
        w2 = impl.w2_fp4.contiguous()
        w1s = impl.w1_blockscale.contiguous()
        w2s = impl.w2_blockscale.contiguous()
        E = int(w1.shape[0])
        if E != self.config.num_experts:
            raise ValueError(f"expert count mismatch at layer {layer_idx}: expected {self.config.num_experts}, got {E}")

        b_w1 = w1[0].numel() * w1.element_size()
        b_w2 = w2[0].numel() * w2.element_size()
        b_w1s = w1s[0].numel() * w1s.element_size()
        b_w2s = w2s[0].numel() * w2s.element_size()
        if any(b % 16 != 0 for b in (b_w1, b_w2, b_w1s, b_w2s)):
            raise ValueError(f"per-expert tensor sizes must be 16-byte aligned: {(b_w1, b_w2, b_w1s, b_w2s)}")
        raw_total = b_w1 + b_w2 + b_w1s + b_w2s
        slab_bytes = _round_up(raw_total, ALIGN_4K)

        layout = ExpertSlabLayout(
            b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s, slab_bytes=slab_bytes,
            w1_shape=tuple(w1.shape[1:]), w2_shape=tuple(w2.shape[1:]),
            w1s_shape=tuple(w1s.shape[1:]), w2s_shape=tuple(w2s.shape[1:]),
            w1_dtype=w1.dtype, w2_dtype=w2.dtype, w1s_dtype=w1s.dtype, w2s_dtype=w2s.dtype,
            template_outer_plan=prepared.plan, template_impl_plan=impl.plan, template_impl_type=type(impl),
            template_rep_spec=rep_spec,
        )
        if self.layout is not None:
            first = self.layout
            if resident:
                if (b_w1, b_w2, b_w1s, b_w2s) != (first.b_w1, first.b_w2, first.b_w1s, first.b_w2s):
                    raise ValueError(f"resident layer {layer_idx} slab geometry differs from layer zero")
            elif layout != first:
                raise ValueError(f"expert layer {layer_idx} differs from the shared staging layout")

        w1_cpu = w1.reshape(-1).view(torch.uint8).reshape(E, b_w1).cpu()
        w2_cpu = w2.reshape(-1).view(torch.uint8).reshape(E, b_w2).cpu()
        w1s_cpu = w1s.reshape(-1).view(torch.uint8).reshape(E, b_w1s).cpu()
        w2s_cpu = w2s.reshape(-1).view(torch.uint8).reshape(E, b_w2s).cpu()
        packed = torch.zeros((E, slab_bytes), dtype=torch.uint8)
        packed[:, 0:b_w1].copy_(w1_cpu)
        packed[:, b_w1 : b_w1 + b_w2].copy_(w2_cpu)
        packed[:, b_w1 + b_w2 : b_w1 + b_w2 + b_w1s].copy_(w1s_cpu)
        packed[:, b_w1 + b_w2 + b_w1s : raw_total].copy_(w2s_cpu)

        segment = _publish_extent(self.extents_dir, memoryview(packed.numpy()))
        return segment, layout

    def _commit_layer(self, scales: OffloadedLayerScales, segment: Path, layout: ExpertSlabLayout) -> OffloadedLayerScales:
        if self.layout is None:
            self.layout = layout
        self.layer_scales.append(scales)
        self._seg_paths.append(segment)
        return scales

    def attach_resident_layer(
        self, layer_idx: int, prepared: fused_moe.PreparedExperts,
    ) -> tuple[int, int]:
        """Bind resident tensors to immutable, byte-verified slabs for strided initialization."""
        if self.layer_scales:
            raise ValueError("resident and offloaded layers require separate packers")
        if layer_idx != len(self._seg_paths):
            raise ValueError(f"resident layers must be attached in order: expected {len(self._seg_paths)}, got {layer_idx}")
        impl = prepared._impl
        if not all(plane.is_contiguous() for plane in (impl.w1_fp4, impl.w2_fp4, impl.w1_blockscale, impl.w2_blockscale)):
            raise ValueError(f"resident routed expert tensors at layer {layer_idx} must be contiguous for strided init")
        segment, layout = self._pack_planes(layer_idx, prepared, resident=True)
        if self.layout is None:
            self.layout = layout
        self._seg_paths.append(segment)
        self._resident_layers.append(prepared)
        return layer_idx, 0

    def build_strided_initializers(self, *, channel_name: str = "tiered_moe") -> tuple[Any, ...]:
        """Build one StridedInitializerSpec per attached resident layer referencing finalized slab files."""
        from ignition.preparation.execution import StridedFieldSpec, StridedInitializerSpec

        if not self._resident_layers:
            return ()
        _dir_path, seg_paths, layout = self.finalize()
        E = self.config.num_experts
        b_w1, b_w2, b_w1s, b_w2s = layout.b_w1, layout.b_w2, layout.b_w1s, layout.b_w2s
        specs: list[StridedInitializerSpec] = []
        for layer_idx, prepared in enumerate(self._resident_layers):
            impl = prepared._impl
            w1, w2, w1s, w2s = impl.w1_fp4, impl.w2_fp4, impl.w1_blockscale, impl.w2_blockscale
            if not (w1.is_contiguous() and w2.is_contiguous() and w1s.is_contiguous() and w2s.is_contiguous()):
                raise ValueError(f"resident layer {layer_idx} expert tensors became non-contiguous before export")
            if (
                int(w1.shape[0]) != E
                or w1[0].numel() * w1.element_size() != b_w1
                or w2[0].numel() * w2.element_size() != b_w2
                or w1s[0].numel() * w1s.element_size() != b_w1s
                or w2s[0].numel() * w2s.element_size() != b_w2s
            ):
                raise ValueError(f"resident layer {layer_idx} expert tensor geometry changed before export")
            fields = (
                StridedFieldSpec(address=int(w1.data_ptr()), destination_stride=b_w1, source_offset=0, nbytes=b_w1),
                StridedFieldSpec(address=int(w2.data_ptr()), destination_stride=b_w2, source_offset=b_w1, nbytes=b_w2),
                StridedFieldSpec(
                    address=int(w1s.data_ptr()),
                    destination_stride=b_w1s,
                    source_offset=b_w1 + b_w2,
                    nbytes=b_w1s,
                ),
                StridedFieldSpec(
                    address=int(w2s.data_ptr()),
                    destination_stride=b_w2s,
                    source_offset=b_w1 + b_w2 + b_w1s,
                    nbytes=b_w2s,
                ),
            )
            specs.append(
                StridedInitializerSpec(
                    source_path=str(seg_paths[layer_idx].resolve()),
                    source_offset=0,
                    record_stride=layout.slab_bytes,
                    record_count=E,
                    fields=fields,
                    payload_name=f"extents-{channel_name}-seg-{layer_idx}",
                )
            )
        return tuple(specs)

    def finalize(self) -> tuple[Path, tuple[Path, ...], ExpertSlabLayout]:
        """Publish the packed 24-byte little-endian directory for these segments."""
        if self.layout is None or len(self._seg_paths) != self.config.num_layers:
            raise RuntimeError(f"expected {self.config.num_layers} ingested layers, found {len(self._seg_paths)}")
        size = self.layout.slab_bytes
        directory = b"".join(struct.pack("<IIQQ", layer, 0, expert * size, size)
                             for layer in range(self.config.num_layers) for expert in range(self.config.num_experts))
        return _publish_extent(self.extents_dir, directory), tuple(self._seg_paths), self.layout
