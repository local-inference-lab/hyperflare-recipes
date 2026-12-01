# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-Nano NVFP4 checkpoint loading."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader
from ignition.preparation.persistent import persistent_copy, allocated_tensor_bytes

from .config import ModelConfig

PREFIX = "backbone"


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: object
    layers: tuple[dict, ...]
    allocated_bytes: int
    draft: object = None

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None):
        before = allocated_tensor_bytes(device)
        with NanoWeightLoader(manifest, device, shard=shard, progress=progress) as loader:
            config = loader.config
            embedding, norm = loader.load_tensors((
                f"{PREFIX}.embeddings.weight",
                f"{PREFIX}.norm_f.weight",
            ))
            if embedding.dtype != torch.bfloat16 or embedding.shape != (config.vocabulary, config.hidden):
                raise ValueError("nemotron_nano requires a BF16 embedding matching the configured vocabulary")
            head = loader.load_linear("lm_head")
            layers = tuple(loader.load_layer(i) for i in range(len(config.layers)))
        return cls(config, shard, embedding, norm, head, layers,
                   allocated_tensor_bytes(device) - before)


class NanoWeightLoader(DirectWeightLoader):
    def __init__(self, manifest, device, *, shard, progress=None, prefixes=None):
        super().__init__(manifest, device, prefixes=prefixes, progress=progress)
        self.config = ModelConfig.load(manifest.snapshot)
        self.shard = shard
        self.config.validate_shard(shard)

    @property
    def quantization(self):
        """Synthesize NVFP4 layer map from tensor names (no quantization_config in config.json)."""
        if not hasattr(self, "_quant_map"):
            entry = {"quant_algo": "NVFP4", "group_size": 16, "weight_block_size": [1, 16]}
            self._quant_map = {
                name[:-len(".weight_scale_2")]: dict(entry)
                for name in self.manifest.tensors
                if name.endswith(".weight_scale_2")
            }
        return self._quant_map

    def _selected_names(self):
        return {name for name in super()._selected_names()
                if name.startswith("backbone.") or name == "lm_head.weight"}

    def load_layer(self, index):
        c = self.config.raw
        prefix = f"{PREFIX}.layers.{index}"
        mixer = prefix + ".mixer"
        result = dict(norm=self.load_tensor(prefix + ".norm.weight"))
        kind = self.config.layers[index]

        if kind == "M":  # Mamba
            a = self.load_tensor(mixer + ".A_log", dtype=torch.float32, temporary=True)
            d, bias, convolution, conv_bias, norm = self.load_tensors(tuple(
                mixer + "." + suffix
                for suffix in ("D", "dt_bias", "conv1d.weight", "conv1d.bias", "norm.weight")))
            heads, channels = c["mamba_num_heads"], self.config.convolution_width
            if (a.shape != (heads,) or d.shape != (heads,) or bias.shape != (heads,)
                    or convolution.shape != (channels, 1, c["conv_kernel"])
                    or conv_bias.shape != (channels,) or norm.shape != (self.config.mamba_width,)):
                raise ValueError(f"{mixer}: Mamba parameter geometry differs from configuration")
            result.update(
                input=self.load_linear(mixer + ".in_proj"),
                output=self.load_linear(mixer + ".out_proj"),
                A=persistent_copy(-a.exp()), D=d,
                dt_bias=bias, convolution=convolution.squeeze(1),
                convolution_bias=conv_bias, output_norm=norm)

        elif kind == "*":  # Attention
            result.update(
                qkv=self.load_linear_group(tuple(
                    mixer + "." + name
                    for name in ("q_proj", "k_proj", "v_proj"))),
                output=self.load_linear(mixer + ".o_proj"))

        elif kind == "-":  # Dense MLP
            result.update(
                up=self.load_linear(mixer + ".up_proj"),
                down=self.load_linear(mixer + ".down_proj"))

        return result
