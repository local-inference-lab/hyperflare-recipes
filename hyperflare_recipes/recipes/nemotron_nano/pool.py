# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Mamba continuations and paged FP8 key/value histories for the dense Nano model."""

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from hyperflare_recipes.components.recurrent import DeltaState
from ignition.components.state import StateLayout

from .config import PAGE_TOKENS, ModelConfig


def page_specs(config: ModelConfig):
    """Yield (name, shape) for each attention page region."""
    width = config.raw["num_key_value_heads"] * config.raw["head_dim"]
    for index, kind in enumerate(config.layers):
        if kind == "*":
            for field in ("key", "value"):
                yield f"layer{index}.{field}", (PAGE_TOKENS * width,)


def page_bytes(config: ModelConfig) -> int:
    """Total bytes per logical page across all attention layers."""
    return sum(shape[0] for _, shape in page_specs(config))


def continuation_layout(config: ModelConfig) -> StateLayout:
    """Build the per-row state layout: Mamba convolution + recurrent, KV pages, metadata."""
    c, regions = config.raw, []
    padded_dim = config.padded_mamba_head_dim
    for index, kind in enumerate(config.layers):
        if kind == "M":
            columns = c["conv_kernel"] - 1
            regions.extend((
                (f"layer{index}.convolution", (config.convolution_width, columns), torch.bfloat16),
                (f"layer{index}.recurrent", (c["mamba_num_heads"], padded_dim, c["ssm_state_size"]), torch.bfloat16)))
    regions.extend((name, shape, torch.uint8) for name, shape in page_specs(config))
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64)))
    return StateLayout.from_specs(regions)


class ContinuationPool(PagedStateStorage):
    """Per-request Mamba state and paged FP8 KV caches for the dense Nano model."""

    @classmethod
    def for_model(cls, config: ModelConfig, slots, pages, device, **kwargs):
        return cls.allocate(continuation_layout(config), page_specs(config), slots, pages, device, **kwargs)

    def recurrent(self, layer):
        """Return the DeltaState (convolution + recurrent) for a Mamba layer."""
        return DeltaState(
            self.reserved_region(f"layer{layer}.convolution"),
            self.reserved_region(f"layer{layer}.recurrent"))

    def attention(self, layer, config):
        """Return (key_cache, value_cache) FP8 views for an attention layer."""
        c = config.raw
        return tuple(
            self.pages[f"layer{layer}.{field}"].view(torch.float8_e4m3fn).view(
                -1, PAGE_TOKENS, c["num_key_value_heads"], c["head_dim"])
            for field in ("key", "value"))
