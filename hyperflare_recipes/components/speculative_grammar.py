# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-position speculative grammar mask buffers and feature-detection helpers.

Provides the device buffer container and runtime feature detection for optional
per-position speculative grammar inputs (``SPECULATIVE_GRAMMAR_MASK`` and
``SPECULATIVE_GRAMMAR_COUNT``). When host contract support is absent from
``ignition``, recipes leave their buffers, graph signatures, and cache
identities unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.preparation import contract as contract_lib
from ignition.preparation import runtime_core_pb2 as default_proto

SPECULATIVE_GRAMMAR_MASK_BUFFER = "speculative_grammar_mask"
SPECULATIVE_GRAMMAR_COUNT_BUFFER = "speculative_grammar_count"


def supports_speculative_grammar_masks() -> bool:
    """Return whether ``ignition`` exposes both proto enums and speculative upload bindings."""
    if not (hasattr(default_proto, "SPECULATIVE_GRAMMAR_MASK") and hasattr(default_proto, "SPECULATIVE_GRAMMAR_COUNT")):
        return False
    spec_inputs = contract_lib.text_inputs("speculative")
    return SPECULATIVE_GRAMMAR_MASK_BUFFER in spec_inputs and SPECULATIVE_GRAMMAR_COUNT_BUFFER in spec_inputs


def grammar_mask_words(vocab_size: int) -> int:
    """Return the number of 32-bit bitmask words required for ``vocab_size`` tokens."""
    if type(vocab_size) is not int or vocab_size < 1:
        raise ValueError("vocab_size must be a positive integer")
    return (vocab_size + 31) // 32


@dataclass(frozen=True)
class SpeculativeGrammarBuffers:
    """Device-resident per-slot, per-position grammar masks and valid row counts.

    ``mask`` has shape ``[capacity, positions, ceil(vocab_size / 32)]`` (int32),
    initialized to ``-1`` (all bits set). ``count`` has shape ``[capacity]`` (int32),
    initialized to ``0`` (fail-closed until the host writes per-slot valid counts).
    Rows at ``position >= count[slot]`` are undefined when grammar is enabled and
    must not be read by device kernels.
    """

    mask: torch.Tensor
    count: torch.Tensor

    @classmethod
    def allocate(cls, capacity: int, positions: int, vocab_size: int, device) -> SpeculativeGrammarBuffers:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("speculative grammar capacity must be a positive integer")
        if type(positions) is not int or not 1 <= positions < (1 << 31):
            raise ValueError("speculative grammar positions must be a positive Int32 count")
        words = grammar_mask_words(vocab_size)
        mask = torch.full((capacity, positions, words), -1, dtype=torch.int32, device=device)
        count = torch.zeros((capacity,), dtype=torch.int32, device=device)
        return cls(mask=mask, count=count)

    @property
    def capacity(self) -> int:
        return int(self.mask.shape[0])

    @property
    def positions(self) -> int:
        return int(self.mask.shape[1])

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            SPECULATIVE_GRAMMAR_MASK_BUFFER: self.mask,
            SPECULATIVE_GRAMMAR_COUNT_BUFFER: self.count,
        }

    def input_names(self) -> tuple[str, str]:
        return (SPECULATIVE_GRAMMAR_MASK_BUFFER, SPECULATIVE_GRAMMAR_COUNT_BUFFER)

    def target_kwargs(self) -> dict[str, torch.Tensor]:
        return {
            "grammar_masks": self.mask,
            "grammar_mask_count": self.count,
        }
