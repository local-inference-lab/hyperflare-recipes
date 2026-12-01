# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vocabulary-parallel Inkling 2 embedding rows and softcapped logits of one rank.

Each rank holds `width` consecutive rows of the padded 201024-row embedding and
unembedding tables, starting at `rank * width`; rows past the table are zero.
The embedding contributes a token's row on the rank that holds it and zero
elsewhere, so the cross-rank sum is the row exactly. Logits project the final
normalized hidden state in FP32, apply `softcap * tanh(x / softcap)` and are
`-inf` at IDs from the valid vocabulary size on.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from torch.fx.experimental.proxy_tensor import get_proxy_mode
from hyperflare_recipes.components.linear import UnquantizedProjection
from ignition.preparation.triton import launch_triton, prepare_triton


@triton.jit
def _softcap_mask_kernel(
    In, ValidCols, Out,
    WIDTH: tl.constexpr, SOFTCAP: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = col < WIDTH
    off = row * WIDTH + col
    x = tl.load(In + off, mask=in_bounds, other=0.0).to(tl.float32)
    capped = SOFTCAP * tl.extra.cuda.libdevice.tanh(x / SOFTCAP)
    valid = tl.load(ValidCols + col, mask=in_bounds, other=False)
    tl.store(Out + off, tl.where(valid, capped, -float("inf")), mask=in_bounds)


def embedding_rows(table, ids, first):
    """This rank's embedding rows of `ids`, zero for IDs another rank holds and for padded rows (`ids < 0`).

    `first` is the token ID of the rank's first table row, `rank * width`; compiled
    forwards pass it as a device tensor so that every rank binds the same code.
    """
    width = table.shape[0]
    local = ids - first
    inside = (local >= 0) & (local < width)
    return torch.where(inside[:, None], table[local.clamp(0, width - 1)], 0)


class PreparedLogits:
    """FP32 logits of this rank's vocabulary columns with the softcap and the valid-vocabulary mask."""

    def __init__(self, weight, text, rank, *, tokens, session, name, examples=None):
        from ignition.preparation.examples import declaration_tensor

        examples = {} if examples is None else examples
        device = weight.device
        width = weight.shape[0]
        source = declaration_tensor(examples, "inkling.logits.source", (tokens, text.hidden), torch.bfloat16, device)
        raw_output = declaration_tensor(examples, "inkling.logits.local", (tokens, width), torch.float32, device)
        self.projection = UnquantizedProjection(source, weight, raw_output, session=session,
                                                name=f"{name}.projection").functional(session=session)
        self.softcap = text.softcap
        # Rank-dependent values are device data, so every rank binds the same compiled code.
        self.valid_columns = rank * width + torch.arange(width, device=device) < text.valid_vocabulary
        self.tokens, self.width = tokens, width
        self._use_fused_softcap = device.type == "cuda"
        self._softcap_compiled = None
        if self._use_fused_softcap:
            block = 1024
            self._softcap_grid = (tokens, triton.cdiv(self.width, block), 1)
            self._softcap_opts = dict(WIDTH=self.width, SOFTCAP=float(self.softcap), BLOCK=block, num_warps=8, enable_fp_fusion=False)
            out_ex = declaration_tensor(examples, "inkling.logits.capped", (tokens, self.width), torch.float32, device)
            self._softcap_compiled = prepare_triton(
                _softcap_mask_kernel, (raw_output, self.valid_columns, out_ex),
                self._softcap_grid, **self._softcap_opts,
            ).compiled

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.endswith("_compiled")}

    def __call__(self, hidden):
        logits = self.projection(hidden)
        if self._use_fused_softcap:
            out = torch.empty((self.tokens, self.width), dtype=torch.float32, device=logits.device)
            compiled = None if torch.compiler.is_compiling() or get_proxy_mode() is not None else self._softcap_compiled
            launch_triton(
                _softcap_mask_kernel, compiled,
                (logits, self.valid_columns, out),
                self._softcap_grid, **self._softcap_opts,
            )
            return out
        capped = self.softcap * torch.tanh(logits.float() / self.softcap)
        return torch.where(self.valid_columns, capped, float("-inf"))
