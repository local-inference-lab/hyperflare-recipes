# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Estimate future expert scores from the residual stream and observed routes.

This is a training-free pre-gating heuristic, not a learned gate. It produces
scores in the direct predictor's scratch layout. It neither issues transfers
nor replaces the direct fork, which computes its own scores.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.tiered_moe.packer import MAX_SUPPORTED_EXPERTS, ROUTER_SCORE_MODES
from ignition.preparation.persistent import persistent_empty, persistent_zeros


@dataclass(frozen=True)
class PreGatedWorkspace:
    """One fixed decode capacity. Serialize reuse through the last score reader."""

    logits: torch.Tensor
    hidden: torch.Tensor
    squares: torch.Tensor
    scale: torch.Tensor
    inactive: torch.Tensor
    safe_ids: torch.Tensor
    invalid: torch.Tensor
    weights: torch.Tensor
    destinations: torch.Tensor
    contributions: torch.Tensor


def _activate(scores: torch.Tensor, mode: str, bias: torch.Tensor | None) -> None:
    # Direct prefetch ranks raw logits for softmax routers.
    if mode == "softmax":
        return
    if mode == "sigmoid":
        scores.sigmoid_()
    else:
        torch.ops.aten.softplus.out(scores, out=scores)
        scores.sqrt_()
    if bias is not None:
        scores.add_(bias)


class PreGatedRoutingPredictor:
    """Prepare two sparse conditional distributions over future experts.

    Supply unpacked router rows [E, H] and RMSNorm channel gains [H] in
    routed-layer order. Each horizon stores [L, E, top_m] destinations and
    probabilities. The prior is a softmax over the largest router-row cosines.
    Optional aligned calibration traces are either global expert IDs [L, N, K]
    or pre-norm hidden states [L, N, H]. Each observed source route contributes
    one count split among its K future routes. The prior counts as one sample;
    retain and renormalize the largest top_m posterior masses.

    The target gains are folded into FP32 predictor projections, not into the
    model weights. Keep the predictor, borrowed biases and workspace alive
    through replay. Use separate workspaces for concurrent predictions.
    """

    @torch.no_grad()
    def __init__(
        self,
        router_weights: Sequence[torch.Tensor],
        norm_weights: Sequence[torch.Tensor],
        *,
        top_k: int,
        top_m: int,
        k_dma: int,
        k_nvme: int,
        alpha: float,
        eps: float = 1e-6,
        router_score_mode: str = "softmax",
        router_biases: Sequence[torch.Tensor | None] | None = None,
        calibration_ids: torch.Tensor | None = None,
        calibration_hidden: torch.Tensor | None = None,
    ) -> None:
        layers = len(router_weights)
        if layers < 2 or len(norm_weights) != layers or router_weights[0].ndim != 2:
            raise ValueError("expected router matrices and RMSNorm gains for at least two layers")
        experts, width = router_weights[0].shape
        device = router_weights[0].device
        if not 1 <= experts <= MAX_SUPPORTED_EXPERTS or width < 1:
            raise ValueError("invalid router expert count or hidden width")
        if any(type(x) is not int or not 1 <= x <= experts for x in (top_k, top_m)):
            raise ValueError("top_k and top_m must be integers in [1, num_experts]")
        if type(k_dma) is not int or k_dma < 1 or type(k_nvme) is not int or k_nvme < 2:
            raise ValueError("lookahead requires integer k_dma >= 1 and k_nvme >= 2")
        if not math.isfinite(alpha) or alpha < 0 or not math.isfinite(eps) or eps <= 0:
            raise ValueError("expected finite alpha >= 0 and eps > 0")
        if router_score_mode not in ROUTER_SCORE_MODES:
            raise ValueError(f"unsupported router score mode {router_score_mode!r}")
        self.biases = (None,) * layers if router_biases is None else tuple(router_biases)
        if len(self.biases) != layers:
            raise ValueError("expected one optional bias per layer")
        for router, gain, bias in zip(router_weights, norm_weights, self.biases, strict=True):
            if router.shape != (experts, width) or gain.shape != (width,) or any(
                t.device != device or t.dtype not in (torch.bfloat16, torch.float32) for t in (router, gain)
            ):
                raise ValueError("expected colocated BF16 or FP32 routers [E, H] and gains [H]")
            if bias is not None and (bias.shape != (experts,) or bias.device != device or bias.dtype != torch.float32):
                raise ValueError("expected colocated FP32 router biases [E]")

        if calibration_hidden is not None:
            if calibration_ids is not None:
                raise ValueError("supply either calibration_hidden or calibration_ids, not both")
            h = calibration_hidden
            if (h.ndim != 3 or h.shape[0] != layers or h.shape[2] != width or h.device != device
                    or h.dtype not in (torch.float32, torch.bfloat16)):
                raise ValueError("expected colocated BF16 or FP32 calibration_hidden [L, N, H]")
            calibration_ids = torch.empty((layers, h.shape[1], top_k), dtype=torch.long, device=device)
            for i in range(layers):
                x = F.rms_norm(h[i].float(), (width,), norm_weights[i].float(), eps)
                scores = x @ router_weights[i].float().T
                _activate(scores, router_score_mode, self.biases[i])
                calibration_ids[i].copy_(scores.topk(top_k).indices)
        if calibration_ids is not None:
            ids = calibration_ids
            if (ids.ndim != 3 or ids.shape[0] != layers or ids.shape[1] == 0 or ids.shape[2] != top_k
                    or ids.device != device or ids.dtype not in (torch.int32, torch.int64)
                    or ids.min() < 0 or ids.max() >= experts):
                raise ValueError("expected colocated calibration_ids [L, N, K] in [0, num_experts)")
            calibration_ids = ids.long()

        self.top_k, self.top_m = top_k, top_m
        self.mode = router_score_mode
        # Match TieredMoeRuntime.horizons_for_layer: only DMA shortens at the tail.
        self.targets = tuple(
            (i + k_dma if i + k_dma < layers else (i + 1 if i + 1 < layers else -1),
             i + k_nvme if i + k_nvme < layers else -1)
            for i in range(layers)
        )
        self.projections = persistent_empty((layers - 1, experts, width), torch.float32, device)
        shape = (2, layers, experts, top_m)
        self.transition_ids = persistent_zeros(shape, torch.long, device)
        self.transition_probs = persistent_zeros(shape, torch.float32, device)
        for i in range(layers - 1):
            torch.mul(router_weights[i + 1].float(), norm_weights[i + 1].float(), out=self.projections[i])
            source = F.normalize(router_weights[i].float(), dim=1)
            for plane, target in enumerate(self.targets[i]):
                if target < 0:
                    continue
                affinity = source @ F.normalize(router_weights[target].float(), dim=1).T
                values, indices = affinity.topk(top_m)
                probs = values.softmax(dim=1)
                if calibration_ids is not None:
                    pairs = calibration_ids[i, :, :, None] * experts + calibration_ids[target, :, None, :]
                    counts = torch.bincount(pairs.flatten(), minlength=experts * experts)
                    mass = counts.view(experts, experts).float().div_(top_k)
                    mass.scatter_add_(1, indices, probs)
                    probs, indices = mass.topk(top_m)
                    probs.div_(probs.sum(dim=1, keepdim=True))
                self.transition_ids[plane, i].copy_(indices)
                self.transition_probs[plane, i].copy_(probs)

        # Tensor constants avoid scalar dtype conversions during scoring.
        self.inv_width = persistent_empty((1,), torch.float32, device).fill_(1 / width)
        self.eps = persistent_empty((1,), torch.float32, device).fill_(eps)
        self.alpha = persistent_empty((1,), torch.float32, device).fill_(alpha)
        self.rows = persistent_empty((8,), torch.int32, device)
        torch.arange(8, out=self.rows)

    def workspace(self, tokens: int, *, logits_scratch: torch.Tensor | None = None) -> PreGatedWorkspace:
        """Allocate disposable scratch, optionally borrowing the direct predictor's score buffer."""
        if type(tokens) is not int or not 1 <= tokens <= 8:
            raise ValueError("direct prediction requires 1 to 8 token slots")
        _, experts, width = self.projections.shape
        device = self.projections.device
        if logits_scratch is None:
            logits_scratch = self.projections.new_empty(2 * 8 * experts)
        elif (logits_scratch.device != device or logits_scratch.dtype != torch.float32
              or not logits_scratch.is_contiguous() or logits_scratch.numel() < 2 * 8 * experts):
            raise ValueError("expected contiguous FP32 logits_scratch with at least 2 * 8 * E elements")
        routes = (tokens, self.top_k)
        edges = (tokens * self.top_k, self.top_m)
        return PreGatedWorkspace(
            logits=logits_scratch.view(-1)[:2 * 8 * experts].view(2, 8, experts),
            hidden=self.projections.new_empty((tokens, width)),
            squares=self.projections.new_empty((tokens, width)),
            scale=self.projections.new_empty((tokens, 1)),
            inactive=torch.empty(tokens, dtype=torch.bool, device=device),
            safe_ids=torch.empty(routes, dtype=torch.int32, device=device),
            invalid=torch.empty(routes, dtype=torch.bool, device=device),
            weights=self.projections.new_empty(routes),
            destinations=torch.empty(edges, dtype=torch.long, device=device),
            contributions=self.projections.new_empty(edges),
        )

    @torch.no_grad()
    def __call__(
        self,
        layer: int,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        workspace: PreGatedWorkspace,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Write [DMA, NVMe] scores [2, 8, E], with -inf for inactive rows and absent targets.

        Feed pre-norm hidden states and global routes, not remapped slot IDs.
        Invalid route IDs contribute no mass. Use a static layer per capture.
        """
        w = workspace
        tokens = w.hidden.shape[0]
        _, experts, width = self.projections.shape
        device = self.projections.device
        if not 0 <= layer < len(self.targets):
            raise ValueError("layer outside the routed stack")
        if (w.hidden.shape[1] != width or w.logits.shape[2] != experts or w.logits.device != device
                or w.safe_ids.shape[1] != self.top_k or w.destinations.shape[1] != self.top_m):
            raise ValueError("workspace does not match predictor geometry")
        if hidden.shape != w.hidden.shape or hidden.dtype not in (torch.bfloat16, torch.float32) or hidden.device != device:
            raise ValueError("expected colocated BF16 or FP32 hidden [T, H]")
        if (ids.shape != w.safe_ids.shape or weights.shape != ids.shape or ids.dtype != torch.int32
                or weights.dtype != torch.float32 or ids.device != device or weights.device != device):
            raise ValueError("expected colocated int32 route IDs and FP32 weights [T, K]")
        if num_valid_tokens is not None:
            if num_valid_tokens.numel() != 1 or num_valid_tokens.dtype != torch.int32 or num_valid_tokens.device != device:
                raise ValueError("num_valid_tokens must be a colocated int32 scalar")
            torch.ge(self.rows[:tokens], num_valid_tokens.view(1), out=w.inactive)

        if self.targets[layer] == (-1, -1):
            return w.logits.fill_(-torch.inf)
        w.hidden.copy_(hidden)
        torch.mul(w.hidden, w.hidden, out=w.squares)
        torch.sum(w.squares, dim=1, keepdim=True, out=w.scale)
        w.scale.mul_(self.inv_width).add_(self.eps).rsqrt_()
        w.hidden.mul_(w.scale)
        torch.clamp(ids, 0, experts - 1, out=w.safe_ids)
        torch.ne(ids, w.safe_ids, out=w.invalid)
        w.weights.copy_(weights).masked_fill_(w.invalid, 0).mul_(self.alpha)
        flat_ids = w.safe_ids.view(-1)
        for plane, target in enumerate(self.targets[layer]):
            if target < 0:
                w.logits[plane].fill_(-torch.inf)
                continue
            w.logits[plane, tokens:].fill_(-torch.inf)
            scores = w.logits[plane, :tokens]
            torch.mm(w.hidden, self.projections[target - 1].T, out=scores)
            _activate(scores, self.mode, self.biases[target])
            torch.index_select(self.transition_ids[plane, layer], 0, flat_ids, out=w.destinations)
            torch.index_select(self.transition_probs[plane, layer], 0, flat_ids, out=w.contributions)
            w.contributions.mul_(w.weights.view(-1, 1))
            scores.scatter_add_(1, w.destinations.view(tokens, -1), w.contributions.view(tokens, -1))
            if num_valid_tokens is not None:
                scores.masked_fill_(w.inactive[:, None], -torch.inf)
        return w.logits
