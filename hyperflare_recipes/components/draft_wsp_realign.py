# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fit and fold draft-only projections before block-16 NVFP4 packing.

Use paired rows at the actual linear input, after any normalization. Fit each
auxiliary tap separately for a split fc, or fit the concatenated input for a
joint fc. For an embedding/hidden eh_proj, transform just the hidden columns.
Never replace a shared target norm or lm_head with the draft copy.

The results are temporary dense weights, not runtime adapters. Fold alignment
first, then smooth with the original quantized-target activations. Only the
existing norm and packed projection belong in the prepared model. The folds
are algebraic identities for the explicit map, not a guarantee of recovering
reference states or preserving logits through rounding and quantization.
"""

import math

import torch


def _check(value: torch.Tensor, name: str, ndim: int = 2) -> None:
    if (
        value.ndim != ndim
        or not value.numel()
        or value.dtype
        not in (torch.bfloat16, torch.float16, torch.float32, torch.float64)
    ):
        raise ValueError(f"{name} must be a nonempty rank-{ndim} floating-point tensor")
    # Avoid a vocabulary-sized boolean temporary for a head or its folded copy.
    low, high = torch.aminmax(value)
    if not (low.isfinite() & high.isfinite()):
        raise ValueError(f"{name} must be finite")


@torch.no_grad()
def fit_wsp_alignment(
    quantized: torch.Tensor,
    reference: torch.Tensor,
    *,
    ridge: float,
    orthogonal: bool = False,
) -> torch.Tensor:
    """Fit the FP64 row map A from dequantized target X to reference Y.

    Minimize ||X A - Y||_F^2 / rows + ridge * ||A - I||_F^2. The identity
    prior leaves unobserved directions unchanged in the unconstrained fit.
    With zero ridge, use the minimum-norm correction at numerical rank.
    With orthogonal=True, solve the same objective subject to A.T A = I
    (orthogonal Procrustes, including reflections). A singular cross moment
    can admit multiple orthogonal optima.
    """
    if not math.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be finite and nonnegative")
    _check(quantized, "quantized states")
    _check(reference, "reference states")
    if quantized.shape != reference.shape or quantized.device != reference.device:
        raise ValueError(
            "paired states must have the same [rows, channels] shape and device"
        )

    x, y = quantized.double(), reference.double()
    penalty = ridge * x.shape[0]
    if orthogonal:
        moment = x.T @ y
        moment.diagonal().add_(penalty)
        u, _, vh = torch.linalg.svd(moment, full_matrices=False)
        alignment = u @ vh
    else:
        # Solve for A - I without squaring the condition number in X.T @ X.
        u, singular, vh = torch.linalg.svd(x, full_matrices=False)
        if penalty:
            gain = singular / (singular.square() + penalty)
        else:
            cutoff = singular[0] * max(x.shape) * torch.finfo(x.dtype).eps
            gain = torch.where(singular > cutoff, singular.reciprocal(), 0.0)
        alignment = vh.T @ (gain[:, None] * (u.T @ (y - x)))
        alignment.diagonal().add_(1)
    _check(alignment, "alignment")
    return alignment


@torch.no_grad()
def fold_wsp_alignment(weight: torch.Tensor, alignment: torch.Tensor) -> torch.Tensor:
    """Return W A.T so linear(X, W A.T) computes linear(X A, W) before rounding.

    Pass a column slice for one tap or hidden branch. The contiguous result
    retains the weight dtype. Use FP32 inputs to defer BF16 rounding across folds.
    """
    _check(weight, "weight")
    _check(alignment, "alignment")
    if (
        alignment.shape != (weight.size(1), weight.size(1))
        or alignment.device != weight.device
    ):
        raise ValueError(
            "alignment must be square on the weight input channels and device"
        )
    result = torch.empty_like(weight, memory_format=torch.contiguous_format)
    transposed = alignment.double().T
    for start in range(0, weight.size(0), 1024):
        rows = slice(start, start + 1024)
        result[rows].copy_(weight[rows].double() @ transposed)
    _check(result, "folded weight")
    return result


def _channel_max(value: torch.Tensor) -> torch.Tensor:
    low, high = torch.aminmax(value, dim=0)
    return torch.maximum(-low, high).double()


@torch.no_grad()
def fold_smoothquant(
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    activations: torch.Tensor,
    *,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Balance a bias-free multiplicative norm and its direct linear consumer.

    X contains calibration rows after the norm gain, before alignment. For
    s = max(abs(X))**alpha / max(abs(W))**(1-alpha) per input channel,
    return (gain / s, W * s) in the original dtypes. Leave channels with a
    maximum at or below the draft packer's 1e-8 floor alone. Use all consumer
    rows together before sharding so a shared gain has a single compensation.
    A downstream norm cannot compensate an upstream projection.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    _check(norm_weight, "norm weight", 1)
    _check(weight, "weight")
    _check(activations, "activations")
    if not (
        norm_weight.numel() == weight.size(1) == activations.size(1)
        and norm_weight.device == weight.device == activations.device
    ):
        raise ValueError(
            "norm, weight and activations must share input channels and device"
        )

    x, w = _channel_max(activations), _channel_max(weight)
    active = (x > 1e-8) & (w > 1e-8)
    scale = torch.ones_like(x)
    scale[active] = x[active].pow(alpha) / w[active].pow(1 - alpha)
    gain = (norm_weight / scale).to(norm_weight.dtype)
    result = torch.empty_like(weight, memory_format=torch.contiguous_format)
    torch.mul(weight, scale, out=result)
    _check(gain, "folded norm weight", 1)
    _check(result, "folded weight")
    return gain, result
