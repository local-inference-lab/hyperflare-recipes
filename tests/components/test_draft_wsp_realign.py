# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU calibration, projection equivalence and held-out synthetic W4A16 logits."""

import math
from statistics import mean, median

import pytest
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from hyperflare_recipes.components.draft_wsp_realign import (
    fit_wsp_alignment,
    fold_smoothquant,
    fold_wsp_alignment,
)


def _relative_l2(actual, expected):
    return ((actual - expected).norm() / expected.norm()).item()


@pytest.mark.parametrize("ridge", [0.0, 0.125])
def test_rank_deficient_ridge_matches_augmented_least_squares(ridge):
    x = torch.tensor([[1, 2, 0, 1], [2, 4, 0, 2], [3, 1, 0, 3]], dtype=torch.float64)
    y = torch.tensor([[2, 3, 1, 0], [0, 1, 4, 3], [1, 1, 3, 2]], dtype=x.dtype)
    identity = torch.eye(4, dtype=x.dtype)
    augmented = torch.cat((x, math.sqrt(len(x) * ridge) * identity))
    residual = torch.cat((y - x, torch.zeros_like(identity)))
    expected = (
        identity + torch.linalg.lstsq(augmented, residual, driver="gelsd").solution
    )
    result = fit_wsp_alignment(x, y, ridge=ridge)
    torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(result[2], identity[2])
    torch.testing.assert_close(fit_wsp_alignment(x * 0, y, ridge=ridge), identity)


def test_ill_conditioned_and_unobserved_channels():
    x = torch.diag(torch.tensor([1.0, 1e-10, 0.0], dtype=torch.float64))
    result = fit_wsp_alignment(x, 2 * x, ridge=1e-20)
    expected = torch.diag(torch.tensor([2.0, 1.25, 1.0], dtype=x.dtype))
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("ridge", [0.0, 0.25])
def test_procrustes_attains_trace_bound(ridge):
    x = torch.tensor([[1, 0, 0], [0, 2, 0], [1, 2, 0]], dtype=torch.bfloat16)
    y = torch.tensor([[0, 1, 1], [-2, 0, 0], [-2, 1, 1]], dtype=x.dtype)
    result = fit_wsp_alignment(x, y, ridge=ridge, orthogonal=True)
    identity = torch.eye(3, dtype=torch.float64)
    moment = x.double().T @ y.double() + ridge * len(x) * identity
    torch.testing.assert_close(result.T @ result, identity)
    torch.testing.assert_close(
        (result * moment).sum(), torch.linalg.svdvals(moment).sum()
    )


@pytest.mark.parametrize("taps", [3, 5])
def test_concatenated_fc_matches_accumulated_taps(taps):
    rng = torch.Generator().manual_seed(11)
    weight = torch.randn(19, taps * 16, generator=rng)
    hidden = torch.randn(37, taps * 16, generator=rng)
    maps = [torch.randn(16, 16, generator=rng) for _ in range(taps)]
    joint = torch.block_diag(*maps)
    expected = F.linear(hidden @ joint, weight)
    fused = F.linear(hidden, fold_wsp_alignment(weight, joint))
    split = sum(
        F.linear(x, fold_wsp_alignment(w, a))
        for x, w, a in zip(
            hidden.chunk(taps, 1), weight.chunk(taps, 1), maps, strict=True
        )
    )
    assert _relative_l2(fused, expected) < 1e-5
    assert _relative_l2(split, expected) < 1e-5


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_eh_projection_changes_only_hidden_branch(alpha):
    rng = torch.Generator().manual_seed(23)
    embedded, hidden = torch.randn(2, 31, 16, generator=rng)
    weight = torch.randn(24, 32, generator=rng)
    gain = torch.randn(16, generator=rng)
    alignment = torch.randn(16, 16, generator=rng)
    normalized = F.rms_norm(hidden, (16,))
    x = normalized * gain
    aligned = fold_wsp_alignment(weight[:, 16:], alignment)
    folded_gain, folded = fold_smoothquant(gain, aligned, x, alpha=alpha)
    scale = x.abs().amax(0) ** alpha / aligned.abs().amax(0) ** (1 - alpha)
    torch.testing.assert_close(folded_gain, gain / scale)
    torch.testing.assert_close(folded, aligned * scale)
    expected = F.linear(torch.cat((embedded, x @ alignment), 1), weight)
    actual = F.linear(
        torch.cat((embedded, normalized * folded_gain), 1),
        torch.cat((weight[:, :16], folded), 1),
    )
    assert _relative_l2(actual, expected) < 1e-5


class _Operations(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls.append(
            (
                func,
                tuple((v.shape, v.dtype) for v in args if isinstance(v, torch.Tensor)),
            )
        )
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_folded_head_uses_existing_norm_and_linear_operations(dtype):
    rng = torch.Generator().manual_seed(19)
    x = torch.randn(32, 16, generator=rng).to(dtype)
    norm = torch.nn.RMSNorm(16, eps=1e-6, dtype=dtype)
    with torch.random.fork_rng(devices=[]):
        head = torch.nn.Linear(16, 1025, bias=False, dtype=dtype)
    draft = torch.nn.Sequential(norm, head)
    target = torch.randn(1025, 16, generator=rng).to(dtype).requires_grad_()
    original = target.detach().clone()
    source = norm(x)
    reference = source.roll(1, 1).detach()
    alignment = fit_wsp_alignment(source, reference, ridge=0)
    aligned = fold_wsp_alignment(target, alignment)
    gain, weight = fold_smoothquant(norm.weight, aligned, source, alpha=0.5)
    assert not any(t.requires_grad for t in (alignment, aligned, gain, weight))
    assert weight.dtype == gain.dtype == dtype and weight.is_contiguous()
    assert (
        weight.data_ptr() != target.data_ptr()
        and gain.data_ptr() != norm.weight.data_ptr()
    )
    assert torch.equal(target, original) and torch.equal(
        norm.weight, torch.ones_like(gain)
    )
    assert torch.equal(aligned, original.roll(-1, 1))
    with torch.no_grad(), _Operations() as before:
        draft(x)
    draft.load_state_dict({"0.weight": gain, "1.weight": weight}, strict=True)
    with torch.no_grad(), _Operations() as after:
        actual = draft(x)
    assert before.calls and before.calls == after.calls
    expected = F.linear(reference.float(), original.float())
    error = _relative_l2(actual.float(), expected)
    print(f"{dtype} folded head relative L2: {error:.8g}")
    assert error < (1e-5 if dtype == torch.float32 else 1e-2)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_inactive_channels_keep_original_gain_and_weights(alpha):
    x = torch.tensor([[0, 2, 1e-30, 1, 4.0]])
    weight = torch.tensor([[3, 0, 1, 1e-30, 0.5]])
    gain = torch.ones(5)
    adjusted, folded = fold_smoothquant(gain, weight, x, alpha=alpha)
    assert torch.equal(adjusted[:4], gain[:4])
    assert torch.equal(folded[:, :4], weight[:, :4])
    torch.testing.assert_close(adjusted * folded, gain * weight)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nonfinite_inputs_are_rejected_without_mutation(bad):
    matrix = torch.eye(3)
    corrupt = matrix.clone()
    corrupt[1, 0] = bad
    for left, right in ((matrix, corrupt), (corrupt, matrix)):
        with pytest.raises(ValueError, match="finite"):
            fit_wsp_alignment(left, right, ridge=0.1)
        with pytest.raises(ValueError, match="finite"):
            fold_wsp_alignment(left, right)
        with pytest.raises(ValueError, match="finite"):
            fold_smoothquant(matrix[0], left, right, alpha=0.5)
    with pytest.raises(ValueError, match="finite"):
        fold_smoothquant(corrupt[1], matrix, matrix, alpha=0.5)
    assert torch.equal(matrix, torch.eye(3))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -0.1, 1.1])
def test_invalid_alpha(bad):
    x = torch.eye(3)
    with pytest.raises(ValueError, match="alpha"):
        fold_smoothquant(x[0], x, x, alpha=bad)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -0.1])
def test_invalid_ridge(bad):
    x = torch.eye(3)
    with pytest.raises(ValueError, match="ridge"):
        fit_wsp_alignment(x, x, ridge=bad)


def test_rejects_mismatched_or_packed_inputs_and_overflow():
    x = torch.eye(3)
    for invalid in (x[:0], x[0], x[:2], x[:, :2], x.byte()):
        with pytest.raises(ValueError):
            fit_wsp_alignment(x, invalid, ridge=0.1)
        with pytest.raises(ValueError):
            fold_wsp_alignment(x, invalid)
    with pytest.raises(ValueError, match="channels"):
        fold_smoothquant(x[0], x, x[:, :2], alpha=0.5)
    with pytest.raises(ValueError, match="channels"):
        fold_smoothquant(x[0, :1], x, x, alpha=0.5)
    large = x.half() * 60000
    with pytest.raises(ValueError, match="finite"):
        fold_wsp_alignment(large, 2 * x)
    with pytest.raises(ValueError, match="finite"):
        fold_smoothquant(x[0], large, 2 * x, alpha=1)


def _nvfp4_rtn(weight):
    """CPU round trip for vocabulary._quantize_nvfp4_blocks, without packing.

    One FP32 inverse gain per matrix, one rounded E4M3 scale per row block,
    E2M1 nearest magnitudes with exact midpoints assigned to the lower code.
    """
    blocks = weight.float().reshape(len(weight), -1, 16)
    maximum = blocks.abs().amax(-1, keepdim=True)
    inverse = (6 * 448) / maximum.amax().clamp_min(1e-8)
    scales = (maximum / 6 * inverse).clamp_max(448).to(torch.float8_e4m3fn).float()
    step = scales / inverse
    magnitude = blocks.abs() / torch.where(step > 0, step, 1)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    codes = torch.bucketize(magnitude, (levels[1:] + levels[:-1]) / 2)
    return (blocks.sign() * levels[codes] * scales * (1 / inverse)).view_as(weight)


def test_nvfp4_global_gain_block_rounding_and_saturation():
    weight = torch.zeros(2, 32)
    weight[0, 0] = 2688
    # 6.375 / 6 is halfway between 1 and 1.125 in E4M3. It rounds to 1.
    weight[1, :6] = torch.tensor([6.375, -5.0, 0.25, 0.75, 0.76, -1.8])
    weight[1, 16] = 1e-5
    expected = torch.zeros_like(weight)
    expected[0, 0] = 2688
    expected[1, :6] = torch.tensor([6, -4, 0, 0.5, 1, -2])
    for divisor in (1, 128):
        assert torch.equal(_nvfp4_rtn(weight / divisor), expected / divisor)
    assert torch.equal(_nvfp4_rtn(weight * 0), weight * 0)


def _metrics(reference, logits):
    log_p = reference.log_softmax(1)
    kl = (log_p.exp() * (log_p - logits.log_softmax(1))).sum(1).mean()
    # Stable sorting breaks BF16 ties by increasing vocabulary ID.
    target = reference.argsort(dim=1, descending=True, stable=True)[:, :5]
    actual = logits.argsort(dim=1, descending=True, stable=True)[:, :5]
    top1 = (target[:, 0] == actual[:, 0]).float().mean()
    top5 = (target[:, :, None] == actual[:, None, :]).any(2).float().mean()
    return kl.item(), top1.item(), top5.item()


def _paired_logits(seed):
    rng = torch.Generator().manual_seed(seed)
    width = 128
    upstream = (torch.randn(width, width, generator=rng) / math.sqrt(width)).bfloat16()
    head = (torch.randn(width, width, generator=rng) / math.sqrt(width)).bfloat16()
    # Lognormal channel gains give persistent outliers after RMS normalization.
    gains = (1.25 * torch.randn(width, generator=rng)).exp()
    gains = (gains / gains.square().mean().sqrt()).bfloat16()
    inputs = torch.randn(2048, width, generator=rng).bfloat16()

    def hidden(weight):
        projected = F.linear(inputs.float(), weight.float()).bfloat16()
        return F.rms_norm(projected.float(), (width,), eps=1e-6).bfloat16()

    reference, held_out = (hidden(upstream) * gains).chunk(2)
    calibration, evaluation = hidden(_nvfp4_rtn(upstream)).chunk(2)
    observed = calibration * gains
    alignment = fit_wsp_alignment(observed, reference, ridge=0.01)
    aligned = fold_wsp_alignment(head.float(), alignment)
    target = F.linear(held_out.float(), head.float())

    def score(gain, weight):
        logits = F.linear((evaluation * gain).float(), _nvfp4_rtn(weight.bfloat16()))
        return _metrics(target, logits.bfloat16().float())

    return (
        score(gains, head),
        score(gains, aligned),
        score(*fold_smoothquant(gains, head, observed, alpha=0.5)),
        score(*fold_smoothquant(gains, aligned, observed, alpha=0.5)),
    )


def _sign_test(deltas):
    wins = sum(d > 0 for d in deltas)
    losses = sum(d < 0 for d in deltas)
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return wins, losses, min(1.0, 2 * tail / 2**n)


def test_held_out_nvfp4_logit_agreement():
    """Pair by model, not token. Test the combined fold against RTN only."""
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        trials = [_paired_logits(seed) for seed in range(16)]
    finally:
        torch.set_num_threads(threads)
    for name, scores in zip(
        ("RTN", "WSP", "SmoothQuant", "both"), zip(*trials), strict=True
    ):
        print(name, "mean KL, top-1, top-5 overlap:", tuple(map(mean, zip(*scores))))

    comparisons = []
    for index, name in enumerate(("KL reduction", "top-1 gain", "top-5 overlap gain")):
        direction = -1 if index == 0 else 1
        deltas = [
            direction * (both[index] - baseline[index])
            for baseline, _, _, both in trials
        ]
        wins, losses, p = _sign_test(deltas)
        # For 16 independent models, order statistics 4 and 13 cover the
        # population median with probability at least 1 - 2 * P(Bin(16,.5) <= 3).
        ordered = sorted(deltas)
        low, high = ordered[3], ordered[12]
        print(name, "paired deltas:", deltas)
        print(
            f"median={median(deltas):.8g} 97.87% CI=[{low:.8g}, {high:.8g}] {wins=} {losses=} {p=}"
        )
        comparisons.append((low, p))
    assert all(low > 0 and p < 0.05 / 3 for low, p in comparisons), comparisons
