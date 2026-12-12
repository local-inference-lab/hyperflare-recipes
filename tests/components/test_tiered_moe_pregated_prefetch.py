# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU numerical, storage and held-out recall checks for pre-gated expert scores."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.tiered_moe.pregated_prefetch import PreGatedRoutingPredictor


def _model(experts=64, seed=17):
    gen = torch.Generator().manual_seed(seed)
    # Expert directions share a component across layers. Gains vary by channel.
    base = torch.randn(experts, 64, generator=gen)
    routers = (base + 0.5 * torch.randn(6, experts, 64, generator=gen)) / 80**0.5
    gains = (0.4 * torch.randn(6, 64, generator=gen)).exp()
    return routers, gains


def _trace(routers, gains, n, seed):
    gen = torch.Generator().manual_seed(seed)
    hidden = torch.randn(len(routers), n, 64, generator=gen)
    for layer in range(1, len(routers)):
        hidden[layer].mul_(0.35).add_(hidden[layer - 1], alpha=(1 - 0.35**2)**0.5)
    normalized = F.rms_norm(hidden, (64,), eps=1e-6) * gains[:, None, :]
    logits = normalized @ routers.transpose(1, 2)
    values, ids = logits.topk(4)
    return hidden, ids.int(), values.softmax(-1)


def _predictor(routers, gains, **options):
    args = dict(top_k=4, top_m=8, k_dma=1, k_nvme=2, alpha=1.0)
    return PreGatedRoutingPredictor(routers, gains, **(args | options))


def _hits(scores, truth):
    # Recall denominator is the number of true routes, not the candidate budget.
    ranked = scores.topk(2 * truth.shape[1]).indices
    match = (ranked[:, :, None] == truth[:, None, :]).any(-1)
    return torch.stack((match[:, :truth.shape[1]].sum(), match.sum()))


@pytest.mark.parametrize("experts", [64, 128, 256])
def test_held_out_cross_layer_recall(experts):
    # Each column counts the same target routes for direct, RMS-only, prior and calibrated scores.
    hits = torch.zeros(3, 4, 2, dtype=torch.long)
    totals = [0, 0, 0]
    for seed in (17, 29):
        routers, gains = _model(experts, seed)
        _, calibration, _ = _trace(routers, gains, 192, 1000 + seed)
        hidden, routes, weights = _trace(routers, gains, 64, 2000 + seed)
        for nvme, planes in ((2, (0, 1)), (3, (1,))):
            prior = _predictor(routers, gains, k_nvme=nvme)
            calibrated = _predictor(routers, gains, k_nvme=nvme, calibration_ids=calibration)
            work = prior.workspace(8)
            for layer in range(len(routers) - 1):
                for plane in planes:
                    distance = (1, nvme)[plane]
                    target = layer + distance
                    if target >= len(routers):
                        continue
                    truth = routes[target]
                    h = hidden[layer]
                    direct = h @ routers[target].T
                    rms = F.rms_norm(h, (64,), gains[target], 1e-6) @ routers[target].T
                    counts = hits[distance - 1]
                    totals[distance - 1] += truth.numel()
                    counts[0] += _hits(direct, truth)
                    counts[1] += _hits(rms, truth)
                    for column, predictor in enumerate((prior, calibrated), 2):
                        for start in range(0, len(h), 8):
                            rows = slice(start, start + 8)
                            scores = predictor(layer, h[rows], routes[layer, rows], weights[layer, rows], work)
                            counts[column] += _hits(scores[plane], truth[rows])

    for distance, (counts, total) in enumerate(zip(hits, totals, strict=True), 1):
        assert total == 2 * (6 - distance) * 64 * 4
        assert torch.all(counts[:, 0] <= counts[:, 1]) and torch.all(counts[:, 1] <= total)
        # A correlated residual should carry more information than uniform selection.
        assert torch.all(counts > total * torch.tensor([4, 8]) / experts)
        fields = []
        for name, (small, large) in zip(("direct", "rms", "prior", "calibrated"), counts.tolist(), strict=True):
            fields.append(f"{name}={small}/{large} ({small / total:.4f}/{large / total:.4f})")
        print(f"E={experts} distance={distance} routes={total} hits@4/8", *fields)


@pytest.mark.parametrize("mode", ["softmax", "sigmoid", "sqrtsoftplus"])
def test_scores_match_dense_cosine_reference(mode):
    routers, gains = (t.bfloat16() for t in _model())
    bias = torch.linspace(-0.2, 0.2, 64).repeat(6, 1)
    predictor = _predictor(routers, gains, alpha=2.5, eps=0.01, router_biases=bias, router_score_mode=mode)
    assert predictor.transition_ids.shape == predictor.transition_probs.shape == (2, 6, 64, 8)
    h = torch.stack((torch.zeros(64), torch.linspace(-0.5, 0.2, 64))).bfloat16()
    ids = torch.tensor([[5, 5, 12, 3], [2, -1, 64, 51]], dtype=torch.int32)
    weights = torch.tensor([[0.3, 0.1, 0.4, 0.2], [0.8, float("nan"), 2.0, 0.2]])
    scores = predictor(2, h, ids, weights, predictor.workspace(2))
    for plane, target in enumerate((3, 4)):
        cosine = F.cosine_similarity(routers[2, :, None].float(), routers[target, None].float(), dim=-1)
        cutoff = cosine.sort(descending=True).values[:, 7:8]
        dense = cosine.masked_fill(cosine < cutoff, -torch.inf).softmax(1)
        x = F.rms_norm(h.float(), (64,), gains[target].float(), 0.01)
        expected = x @ routers[target].float().T
        if mode == "sigmoid":
            expected = expected.sigmoid() + bias[target]
        elif mode == "sqrtsoftplus":
            expected = F.softplus(expected).sqrt() + bias[target]
        for row in range(2):
            for expert, weight in zip(ids[row], weights[row], strict=True):
                if 0 <= expert < 64:
                    expected[row] += 2.5 * weight * dense[expert]
        torch.testing.assert_close(scores[plane, :2], expected)
    assert scores[:, 2:].isneginf().all()


def test_calibration_replaces_prior_support_and_preserves_unseen_rows():
    routers = torch.eye(8).repeat(3, 1, 1)
    # Both observed destinations have negative affinity and start outside the prior.
    routers[1:, 5:7, 0] = -0.25
    gains = torch.ones(3, 8)
    ids = torch.tensor([[[0], [0]], [[5], [5]], [[6], [6]]], dtype=torch.int32)
    hidden = routers[0][ids.squeeze(-1)]
    for trace in ({"calibration_ids": ids}, {"calibration_hidden": hidden}):
        predictor = _predictor(routers, gains, top_k=1, top_m=2, **trace)
        probs = predictor.transition_probs[:, 0]
        dense = torch.zeros(2, 8, 8).scatter_(2, predictor.transition_ids[:, 0], probs)
        prior_max = torch.sigmoid(torch.tensor(1.0))
        for plane, future in enumerate((5, 6)):
            torch.testing.assert_close(dense[plane, 0, future], 2 / (2 + prior_max))
            torch.testing.assert_close(dense[plane, 0, 0], prior_max / (2 + prior_max))
            torch.testing.assert_close(dense[plane, 1, 1], prior_max)
        torch.testing.assert_close(probs.sum(-1), torch.ones(2, 8))


def test_scalar_normalization_alone_cannot_improve_ranking():
    routers, gains = _model()
    gains.fill_(1)
    h, ids, weights = _trace(routers, gains, 8, 719)
    predictor = _predictor(routers, gains, alpha=0, k_dma=3, k_nvme=4)
    w = predictor.workspace(8)
    for layer, targets in enumerate(((3, 4), (4, 5), (5, -1), (4, -1), (5, -1), (-1, -1))):
        scores = predictor(layer, h[layer], ids[layer], weights[layer], w)
        for plane, target in enumerate(targets):
            if target < 0:
                assert scores[plane].isneginf().all()
            else:
                direct = h[layer] @ routers[target].T
                assert torch.equal(scores[plane].topk(8).indices, direct.topk(8).indices)


def test_static_full_graph_reuses_borrowed_scores_with_device_count():
    routers, gains = _model()
    predictor = _predictor(routers, gains)
    h, ids, weights = _trace(routers, gains, 3, 231)
    scratch = torch.full((2 * 8 * 64 + 1,), 7.0)
    w = predictor.workspace(3, logits_scratch=scratch)
    valid = torch.tensor([3], dtype=torch.int32)

    @torch.compile(backend="eager", fullgraph=True, dynamic=False)
    def predict(x, routes, mass, count):
        return predictor(1, x, routes, mass, w, num_valid_tokens=count)

    for i, count in enumerate((3, 0, 1, 2, 3)):
        # Poison all disposable buffers and change data without changing input addresses.
        for buf in vars(w).values():
            buf.fill_(torch.nan if buf.is_floating_point() else 1)
        valid.fill_(count)
        h[0].copy_(h[i + 1])
        ids[0].copy_(ids[i + 1])
        weights[0].copy_(weights[i + 1])
        ids[0, count:].fill_(2**30)
        expected = predictor(1, h[0], ids[0], weights[0], predictor.workspace(3))
        result = predict(h[0], ids[0], weights[0], valid)
        assert result.data_ptr() == scratch.data_ptr() and scratch[-1] == 7
        torch.testing.assert_close(result[:, :count], expected[:, :count])
        assert result[:, count:].isneginf().all()


@pytest.mark.parametrize("tokens,experts,mode", [(1, 64, "softmax"), (3, 128, "sigmoid"), (8, 256, "sqrtsoftplus")])
def test_warm_scoring_has_no_cpu_tensor_allocations(tokens, experts, mode):
    routers, gains = _model(experts)
    predictor = _predictor(routers.bfloat16(), gains, router_score_mode=mode, router_biases=torch.ones(6, experts))
    h, ids, weights = _trace(routers, gains, tokens, 719)
    h = h.bfloat16()
    w = predictor.workspace(tokens)
    count = torch.tensor(tokens, dtype=torch.int32)

    def addresses():
        buffers = [*vars(w).values(), *predictor.biases, *(x for x in vars(predictor).values() if isinstance(x, torch.Tensor))]
        return [x.data_ptr() for x in buffers]

    before = addresses()
    for layer in (0, 4, 5):
        predictor(layer, h[layer], ids[layer], weights[layer], w, num_valid_tokens=count)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
        for layer in (0, 4, 5, 1):
            scores = predictor(layer, h[layer], ids[layer], weights[layer], w, num_valid_tokens=count)
            assert scores is w.logits
        # Positive control: allocate and free in the same scope. Net bytes alone miss this.
        torch.empty(37, dtype=torch.uint8)
    events = profile.profiler.kineto_results.events()
    allocated = [e.nbytes() for e in events if e.name() == "[memory]" and e.nbytes() > 0]
    assert allocated == [37], [(e.name, e.cpu_memory_usage) for e in profile.events() if e.cpu_memory_usage > 0]
    assert not {"aten::item", "aten::_local_scalar_dense"}.intersection(e.name() for e in events)
    assert addresses() == before
    print(f"T={tokens} E={experts} {mode}: {len(before)} stable buffers; positive CPU allocation bytes={allocated}")


@pytest.mark.parametrize("options", [
    {"k_dma": 0}, {"k_nvme": 1}, {"top_m": 65}, {"top_k": 0}, {"alpha": float("nan")}, {"eps": 0},
    {"calibration_ids": torch.full((6, 1, 4), 64)}, {"calibration_hidden": torch.zeros(6, 1, 8)},
])
def test_reject_invalid_preparation(options):
    with pytest.raises(ValueError):
        _predictor(*_model(), **options)


def test_reject_bad_capacity_and_inputs_before_overwriting_scores():
    routers, gains = _model()
    predictor = _predictor(routers, gains)
    for tokens in (0, 9):
        with pytest.raises(ValueError, match="token slots"):
            predictor.workspace(tokens)
    with pytest.raises(ValueError, match="logits_scratch"):
        predictor.workspace(2, logits_scratch=torch.empty(2 * 8 * 64 - 1))
    h, ids, weights = _trace(routers, gains, 2, 71)
    w = predictor.workspace(2)
    w.logits.fill_(42)
    with pytest.raises(ValueError, match="route IDs"):
        predictor(1, h[0], ids[0].long(), weights[0], w)
    with pytest.raises(ValueError, match="num_valid_tokens"):
        predictor(1, h[0], ids[0], weights[0], w, num_valid_tokens=torch.ones(2, dtype=torch.int32))
    with pytest.raises(ValueError, match="hidden"):
        predictor(1, h[0, :1], ids[0], weights[0], w)
    assert (w.logits == 42).all()
