# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inkling2 static expert calibration and tensor-parallel loading geometry."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.inkling2.experts import _expert_scale_vectors, load_experts


def _sources(prefixes):
    return {
        f"{prefix}.{projection}.{suffix}": torch.tensor(value)
        for prefix in prefixes for projection in ("up_proj", "gate_proj", "down_proj")
        for suffix, value in (("weight_scale_2", .25), ("input_scale", .5))
    }


@pytest.mark.parametrize("rank", range(4))
def test_expert_loading_declares_shared_a4_a16_owner_and_exact_tp_partition(rank):
    prefixes = tuple(f"model.language_model.layers.47.mlp.experts.{expert}" for expert in range(384))
    loader = SimpleNamespace(_sources=_sources(prefixes), load_fp4_experts=lambda names, **options: (names, options))
    names, options = load_experts(loader, 47, shard=TensorParallelShard(rank, 4))
    assert names == prefixes
    assert options["intermediate_range"] == (rank * 576, (rank + 1) * 576)
    assert options["hidden_size"] == 4608 and options["intermediate_size"] == 2304
    assert options["activation_mode"] == "a4" and options["activation"] == "situ"
    assert options["a16_max_tokens"] == 64
    assert [vector.tolist() for vector in options["scale_vectors"]] == [[.25] * 384] * 2 + [[2.] * 384] * 2


@pytest.mark.parametrize("invalid", ("gate_weight", "gate_input", "shared_input", "zero", "nan", "dtype", "overflow"))
def test_expert_calibration_rejects_incompatible_static_scales(invalid):
    prefixes = ("expert0", "expert1")
    sources = _sources(prefixes)
    if invalid == "gate_weight":
        sources["expert0.gate_proj.weight_scale_2"] = torch.tensor(.125)
    elif invalid == "gate_input":
        sources["expert0.gate_proj.input_scale"] = torch.tensor(.25)
    elif invalid == "shared_input":
        for projection in ("gate_proj", "up_proj"):
            sources[f"expert1.{projection}.input_scale"] = torch.tensor(.25)
    elif invalid == "dtype":
        sources["expert0.down_proj.input_scale"] = torch.tensor(.5, dtype=torch.bfloat16)
    else:
        sources["expert0.down_proj.input_scale"] = torch.tensor({"zero": 0., "nan": float("nan"), "overflow": 1.e-40}[invalid])
    with pytest.raises(ValueError):
        _expert_scale_vectors(sources, prefixes)


def _fake_exl3_loader(
    *,
    root="model.llm",
    experts=2,
    hidden=128,
    intermediate=256,
    fc1_bits=2,
    up_bits=None,
    fc2_bits=3,
    shared_suh=True,
    mcg_override=None,
    bad_shape_expert=None,
):
    from b12x.moe._shared.trellis_codebooks import MCG_MULTIPLIER

    up_bits = fc1_bits if up_bits is None else up_bits
    h_tiles, i_tiles = hidden // 16, intermediate // 16
    sources = {}
    base_suh = torch.linspace(0.5, 1.5, hidden, dtype=torch.float16)
    for e in range(experts):
        pre = f"{root}.layers.0.mlp.experts.{e}"
        g_shape = (h_tiles, i_tiles, 16 * fc1_bits)
        if bad_shape_expert == e:
            g_shape = (h_tiles, i_tiles, 16 * (fc1_bits + 1))
        sources[f"{pre}.gate_proj.trellis"] = torch.arange(
            g_shape[0] * g_shape[1] * g_shape[2], dtype=torch.int16
        ).reshape(g_shape) + (e * 1000 + 1)
        sources[f"{pre}.up_proj.trellis"] = torch.arange(
            h_tiles * i_tiles * 16 * up_bits, dtype=torch.int16
        ).reshape((h_tiles, i_tiles, 16 * up_bits)) + (e * 1000 + 200)
        sources[f"{pre}.down_proj.trellis"] = torch.arange(
            i_tiles * h_tiles * 16 * fc2_bits, dtype=torch.int16
        ).reshape((i_tiles, h_tiles, 16 * fc2_bits)) + (e * 1000 + 500)
        suh_e = base_suh if shared_suh else (base_suh + float(e + 1))
        sources[f"{pre}.gate_proj.suh"] = suh_e.clone()
        sources[f"{pre}.up_proj.suh"] = suh_e.clone()
        sources[f"{pre}.gate_proj.svh"] = torch.linspace(1.0, 2.0, intermediate, dtype=torch.float16) + float(e)
        sources[f"{pre}.up_proj.svh"] = torch.linspace(3.0, 4.0, intermediate, dtype=torch.float16) + float(e)
        sources[f"{pre}.down_proj.suh"] = torch.linspace(5.0, 6.0, intermediate, dtype=torch.float16) + float(e)
        sources[f"{pre}.down_proj.svh"] = torch.linspace(7.0, 8.0, hidden, dtype=torch.float16) + float(e)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            val = MCG_MULTIPLIER
            if mcg_override is not None and mcg_override == (e, proj):
                val = 0xDEADBEEF
            sources[f"{pre}.{proj}.mcg"] = torch.tensor(val, dtype=torch.int64)

    def _copy(dst, src, numeric=True):
        del numeric
        dst.copy_(src)

    batch_calls = []

    def _load_tensors(names, *, extents=None, temporary=False):
        del extents, temporary
        batch_calls.append(tuple(names))
        return tuple(sources[name] for name in names)

    return SimpleNamespace(
        device=torch.device("cpu"),
        config=SimpleNamespace(
            text=SimpleNamespace(layers=2, experts=experts, hidden=hidden, intermediate=intermediate),
            quantization={"quant_method": "exl3", "codebook": "mcg"},
        ),
        _sources=sources,
        _copy=_copy,
        _session=SimpleNamespace(flush=lambda: None),
        load_tensors=_load_tensors,
        batch_calls=batch_calls,
    )


@pytest.mark.parametrize("root", ["model.llm", "model.language_model"])
@pytest.mark.parametrize("shared_suh", [True, False])
def test_exl3_expert_loading_dedups_suh_and_validates_trellis(monkeypatch, root, shared_suh):
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe.config import ScaleGranularity
    import ignition.preparation.persistent as persistent_mod

    captured = {}

    def _fake_prepare(*, plan, weights, device, allocate):
        captured["plan"] = plan
        captured["weights"] = weights
        captured["device"] = device
        captured["allocate"] = allocate
        trellis = SimpleNamespace(
            gate_suh=weights.gate_suh,
            up_suh=weights.up_suh,
            intermediate_rotations=weights.intermediate_rotations,
            down_svh=weights.down_svh,
        )
        return SimpleNamespace(plan=plan, representation=SimpleNamespace(value=SimpleNamespace(trellis=trellis)))

    monkeypatch.setattr(persistent_mod, "persistent_empty", lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))
    monkeypatch.setattr(moe, "prepare_weights", _fake_prepare)

    loader = _fake_exl3_loader(root=root, shared_suh=shared_suh)
    prepared = load_experts(loader, 0, shard=TensorParallelShard(1, 2))
    assert len(loader.batch_calls) == 1
    assert len(loader.batch_calls[0]) == 6
    assert prepared.representation.value.trellis.gate_suh is captured["weights"].gate_suh
    assert captured["plan"].source.uniform_bits == 2
    assert captured["plan"].source.fc2_uniform_bits == 3
    # Verify exact TP2 rank-1 shard slicing ([t0:t1] = [8:16], [first:last] = [128:256]).
    p0 = f"{root}.layers.0.mlp.experts.0"
    assert torch.equal(captured["weights"].w13[0, 0], loader._sources[f"{p0}.gate_proj.trellis"][:, 8:16, :])
    assert torch.equal(captured["weights"].w13[1, 0], loader._sources[f"{p0}.up_proj.trellis"][:, 8:16, :])
    assert torch.equal(captured["weights"].w2[0], loader._sources[f"{p0}.down_proj.trellis"][8:16, :, :])
    assert torch.equal(captured["weights"].intermediate_rotations[0, :128], loader._sources[f"{p0}.gate_proj.svh"][128:256])
    assert torch.equal(captured["weights"].intermediate_rotations[0, 128:256], loader._sources[f"{p0}.up_proj.svh"][128:256])
    assert torch.equal(captured["weights"].intermediate_rotations[0, 256:], loader._sources[f"{p0}.down_proj.suh"][128:256])
    if shared_suh:
        assert captured["weights"].gate_suh.shape == (1, 128)
        assert captured["weights"].up_suh is captured["weights"].gate_suh
        assert captured["plan"].source.config.scale.input_scales.vectors is ScaleGranularity.PER_LAYER
    else:
        assert captured["weights"].gate_suh.shape == (2, 128)
        assert captured["weights"].up_suh is not captured["weights"].gate_suh
        assert captured["plan"].source.config.scale.input_scales.vectors is ScaleGranularity.PER_EXPERT


def test_exl3_expert_loading_rejects_bad_bitrates_shapes_and_nonzero_mcg(monkeypatch):
    import ignition.preparation.persistent as persistent_mod

    monkeypatch.setattr(persistent_mod, "persistent_empty", lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device))

    with pytest.raises(ValueError, match="bitrates must match"):
        load_experts(_fake_exl3_loader(fc1_bits=2, up_bits=3), 0, shard=TensorParallelShard(0, 2))
    with pytest.raises(ValueError, match="unsupported EXL3 bitrates"):
        load_experts(_fake_exl3_loader(fc1_bits=7, fc2_bits=3), 0, shard=TensorParallelShard(0, 2))
    with pytest.raises(ValueError, match="inhomogeneous expert trellis shape"):
        load_experts(_fake_exl3_loader(bad_shape_expert=1), 0, shard=TensorParallelShard(0, 2))
    with pytest.raises(ValueError, match="expected MCG"):
        load_experts(_fake_exl3_loader(mcg_override=(1, "down_proj")), 0, shard=TensorParallelShard(0, 2))


def test_draft_weight_loader_quantization_defaults_empty_without_hf_quant_config(tmp_path):
    from hyperflare_recipes.recipes.inkling2.dspark_weights import DraftWeightLoader

    loader = DraftWeightLoader.__new__(DraftWeightLoader)
    loader.manifest = SimpleNamespace(snapshot=tmp_path)
    assert loader.quantization == {}


def test_layer_weights_declares_expert_trellis_for_reuse_weights():
    from b12x.moe._shared.kernels.w4a16.prepare import TrellisWeightState
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views
    from hyperflare_recipes.recipes.inkling2.weights import LayerWeights, ModelWeights

    t = lambda: torch.zeros(4, dtype=torch.float16)
    trellis = TrellisWeightState(
        codebook="mcg",
        bits=2,
        gate_suh=t(),
        up_suh=t(),
        intermediate_rotations=t(),
        down_svh=t(),
    )
    layer = LayerWeights(
        attention=None,
        experts=None,
        router=t(),
        correction=t(),
        attention_convolution=t(),
        mlp_convolution=t(),
        input_norms=(t(),),
        mlp_norm=t(),
        attention_query=None,
        mlp_query=t(),
        expert_trellis=trellis,
    )
    model = ModelWeights(
        config=None,
        shard=None,
        layers=(layer,),
        embedding=t(),
        embedding_norm=t(),
        final_norm=t(),
        output_query=t(),
        unembedding=t(),
        allocated_bytes=0,
    )
    declaration = declare_weights(model, components=("embedding",))
    ptrs = {tensor.data_ptr() for _, _, tensor, _, _ in declared_views(declaration)}
    for field in (trellis.gate_suh, trellis.up_suh, trellis.intermediate_rotations, trellis.down_svh):
        assert field.data_ptr() in ptrs


def test_prepared_layer_build_experts_uses_public_trellis_source_check(monkeypatch):
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe.config import (
        RateGranularity,
        ScaleGranularity,
        TrellisCodebook,
        TrellisConfig,
        TrellisExpertTransform,
        TrellisProjectionTransform,
        TrellisRateConfig,
        TrellisScaleConfig,
        TrellisScaleFactorsConfig,
        TrellisTransformConfig,
    )
    from hyperflare_recipes.recipes.inkling2 import decoder as inkling_decoder

    seen = []

    class _FakePreparedRoutedExperts:
        def __init__(self, *args, **kwargs):
            seen.append(kwargs["activation_mode"])

        def functional(self, *, session):
            return "fn"

    monkeypatch.setattr(inkling_decoder, "PreparedRoutedExperts", _FakePreparedRoutedExperts)
    layer = inkling_decoder.PreparedLayer.__new__(inkling_decoder.PreparedLayer)

    trellis_source = moe.TrellisSource(
        config=TrellisConfig(
            version=2,
            codebook=TrellisCodebook.MCG,
            rate=TrellisRateConfig(granularity=RateGranularity.UNIFORM),
            transform=TrellisTransformConfig(
                projection=TrellisProjectionTransform(kind="scaled_hadamard", block_size=128),
                expert=TrellisExpertTransform(kind="none"),
            ),
            scale=TrellisScaleConfig(
                input_scales=TrellisScaleFactorsConfig(vectors=ScaleGranularity.PER_LAYER, gains=ScaleGranularity.NONE),
                intermediate_scales=TrellisScaleFactorsConfig(vectors=ScaleGranularity.PER_EXPERT, gains=ScaleGranularity.NONE),
                output_scales=TrellisScaleFactorsConfig(vectors=ScaleGranularity.PER_EXPERT, gains=ScaleGranularity.NONE),
            ),
        ),
        uniform_bits=2,
        fc2_uniform_bits=3,
    )
    routes = SimpleNamespace(ids=None, weights=None)
    source_t = SimpleNamespace(shape=(4, 128))

    layer._build_experts(
        source_t,
        SimpleNamespace(experts=SimpleNamespace(plan=SimpleNamespace(source=trellis_source))),
        routes,
        tokens=4,
        mode="prefill",
        session=None,
        workspace=None,
        name="l0",
        example=lambda *a: None,
    )
    layer._build_experts(
        source_t,
        SimpleNamespace(experts=SimpleNamespace(plan=SimpleNamespace(source=object()))),
        routes,
        tokens=4,
        mode="prefill",
        session=None,
        workspace=None,
        name="l0",
        example=lambda *a: None,
    )
    assert seen == [None, "a4"]


def test_inkling_weight_loader_load_layer_tolerates_nvfp4_representation_without_trellis(monkeypatch):
    from hyperflare_recipes.recipes.inkling2 import experts as inkling_experts, weights as inkling_weights

    nvfp4_experts = SimpleNamespace(
        representation=SimpleNamespace(value=SimpleNamespace(w13=torch.zeros(1), w2=torch.zeros(1)))
    )
    monkeypatch.setattr(inkling_experts, "load_experts", lambda loader, index, shard: nvfp4_experts)
    monkeypatch.setattr(inkling_weights, "attention_weights", lambda *a, **kw: "attn")
    monkeypatch.setattr(inkling_weights, "scaled_query", lambda t, h: t)

    loader = inkling_weights.InklingWeightLoader.__new__(inkling_weights.InklingWeightLoader)
    loader.config = SimpleNamespace(
        text=SimpleNamespace(
            heads=8,
            kv_heads=4,
            head_dim=128,
            relative_width=16,
            convolution_width=4,
            hidden=128,
            loop=None,
            local=lambda idx: True,
        )
    )
    loader.shard = TensorParallelShard(0, 4)
    loader.load_linear = lambda *a, **kw: torch.zeros(1)
    loader.load_tensor = lambda *a, **kw: torch.zeros(1)

    layer = loader.load_layer(0)
    assert layer.experts is nvfp4_experts
    assert layer.expert_trellis is None
