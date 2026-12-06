# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expert shards (calibrated ModelOpt NVFP4 and native EXL3 MCG) for Inkling2."""

import torch

from .config import TEXT_PREFIX


def _expert_scale_vectors(sources, prefixes):
    vectors = ([], [], [], [])
    for prefix in prefixes:
        scales = {}
        for projection in ("up_proj", "gate_proj", "down_proj"):
            for suffix in ("weight_scale_2", "input_scale"):
                name = f"{prefix}.{projection}.{suffix}"
                if name not in sources:
                    raise ValueError(f"{name} is required for calibrated NVFP4 activations")
                value = sources[name]
                if (value.device.type != "cpu" or value.dtype != torch.float32
                        or value.numel() != 1 or not bool((torch.isfinite(value) & (value > 0)).all())):
                    raise ValueError(f"{name} requires a positive finite CPU FP32 scalar")
                scales[projection, suffix] = value.item()
        for suffix in ("weight_scale_2", "input_scale"):
            if scales["up_proj", suffix] != scales["gate_proj", suffix]:
                raise ValueError(f"{prefix}: fused gate/up {suffix} must be identical")
        for values, key in zip(vectors, (("up_proj", "weight_scale_2"), ("down_proj", "weight_scale_2"),
                                        ("up_proj", "input_scale"), ("down_proj", "input_scale")), strict=True):
            values.append(scales[key])
    result = tuple(torch.tensor(values, dtype=torch.float32) for values in vectors)
    if not bool((result[2] == result[2][0]).all()):
        raise ValueError("Inkling2 routed experts require one shared input activation scale per layer")
    result = (*result[:2], result[2].reciprocal(), result[3].reciprocal())
    if any(not bool(torch.isfinite(value).all()) for value in result):
        raise ValueError("Inkling2 expert activation reciprocal scales must remain finite in FP32")
    return result


def _exl3_layer_prefix(sources, layer_index):
    for root in ("model.llm", TEXT_PREFIX):
        prefix = f"{root}.layers.{layer_index}.mlp.experts"
        if f"{prefix}.0.gate_proj.trellis" in sources:
            return prefix
    return None


def _load_exl3_experts(loader, layer_index, *, shard):
    """Load one layer's native EXL3 MCG routed experts directly into persistent GPU storage."""
    from b12x.moe import fused_moe as moe
    from b12x.moe._shared.trellis_codebooks import MCG_MULTIPLIER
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
    from ignition.preparation.persistent import persistent_empty

    c = loader.config.text
    if type(layer_index) is not int or not 0 <= layer_index < c.layers:
        raise ValueError(f"Inkling2 expert layer index must be in [0, {c.layers})")
    first, last = shard.partition(c.intermediate, alignment=128)
    local_i = last - first
    t0, t1 = first // 16, last // 16
    h_tiles = c.hidden // 16
    i_tiles = local_i // 16
    sources = loader._sources
    layer_prefix = _exl3_layer_prefix(sources, layer_index)
    if layer_prefix is None:
        raise KeyError(f"layer {layer_index}: missing EXL3 expert trellis tensors")

    p0 = f"{layer_prefix}.0"
    fc1_bits = int(sources[f"{p0}.gate_proj.trellis"].shape[-1]) // 16
    up_bits = int(sources[f"{p0}.up_proj.trellis"].shape[-1]) // 16
    fc2_bits = int(sources[f"{p0}.down_proj.trellis"].shape[-1]) // 16
    if fc1_bits != up_bits:
        raise ValueError(
            f"layer {layer_index}: gate ({fc1_bits}b) and up ({up_bits}b) trellis bitrates must match"
        )
    if fc1_bits not in (2, 3, 4, 5, 6) or fc2_bits not in (2, 3, 4, 5, 6):
        raise ValueError(
            f"layer {layer_index}: unsupported EXL3 bitrates fc1={fc1_bits}, fc2={fc2_bits}"
        )

    device = loader.device
    w13 = persistent_empty((2, c.experts, h_tiles, i_tiles, 16 * fc1_bits), dtype=torch.int16, device=device)
    w2 = persistent_empty((c.experts, i_tiles, h_tiles, 16 * fc2_bits), dtype=torch.int16, device=device)
    inter = persistent_empty((c.experts, 3 * local_i), dtype=torch.float16, device=device)
    down_svh = persistent_empty((c.experts, c.hidden), dtype=torch.float16, device=device)
    gate_suh_tmp = torch.empty((c.experts, c.hidden), dtype=torch.float16, device=device)
    up_suh_tmp = torch.empty((c.experts, c.hidden), dtype=torch.float16, device=device)

    mcg_names = [
        f"{layer_prefix}.{e}.{proj}.mcg"
        for e in range(c.experts)
        for proj in ("gate_proj", "up_proj", "down_proj")
        if f"{layer_prefix}.{e}.{proj}.mcg" in sources
    ]
    if mcg_names:
        mcg_tensors = loader.load_tensors(mcg_names, temporary=True)
        mcg_values = torch.stack([t.reshape(()) for t in mcg_tensors]).to("cpu").tolist()
        for mcg_name, raw_val in zip(mcg_names, mcg_values, strict=True):
            mcg_val = int(raw_val) & 0xFFFFFFFF
            if mcg_val != MCG_MULTIPLIER:
                raise ValueError(f"{mcg_name}: expected MCG {MCG_MULTIPLIER:#x}, got {mcg_val:#x}")

    for e in range(c.experts):
        pre = f"{layer_prefix}.{e}"
        g_src = sources[f"{pre}.gate_proj.trellis"]
        u_src = sources[f"{pre}.up_proj.trellis"]
        d_src = sources[f"{pre}.down_proj.trellis"]
        if (g_src.shape != (h_tiles, c.intermediate // 16, 16 * fc1_bits)
                or u_src.shape != (h_tiles, c.intermediate // 16, 16 * fc1_bits)
                or d_src.shape != (c.intermediate // 16, h_tiles, 16 * fc2_bits)):
            raise ValueError(f"{pre}: inhomogeneous expert trellis shape within layer {layer_index}")
        loader._copy(w13[0, e], g_src[:, t0:t1, :])
        loader._copy(w13[1, e], u_src[:, t0:t1, :])
        loader._copy(w2[e], d_src[t0:t1, :, :])
        loader._copy(gate_suh_tmp[e], sources[f"{pre}.gate_proj.suh"], numeric=False)
        loader._copy(up_suh_tmp[e], sources[f"{pre}.up_proj.suh"], numeric=False)
        loader._copy(inter[e, :local_i], sources[f"{pre}.gate_proj.svh"][first:last])
        loader._copy(inter[e, local_i:2 * local_i], sources[f"{pre}.up_proj.svh"][first:last])
        loader._copy(inter[e, 2 * local_i:], sources[f"{pre}.down_proj.suh"][first:last])
        loader._copy(down_svh[e], sources[f"{pre}.down_proj.svh"])
    loader._session.flush()

    shared_suh = bool(
        torch.equal(gate_suh_tmp, gate_suh_tmp[:1].expand_as(gate_suh_tmp))
        and torch.equal(up_suh_tmp, up_suh_tmp[:1].expand_as(up_suh_tmp))
    )
    if shared_suh:
        gate_suh = persistent_empty((1, c.hidden), dtype=torch.float16, device=device)
        gate_suh.copy_(gate_suh_tmp[:1])
        if torch.equal(gate_suh_tmp[:1], up_suh_tmp[:1]):
            up_suh = gate_suh
        else:
            up_suh = persistent_empty((1, c.hidden), dtype=torch.float16, device=device)
            up_suh.copy_(up_suh_tmp[:1])
    else:
        gate_suh = persistent_empty((c.experts, c.hidden), dtype=torch.float16, device=device)
        gate_suh.copy_(gate_suh_tmp)
        up_suh = persistent_empty((c.experts, c.hidden), dtype=torch.float16, device=device)
        up_suh.copy_(up_suh_tmp)
    del gate_suh_tmp, up_suh_tmp

    trellis_cfg = TrellisConfig(
        version=2,
        codebook=TrellisCodebook.MCG,
        rate=TrellisRateConfig(granularity=RateGranularity.UNIFORM),
        transform=TrellisTransformConfig(
            projection=TrellisProjectionTransform(kind="scaled_hadamard", block_size=128),
            expert=TrellisExpertTransform(kind="none"),
        ),
        scale=TrellisScaleConfig(
            input_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_LAYER if shared_suh else ScaleGranularity.PER_EXPERT,
                gains=ScaleGranularity.NONE,
            ),
            intermediate_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT, gains=ScaleGranularity.NONE
            ),
            output_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT, gains=ScaleGranularity.NONE
            ),
        ),
    )
    source = moe.TrellisSource(
        config=trellis_cfg,
        uniform_bits=fc1_bits,
        fc2_uniform_bits=fc2_bits,
    )
    plan = moe.plan_weights(
        source=source,
        activation=moe.ActivationSpec(
            mode="a16",
            nonlinearity="situ",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=moe.MoEGeometry(
            num_experts=c.experts,
            hidden_size=c.hidden,
            intermediate_size=local_i,
        ),
    )
    prepared = moe.prepare_weights(
        plan=plan,
        weights=moe.NativeTrellisWeights(
            w13=w13,
            w2=w2,
            gate_suh=gate_suh,
            up_suh=up_suh,
            intermediate_rotations=inter,
            down_svh=down_svh,
        ),
        device=device,
        allocate=persistent_empty,
    )
    representation = prepared.representation
    if representation is None or representation.value.trellis is None:
        raise ValueError("EXL3 preparation did not retain its Trellis scale tables")
    return prepared


def load_experts(loader, layer_index, *, shard, a16_max_tokens=64):
    """Load one layer's routed experts in its checkpoint precision and layout."""
    if f"model.llm.layers.{layer_index}.mlp.experts.w13_weight" in loader._sources:
        from .mini_experts import load_experts as load_mini_experts
        return load_mini_experts(loader, layer_index, shard=shard)
    if (
        _exl3_layer_prefix(loader._sources, layer_index) is not None
        or getattr(getattr(loader, "config", None), "quantization", {}).get("quant_method") == "exl3"
    ):
        return _load_exl3_experts(loader, layer_index, shard=shard)
    if type(layer_index) is not int or not 0 <= layer_index < 48:
        raise ValueError("Inkling2 expert layer index must be in [0, 48)")
    prefixes = tuple(f"model.language_model.layers.{layer_index}.mlp.experts.{expert}" for expert in range(384))
    return loader.load_fp4_experts(
        prefixes, hidden_size=4608, intermediate_size=2304,
        intermediate_range=shard.partition(2304, alignment=64),
        format="nvfp4", activation_mode="a4", activation="situ", w13_layout="w13",
        a16_max_tokens=a16_max_tokens,
        scale_vectors=_expert_scale_vectors(loader._sources, prefixes),
        input_scale_name="input_scale",
    )
