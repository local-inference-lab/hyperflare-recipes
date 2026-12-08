# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer 30B single-GPU NVFP4 text and vision preparation with the z-lab DFlash2 drafter."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import PromptLogprobsParameters, RecipeParameters, SpeculationParameters, VisionParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters


@dataclass(frozen=True)
class MuseGlimmerParameters(RecipeParameters):
    """Preparation parameters for Muse Glimmer 30B NVFP4."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if ranks is not None or plan.world_size != 1:
        raise ValueError("Muse Glimmer preparation runs on exactly one GPU")
    draft_snapshot = None
    if plan.speculation is not None:
        from huggingface_hub import snapshot_download
        from .draft_config import REPOSITORY, REVISION

        draft_snapshot = Path(snapshot_download(REPOSITORY, revision=REVISION, cache_dir=plan.hub_cache,
                                                allow_patterns=("config.json", "model.safetensors")))
    config = PreparationConfig(
        **common_preparation_kwargs(plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache,
                                    retain_graphs=retain_graphs),
        device=0, draft_snapshot=draft_snapshot)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


# Export VRAM inventory (RTX PRO 6000 Blackwell export at --max-concurrency 16): graph scratch pools 2,870.81 MiB +
# capture pool 1,126.00 MiB + disposable vision arena 843.03 MiB + other owned tensors 1,008.16 MiB + graph I/O
# 90.16 MiB.
_GRAPH_BYTES = 6_226_612_060

RECIPE = Recipe(name="muse_glimmer_nvfp4", served_model_name="Muse-Glimmer-30B",
    # `meta-models/Muse-Glimmer-30B` and `original-el8/Muse-Glimmer-30B-NVFP4` publish no sampling
    # parameters on their model cards; the recipe selects unit temperature with top-p and top-k
    # filtering disabled.
    sampling_defaults=SamplingDefaults(temperature=1., top_p=1., top_k=-1),
    prepare=prepare, usage=usage,
    checkpoints=(Checkpoint(alias="muse-glimmer-30b-w4a4", repository="original-el8/Muse-Glimmer-30B-NVFP4",
        revision="b47e1e9f77d9a86e18cda5e318c68c632a7fbe59", architecture="MuseGlimmerForConditionalGeneration",
        # `stored_bytes` is the index `total_size`, which covers the separate input-scale shard.
        # `device_bytes` holds every stored text and vision tensor (23,380,399,360 payload bytes) plus the drafter;
        # the export inventory's 28,885.60 MiB of resident weights exceeds that by the expanded block scales.
        stored_bytes=23_380_728_424, device_bytes=28_492_369_664, expansion_bytes=1_796_377_242,
        draft_bytes=5_544_328_424),),
    # Declared context 1,048,576 over the native 131,072; no rope scaling — the sliding layers are bounded at 2048
    # and the full layers carry no positional encoding, so the window is page-bound (ignition/planning.py).
    # Eight admitted requests by default and sixteen at `--max-concurrency 16` on one 96 GB RTX PRO 6000; 128 packed
    # target rows keep the full fifteen-draft depth through eight active requests (served acceptance puts 18% of
    # accepted drafts at depths 8-15) and seven at sixteen.
    context=1048576, page_tokens=128,
    parameters=MuseGlimmerParameters(
        max_concurrency=8, max_concurrency_limit=16, prefill_chunk=4096,
        # The packed round catalog is bounded by `graph_budget` (64 rounds: 17 + 18 + 16 + 13 across batches 8, 4, 2,
        # 1 by default; 9 + 16 + 16 + 13 + 10 across 16, 8, 4, 2, 1 at the ceiling); the manifest requires it declared.
        speculation=SpeculationParameters(draft_tokens=15, max_draft_tokens=15, token_capacity=128,
                                          packed_verification=True, graph_budget=64),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    max_images=4, image_bytes=32 << 20,
    verification_rows=0,
    # 39 FP8 sliding rings of 2048 × 2 × 128 per key/value, 13 paged full layers at 128-token pages, and with
    # drafting five FP8 draft rings of 2048 × 8 × 128: `continuation_layout` / `page_bytes` at TP1.
    ranks=MappingProxyType({1: RankCosts(62_914_560, 851_968, _GRAPH_BYTES)}),
    plain_ranks=MappingProxyType({1: RankCosts(41_943_040, 851_968, _GRAPH_BYTES)}))
