# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-Nano-9B-v2 NVFP4 preparation and serving defaults."""

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults,
)
from ignition.parameters import RecipeParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters


@dataclass(frozen=True)
class NemotronNanoParameters(RecipeParameters):
    """Preparation parameters for Nemotron-Nano-9B-v2 checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress,
            retain_graphs=False, core_storage=None, ranks=None):
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("nemotron_nano preparation requires one local GPU")

    config = PreparationConfig(
        **common_preparation_kwargs(plan, compile_forwards=compile_forwards,
                                    kernel_cache=kernel_cache, retain_graphs=retain_graphs),
        device=0,
        stream_overlap=True,
    )
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"],
                      prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="nemotron_nano",
    served_model_name="NVIDIA-Nemotron-Nano-9B-v2",
    prepare=prepare, usage=usage,
    sampling_defaults=SamplingDefaults(
        temperature=1.0, top_p=0.95, top_k=-1, min_p=0.0,
        repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0),
    checkpoints=(
        Checkpoint(
            alias="nemotron-nano-9b-v2",
            repository="nvidia/NVIDIA-Nemotron-Nano-9B-v2-NVFP4",
            revision="8556c9164ddb43fe1f4f4ad730593b3c5e3f7328",
            architecture="NemotronHForCausalLM",
            stored_bytes=7_835_156_224,
            device_bytes=7_835_156_224,
        ),
    ),
    context=131072, page_tokens=128,
    parameters=NemotronNanoParameters(max_concurrency=8, max_concurrency_limit=16),
    benchmark_world_sizes=(1,),
    ranks=MappingProxyType({
        1: RankCosts(107_365_120, 524_288, 2 << 30),
    }),
    plain_ranks=MappingProxyType({
        1: RankCosts(86_876_416, 524_288, 2 << 30),
    }),
)
