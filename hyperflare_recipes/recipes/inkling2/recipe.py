# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2 checkpoint declarations and preparation entry points."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext, RecipeParameters, SpeculationParameters, VisionParameters,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters, NativeDenseActivationsParameters,
)

from .frontend import SAMPLING_DEFAULTS

# Pinned incoai/Inkling-2-Mini-DFlash2 safetensors byte count (matches dflash.WEIGHT_BYTES;
# kept inline so recipe declaration import stays free of torch/dflash2_preparation).
_DFLASH_WEIGHT_BYTES = 989_966_848


def resolve_speculative_method(speculation) -> str:
    return "dspark" if speculation is None or not speculation.method else speculation.method


@dataclass(frozen=True)
class Inkling2Parameters(RecipeParameters):
    """Preparation parameters for Inkling 2 checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    draft_quantization: DraftQuantizationParameters | None = None

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        spec = self.speculation
        method = resolve_speculative_method(spec)
        if (
            spec is not None
            and method == "dflash2"
            and context.checkpoint is not None
            and context.checkpoint.alias == "tml-d24-varloop-research"
        ):
            raise UsageError(
                "--speculative-method dflash2: pinned incoai/Inkling-2-Mini-DFlash2 is trained for"
                " inkling-2-mini, not tml-d24-varloop-research"
            )
        if (
            self.draft_quantization is not None
            and self.draft_quantization.markov_head_quantization is not None
            and spec is not None
            and method == "dflash2"
        ):
            raise UsageError("Inkling 2 DFlash2 does not use a Markov head")


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    """Prepare Mini on one GPU or Small on two (EXL3) or four (NVFP4) GPUs.

    With `ranks`, rank zero's multi-host rendezvous, each rank uses its own host's GPU 0.
    """
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank

    if plan.parameters.prompt_logprobs is not None and plan.parameters.prompt_logprobs.enabled:
        raise ValueError("Inkling 2 preparation does not capture prompt scoring graphs")
    draft_snapshot = None
    if plan.speculation is not None and resolve_speculative_method(plan.speculation) == "dflash2":
        from huggingface_hub import snapshot_download
        from .dflash import REPOSITORY, REVISION

        draft_snapshot = Path(snapshot_download(
            REPOSITORY, revision=REVISION, cache_dir=plan.hub_cache,
            allow_patterns=("config.json", "model.safetensors"),
        ))
    config = PreparationConfig(
        **common_preparation_kwargs(plan, compile_forwards=compile_forwards,
                                    kernel_cache=kernel_cache, retain_graphs=retain_graphs),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        draft_snapshot=draft_snapshot,
        benchmark_selection=plan.benchmark_selection,
    )
    if plan.world_size == 1:
        return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


# TP2 reserves 7 GiB for CUDA graph/workspace overhead (vs 5 GiB at TP4) because each
# rank holds twice the intermediate width and larger per-rank MoE/attention scratch.
_TP2_GRAPH_BYTES = 7 << 30
_TP4_GRAPH_BYTES = 5 << 30
_TP2_RANKS = {2: RankCosts(59_899_904, 1_310_720, _TP2_GRAPH_BYTES)}
_TP2_PLAIN_RANKS = {2: RankCosts(51_249_152, 1_048_576, _TP2_GRAPH_BYTES)}
_TP4_RANKS = {4: RankCosts(31_293_440, 655_360, _TP4_GRAPH_BYTES)}
_TP4_PLAIN_RANKS = {4: RankCosts(26_935_296, 524_288, _TP4_GRAPH_BYTES)}
# Replicated dense weights (vision tower ~0.9 GiB, routers, norms, sconv) plus persistent
# 256-byte allocation alignment overhead across 48 x 384 expert projections (~4 GiB total).
_EXL3_REPLICATED_OVERHEAD_BYTES = 4 << 30


def _inspect_exl3_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Size an Inkling-2 EXL3 MCG checkpoint accurately for TP2 planning."""
    config_path = metadata / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text())
    quant = raw.get("quantization_config")
    if not isinstance(quant, dict) or quant.get("quant_method") != "exl3":
        return None
    if str(quant.get("codebook", "")).lower() != "mcg":
        raise ValueError("Inkling 2 EXL3 preparation requires the 'mcg' codebook")
    index_path = metadata / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        files = {name for name in index.get("weight_map", {}).values() if name != "mtp.safetensors"}
        shard_sizes = [(metadata / name).stat().st_size for name in files if (metadata / name).is_file()]
        stored = sum(shard_sizes) if shard_sizes else int(index.get("metadata", {}).get("total_size", 0))
    else:
        shards = [p for p in metadata.glob("*.safetensors") if p.name != "mtp.safetensors"]
        stored = sum(p.stat().st_size for p in shards) if shards else replacement.stored_bytes
    mtp_path = metadata / "mtp.safetensors"
    draft_bytes = mtp_path.stat().st_size if mtp_path.is_file() else 0
    return replace(
        replacement,
        stored_bytes=stored + draft_bytes,
        device_bytes=stored + _EXL3_REPLICATED_OVERHEAD_BYTES + draft_bytes,
        expansion_bytes=0,
        draft_bytes=draft_bytes,
        # Plain dicts: multi-host preparation pickles the checkpoint for peer ranks.
        ranks=dict(_TP2_RANKS),
        plain_ranks=dict(_TP2_PLAIN_RANKS),
    )


RECIPE = Recipe(name="inkling2", served_model_name="Inkling-2-Small-NVFP4", prepare=prepare, usage=usage,
    inspect_replacement=_inspect_exl3_replacement,
    sampling_defaults=SAMPLING_DEFAULTS,
    checkpoints=(Checkpoint(alias="inkling-2-small-nvfp4", repository="/data/models/Inkling-2-Small-NVFP4",
        revision="local", architecture="Inkling2ForConditionalGeneration", stored_bytes=344_366_116_864,
        device_bytes=344_366_116_864, expansion_bytes=5_673_717_760, draft_bytes=2_684_203_392,
        # Plain dicts: multi-host preparation pickles the checkpoint for peer ranks.
        ranks=dict(_TP4_RANKS), plain_ranks=dict(_TP4_PLAIN_RANKS)),),
    context=1048576, page_tokens=128, max_images=4, image_bytes=32 << 20, verification_rows=0,
    parameters=Inkling2Parameters(
        max_concurrency=8, max_concurrency_limit=32, prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=7, max_draft_tokens=7, token_capacity=128,
                                          packed_verification=True, graph_budget=64),
        vision=VisionParameters(separable_encoder=True),
    ),
    ranks=MappingProxyType({**_TP2_RANKS, **_TP4_RANKS}),
    plain_ranks=MappingProxyType({**_TP2_PLAIN_RANKS, **_TP4_PLAIN_RANKS}))


# Mini benchmark defaults: temperature 1, top_p 1, no top-k
# filter, and neutral penalties. The TML encoder supplies reasoning effort 0.9.
MINI_SAMPLING_DEFAULTS = SamplingDefaults(temperature=1., top_p=1., top_k=-1)

MINI_RECIPE = replace(RECIPE, name="inkling2_mini", served_model_name="inkling-2-mini",
    inspect_replacement=None,
    sampling_defaults=MINI_SAMPLING_DEFAULTS,
    parameters=replace(RECIPE.parameters, max_concurrency_limit=8, prefill_chunk=8192,
        speculation=SpeculationParameters(draft_tokens=7, max_draft_tokens=7, token_capacity=64,
                                          packed_verification=True, graph_budget=64,
                                          supported_methods=("dspark", "dflash2")),
        draft_quantization=DraftQuantizationParameters(
            draft_head_choices=("nvfp4", "mxfp8"),
            draft_body_choices=("mxfp8",),
            draft_body_methods=("dflash2",),
            markov_head_choices=("nvfp4",),
        )),
    checkpoints=(Checkpoint(alias="inkling-2-mini", repository="thinkingmachines/Inkling-2-Mini",
        revision="ed40e7da625f594fc9c4990f5f66be24873c22d7", architecture="Inkling2LoopForConditionalGeneration",
        stored_bytes=19_525_870_752, device_bytes=20_263_810_112, draft_bytes=737_939_360),
        Checkpoint(alias="tml-d24-varloop-research", repository="thinkingmachines/TML-d24-varloop-research",
        revision="657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2", architecture="Inkling2LoopForConditionalGeneration",
        served_model_name="TML-d24-varloop-research",
        stored_bytes=19_525_870_752, device_bytes=20_263_810_112, draft_bytes=737_939_360),),
    ranks=MappingProxyType({1: RankCosts(107_347_968, 2_621_440, 3 << 30)}),
    plain_ranks=MappingProxyType({1: RankCosts(98_435_072, 2_097_152, 3 << 30)}),
    speculative_methods=MappingProxyType({
        "dflash2": SpeculativeMethod(
            MappingProxyType({1: RankCosts(119_406_592, 2_097_152, 4 << 30)}),
            draft_bytes=_DFLASH_WEIGHT_BYTES,
            label="DFlash2",
            mixed_prefill=False,
        ),
    }))
