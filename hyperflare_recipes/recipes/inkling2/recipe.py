# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2 checkpoint declarations and preparation entry points."""

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext, ParameterScope, RecipeParameters, SpeculationParameters, VisionParameters, param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    PackedPrefillParameters,
)

from .frontend import SAMPLING_DEFAULTS

# Pinned incoai/Inkling-2-Mini-DFlash2 safetensors byte count (matches dflash.WEIGHT_BYTES;
# kept inline so recipe declaration import stays free of torch/dflash2_preparation).
_DFLASH_WEIGHT_BYTES = 989_966_848


def resolve_speculative_method(speculation) -> str:
    return "dspark" if speculation is None or not speculation.method else speculation.method


def _check_small_csf_support() -> None:
    """Fail closed at planning time if the installed b12x lacks dual NVFP4 A4/A16 SiTU CSF."""
    try:
        import torch
        from b12x.moe import fused_moe as moe

        moe.plan_weights(
            source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
            activation=moe.ActivationSpec(
                mode="a4", nonlinearity="situ", io_dtype=torch.bfloat16, a16_max_tokens=64,
            ),
            geometry=moe.MoEGeometry(num_experts=384, hidden_size=4608, intermediate_size=576),
            constraints=moe.WeightPlanConstraints(scale_compression="csf"),
        )
    except Exception as error:
        raise UsageError(
            "--expert-scale-compression csf: installed flashinfer/b12x does not support dual"
            f" NVFP4 A4/A16 SiTU CSF scale compression ({error})"
        ) from error


# Delta between FP8 and NVFP4-4o6k global KV page/partial-page bytes on Inkling-2-Mini TP1
# (8 global layers x 128 tokens x 8 kv_heads x (128 B data -> 64 B data + 8 B scale) x 2 K/V).
_MINI_NVFP4_KV_PAGE_SAVINGS = 917_504


def _check_nvfp4_kv_support() -> None:
    """Fail closed if the installed b12x lacks NVFP4 (4o6k) paged KV support."""
    try:
        from b12x.attention import paged_decode, paged_kv_write, paged_nvfp4

        if not paged_nvfp4.supports(
            kv_format="nvfp4_4o6k",
            num_q_heads=24,
            num_kv_heads=8,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=128,
            causal=True,
            has_sinks=True,
            sink_layout="row",
            has_factored_relative_bias=True,
        ):
            raise RuntimeError("b12x.attention.paged_nvfp4 does not support Inkling-2-Mini nvfp4_4o6k")
        if not paged_decode.supports(
            kv_dtype="nvfp4_4o6k",
            num_q_heads=24,
            num_kv_heads=8,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=128,
            max_q_per_req=8,
            causal=True,
            has_sinks=True,
            sink_layout="row",
            has_relative_bias=True,
        ):
            raise RuntimeError("b12x.attention.paged_decode does not support Inkling-2-Mini nvfp4_4o6k")
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device="cuda:0",
                num_kv_heads=8,
                head_dim_k=128,
                head_dim_v=128,
                page_size=128,
                kv_dtype="nvfp4_4o6k",
            )
        )
    except Exception as error:
        raise UsageError(
            "--kv-cache-format nvfp4_4o6k: installed flashinfer/b12x does not support"
            f" NVFP4 (4o6k) paged KV attention ({error})"
        ) from error


@dataclass(frozen=True)
class Inkling2Parameters(RecipeParameters):
    """Preparation parameters for Inkling 2 checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        supported_scopes=("all", "with-vocabulary-head"),
        inherit_draft_body_methods=("dflash2",),
        inherit_draft_body_scopes=("all", "with-vocabulary-head"),
    )
    packed_prefill: PackedPrefillParameters = PackedPrefillParameters()
    draft_quantization: DraftQuantizationParameters | None = None
    kv_cache_format: str = param(
        "fp8",
        flag="--kv-cache-format",
        metavar="FORMAT",
        choices_attr="kv_cache_formats",
        enabled_fn=lambda g, _: len(g.kv_cache_formats) > 1,
        group="capacity and compression",
        manifest_key="kv_cache_format",
        dict_key="kv_cache_format",
        scope=ParameterScope.DEPLOYMENT,
        help="paged KV cache storage format for Inkling-2-Mini (fp8 or nvfp4_4o6k)",
        status_label=lambda v: f"kv cache format {v}" if v != "fp8" else None,
    )
    # Recipe capability constraint (picklable tuple, never a CLI flag or manifest entry).
    kv_cache_formats: tuple[str, ...] = ("fp8",)
    row_shard_prefill: bool = param(
        False,
        flag="--row-shard-prefill",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="full-row all-reduce",
        help="reduce eligible RoCE prefill branch outputs into one contiguous row shard per rank,"
             " run row-local mixtures, convolutions, and routing on that shard, and gather back to full rows",
        status_label=lambda v: "row-sharded prefill" if v else None,
    )
    # Recipe capability constraint (never a CLI flag or manifest entry).
    row_shard_prefill_world_sizes: tuple[int, ...] = (4,)

    def __post_init__(self):
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        if self.row_shard_prefill:
            sizes = tuple(size for size in sizes if size in self.row_shard_prefill_world_sizes)
        return sizes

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
        if self.expert_scale_compression.encoding is not None:
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--expert-scale-compression requires SM120/121 GPUs")
            if self.expert_scale_compression.encoding == "csf":
                _check_small_csf_support()
        if self.kv_cache_format not in self.kv_cache_formats:
            supported = ", ".join(self.kv_cache_formats)
            raise UsageError(
                f"--kv-cache-format {self.kv_cache_format!r} is not supported for {context.alias};"
                f" supported formats: {supported}"
            )
        if self.kv_cache_format != "fp8":
            if context.world_size is not None and context.world_size != 1:
                raise UsageError(
                    f"--kv-cache-format {self.kv_cache_format} is only supported at TP1"
                    f" (got TP{context.world_size})"
                )
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError(f"--kv-cache-format {self.kv_cache_format} requires SM120/121 GPUs")
            _check_nvfp4_kv_support()
        if self.row_shard_prefill:
            if context.world_size is not None:
                if context.world_size < 2:
                    raise UsageError("--row-shard-prefill requires tensor parallelism")
                if context.world_size not in self.row_shard_prefill_world_sizes:
                    if not self.row_shard_prefill_world_sizes:
                        raise UsageError(f"--row-shard-prefill is not supported for {context.alias}")
                    supported = ", ".join(map(str, self.row_shard_prefill_world_sizes))
                    raise UsageError(
                        f"--row-shard-prefill is not supported at TP{context.world_size} for {context.alias};"
                        f" supported tensor-parallel sizes: {supported}"
                    )
            elif not self.row_shard_prefill_world_sizes:
                raise UsageError(f"--row-shard-prefill is not supported for {context.alias}")
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("--row-shard-prefill is not qualified on SM103; select SM120 or SM121 GPUs")

    def adjust_rank_costs(self, costs, context: ParameterContext):
        costs = super().adjust_rank_costs(costs, context)
        if self.kv_cache_format == "nvfp4_4o6k" and context.world_size == 1:
            return replace(
                costs,
                page_bytes=costs.page_bytes - _MINI_NVFP4_KV_PAGE_SAVINGS,
                state_row_bytes=costs.state_row_bytes - _MINI_NVFP4_KV_PAGE_SAVINGS,
            )
        return costs


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    """Prepare Mini on one GPU or Small on four GPUs.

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


RECIPE = Recipe(name="inkling2", served_model_name="Inkling-2-Small-NVFP4", prepare=prepare, usage=usage,
    sampling_defaults=SAMPLING_DEFAULTS,
    checkpoints=(Checkpoint(alias="inkling-2-small-nvfp4", repository="/data/models/Inkling-2-Small-NVFP4",
        revision="local", architecture="Inkling2ForConditionalGeneration", stored_bytes=344_366_116_864,
        device_bytes=344_366_116_864, expansion_bytes=5_673_717_760, draft_bytes=2_684_203_392,
        # Conservative TP4 planning estimate (~3.58 GiB/rank below device_bytes), leaving
        # headroom for shared scale scratch and per-rank compression variance.
        scale_compressed_device_bytes={"csf": 329_000_000_000}),),
    context=1048576, page_tokens=128, max_images=4, image_bytes=32 << 20, verification_rows=0,
    parameters=Inkling2Parameters(
        max_concurrency=8, max_concurrency_limit=32, prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=7, max_draft_tokens=7, token_capacity=128,
                                          packed_verification=True, graph_budget=64),
        vision=VisionParameters(separable_encoder=True),
        draft_quantization=DraftQuantizationParameters(
            draft_head_choices=("nvfp4", "mxfp8"),
            draft_body_choices=("mxfp8",),
            draft_body_methods=("dspark",),
            default_method="dspark",
            markov_head_choices=("nvfp4", "mxfp8", "fp8"),
        ),
    ),
    ranks=MappingProxyType({4: RankCosts(29_130_752, 589_824, 5 << 30)}),
    plain_ranks=MappingProxyType({4: RankCosts(26_935_296, 524_288, 5 << 30)}))


# Mini benchmark defaults: temperature 1, top_p 1, no top-k
# filter, and neutral penalties. The TML encoder supplies reasoning effort 0.9.
MINI_SAMPLING_DEFAULTS = SamplingDefaults(temperature=1., top_p=1., top_k=-1)

MINI_RECIPE = replace(RECIPE, name="inkling2_mini", served_model_name="inkling-2-mini",
    sampling_defaults=MINI_SAMPLING_DEFAULTS,
    parameters=replace(RECIPE.parameters, max_concurrency_limit=32, prefill_chunk=8192,
        row_shard_prefill_world_sizes=(),
        speculation=SpeculationParameters(draft_tokens=7, max_draft_tokens=7, token_capacity=64,
                                          packed_verification=True, graph_budget=64,
                                          supported_methods=("dspark", "dflash2")),
        draft_quantization=DraftQuantizationParameters(
            draft_head_choices=("nvfp4", "mxfp8"),
            draft_body_choices=("mxfp8",),
            draft_body_methods=("dspark", "dflash2"),
            default_method="dspark",
            markov_head_choices=("nvfp4", "mxfp8", "fp8"),
        ),
        kv_cache_formats=("fp8", "nvfp4_4o6k")),
    checkpoints=(Checkpoint(alias="inkling-2-mini", repository="thinkingmachines/Inkling-2-Mini",
        revision="ed40e7da625f594fc9c4990f5f66be24873c22d7", architecture="Inkling2LoopForConditionalGeneration",
        stored_bytes=19_525_870_752, device_bytes=20_263_810_112, draft_bytes=737_939_360),
        Checkpoint(alias="tml-d24-varloop-research", repository="thinkingmachines/TML-d24-varloop-research",
        revision="657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2", architecture="Inkling2LoopForConditionalGeneration",
        served_model_name="TML-d24-varloop-research",
        stored_bytes=19_525_870_752, device_bytes=20_263_810_112, draft_bytes=737_939_360),),
    ranks=MappingProxyType({1: RankCosts(102_891_520, 2_359_296, 3 << 30)}),
    plain_ranks=MappingProxyType({1: RankCosts(98_435_072, 2_097_152, 3 << 30)}),
    speculative_methods=MappingProxyType({
        "dflash2": SpeculativeMethod(
            MappingProxyType({1: RankCosts(119_406_592, 2_097_152, 4 << 30)}),
            draft_bytes=_DFLASH_WEIGHT_BYTES,
            label="DFlash2",
            mixed_prefill=False,
        ),
    }))
