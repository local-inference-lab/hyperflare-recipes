# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ergo feed-forward layers: dense ReLU² MLP and Pure-TP or replicated-input EP routed + shared ReLU² MoE."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.collectives import ConcurrentAllReduce, PreparedChunkedAllReduce, _roce
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import PreparedUngatedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.route_finalizer import PreparedPerExpertRouteFinalizer
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor


class PreparedDenseMLP(torch.nn.Module):
    """Layer-0 TP-sharded ungated ReLU² dense MLP."""

    def __init__(
        self,
        weights,
        config,
        shard,
        source: torch.Tensor,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples,
    ):
        super().__init__()
        tokens, device = source.shape[0], source.device
        first, last = shard.partition(config.first_dense_intermediate_size, alignment=64)
        local_inter = last - first

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.dense." + role, shape, dtype, device)

        projected_ex = example("projected", (tokens, local_inter))
        intermediate_ex = example("intermediate", (tokens, local_inter))
        partial_ex = example("partial", (tokens, config.hidden))
        reduced_ex = example("reduced", (tokens, config.hidden))

        self.mlp = PreparedUngatedMLP(
            source,
            weights.up,
            weights.down,
            projected_ex,
            intermediate_ex,
            partial_ex,
            activation="relu2",
            session=session,
            name=name + ".mlp",
            workspace=workspace,
        ).functional(session=session)
        self.reduce = PreparedChunkedAllReduce(
            partial_ex,
            reduced_ex,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".reduce",
        ).functional(session=session)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.mlp(hidden))


def _single_allreduce_fits(runtime, tensor: torch.Tensor) -> bool:
    """Whether `tensor` fits in a single unchunked AllReduce on `runtime`."""
    if runtime is None:
        return False
    if _roce(runtime):
        return tensor.numel() * tensor.element_size() <= max(runtime.max_size, runtime.pipe_bytes)
    from b12x.comm import pcie

    if isinstance(runtime, pcie.DmaAllReduce):
        return tensor.numel() * tensor.element_size() <= runtime.max_bytes and bool(runtime.should_allreduce(tensor))
    accepts = runtime.for_stream().should_allreduce if runtime.algorithm == "oneshot" else runtime.should_allreduce
    return bool(accepts(tensor))


def _localize_route_ids(ids: torch.Tensor, offset: torch.Tensor, local_experts: int) -> torch.Tensor:
    """Map global expert IDs to this rank's [0, local_experts) range, masking non-local slots to -1."""
    shifted = ids - offset
    return shifted.masked_fill((shifted < 0) | (shifted >= local_experts), -1)


class PreparedMoE(torch.nn.Module):
    """Ergo MoE: sigmoid router, raw-route experts, per-expert RMSNorm (Pure-TP or replicated-input EP), and shared expert."""

    def __init__(
        self,
        weights,
        config,
        shard,
        source: torch.Tensor,
        metadata,
        *,
        runtime,
        route_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples,
        overlap: bool = True,
        expert_parallel: bool = False,
        expert_offset: torch.Tensor | None = None,
    ):
        super().__init__()
        tokens, device = source.shape[0], source.device
        hidden = config.hidden
        top_k = config.top_k
        num_experts = config.num_experts
        self.expert_parallel = bool(expert_parallel and shard.world_size > 1)
        if self.expert_parallel:
            e0, e1 = shard.partition(num_experts)
            local_experts = e1 - e0
            if expert_offset is None:
                expert_offset = persistent_copy(torch.tensor([e0], dtype=torch.int32, device=device))
                record_numeric_tensor(expert_offset)
            self.expert_offset = expert_offset
        else:
            local_experts = num_experts
            self.expert_offset = None
        self.local_experts = local_experts
        shared_first, shared_last = shard.partition(config.shared_intermediate_size, alignment=64)
        local_shared = shared_last - shared_first

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.moe." + role, shape, dtype, device)

        router_logits_ex = example("router_logits", (tokens, num_experts), torch.float32)
        routes_scratch = RouterScratch.allocate(tokens, device, experts=num_experts, top_k=top_k)
        raw_routes_ex = example("raw_routes", (tokens, top_k, hidden))
        reduced_routes_ex = example("reduced_routes", (tokens, top_k, hidden))
        routed_out_ex = example("routed_out", (tokens, hidden))

        self.router_proj = UnquantizedProjection(
            source,
            weights.router,
            router_logits_ex,
            session=session,
            name=name + ".router",
        ).functional(session=session)
        self.router = PreparedRouter(
            router_logits_ex,
            routes_scratch,
            session=session,
            name=name + ".routing",
            score_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=config.routed_scaling_factor,
            correction_bias=weights.router_bias,
            num_valid_tokens=metadata.live_counts[:1],
        ).functional(session=session)
        route_width = top_k * hidden
        if self.expert_parallel:
            combined_width = 2 * hidden
            combined_partial_ex = example("ep_combined_partial", (tokens, combined_width))
            combined_reduced_ex = example("ep_combined_reduced", (tokens, combined_width))
            route_reduce_op = PreparedChunkedAllReduce(
                combined_partial_ex,
                combined_reduced_ex,
                runtime=route_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".ep_combined_reduce",
            )
            bounds = tuple(route_reduce_op.bounds)
            step = bounds[0][1] - bounds[0][0] if bounds else 0
            self.fused_reduce = False
            self.pipelined = bool(
                overlap
                and isinstance(workspace, ScratchArena)
                and workspace.overlap
                and route_runtime is not None
                and not _roce(route_runtime)
                and len(route_reduce_op.parts) > 1
                and not route_reduce_op.parts[0].single
                and step > 0
                and all(end - begin == step for begin, end in bounds)
            )
        else:
            combined_width = (top_k + 1) * hidden
            combined_partial_ex = example("combined_partial", (tokens, combined_width))
            combined_reduced_ex = example("combined_reduced", (tokens, combined_width))
            self.fused_reduce = bool(
                route_runtime is not None
                and route_runtime is runtime
                and _single_allreduce_fits(route_runtime, combined_partial_ex)
            )
            if self.fused_reduce:
                route_reduce_op = PreparedChunkedAllReduce(
                    combined_partial_ex,
                    combined_reduced_ex,
                    runtime=route_runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".combined_reduce",
                )
                bounds = ()
                step = 0
                self.pipelined = False
            else:
                route_reduce_op = PreparedChunkedAllReduce(
                    raw_routes_ex.view(tokens, route_width),
                    reduced_routes_ex.view(tokens, route_width),
                    runtime=route_runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".route_reduce",
                )
                bounds = tuple(route_reduce_op.bounds)
                step = bounds[0][1] - bounds[0][0] if bounds else 0
                self.pipelined = bool(
                    overlap
                    and isinstance(workspace, ScratchArena)
                    and workspace.overlap
                    and route_runtime is not None
                    and not _roce(route_runtime)
                    and len(route_reduce_op.parts) > 1
                    and not route_reduce_op.parts[0].single
                    and step > 0
                    and all(end - begin == step for begin, end in bounds)
                )
        self.pipeline_bounds = bounds

        if self.expert_parallel and self.pipelined:
            chunk_source_ex = example("chunk_source", (step, hidden))
            shared_up_ex = example("chunk_shared_up", (step, local_shared))
            shared_act_ex = example("chunk_shared_act", (step, local_shared))
            shared_partial_ex = example("chunk_shared_partial", (step, hidden))
            shared_mlp = PreparedUngatedMLP(
                chunk_source_ex,
                weights.shared_up,
                weights.shared_down,
                shared_up_ex,
                shared_act_ex,
                shared_partial_ex,
                activation="relu2",
                session=session,
                name=name + ".shared",
                workspace=workspace,
            )
        else:
            shared_up_ex = example("shared_up", (tokens, local_shared))
            shared_act_ex = example("shared_act", (tokens, local_shared))
            shared_partial_ex = example("shared_partial", (tokens, hidden))
            shared_reduced_ex = example("shared_reduced", (tokens, hidden))
            shared_mlp = PreparedUngatedMLP(
                source,
                weights.shared_up,
                weights.shared_down,
                shared_up_ex,
                shared_act_ex,
                shared_partial_ex,
                activation="relu2",
                session=session,
                name=name + ".shared",
                workspace=workspace,
            )

        if self.pipelined:
            chunk_source_ex = example("chunk_source", (step, hidden))
            chunk_raw_routes_ex = example("chunk_raw_routes", (step, top_k, hidden))
            chunk_reduced_routes_ex = (
                chunk_raw_routes_ex if self.expert_parallel else example("chunk_reduced_routes", (step, top_k, hidden))
            )
            chunk_routed_out_ex = example("chunk_routed_out", (step, hidden))
            # Reserve 4 SMs so cooperative routed-expert grids never deadlock
            # with concurrent auxiliary-stream DMA AllReduce reduction CTAs.
            self.experts = PreparedRoutedExperts(
                chunk_source_ex,
                weights.experts,
                routes_scratch.ids[:step],
                routes_scratch.weights[:step],
                chunk_raw_routes_ex,
                session=session,
                name=name + ".experts",
                workspace=workspace,
                reserve_sms=4,
            ).functional(session=session)
            parallel_plans = (
                self.experts.plan,
                shared_mlp.up_projection.plan,
                shared_mlp.down_projection.plan,
                shared_mlp.activation_plan,
            )
            self.concurrent_route_reduce = tuple(
                ConcurrentAllReduce(
                    part,
                    workspace=workspace,
                    session=session,
                    parallel_plans=parallel_plans,
                )
                for part in route_reduce_op.parts
            )
            self.route_reduce = route_reduce_op.functional(session=session)
            for cr in self.concurrent_route_reduce:
                cr.functional(session=session)
            self.finalize = PreparedPerExpertRouteFinalizer(
                chunk_reduced_routes_ex,
                weights.expert_output_norm,
                routes_scratch.weights[:step],
                routes_scratch.ids[:step],
                metadata.live_counts[:1],
                chunk_routed_out_ex,
                eps=config.eps,
                num_experts=local_experts,
            ).functional()
            self.shared_overlap = None
            self.shared_mlp = shared_mlp.functional(session=session)
        else:
            self.experts = PreparedRoutedExperts(
                source,
                weights.experts,
                routes_scratch.ids,
                routes_scratch.weights,
                raw_routes_ex,
                session=session,
                name=name + ".experts",
                workspace=workspace,
                router_plan=self.router.plan,
            ).functional(session=session)
            self.concurrent_route_reduce = None
            self.route_reduce = route_reduce_op.functional(session=session)
            self.finalize = PreparedPerExpertRouteFinalizer(
                raw_routes_ex if self.expert_parallel else reduced_routes_ex,
                weights.expert_output_norm,
                routes_scratch.weights,
                routes_scratch.ids,
                metadata.live_counts[:1],
                routed_out_ex,
                eps=config.eps,
                num_experts=local_experts,
            ).functional()
            if overlap:
                self.shared_overlap = ConcurrentSharedExpert(
                    shared_mlp,
                    parallel_plans=(self.router_proj.plan, self.experts.plan),
                    session=session,
                    workspace=workspace,
                ).functional(session=session)
                self.shared_mlp = None
            else:
                self.shared_overlap = None
                self.shared_mlp = shared_mlp.functional(session=session)

        if self.fused_reduce or self.expert_parallel:
            self.shared_reduce = None
        else:
            self.shared_reduce = PreparedChunkedAllReduce(
                shared_partial_ex,
                shared_reduced_ex,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".shared_reduce",
            ).functional(session=session)

        self.tokens = tokens
        self.top_k = top_k
        self.hidden = hidden

    def forward(self, hidden: torch.Tensor, metadata) -> tuple[torch.Tensor, torch.Tensor]:
        if self.expert_parallel:
            if self.pipelined:
                router_logits = self.router_proj(hidden)
                routes = self.router(router_logits, num_valid_tokens=metadata.live_counts[:1])
                local_ids = _localize_route_ids(routes.ids, self.expert_offset, self.local_experts)
                bounds = self.pipeline_bounds
                step = bounds[0][1] - bounds[0][0]
                combined_width = 2 * self.hidden

                def _chunk_partial(lo: int, hi: int) -> torch.Tensor:
                    chunk_hidden = hidden[lo:hi]
                    chunk_ids = local_ids[lo:hi]
                    chunk_weights = routes.weights[lo:hi]
                    raw_local = self.experts(chunk_hidden, chunk_ids, chunk_weights)
                    valid_chunk = (metadata.live_counts[:1] - lo).clamp(min=0)
                    routed_part = self.finalize.run(raw_local, chunk_weights, chunk_ids, valid_chunk)
                    shared_part = self.shared_mlp(chunk_hidden)
                    return torch.cat((routed_part, shared_part), dim=0).view(step, combined_width)

                lo0, hi0 = bounds[0]
                pending = self.concurrent_route_reduce[0].start(_chunk_partial(lo0, hi0))
                routed_chunks = []
                shared_chunks = []
                for idx in range(1, len(bounds)):
                    lo, hi = bounds[idx]
                    partial_next = _chunk_partial(lo, hi)
                    reduced_prev = self.concurrent_route_reduce[idx - 1].finish(pending, partial_next).view(
                        2 * step, self.hidden
                    )
                    pending = self.concurrent_route_reduce[idx].start(partial_next)
                    routed_chunks.append(reduced_prev[:step])
                    shared_chunks.append(reduced_prev[step:])
                reduced_last = self.concurrent_route_reduce[-1].finish(pending, routed_chunks[-1]).view(
                    2 * step, self.hidden
                )
                routed_chunks.append(reduced_last[:step])
                shared_chunks.append(reduced_last[step:])
                return torch.cat(routed_chunks, dim=0), torch.cat(shared_chunks, dim=0)

            pending_shared = self.shared_overlap.start(hidden) if self.shared_overlap is not None else None
            router_logits = self.router_proj(hidden)
            routes = self.router(router_logits, num_valid_tokens=metadata.live_counts[:1])
            local_ids = _localize_route_ids(routes.ids, self.expert_offset, self.local_experts)
            local_routes = self.experts(hidden, local_ids, routes.weights)
            if pending_shared is not None:
                shared_partial = self.shared_overlap.finish(pending_shared, local_routes)
            else:
                shared_partial = self.shared_mlp(hidden)
            routed_partial = self.finalize.run(local_routes, routes.weights, local_ids, metadata.live_counts[:1])
            combined_partial = torch.cat((routed_partial, shared_partial), dim=0).view(
                self.tokens, 2 * self.hidden
            )
            combined_reduced = self.route_reduce(combined_partial).view(2 * self.tokens, self.hidden)
            return combined_reduced[: self.tokens], combined_reduced[self.tokens :]

        if self.pipelined:
            router_logits = self.router_proj(hidden)
            routes = self.router(router_logits, num_valid_tokens=metadata.live_counts[:1])
            bounds = self.pipeline_bounds
            step = bounds[0][1] - bounds[0][0]
            route_width = self.top_k * self.hidden
            lo0, hi0 = bounds[0]
            partial_0 = self.experts(hidden[lo0:hi0], routes.ids[lo0:hi0], routes.weights[lo0:hi0])
            pending = self.concurrent_route_reduce[0].start(partial_0.view(step, route_width))
            # Hide shared expert MLP behind chunk 0's PCIe DMA AllReduce.
            shared_partial = self.shared_mlp(hidden)
            routed_chunks = []
            for idx in range(1, len(bounds)):
                lo, hi = bounds[idx]
                partial_next = self.experts(hidden[lo:hi], routes.ids[lo:hi], routes.weights[lo:hi])
                reduced_prev = self.concurrent_route_reduce[idx - 1].finish(pending, partial_next).view(
                    step, self.top_k, self.hidden
                )
                pending = self.concurrent_route_reduce[idx].start(partial_next.view(step, route_width))
                p_lo, p_hi = bounds[idx - 1]
                valid_prev = (metadata.live_counts[:1] - p_lo).clamp(min=0)
                routed_chunks.append(
                    self.finalize.run(reduced_prev, routes.weights[p_lo:p_hi], routes.ids[p_lo:p_hi], valid_prev)
                )
            last_lo, last_hi = bounds[-1]
            reduced_last = self.concurrent_route_reduce[-1].finish(pending, routed_chunks[-1]).view(
                step, self.top_k, self.hidden
            )
            valid_last = (metadata.live_counts[:1] - last_lo).clamp(min=0)
            routed_chunks.append(
                self.finalize.run(reduced_last, routes.weights[last_lo:last_hi], routes.ids[last_lo:last_hi], valid_last)
            )
            routed = torch.cat(routed_chunks, dim=0)
            shared = self.shared_reduce(shared_partial)
            return routed, shared

        pending_shared = self.shared_overlap.start(hidden) if self.shared_overlap is not None else None
        router_logits = self.router_proj(hidden)
        routes = self.router(router_logits, num_valid_tokens=metadata.live_counts[:1])
        partial_routes = self.experts(hidden, routes.ids, routes.weights)
        if pending_shared is not None:
            shared_partial = self.shared_overlap.finish(pending_shared, partial_routes)
        else:
            shared_partial = self.shared_mlp(hidden)
        if self.fused_reduce:
            route_rows = self.tokens * self.top_k
            combined_partial = torch.cat(
                (partial_routes.view(route_rows, self.hidden), shared_partial),
                dim=0,
            ).view(self.tokens, (self.top_k + 1) * self.hidden)
            combined_reduced = self.route_reduce(combined_partial).view(route_rows + self.tokens, self.hidden)
            reduced_routes = combined_reduced[:route_rows].view(self.tokens, self.top_k, self.hidden)
            shared = combined_reduced[route_rows:]
            routed = self.finalize.run(reduced_routes, routes.weights, routes.ids, metadata.live_counts[:1])
            return routed, shared
        reduced_routes = self.route_reduce(partial_routes.view(self.tokens, self.top_k * self.hidden)).view(
            self.tokens, self.top_k, self.hidden
        )
        routed = self.finalize.run(reduced_routes, routes.weights, routes.ids, metadata.live_counts[:1])
        shared = self.shared_reduce(shared_partial)
        return routed, shared
