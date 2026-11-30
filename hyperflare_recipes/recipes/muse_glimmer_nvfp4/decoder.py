# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Muse Glimmer decoder layers, dense SwiGLU MLP, and softcapped head."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.paged_resume import PreparedResume as _PreparedResume
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.examples import declaration_tensor

from .attention import AttentionScratch, PreparedAttention
from .model import decoder_layer, norm


def _softcap(logits: torch.Tensor, multiplier: float, softcap: float) -> torch.Tensor:
    return torch.tanh(logits * multiplier / softcap) * softcap


@dataclass(frozen=True)
class Scratch:
    embedding: torch.Tensor
    local_embedding: torch.Tensor
    normalized: torch.Tensor
    attention: AttentionScratch
    mlp: MLPScratch
    mlp_output: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens, samples, device, *, examples=None):
        def zeros(role, shape, dtype=torch.bfloat16):
            if examples is not None:
                return declaration_tensor(examples, "decoder." + role, shape, dtype, device)
            return torch.zeros(shape, dtype=dtype, device=device)

        first, last = shard.partition(config.intermediate, alignment=128)
        local_intermediate = last - first
        if examples is not None:
            mlp = MLPScratch(
                zeros("mlp.gate_up", (tokens, 2 * local_intermediate)),
                zeros("mlp.intermediate", (tokens, local_intermediate)),
                zeros("mlp.output", (tokens, config.hidden)),
            )
        else:
            mlp = MLPScratch.allocate(tokens, config.hidden, local_intermediate, device)
        attention = AttentionScratch.allocate(
            config, shard, tokens, device, requests=samples, examples=examples,
        )
        return cls(
            zeros("embedding", (tokens, config.hidden)),
            zeros("local_embedding", (tokens, config.hidden // shard.world_size)),
            zeros("normalized", (tokens, config.hidden)),
            attention,
            mlp,
            zeros("mlp_output", (tokens, config.hidden)),
            zeros("hidden", (samples, config.hidden)),
            zeros("local_logits", (samples, config.vocabulary_partition(shard)[2])),
            zeros("logits", (samples, config.vocabulary)),
        )

    def rows(self, tokens, samples):
        return Scratch(
            self.embedding[:tokens],
            self.local_embedding[:tokens],
            self.normalized[:tokens],
            self.attention.rows(tokens),
            self.mlp.rows(tokens),
            self.mlp_output[:tokens],
            self.hidden[:samples],
            self.local_logits[:samples],
            self.logits[:samples],
        )


class PreparedFeedForward(torch.nn.Module):
    def __init__(self, weights, scratch, *, runtime, coordinator, session, name, workspace):
        super().__init__()
        self.mlp = PreparedMLP(
            scratch.normalized, weights.mlp,
            scratch.mlp.gate_up, scratch.mlp.intermediate, scratch.mlp.output,
            session=session, name=name, workspace=workspace,
        ).functional(session=session)
        self.reduction = PreparedAllReduce(
            scratch.mlp.output, scratch.mlp_output,
            runtime=runtime, coordinator=coordinator, session=session, name=name + ".reduce",
        ).functional(session=session)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = hidden_states.shape
        return self.reduction(self.mlp(hidden_states.reshape(-1, shape[-1]))).view(shape)


class PreparedDecoder:
    def __init__(self, weights, scratch, metadata, pool, *, mode, runtime, embedding_runtime,
                 vocabulary_runtime, coordinator, session, name, workspace, examples=None,
                 scoring=None, vision_state=None):
        self.weights = weights
        self.scratch = scratch
        self.pool = pool
        self.verify = mode == "verify"
        self.vision_state = vision_state if mode == "prefill" else None
        c = weights.config.text
        self.embedding = PreparedShardedEmbedding(
            weights.embedding, metadata.token_ids, scratch.local_embedding, scratch.embedding,
            runtime=embedding_runtime, coordinator=coordinator, session=session,
            name=name + ".embedding", num_rows=metadata.live_counts[:1],
        ).functional(session=session, dynamic_inputs=True)
        self.embedding_norm = norm("rms", dimension=c["hidden_size"], eps=c["rms_norm_eps"], with_scale=False)
        self.layers = []
        for index, w in enumerate(weights.layers):
            prefix = f"{name}.layer{index}"
            attention = PreparedAttention(
                index, w, weights.config, weights.shard, scratch.normalized, scratch.attention,
                metadata, pool, mode=mode, runtime=runtime, coordinator=coordinator,
                session=session, name=prefix + ".attention", workspace=workspace,
            )
            feedforward = PreparedFeedForward(
                w, scratch, runtime=runtime, coordinator=coordinator,
                session=session, name=prefix + ".mlp", workspace=workspace,
            )
            self.layers.append(decoder_layer(weights.config, w, attention, feedforward))
        self.norm = norm("rms", weights.norm, dimension=c["hidden_size"], eps=c["rms_norm_eps"])
        self.target_layers = () if weights.draft is None else tuple(weights.config.draft.target_layers)
        # Read during preparation by components/paged_generation.py and components/parallel_draft.py
        # to declare DFlash2 context projections before release_outputs() clears declaration storage.
        if self.target_layers:
            aux_shape = (scratch.embedding.shape[0], len(self.target_layers) * c["hidden_size"])
            self.auxiliary = (
                declaration_tensor(examples, "decoder.auxiliary", aux_shape, torch.bfloat16, scratch.embedding.device)
                if examples is not None
                else torch.zeros(aux_shape, dtype=torch.bfloat16, device=scratch.embedding.device)
            )
        else:
            self.auxiliary = None
        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                scratch.embedding, weights.head, vocabulary=weights.config.vocabulary,
                session=session, coordinator=coordinator, name=name + ".prompt",
            )
        )
        self.head = PreparedVocabularyProjection(
            scratch.hidden, weights.head, scratch.local_logits, scratch.logits,
            runtime=vocabulary_runtime, coordinator=coordinator, session=session,
            name=name + ".head", workspace=workspace,
        ).functional(session=session)
        self.output_multiplier = c["output_multiplier"]
        self.softcap = c["final_logit_softcapping"]

    def release_outputs(self) -> None:
        self.scratch = self.auxiliary = None

    def __call__(self, metadata):
        m = metadata
        hidden = self.embedding_norm(self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1]))
        if self.vision_state is not None:
            self.vision_state.inject(m, hidden)
        records = [] if self.verify else None
        taps = {} if self.target_layers else None
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden, metadata=m, records=records)
            if taps is not None and index in self.target_layers:
                taps[index] = hidden
        auxiliary = torch.cat([taps[i] for i in self.target_layers], dim=-1) if taps else None
        if self.scoring is not None:
            normalized = self.norm(hidden)
            for start, count, projection, reduction in self.scoring.parts:
                scores = _softcap(projection(normalized[start:start + count]), self.output_multiplier, self.softcap)
                reduction(scores)
            sampled = normalized[m.sample_indices]
        else:
            sampled = self.norm(hidden[m.sample_indices])
        logits = _softcap(self.head(sampled), self.output_multiplier, self.softcap)
        return sampled, logits, auxiliary, records

    def commit(self, counts: torch.Tensor, records, metadata) -> None:
        for layer, record in zip(self.layers, records, strict=True):
            layer.self_attn.commit(counts, record, metadata)


class PreparedResume(_PreparedResume):
    def __init__(self, weights, *args, **kwargs):
        super().__init__(weights, *args, **kwargs)
        c = weights.config.text
        self.output_multiplier = c["output_multiplier"]
        self.softcap = c["final_logit_softcapping"]

    def __call__(self):
        validation, present = self.state.validate()
        totals = self.validation(validation)
        hidden = self.state.gather(totals, present=present)
        logits = _softcap(self.projection(hidden), self.output_multiplier, self.softcap)
        self.completion.run(logits)


__all__ = ["PreparedDecoder", "PreparedResume", "Scratch"]
