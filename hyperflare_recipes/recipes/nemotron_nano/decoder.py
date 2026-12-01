# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-Nano heterogeneous residual blocks (Mamba + Attention + Dense MLP)."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.mlp import PreparedUngatedMLP
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.examples import declaration_tensor

from ..nemotron_h.decoder import mamba_metadata

from .attention import PreparedAttention
from .config import ModelConfig
from .mamba import PreparedMamba


@dataclass(frozen=True)
class Scratch:
    """Per-graph activation buffers."""
    activations: torch.Tensor
    normalized: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, tokens, rows, config: ModelConfig, device, *, examples=None,
                 role="nemotron_nano.target"):
        def empty(field, shape):
            return declaration_tensor(examples, role + "." + field, shape, torch.bfloat16, device)
        return cls(
            empty("activations", (tokens, config.hidden)),
            empty("normalized", (tokens, config.hidden)),
            empty("hidden", (rows, config.hidden)),
            empty("local_logits", (rows, config.vocabulary)),
            empty("logits", (rows, config.vocabulary)))

    def rows(self, tokens, rows):
        return type(self)(self.activations[:tokens], self.normalized[:tokens],
                          self.hidden[:rows], self.local_logits[:rows], self.logits[:rows])


class PreparedDecoder:
    """Dense Nemotron-Nano decoder: embedding → [norm + mixer]* → final norm → head."""

    def __init__(self, weights, scratch, metadata, pool, *, mode, session, name, workspace,
                 coordinator=None, vocabulary_runtime=None, examples=None):
        self.weights, self.scratch, self.pool, self.session = weights, scratch, pool, session
        config, source = weights.config, scratch.normalized
        self.embedding = PreparedEmbedding(
            weights.embedding, metadata.token_ids, scratch.activations,
            num_rows=metadata.live_counts[:1], session=session, name=name + ".embedding")
        self.mode = mode
        self.kv_scale = persistent_copy(torch.ones(1, device=source.device, dtype=torch.float32))
        self.width = metadata.max_query_tokens if mode == "verify" else 1

        self.layers = []
        previous = None
        for index, w in enumerate(weights.layers):
            prefix, kind = f"{name}.layer{index}", config.layers[index]
            norm = PreparedRMSNorm(
                scratch.activations, w["norm"], source,
                eps=config.text["layer_norm_epsilon"], residual=previous,
                session=session, name=prefix + ".norm")
            kwargs = dict(session=session, name=prefix, workspace=workspace, examples=examples)

            if kind == "M":
                block = PreparedMamba(
                    w, source, pool.recurrent(index), mamba_metadata(metadata), config,
                    mode=mode, verification_width=self.width, **kwargs)
            elif kind == "*":
                key, value = pool.attention(index, config)
                block = PreparedAttention(
                    w, source, metadata, key, value, config, mode=mode,
                    tuning_page_count=int(pool.memory_capacity[1].item()),
                    key_scale=self.kv_scale, value_scale=self.kv_scale, **kwargs)
            else:  # "-" → Dense MLP
                intermediate_size = config.raw["intermediate_size"]
                tokens = source.shape[0]
                projected = declaration_tensor(
                    examples, "nemotron_nano.mlp.projected", (tokens, intermediate_size),
                    torch.bfloat16, source.device)
                intermediate = declaration_tensor(
                    examples, "nemotron_nano.mlp.intermediate", (tokens, intermediate_size),
                    torch.bfloat16, source.device)
                output_buf = declaration_tensor(
                    examples, "nemotron_nano.mlp.output", (tokens, config.hidden),
                    torch.bfloat16, source.device)
                block = PreparedUngatedMLP(
                    source, w["up"], w["down"], projected, intermediate, output_buf,
                    activation=config.raw["mlp_hidden_act"],
                    session=session, name=prefix, workspace=workspace)

            previous = source
            self.layers.append((norm, block, index, kind))

        self.final = PreparedRMSNorm(
            scratch.activations, weights.norm, source,
            eps=config.text["layer_norm_epsilon"], residual=previous,
            session=session, name=name + ".norm_f")
        self.head = PreparedVocabularyProjection(
            scratch.hidden, weights.head, scratch.local_logits, scratch.logits,
            runtime=vocabulary_runtime, coordinator=coordinator, session=session,
            name=name + ".head", activation_mode="auto", workspace=workspace)

    def release_outputs(self):
        """Detach output buffers from the session after graph capture."""
        self.embedding.functional(session=self.session, dynamic_inputs=True)
        self.layers = tuple(
            (norm.functional(), block.functional(session=self.session), index, kind)
            for norm, block, index, kind in self.layers)
        self.final = self.final.functional()
        self.head.functional(session=self.session)
        self.scratch = None

    def __call__(self, metadata):
        """Run one forward pass through all layers."""
        m = metadata
        records = {}
        recurrent_metadata = mamba_metadata(m)
        residual, output = self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1]), None
        for index, (norm, block, layer_index, kind) in enumerate(self.layers):
            normalized = norm(residual, output)
            if kind == "M":
                state = self.pool.recurrent(layer_index)
                output = block(normalized, recurrent_metadata, state)
            elif kind == "*":
                key, value = self.pool.attention(layer_index, self.weights.config)
                output = block(normalized, m, key, value)
            else:  # "-"
                output = block(normalized)
        normalized = self.final(residual, output)
        hidden = normalized[m.sample_indices]
        logits = self.head(hidden)
        return hidden, logits, None, records
