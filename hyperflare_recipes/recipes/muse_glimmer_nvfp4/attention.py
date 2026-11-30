# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer grouped-query attention with separate gate projection and FP8 caches."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.window_attention import commit_window, stage_windows
from hyperflare_recipes.recipes.muse_spark.pool import KV_DTYPE, PAGE_TOKENS
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy

MAX_VERIFY_WIDTH = 16


@dataclass(frozen=True)
class AttentionScratch:
    projected: torch.Tensor
    gate: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    gated: torch.Tensor
    partial: torch.Tensor
    output: torch.Tensor
    window_key: torch.Tensor
    window_value: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens, device, *, requests=1, examples=None):
        geometries = [config.attention(i) for i in range(config.layers)]
        if len({(a.heads, a.kv_heads, a.key_dim, a.value_dim) for a in geometries}) != 1:
            raise ValueError("Muse Glimmer attention scratch requires uniform head geometry across layers")
        geometry = geometries[0]
        heads, kv_heads = geometry.local(shard)

        def zeros(role, shape, dtype=torch.bfloat16):
            if examples is not None:
                return declaration_tensor(examples, "attention." + role, shape, dtype, device)
            return torch.zeros(shape, dtype=dtype, device=device)

        window = max(a.window for a in geometries)
        pages = max(
            (tokens + max(window, 0) + PAGE_TOKENS - 1) // PAGE_TOKENS,
            requests * ((max(window, 0) + MAX_VERIFY_WIDTH + PAGE_TOKENS - 1) // PAGE_TOKENS),
        )
        qkv_width = heads * geometry.key_dim + kv_heads * (geometry.key_dim + geometry.value_dim)
        gate_width = heads * geometry.value_dim
        hidden = config.text["hidden_size"]
        return cls(
            zeros("projected", (tokens, qkv_width)),
            zeros("gate", (tokens, gate_width)),
            zeros("query", (tokens, heads, geometry.key_dim)),
            zeros("key", (tokens, kv_heads, geometry.key_dim)),
            zeros("value", (tokens, kv_heads, geometry.value_dim)),
            zeros("attended", (tokens, heads, geometry.value_dim)),
            zeros("gated", (tokens, gate_width)),
            zeros("partial", (tokens, hidden)),
            zeros("output", (tokens, hidden)),
            zeros("window_key", (pages, PAGE_TOKENS, kv_heads, geometry.key_dim), dtype=KV_DTYPE),
            zeros("window_value", (pages, PAGE_TOKENS, kv_heads, geometry.value_dim), dtype=KV_DTYPE),
        )

    def rows(self, tokens):
        return type(self)(*(
            getattr(self, name) if name.startswith("window_") else getattr(self, name)[:tokens]
            for name in self.__dataclass_fields__
        ))


def head_norm(values: torch.Tensor, eps: float) -> torch.Tensor:
    fp32 = values.float()
    return (fp32 * torch.pow(fp32.square().mean(-1, keepdim=True) + eps, -0.5)).to(values.dtype)


class PreparedAttention(torch.nn.Module):
    def __init__(self, layer, weights, config, shard, source, scratch, metadata, pool, *, mode,
                 runtime, coordinator, session, name, workspace):
        super().__init__()
        if mode not in ("prefill", "decode", "verify"):
            raise ValueError(f"unsupported Muse Glimmer attention mode: {mode}")
        geometry = config.attention(layer)
        heads, kv_heads = geometry.local(shard)
        tokens = source.shape[0]
        self.geometry = geometry
        self.mode = mode
        self.query_shape = (tokens, heads, geometry.key_dim)
        self.key_shape = (tokens, kv_heads, geometry.key_dim)
        self.value_shape = (tokens, kv_heads, geometry.value_dim)
        self.widths = (
            heads * geometry.key_dim,
            kv_heads * geometry.key_dim,
            kv_heads * geometry.value_dim,
            heads * geometry.value_dim,
        )
        self.inverse = (
            persistent_copy(
                1.0 / (geometry.theta ** (torch.arange(
                    0, geometry.rotary_dim, 2, dtype=torch.float32, device=source.device
                ) / geometry.rotary_dim))
            )
            if geometry.rotary_dim
            else None
        )
        self.eps = config.text["rms_norm_eps"]
        self.query_factor = config.text["qk_scale_factor"]
        self.projection = prepare_projection(
            source, weights.qkv, scratch.projected,
            session=session, name=name + ".qkv", workspace=workspace,
        ).functional(session=session)
        self.gate_projection = prepare_projection(
            source, weights.gate, scratch.gate,
            session=session, name=name + ".gate", workspace=workspace,
        ).functional(session=session)
        self.output_projection = prepare_projection(
            scratch.gated, weights.output, scratch.partial,
            session=session, name=name + ".output", workspace=workspace,
        ).functional(session=session)
        self.reduction = PreparedAllReduce(
            scratch.partial, scratch.output,
            runtime=runtime, coordinator=coordinator, session=session, name=name + ".reduce",
        ).functional(session=session)

        self.key_cache = pool.cache(layer, "key")
        self.value_cache = pool.cache(layer, "value")
        slots_example = torch.full_like(metadata.positions, -1)
        lengths_example = torch.zeros_like(metadata.lengths)
        self.writer = None
        self.commit_writer = None
        window = -1

        if geometry.window > 0:
            if mode in ("prefill", "verify"):
                rows = metadata.lengths.numel()
                key_view, value_view = scratch.window_key, scratch.window_value
                if mode == "verify":
                    pages_per_row = (geometry.window + metadata.max_query_tokens + PAGE_TOKENS - 1) // PAGE_TOKENS
                    key_view = key_view[:rows * pages_per_row]
                    value_view = value_view[:rows * pages_per_row]
                    self.commit_writer = PreparedPagedKVWriter(
                        scratch.key, scratch.value, self.key_cache, self.value_cache, slots_example,
                        session=session, name=name + ".commit", caller_owned_placeholders=True,
                    ).functional()
                self.staged_shapes = (tuple(key_view.shape), tuple(value_view.shape))
                self.pages = persistent_copy(
                    torch.arange(key_view.shape[0], dtype=torch.int32, device=source.device).view(rows, -1)
                )
                window = geometry.window - 1
                tuning_page_count = key_view.shape[0]
                attention = PreparedPagedAttention(
                    scratch.query, key_view, value_view, self.pages, lengths_example,
                    metadata.query_start_loc, scratch.attended, mode=mode, window=window,
                    tuning_page_count=tuning_page_count,
                    width=1 if mode == "prefill" else metadata.max_query_tokens,
                    session=session, workspace=workspace, name=name + ".attention",
                    caller_owned_placeholders=True,
                )
                self.attention = attention.functional(
                    session=session, k_cache=None, v_cache=None, cache_seqlens=None, cu_seqlens_q=None,
                )
            else:
                key_view = pool.window_pages(layer, "key")
                value_view = pool.window_pages(layer, "value")
                self.window_row_stride = pool.window_page_stride(layer)
                self.window_columns = persistent_copy(
                    torch.arange(geometry.window // PAGE_TOKENS, dtype=torch.int32, device=source.device)
                )
                pages_example = torch.zeros(
                    (metadata.lengths.numel(), self.window_columns.numel()),
                    dtype=torch.int32, device=source.device,
                )
                self.writer = PreparedPagedKVWriter(
                    scratch.key, scratch.value, key_view, value_view, slots_example,
                    session=session, name=name + ".cache_write", caller_owned_placeholders=True,
                ).functional()
                tuning_page_count = (
                    (int(pool.memory_capacity[0].item()) - 1) * self.window_row_stride
                    + geometry.window // PAGE_TOKENS
                )
                attention = PreparedPagedAttention(
                    scratch.query, key_view, value_view, pages_example, lengths_example,
                    metadata.query_start_loc, scratch.attended, mode=mode, window=-1,
                    tuning_page_count=tuning_page_count, width=metadata.max_query_tokens,
                    session=session, workspace=workspace, name=name + ".attention",
                    caller_owned_placeholders=True,
                )
                self.attention = attention.functional(
                    session=session, page_table=None, cache_seqlens=None, cu_seqlens_q=None,
                )
        else:
            self.writer = PreparedPagedKVWriter(
                scratch.key, scratch.value, self.key_cache, self.value_cache, slots_example,
                session=session, name=name + ".cache_write", caller_owned_placeholders=True,
            ).functional()
            tuning_page_count = int(pool.memory_capacity[1].item())
            attention = PreparedPagedAttention(
                scratch.query, self.key_cache, self.value_cache, metadata.page_table, lengths_example,
                metadata.query_start_loc, scratch.attended, mode=mode, window=-1,
                tuning_page_count=tuning_page_count,
                width=1 if mode == "prefill" else metadata.max_query_tokens,
                session=session, workspace=workspace, name=name + ".attention",
                caller_owned_placeholders=True,
            )
            self.attention = attention.functional(
                session=session, page_table=None, cache_seqlens=None, cu_seqlens_q=None,
            )

    def _rotary(self, values: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rotary_dim = self.geometry.rotary_dim
        rotary, tail = values.split((rotary_dim, values.shape[-1] - rotary_dim), dim=-1)
        left, right = rotary.chunk(2, dim=-1)
        rotated = torch.cat((-right, left), dim=-1)
        return torch.cat((rotary * cos[:, None] + rotated * sin[:, None], tail), dim=-1)

    def forward(self, hidden_states: torch.Tensor, *, metadata, records=None, **kwargs):
        m, a = metadata, self.geometry
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        q, k, v = self.projection(flat).split(self.widths[:3], dim=-1)
        gate = self.gate_projection(flat)
        q = head_norm(q.view(self.query_shape), self.eps) * self.query_factor
        k = head_norm(k.view(self.key_shape), self.eps)
        v = v.view(self.value_shape).contiguous()
        if a.rotary_dim and self.inverse is not None:
            frequencies = m.positions.clamp_min(0).float()[:, None] * self.inverse[None]
            angles = torch.cat((frequencies, frequencies), dim=-1)
            cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)
            q = self._rotary(q, cos, sin)
            k = self._rotary(k, cos, sin)
        q, k = q.contiguous(), k.contiguous()
        if records is not None:
            records.append((k, v))

        if a.window < 0:
            columns = (m.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=m.token_page_table.shape[1] - 1)
            rows = torch.arange(m.positions.numel(), device=m.positions.device)
            pages = m.token_page_table[rows, columns]
            slots = torch.where(
                (m.positions >= 0) & (pages >= 0),
                pages.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS),
                -1,
            )
            self.writer(k, v, slots)
            lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).to(torch.int32)
            attended = self.attention(
                q, page_table=m.page_table, cache_seqlens=lengths, cu_seqlens_q=m.query_start_loc,
            )
        elif self.mode == "decode":
            page_table = (m.state_rows[:, None] * self.window_row_stride + self.window_columns[None]).to(torch.int32)
            lengths = torch.where(m.lengths > 0, (m.starts + m.lengths).clamp(max=a.window), 0).to(torch.int32)
            slots = torch.where(
                m.positions >= 0,
                m.state_rows[m.requests] * self.window_row_stride * PAGE_TOKENS + m.positions.remainder(a.window),
                -1,
            )
            self.writer(k, v, slots)
            attended = self.attention(
                q, page_table=page_table, cache_seqlens=lengths, cu_seqlens_q=m.query_start_loc,
            )
        else:
            staged_key = torch.empty(self.staged_shapes[0], dtype=KV_DTYPE, device=k.device)
            staged_value = torch.empty(self.staged_shapes[1], dtype=KV_DTYPE, device=v.device)
            stage_windows(self.key_cache, k, staged_key, m)
            stage_windows(self.value_cache, v, staged_value, m)
            lengths = torch.where(m.lengths > 0, m.starts.clamp(max=a.window) + m.lengths, 0).to(torch.int32)
            attended = self.attention(
                q, k_cache=staged_key, v_cache=staged_value, cache_seqlens=lengths, cu_seqlens_q=m.query_start_loc,
            )
            if self.mode == "prefill":
                commit_window(self.key_cache, k, m.state_rows[0], m.starts[0], m.lengths[0])
                commit_window(self.value_cache, v, m.state_rows[0], m.starts[0], m.lengths[0])

        gated = attended.flatten(1) * torch.sigmoid(gate)
        return self.reduction(self.output_projection(gated)).view_as(hidden_states), None

    def commit(self, counts: torch.Tensor, record, metadata) -> None:
        if self.commit_writer is not None:
            key, value = record
            m, window = metadata, self.geometry.window
            offset = m.positions - m.starts[m.requests]
            slots = torch.where(
                (m.positions >= 0) & (offset >= 0) & (offset < counts[m.requests]),
                m.state_rows[m.requests] * window + m.positions.remainder(window),
                -1,
            )
            self.commit_writer(key, value, slots)


__all__ = ["AttentionScratch", "PAGE_TOKENS", "PreparedAttention"]
