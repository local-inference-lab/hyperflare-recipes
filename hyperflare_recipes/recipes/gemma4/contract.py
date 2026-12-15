# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 text and audio inputs, continuation state, and paged attention storage."""

from functools import partial
import math

import torch

from hyperflare_recipes.components.mixed_batch import mixed_contract_inputs
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import AUDIO_FRAME_CAPACITIES, AUDIO_MAX_CLIPS, AUDIO_MAX_TOKENS, PAGE_TOKENS
from .pool import resolve_kv_dtype


def frontend_contract(*, audio_config=None):
    """Build the Gemma 4 ``FrontendContract`` with optional audio preparation metadata."""
    audio_tokens = None
    audio_preparation = None
    if audio_config is not None:
        audio_preparation = p.GEMMA4_AUDIO_PREPARATION
        audio_tokens = dict(feature_token=audio_config.audio_token_id)
        if audio_config.boa_token_id is not None and audio_config.eoa_token_id is not None:
            audio_tokens["start_token"] = audio_config.boa_token_id
            audio_tokens["end_token"] = audio_config.eoa_token_id
    spec = c.frontend(
        tools=p.GEMMA_CALL,
        assistant_marker="<|turn>model\n",
        message_end_markers=["<turn|>", "<|tool_response>", "<eos>"],
        prefix_boundary=c.prefix_boundary(
            ["system", "developer"],
            append_role="user",
            minimum_messages=0,
            required_start="<bos><|turn>system\n",
            required_marker="<turn|>",
        ),
        audio_preparation=audio_preparation,
        audio_tokens=audio_tokens,
    )
    spec["reasoning"] = dict(
        kind=p.CHANNEL_THOUGHT,
        open="<|channel>thought",
        close="<channel|>",
        wrapping_newlines=1,
        terminal_markers=["<|tool_call>"],
    )
    return spec


FRONTEND = frontend_contract()


def checkpoint_encoding(name, dtype, shape, *, kv_dtype: torch.dtype | str = torch.float8_e4m3fn):
    """Return KV codec encoding for one contiguous Gemma 4 checkpoint field."""
    resolved_kv_dtype = resolve_kv_dtype(kv_dtype)
    base = name.removeprefix("cache.")
    dims = tuple(shape)
    if str(dtype) == "torch.uint8" and base.endswith((".key", ".value", ".value_lo", ".value_hi")):
        if resolved_kv_dtype == torch.bfloat16:
            num_elements = math.prod(dims)
            if num_elements > 0 and num_elements % 2 == 0:
                return c.CodecEncoding.BFLOAT16
        elif dims == (PAGE_TOKENS * 512,):
            return c.CodecEncoding.FP8_PAGE_512
    return c.default_field_encoding(name, dtype, shape)


def prepare(
    signatures,
    buffers,
    pool,
    *,
    vocabulary,
    world_size: int = 1,
    mtp: bool = False,
    audio_config=None,
    audio_slots: int = 0,
):
    kinds = {s.kind for s in signatures.values()}
    audio_enabled = audio_config is not None and audio_slots > 0
    if "audio" in kinds and not audio_enabled:
        raise ValueError("audio graphs require the audio frontend and feature storage")
    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "audio"}
    if audio_enabled:
        inputs["audio"] = c.audio_inputs(
            {field for s in signatures.values() if s.kind == "audio" for field in s.inputs}
        )
    mixed_contract_inputs(inputs, world_size=world_size)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        dict(
            state=c.state_view(
                "state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes
            ),
            lag_tokens=0,
        )
        if mtp
        else None
    )
    pending = c.state_view("request_pending_token", 8)
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    kv_dtype = resolve_kv_dtype(getattr(pool, "kv_dtype", torch.float8_e4m3fn))
    audio_contract = (
        dict(
            feature_slots=audio_slots,
            features_per_request=AUDIO_MAX_TOKENS,
            max_clips=AUDIO_MAX_CLIPS,
            frames_per_feature=4,
            frame_capacities=list(AUDIO_FRAME_CAPACITIES),
            mel_bins=audio_config.input_mel_bins,
        )
        if audio_enabled
        else None
    )
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(
            pool,
            regions,
            buffers,
            field_encoding=partial(checkpoint_encoding, kv_dtype=kv_dtype),
        ),
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *regions,
        ],
        graphs=c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending, cursor=cursor),
        audio=audio_contract,
        frontend=frontend_contract(audio_config=audio_config if audio_enabled else None),
    )
