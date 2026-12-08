# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Muse Spark's recipient-header prompt syntax plus bracketed <|patch|> images for Muse Glimmer."""

import json
from pathlib import Path

from hyperflare_recipes.components.image_specs import muse_glimmer_image_spec
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import prepare_frontend as _prepare_frontend
from hyperflare_recipes.recipes.muse_spark.frontend import FRONTEND as _SPARK_FRONTEND
from hyperflare_recipes.recipes.muse_spark.frontend import prepare_frontend as _prepare_spark_frontend
from hyperflare_recipes.recipes.muse_spark.frontend import runtime_assets as _runtime_assets

TEMPLATE_PATCH = Path(__file__).with_name("assets") / "chat_template.patch.json"
IMAGE_TOKEN = "<|patch|>"
IMAGE_START_TOKEN = "<|image_start|>"
IMAGE_END_TOKEN = "<|image_end|>"
VIDEO_TOKEN = "<|video|>"
IMAGE_TOKEN_ID = 200092
VIDEO_TOKEN_ID = 200091

FRONTEND = dict(
    _SPARK_FRONTEND,
    image_preparation=p.MUSE_GLIMMER_IMAGE_PREPARATION,
    image_layout=p.WINDOWED_IMAGE_LAYOUT,
    image_tokens=dict(feature_token=IMAGE_TOKEN_ID, span=None),
    rejected_tokens=[VIDEO_TOKEN_ID],
)


def _require_atomic_token(tokenizer, token: str, expected_id: int | None = None) -> int:
    token_id = tokenizer.token_to_id(token)
    if token_id is None or tokenizer.encode(token, add_special_tokens=False).ids != [token_id]:
        raise ValueError(f"Muse Glimmer tokenizer must encode {token} as one atomic token")
    if expected_id is not None and token_id != expected_id:
        raise ValueError(f"Muse Glimmer tokenizer maps {token} to {token_id}, expected {expected_id}")
    return token_id


def prepare_frontend(snapshot, *, eos_token_ids, vision: bool = True):
    from tokenizers import Tokenizer

    snapshot = Path(snapshot)
    settings = _prepare_spark_frontend(snapshot, eos_token_ids=eos_token_ids)
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    _require_atomic_token(tokenizer, VIDEO_TOKEN, VIDEO_TOKEN_ID)
    image_spec = None
    if vision:
        model = json.loads((snapshot / "config.json").read_text())
        image_token_id = model.get("image_token_id")
        if type(image_token_id) is not int or image_token_id != IMAGE_TOKEN_ID:
            raise ValueError(f"Muse Glimmer model image_token_id must be {IMAGE_TOKEN_ID}")
        _require_atomic_token(tokenizer, IMAGE_TOKEN, image_token_id)
        start_id = _require_atomic_token(tokenizer, IMAGE_START_TOKEN)
        end_id = _require_atomic_token(tokenizer, IMAGE_END_TOKEN)
        if len({image_token_id, start_id, end_id}) != 3:
            raise ValueError("Muse Glimmer image envelope tokens must map to distinct token IDs")
        image_spec = muse_glimmer_image_spec()
    return _prepare_frontend(snapshot, eos_token_ids=settings["eos_token_ids"], image_spec=image_spec)


def runtime_assets(snapshot):
    return _runtime_assets(snapshot, patch=TEMPLATE_PATCH)
