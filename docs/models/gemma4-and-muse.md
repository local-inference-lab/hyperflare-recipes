# Gemma 4 and Muse Spark recipes

## `gemma4`

- **Checkpoints and topology:** TP1, TP2, or TP4, 262,144-token context,
  128-token pages, text-only (no vision), default concurrency 4 (max 64),
  4,096-token prefill chunks, `--prompt-logprobs`, and
  `SamplingDefaults(temperature=1.0, top_p=0.95, top_k=64)`:
  - BF16 (`google/`): `gemma-4-e2b` (9.5 GiB), `gemma-4-e4b` (14.9 GiB),
    `gemma-4-12b` (22.3 GiB), `gemma-4-26b-a4b` (48.1 GiB), `gemma-4-31b`
    (58.3 GiB).
  - NVFP4: `gemma-4-e4b-nvfp4` (`unsloth/`, 7.6 GiB), `gemma-4-12b-nvfp4`
    (`unsloth/`, 8.7 GiB), `gemma-4-26b-a4b-nvfp4` (`nvidia/`, 17.5 GiB),
    `gemma-4-31b-nvfp4` (`nvidia/`, 30.4 GiB).
- **Speculation:** Rectangular verification defaulting to 5 drafts (max 7) with
  `google/gemma-4-*-it-assistant` (pinned in
  `hyperflare_recipes/recipes/gemma4/config.py`, or local `assistant/`
  directory). Default target-token capacity derives from
  `max(padded_concurrency, draft_tokens + 1)` (6 rows at default concurrency 4:
  5 drafts at batch 1, 1 at batch 2, width-one at batch 4).
- **Templates:** Always fetches Google's canonical templates by hidden size
  rather than publisher-bundled templates (see
  [sampling and frontend assets](../model-development.md#sampling-and-frontend-assets)).
- **Flags:** `--packed-prefill` (opt-in text-only packed `TERMINAL_PREFILL`),
  `--mixed-prefill` (ordinary width-1 and speculative Assistant MTP `width > 1`
  `MIXED` graphs), and `--native-dense-activations`.

## `muse_spark` (`muse-spark-open-nvfp4`)

- **Checkpoint and topology:** `meta-models/Muse-Spark-Open-816B-A42B-NVFP4@4239e4db`
  (496.4 GiB stored / 507.9 GiB device, TP8 on SM120, 262,144-token context,
  128-token pages, text-only — image/audio/video not prepared, concurrency 4
  max 4, 4,096-token prefill chunks, `--prompt-logprobs`). Sampling follows the
  model card (`temperature=1.0`, `top_p=1.0`, `top_k=-1` — overriding
  `generation_config.json`'s `top_k=64`).
- **Speculation (`nvidia/Muse-Spark-Open-816B-A42B-DFlash2@fbec887a`):** 5-layer
  BF16 DFlash2 draft (~1.49 GiB/rank at TP8) tapping layers 3/19/31/47/59 with
  2,048-token unit-scale FP8 E4M3 sliding windows; defaults to 7 drafts, 32
  packed target rows, and 64-graph budget (49 packed + 3 width-one graphs at
  concurrency 4).
- **Template and reasoning:** Applies
  `hyperflare_recipes/recipes/muse_spark/assets/chat_template.patch.json`;
  reasoning effort accepts `low`, `medium`, `high`, `xhigh` (template default
  `xhigh`). Native recipient headers route `self` to reasoning, `commentary`/
  `user` to content, and tool recipients through ATEM function calls
  (`<|eom|>` separates messages; `<|eot|>` / `<|end_of_text|>` terminate).
- **Flags:** `--packed-prefill` (opt-in text-only packed `TERMINAL_PREFILL`),
  `--mixed-prefill` (ordinary width-1 and speculative Assistant MTP `width > 1`
  `MIXED` graphs), and `--native-dense-activations`.

## `muse_glimmer_nvfp4` (`muse-glimmer-30b-w4a4`)

- **Checkpoint and topology:** `original-el8/Muse-Glimmer-30B-NVFP4@b47e1e9f`
  (uniform W4A4 NVFP4 across all eight decoder projections per layer with BF16
  `lm_head`, norms, and vision tower; TP1 on SM120, 1,048,576-token context
  over the trained 131,072-token window without rotary scaling, 128-token pages,
  default concurrency 8 max 16, 4,096-token prefill chunks, `--prompt-logprobs`).
  Neither model card publishes sampling parameters; the recipe sets
  `temperature=1.0`, `top_p=1.0`, `top_k=-1`, and neutral penalties.
- **Vision:** Prepared by default for up to four 32 MiB images per request
  through the `muse_glimmer` image profile (`smart_resize` factor 28 under
  4,096 merged tokens, antialiased Lanczos, 32x32-patch windowed layout across
  37 window and 13 full vision layers, 2x2 pixel shuffle, adapter, and
  projection injected at `<|patch|>` between `<|image_start|>` and
  `<|image_end|>`). Video inputs (`<|video|>`) are rejected;
  `--language-model-only` omits vision preparation.
- **Speculation (`z-lab/Muse-Glimmer-30B-DFlash2@b54ffdd1`):** 5-layer BF16
  DFlash2 draft (5,544,328,424 bytes) tapping layers 1/13/25/37/49 with
  2,048-token unit-scale FP8 E4M3 sliding windows, mask token `201818`,
  kernel-2 group-16 convolutions, rank-256 top-16 selector, and target
  `output_multiplier` / softcap; defaults to 15 drafts, 128 packed target rows,
  and 64-graph budget (`--no-mtp` skips draft weights and graphs).
- **Template and reasoning:** Applies
  `hyperflare_recipes/recipes/muse_glimmer_nvfp4/assets/chat_template.patch.json`
  with Muse Spark's recipient headers, ATEM tools, and message-end markers.
