# GLM 5.3 Flash (`glm53`)

Supports TP1, TP2, and TP4 (including single-GPU TP1 on DGX Station),
1,048,576-token logical context, 256-token pages, 4,096-token default prefill
chunks, vision (replicated tower merging 4 patches per feature, 64–32,768 patch
capacities, 8,192-feature reusable window), and rectangular MTP speculation
(5 drafts default, max 7, 128-row cap). Sampling defaults follow the model card:
`temperature=1.0`, `top_p=0.95`, `top_k=-1`, with declared ranges
`temperature in [0.95, 1.0]` and `top_p in [0.95, 1.0]`. Default chat-template
reasoning effort is `max`.

## Checkpoints and precision differences

| Alias | Repository | Stored / Device | Target & draft arithmetic |
| --- | --- | ---: | --- |
| `glm-5.3-flash` | `nvidia/GLM-5.3-Flash-FP4-Local` | 165.2 / 165.2 GiB | MXFP8 KDA Q/K/V, dense MLPs, and vocab head (shared by draft); block-FP8 (FP32 scales) MLA and shared experts; BF16 recurrent gates/indexer/MLA absorption; CSF NVFP4 target experts run A16 decode + A4 prefill (`B12X_W4A16_A4_PREFILL=1`; SM103 uses A4 at all sizes), draft experts run A16. |
| `glm-5.3-flash-nvfp4` | `local-inference-lab/GLM-5.3-Flash-NVFP4` | 184.4 / 184.4 GiB | BF16 text/vision projections and target vocab head; plain calibrated NVFP4 target experts run A4 at every batch size; MXFP8 draft experts run A8 (rejected on SM103 unless `--no-mtp`); load-time NVFP4 copy of vocab head for draft proposals (+`~85 MiB`/rank at TP4). |
| `glm-5.3-flash-trellismx` | `brandonmusic/glm-5.3-flash-tr3-fp8` | 172.4 / 172.4 GiB | Uniform-rate K4 TrellisMX overlay (`trellismx.hf-overlay-release.v1`, TP4 only) over a `carrier/` directory quantized from `zai-org/GLM-5.3-Flash-BF16`; BF16 carrier projections and head; routed experts run on b12x's in-tree P8 runtime. Declared in the catalog; live GPU qualification remains open in [docs/TODO.txt](../TODO.txt). |
| `glm-5.3-flash-trellismx-2375-qec` | `brandonmusic/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC` | 103.7 / 103.7 GiB | Four-rate per-expert compressed scale-factor TrellisMX overlay (`trellismx-p8-per-expert-release.v2`, TP4 or lossless adjacent-pair TP2 `(0, 1)`/`(2, 3)`) with root carrier tensors; ships no MTP layer-45 sidecar (prepare with `--speculative-method dflash2` or `--no-mtp`). |

- **Canonical template for `glm-5.3-flash-nvfp4`:** Replaces the checkpoint's
  bundled copy (which renders literal `None` for tool-only null-content
  messages) with
  `zai-org/GLM-5.3-Flash@46a050bec13002ad29ee795c16e61cf4fa3c4a9c` fetched via
  the hub cache before ranks start. Offline hosts must pre-populate that
  revision in the hub cache (`hf download zai-org/GLM-5.3-Flash
  chat_template.jinja --revision 46a050bec13002ad29ee795c16e61cf4fa3c4a9c
  --cache-dir <hub_cache>`).
- **Qualification (`glm-5.3-flash-nvfp4`):** Qualified at TP4 on four SM120 GPUs
  only (text first-token logprobs within vLLM run-to-run spread; GIF/JPEG color
  answers are less reliable than vLLM). TP1, TP2, SM103, and SM121 remain open
  in [docs/TODO.txt](../TODO.txt).

## Recipe-specific flags (`Glm53Parameters`)

- `--enable-offload` (`--offload-only`, `--offload-predictor`): unified
  fixed-residency + 3-tier MoE offload export on SM120/SM121.
- `--row-shard-prefill` / `--row-shard-attention`: row-sharded prefill and
  optional sequence-parallel KDA/MLA attention (`--row-shard-attention` requires
  `--row-shard-prefill`).
- `--online-mxfp8`: quantizes eligible BF16 dense MLP, shared-expert, MLA
  attention, and KDA QKV/output projections to MXFP8 during preparation while
  retaining BF16 KDA gate/beta projections, router weights, and target `lm_head`
  in the grouped row-shard layout. When paired with `--speculative-method
  dflash2` on a BF16 DFlash2 checkpoint (such as the pinned
  `incoai/GLM-5.3-Flash-DFlash2` drafter), it also quantizes BF16 DFlash2 linear
  projections (`fc`, `qkv`, `o_proj`, `mlp`, `context_kv`) during
  `DraftWeights.load` while keeping convolution kernels and candidate selector
  tensors in BF16.
- `--draft-head-quantization nvfp4|mxfp8`: independently quantizes the target
  vocabulary head for draft logit projection without altering the target
  `lm_head`.
- `--draft-projection-quantization nvfp4`: quantizes eligible BF16 MTP draft
  projections to NVFP4.
- `--no-context-parallel`, `--no-stream-overlap`, `--native-dense-activations`.

## TrellisMX overlays and qualification

Preparation reads each TrellisMX sidecar once and builds tensors from those
bytes: uniform K4 releases (`trellismx.hf-overlay-release.v1`) check each
sidecar's size and whole-file SHA-256 against the release manifest, while
per-expert releases (`trellismx-p8-per-expert-release.v2`) check the 168-file
byte total and rate-assignment digest against the manifest and verify per-tensor
`sha256_<name>` digests when present in the sidecar safetensors header. Routed
experts run on b12x's in-tree P8 runtime, configured from b12x's declared
GLM-5.3 Flash serving settings without environment-variable switches; each
capacity's plan races compiled launch configurations before capture and declares
the arena every P8 call carves its buffers from.

Qualify a TrellisMX release with every GPU and release test executed and none
skipped:

```sh
CUDA_VISIBLE_DEVICES=<assigned GPU> .venv/bin/python qualify/glm53_trellismx.py --release <release root>
```

The qualification driver inspects `<release root>/trellismx-manifest.json` to
select the v1 (`trellismx.hf-overlay-release.v1`) or v2
(`trellismx-p8-per-expert-release.v2`) release suite alongside
`tests/recipes/test_glm53_bf16_carrier.py`, exporting `FLARE_TRELLISMX_RELEASE`,
`FLARE_RUN_CUDA_TESTS=1`, and (for v2 releases) `FLARE_GLM53_2375_SNAPSHOT`.
Pass `--dflash2-snapshot <dflash2 checkpoint root>` to export
`FLARE_GLM53_DFLASH2_SNAPSHOT` and append
`tests/recipes/test_glm53_dflash2_and_pipelining.py`.

## Prefill context transport race

Context-parallel prefill builds each layer's global latent slab via either
**peer pull** (default, reads peer caches directly) or **ring byte gather**
(packs 65,536-record windows per rank via an 8-CTA b12x neighbor ring kernel).
On single-host SM120 TP4 with compiled forwards and `--autotune-effort
default|audit` (disabled by `--autotune-effort off`, `--no-compile`,
`--no-context-parallel`, other architectures/TP sizes, or cross-host RoCE),
preparation runs `"Tune prefill context transport"`, comparing mean latency over
5, 8,191, and full-slab positions (requiring exact latent/padding equality and
identical rank selection; logged under `context_compositions`).

- **Tradeoffs and cache:** The ring adds a `132 MiB` record window per GPU at
  TP4 (`65,536 * 528 B * 4`) and executes every slab window regardless of
  context length, making very short prompts slower than peer pull. Tuning cache
  keys exclude PCIe wiring; after re-cabling a host, clear
  `<kernel_cache>/b12x/preparation`.
- **Qualification:** Qualified on single-host 4× RTX PRO 6000 Blackwell (SM120,
  all-`NODE` PCIe topology) serving 258,000-token prompts on `glm-5.3-flash`.
  TP2, PCIe switches, SM121, and pre-race core compatibility remain open in
  [docs/TODO.txt](../TODO.txt).
