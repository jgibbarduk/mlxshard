# Image generation — measured on this pair, 2026-11-27

Phase 0 research for `mlxshard image`. Extends
`2026-11-27-python-tool-migration-research.md` §0.3/§5, which established the
runtime choice by arithmetic. This doc replaces the arithmetic with measurements
taken on the actual hardware.

## Owner decisions locked this session

| question | answer |
|---|---|
| What is image gen, in this tool? | **Full peer** — appears in `list`, gets `pull`/`test`/`use` |
| How does it coexist with the served LLM? | **Auto-stop** — `use`/`test` warns then swaps |
| Which weights? | **mflux q4** pack (9.28 GB, 4-bit encoder included) |
| Name | `mlxshard` |

## 1. Does it run on a 24 GB M4 Pro? — YES, measured

`mflux==0.24.0`, `mlx-community/qwen-image-2-1-turbo-mflux-q4` (9.4 GB on disk),
`--low-ram` (1 GB cache cap + VAE tiling + text encoder released after encoding),
8 steps, guidance 1.0, seed 42.

| resolution | wall time | peak MLX memory | peak RSS | output |
|---|---|---|---|---|
| 512 × 512 | **26.5 s** | **5.52 GiB** | 3.84 GiB | 298 KB |
| 1024 × 1024 | **105.2 s** | **5.52 GiB** | 4.29 GiB | 1.28 MB |

Both produced a coherent image of the prompted subject (a red ceramic cup on a
wooden desk), verified by opening the PNG.

**Effect on design:** no memory gate is needed for image models the way LLMs
need one — the peak is resolution-independent at 5.52 GiB and fits with room.
The 17.76 GiB budget is not the binding constraint; *time* is (105 s at 1024²).

The model card's claim of "10–20 s on GPU" is a CUDA number. MLX on this
hardware is 10× slower at 1024² and should be stated as such in help text.

## 2. The model card's own MLX recipe does not fit — confirmed

`abenzerps/Qwen-Image-2.1-Turbo-Quantized`'s prepare script pulls the text
encoder at **bf16 (17.53 GB)** and quantizes only the transformer, landing at
~22 GB. Verified instead:

```
mflux-community/qwen-image-2-1-turbo-mflux-q4
  text_encoder/0,1,2.safetensors  1.99 + 2.00 + 0.79 GB  → 4.8 GB (4-bit)
  transformer/0,1.safetensors     1.98 + 1.89 GB
  vae/0.safetensors               0.63 GB
  total 9.28 GB, ungated
```

mflux refuses to quantize the encoder on load
(`skip_quantization=True # Quantization causes significant semantic degradation`)
but honours a checkpoint that already ships one. That distinction is the whole
24 GB question.

Source: https://huggingface.co/mflux-community/qwen-image-2-1-turbo-mflux-q4

## 3. mflux Python API — exact signatures (read from the installed wheel)

```python
QwenImage21(quantize=None, model_path=None,
            model_config=ModelConfig.qwen_image_21_turbo(),
            lora_paths=None, lora_scales=None, bake_lora=True,
            compute_precision=None, small_text_encoder=False)

.generate_image(seed: int, prompt: str, num_inference_steps=None,
                height=1024, width=1024, guidance=1.0, image_path=None,
                image_strength=None, scheduler="linear",
                negative_prompt=None, step_cache_ratio=None,
                teacache_ratio=None) -> GeneratedImage
```

Note: the docs describe an `ssd_stream` parameter that **does not exist** in
0.24.0, and `small_text_encoder` does. Signatures were taken from
`inspect.signature`, not from docs.

### `--low-ram` requires an argparse.Namespace

`CallbackManager.register_callbacks(args, model, latent_creator, ...)` reads
`args.low_ram`, `args.output`, `args.stepwise_image_output_dir`,
`args.battery_percentage_stop_limit`. This is **mflux's** signature, not ours —
nothing in `src/` imports argparse.

**Effect on design:** the integration builds a `Namespace` for mflux rather than
re-implementing MemorySaver. It is the only way to get the 1 GB cache cap.

### One prompt per process

MemorySaver deletes the text encoder after prompt encoding on single-seed runs:

> "The text encoder was released by the memory saver; reload the model for a
> new prompt."

**Effect on design:** image generation is a subprocess per prompt, which matches
the existing `packed` pattern (one runtime, launched fresh).

Source: https://github.com/mflux-community/mflux (callbacks/instances/memory_saver.py)

## 4. `GeneratedImage.save()` never overwrites

`ImageUtil.resolve_output_path(path, overwrite=False)` appends `_1`, `_2` when
the target exists. A probe that saved twice silently reported the *first*
file's dimensions — caught by checking with PIL, not by trusting the print.

**Effect on design:** the CLI must resolve and report the path it actually
wrote. Passing `overwrite=True` is the safer contract for an explicit `-o`.

## 5. Runtime choice confirmed by measurement

| runtime | MLX | fits 24 GB | server | can shard |
|---|---|---|---|---|
| **mflux** | yes, native | **5.52 GiB measured** | no (CLI/API only) | no |
| stable-diffusion.cpp | no (GGUF, ggml) | yes with Q8 offload | sd-server | RPC (proof-of-concept) |
| ComfyUI | no | yes | always-on | no |

mflux is the only one on the same substrate as everything else in the repo
(MLX, `mlx>=0.32,<0.33`, Python ≥3.11) and it is already a dependency of the
serving runtime.

**Image gen cannot shard.** No `mx.distributed` anywhere in mflux. This is the
first capability in the repo that does not use the Thunderbolt link — stated as
a tradeoff, not a defect.

## 6. Contract: file output, no HTTP

OpenAI `/v1/images/generations` is consumed by chat UIs (Open WebUI, SillyTavern),
not coding agents; omp has no image path, Cursor's is internal-only, aider has
none. Every comparable CLI writes a PNG and exits.

**Effect on design:** `mlxshard image "prompt" -o out.png`, with `--json` for
machine parsing. The OpenAI facade can be added later on top of it without
changing the core (mfluxible does exactly this).

## 7. What "full peer" costs

Owner chose full peer: image models appear in `list` and get `pull`/`test`/`use`.
Given §1 and §5, that means:

- **No sharding gate** — image models are single-machine by physics.
- **No memory gate** — peak is 5.52 GiB regardless of resolution.
- **A different `test`** — generating one image *is* the gate; there is no
  context window, no tool calling, no KV cache.
- **`use` must stop the LLM first** — measured 5.52 GiB image peak plus a
  12+ GiB resident LLM does not fit 24 GB even though each fits alone.

`[INFERENCE]` The last point is arithmetic from the two measured peaks plus the
17.76 GiB working set, not a run with both loaded.

## Open questions deferred to implementation

- Does `list` show image models in the same table, or a separate section?
  They have no layers/arch/kind in the LLM sense.
- Registry schema: `ModelEntry` has `repo`, `verified`, gate results. An image
  entry needs a `kind` discriminator rather than faking LLM fields.
