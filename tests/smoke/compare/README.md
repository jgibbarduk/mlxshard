# Model comparison

Small, honest head-to-head on the tasks actually wanted here: write a function,
get it right, don't loop. Every reply is **executed against real cases**, so an
answer that merely looks plausible scores zero.

```sh
python tests/smoke/compare/run.py --a <model> --b <model>
```

Both models must be verified. Each is served in turn with `shardly use`, so the pair
stops and starts between candidates, and `--mode single` is forced so the two
candidates are measured on identical terms — one machine each, no rank waiting
on a peer. (The original reason recorded here was that GLM's MLA attention
deadlocks when sharded. **That did not reproduce on 2026-11-26**; see
"Serving-mode benchmark" below.)

## Results, 2026-11-26

Both served on one Mac, identical prompts, `enable_thinking: false` for GLM.

| Model | parse_duration | merge_intervals | Total |
|---|---|---|---|
| **Qwen3-Coder-30B-A3B-Instruct-3bit** | PASS 3.3 s | PASS 2.4 s | **2/2, 6 s** |
| GLM-4.7-Flash-4bit | FAIL 3.4 s | **PASS 3.1 s** | 1/2, 6 s |
| **GLM-4.7-Flash-MLX-4bit** | **PASS 5.6 s** | PASS 2.6 s | **2/2, 8 s** |

Decode speed is comparable, not the 3x that active-parameter counts suggested.

**Resolved:** the `parse_duration` failure is a property of that quantization,
not of GLM. The lmstudio 4-bit build of the same model (same size, same 47
layers, same architecture) passes both tasks -- and passes the `context` gate
that the mlx-community build fails. `GLM-4.7-Flash-MLX-4bit` is now the
installed GLM; the mlx-community build was deleted.

`parse_duration` was then measured 5 times against a live GLM server: **0/5
passed, every time with the same bug** — `NameError: name 'text0' is not
defined`. An earlier run substituted `text2` in the same construct. GLM
systematically emits a non-existent `text<N>` variable in this digit-scanning
pattern.

The Coder's answers were executed, not read: every asserted case held, including
`2d4h == 187200`.

## Why GLM failed

Four separate failures, each reproduced:

1. **A typo it depends on.** `n = len(text0)` / `len(text2)` — neither exists.
   `NameError` regardless of the rest, 5/5 runs and a 6th earlier.
2. **Degenerate loop.** It emitted `d5d5d5d5...` for hundreds of tokens until the
   budget ran out, inside a while loop it never closed.
3. **Thinking starves the answer.** Without `--chat-template-args`, GLM's template
   emits `\<think\>` (it tests `enable_thinking is defined and not enable_thinking`)
   and 2000 tokens produced **zero words** — twice in a row. This is why the first
   comparison scored 0/2 in 76 s: it was measuring that, not the model's coding.
4. **With thinking on**, it produced `assertEqual(add(5, 5), 100)`.

## Defects found in the tooling, not the models

**The 75% memory rule is a headroom budget, not a loadability test.** GLM is
15.70 GiB of a 17.76 GiB working set — 88.4%, above the rule — yet it loads and
generates on this Mac. The rule asks "does it leave room to run", not "can it
load": a 12.44 GiB model at 70% loaded fine and decoded at 0.92 tok/s while the
kernel paged it (30k swapins in 8s, model CPU advancing 2s per 8s wall); the same
model sharded ran at 9.95 tok/s.

**GLM sharded does not deadlock (corrected 2026-11-26).** This section used to
record that a sharded GLM deadlocks at prompt-processing, reproduced twice at
687 s and 423 s. It would not reproduce:

| Test | Prompt tokens | Result |
|---|---|---|
| startup | — | ready in **10 s (2 ranks)** |
| short decode | 3 ctok | 6.50 tok/s |
| code turn | 120 ctok | 9.74 tok/s |
| long prefill | 2,061 | 12.2 s, **169 tok/s** |
| long prefill | 11,753 | 62.4 s, **188 tok/s** |
| long prefill | 10,300 | 53.6 s, **192 tok/s** |

The likely cause of the original observation: the `mlx` launcher ran the CLI on
`venv` (mlx-lm 0.31.3) while `rank0_command` served from `venv312` (0.32.2), so
the capability check and the server disagreed about the same model. Fixed in
`9279461`; `qwen3_moe` gained `shard()` in 0.32.2, which is the same release
line. The old numbers are not reproducible now that the interpreter is aligned.

Re-measure with `task bench:compare MODEL=<name>`, which writes a report to
`docs/benchmarks/`.

**Quantized KV is incompatible with GLM's MLA attention.** `mlx_lm.server
--kv-bits 8` kills it with `AttributeError: 'list' object has no attribute
'swapaxes'`: `QuantizedKVCache.update_and_fetch` returns a pair of 3-tuples, and
`glm4_moe_lite` expects a tensor. So the 8-bit KV that raised the Coder's context
to 52k cannot be used for GLM at all — it must run fp16, which caps its KV budget
at roughly 2 GiB.

**HF-cache aliases can shadow real models.** `discover()` registered
`mlx-community--GLM-4.7-Flash-4bit` (the exo store's directory name, 0 B) alongside
the real symlink. `use` would then serve an empty alias. Directory names
containing `--` are now skipped.

## Caveats

Two tasks is a smoke test, not a benchmark. A model can fail `parse_duration` and
still be better for your work; these are here to catch gross failures — looping,
typos, empty output — not to rank subtle quality.
