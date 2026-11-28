# Benchmark: every model, both modes, by context

Generated 2026-11-27 04:57 with `task bench:matrix --repeat 2`

## GLM-4.7-Flash-4bit
MoE · glm4_moe_lite · 47 layers · 15.7 GiB

| ctx | single prefill | shard prefill | ratio | single decode | shard decode | ratio |
|---|---|---|---|---|---|---|
| 200 | 0.39s | 0.50s | 0.78x | 52.68 | 35.58 | 0.68x |
| 600 | 1.18s | 1.10s | 1.08x | 53.15 | 36.26 | 0.68x |
| 1500 | 2.88s | 2.60s | 1.11x | 52.95 | 35.36 | 0.67x |
| 4500 | 12.21s | 10.06s | 1.21x | 52.10 | 35.45 | 0.68x |

## Qwen3-14B-4bit
dense · qwen3 · 40 layers · 7.7 GiB

| ctx | single prefill | shard prefill | ratio | single decode | shard decode | ratio |
|---|---|---|---|---|---|---|
| 200 | 2.34s | 2.37s | 0.99x | 22.49 | 6.85 | 0.30x |
| 600 | 3.30s | 3.69s | 0.90x | 22.58 | 7.79 | 0.34x |
| 1500 | 7.80s | 8.11s | 0.96x | 24.10 | 7.84 | 0.33x |
| 4500 | 24.97s | 24.90s | 1.00x | 24.72 | 7.57 | 0.31x |

## Qwen3-Coder-30B-A3B-Instruct-3bit
MoE · qwen3_moe · 48 layers · 12.4 GiB

| ctx | single prefill | shard prefill | ratio | single decode | shard decode | ratio |
|---|---|---|---|---|---|---|
| 200 | 0.36s | 0.42s | 0.85x | 60.48 | 47.43 | 0.78x |
| 600 | 0.95s | 0.90s | 1.05x | 59.45 | 48.22 | 0.81x |
| 1500 | 2.24s | 2.00s | 1.12x | 59.58 | 46.77 | 0.78x |
| 4500 | 8.10s | 6.29s | 1.29x | 58.87 | 46.49 | 0.79x |

## Inkling-2-Mini-LMq-12.8GB
MoE · inkling2_loop_text · 24 layers · 11.9 GiB

| ctx | single prefill | shard prefill | ratio | single decode | shard decode | ratio |
|---|---|---|---|---|---|---|
| 200 | 0.60s | — | — | 28.71 | — | — |
| 600 | 1.64s | — | — | 30.31 | — | — |
| 1500 | 3.77s | — | — | 29.19 | — | — |
| 4500 | 11.22s | — | — | 28.34 | — | — |

## Ternary-Bonsai-27B-mlx-2bit
dense · qwen3_5_text · 64 layers · 7.9 GiB

| ctx | single prefill | shard prefill | ratio | single decode | shard decode | ratio |
|---|---|---|---|---|---|---|
| 200 | 3.71s | 3.09s | 1.20x | 17.23 | 11.86 | 0.69x |
| 600 | 6.02s | 5.82s | 1.03x | 16.49 | 13.85 | 0.84x |
| 1500 | 14.56s | 13.11s | 1.11x | 15.98 | 13.68 | 0.86x |
| 4500 | 43.03s | 40.72s | 1.06x | 17.56 | 13.65 | 0.78x |

