# Serving-mode benchmark: Qwen3-Coder-30B-A3B-Instruct-3bit

Generated 2026-11-27 03:41:02 by `task bench:compare MODEL=Qwen3-Coder-30B-A3B-Instruct-3bit`.

## Machine

| | |
|---|---|
| Host | `Mac-Mini-Pro` |
| Chip | Apple M4 Pro |
| Memory | 24 GiB |
| Free at start | 44% |
| Swap used | 3.9 GiB |
| Runs per prompt | 2 |

## Results

| Prompt | Single Mac | Sharded | Ratio |
|---|---|---|---|
| short | 57.58 tok/s decode | 43.29 tok/s decode | 0.75x |
| code | 62.82 tok/s decode | 43.91 tok/s decode | 0.70x |
| long | 461.05 tok/s prefill | 616.74 tok/s prefill | 1.34x |

## Raw timings

- **single** / short: 1.1s, 1.1s
- **single** / code: 1.9s, 1.9s
- **single** / long: 12.7s, 12.6s
- **shard** / short: 1.6s, 1.3s
- **shard** / code: 2.8s, 2.7s
- **shard** / long: 9.5s, 9.4s

## How to read this

- Decode (`short`, `code`) is per-token latency; prefill (`long`) is prompt processing, where a sharded pair can stall if ranks disagree.
- A model that loads is not necessarily a model that runs: weights at 70% of the Metal working set decoded at 0.92 tok/s on the 24 GiB Pro while the same model sharded ran at 9.95 tok/s.
- Timing varies with what else the machine is doing. The free-memory figure above is the context for these numbers; a run at 7% free is measuring the pager, not the model.
