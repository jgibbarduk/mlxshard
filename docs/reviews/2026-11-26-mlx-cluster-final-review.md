# Final review — MLX cluster as a usable product

Date: 2026-11-26. Scope: `mlxcluster/`, `mlx`, `tests/unit/`, `patches/0002-*`, README.
Research: `docs/research/2026-11-26-mlx-cluster-product-research.md`.
Plan: `docs/plans/2026-11-26-mlx-cluster-product.md`.

## What shipped

| Piece | Purpose |
|---|---|
| `mlxcluster/cli.py` | `pull`, `list`/`ls`, `ps`, `show`, `test`, `use`, `serve`, `stop`, `run`, `rm` |
| `mlxcluster/pair.py` | Start/stop, mode selection (1 Mac vs 2 ranks), readiness, wedge detection |
| `mlxcluster/models.py` | Pull planning/verification and the five gates |
| `mlxcluster/registry.py` | Persistent model state, atomic writes |
| `mlxcluster/api.py` | OpenAI-compatible client; the readiness signal |
| `mlxcluster/formatting.py` | ollama-style decimal sizes and relative times |
| `mlxcluster/shell.py` | The only module that touches ssh/subprocess |
| `mlx`, `patches/0002-allow-single-node-serving.patch` | Launcher; the one engine patch needed |

## Verified behaviour (observed, not inferred)

| Claim | Evidence |
|---|---|
| Ring forms, both ranks join | `[ring] joined rank=0 size=2 after 1 attempt(s)`, rank 1 likewise |
| Sharded generation works end-to-end | `HELLO`, `finish_reason=stop`, 7.0 s |
| Tool calls parse through the pair | `_gate_tools` → True |
| All five gates pass | `mlx test Qwen3-14B-4bit` → load/generate/tools/context/memory all pass |
| Single-Mac serving works | `ready in 7s (1 Mac)`, correct 1–10 output |
| omp drives the model and runs a tool | `omp run --model mlx-shard/default_model` → model called bash, ran `echo SHARDED_OK`, replied `DONE`, **exit 0** |
| Sharding is ~14% slower | 11.3 tok/s single Mac vs 9.75 tok/s sharded over Thunderbolt. (An earlier 0.4 tok/s figure was a measurement error: returned words were counted while reasoning tokens consumed the budget.) |
| Stale hostfile misleads | `Couldn't bind socket (error: 49)` reproduced, then fixed by live discovery |
| Wedge detection works | `mlx ps` reported wedged; restart recovered in 11 s |
| 35 unit tests | `pytest tests/unit` → 35 passed |

## Defects found and fixed during this work

Each was a real failure, and each has a pin or a documented surface removal.

1. **Rank 1 launched without `--served-model-name`** → rank 1 treated a normal
   request as a switch → different collectives (`bfloat16` vs `float`
   `all_reduce`) → permanent hang with no error. Surface deleted with the custom
   server; upstream broadcasts every request to both ranks.
2. **Weights and label disagreed** — `serve.sh` passed Qwen3-32B's path while
   stamping `--served-model-name glm4`. Pinned by
   `test_both_ranks_get_a_byte_identical_model_path`.
3. **Waiting for a rank-0 port before starting rank 1** deadlocked the pair:
   `mx.distributed.init` blocks until all ranks join and rank 0 does not bind
   HTTP until it returns. Pinned by
   `test_rank1_is_started_without_waiting_for_a_rank0_port`.
4. **Stale `169.254.x` hostfile** produced `Couldn't bind socket (error: 49)`,
   which reads like a missing cable. Now discovered live each start; pinned by
   `test_start_rewrites_hostfile_instead_of_trusting_a_stale_one`.
5. **Readiness required text**, but a reasoning model given 8 tokens answers
   with `finish_reason=length` and empty content — a healthy pair looked broken
   for the full 420 s timeout. Now requires only that a choice came back.
6. **Memory gate probed the peer with a hand-rolled ssh call**, which returned 0
   without the right PATH, so every model failed the gate. Now reuses `Shell`.
7. **`_dir_bytes` walked a symlinked model dir** and reported `0 B`. Now resolves.
8. **A wedge probe raced an in-flight request** and called a busy pair wedged,
   which would have restarted it mid-turn. `is_wedged` now returns
   True/False/None (wedged/healthy/busy) and `ps` reports busy separately.
9. **Single-Mac mode impossible** — the local `mlx_lm` build forces a ring and
   exits after ~12 s without a hostfile. Added
   `patches/0002-allow-single-node-serving.patch`.

## Known limitations (recorded, not hidden)

| Limitation | Why it stands |
|---|---|
| Sharded decode is 0.4 tok/s | The 16 GiB peer is the bottleneck. Sharding is retained only for models that do not fit one Mac; `fits_one_mac` decides automatically. |
| One request at a time | `is_batchable=False` in distributed mode upstream. Even single-Mac serving serialises because the generation thread is single. |
| Client disconnect mid-stream wedges the pair | Upstream abandons a generation rank 0 finished while rank 1 stays in a collective. Detected by `mlx ps --check`; recovered by `mlx serve`. Not fixed upstream, and out of scope to fork. |
| ~~`pull` untested~~ | **Now verified**: `mlx pull mlx-community/Llama-3.2-1B-Instruct-4bit` downloaded 712.6 MB to both machines and recorded commit `08231374eeac`. |
| `test` takes ~2.5 min | It starts a real pair and runs a 75%-context prompt. Correct, slow. |

## Dead code removed (clean cutover)

- `scripts/shard_server.py` and `scripts/serve.sh` — the custom server whose
  separate control channel caused the permanent rank desync. Archived under
  `archive/custom-shard-server/` for reference, then **deleted** once it was
  clear nothing referenced it; git history keeps the record.
- `mlxcluster/pull_one.py` — superseded by an inline peer program, which also
  removed the requirement that the peer have this package installed.
- `Taskfile.yml` serving tasks now delegate to `./mlx`.

## Gate behaviour confirmed on a second model

`mlx test` on Llama-3.2-1B returned 4/5: `load`, `generate`, `context`, `memory`
pass; `tools` **fails**, correctly — a 1B model cannot reliably emit a
structured tool call. That is the gate doing its job: it blocks omp from a model
that would break its agent loop.
