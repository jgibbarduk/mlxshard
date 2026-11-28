# MLX cluster: usable product — research

Date: 2026-11-26. Feature: turn the two-Mac MLX shard setup into a usable product
where omp can address any local model, one resident at a time, with on-demand
loading, caching, and verified-before-use downloads.

## 0. Why the previous approach was abandoned (regression evidence)

The custom `scripts/shard_server.py` broadcast requests over a *separate* TCP
control socket while generation ran collectives on the MLX ring group. The two
paths were independent, so a request could be handled by rank 0 and not rank 1.

Evidence, from `sample` during a hang:

- rank 0 CPU-bound inside `RingGroup::all_reduce_impl<mlx::core::_MLX_BFloat16, SumOp>`
- rank 1 CPU-bound inside `RingGroup::all_reduce<float, SumOp>`

Different template instantiations = **different dtype all_reduce** = the two
ranks were reducing different tensors, i.e. running different code paths. Cause
chain:

1. `scripts/serve.sh` launched rank 1 without `--served-model-name`, so rank 1's
   `loaded["name"]` defaulted to `"sharded"` while rank 0's was the served name.
2. The request's `switch_to != loaded["name"]` test was therefore true on rank 1
   and false on rank 0.
3. Rank 1 called `sharded_load` (collective) while rank 0 called `run_generation`
   (different collective) → permanent divergence, no error, no timeout.

A second, independent bug was found in the same file: `serve.sh` passed
`--model <external-store>/Qwen3-32B-4bit` while stamping
`--served-model-name glm4`, so "glm4" actually ran Qwen3-32B weights. Fixed by
resolving both rank paths from `$SERVED` via `models.json`.

**Effect on design:** do not run two independent coordination channels. Upstream
`mlx_lm.server` sends each request over the *same* collective used by generation
(`_share_object` → `mx.distributed.all_sum`), so ranks cannot disagree.

## 1. Upstream `mlx_lm.server` semantics (adopt, don't fork)

Source: `backends/metal-mlx-distributed/venv/lib/python3.10/site-packages/mlx_lm/server.py`

| Question | Finding | Line |
|---|---|---|
| Rank split | rank 0 runs HTTP; other ranks `response_generator.join()` | 1784-1798 |
| Request sharing | `_share_object` pickles `request[1:]` and broadcasts via `all_sum`; rank 1 rebuilds it | 532-565 |
| Model resolution | `ModelProvider.load`: `model_path = self._model_map.get(model_path, model_path)` | ~370 |
| Only mapping | `_model_map["default_model"] = cli_args.model` | 358 |
| Request model field | `self.requested_model = body.get("model", "default_model")` | 1212 |
| Loads on request | `model_provider.load(args.model.model, ...)` inside the generation loop | 855-856 |
| Reload trigger | `if self.model_key != model_key: self._load(*model_key)` — cached otherwise | ~375 |
| Wired limit | `mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])` at startup | 1938-1939 |
| Tools | `tools` parsed from request; `tool_calls` produced via `tool_parser` | 55-81, 581 |

**Consequence:** the only value that loads the already-configured weights is
`"default_model"`. Any other string is treated as a **filesystem path** and
handed to `load()`. So a client sending `model: "glm4"` would make the server try
to load a directory named `glm4` relative to cwd — on both ranks — and fail or
OOM. That is the failure mode omp must never reach.

**Decision:** omp's model entry always sends `default_model`. The CLI
(`mlx use <name>`) restarts the pair with that model and rewrites the omp entry's
display name. No upstream fork, no per-request reload, no desync risk.

## 2. Why in-process switching is rejected

Measured on this pair (24 GiB Pro + 16 GiB M4):

- Reloading `glm4` (7.85 GiB/rank) after `qwen14b` was resident raised
  `RuntimeError('[METAL] Command buffer execution failed: Insufficient Memory
  (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)')` on the 16 GiB peer,
  even after `mx.clear_cache()` + `mx.synchronize()`.
- Per-rank weight totals: `qwen14b` 3.87 GiB, `glm4` 7.85 GiB, `qwen32b` 8.58 GiB.
  The peer's `max_recommended_working_set_size` is **11.84 GiB**, i.e. a 3.55 GiB
  budget at 30%. `glm4` and `qwen32b` exceed any safe in-place figure once KV
  cache and activations are added.

**Effect:** one resident model per process. Switching = restart (~20 s). This is
also what the owner asked for ("only one at a time").

## 3. Hugging Face download API (installed huggingface_hub 2.4.0)

Source: context7 `/huggingface/huggingface_hub/v2.4.0`
(https://github.com/huggingface/huggingface_hub/blob/v2.4.0/docs/source/en/guides/download.md)

- `snapshot_download(repo_id=..., local_dir=..., allow_patterns=[...])` downloads
  into a real directory, preserving repo structure.
- `local_dir` writes a `.cache/huggingface/` metadata folder at the destination,
  which **prevents re-downloading files that are already current** — a repeat
  `pull` is a cheap no-op.
- `allow_patterns` filters files, so original non-MLX weight formats can be
  excluded to save bandwidth and disk.
- With `local_files_only=True`, an incomplete local snapshot raises
  `IncompleteSnapshotError` (carrying `snapshot_path`) instead of silently
  returning a partial folder. That is the offline completeness check.

**Effect:** `pull` = `snapshot_download` into the shared model dir; `verify`
completeness = `snapshot_download(..., local_files_only=True)` and catch
`IncompleteSnapshotError`. No custom manifest format.

## 4. CLI shape (mirror ollama's basic usage, per owner)

Owner answer: "what ollama has for basic usage". Target surface:
`pull`, `list`, `rm`, `run`, `ps`, `show`, `serve`, `stop`, plus the two this
project needs that ollama does not have: `test` (verify before omp may use) and
`use` (make a verified model the one served).

## 5. Open items

- Exact `snapshot_download` signature in 2.4.0 (agent `HfDownloadApi`).
- ollama `list`/`ps` column semantics (agent `OllamaCliSurface`).
- Whether upstream exposes readiness beyond port binding (agent `MlxServerBehavior`).

## 6. Observed performance and what it means for a coding agent

Measured on this pair (Qwen3-14B-4bit, tensor-parallel, 2 ranks, Thunderbolt):

| Observation | Evidence |
|---|---|
| Ring forms in ~1 s; pair ready in 11-12 s | `/tmp/mlx-rank0.log` `[ring] joined rank=0 size=2 after 1 attempt(s)` |
| Short completion: 7.0 s for a one-word answer, `finish_reason=stop` | direct `api.chat` call |
| Tool call parses through the pair | `_gate_tools` returned True |
| ~533-token prompt prefilled in ~5 s (~100 tok/s prefill) | `Prompt processing progress: 533/533` over 07:40:00.8→07:40:05.2 |
| A 300 s agent turn did not finish | omp client timed out; server logged `BrokenPipeError` on flush after HTTP 200 |

**CORRECTION (measured directly, `sharded_load` + `stream_generate` on both
ranks):** sharded decode is **9.75 tok/s**, not 0.4. Load 2.5 s, 48 tokens in
4.92 s. The earlier 0.4 tok/s figure was an artifact of the measurement, not the
system: it counted returned words while the model's reasoning tokens consumed the
`max_completion_tokens` budget invisibly, and some requests queued behind a
client that had already given up.

So tensor-parallel sharding costs ~14% of decode speed (11.3 -> 9.75 tok/s on
Qwen3-14B-4bit), which is the sensible result for 80 synchronous all_sum
collectives per token at 0.13 ms each + halved per-rank matmul work. It is
*not* the 28x penalty an earlier, mis-measured run suggested.

The remaining real cost of sharding is memory, not speed: the 16 GiB peer caps
total weights at ~13 GiB (`mlxcluster/models.py:188`), so sharding cannot reach
the models that would motivate it.
