# Plan: usable MLX cluster — on-demand models, verified before use

Research: `docs/research/2026-11-26-mlx-cluster-product-research.md`

## Owner decisions locked this session

| Question | Answer |
|---|---|
| Model residency when a different model is requested | **Restart the pair** (~20 s). One model resident, guaranteed; no Metal OOM. |
| Verification before omp may use a model | All five: both ranks agree, generates coherently, real tool call parses, long prompt survives, per-rank memory fits with KV headroom. |
| Where downloaded models live | **Both Macs, same path** — `~/shardly-cluster/models/<Name>` resolves identically (local symlink, peer real dir), required because the model path travels through the collective. |
| Command surface | ollama's basic usage: `pull`, `list`, `rm`, `run`, `ps`, `show`, `serve`, `stop`, plus `test` and `use`. |

## Design in one paragraph

Serve with upstream `mlx_lm.server` (never our custom shard server): rank 0
serves HTTP, rank 1 joins, and every request reaches both ranks over the same
collective as generation, so they cannot desync. Exactly one model is resident.
`mlx pull <repo>` downloads an MLX model into the shared model directory on both
machines; `mlx test <name>` runs the five verification gates with the pair
actually loaded; `mlx use <name>` restarts the pair on a verified model and
points omp at it; omp always sends the literal string `default_model`, which is
the only model id upstream maps to the configured weights.

## Invariants (must never be violated)

1. Both ranks are launched with the **same** `--model` string and the same
   `MLX_HOSTFILE`; the path must exist identically on both machines.
2. `--served-model-name` is never used to relabel different weights again: the
   served weights are always derived from one name via `models.json`.
3. omp's configured model id is exactly `default_model`.
4. A model is only eligible for `use` after `test` passed all gates.
5. One model resident per process. No in-process model switching anywhere.

## Non-goals

- No in-process model switching (Metal OOM, proven in research §2).
- No forking `mlx_lm.server`.
- No LocalAI, no exo, no `backends/metal-mlx-distributed` custom coordinator.
- No multi-user auth, no remote (non-Thunderbolt) serving.

## Deliverables

### Group 1 — `scripts/mlxctl.py` core: registry, process control, serve

Single Python CLI (no bash quoting hazards across ssh). Pure functions for
registry/paths/render; thin imperative shell for subprocess + ssh.

- Model registry file `~/shardly-cluster/registry.json`: `{name: {repo, path, verified_at, gates}}`.
- `serve <name>`: stop both ranks, launch upstream `mlx_lm.server` on rank 0 and
  rank 1 with identical `--model`, wait for readiness, assert both alive.
- `stop`, `ps`, `list`, `show`, `rm`.
- Reuses `scripts/preflight.py` for the memory gate rather than reimplementing it.

### Group 2 — `pull` + `test` (verification gates)

- `pull <repo>`: `snapshot_download(local_dir=..., allow_patterns=[mlx-relevant])`
  on both machines; idempotent; refuses if disk short; records `repo` in registry.
- `test <name>`: the five gates.
  - **G1 load/agreement**: start pair; both ranks alive; request succeeds.
  - **G2 coherent generation**: a fixed prompt returns non-empty text with a
    stop reason.
  - **G3 tool call**: a request with one tool returns a parseable `tool_calls`.
  - **G4 long context**: a ~75%-of-context prompt completes.
  - **G5 memory**: reuse `preflight.py`; per-rank weights + KV budget under the
    peer's working set.
  - Record `verified_at` + per-gate results in the registry.

### Group 3 — `use` + omp wiring

- `use <name>`: refuse unless verified; write `models.yml` entry with id
  `default_model` and display name = the model; restart pair on it.
- Keep other verified models listed in a comment, not as live omp entries (they
  are not reachable without a restart, and a live entry that errors is worse
  than an absent one).

## Verification (how the change is proven)

- Unit: table-driven tests for registry read/write, path resolution, disk check,
  and the gate-result aggregation (pure functions).
- Integration: `mlx pull` a tiny MLX model on both ranks; `mlx test` it; assert
  all five gates report pass; `mlx use` it; a real `/v1/chat/completions` call
  through the pair returns 200 with a tool call; `mlx ps` shows one running model.
- Regression pin: a test asserting omp's config model id is `default_model` and
  that upstream's `_model_map` has no other key (guards the relabelling bug).

## Risks

| Risk | Mitigation |
|---|---|
| Peer's 16 GiB cannot hold a candidate model | G5 refuses before `use`; gate message names the model and the limit. |
| Restart leaves one rank orphaned | `stop` kills both by pattern on both hosts; readiness check requires both alive. |
| Download fills disk on peer | `pull` checks free space on both before starting. |
| `snapshot_download` signature drift | Pinned by a unit test that calls it with the exact kwargs. |

## Defects found while implementing (fixed, each with a pin)

| Defect | Symptom | Fix | Pin |
|---|---|---|---|
| `serve.sh` passed Qwen3-32B weights under `--served-model-name glm4` | "glm4" ran the wrong model | Deleted; the CLI derives one path from one name | `test_both_ranks_get_a_byte_identical_model_path` |
| Rank 1 launched without `--served-model-name` | rank 1 treated a normal request as a switch → different collectives → permanent hang | Deleted with the custom server; upstream broadcasts identically to both ranks | — (surface removed) |
| `~/shardly-cluster/hosts.json` held stale link-local `169.254.x` addresses | MLX failed with `Couldn't bind socket (error: 49)`, which reads like a missing Thunderbolt link | `pair.write_hostfile` discovers live addresses from the interfaces on every start | `test_start_rewrites_hostfile_instead_of_trusting_a_stale_one` |
| `~/shardly-cluster/backends` did not exist | `FileNotFoundError` on the venv interpreter | Symlinked into place; `VENV_PY` points at the cluster path | — (environment) |
| A stuck rank 0 kept :5555 bound across a restart | same misleading error 49 | `start` refuses with the port holder named | — |

## Revision: serving mode (after measurement)

Measured on this pair, same model and prompt:

| Mode | Decode | Load |
|---|---|---|
| Single Mac (24 GiB Pro) | **11.3 tok/s** | 1.8 s |
| Sharded, 2 Macs (16 GiB peer) | **9.75 tok/s** (corrected) | 2.5 s |

*Correction:* an earlier figure of 0.4 tok/s was a measurement artifact (reasoning
tokens consumed the token budget invisibly; some requests queued behind a
departed client). Direct measurement with `sharded_load` + `stream_generate` on
both ranks gives 9.75 tok/s, so sharding costs ~14%, not 28x.

Sharding's real cost is memory: the 16 GiB peer caps total weights at ~13 GiB,
so it cannot reach the models that would justify it. Default stays:

* **single Mac** when the model fits one machine's Metal working set
  (`pair.fits_one_mac`, 75% budget);
* **shard** only when it does not.

This required one engine patch: the installed `mlx_lm` build was locally patched
to force a ring and exit after ~12 s without a hostfile, which made single-Mac
serving impossible. `patches/0002-allow-single-node-serving.patch` adds the
no-hostfile branch.

Owner decision: auto mode, keep sharding as the fallback for models too large
for one Mac.
