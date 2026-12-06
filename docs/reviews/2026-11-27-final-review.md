# Final review — `shardly` after the repo move

Date: 2026-11-27. Scope: the whole of `src/shardly/` (22 modules, ~7.1k lines),
`tasks/unit/`, `Taskfile*.yml`, `pyproject.toml`, `README.md`, `AGENTS.md`.
Baseline: `8db90ce` (the commit the 2026-11-26 review ended on).

Reviewers, all run read-only and in parallel:

| Reviewer | Focus |
|---|---|
| `architect-reviewer` | layering, ownership, duplication, dead code, doc drift |
| `code-reviewer` | correctness, swallowed errors, structure budgets, test coverage |
| `security-reviewer` | injection, path escape, secrets, temp files, TOCTOU |
| `python-pro` | process lifecycle, concurrency, timeouts, dependency APIs |
| `scout` | external-behaviour claims verified against primary sources |
| `python-pro` (dep pass) | every `cyclopts` / `huggingface_hub` / `mflux` call site vs its pinned version |

Plus repowise on the baseline: `risk 96171eb..HEAD` (99th percentile size),
`health` (7.99/10 overall, `cli.py` 2.81), `dead-code` (4 findings, 0 cleanup-ready).

## What was wrong, and what changed

Every item below was reproduced before it was fixed. Tests: 386 → 395 passing.

### Blockers

| # | Defect | Evidence it was real | Fix |
|---|---|---|---|
| B1 | `LAMQ_PY` resolved to `<repo>/src/.venv-lamq` — the packed runtime was permanently unavailable | `config.REPO_ROOT = parents[1]` printed `<repo>/src`; the venv is at `<repo>/.venv-lamq`; `packed.python_available()` → `False` | `parents[2]` |
| B2 | A subset `save_registry` erased every name it was not given | Ran it: `{alpha, beta}` then `save_registry({"gamma"})` loaded back as `{"gamma"}` — and `_registry_including_disk` does exactly that on every `list`/`test`/`use` | `save_registry` now unions with the disk copy under the file lock; `rm` passes `removed=[name]` explicitly |
| B3 | Two owners for the client port: the supervisor, and `pair.start` | `pair.start` binds `api_port` and begins with `pkill`; `supervisor_running()` was consulted only by leak detection | `use`/`serve` hand the choice to a running supervisor instead of starting a second rank 0 |
| B4 | `verify_complete` could never run — `snapshot_download` requires `repo_id`, which the signature omitted | `TypeError: snapshot_download() missing 1 required positional argument: 'repo_id'` | Takes `repo`, and `pull` now calls it after the download |

### Security (all reachable from `registry.json`, which is a plain user-editable file)

| # | Defect | Fix |
|---|---|---|
| S1 | `--model {model_path}` unquoted in rank 1's peer shell command | `shlex.quote()` |
| S2 | `rm -rf {target}` unquoted on the peer | `shlex.quote()` (matches `sync.prune_peer`, which already did) |
| S3 | Peer download program embedded repo/revision/path, sent as a shell token via `json.dumps` | Program now goes on stdin (`python -`), the seam `image.py`/`tts.py` already use |
| S4 | `model_dir(name)` = `MODELS / name`: an absolute name discards the base, `..` walks out — delete/write/serve arbitrary paths | Guarded at the single join: absolute or `..` raises |
| S5 | Fixed `/tmp/mlx-*.log` paths opened with `open(path, "wb")` | One definition in `config.LOGS` under `~/shardly-cluster/logs`, created on write |

### Correctness

| # | Defect | Fix |
|---|---|---|
| C1 | Supervisor restarted the alphabetically-first verified model after an idle eviction | `use` records `defaults.json`; the supervisor serves that, refuses to guess between several |
| C2 | Supervisor launched `mlx_lm.server` over packed `.npz` weights | `_supervised_argv` mirrors `pair.start`'s packed dispatch |
| C3 | `history --model X` printed every model — `summary()` had no filter | `summary(path, model=…)` |
| C4 | `plan_pull`'s disk refusal was defeated when the tree listing failed (`total_bytes=0` → "0 B to download") | Refuses with the reason instead of planning a size it does not know |
| C5 | The `context` gate sized KV from `model_dir(name)` even when the entry serves from `entry.path` — the ceiling was skipped for exactly those models | Takes the served path |
| C6 | The memory gate always assumed `shard` when `--mode` was omitted, while `pair.start` re-decided by fit | One `pair._serving_mode()` result feeds both |
| C7 | `--idle 0` (documented "never unload") was translated to `None`, then fell back to the 300 s default | `Idle.should_evict` treats `<= 0` as never |
| C8 | Malformed `Content-Length` killed the proxy's connection thread with a traceback | Returns `None` (a 400-shaped drop) |
| C9 | `sync mirror` passed `--info=progress2`, which openrsync (macOS 15+'s `/usr/bin/rsync`) rejects | Flag dropped; verified `openrsync` accepts `-aL`, `--ignore-existing`, `--progress` and rejects `--info=` |

### Dead code and second conventions

- `image.weights_bytes`, `tts.weights_bytes`, `video.weights_bytes` — three
  re-export wrappers around `pair.weights_bytes` with no callers (repowise,
  `--include-internals`, flagged all three). Deleted; `video` calls `pair` directly.
- `store.write_json` — a wrapper with no importers, written and superseded in the
  same change. Deleted.
- Four copies of "an entry's weights directory" (`cli._weights_path`,
  `kinds._weights`, `models.test_model`'s inline, `omp._model_path`) → one
  `config.entry_path`. Same for the name-or-path case: `config.weights_dir`.
- `RANK1_LOG` was defined twice (`shell.py`, `pair.py`); three log paths lived in
  three modules. One definition in `config`, and `Taskfile.yml`'s `logs*` tasks
  now read the same paths.
- `_peer_address` ran its own `ssh ... ifconfig`, bypassing the `Shell.remote`
  that exists to set the peer's PATH — the exact drift `shell.py`'s docstring
  claims to prevent. Now goes through `Shell`.
- `cli.main`'s `except KeyboardInterrupt` was unreachable: cyclopts defaults
  `suppress_keyboard_interrupt=True` and exits 130 itself. Removed.

### Structure (cli.py had grown past its baseline)

`cli.py` was 1338 lines at the baseline and 1393 after the media commands landed.
Extracted:

| New module | Contents |
|---|---|
| `media.py` | `image` / `say` / `video` command bodies, `parse_size`, `_one_shot_entry`, `_refuse_while_serving` |
| `exits.py` | `OK` / `FAIL` / `USAGE`, imported under their old names in `cli.py` |
| `registry.with_disk` | the disk-aware registry loader four commands shared |
| `store.py` | the one locked, fsynced JSON read-modify-write |

`cli.py` is now 1190 lines.

### Dependency verification (context7 + upstream sources at the pinned tags)

| Call | Verdict |
|---|---|
| `cyclopts 5.5.3`: `App(result_action="return_value")`, `@app.command(name=, alias=)`, `Parameter(name=[...])`, `Literal`/`list[T]` params | all correct; `--help`/`--version` return `None`, unknown command exits 2 (measured) |
| `app.register_install_completion_command()` | correct, but the comment claimed a `--show-completion` that does not exist — comment fixed, verified against the binary |
| `huggingface_hub 2.5.0`: `snapshot_download`, `hf_hub_download`, `HfApi.list_models`/`model_info`/`list_repo_tree`, `errors.IncompleteSnapshotError.snapshot_path` | all present in the pinned source; `verify_complete` was the one call site that had the API wrong |
| `mflux 0.24.0`: `CallbackManager`, `ModelConfig.qwen_image_21_turbo`, `Qwen21TurboScheduler`, `QwenImage21`, `Qwen21LatentCreator` | present at the tag; the child asserts the scheduler before generating |

### External claims (primary sources)

Verified: `mx.distributed` ring blocking semantics behind the wedge design; launchd
plist keys and `KeepAlive=false`; ssh `BatchMode=yes` is non-interactive; `uv tool
install -e .` ignores `uv.lock` and re-resolves from the declared bounds.
Wrong: the rsync `--info=progress2` claim (fixed). Moot: there was never a
`--delete`/include-exclude set for the mirror (prune is `rm -rf` by tombstone).

## Findings left open, with reasons

| Finding | Reason it stands |
|---|---|
| `cli.py` health 2.81/10, CCN 16 | Still the dispatch surface with 20 commands; the cohesive media block was the cheap split. A further split wants its own focused change with its own green net. |
| `pair.start` "many paths" (repowise's top suggestion, +2.5) | Real, but it is a state machine over two machines and a ring; splitting it blind risks the ordering invariant the module docstring documents. BACKLOG. |
| Three JSON writers still have one lock each, not one global order | They never hold two locks at once, so no deadlock is possible; a shared lock order would be a new abstraction for a case that cannot occur. |
| `pipeline_auto_parallel` unused export (docs/archive) | Archive reference file, deliberately retained as documentation. |
| `scripts/probe_kv_compare.py` in_degree 0 | Standalone script, run by hand. |
| Peer interpreter is assumed (`~/.venv/bin/python` from this Mac's HOME) | Requires a live peer to verify properly; recorded here rather than half-built. |

## Verification run

```
uvx ruff@0.15.21 check src tests   → All checks passed
uv run pytest tests/unit           → 395 passed
shardly doctor                    → servers: none leaked; ring port free
```

New regression pins in `tests/unit/test_core.py`: the path-escape guard (3), the
registry subset-save (2), the rank-1 quoting (1), and `plan_pull` refusing an
unreadable size (1).
