# AGENTS.md

Instructions for agents working in this repo. Read before running anything.

## Two entry points: `shardly`, then the Taskfile

**`shardly` is the tool.** Anything it does, run it directly. It is installed
(`uv tool install -e .`), on PATH, and its command surface is
`src/shardly/cli.py`. The Taskfile covers scaffolding the tool does not.

**The Taskfile is scaffolding**: building interpreters, ssh/Thunderbolt
bring-up, benchmark harnesses, raw curl probes. If a task is missing for
scaffolding you need twice, add the task.

```sh
shardly --help      # what the tool does
task --list         # what the scaffolding does
```

The rule exists because ad-hoc commands bypass the paths, venvs and model names
these encode, and every one is a place to get it wrong. Real
examples from this repo — a `python3.12 -m venv` hand-rolled by an agent
produced an environment that `shardly.config` did not point at; a hand-run
benchmark reported numbers from a prompt cache instead of the model
(`tests/smoke/mode_bench/run.py` already defeats the cache, and says so); and
`./mlx` once resolved to a directory that was a symlink to the *live serving
interpreter*, so "delete the venv in the repo" would have killed the server.

### The task map

**`shardly` is the tool. The Taskfile is scaffolding.** If an action is
something the tool does, type `shardly <command>` — there is no `task` alias
for it any more, because a second path to the same operation is a second thing
to keep in step.

| need | command |
|---|---|
| what models are cached, their architecture, whether proven | `shardly list` (`ls`) |
| download a model to **both** Macs | `shardly pull <repo> [--name X]` |
| gate a model (load/generate/tools/context/memory) | `shardly test <name>` |
| serve a model and point omp at it | `shardly use <name> [--context N]` |
| serve, mode explicit | `shardly serve --mode single\|shard` |
| stop / inspect | `shardly stop`, `shardly ps [--check]` |
| details and gate results for one model | `shardly show <name>` |
| delete from both Macs | `shardly rm <name>` |
| one prompt against the running model | `shardly run "<prompt>"` |
| diagnostics | `shardly doctor` |
| what on the Hub this pair could serve now | `shardly discover [--sort recent] [--since YYYY-MM-DD]` |
| benchmark history | `shardly history` |
| copy models to the peer | `shardly sync status\|pull\|mirror` |
| autostart at login | `shardly autostart install\|remove\|status` |
| point editors at the model | `shardly editors zed` |

Only these remain as tasks, because they are shell-shaped work the tool does not do:

| need | task |
|---|---|
| unit tests (needs no install) | `task test`, or `uv run --with pytest pytest tests/unit` |
| benchmark the live server | `task bench` |
| what a turn feels like through omp, into the history | `task bench:omp` |
| single vs sharded, with a written report | `task bench:compare` |
| every model × both modes × context ladder | `task bench:matrix` |
| pipelined vs tensor-parallel A/B | `task bench:pipeline` |
| prove tool use end to end | `task smoke:coding` |
| long-context agent task | `task smoke:longctx` |
| two models, graded head to head | `task smoke:compare -- --a X --b Y` |
| which models can shard, and how | `task models` |
| Metal working set + free memory, both Macs | `task mem` |
| raw endpoint probes (curl, no client) | `task chat`, `task tools`, `task health` |
| logs | `task logs`, `task logs-ranks`, `task logs-peer` |
| Thunderbolt link status | `task setup:link:check` |
| why RDMA/JACCL is or is not available | `task setup:link:rdma` |
| shell on the peer | `task setup:link:ssh` |
| packed LookAtMyQuant runtime | `task setup:packed:setup`, `:versions`, `:lock` |

### Layout

```
Taskfile.yml          everyday: tests, mem, models, logs, raw curl probes;
                      includes bench/ + smoke/ + setup/
Taskfile.bench.yml    bench:*   bench, compare, matrix, pipeline
Taskfile.smoke.yml    smoke:*   coding, longctx, compare, glm4bit
Taskfile.setup.yml    setup:*   link:* (thunderbolt, ssh), packed:* (lamq venv)
src/shardly/          the tool: cli.py is the command surface
docs/agent-clients.md why a client's fixed prompt, not the model, usually
                      decides whether serving works — with measured numbers
docs/research/        dated research per feature, each claim sourced
docs/reviews/         dated review docs, findings and what fixed them
```

The 26 tasks that only re-ran `./mlx X` were deleted along with the `./mlx`
launcher itself; `shardly X` is shorter and cannot drift from the CLI.

Rules when adding a task:

- **No literal interpreter paths.** Use `{{.PY}}`. A task that hardcodes
  `~/shardly/.venv/bin/python` is a review defect.
- **No literal peer.** Use `{{.PEER}}`, which is `SHARDLY_PEER` or empty (the
  legacy `MLX_PEER` is still accepted, by the tool and by the Taskfile). A task
  that hardcodes one person's `user@host` is a review defect for the same
  reason: it is one machine's fact in a file everyone runs.
- **No literal model names.** Use `{{.MODEL | default .MODEL_DEFAULT}}`. Leave
  `MODEL` empty in the root vars: go-task's `default` only fires on an EMPTY
  value, so a hardcoded value silently overrides every default in the file.
- **Quote commands that start with a template var** — `- '{{.PY}} …'` — or YAML
  reads the braces as a mapping and the file will not parse.
- **Do not repeat the include key** in a task name. A file included as
  `bench:` must not define `bench:matrix`; that becomes `bench:bench:matrix`.
- **One implementation per concern.** If `task X` and `shardly Y` both answer
  "what is running", delete the task — 26 such wrappers were removed.

## Never hand-edit a package install

Python environments are built by tasks with `uv`, pinned:

- The serving runtime lives at `~/shardly/.venv` (403 MB, outside the repo).
- The packed runtime runs in `.venv-lamq` (in-repo, Python 3.15, pinned by
  `lamq-requirements.lock`), built by `task setup:packed:setup`. Re-pin with
  `task setup:packed:lock` and inspect with `task setup:packed:versions`.
- Do not `pip install` into either by hand, and do not point config at a venv
  outside this repo: an external volume is storage whose paths have
  already gone stale once, and a runtime that disappears with an unmounted
  volume fails in a way that reads like a broken model.

## Serving facts measured on this pair

Every number below was measured here:

- **One Mac is a complete install.** `SHARDLY_PEER` is empty by default (its
  legacy spelling `MLX_PEER` is still read) and every
  peer-touching path must treat that as "single Mac", not as an unreachable
  machine: `pull` skips the mirror step, `sync` says there is nothing to sync,
  `rm` records no tombstone, `list` says `no-peer` instead of `unsupported`, and
  a shard launch refuses *before* `stop` kills anything. Conflating "no peer" with
  "peer down" is the defect class this setting exists to remove.
- **Prompt length picks the mode.** Sharding loses on
  decode (every token crosses Thunderbolt) and wins on prefill. Crossover is
  ~750 prompt tokens; `ModePolicy` in `shardly/config.py` owns the number,
  and `SHARDLY_MODE_BY` / `SHARDLY_MODE_MIN_CONTEXT` override it.
- **`--pipeline` is required when sharding.** Tensor parallelism is the
  upstream default and costs 3.5× on this pair.
- **MoE and dense differ.** A 30B-A3B MoE keeps only ~0.70–0.80× of its decode
  when split; a dense model is at parity. `task ls` labels each model.
- **`--kv-bits` must be off when sharding.** A quantized KV cache desyncs the
  ranks and the output becomes incoherent token soup.
- **A rank 1 must run inside an ssh session the launcher holds open.**
  Orphaned via `nohup … &`, the peer's NECP policy denies every connect before
  a SYN reaches the wire and MLX reports a stale `errno 60`.
- **gpt-oss cannot be an agent here.** Its sliding-window attention needs a
  `RotatingKVCache`, which mlx-lm cannot quantise (`NotImplementedError:
  RotatingKVCache Quantization NYI` — so `gpt_oss` is in the KV exclusion list
  and loads in 8 s instead of 332 s), and its tool calls are OpenAI harmony
  format, for which mlx-lm 0.32.2 ships no parser. It is the fastest model here
  (50.6 tok/s single-Mac) with the largest window (48k), and it fails the
  `tools` gate — for a runtime reason, which `_gate_tools` now names.
- **A detached rank 1 does not rejoin a ring.** Measured: killing rank 1 on a
  healthy pair and relaunching it with `nohup` left the pair at "rank 1 is
  down" indefinitely; a full stop/start reformed it in 13 s. The peer's NECP
  policy denies the connect from a process with no controlling session, so
  recovery is a RESTART, and that is what the supervisor does.
- **A sharded model is charged only its own stage.** Rank 0 holds
  ~4.2 GiB of a 15.7 GiB pipelined model (rank 1 holds the rest), so
  `models.resident_weights` bills this Mac for its own layers. Charging the whole
  checkpoint left 1.06 GiB of KV headroom and reported 20,679 tokens for a model
  whose arithmetic gives 48,000 — and only sharded models were hit, i.e. the ones
  that were too big to fit in the first place.
- **A prefill past ~35k kills the peer, and swap pressure is only part of it.**
  Measured on an idle machine (swap 16%): GLM prefill completed at 28,032 and at
  34,030 twice, then killed rank 1 at 40,028 after 27,904 tokens of progress.
  Earlier, with swap at 92% from an unrelated build, it died at 24,320 — so
  pressure lowers the ceiling but does not explain it on its own: the peer is a
  16 GiB Mac holding most of the layers, and its RSS at failure was 7.8 GiB, not
  a jetsam kill. Treat ~34k as the measured ceiling here. `context_budget`
  halves the advertised window past `pair.SWAP_DANGER` because that is the one
  factor the tool can see before a load; it is a guard, not a full model. A
  prefill that dies takes the whole server with it and surfaces minutes later as
  a dropped connection, which reads like a link fault.

## Agent clients: the window is the constraint, and it belongs to the client

The tool serves an OpenAI-compatible endpoint. What breaks in practice is the
**client's fixed prompt** outgrowing the window.
`mlx_lm.server` reacts to an over-window prompt by killing its generation thread
and then answering `404 generation thread died` to *every* later request until
the pair is restarted. That reads as a broken server, so it is worth knowing the
numbers.

Measured on this pair against omp (a Claude-Code-class agent):

| Client configuration | First-request prompt |
|---|---|
| omp, default (12 MCP servers) | ~31,565 tokens |
| omp, `disabledServers` trims MCP to 4 | ~18,105 tokens |
| omp, `--no-tools` | 138 tokens |

The window a model needs is set by the **client's config**: GLM-4.7-Flash at
48,000 both fails (31.5k prompt) and works (18.1k prompt) on the same weights. That is why `use` only *warns* below
`AGENT_PROMPT_FLOOR_TOKENS` and `list` only marks the row.

How to trim an omp client:

- **MCP is the biggest single lever.** omp's `mcp.json` has **no per-server
  `disabled` field** — the schema sets `additionalProperties: false`, so a
  `"disabled": true` you write is silently ignored (this cost an hour). The
  documented key is the top-level denylist:

  ```json
  { "mcpServers": { … }, "disabledServers": ["unused-server"] }
  ```

  That alone measured 29,668 → 18,105 tokens here.
- **Per-server `instructions: false`** drops a server's guidance block while
  keeping its tools.
- `--no-tools` collapses the prompt (18,105 → 138) because tool schemas are
  ~99% of the fixed cost; `--tools` alone is *not* an allowlist, it only enables
  names — `--no-tools` is what restricts.
- Other flags, measured: `--no-context-files` −609, `--no-extensions` −289,
  `--no-lsp` −81, `--no-rules` ±0. `--no-skills` **increases** the prompt by
  ~494 (reproducible), so do not reach for it.
- `omp config list` is authoritative for keys; `omp://settings.md` documents
  them. `tools.commands` (default true) is the valve that mounts non-essential
  tools as bash subcommands rather than shipping their schemas every request.

Harness choice matters more than any flag: the whole Claude-Code-class family
sits at 13k–32k on first call, while minimal harnesses are far lower — aider
~1,400 (591 with `--map-tokens 0`), mini-SWE-agent 1,171. If a 20k window is the
hard ceiling, the harness is the lever with the biggest range.

## Verify, then claim

Run the narrowest thing that exercises the change and report what it printed.
`task test` for code. For anything serving-related, a run that reaches
`/health` 200 and returns a coherent completion, not just a log line that looks
right. Measurements carry the sample size and spread; a two-sample ratio with a
2.5 tok/s stdev is not a result.
