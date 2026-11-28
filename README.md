# mlxshard — one MLX model on this Mac, or across two

A local model server with a small command surface, for coding agents.

```sh
uv tool install -e .          # once; puts mlxshard on PATH

mlxshard pull mlx-community/Qwen3-Coder-30B-A3B-Instruct-3bit
mlxshard test Qwen3-Coder-30B-A3B-Instruct-3bit
mlxshard use  Qwen3-Coder-30B-A3B-Instruct-3bit
```

That downloads the model (to both Macs when `MLX_PEER` is set), proves it
works, serves it, and points your agent at it. `mlxshard --help` lists the
rest. The Taskfile is scaffolding
only — see AGENTS.md.

**One model resident at a time.** Loading a second model in place needs both
sets of weights in memory at once, which is a Metal out-of-memory failure
mid-request rather than a recoverable error. `use` restarts the server on the
new model instead — 4-12 seconds.

**Context: ~52k tokens measured, not 262k.** The advertised window is unreachable
on 24 GiB because weights take 12.44 GiB of a 17.76 GiB Metal working set. Three
things set the real ceiling, all measured on this Mac with a 52,190-token prompt:

| Setting | Furthest prefill |
|---|---|
| upstream defaults (fp32 KV, 2048-token steps) | 26,624 tokens |
| + 8-bit KV cache | 26,624 tokens — *unchanged* |
| + 256-token prefill steps | **52,190 tokens, completes** |

So the binding constraint was transient attention memory per prefill step, not
the KV cache. Both fixes are on by default; `mlxshard doctor` reports the config.

**Serving mode is automatic.** A model that fits this Mac is served on it
alone; only a model too large for one machine is sharded. Measured on
Qwen3-14B-4bit: 11.3 tok/s on one Mac, 9.75 tok/s sharded. Sharding costs
~14% of decode speed, and its real limit is memory — the smaller Mac caps total
weights near 13 GiB.

**One Mac is a complete install.** Sharding is opt-in: set `MLX_PEER` to the
second Mac's ssh target and both machines get the weights. The numbers below
were measured on one such pair.

| | |
|---|---|
| this Mac | 24 GiB M4 Pro, serves HTTP on `:8420` |
| peer | 16 GiB M4, reached over ssh as `$MLX_PEER`; joins only when sharding |
| link | Thunderbolt, 40 Gb/s, private subnet both machines share |

```sh
mlxshard serve                       # one Mac, whatever fits it
MLX_PEER=me@192.168.10.2 mlxshard use Qwen3-Coder-30B-A3B-Instruct-3bit
```

`MLX_PEER` takes anything `ssh` accepts: `user@host`, or a `~/.ssh/config`
alias. `MLX_PEER_ROOT` overrides where the peer keeps its copy (default
`~/mlx-cluster`). No peer, no error — models that fit one Mac never mention it,
and `list`'s PLAN column says `no-peer` rather than `unsupported` for anything
that would shard given a second machine.

The engine is upstream `mlx_lm.server`. It sends each request to every rank over
the same collective the model uses, so the ranks cannot drift apart. An earlier
custom server kept a second coordination channel and hung the pair permanently on
the first model mismatch; do not rebuild that.

## A second runtime: packed LookAtMyQuant checkpoints

Some models are not safetensors and `mlx_lm` cannot load them at all. Packed
[LookAtMyQuant](https://lookatmyquant.com/) checkpoints store per-layer `.npz`
trellis weights plus a `steering.safetensors`, and decode through their own
runtime (`lamq`). `mlxshard` drives them with the same `pull`/`test`/`use`:

```sh
task setup:packed:setup                            # install the runtime (own venv)
mlxshard pull shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-12.8GB
mlxshard test Inkling-2-Mini-LookAtMyQuant-12.8GB  # the five gates
mlxshard use  Inkling-2-Mini-LookAtMyQuant-12.8GB  # serve + point omp at it
```

`pull`/`test`/`use`/`ps`/`run`/`stop`/`rm` all work; `doctor` reports the packed
server's own flags. Three things genuinely differ, and are decided by the
checkpoint's `manifest.json` rather than by its name:

| | mlx-lm weights | packed checkpoint |
|---|---|---|
| engine | `mlx_lm.server` | `runtime_mlx serve` (LookAtMyQuant venv) |
| serving | one Mac, or sharded across both | **one Mac only** — no `shard()` exists |
| weight probe | `model*.safetensors` | `*.npz` + `steering.safetensors` |
| context | model's window, capped by KV headroom | the `--context` the server enforces (32k) |
| drafter | none | optional DSpark `mtp*.safetensors`, found beside the model |

Measured on this Mac (M4 Pro 24 GB) with `Inkling-2-Mini-LookAtMyQuant-12.8GB`
and its 4-bit drafter: 12.7 GB packed weights, 14.25 GB resident with the
drafter, ~7 s cold load, 21 tok/s serial decode, 33-40 tok/s with drafter
acceptance on chat prompts. All five gates pass; a real tool call parses.

## Using it

One model runs at a time. `mlxshard` is the whole interface.

**Context: ~52k tokens measured, not 262k.** The advertised window is unreachable
on 24 GiB because weights take 12.44 GiB of a 17.76 GiB Metal working set. Three
things set the real ceiling, all measured on this Mac with a 52,190-token prompt:

| Setting | Furthest prefill |
|---|---|
| upstream defaults (fp32 KV, 2048-token steps) | 26,624 tokens |
| + 8-bit KV cache | 26,624 tokens — *unchanged* |
| + 256-token prefill steps | **52,190 tokens, completes** |

So the binding constraint was transient attention memory per prefill step, not
the KV cache. Both fixes are on by default; `mlxshard doctor` reports the config.

**Serving mode is automatic.** A model that fits this Mac's memory is served on
it alone; only a model too large for one machine is sharded across both. This is
measured, not assumed: Qwen3-14B decodes at 11.3 tok/s on one Mac and 9.75
tok/s sharded. Sharding costs ~14%, because every rank waits on the other per
token. (An earlier 0.4 tok/s figure was a measurement error: returned words were
counted while reasoning tokens consumed the budget.)

```sh
mlxshard pull mlx-community/Qwen3-Coder-30B-A3B-Instruct-3bit   # both Macs
mlxshard test Qwen3-Coder-30B-A3B-Instruct-3bit                # prove it works
mlxshard use  Qwen3-Coder-30B-A3B-Instruct-3bit                # serve + point omp
mlxshard ps                                # what is running
mlxshard stop                              # stop both ranks
```

| Command | What it does |
|---|---|
| `pull <repo>` | Downloads weights to `~/mlx-cluster/models/<name>`. Text models go to **both** machines; packed checkpoints, drafters and the three one-shot runtimes (image, speech, video) are local-only. Idempotent; refuses if the disk is short. |
| `list` / `ls` | Known models, size on disk, whether verified, PLAN (what `use` would do here: `single`, `pipeline`, `tensor`, `unsupported`) and CONTEXT — the window this machine can actually serve. Then one table per non-text kind (`Image`, `Speech`, `Video`) showing RUNTIME and the RESOLUTIONS its gates proved. |
| `discover` | MLX models on the Hub this pair could serve, re-queried every run. Verdict: `pipeline`, `single`, `too-big` or `unknown`. Read-only — `pull` then `test` still proves one. |
| `show <name>` | Kind, runtime, repo, revision, path, context, per-gate results. |
| `test <name>` | The five gates below for a text model; the kind's own gates otherwise. **A model `use` accepts has passed all of them.** |
| `use <name>` | Restarts the pair on a verified text model and rewrites omp's provider. For an image/speech/video model it stops the resident LLM, records the kind's default, and prints the one-shot command — it never starts the pair. |
| `serve [name]` | Start the pair without touching omp's config. |
| `ps` | Which ranks are up, plus SERVING (how the process was actually started, read from its argv) against PLAN, and a note when they disagree — a stale process in the slower of two modes otherwise looks healthy on every line. |
| `run <prompt>` | One completion against the running model. |
| `image <prompt>` | One mflux PNG. `-o PATH`, `--size WxH` (default 1024×1024), `--seed`, `--steps`, `--json`. Default path `~/Pictures/mlxshard/<slug>-<seed>.png`. |
| `say <text>` / `speak` | One Libra-TTS WAV. `--voice` (nina, sofia, aliya, maya, omar, jon, bob, sam), `--seed`, `--json`. Default path `~/Music/mlxshard/<slug>.wav`. |
| `video <prompt>` | One LTX-2.5 mp4 with sound. `--size` (default 768×448), `--frames` (0 = the pack picks the length), `--seed`, `--json`. Minutes, not seconds; default path `~/Movies/mlxshard/<slug>-<seed>.mp4`. |
| `rm <name>` | Delete from both machines (stops the pair first). |
| `doctor` | Report leaked servers, swap pressure and ring-port state. Exit 1 on a problem. |
| `stop` | Also clears servers that outlived an earlier command. |

### The five gates

Each one exists because it caught a real failure on this pair. Gates are **per
kind**: a text model proves the five below, an image model proves generation at
512² and 1024², a voice model `load` and `speech`, a video model `load` and
`clip`. One shared tuple made an image entry impossible to verify.

| Gate | Proves |
|---|---|
| `load` | Both ranks load the same weights and join the ring. |
| `generate` | A real completion returns text and a stop reason. |
| `tools` | A model tool call parses into `tool_calls` — what a coding agent needs. |
| `context` | A realistic agent-sized prompt completes. Sized by the KV cache the machine can afford, not by the advertised window — 75% of a 262k window is a 140k-token prompt that no 24 GiB Mac can hold. |
| `memory` | Per-rank weights fit the peer's Metal budget with room for KV cache. |

### Image, speech and video

Three more runtimes behind the same `list`/`pull`/`test`/`use` surface. All three
are **one-shot subprocesses on this Mac**, not servers: none uses the Thunderbolt
ring, so `pull` never copies them to the peer and `use` never starts `pair.start`.

```sh
mlxshard pull mflux-community/qwen-image-2-1-turbo-mflux-q4
mlxshard test qwen-image-2.1-turbo-q4        # 512² then 1024², one process each
mlxshard use  qwen-image-2.1-turbo-q4        # stops the LLM, records the default
mlxshard image "a red ceramic cup" --size 512x512
```

Two measured facts shape this: a 512² image peaks at **5.52 GiB**, and two
resolutions in ONE process peak at **18.69 GiB** because the transformer stays
resident — so `test` spawns twice. The runtimes need `mflux`, `libra-tts` and
`ltx-pipelines-mlx` in the *serving* interpreter; the tool env deliberately has
none of them, so `mlxshard --help` still runs on a bare interpreter.

### Why only one model at a time

Reloading a model in place needs both models' weights resident at once. On the
16 GiB peer that is a Metal `Insufficient Memory` failure mid-request, not a
recoverable error. `use` stops the server and starts it again on the new model
instead — about 4-12 seconds, measured.

### When it stops answering

The server handles one request at a time. If a client disconnects mid-stream, one
rank can be left inside a collective forever: the port answers, `/health` says
200, and requests never return. `mlxshard ps --check` detects that; `mlxshard serve`
restarts. Plain `mlxshard ps` stays fast and reports `busy` while a request is in
flight.

### Proving the model can actually do agent work

Passing the `tools` gate means one call parses. It does not mean the model can
complete a task. `task smoke:coding` runs a real loop — `read_file`,
`write_file`, `run_tests` — against a deliberately broken module and requires
the suite to go green.

Measured on `Qwen3-Coder-30B-A3B-Instruct-3bit`: 6 tests green in 3 tool turns,
~12s. The task must state the intended semantics; given failing assertions alone
the same model spent 12 turns fixing one of three bugs.

### How omp reaches it

omp's `mlx-shard` provider always sends the model id `default_model`, which is
the only id `mlx_lm.server` maps to the resident weights. Any other id is
treated as a filesystem path and triggers a reload that first destroys the
currently loaded model, so `use` rewrites the provider entry rather than adding
a second one.

**The window is usually the client's problem, not the model's.** omp's first
request is ~31.5k tokens with its default MCP servers, ~18.1k after
`disabledServers` trims them, and 138 with `--no-tools` — so the same model can
fail and work depending only on the client's config. Over the window,
`mlx_lm.server` kills its generation thread and answers `404 generation thread
died` to everything until restarted, which reads as a broken server. `use` warns
below 32k, `list` marks the row, and `docs/agent-clients.md` has the measured
numbers and the trim recipe.
