# mlxshard: one MLX model on your Mac, or across two

![mlxshard: two Macs linked by a glowing cable](docs/assets/hero.jpg)

<img src="docs/assets/logo-mark.png" width="72" height="72" align="left" hspace="12" alt="mlxshard logo">

**mlxshard** is a local model server with a small command surface, for coding
agents.

![Topology: a coding agent talks HTTP to the supervisor on :8420, which starts
mlx_lm.server rank 0 on :8421; rank 1 on a peer Mac joins over the Thunderbolt ring
only when a model is too large for one Mac](docs/assets/topology.svg)

`mlxshard` downloads MLX weights, proves the model can actually serve an agent,
runs it behind an OpenAI-compatible endpoint, and points your editor at it. One
Mac is a complete install. A second Mac is optional, and only used when a model
is too large for one machine.

## Install

Requires macOS on Apple Silicon and Python 3.11 or newer.

```sh
uv tool install -e .          # puts mlxshard on PATH
```

Serve runs in a separate interpreter, because the CLI must stay importable on a
bare Python while MLX does not install everywhere:

```sh
uv venv --python 3.12 ~/mlxshard/.venv
uv pip install --python ~/mlxshard/.venv/bin/python -r runtime-requirements.lock
```

`mlxshard doctor` reports anything missing.

## Quickstart

```sh
mlxshard pull mlx-community/Qwen3-Coder-30B-A3B-Instruct-3bit
mlxshard test Qwen3-Coder-30B-A3B-Instruct-3bit
mlxshard use  Qwen3-Coder-30B-A3B-Instruct-3bit
```

`pull` fetches the weights, `test` proves they serve, `use` runs the server and
points your agent at it. The supervisor holds the client port, starts the real
server on the first request, and unloads it after five idle minutes.

## Sharding across two Macs

Set `MLX_PEER` to the second machine's ssh target. Anything `ssh` accepts works:
`user@host`, or a `~/.ssh/config` alias.

```sh
MLX_PEER=me@10.0.0.2 mlxshard pull mlx-community/Qwen3-Coder-30B-A3B-Instruct-3bit
MLX_PEER=me@10.0.0.2 mlxshard use  mlx-community/Qwen3-Coder-30B-A3B-Instruct-3bit
```

Both machines need the weights at the same absolute path, the serving
interpreter, and passwordless ssh. `MLX_PEER_ROOT` overrides where the peer
keeps its copy (default `~/mlx-cluster`).

Mode is automatic: a model that fits runs alone, and only a larger one is
sharded. Sharding loses decode speed, since every token crosses the link, and
wins on prompt processing. `MLX_MODE_BY` and `MLX_MODE_MIN_CONTEXT` tune the
crossover. A missing peer is not an error; `list` reports `no-peer` rather than
`unsupported` for a model that would shard given a second machine.

## Commands

| Command | What it does |
|---|---|
| `pull <repo>` | Download weights to `~/mlx-cluster/models/<name>`. Text models go to both machines; packed checkpoints, drafters and the one-shot runtimes are local-only. Idempotent; refuses if the disk is short. |
| `list` / `ls` | Known models, size, whether verified, PLAN (what `use` would do: `single`, `pipeline`, `tensor`, `no-peer`, `unsupported`) and CONTEXT, the window this machine can actually serve. Then one table per non-text kind. |
| `discover` | MLX models on the Hub this machine could serve. Read-only. |
| `show <name>` | Kind, runtime, repo, revision, path, context, per-gate results. |
| `test <name>` | The gates for that model's kind. A model `use` accepts has passed all of them. |
| `use <name>` | Restart the server on a verified model and rewrite the agent config. |
| `serve [name]` | Start the server without touching the agent config. |
| `ps` | Which ranks are up, and whether the running mode matches the plan. |
| `run <prompt>` | One completion against the running model. |
| `image <prompt>` | One image. `-o`, `--size`, `--seed`, `--steps`, `--json`. |
| `say <text>` | One spoken WAV. `--voice`, `--seed`, `--json`. |
| `video <prompt>` | One video clip with sound. `--size`, `--frames`, `--seed`, `--json`. |
| `rm <name>` | Delete the model everywhere, after stopping the server. |
| `doctor` | Report leaked servers, swap pressure and port state. Exit 1 on a problem. |
| `stop` | Stop every server, including ones that outlived an earlier command. |

## The gates

`use` refuses a model that has not passed its gates. Gates are per kind: a text
model proves the five below, an image model proves two resolutions, a voice
model proves load and speech.

| Gate | Proves |
|---|---|
| `load` | Every rank loads the same weights and joins the ring. |
| `generate` | A real completion returns text and a stop reason. |
| `tools` | A tool call parses into `tool_calls`, which is what a coding agent needs. |
| `context` | An agent-sized prompt completes, sized by the KV cache this machine can afford rather than by the advertised window. |
| `memory` | Per-rank weights fit the Metal budget with room for KV cache. |

## Context windows

An advertised context window is usually unreachable: weights take most of the
Metal working set, and attention memory per prompt step binds before the KV
cache does. `mlxshard` serves 8-bit KV with small prefill steps, and `list`
reports the window each model really holds on your machine.

Your client's config sets the window you need. An agent sending 30k tokens of
tool schemas needs 30k before it sends a word. `use` warns when a model falls
short; `docs/agent-clients.md` has the measurements and the trim recipe.

## Other runtimes

Image, speech and video models run behind the same `pull`/`test`/`use` surface:

```sh
mlxshard pull mflux-community/qwen-image-2-1-turbo-mflux-q4
mlxshard test qwen-image-2.1-turbo-q4
mlxshard use  qwen-image-2.1-turbo-q4
mlxshard image "a red ceramic cup" --size 512x512
```

All three run as one-shot subprocesses on one Mac and never use the ring, so
`pull` does not copy them to a peer. They need their own runtimes in the serving
interpreter (see the extras in `pyproject.toml`); the CLI never imports them.

### Packed LookAtMyQuant checkpoints

Some models are not safetensors and `mlx_lm` cannot load them. Packed
[LookAtMyQuant](https://lookatmyquant.com/) checkpoints store per-layer `.npz`
trellis weights plus a `steering.safetensors`, and decode through their own
runtime:

```sh
task setup:packed:setup
mlxshard pull shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-12.8GB
mlxshard test Inkling-2-Mini-LookAtMyQuant-12.8GB
mlxshard use  Inkling-2-Mini-LookAtMyQuant-12.8GB
```

They run on one Mac only, since there is no `shard()` to split. The checkpoint's
`manifest.json`, not its name, decides the runtime.

## When it stops answering

One request at a time. A client that disconnects mid-stream can leave a rank in
a collective forever: the port answers, `/health` says 200, requests never
return. `mlxshard ps --check` detects it; `mlxshard serve` restarts.

## How it serves

The engine is upstream `mlx_lm.server`, which sends each request to every rank
over the model's own collective, so ranks cannot drift. One model is resident
at a time; loading a second needs both sets of weights in memory, which fails
inside Metal, so `use` restarts the server instead.

## Development

```sh
task check        # lint, then the unit suite
task test:unit -- -k SomeClass
```

`AGENTS.md` covers the repo layout, the measured serving facts, and the rules
for adding tasks.
