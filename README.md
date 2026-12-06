# mlxshard: one MLX model on your Mac, or across two

![mlxshard: two Macs linked by a glowing cable](docs/assets/hero.jpg)

<img src="docs/assets/logo-mark.png" width="72" height="72" align="left" hspace="12" alt="mlxshard logo">

**mlxshard** is a local model server with a small command surface, for coding
agents.

**[Documentation and install guide → shardly.dev](https://shardly.dev)**. The same
tool under its brand name: `shardly` and `mlxshard` are one binary. The site's source
is [devbytesuk/shardly-site](https://gitlab.com/devbytesuk/shardly-site).

![Topology: a coding agent talks HTTP to the supervisor on :8420, which starts
mlx_lm.server rank 0 on :8421; rank 1 on a peer Mac joins over the Thunderbolt ring
only when a model is too large for one Mac](docs/assets/topology.svg)

`mlxshard` downloads MLX weights, proves the model can actually serve an agent,
runs it behind an OpenAI-compatible endpoint, and points your editor at it. One
Mac is a complete install. A second Mac is optional, and only used when a model
is too large for one machine.

## Install

Requires macOS on Apple Silicon, Python 3.11 or newer, and [uv](https://docs.astral.sh/uv/).

One command sets up a Mac: it builds the serving venv, installs the node agent,
installs the boot-time supervisor, and finishes by running `doctor`.

The package is not on PyPI yet, so install from the repository:

```sh
uv tool install git+https://gitlab.com/devbytesuk/shardly   # puts shardly on PATH
shardly install                                             # venv, agent, autostart, doctor
```

`shardly` and `mlxshard` are the same binary. Installing from a checkout instead
(`uv tool install -e .`) makes edits take effect with no reinstall.

`mlxshard install --dry-run` prints the plan and writes nothing. Each step is
idempotent, so re-running it repairs a partial install rather than duplicating
one; the venv is skipped when its interpreter already answers.

The venv step is what the long form does by hand, and needs PyPI access:

```sh
uv venv --python 3.12 ~/mlxshard/.venv
uv pip install --python ~/mlxshard/.venv/bin/python -r runtime-requirements.lock
```

`mlxshard doctor` reports anything missing.

### Setting up the second Mac

Rank 1 has to run on the peer, so the peer needs this same code. It does not
need git, or a Python environment, or this repo — only `rsync` and `ssh`, both
shipped with macOS. Run this **on the peer**:

```sh
# on the peer, before anything is installed there
sudo mkdir -p ~/mlxshard   # or just run the next line if ~/mlxshard exists
rsync -a --exclude .venv --exclude .git --exclude __pycache__ \
  you@10.99.0.1:~/mlxshard/ ~/mlxshard/

cd ~/mlxshard && uv tool install -e . && mlxshard install
```

Or let the tool do the copy, once it is importable on the peer:

```sh
mlxshard peer --source you@10.99.0.1     # run ON the peer
```

Rank 1 itself is **not** installed as a service, and deliberately so: macOS
Local Network Privacy exempts launchd *daemons* (which run as root and have no
Metal GPU, so the model crashes with `GPU Timeout Error`) and ssh children, but
not launchd *agents*. The first Mac launches rank 1 inside an ssh session it
holds open, which is the only arrangement that has both the GPU and the network
on the peer. See `Shell.remote_detached` for the measurements.

## Quickstart

```sh
mlxshard pull mlx-community/Qwen3-Coder-30B-A3B-Instruct-3bit
mlxshard test Qwen3-Coder-30B-A3B-Instruct-3bit
mlxshard use  Qwen3-Coder-30B-A3B-Instruct-3bit
```

`pull` fetches the weights, `test` proves they serve, `use` runs the server and
points your agent at it. The supervisor holds the client port, starts the real
server on the first request, and unloads it after five idle minutes.

![A real session: list models, show a model's gates, one completion, doctor, install as a service](docs/assets/demo.gif)

Re-record it with `vhs docs/assets/demo.tape` — the tape is committed, so the
demo cannot drift from the commands it illustrates.

## Running it as a service

`use` starts a server that dies with your terminal. Two LaunchAgents make the
setup survive a logout or a reboot, and they are independent — install either,
both, or neither.

**The supervisor** owns the HTTP port and loads the model on demand, so a cold
machine comes up serving on the first request:

```sh
mlxshard autostart --action install     # start at login, unload after 5 idle min
mlxshard autostart --action install --idle 0   # never unload
mlxshard autostart --action status
mlxshard autostart --action remove
```

**The node agent** is optional, and only needed for reading a *peer's* state
over HTTP instead of one ssh round trip per question. Install it on each Mac:

```sh
mlxshard agent install      # writes the LaunchAgent, mints a token, loads it
mlxshard agent status
mlxshard agent token        # the token file, its mode, and who shares it
```

Installing mints `~/mlx-cluster/agent.token` (mode `0600`) — **one token per
Mac, not yet shared**. Cross-machine reads answer `401` until you mirror it to
the peer:

```sh
mlxshard sync --action token
```

That reads the peer's current token, writes this Mac's through the same atomic
0600 writer `install` uses, reloads the peer's agent, and verifies the new token
against the peer's `/health`. From then on **the pair shares one credential**, so
a compromise of either Mac reaches both control planes. Per-host tokens are
deferred; if that trade is not acceptable, use ssh reads (no agent) instead.

Logs, one file per process, all in `~/mlx-cluster/logs/`:

| file | what |
|---|---|
| `supervisor.log` | the supervisor's own stdout, however it was started |
| `supervised.log` | the model server it starts |
| `rank0.log` / `rank1.log` | each rank, when sharding |

## Getting out of trouble

`mlxshard doctor` is the first thing to run. It checks leaked servers, swap,
ports, the agent, and — the one that matters — **whether the pair can actually
generate a token**:

```
$ mlxshard doctor
servers: none leaked
memory: 72% of swap allocated
agent: loaded and answering — peer me@10.99.0.2
generate: one token in reply
```

A sharded pair whose rank 1 has died still answers `/health` at 200 and still
lists `/v1/models`. Only a completion tells you it is broken, which is why that
is a check and not a footnote. It exits `1` on any problem.

| symptom | fix |
|---|---|
| `generation thread died`, or completions hang | rank 1 froze or died; `mlxshard stop && mlxshard serve`. The supervisor does this itself when it owns the port. |
| `MLX_RING_SOURCE_IPS has 0 addresses` | the peer's address is unknown — its agent is not installed or its token differs: `mlxshard sync --action token` |
| `401` from a peer read | same cause; the one token is not mirrored yet |
| `no Thunderbolt address on the peer` | the link is down, or the peer's `en4` has no address on your subnet |
| `not answering on its API` | a leaked process holds the port: `mlxshard stop` |
| requests never return | `mlxshard ps --check` names it; `mlxshard serve` restarts |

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
| `install` | Set this Mac up end to end: serving venv, node agent, autostart, then `doctor`. Idempotent; `--dry-run` writes nothing. |
| `peer` | Run **on the second Mac** to copy this project there over the link. Only needs `rsync` and `ssh`. |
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
