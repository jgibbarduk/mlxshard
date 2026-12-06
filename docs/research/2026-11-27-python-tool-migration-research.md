# Packaging, architecture, naming, and image generation — research

Date: 2026-11-27. HEAD `3dbb61b`. Six parallel research agents; every claim cited or marked `[INFERENCE]`.

Question: turn `./mlx` (24-line shell launcher) + 7 Taskfiles into an installable `uv`-managed
Python tool, add text-to-image, and clean the repo up.

---

## 0. The findings that decide the design

Four facts, each independently verified, that constrain everything downstream.

### 0.1 A `uv tool install` venv cannot import MLX — `[VERIFIED]`

Today the CLI **runs on** `venv312` (mlx-lm 0.32.2), so it imports MLX in-process:

| site | current code | what breaks under an isolated tool env |
|---|---|---|
| `pair.py:112-120` | `import mlx.core as mx` → `max_recommended_working_set_size`, swallow exception → `0` | Metal ceiling becomes `0`; the memory gate (`models.py:370,471,533`) then rejects **every** model as "does not fit" |
| `config.py:269-290` | `from mlx_lm.utils import MODEL_REMAPPING` + `importlib.import_module(f"mlx_lm.models.{name}")`, returns `None` on ImportError | sharding support mis-detected |
| `config.py:68` | `REPO_ROOT = Path(__file__).resolve().parents[1]` | resolves into `site-packages`; the `.venv-lamq` default points at nothing |

Verified directly: `/opt/homebrew/bin/python3 -c "import mlx_lm"` → `ModuleNotFoundError`;
`venv312/bin/python -c "import mlx_lm"` → `0.32.2`.

Both failures are **silent**. That makes them the highest-risk item in the migration: a tool that
installs cleanly and then refuses every model would look like a model problem, not a packaging one.

### 0.2 Every third-party import is already function-local — `[VERIFIED]`

AST scan of module-level imports across all 16 files in `mlxcluster/`:

```
NONE — every third-party import is inside a function
```

Third-party set: `huggingface_hub`, `mlx`, `mlx_lm`. So the tool's own dependency is
`huggingface_hub` alone, and the lazy-import discipline that makes an isolated install viable is
**already in place**. Nothing needs restructuring for this.

### 0.3 Image generation cannot coexist with the served LLM — `[VERIFIED, arithmetic]`

The resident LLM budget is 17.76 GiB Metal working set on a 24 GB machine (`pair.py`, `README.md:1-83`).
Qwen-Image-2.1-Turbo as the model card prescribes:

| path | DiT | text encoder | VAE | total |
|---|---|---|---|---|
| official bf16 | 14.2 GB | 17.5 GB | 0.7 GB | 32.4 GB — impossible |
| `-q 8` on load | ~7.6 GB | **17.5 GB bf16** | 0.7 GB | ~25.8 GB — impossible |
| `-q 4` on load | ~4 GB | **17.5 GB bf16** | 0.7 GB | ~22.2 GB — over budget |
| **`mflux-community` q4 pack** | 4-bit | **4-bit** | 4-bit | **9.28 GB — fits** |

The card's own MLX recipe (`snapshot_download(... allow_patterns=[... "text_encoder/**" ...])`)
pulls the encoder at **bf16, 17.53 GB**, and quantizes only the transformer. It lands at ~22 GB of
weights on a 24 GB machine. **Following the card verbatim fails on this hardware.**

Verified the working alternative exists and is ungated:

```
mflux-community/qwen-image-2-1-turbo-mflux-q4   21 files, total 9.28 GB, gated=false
  text_encoder/0.safetensors  1.99 GB
  text_encoder/1.safetensors  2.00 GB
  text_encoder/2.safetensors  0.79 GB   → encoder ≈ 4.8 GB (4-bit, not 17.5)
  transformer/0.safetensors   1.98 GB
  transformer/1.safetensors   1.89 GB
  vae/0.safetensors           0.63 GB
```

mflux refuses to quantize the encoder on load — `qwen21_weight_definition.py` sets
`skip_quantization=True # Quantization causes significant semantic degradation` — but *honours a
checkpoint that already stores one*. That distinction is the entire 24 GB question.

### 0.4 mflux does not shard — image gen is a single-machine capability — `[VERIFIED]`

No `mx.distributed`, no JACCL, no layer sharding anywhere in mflux. Image generation would be the
**first feature in this repo that does not use the Thunderbolt link**. The only runtime that can
split diffusion across two Macs is `stable-diffusion.cpp --rpc-servers`, and its own docs call RPC
"proof-of-concept… fragile and insecure". Named tradeoff, not a blocker.

---

## 1. Argument parsing

Handlers today are `cmd_x(args: argparse.Namespace) -> int`, and tests construct a fake namespace
(`test_learned_behaviour.py:528`) and call the handler directly. That is the contract any swap
touches: 14-16 signatures.

| library | types from annotations | subcommand nesting | completion | deps | test story |
|---|---|---|---|---|---|
| argparse | no | verbose | no | stdlib | handlers callable directly (today) |
| click | no | decorators | yes | standalone | `CliRunner`; decorators wrap the fn |
| typer | yes | decorators | yes | **pulls click** | `CliRunner` |
| cyclopts | yes | `@app.command` | yes | **zero deps** | direct function calls |

Sources: https://typer.tiangolo.com/ , https://cyclopts.readthedocs.io/ , https://click.palletsprojects.com/en/stable/testing/ ,
https://docs.python.org/3/library/argparse.html

**Decision: swap the parser** (owner). The codebase is fully type-hinted and already carries
`from __future__ import annotations`, so a typing-derived parser removes 90 lines of
`add_parser`/`add_argument` boilerplate. `cyclopts` is the fit — zero dependencies keeps the
`uv tool install` graph at `huggingface_hub` + the parser, and completion comes free.
Counter-argument: rewriting 16 signatures is the bulk of the churn, and the current suite tests
handlers by namespace rather than through the CLI, so tests must follow the rewrite.

## 2. Packaging

`uv tool install` over `uvx`/`pipx`: https://docs.astral.sh/uv/guides/tools/ —
"Installing the tool is useful if you need the tool to be available to other programs".
`uv run` is project-bound and wrong here (https://docs.astral.sh/uv/concepts/tools/).

Entry point: `[project.scripts]` requires a zero-arg-callable returning an exit code —
"The function may return an integer to be used as a process exit code"
(https://packaging.python.org/en/latest/specifications/entry-points/). `main(argv=None) -> int`
(`cli.py:794`) **already conforms**; no signature change.

`src/` layout: uv's own guidance is "uv prefers to define a build system and place source files in a
dedicated `src/<project_name>/`" (https://docs.astral.sh/uv/concepts/projects/init/). The flat
alternative needs `[tool.uv.build-backend] module-root = ""` — two lines, so the move is a
convenience, not a requirement.

**`uv tool install` ignores `uv.lock`** (https://github.com/astral-sh/uv/issues/15361) — pin exact
versions in `pyproject.toml` for anything that matters, because install-day re-resolution is
otherwise unconstrained.

`.python-version` and `requires-python` are both **ignored** by `uv tool install` —
"will ignore non-global Python version requests like `.python-version` files and the
`requires-python` value" (https://docs.astral.sh/uv/concepts/tools/). Bind the interpreter with
`--python` on the install command instead.

### The interpreter pattern

There is no official uv guidance for "a tool that shells out to another environment"; the two
prohibitions are that tool envs are isolated and must never be mutated
(https://docs.astral.sh/uv/concepts/tools/). The clean shape is already half-built here:

1. `target_python` resolved once: `$MLX_PYTHON` (the pre-rename spelling) → persisted config → `~/shardly-cluster/backends/.../venv312/bin/python`.
2. Cross a **process boundary** for anything MLX, using the idiom already used for the peer
   (`models.py:415-432`).
3. `doctor` verifies the interpreter can `import mlx_lm`, and the launch path refuses with the
   actionable message the old launcher printed.
4. Serve launches need **no change** — `pair.py:238` and `packed.py:79` are already subprocess calls.

## 3. Architecture

Current dependency graph is a clean DAG (`[VERIFIED]` by import census):

```
config.py (11 importers)  →  shell.py (only subprocess/ssh module)  →  api/shell/registry/packed
  →  pair.py + models.py (orchestration)  →  cli.py (820 lines, sole consumer)
```

Three real defects in it:

- **`cli.py` holds adapter code.** `_served_model_name`/`_registered_name_for` do urllib+JSON
  (`cli.py:246-284`); `_server_argv`/`pgrep_count` do subprocess (`cli.py:429-449`) — in a package
  whose `shell.py` documents itself as "the only module that touches the machines".
- **A second competing CLI.** `sync.py:191-225` has its own independent `argparse main()`.
- **Module-level config frozen at import.** `config.py:31-32` reads `os.environ` for `API_PORT`/`RING_PORT`
  before flags can exist.

Target layering (functional core / imperative shell):
`cli/parse.py` (pure) → `cli/commands/*` (thin: validate, call service, render) → `services/`
(no printing, no exit codes) → `domain/` (pure) → `adapters/` (shell, api, registry).
Exit codes: one taxonomy, mapped at the top-level handler; `EXIT_USAGE` is currently **defined and
never referenced** (`cli.py:37`) — dead.

I/O discipline worth preserving: `shell.log()` writes progress to **stderr** with flush (`shell.py:20-22`)
— correct, and it is what keeps stdout parseable.

Behaviour that must survive any refactor: `remote_detached()` deliberately does **not** `setsid`
(`shell.py:63-89`) — it holds the ssh child alive to keep rank 1 attributed to a real session
(a hard-won NECP finding). `spawn()` does use `start_new_session=True` (`shell.py:50-59`).

## 4. Naming

Registry status verified directly (`pypi.org/pypi/<n>/json`, `api.github.com/search/repositories`,
`formulae.brew.sh/api/formula/<n>.json`):

| candidate | PyPI | GitHub | Homebrew | note |
|---|---|---|---|---|
| `mlx` | **200** | 7110 | **200** | Apple's package **and** Apple's formula (`mlx.launch`, `mlx.distributed_config`) |
| `mlx-cluster` | **200** | 11 | 404 | unrelated MLX graph library, uploaded 2026-11-26 |
| `mlxcluster` | 404 | 0 | 404 | visually identical to the taken hyphenated name |
| **`mlxshard`** (the name chosen then; now `shardly`) | **404** | **0** | **404** | clean on all three; matches repo vocabulary |
| **`mlxpair`** | **404** | **0** | **404** | clean on all three; says "two" |
| `mlxc` | 404 | 70 | 404 | unpronounceable |
| `twomac` | 404 | 16 | 404 | no MLX signal |

The placeholder command `mlx` must change regardless: a user who runs `which mlx` after installing
Apple's formula gets nothing (`ml-explore/mlx` issue #2332), so shipping our own `mlx` binary
collides with a real expectation.

CLI-name guidance says **short but not too short**, and reserve the shortest names for ubiquitous
utilities: "The more niche your command, the longer its name should be" (smallstep); "Don't make it
too short: the very shortest commands are best reserved for the common utilities used all the time,
such as `cd`, `ls`, `ps`" (clig.dev). This tool is typed ~10×/session, not 100×.

PEP 423: "Don't plug into a namespace you don't own" — PyPI reports `mlx`'s owning org as `apple`,
which is the argument against any Apple-sounding compound. Apple's own vocabulary is
*launch · distributed_config · ring · jaccl · mesh · Harbor* — never *shard*.

## 5. Image generation contract

OpenAI `/v1/images/generations` useful subset: `prompt`, `model`, `size`, `n`,
`response_format`; response `data[].b64_json|url`
(https://developers.openai.com/api/reference/resources/images/methods/generate). `quality`/`style`
are deprecated legacy knobs that map onto nothing in an 8-step CFG-1.0 turbo model.

Who consumes it: chat UIs (Open WebUI, SillyTavern), **not** coding agents — omp has no image path;
Cursor's is internal-only; aider has none; agents overwhelmingly shell out to a CLI and read the
file. mfluxible ships both and says so explicitly.

Turbo parameters are not negotiable and mflux enforces them: 8 steps, `guidance=1.0` (anything else
is a hard error), Euler with sigma `1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534,
0.414568` (`qwen21_scheduler.py`).

Measured on a 24 GB M4, 4-bit: **4.71 GiB peak at 512², 8.45 GiB at 1024²**; ~52 s and ~220 s
respectively. A 24 GB M4 Pro should be roughly half that `[INFERENCE]` (≈2× memory bandwidth).

`--low-ram` is not CPU offload — it caps the MLX cache at 1 GB, tiles the VAE, and **deletes the
text encoder after prompt encoding on single-seed runs**, which means one prompt per process.

## 6. Repo cleanup inventory

See `2026-11-27-cleanup-inventory.md` (agent report) for the full table. Summary:
`archive/localai-abandoned/` (10 tracked files), 7 Taskfiles / 59 tasks of which ~26 only wrap
`./mlx`, empty `configuration/`, LocalAI-era `data/`+`cache/` (8.3 MB, gitignored), `cluster.sh`,
`.coverage`, `.pytest_cache`.

---

## Open decisions deferred to the owner

1. **Name** — `mlxshard` then; since renamed to `shardly`. `mlxpair` was the alternative.
2. **Image scope** — owner chose "full peer": appears in `list`, gets `pull`/`test`/`use` gates.
   Note this collides with finding 0.3/0.4: the gates assume sharding and a 17.76 GiB budget, so
   image entries need a different gate set and a "stop the LLM first" policy.
