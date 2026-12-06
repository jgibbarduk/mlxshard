"""Cluster configuration and paths.

Every path in this tool must be *identical on both Macs*, because
`mlx_lm.server` sends the request string — including the model path — to rank 1
and both ranks resolve it independently. Two different paths means two
different sets of weights, served with no error.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .proc import parse_result, with_sentinel
from .kinds import GATES_BY_KIND


#: Prefix for this tool's environment variables, and the one it replaced.
#:
#: The rename is total, but a shell rc, an `.envrc`, a launchd plist or the
#: PEER's own config may still spell the old prefix, so every read consults the
#: old name as a fallback. That is why reads go through `_env` rather than
#: `os.environ`: one place to deprecate, rather than 22 places to remember.
ENV_PREFIX = "SHARDLY_"
LEGACY_PREFIX = "MLX_"


def _env(suffix: str, default: str = "", *, source: list[str] | None = None) -> str:
    """`SHARDLY_<suffix>`, falling back to `MLX_<suffix>` from before the rename.

    The new name always wins when both are set: a user who renamed their `.envrc`
    must not be silently overridden by a stale variable exported earlier in the
    same shell.

    `source`, when given, receives the name that actually supplied the value, so
    a warning can name the variable the user really set. Blaming the new spelling
    for a bad value they set under the old one sends them to edit the wrong line.
    """
    name = ENV_PREFIX + suffix
    value = os.environ.get(name)
    if value is None:
        name = LEGACY_PREFIX + suffix
        value = os.environ.get(name)
    if source is not None:
        source.append(name)
    return default if value is None else value


def _int_env(name: str, default: int) -> int:
    """An integer from `name`, or `default` when it is unset or unusable.

    A mistyped preference must not make every command unusable: `config` is
    imported by everything, including the peer-side and agent paths, so raising
    here turned `SHARDLY_API_PORT=notanumber` into a `ValueError` traceback from
    whichever module imported first. The warning names the variable and the bad
    value, because the traceback used to name only `config.py`.

    Written to `sys.stderr` directly rather than through `shell.log`: `shell`
    imports this module, so importing it here at module level would be a cycle.
    """
    used: list[str] = []
    raw = _env(name, "", source=used).strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        print(
            f"shardly: ignoring {used[0]}={raw!r} (not an integer); using {default}",
            file=sys.stderr,
            flush=True,
        )
        return default


HOME = Path.home()
CLUSTER = Path(_env("CLUSTER") or HOME / "shardly-cluster")

#: Weights live here, at the same absolute path on both machines — that
#: identity is load-bearing, because `mlx_lm.server` sends the model path to
#: rank 1 and each rank resolves it locally. The directory may hold symlinks
#: into an external store on either machine; every reader resolves them.
MODELS = CLUSTER / "models"

#: `SHARDLY_REGISTRY` exists so the test suite cannot write to the real registry. It
#: did: two fixture entries (`m`, then `img`, both path-less and 0 B) ended up in
#: `~/shardly-cluster/registry.json`, where they are indistinguishable from a corrupt
#: registry. Only this path is redirectable -- weights stay where they are, because
#: tests legitimately read real model directories.
REGISTRY = Path(_env("REGISTRY") or CLUSTER / "registry.json")

#: Which model each kind's one-shot command should use when none is named.
#: Written by `use`, read by `image`/`say`/`video`. Preferences, not evidence, so
#: a damaged file is replaced rather than being fatal.
DEFAULTS = CLUSTER / "defaults.json"

#: Names deliberately deleted from this Mac, so `sync prune` can finish the job on
#: the peer. Written by `rm`; read and cleared by `sync prune`.
#:
#: A tombstone rather than an inference, because the peer cannot tell *why* it has
#: a directory this Mac lacks: pulled there directly, copied by hand, or mirrored
#: and since deleted here. Guessing "not here means deleted here" would make a
#: one-way mirror able to erase the only copy of a model, so `rm` records the
#: intent and nothing else is ever pruned.
REMOVED = CLUSTER / "removed.json"

#: Benchmark history: one row per measurement. A cache of observations,
#: never a source of truth -- deleting it loses history and nothing else.
BENCH_HISTORY = CLUSTER / "benchmarks.db"
HOSTFILE = CLUSTER / "hosts.json"

#: Where the long-lived children write their output. One definition, because
#: `pair`, `shell` and `supervisor` each used to spell their own `/tmp/...`
#: string: three constants for one concern, and `open(path, "wb")` on a fixed
#: `/tmp` name follows a pre-created symlink. Under the cluster directory they
#: are per-user, and `Taskfile.yml`'s `logs*` tasks read these same paths.
LOGS = CLUSTER / "logs"
RANK0_LOG = str(LOGS / "rank0.log")
#: Rank 1's stdout as seen from here: `remote_detached` holds the ssh child open
#: and redirects it into this local file. Nothing is written on the peer.
RANK1_LOG = str(LOGS / "rank1.log")
SUPERVISED_LOG = str(LOGS / "supervised.log")
#: The SUPERVISOR's own stdout, distinct from the children it manages.
#:
#: One definition because there were two plausible homes and they disagreed: the
#: launchd service wrote `~/Library/Logs/mlx-supervisor.log` while a manual
#: `shardly supervisor` run was pointed at this cluster directory by hand, so an
#: operator reading `~/shardly-cluster/logs/` (where rank0/rank1/supervised already
#: live) could not find the process that started them. A `Path` because
#: `launchd.Service.log` is one; `launchd.LOG` remains an alias so nothing that
#: imported it breaks.
SUPERVISOR_LOG = LOGS / "supervisor.log"
#: The interpreter that serves models -- NOT the interpreter running the tool.
#: It cannot live in the checkout: venvs are build artefacts, and this one is
#: 403 MB that git must never see. It also cannot be `venv312` any more, because
#: `~/mlx-cluster/backends` used to be a symlink into this repo, which made
#: "delete the venv from the checkout" silently mean "delete the live server".
#: A real directory outside the tree makes that impossible.
#: Rebuild with: uv venv --python 3.12 ~/shardly/.venv, then
#: uv pip install --python ~/shardly/.venv/bin/python -r runtime-requirements.lock
VENV_PY = HOME / "shardly" / ".venv" / "bin" / "python"

#: The second Mac, as an ssh target (`user@host` or a `~/.ssh/config` alias).
#:
#: Empty by default: one Mac is a complete install. Sharding is a choice, and a
#: tool that assumes a second machine fails on every single-Mac install with an
#: ssh error that names a host the user never configured. Set it when the peer
#: exists; `sync`, `pull`'s mirror step and shard launches then use it.
#:
#: No module-level constant holds it: `peer_config()` is the one reader and
#: `Cluster.peer` its one caller, so an env change and a `config.json` edit are
#: seen by a running process rather than frozen at import.

#: Where the peer keeps its copy of the cluster directory. Only consulted when a
#: peer is configured; the peer's own `SHARDLY_CLUSTER` is the authority for paths
#: the peer resolves itself.
PEER_ROOT = _env("PEER_ROOT", "~/shardly-cluster")


def peer_config() -> str:
    """The effective peer, re-read on every call: `SHARDLY_PEER`, then config.json.

    THE ONE source for "what is the peer". `Cluster.peer` calls this property
    on every access, so an edit to `CLUSTER_CONFIG` (or a changed `SHARDLY_PEER`)
    reaches a running daemon and a `/reload` without a process restart. Env
    wins over the file so an operator can override a daemon's config without
    editing it, and a test can pin either.

    A missing or damaged file is an empty peer, not an error: one Mac is a
    complete install, and a command that needs a peer fails loudly at the point
    it needs one.
    """
    from_env = _env("PEER", "").strip()
    if from_env:
        return from_env
    try:
        blob = json.loads(CLUSTER_CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    peer = blob.get("peer") if isinstance(blob, dict) else ""
    return peer.strip() if isinstance(peer, str) else ""


#: The node agent's port — the CONTROL plane read. Deliberately NOT 8420
#: (`API_PORT`, the data plane): the SUPERVISOR binds 8420 and serves clients
#: there, while the model it starts binds `api_port + 1` (8421, the private
#: upstream). Two owners of one port fail with `Address already in use`, which
#: reads as a broken pair rather than a config error. The two planes also have
#: deliberately different exposure (docs/plans/2026-11-29-node-agent-plan.md,
#: "The security model in one place"): the agent is the wide, token-authenticated
#: listener; the model server is confined to Thunderbolt + loopback.
#:
#: 8422, not 8421: the supervisor starts the model on `api_port + 1`, so the
#: model upstream RESERVES 8421. A collision there made the second service to
#: start die with `Address already in use`, surfacing as cli.py's 420 s "pair did
#: not generate" — the three ports must stay distinct:
#: 8420 clients/api, 8421 model upstream, 8422 agent.
AGENT_PORT = _int_env("AGENT_PORT", 8422)

#: Bearer token the agent's clients present. The agent refuses to start without
#: it; it is the one convention for local service auth.
AGENT_TOKEN_FILE = Path(_env("AGENT_TOKEN") or CLUSTER / "agent.token")

#: launchd label for the per-node agent. Distinct from the supervisor's so both
#: services can be installed at once.
#:
#: Reverse-DNS in a domain the project actually controls (`shardly.dev`), so no
#: third party's namespace is claimed and nothing ties the service to one
#: person's private domain.
AGENT_LABEL = _env("AGENT_LABEL", "dev.shardly.agent")

#: Optional explicit target for the peer's agent: `host[:port]`, NOT a URL, e.g.
#: `SHARDLY_AGENT_URL=10.99.0.2:8422`. `SHARDLY_PEER` is an ssh target, and an ssh alias
#: will not resolve for a plain HTTP client; when the peer's name is not a
#: literal IP this names it. An `http://…` spelling breaks `HTTPConnection`
#: (Errno 8) and a non-literal name is 403'd by the Host allowlist, so
#: `agentclient._parse_target` refuses both with a diagnosis rather than letting
#: them become a silent empty peer. See plan row 6h.
AGENT_URL = _env("AGENT_URL", "").strip()


def peer_agent_host(peer: str = "") -> str:
    """The address this Mac dials to reach the PEER's agent: the ONE spelling.

    `SHARDLY_AGENT_URL` wins when set (the ssh alias that is not a literal IP, and
    so cannot be dialled); otherwise the peer's ssh target minus its `user@`.
    Three call sites previously wrote `peer.rsplit("@", 1)[-1]` by hand, and only
    one of them consulted `AGENT_URL` — so the alias a pair with a non-literal
    peer name depends on was honoured on the token path and quietly ignored on
    the read path, which is the failure the variable exists to prevent.

    Derived rather than copied for the same reason as `SRC_ROOT`: each copy is
    separately plausible, and they drift the day one gains a rule.
    """
    return AGENT_URL or (peer or peer_config()).rsplit("@", 1)[-1].strip()


#: The one cluster config file, read by `peer_config()`. A daemon reads this
#: rather than trusting the shell environment, because launchd does not run direnv.
CLUSTER_CONFIG = CLUSTER / "config.json"


def set_peer(peer: str) -> None:
    """Record `peer` in `CLUSTER_CONFIG`, preserving any other keys.

    The WRITER beside `peer_config()`'s reader: one module owns this file, so
    there is exactly one precedence rule and one spelling of the key. Merged
    through `store.update_json` (locked read-modify-write, atomic publish) rather
    than rewritten, because the file is the future home of other settings and a
    wholesale rewrite would drop them.

    0600, not `update_json`'s 0644 default: the value names a host on this
    network, the same reason the token is 0600.

    `set_peer("")` is a REMOVAL of the key, not an empty string: `peer_config()`
    treats a missing key and an empty one alike, and dropping the key leaves no
    stale host for a future reader to trip over.

    A file that EXISTS but does not parse is REFUSED, not overwritten. This is
    the first writer that persists cluster state here; `read_json` is
    deliberately forgiving (missing and damaged both yield the default), which
    for a reader is right and for a writer would silently discard recoverable
    keys. The sentinel default makes the two distinguishable INSIDE
    `update_json`'s lock, reusing its one parser rather than adding a second.
    """
    from .store import update_json

    def merge(blob: object) -> dict:
        if blob is _UNREADABLE and CLUSTER_CONFIG.exists():
            raise ValueError(
                f"{CLUSTER_CONFIG} exists but is not valid JSON; refusing to "
                f"overwrite it — repair or remove the file first"
            )
        current = blob if isinstance(blob, dict) else {}
        if peer.strip():
            current["peer"] = peer.strip()
        else:
            current.pop("peer", None)
        return current

    update_json(CLUSTER_CONFIG, merge, default=_UNREADABLE, mode=0o600)


#: Distinct from `None` and from any JSON value, so `set_peer` can tell "no file"
#: from "a file `read_json` could not parse" (both otherwise return the default).
_UNREADABLE = object()


API_PORT = _int_env("API_PORT", 8420)

#: Address an UNSERVED, direct server binds. Loopback by default: the API has no
#: authentication (`auth: none` in omp's provider), so binding 0.0.0.0 publishes
#: an unauthenticated endpoint to the whole LAN — every machine on it can spend
#: this pair's GPU and read its models.
#:
#: `SHARDLY_API_HOST` is honoured by a non-supervised launch (`shardly use MODEL`,
#: `shardly serve`), where opening the LAN is the user's explicit act:
#:   SHARDLY_API_HOST=0.0.0.0 shardly use MODEL
#: and then clients reach it at http://<this-mac-on-the-LAN>:8420/v1.
#:
#: It is NOT honoured by the SUPERVISOR, which autostart installs by default:
#: `supervisor._supervised_argv` pins the supervised upstream's `--host` to
#: 127.0.0.1, because the supervisor forwards only to loopback. Exporting this
#: variable for the old LAN setup therefore cannot publish the unauthenticated
#: model behind the supervisor.
API_HOST = _env("API_HOST", "127.0.0.1").strip() or "127.0.0.1"
RING_PORT = _int_env("RING_PORT", 5555)

#: The only model id `mlx_lm.server` maps to `--model`. Any other value is
#: treated as a literal path and triggers a reload that first destroys the
#: resident model, so clients must always send this exact string.
DEFAULT_MODEL_ID = "default_model"

#: Window below which an agent client probably needs a trimmed prompt.
#:
#: Advisory, not a gate: how much the agent needs is a property of ITS config,
#: not of the model. Measured on this machine with omp — the client this tool
#: points at — the first request is:
#:
#:   ~31,565 tokens  default config (12 MCP servers)
#:   ~18,105 tokens  after `disabledServers` trimmed MCP to 4
#:      ~138 tokens  `--no-tools`
#:
#: So a 20,679-token window both fails and works depending only on the client's
#: settings, which this tool cannot see. Below this floor `use` warns and
#: `list` marks the row; neither refuses, because refusing blocked a working
#: setup. Over the window the failure is ungraceful — `mlx_lm.server` kills its
#: generation thread and answers 404 "generation thread died" until restarted.
AGENT_PROMPT_FLOOR_TOKENS = 32_000

#: omp's provider config, rewritten by `mlx use`.
OMP_MODELS = Path(_env("OMP_MODELS", HOME / ".omp" / "agent" / "models.yml"))
PROVIDER = "mlx-shard"

#: Pattern matching any process serving a model, whichever module launched it.
#:
#: It must cover BOTH `-m mlx_lm.server` (the old direct launch) and
#: `-m shardly.server_shim` (the current one). Matching only the former made
#: `stop` silently leave the real server running, so a restart bound a second one
#: and a stale unpatched server kept answering requests.
#:
#: `lamq serve` / `runtime_mlx serve` is the packed-model runtime (LookAtMyQuant).
#: It is a third launch path with the same failure mode: missing from this
#: pattern, a packed server survives `mlx stop` and the next start binds a second
#: one. Both spellings are needed — the console script's argv starts with the
#: `lamq` path, the module form with `-m runtime_mlx` — and the ` serve` suffix
#: keeps a one-shot `lamq generate` from being killed mid-run.
SERVER_PATTERN = "mlx_lm.server|shardly.server_shim|runtime_mlx serve|bin/lamq serve"

#: Interpreter of the packed-model runtime. Packed LookAtMyQuant models are not
#: safetensors and `mlx_lm` cannot load them at all, so they run in their own
#: venv. The venv lives IN THIS REPO (`.venv-lamq`, built by `task packed:setup`)
#: rather than on external storage: such paths have already gone stale once, and
#: a runtime that vanishes with an unmounted volume fails in a way that reads
#: like a broken model.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: The import root: what goes on `PYTHONPATH` so `import shardly` resolves.
#:
#: The ONE spelling of "where is the code". `parents[N]` was previously written
#: out at three call sites, one of them misnamed `repo_root` while holding a
#: src-root value; a fourth spelling is how the launch path and the installed
#: plist drift apart without any test noticing, because each copy is separately
#: plausible. Derived from `REPO_ROOT` so the two can never disagree.
SRC_ROOT = REPO_ROOT / "src"

LAMQ_PY = Path(_env("LAMQ_PY", str(REPO_ROOT / ".venv-lamq" / "bin" / "python")))

#: Context window a packed model is served with. `lamq serve` defaults to the
#: same number, but it is passed explicitly so omp's fallback (used when a model's
#: config.json declares no window) agrees with what the server actually enforces.
#:
#: Forced positive. `packed.context_window()` is this value and nothing else, and
#: `omp._hard_ceiling` reads 0 as "unknown, clamp nothing" — so a stray `0` here
#: did not disable the limit, it removed the clamp entirely and let `--context`
#: write any window at all to a server that enforces this one (C21).
LAMQ_CONTEXT = _int_env("LAMQ_CONTEXT", 32768) or 32768

#: `manifest.json` format prefix identifying a packed runtime model. Presence of
#: the file, not the model name, is what selects the runtime.
PACKED_FORMAT_PREFIX = "inkling2-packed"

#: Chat-template arguments per model type, passed as `--chat-template-args`.
#:
#: GLM's template emits ` thinking` whenever `enable_thinking` is undefined, and a
#: reasoning model will spend the entire token budget inside it -- 2000 tokens
#: produced zero words of answer. Naming the flag explicitly is what makes a
#: comparison against a non-reasoning model meaningful.
#:
#: `qwen3_5` is the same failure with a second cause: these packs ship an EMPTY
#: `chat_template` in `tokenizer_config.json` while the real 9004-character template
#: (which does read `enable_thinking`) lives in `tokenizer.json`. Whatever loads it
#: ends up without the switch, so the model reasons until the budget ends and
#: returns `content: null` -- measured: 2000 tokens gave 0 chars, 4000 gave 0 chars.
#: The `test` gates passed anyway because they read `reasoning`, not `content`.
TEMPLATE_ARGS = {
    "glm4_moe_lite": '{"enable_thinking": false}',
    "qwen3_5": '{"enable_thinking": false}',
    "qwen3_5_text": '{"enable_thinking": false}',
    # Ornith declares `qwen3_5_moe`, not `qwen3_5_moe_text`; its resolved template
    # (7536 chars) reads enable_thinking, so it needs the flag under the name the
    # config actually uses. Measured per pack rather than guessed from a family.
    "qwen3_5_moe": '{"enable_thinking": false}',
    "qwen3_5_moe_text": '{"enable_thinking": false}',
}

REMOTE_PATH = "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"

#: Reuse MLX's own allowlist (`mlx_lm/utils.py:_download`). It already excludes
#: the .bin/.pth/.msgpack/.h5/.ot originals that MLX cannot load, so a pull
#: fetches safetensors and config only.
#:
#: `*.safetensors` (not `model*.safetensors`) because the other three runtimes
#: keep their weights beside their components: an mflux pack is
#: `transformer/0.safetensors`, `text_encoder/0..2.safetensors`, `vae/0.safetensors`,
#: and the narrow pattern matched **0.01 of 9.28 GB** of it. `fnmatch` treats `/`
#: as an ordinary character, so one pattern covers the nested layouts as well as
#: the flat one.
SHARDLY_ALLOW_PATTERNS = [
    "*.json",
    "*.safetensors",
    # Packed LookAtMyQuant checkpoints carry their weights as per-layer `.npz`
    # members, and their routers/norms in `steering.safetensors` — which the
    # safetensors pattern above now covers, but the `.npz` members are the bulk.
    "*.npz",
    # A Libra-TTS pack keeps its English/Chinese frontends in `frontend/*.tsv`
    # and `frontend/*.txt`; without the `.tsv` the pack loads and then fails on
    # the first sentence, because the lexicon it reads is missing.
    "*.tsv",
    # ONNX graphs, for the CPU backend of the voice runtime.
    "*.onnx",
    "*.py",
    "tokenizer.model",
    "*.tiktoken",
    "tiktoken.model",
    "*.txt",
    "*.jsonl",
    "*.jinja",
]

#: Per-gate results recorded in the registry, **per kind**. A text model is usable
#: only when all five of its gates pass, because each covers a failure this
#: cluster has actually produced: two ranks holding different weights, a model
#: that loads but cannot generate, a template that cannot express tool calls, a
#: prompt that OOMs the 16 GiB peer, and weights that leaves no room for KV cache.
#:
#: The table itself lives in `kinds.py` so `registry`, `cli` and the runtime
#: modules can share one definition; `GATES` stays as the LLM tuple because
#: dozens of call sites and tests mean "the text gates" when they say GATES.
GATES = GATES_BY_KIND["llm"]

#: Where one-shot runtimes write their files. `~/Pictures/shardly/` for images
#: and video (a user's photo library), `~/Music/shardly/` for speech.
PICTURES = HOME / "Pictures" / "shardly"
SPEECH = HOME / "Music" / "shardly"
VIDEOS = HOME / "Movies" / "shardly"


def model_dir(name: str) -> Path:
    """Weights directory for a model name.

    The name is a registry key, and the registry is a plain JSON file a user (or
    a hand-placed symlink's basename) can put anything into. `Path("/base") /
    "/etc"` discards the base entirely and `..` walks out, so `rm` would delete
    and `pull` would write outside the models directory. `'.'` (or any name such
    as `models/..` that resolves back to the root) is refused too: it names the
    models directory itself, so `rm` would delete every model at once. All of it
    is refused here, at the one place the join happens, so every caller inherits
    the guard.

    An empty name is deliberately the models root: `sync` lists and measures the
    models directory itself through this function.
    """
    if name:
        candidate = Path(name)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError(f"model name escapes the models directory: {name!r}")
        try:
            resolves_to_root = (MODELS / name).resolve() == MODELS.resolve()
        except RuntimeError:
            # A symlink loop has no resolved path at all; it is not the root, so
            # the root guard does not apply. Callers that walk the directory
            # meet the same failure and report it.
            resolves_to_root = False
        if resolves_to_root:
            raise ValueError(f"model name resolves to the models directory itself: {name!r}")
    return MODELS / name


def is_deletable(target: Path) -> bool:
    """False for the models root itself, and for anything that resolves to it.

    `model_dir` refuses a *name* that names the root, but a delete can arrive
    with a path that never went through the join: `entry.path` is a string from
    `registry.json`, and `prune_peer` is handed names from `removed.json` and
    from the `sync prune` argument. One predicate, asked by every delete site,
    gives "never delete the root" one definition.

    Identity is established with `os.path.realpath(..., strict=True)`, never with
    `Path.resolve()`: on a symlink loop `resolve()` raises `RuntimeError` on 3.12
    but silently returns the loop path on 3.14, and `requires-python` is >=3.11.
    `realpath(strict=True)` raises `OSError(errno 62)` on both, so any `OSError`
    here means "identity unknown" and is refused.

    The comparison itself is inode-based, not resolve-equality. APFS is
    case-insensitive and `Path.resolve()` does not canonicalise case, so a
    recorded `.../Models` has the root's `st_dev`/`st_ino` while `resolve() ==`
    is **False** (measured: dev 16777232 / ino 97342143, equality False). A
    delete of that spelling would rmtree the root. `os.stat` follows symlinks,
    so a link to the root is caught by the same comparison.

    The `FileNotFoundError` fallback compares NON-strict realpath, and that
    asymmetry is deliberate -- do not "simplify" it to strict equality only.
    Measured: `models/absent/..` has no tail, so strict raises, but non-strict
    realpath collapses the `..` to `models` and the branch correctly refuses it.
    A dangling symlink whose `..` escapes *before* the missing tail resolves
    outside the root and returns True -- that path does not dereference to
    anything, so `rmtree` on it is a no-op. The fallback never returns True for a
    spelling whose non-strict realpath IS the root.
    """
    try:
        os.path.realpath(target, strict=True)
    except FileNotFoundError:
        # Nothing at `target`; deleting nothing is harmless. Refuse only when
        # the spelling still names the root (`models/missing/..`), which non-strict
        # realpath collapses even though the tail does not exist.
        return os.path.realpath(target) != os.path.realpath(MODELS)
    except OSError:
        # ELOOP from a symlink loop (and EACCES, and every other failure): the
        # identity of what would be deleted is unknown, so fail closed.
        return False
    try:
        root_stat = os.stat(MODELS)
    except FileNotFoundError:
        # No models root exists, so nothing can be it. Any real target is safe to
        # delete; refusing here would make an external store undeletable on an
        # install that has no `models/` directory yet.
        return True
    except OSError:
        return False
    try:
        target_stat = os.stat(target)
    except OSError:
        return False
    return (target_stat.st_dev, target_stat.st_ino) != (root_stat.st_dev, root_stat.st_ino)


def weights_dir(target: object) -> Path:
    """A registry name or an already-absolute weights path, as a directory.

    Both spellings are legitimate: an entry's `path` need not be the derived
    directory (`pull --name`, or weights placed by hand), while a command argument
    is a name. Three modules had their own `Path(x); model_dir(x)` dance and each
    resolved the wrong half for one of the two cases.
    """
    path = target if isinstance(target, Path) else Path(str(target))
    return path if path.is_absolute() else model_dir(str(path))


def entry_path(entry: object) -> str:
    """Where one registry entry's weights actually live, as a string.

    `entry.path` is recorded when a model was pulled into an external store or
    symlinked in from one; the derived directory is the fallback for everything
    that was pulled normally. Four modules had their own copy of this line, which
    is how `show`, `use`, the gates and the supervisor could disagree about the
    directory a model is served from.
    """
    recorded = getattr(entry, "path", "") or ""
    return str(recorded) if recorded else str(model_dir(str(getattr(entry, "name", ""))))


def hostfile_ports(path: Path = HOSTFILE) -> list[int]:
    """Ring ports from the hostfile, for a pre-flight sanity check."""
    try:
        hosts = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    ports: list[int] = []
    for host in hosts:
        _, _, port = str(host).rpartition(":")
        if port.isdigit():
            ports.append(int(port))
    return ports


@dataclass(frozen=True)
class Cluster:
    """Where the two halves live. Injected so tests need no real machines."""

    #: An explicit peer for tests and one-off commands. Real callers leave it
    #: empty and read `peer`, which consults `peer_config()` — the ONE source
    #: for "what is the peer", re-read on every access so an edit to
    #: `CLUSTER_CONFIG` (or `SHARDLY_AGENT_URL`'s companion `SHARDLY_PEER`) reaches a
    #: running daemon. A frozen field bound at import would be a second source.
    peer_override: str = ""
    peer_root: str = PEER_ROOT
    venv_py: Path = VENV_PY
    hostfile: Path = HOSTFILE
    api_port: int = API_PORT
    ring_port: int = RING_PORT
    #: The Thunderbolt interface carrying the ring, e.g. en4.
    local_iface: str = "en4"
    remote_path: str = REMOTE_PATH

    @property
    def peer(self) -> str:
        """The effective peer: the override, else `SHARDLY_PEER`, else config.json."""
        return self.peer_override.strip() or peer_config()

    @property
    def peer_configured(self) -> bool:
        """Whether a second Mac is configured at all.

        The distinction matters everywhere: "no peer" is a valid single-Mac
        install, while "peer configured but unreachable" is a fault. Callers that
        cannot tell them apart report a missing cable on a machine with no cable
        slot, or worse, fail a command the user could have completed alone.
        """
        return bool(self.peer.strip())

    @property
    def api_base(self) -> str:
        return f"http://127.0.0.1:{self.api_port}"

    def peer_python(self) -> str:
        """The peer's interpreter, expressed as a $HOME-relative shell word."""
        return str(self.venv_py).replace(str(HOME), "$HOME", 1)


CLUSTER_DEFAULT = Cluster()


#: How the serving mode is chosen when the caller did not say.
#:
#: Measured on this pair (Qwen3-Coder-30B, 64 tokens out) — sharding loses on
#: short prompts because every token crosses Thunderbolt, and wins on prefill
#: because two Macs process the prompt together:
#:
#:     ctx      307   1177   3497   7267
#:     single  0.9s   1.8s   5.0s  10.2s
#:     shard   1.1s   1.7s   4.1s   7.8s
#:
#: So context length, not model size, is what should decide.
MODE_BY_DEFAULT = "context"

#: Prompt length above which sharding is worth its per-token cost, in tokens.
#:
#: Measured with prompt caching defeated (unique prefix per request, so prefill
#: always runs), 5 repeats each, stdev 0.1-1.3%:
#:
#:     ctx      197    488    950   1879   3503
#:     single  0.59s  1.03s  1.77s  3.41s  6.79s
#:     shard   0.77s  1.13s  1.70s  2.98s  5.45s
#:     ratio    0.77   0.91   1.04   1.14   1.25  (>1 means shard wins)
#:
#: Bracketing every pair of points puts the crossover at 690-760. 750 is that
#: value; the shard advantage is only 4% at the crossover and grows to 25% at
#: 3.5k, so the exact figure matters far less than not sharding short prompts.
MODE_MIN_CONTEXT_DEFAULT = 750


@dataclass(frozen=True)
class ModePolicy:
    """Which serving mode to choose, and on what evidence.

    `by` is "context" (the default: shard long prompts) or "fit" (the previous
    behaviour: shard only when the model is too big for one Mac). Configurable
    because the crossover moves with model, quantization and machine.
    """

    by: str = MODE_BY_DEFAULT
    min_context_tokens: int = MODE_MIN_CONTEXT_DEFAULT

    @classmethod
    def from_env(cls) -> ModePolicy:
        """Read the policy from the environment, ignoring unusable values."""
        by = _env("MODE_BY", "").strip().lower()
        if by not in ("context", "fit"):
            by = MODE_BY_DEFAULT
        raw = _env("MODE_MIN_CONTEXT", "").strip()
        try:
            threshold = int(raw)
        except ValueError:
            threshold = MODE_MIN_CONTEXT_DEFAULT
        if threshold <= 0:
            threshold = MODE_MIN_CONTEXT_DEFAULT
        return cls(by=by, min_context_tokens=threshold)


# --------------------------------------------------------------------------
# Reading a model's config
# --------------------------------------------------------------------------


def read_config(model_path: str) -> dict:
    """A model directory's `config.json`, or {} when it cannot be read.

    One reader for every caller: an unreadable or malformed config is a normal
    state (a partial download, a directory that is not a model), not an error
    the caller should have to distinguish from "this key is absent".
    """
    import json
    from pathlib import Path

    try:
        blob = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, ValueError):
        return {}
    return blob if isinstance(blob, dict) else {}


def model_type_in(config: dict) -> str:
    """The architecture type a config *payload* declares, or "".

    Multimodal wrappers nest the language model's type under `text_config`
    (Inkling, Qwen3.5, Gemma-4), so the top level is preferred and `text_config`
    is the fallback. This used to be copied into four call sites, each with a
    subtly different fallback.

    Split from `model_type_of` because `discover` reads a config over HTTP, not
    from a model directory, and the nesting rule must not be re-implemented for
    that second source.
    """
    top = config.get("model_type")
    if isinstance(top, str) and top:
        return top
    text = config.get("text_config")
    if isinstance(text, dict):
        nested = text.get("model_type")
        if isinstance(nested, str) and nested:
            return nested
    return ""


def model_type_of(model_path: str) -> str:
    """The architecture type a model directory declares, or "" when it declares none."""
    return model_type_in(read_config(model_path))


_PROBE_BODY = r"""
import contextlib, importlib, inspect, io, json, pkgutil, sys


def describe(module):
    # The three facts, for a module that imported cleanly.
    model = getattr(module, "Model", None)
    owner = ""
    if inspect.isclass(model):
        owner = next((cls.__module__ for cls in model.__mro__
                      if "shard" in cls.__dict__), "")
    has_pipeline = any(
        inspect.isclass(obj)
        and any("pipeline" in base.__dict__ for base in obj.__mro__)
        for obj in vars(module).values()
    )
    return {"found": True, "shard_owner": owner, "has_pipeline": has_pipeline}


def probe(model_type, remapping):
    # Facts for one type, or {"found": False} when its module will not import.
    #
    # stdout is captured during the import because mlx-lm modules print there --
    # `olmo` prints a pip hint and then calls `sys.exit(1)` when `hf_olmo` is
    # missing -- and catching BaseException is what keeps that SystemExit from
    # ending the whole dump.
    name = remapping.get(model_type, model_type)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            module = importlib.import_module("mlx_lm.models." + name)
    except BaseException as exc:
        return {"found": False, "module": name, "error": type(exc).__name__}
    return describe(module)


def main():
    target = sys.argv[1]
    try:
        from mlx_lm.utils import MODEL_REMAPPING
    except ImportError:
        MODEL_REMAPPING = {}
    if target == "*":
        import mlx_lm.models as package
        names = {m.name for m in pkgutil.iter_modules(package.__path__)}
        names |= set(MODEL_REMAPPING)
    else:
        names = {target}
    facts = {t: probe(t, MODEL_REMAPPING) for t in sorted(names)}
    print(RESULT_PREFIX + json.dumps(facts), flush=True)


main()
"""

#: The one place a `python -c` capability probe string is built.
_CAPABILITIES_PROBE = with_sentinel(_PROBE_BODY)

#: The probe's argv[1] meaning "every architecture". Any other value names one.
#: The whole table costs one subprocess (~1.2 s for all 136) where a per-model
#: call costs ~1.17 s each, which is what made `discover` unaffordable.
_BULK_TARGET = "*"


def capabilities(model_type: str, python: Path | None = None) -> dict:
    """What `model_type` can do, asked of the interpreter that will serve it.

    Returns `found` (bool), `shard_owner` (str, "" when the architecture
    implements no `shard()`) and `has_pipeline` (bool), plus `module`/`error`
    when the module would not import.

    This exists because a `uv tool` install has no mlx-lm: introspecting a module
    from the CLI process is impossible there, and both capability checks used to
    silently answer "no" — refusing sharding for every model. Running the
    introspection in the serving interpreter is the same idea as
    `peer_working_set`, which already asks the *peer* for its ceiling.

    An unreachable interpreter yields `{"found": False}` rather than raising, so
    callers keep one code path; `doctor` is where a missing interpreter is
    reported.
    """
    if not model_type:
        return {"found": False}
    return _run_probe(model_type, python).get(model_type, {"found": False})


def capability_table(python: Path | None = None) -> dict[str, dict]:
    """Every mlx-lm architecture's facts, from ONE child process.

    The bulk form of `capabilities`, for callers that classify many model types
    in one run (`discover`). Keyed by model type, including the remapped aliases
    (`mistral`) that mlx-lm serves through another module.

    An unreachable interpreter yields `{}`, the same "ask nothing, answer
    nothing" contract as the single-type form.
    """
    return _run_probe(_BULK_TARGET, python)


def _run_probe(target: str, python: Path | None) -> dict[str, dict]:
    """One capability subprocess, `target` being a model type or `_BULK_TARGET`.

    `python` defaults to the serving interpreter, never the CLI's own: the facts
    are about mlx-lm as *it* will import it, and the tool env has no mlx-lm at
    all. A probe that cannot run returns {} rather than raising, because every
    caller has a working fallback (`found: False`) and `doctor` is where a broken
    interpreter belongs.

    The payload is read with `proc.parse_result`, not `json.loads(stdout)`:
    a module that prints a pip hint on import puts that text ahead of the JSON.
    """
    python = python or VENV_PY
    if python is None or not Path(python).is_file():
        return {}
    try:
        out = subprocess.run(
            [str(python), "-c", _CAPABILITIES_PROBE, target],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    return parse_result(out.returncode, out.stdout) or {}
