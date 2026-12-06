# Plan: REST node agent replacing ssh for read-only peer state (rev 2)

Date: 2026-11-29. Research: `docs/research/2026-11-29-node-agent-rest-research.md`.
Reviews folded in: `ArchReview` (findings 1a–5f), `PyReview` (§1–§6).

## Owner decisions locked this session

| question | answer |
|---|---|
| Scope | REST agent per node, not shell sessions |
| Topology | Both Macs, one agent each |
| `ls` peer data | Keep it, routed through the agent |
| Write endpoints | `POST /reload` and `POST /shutdown` (restart + wedge escape hatch) |
| Bind | LAN + Thunderbolt reachable, bearer token |
| Agent down | Error, not a silent ssh fallback |
| ssh in the read path | **None.** No ssh for reads, not even temporarily |

## The flaw review caught, and the corrected shape

The first draft assumed the agent could serve its endpoints by calling the existing
probe functions (`pair.peer_state`, `sync.peer_models`, …). **It cannot.** Every one
is written as a *remote* command:

```python
# pair.peer_state — runs `pgrep|ps|tail`, then hands it to shell.remote
probe = f"p=$(pgrep -f {SERVER_PATTERN})..."
out = shell.remote(probe)          # ← Shell.remote prefixes `ssh {cluster.peer}`

> a daemon would add a port, auth, a plist and a version handshake to answer
> four questions — is it running, which model, what does it log, kill it.

That paragraph is why this plan needs more than "it is faster". What changed:

1. **It is seven questions now, not four.** The call-site map adds
   `peer_working_set`, `peer_models`, `peer_free_bytes`, `_peer_address` and
   `_peer_has_model`. Every one is a fresh ssh handshake per CLI invocation.
2. **The cost is measured, not assumed.** `ps` 1.52s, `ls` 2.23s, dominated by
   ssh. The original estimate ("four questions") was never timed.
3. **Half the original objection no longer holds.** "The peer is headless and
   does not have this package installed" was true; the agent is a stdlib-only
   module deployed by the same `sync` that already mirrors model directories,
   so it needs no `mlx-lm` and no packaging beyond copying `agent.py`.
   **Correction (MLXS-20):** that last clause is now false for one path. The
   agent module itself is still stdlib-only, but `sync --action token` sends a
   program to the peer that does `from shardly import config, launchd, store`
   — it resolves the peer's own `AGENT_TOKEN_FILE` and reuses the peer's own
   `token_state` and atomic writer rather than re-implementing either. So the
   peer needs the PACKAGE importable (the `.venv` install, or the repo's
   `src/` on `PYTHONPATH`), not just `agent.py`. That is already true of any
   pair running `shardly` on both Macs; a peer with only a copied `agent.py`
   would answer reads and fail the token sync with a clear ImportError.
4. **The remaining objection is honoured, not dodged.** The record's real point
   was that the *interface* was never the problem — supervision was. The agent
   therefore answers read-only questions and does **not** take over launching,
   killing or supervising rank 1. `peer_start`/`peer_kill`/`remote_detached`
   stay exactly as they are. It does relay `POST /start` and `POST /stop` to the
   supervisor's `/control`: the SUPERVISOR owns the model lifecycle (it starts
   and evicts the model on `api_port + 1`), and the agent only lends its wider,
   token-authenticated listener to reach it. So "the supervisor owns the model"
   and "the agent does not" are both true, and the relay is not the agent
   acquiring lifecycle ownership.

`pair.py`'s comment will be amended to point at this plan, so a reader six
months from now does not conclude the agent is an error.

### The tension, resolved
"LAN reachable" and "shutdown must not be" are both requirements. The server
binds `0.0.0.0` so LAN clients can READ; `POST /shutdown` refuses any caller
that is not on **loopback or the Thunderbolt subnet** (10.99.0.0/24). So a LAN
peer can read state but cannot stop the agent, while the paired Mac — which
reaches rank 0 over the Thunderbolt link — still can.

That is deliberately narrower than "local-only": stopping the agent from the
other Mac is a legitimate operation (restarting a wedged rank 0 from the peer
you are already ssh'd into), and requiring a local login for it would be a
worse experience than the rule it protects. Refusal is by peer address, which
is why the check must handle the loopback and IPv4-mapped-IPv6 forms — see the
python-pro review findings.

## Shape

One new module, `src/shardly/agent.py`. **Not** in `cli.py` — that file is
1,347 lines against a 500-line budget, so this change must not grow it. `cli.py`
gains only a command group and thin call sites.

```
GET  /health          → liveness + version + uptime
GET  /state           → the peer_state probe: running, pid, model, rank1 log tail
GET  /memory          → peer_working_set: Metal working set bytes
GET  /models          → sync.peer_models: name → bytes on disk
GET  /free            → sync.peer_free_bytes
GET  /addresses       → _peer_address asks this; all local IPv4s, client filters
GET  /has?name=X      → _peer_has_model
POST /reload          → re-read token + peer config without exiting
POST /shutdown        → loopback or Thunderbolt only; exits 0 so launchd leaves it stopped
```

Running that inside the peer's own agent means `Shell.remote` ssh's from the peer
*back* to rank 0 (if `SHARDLY_PEER` is set) or returns `NO_PEER_RC` and reports
`running=False` forever (if unset). Either way `/state` answers about the wrong
machine — the silent-wrong failure, which is worse than loud-wrong.

**Correction: split each probe into a pure local probe + a transport wrapper.**

| today | after |
|---|---|
| `pair.peer_state()` → builds command, ssh's, parses | `pair.local_state(shell)` → runs the command *locally*, parses → dict. `pair.peer_state()` keeps its signature, delegates via transport. |
| `sync.peer_models()` | `sync.local_models()` → dict |
| `sync.peer_free_bytes()` | `sync.local_free_bytes()` → int |
| `models.peer_working_set()` | `models.local_working_set_of(python)` |
| `pair._peer_address()` | `pair.local_addresses()` → all IPs, filtered client-side |

The agent imports only the `local_*` half. Nothing on the peer ever builds an ssh
command. This is the change that makes the endpoint table honest.

### Transport abstraction, not a raiser

`remote_or_agent` **raising** was wrong (ArchReview 5a, PyReview 6a): four probes
deliberately degrade instead of failing, and all are built around
`CompletedProcess` + `NO_PEER_RC`:

- `sync.peer_models` returns `{}` on failure — "syncing everything because ssh
  failed would move terabytes"
- `sync.peer_free_bytes` returns `0`
- `pair._peer_has_model` returns **`True`** on failure — "Refusing a launch on an
  unanswerable question would block starts that work"
- `models.peer_working_set` returns `0`

So: a `Transport` protocol with `probe(kind, **params) -> dict | None`, injected.
`None` means "could not ask". Existing callers keep their contracts untouched. The
*CLI* turns `None` into an error where the caller genuinely wants one (`ls`, `ps`);
the conservative gates keep degrading as they do today.

`remote_or_agent` must also **short-circuit on `not cluster.peer_configured`**
(ArchReview 5b) — a single-Mac install has no peer to install an agent on.

## Module layout (fixes the import cycle and the touched-files table)

```
agent.py         server only. imports local_* probes. NEVER imports shell.
agentclient.py   HTTP client only. imports nothing from pair/sync/models.
shell.py         Transport impl: agent first, ssh never (owner's choice).
```

`shell → agentclient` and `agent → probes`; neither cycle. `shell.remote` keeps
working for the mutations that stay on ssh.

| file | change |
|---|---|
| `agent.py` (new) | server + handlers over `local_*` probes |
| `agentclient.py` (new) | GET/POST client, explicit timeout, `(OSError, HTTPException)` |
| `pair.py` | extract `local_state`/`local_addresses`; amend the anti-daemon comment to cite this plan |
| `sync.py` | extract `local_models`/`local_free_bytes` |
| `models.py` | extract `local_working_set_of(python)` |
| `shell.py` | `Transport`: agent, else `None`; `local_running(pattern)` extracted from `peer_running` |
| `launchd.py` | parameterise `Service(label, plist, log, keep_alive)`; supervisor keeps `KeepAlive: false` |
| `store.py` | add `write_bytes_atomic(path, data, mode=0o600)` reusing `_locked` |
| `cli.py` | `agent` command group; `doctor` gains agent-health + stale-plist checks |
| `config.py` | `AGENT_PORT` (≠ `API_PORT`), `AGENT_TOKEN_FILE`, `AGENT_LABEL`, `AGENT_URL` |

## Python findings, each with its fix

| # | finding | fix |
|---|---|---|
| 1a | `timeout = None` → unbounded pre-auth thread growth on `0.0.0.0` | class attr `timeout = 10`; token check before any probe work |
| 1b | handler exception → bare FIN, **not** a `URLError` | wrap handlers; override `handle_error` to one line; client catches `(OSError, http.client.HTTPException)` |
| 1c | `send_error` emits HTML into a JSON API | `error_content_type = "application/json"` + JSON body |
| 1d | `HTTP/1.0` default, no keep-alive | keep `HTTP/1.0`; always send `Content-Length` |
| 1e | `Server: BaseHTTP Python/…` leak | `server_version = "shardly-agent/<v>"`, `sys_version = ""` |
| 1g | daemon threads not joined at exit | accept: "graceful" = response flushed, not work finished |
| 1h | `0.0.0.0` is IPv4-only; `::1` clients refused | client pins IPv4 literal; `ipaddress` handles the mapped form |
| 2 | `compare_digest(b"", b"")` is `True` | bytes both sides; **refuse to start** on missing/empty/`0o077`-permissive token; reject empty header before comparing |
| 3 | loopback check by string surgery | `ipaddress.ip_address(addr).is_loopback` — covers `::1`, `::ffff:127.0.0.1`, all of `127/8`; wrap `ValueError` |
| 3 | loopback alone is not authz | require the **bearer token on `/shutdown` too**; loopback is defence-in-depth |
| 3 | DNS rebinding can read `/models` | validate `Host` against an allowlist; reject any unexpected `Origin` |
| 4 | `shutdown()` from the `serve_forever` thread deadlocks | run `serve_forever` in a worker thread; main thread waits on an Event |
| 4 | `shutdown()` alone leaves the port bound | `finally: server.close()` |
| 5 | `write_text` → 0644 window | `store.write_bytes_atomic`, `os.open(..., 0o600)` + `fchmod` + `fsync` + `replace` + dir fsync |
| 5 | token generated at agent start → two agents, two tokens | generate at **`agent install`**, under `store._locked` |
| 5 | `rsync -a` would preserve a stale 0644 | `stat` on every read, refuse `st_mode & 0o077` |
| 6b | probes ssh out from the peer | the `local_*` split above — the load-bearing fix |
| 6c | `/address` needs the client's subnet | `GET /addresses` returns all; client filters (it already computes the prefix) |
| 6d | import cycle | `agentclient.py` imports nothing from `pair`/`sync`/`models` |
| 6e | `KeepAlive: true` undoes `/shutdown` in 10s | plist uses `KeepAlive: {SuccessfulExit: false}`; **`/shutdown` exits 0** so the stop sticks. `SuccessfulExit: false` restarts on a NON-ZERO exit and leaves a zero exit stopped (`launchd.plist(5)`: "restarted in the inverse condition"), so exiting non-zero on a deliberate stop is a 10 s relaunch, not an escape hatch. A crash stays 1 via the default unhandled-exception path; SIGINT/SIGTERM stay 1 (a signal is a crash, documented in `_sigint`). Exit 2 on a refused start also relaunches, deliberately: it self-heals once the token is fixed. |
| 6f | a stale supervisor plist from an earlier release is never removed | `agent install` does a one-time `bootout` + unlink; `doctor` flags any shardly/cluster agent whose interpreter or module no longer exists |
| 6h | `SHARDLY_PEER` is an ssh alias; `urllib` won't read ssh config | explicit peer address override — **`host[:port]`, not a URL** (`10.99.0.2:8421`; an `http://…` spelling breaks `HTTPConnection` with Errno 8). An ssh alias works only if it resolves **to a literal IP**: the Host allowlist admits literal IPs, `localhost` and loopback only, so a DNS name that resolves is still 403'd, and `probe` collapses that to `None` — a silent empty peer. The client must reject a non-literal peer with a diagnosable error rather than hiding it (group D's doctor rider depends on this). |
| 6i | `urlopen` has no default timeout | explicit `timeout=` on every call, slightly above the server-side probe budget |
| 6j | `/memory` re-inits Metal per request | cache for process lifetime, `?refresh=1` to bust |
| 6k | `AGENT_PORT` must not collide with 8420 | distinct constant, commented |
| 6l | `/health` version has no source | `importlib.metadata.version` with a source-checkout fallback; test pins `pyproject` agreement |

## Supervisor must not be the thing it supervises (owner, this session)

Today `Supervisor`'s docstring says it plainly: *"Owns the client-facing port;
starts and evicts the model on demand"* (`supervisor.py:87`). One process binds
the port clients talk to **and** owns model lifecycle. That means restarting or
controlling the model restarts the listener — so a model crash takes the control
plane with it, which is exactly backwards.

**Row 6e, corrected (group-B review, verified against `launchd.plist(5)`).** The
plist uses `KeepAlive: {SuccessfulExit: false}`, which restarts the job on a
**NON-ZERO** exit and leaves a **zero** exit stopped — "restarted in the inverse
condition". Therefore:

| exit | meaning | launchd |
|---|---|---|
| 0 | `/shutdown` (deliberate stop) | stays stopped — the escape hatch works |
| 1 | unhandled exception, or SIGINT/SIGTERM (`_sigint`) | relaunched; a signal is a crash |
| 2 | refused start (unusable token) | relaunched every ThrottleInterval, deliberately: self-heals once the token is fixed |

The earlier row said the agent "exits non-zero on shutdown", which is the exact
reverse and made a deliberate stop a 10 s relaunch. `/shutdown` returns 0.

## Auth

**Split into two long-lived services:**

| service | job | port | KeepAlive |
|---|---|---|---|
| `shardly-agent` | CONTROL plane: node state, model start/stop, health | agent port | `{SuccessfulExit: false}` |
| model server (`mlx_lm.server`) | DATA plane: serves completions | api port | supervised **by the agent** |

The agent restarts and controls the model without being restarted itself. The
agent is the only thing launchd knows about; the model is its child.

This also removes the reason `/shutdown` fought `KeepAlive`: the agent can stop
and start the model as often as it likes while itself staying up. `/shutdown`
now means only "stop the agent", and `KeepAlive {SuccessfulExit: false}` lets a
deliberate stop stick while a crash still restarts.

**Ordering constraint:** the client port must have exactly one owner. Whatever
binds `api_port` today (supervisor *or* the model) must be decided explicitly —
two binders make the pair fail with `Address already in use`, which reads as a
420 s "pair did not generate" (`cli.py:603-609`).

### The security model in one place

Owner, this session — the two planes have deliberately different exposure:

| plane | what it can do | binds | reachable from |
|---|---|---|---|
| **control** (agent) | read node state, start/stop models, lifecycle | `0.0.0.0:<agent_port>` | Thunderbolt **and** LAN |
| **data** (`mlx_lm.server`) | serve completions to clients | Thunderbolt IP + loopback **only** | this Mac and the peer link |

That is the right way round. The plane that can *change* state is the small,
token-authenticated one; the plane that carries **prompts and model output** is
confined to the Thunderbolt link, so no LAN host can read a conversation or a
model's output.

Consequences for the implementation:

- `mlx_lm.server` binds the **Thunderbolt interface address** (or `127.0.0.1`
  for local clients), **not** `0.0.0.0`. It must never pick up the
  `SHARDLY_API_HOST` value — that env var governs the control plane now.
- The existing `SHARDLY_API_HOST=0.0.0.0` behaviour (verified working earlier this
  session, LAN clients fetched completions) is **superseded** by this rule for
  the data plane. The agent owns wide binding; the model server does not.
- The agent proxies model traffic on the Thunderbolt link only. It must not
  become a second wide listener for completions — that would undo the
  containment.
- Two distinct constants, two distinct ports, one owner each:
  `AGENT_PORT` (control, wide) and `API_PORT` (data, TB-only).

### Bind: control plane on Thunderbolt AND LAN

Owner, this session: the control plane is reachable over **both** the Thunderbolt
link and the LAN. `0.0.0.0` covers both physical paths, so the bind is unchanged
from the original decision — what changes is its consequence.

A LAN-reachable endpoint that can **start and stop models** is not the same risk
as one that can only report. So:

- The bearer token is **mandatory, not defence-in-depth**. No token file, an empty
  token file, or a token file with group/other bits set ⇒ the agent **refuses to
  start**. An empty token authenticates everything (`compare_digest(b"", b"")` is
  `True` — verified), which would hand the LAN model control.
- `Host` allowlist still applies: it is the only thing stopping DNS rebinding from
  a browser context reaching `/models` or `/start`.
- **`/shutdown` is LOOPBACK-ONLY (superseded — recorded 2026-11-29, final review).**
  This section originally said "loopback-or-Thunderbolt"; the shipped code is
  loopback-only (`agent.py`, `_fail(403, "/shutdown is loopback-only")`), and
  `shardly agent shutdown` says so in its help. The narrowing is deliberate: an
  IP-derived gate on a 0.0.0.0 listener is the thing this section itself warns
  against, so the agent was reduced to the one check that is genuinely local.
  **Consequence, accepted:** a peer cannot restart a wedged agent. That recovery
  is `ssh <peer> shardly agent install` or a re-login, not a remote HTTP verb.
- `/start` and `/stop` DO work from the LAN for a token holder, and that is
  intentional: the agent lends its wider, token-authenticated listener, and the
  token — not an IP — is the boundary. `agent.py` must say so in a comment so
  nobody later promotes an IP check to authorisation.

  **OWNER DECISION (2026-11-29, final review, MLXS-22): token-only, no address
  gate.** The final security review proposed gating the lifecycle verbs to
  loopback or the Thunderbolt subnet. Rejected: an IP check is not
  authorisation, and one recorded rule beats a second one. The accepted
  consequence, stated so it is not a surprise later:

  - The token is **shared** across both Macs, so a compromised peer holds a
    valid credential for THIS Mac's model lifecycle. Per-host tokens were the
    settled deferral, not an oversight.
  - The token travels **cleartext** (the agent is plain HTTP on `0.0.0.0:8422`;
    TLS was out of scope). Anyone on the LAN path can observe a lifecycle
    request and replay it while the token is valid.
  - If either of those stops being acceptable, the fix is TLS plus per-host
    tokens — a deliberate follow-up — **not** an address check bolted onto a
    TOCTOU-prone client address.

**This is larger than the original agent ticket.** Groups A/B are unaffected
(transport + agent foundation). It adds a group E, and it re-scopes what
"supervisor" means in the plan.

## `SHARDLY_PEER` must survive launchd (owner, this session)

`.envrc` does not work for a daemon: **launchd does not run direnv**, so an agent
started from a plist sees `SHARDLY_PEER` unset and behaves as a single-Mac install —
silently, which is the worst kind. The peer setting must reach the process by a
path launchd actually honours.

Two mechanisms, both required, in this order:

1. **A config file the tool reads itself** — `~/shardly-cluster/config.json`, read at
   startup, `SHARDLY_PEER` env taking precedence when present. This is the durable
   one: it works for launchd, for `cron`, for a bare `ssh host shardly ...`, and
   for a user who never opened a shell in this repo.

   **Correction (group B review):** nothing writes `CLUSTER/config.json` today —
   `sync` writes `removed.json`, not this file, so "the file `sync` already writes
   to" was false. Group C owns the writer, and it is a single key: `peer`.
2. **`EnvironmentVariables` in the plist**, generated from that config at
   `agent install`. Belt and braces: if the config file is unreadable the daemon
   still gets the value it was installed with.

Rules:

- **Env wins over file** so an operator can override without editing config, and
  a test can pin either.
- **Never bake a peer into the plist at build time** — `agent install` reads the
  current config and writes it, so moving the cable does not require a reinstall
  of a hand-edited file.

- **Resolved conflict — the two mechanisms cannot both be authoritative.** If
  `agent install` writes `EnvironmentVariables.SHARDLY_PEER` AND env wins over the
  file, then editing `config.json` never reaches the daemon and the "moving the
  cable does not require a reinstall" rule above is false. Since env-wins is
  already implemented and tested (`peer_config`: env, then file), the consistent
  split is:

  | mechanism | owns | changes when |
  |---|---|---|
  | `config.json` | the peer address | a cable/host moves — no reinstall |
  | plist `EnvironmentVariables` | only `PYTHONPATH` and the log path | `agent install` |

  So: do **not** write `SHARDLY_PEER` into the plist. `agent install` WRITES
  `config.json` from the current setting and the daemon reads that file, which
  keeps one authoritative source and makes a peer change a file edit plus
  `/reload`. If a plist-embedded peer is ever wanted as a fallback, it must be
  keyed differently (not `SHARDLY_PEER`) so it cannot silently outrank the file.
- **Missing peer is not an error at startup** — one Mac is a complete install
  (`config.py` says so). It is an error only when a command needs the peer.
- `doctor` gains a check: if `agent status` is running and `SHARDLY_PEER` resolved
  empty, report that the agent is in single-Mac mode — otherwise a misconfigured
  daemon looks like a healthy one.

## NO SSH in the read path

Owner, this session: no ssh. The read path becomes **agent probe or `None`** —
there is no ssh fallback and no ssh interim. `None` flows into the conservative
defaults that already exist (`{}`, `0`, `True`, `0`), so no caller's contract
changes.

### The exception that must NOT be silently folded in

`Shell.remote_detached` must stay ssh. This is measured, not a preference:
rank 1 launched as an orphan (`nohup … &`, ppid=1) has **every connect denied by
the peer's NECP policy engine** before a SYN reaches the wire — `errno=65`,
`reason: NECP`, `TCP NECP not allowed` incremented once per attempt — and MLX then
reports a stale `errno 60` while the pair never forms (`shell.py:96-104`,
`AGENTS.md:145`). Holding the ssh session open is what keeps rank 1 attributed to
a real session.

So: reads → HTTP agent. Rank launch → the held ssh session. Two different jobs,
and removing ssh from the second would break the pair outright.

Mutations (`peer_kill`, `peer_start`, `write_hostfile`, `prune_peer`,
`mirror_to_peer`, `_pull_peer`, `cmd_rm`) are a separate decision, still undecided.

## Change quality (binding for every group, owner mandate)

**DRY before new.** The local/remote split touches `pair.py`, `sync.py` and
`models.py`, which each already run a command and parse its output. Extract ONE
parse helper and have all three call it; do not produce three variants.

**Leave-better.** Every touched function over 50 lines hands over its pure parse
seam in the same change. Dead code uncovered in the touched area is deleted
(proven unreferenced) or left with a pointer comment — never silently. A
delegation must REPLACE the old path, not shadow it.

**Report field.** Each group's handoff states: what was reused, what helper was
added and why one was needed, what dead code went, and any duplication
deliberately left with the reason.

## `peer_running` when the agent is unreachable

Found by the implementer mid-group: `Shell.peer_running` is a READ that was not in
the original five extractions, and `peer_kill`, `live_ranks`, `status`,
`find_leaks` and `start`'s readiness all consume it.

It converts to `GET /processes?pattern=<re>` (pattern as an argv element, no
`shell=True`). Contract when the transport yields `None` — **return `False`**,
documented in the docstring:

- `False` ⇒ leak detection reports no leak (false negative). Tolerable: `doctor`
  checks health independently, so a real leak still surfaces.
- `True` would make `peer_start` answer "rank 1 already running" and skip a launch
  that is needed — the pair silently never forms. That is the worse failure.

The docstring must say this, or the next reader will "fix" it to `True`.

## BLOCKING before group B: `agentclient` is GET-only

Found by GroupAArch on the group-A diff. `probe` hard-wires GET and collapses every
non-200 into `None` (`agentclient.py:113-118`). That is correct for **reads** — every
read caller has a conservative default — and disqualifying for **verbs**:

| collapsed | what the caller cannot tell apart |
|---|---|
| unreachable | agent down |
| 401 | bad token |
| 403 | refused by subnet |
| 500 | agent has a message saying why |

A refused `shutdown` would look identical to a down agent, and a failed `/start`
would read as an unreachable peer. Under "silent failure is a defect", verbs need
the distinction.

**Fix (one generalization, not a second convention):**

```python
# agentclient.py
command(method, kind, *, body=None, timeout=..., **params) -> Result
#   Result carries: status, payload, and an explicit `unreachable` state
probe(kind, **params) -> dict | None      # thin GET wrapper over command()
```

Group A's callers do not change. Group B/E build the server against `command`.
Group E's model-load verb adds one entry to the SAME `TIMEOUTS` table — never a
second timeout policy.

Also: the plan's touched-files table must name `agentclient.py`, or group B will
inherit a GET-only client and fork a second HTTP module.

Two riders:
- **`doctor` must distinguish "no token file" from "connect failed"** — today both
  render as a fully-formed but idle pair with zero diagnostics, which fails the
  silent-failure mandate from the diagnosis side.
- **`/reload` needs re-invocable config resolution.** Everything in `config` is an
  import-time constant today; `agent.py` must read peer config through a
  `config.py` *function* so a reload re-reads rather than re-importing nothing.

## Deferred, with reasons

- **Streaming** — request/response only.
- **Supervisor's hand-rolled server** — it proxies model streams; different problem.
  Two HTTP idioms coexist; do not unify in this change (ArchReview 1c).
- **Stable wrapper for the supervisor plist** — out of scope (ArchReview 4c), but the
  agent plist must not inherit the peer-path assumption.
- **Per-host tokens** — one shared token across both Macs, matching this repo's
  existing `sync` trust model. Stated so nobody assumes per-host later.

Bearer token in `~/shardly-cluster/agent.token`, mode 0600, minted on first
install on THIS Mac. `shardly sync --action token` mirrors it to the peer: it
reads the peer's CURRENT bytes first, writes this Mac's token through the same
atomic 0600 writer `install` uses, reloads the peer's agent with the OLD bytes
(the only credential that agent accepts until it re-reads), then verifies the
NEW token against the peer's `/health`. Until that runs a cross-machine READ
answers 401 and each read caller takes its conservative default. Same pattern
repowise uses (`REPOWISE_API_KEY`), so there is one convention for local
service auth. Rejected requests get 401 with a message naming the file.

The settled decision is one token per cluster: after `sync token` both Macs
hold the same secret, so a compromise of either reaches both control planes.
Per-host tokens (one credential per machine, paired trust) remain a deferred
decision, not a silent omission.

## Tests

| level | what |
|---|---|
| unit | token compare (empty/missing/permissive-mode all refuse); `is_loopback` across `127.0.0.1`, `127.5.5.5`, `::1`, `::ffff:127.0.0.1` vs `10.99.0.1`; every handler's JSON shape; `Host` allowlist; plist `KeepAlive` true for agent / false for supervisor |
| integration | start agent on an ephemeral port; GET each endpoint with/without token → 200/401; `POST /shutdown` returns 200 and the port is free < 1s later |
| regression pins | `sync status` with the agent stopped returns `[]`, **not** a raise; `_peer_has_model` still returns `True` on failure; `peer_state` reports the *peer's* pid when called from the peer's agent |
| CI-impossible | dual-Mac round-trip — documented, pinned via a fake Transport instead |
