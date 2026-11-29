# Plan: REST node agent replacing ssh for read-only peer state

Date: 2026-11-29. Research: `docs/research/2026-11-29-node-agent-rest-research.md`.

## Owner decisions locked this session

| question | answer |
|---|---|
| Scope | REST agent per node, not shell sessions |
| Topology | **Both Macs**, one agent each |
| `ls` peer data | **Keep it**, routed through the agent (one local HTTP call, not ssh) |
| `POST /shutdown` | **Yes** — for restart-after-config-change, and a wedged-agent escape hatch |
| Bind | **LAN + Thunderbolt reachable, bearer token** |

### Superseding the recorded decision in `pair.py`

`pair.py:132-139` records the opposite choice, deliberately:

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
   program to the peer that does `from mlxshard import config, launchd, store`
   — it resolves the peer's own `AGENT_TOKEN_FILE` and reuses the peer's own
   `token_state` and atomic writer rather than re-implementing either. So the
   peer needs the PACKAGE importable (the `.venv` install, or the repo's
   `src/` on `PYTHONPATH`), not just `agent.py`. That is already true of any
   pair running `mlxshard` on both Macs; a peer with only a copied `agent.py`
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

One new module, `src/mlxshard/agent.py`. **Not** in `cli.py` — that file is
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

Every GET maps 1:1 onto an existing read-only probe from the call-site map, so
nothing new is being invented — the same functions back both transports.

## Modules touched

| file | change | why |
|---|---|---|
| `agent.py` (new) | the HTTP server + probe handlers | one place, testable, zero deps |
| `launchd.py` | `render_agent`/`install_agent`/`uninstall_agent` alongside the existing supervisor pair | same shape, **different** KeepAlive policy (see below) |
| `shell.py` | `remote_or_agent`: try agent, else the decision is an error | owner said error, not fallback |
| `cli.py` | `agent` command group (install/status/uninstall); `ps`/`doctor` read via agent | thin only |
| `config.py` | `AGENT_PORT`, `AGENT_TOKEN_FILE`, `AGENT_LABEL` | one definition each |

## KeepAlive: two policies, deliberately

`launchd.py` documents `KeepAlive: false` for the supervisor because a crash
loop would reload a 12 GiB model every ten seconds. That reasoning does not
transfer: the agent holds no model, starts in milliseconds, and is useless
stopped. So `render_agent` sets `RunAtLoad + KeepAlive + ThrottleInterval`, and
the existing supervisor plist is untouched. The docstrings say why they differ.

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

Bearer token in `~/mlx-cluster/agent.token`, mode 0600, minted on first
install on THIS Mac. `mlxshard sync --action token` mirrors it to the peer: it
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
| unit | token parse/compare; `shutdown` refuses a non-loopback caller; each handler's JSON shape; plist renders `KeepAlive: true` for the agent and `false` for the supervisor |
| integration | start the agent on an ephemeral port, GET every endpoint with and without the token, assert 401/200 |
| regression pin | `shell.remote_or_agent` **raises** when the agent is down rather than falling back to ssh (the owner's explicit choice) |

## Out of scope (stated so it is not silently dropped)

- Mutations (`peer_kill`, `peer_start`, `write_hostfile`, `prune_peer`,
  `mirror_to_peer`, `_pull_peer`, `cmd_rm`, `remote_detached`) stay direct.
- Streaming. The agent is request/response only.
- Rewriting the supervisor's hand-rolled server. It proxies streams; the agent
  does not. Two different problems.
