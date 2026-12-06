# Node agent — group B review (commit `162c9fe`, MLXS-15)

Four reviewers in parallel: code-reviewer, architect-reviewer, security-reviewer,
python-pro. Gates before review: `pytest tests/unit -q` → **544 passed**
(verified by the controller, not only the implementer); `ruff check src tests` clean;
`repowise risk c124378..162c9fe` → 93rd percentile by diff size, **no bug-fix
history** in the touched files.

`repowise health`: `agentclient.py` 9.23/10 (88 NLOC); `shell.py`/`store.py` outside
the worst 20. No pre-edit blocker.
`repowise dead-code`: 3 findings, all 40% and all previously adjudicated false
positives (archive reference file, standalone script, symbol defined only inside
that archive) — see `2026-11-27-final-review.md:115`.

## BLOCKING

### B1 — client asks `/address`, server serves `/addresses` (silent breakage)

`pair.py:770` sends question `address`; `command` builds `GET /address`; the endpoint
table (`agent.py:245`) has only `/addresses` → **404**. Live-confirmed by the
reviewer on a real server; `probe("address")` returns `None`.

Consequence on a healthy pair, with no error anywhere:

- `_peer_address` (`pair.py:759-779`) returns `""` forever → `write_hostfile` raises
  "no Thunderbolt address on the peer — check the cable", a **wrong diagnosis**.
- `_ring_source_ip(cluster, rank=1)` (`pair.py:793`, used at `677` and `984`)
  silently yields an empty `MLX_RING_SOURCE_IPS` for rank 1, re-arming the
  Wi-Fi-egress / SYN_SENT failure the setting exists to prevent.

The unit suite is structurally blind to it: `StubTransport` answers at the
*question* level, so a question-name↔URL mismatch is untestable there.

**Fix — one mapping, one direction.** The question is client vocabulary, the
endpoint is server vocabulary. Map in `command` (`address → addresses`) and fix the
docstring table at `agentclient.py:14` in the same stroke. Do NOT add a server alias
*and* keep a client path: that is the second copy.

### B2 — `/shutdown` cannot stop the service under the plist policy

`main()` returns **1** on a deliberate `/shutdown` (`agent.py:423`). Under
`KeepAlive: {SuccessfulExit: false}` launchd restarts the job **when the exit is
non-zero** and leaves it stopped on **0**. So a deliberate stop is a 10-second
relaunch: the "wedge escape hatch" undoes itself.

Verified against Apple's `launchd.plist(5)` and corroborated by linkup across
Apple-derived sources: *"If false, the job will be restarted in the inverse
condition"* — i.e. restarted on non-zero, left alone on zero.

The plan contradicts itself here, and that is the root cause:

- row `116` (finding 6e): `KeepAlive: {SuccessfulExit: false}`; *"agent exits
  non-zero on shutdown"* — internally wrong.
- line `92` and line `106`: plain `KeepAlive: true`.

Group B implemented row 6e. The `_shutdown` docstring (`agent.py:379-389`) then
asserts the reverse of its own exit code — *"the non-zero exit is load-bearing"*.

**Fix:** `/shutdown` returns **0**. A crash stays 1 via the default
unhandled-exception path; `_sigint`'s `os._exit(1)` stays deliberately documented as
"a signal is a crash". Fix the docstring and amend the plan's row 6e to match.

**Plan corrected** (`docs/plans/2026-11-29-node-agent-plan.md` row 6e): the row now
states the verified semantics and that `/shutdown` exits 0, with exit 2 on a refused
start noted as a deliberate self-healing relaunch.

**Sources for the disputed semantics** (two reviewers disagreed; settled by primary
docs, not by seniority):
- `launchd.plist(5)` — *"If true, the job will be restarted as long as the program
  exits and with an exit status of zero. If false, the job will be restarted in the
  inverse condition."*
- Corroborated via linkup across Apple-derived sources, incl. the
  `launchd-keepalive` reference plists: *"exit 0 ⇒ not restarted; non-zero ⇒
  restarted."*
Residual owner question: exit 2 (refused start) also relaunches forever every
ThrottleInterval — acceptable as self-healing once the token is fixed, but it should
be stated rather than discovered.

## Additional findings from the python-pro reviewer (added after the first dispatch)

These arrived after the fix-up was dispatched and were forwarded to the implementer.
They are more severe than several items below.

### B3 — `os.write` return value discarded (`store.py:96,116`)

A short write publishes a **truncated file atomically**. Demonstrated by forcing
`os.write` to return half: a 1000-byte payload produced a 500-byte file with no
error. POSIX permits short writes. That means a truncated token or registry which
the rename makes look committed. Needs a write-all loop.

### B4 — `_Token.load` binds the token path at import (`agent.py:75`)

The default argument `path: Path = AGENT_TOKEN_FILE` freezes at import, so `/reload`
re-reads the *same* path. Verified: repointing `agent.AGENT_TOKEN_FILE` then
`POST /reload` still used the old path — the new token 401'd and the old kept
working. This is precisely the re-invocable-config rider, defeated by a default
argument.

### B5 — POST bodies are never read (`agent.py:298`)

`command(..., body=...)` is a new public parameter with no server-side support. A
body larger than the socket buffer resets the connection mid-send, so a 200 becomes
`Result(None, None)` = "unreachable". Drain to a bound or reject 413.

### Further SHOULD-FIX

- `/reload` returns **200 when the reload failed**, and `Result.ok` is True with
  `error() == ""`. The one verb whose job is reporting a bad reload must not look
  successful.
- `error()` **discards the agent's message** for 401 and 403, so the three 403s the
  `Result` taxonomy exists to disambiguate all read as "403 forbidden". Also
  `{"error": None}` renders `"500 None"`.
- The loopback-gate test **passes for the wrong reason**: patching the global
  `ipaddress.ip_address` also breaks `_host_ok`, so the refusal comes from the Host
  check and the test would still pass with the loopback gate deleted.
- `_START_TIME = [0.0]` mutable box → any `AgentServer` built outside `main()`
  reports uptime ~1.8e9 s.
- `_Memory.get` holds its lock across a 60 s probe, serialising concurrent
  `?refresh=1`.
- `peer_config()` is untested and influences nothing that runs — `Cluster.peer`
  still binds `PEER` at import. Wire it or delete it; a dead config reader is worse
  than none.

## Earlier SHOULD-FIX

| # | item | evidence |
|---|---|---|
| S1 | `handle_error` is defined on the **handler** class; socketserver dispatches it through **`BaseServer`**. The override never runs. Live: a raising handler prints a full traceback wall and the client gets a bare FIN. | verified in CPython docs (context7) |
| S2 | `error_content_type = "application/json"` changes the header only — the body stays stdlib HTML (~486 B). `send_error` builds the body from `error_message_format`/`responses`. | live-confirmed |
| S3 | `pair.local_running_any` (`pair.py:1107`) was **born dead**: zero callers, and its stated rationale ("so the agent can reach it without importing shell") is false because the agent uses `local_pids`, which lazily imports shell anyway. | grep, zero refs |
| S4 | Two spellings of the version in one file: `server_version` uses frozen `_VERSION`; `_health` re-calls `_version()` per request. Can drift by construction. | `agent.py:59,127,259` |
| S5 | **Unauthenticated `ifconfig` fork per request.** `_admit` orders Origin→Host→token; `_host_ok` → `_local_ip_strings` → `pair.local_addresses` → `subprocess.run("ifconfig")`. A LAN client drives process churn with no token. `timeout=10` bounds duration, not thread count; no cap on concurrent handler threads. | security AGENT-RB-001 |
| S6 | `/reload` — the load-bearing verb of the token lifecycle — has **zero test coverage**, including its subtle documented behaviour: a failed re-read keeps the old token. | none in `test_agent.py` |
| S7 | `AGENT_URL` is a `host[:port]`, not a URL; the docstring's only working form is `10.99.0.2:8421`, and a `http://…` spelling breaks `HTTPConnection` (Errno 8). A `SHARDLY_PEER` that resolves but is not a literal IP is then 403'd by the Host allowlist and `probe` collapses it to `None` — the natural peer spellings produce a silent empty peer. | verified experimentally |
| S8 | Two weak tests: `test_empty_header_is_401_not_authenticated` asserts `not status == 200` (any non-200 passes); the `server` fixture's `monkeypatch.setattr(agent, "AGENT_TOKEN_FILE", …)` is **inert** because `_Token.load`'s default argument was bound at import. | `test_agent.py` |

## NOTE (accepted, not fixed here)

- `serve_forever` runs on the main thread and shutdowns from a daemon worker; the
  plan's finding 4 prescribed the inverse. The invariant it guards (never call
  `shutdown()` from the serving thread) holds, live-verified. Fix the docstring,
  not the code.
- `do_GET` catches only `OSError`; other exceptions become "unreachable" to the
  client. Acceptable today; group D's doctor should say so.
- `_local_ip_strings` wraps a call that cannot raise (`run_shell_local` returns a
  `CompletedProcess`). Dead-defensive.
- `agent.py` is 427 lines with an honest pointer comment naming the pending
  handler/lifecycle split. Deferred to group E, which is when the table grows.
- The no-shell rule holds literally and transitively; no import cycle exists.
  Guard is prose only — a five-line test pinning `agentclient`'s import set would
  protect group E from inverting the graph.
- `AGENT_PORT`/`API_PORT` are genuinely single-sourced (no shared env var, no
  literal 8420/8421 left in `src`).

## Carried to group C / D

- **S4-arch:** nothing writes `{"peer": …}` to `~/shardly-cluster/config.json`, yet
  `peer_config()` reads it — group C's installer needs that writer and one
  convention. Also the plan is internally inconsistent about launchd env: if the
  plist sets `EnvironmentVariables.SHARDLY_PEER` and env wins, editing the file never
  reaches the daemon, which contradicts "moving the cable does not require a
  reinstall".
- **Auth core verified sound** — no empty-token, empty-header, ordering or reload
  bypass exists. Recorded by the security reviewer as a negative finding.

## Verdict

The foundation is real: one transport (`command`), one timeout table, one token
path, one `_admit`, `probe` a genuine thin wrapper, `Result` already carrying the
verb vocabulary group E needs. Two blocking defects, both small: a wire-name
mismatch that silently disables the Thunderbolt address question, and an exit code
that makes the stop verb unable to stop.

## Resolution (commit `a44a07a`)

All blocking and should-fix items closed. Controller-verified: **569 passed**
(`pytest tests/unit -q`, 108 s) and `ruff check src tests` clean, run by the
controller after the last edit — not taken from the implementer's report.

| item | outcome |
|---|---|
| B1 `/address` 404 | one `_ENDPOINTS` map in `agentclient`; `address → /addresses`. `"/address"` appears nowhere. |
| B2 `/shutdown` exit | returns **0**; observed on a real subprocess. Crash 1, signal 1, refused-start 2. |
| B3 short write | `store._write_all` loop; a zero-length write raises. |
| B4 frozen token path | resolved at call time in both `agent` and `agentclient`. |
| B5 unread POST body | drained to `MAX_BODY` (64 KiB), else 413. |
| S1 `handle_error` | moved to `AgentServer`; broad catch, FIN + one log line as the stated contract. |
| S2 HTML error body | `send_error` overridden to emit JSON. |
| S3 dead helper | `pair.local_running_any` deleted. |
| S4 version drift | `/health` reads frozen `_VERSION`. |
| S5 pre-auth `ifconfig` | address list sampled once in `AgentServer.__init__`, refreshed by `/reload`; `MAX_WORKERS = 32` semaphore. |
| S6 `/reload` untested | three tests, including "failed re-read keeps the old token **and** answers 500". |
| S7 peer address | `_parse_target` accepts `host[:port]` only; URL/non-literal/bad-port refused with a diagnosis; `Shell.probe` logs it. |
| S8 weak tests | exact 401; fixture injects via `config.AGENT_TOKEN_FILE`. |
| peer_config | **wired**: `Cluster.peer` is now a property over `peer_config()`; the `PEER` constant is gone; `peer_override` for tests. |

### The missing seam, now covered

`TestEveryGetQuestionMapsToAServedEndpoint` cross-checks the client's question table
against the server's dispatch table. That is the test whose absence let a 404 hide
behind 544 green tests: `StubTransport` answers at the *question* level, so a
question↔URL mismatch is invisible to it. Any future endpoint must pass this check.

### Verdict

Group B is closed. The foundation groups C, D and E build on is sound: one transport
(`command` + `_ENDPOINTS`), one timeout table, one token path resolved at call time,
one `_admit` guard, one atomic writer with a write-all loop, and a `Result` whose
`error()` carries the agent's own message. Three lessons from this group were
converted to decision records (default-argument freeze, short writes, false-green
tests).
