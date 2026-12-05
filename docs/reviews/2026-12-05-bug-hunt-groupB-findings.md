# Bug hunt — Group B (client protocol / agent) — 2026-12-05

Scope: `src/mlxshard/api.py`, `src/mlxshard/agentclient.py`,
`src/mlxshard/agentcli.py`, `src/mlxshard/config.py`; `src/mlxshard/supervisor.py`
read only where `api.py`/`agentclient.py` are consumed. Read-only: no source
edits, no services started or stopped. Every `file:line` below was read in the
file at HEAD `aa4d7c4`. Crash claims were reproduced against the real modules
with local sockets on loopback (tool interpreter CPython 3.15.2; the serving
interpreter is 3.12 — the `http.client` rules cited are identical in both).

Schema: `id, file:line, description, severity, confidence, evidence, repro/verification`.
Finding IDs (`B1`, `B2`, …) are this document's identifiers and are **independent
of the plan's hypothesis labels** (`B1`–`B6`), which are referred to as
"Hypothesis Bn" in the DISPROVEN section.

---

## Findings, most severe first

### B1 — `api.chat` crashes instead of returning `ok=False` when the body is truncated or a field is the wrong shape
**file:line** `src/mlxshard/api.py:44-45` (bare `urlopen(...).read()`), reached from
`src/mlxshard/api.py:68`; the violated contract is `src/mlxshard/api.py:56`
("Never raises; failures return `ok=False`").
**severity** crash
**confidence** high
**evidence** `_post` is `with urllib.request.urlopen(request, timeout=timeout) as
response: return json.loads(response.read())` (api.py:44-45). `chat` catches only
`urllib.error.HTTPError` and `(urllib.error.URLError, OSError, ValueError)`
(api.py:69-73). `http.client.IncompleteRead` subclasses `HTTPException`, **not**
`OSError` (`IncompleteRead.__mro__` verified: IncompleteRead → HTTPException →
Exception). `mlx_lm.server` kills its generation thread and then answers 404
"generation thread died" (server.py:546,1160,1170; the tool documents this at
config.py:268), and a rank dying mid-response leaves `Content-Length` unmet, so
`read()` raises `IncompleteRead` straight through `chat`. A `200` whose
`choices[0]`/`message` is not an object also raises `AttributeError` at api.py:81
(`choice.get(...)`). Callers do not guard: `models.py:367` (`results["generate"]
= reply.ok`), `models.py:747` (`return reply.ok`), `pair.py:1213`
(`if reply.completed`), `cli.py:1253`.
**repro/verification** Real sockets served to the real `api.chat`:
`Content-Length: 60` with a 42-byte body → `RAISED IncompleteRead IncompleteRead(42
bytes read, 18 more expected)`; body `{"choices":["x"]}` → `RAISED AttributeError
'str' object has no attribute 'get'`; `{"choices":[1]}`, `{"message":"hi"}` likewise.
So `mlxshard run`, `mlxshard test` and `pair._await_generation` traceback on a
mid-stream death instead of getting the documented `Reply`.

### B2 — `agentclient.command` (and `api.healthy`) crash on malformed peer data instead of returning the "unreachable" `Result`
**file:line** `src/mlxshard/agentclient.py:315` (Bearer header from raw token text),
`src/mlxshard/agentclient.py:353-356` (trusts `json.loads` gives an object);
`src/mlxshard/api.py:100-104` for `healthy`.
**severity** crash
**confidence** high
**evidence** `token = _token() if bearer is None else bearer` then
`headers = {"Authorization": f"Bearer {token}"}` (agentclient.py:314-315).
`command` catches `ConnectionRefusedError`, `TimeoutError` and `(OSError,
http.client.HTTPException)` around the *send*, but `conn.request(...)` raises a
plain `ValueError("Invalid header value ...")` from `http.client.putheader` for a
token containing `\n`/`\r`/NUL, and no clause catches `ValueError`. `_token()`
(agentclient.py:177-182) only guards `OSError`, so a non-UTF-8 token file raises
`UnicodeDecodeError` (a `ValueError`). `api.healthy` (api.py:100-104) catches
`(urllib.error.URLError, OSError, ValueError)` but not `BadStatusLine`
(a `HTTPException`) from a foreign or half-open listener.
**repro/verification** With a real 0600 token file holding `b"abc\ndef"`,
`agentclient.command("health")` → `RAISED ValueError Invalid header value
b'Bearer abc\ndef'`; holding `b"\xff\xfe not utf8"` → `RAISED UnicodeDecodeError`.
`api.healthy` against a socket answering `garbage\r\n\r\n` → `RAISED BadStatusLine
garbage`. Surfacing sites: `sync.py:482,496` and every `agentcli` verb
(`agentcli.py:176,198,210,226,297,328`) — so `mlxshard agent status` and
`mlxshard sync --action token` traceback instead of reporting a token fault.

### B3 — `token_state` certifies a token no client can present: CR/LF or non-UTF-8 bytes pass "ok"
**file:line** `src/mlxshard/launchd.py:84-96`, consumed by `agent.py:609-611`
(start) and `agentclient._token` (agentclient.py:177-182).
**severity** security / correctness (agent comes up half-broken; every client crashes)
**confidence** high
**evidence** `token_state` rejects only `missing`, `unreadable`, `empty` and
`permissive` (mode `& 0o077`); a 0600 file whose bytes are `abc\ndef` or invalid
UTF-8 returns `("ok", "")`. The agent starts (`agent.py:609` gates only on
`code != "ok"`) and serves while every client dies per B2. The agent's own relay
does `self.server.token.bytes.decode("utf-8")` (agent.py:434), so a non-UTF-8
token raises inside the handler, is swallowed by `handle_error`
(agent.py:579-583), and `/start`/`/stop` answer with a bare FIN the client reads
as "unreachable".
**repro/verification** `launchd.token_state(tok)` on `b"abc\ndef"` → `('ok','')`;
on `b"\xff\xfe…"` → `('ok','')`; then B2's repros fire on the first client call.

### B4 — `agentcli.agent_check` returns 0 ("healthy") for a configured peer that is unreachable or rejects this Mac
**file:line** `src/mlxshard/agentcli.py:329-348`
**severity** correctness (a fault reported as success)
**confidence** high
**evidence** After the peer `/health` answer, `answer.status == 401` prints the
token-differs line and `return 0` (agentcli.py:329-337); `answer.status == 403`
prints the Host-refusal line and `return 0` (agentcli.py:338-344); and
`answer.unreachable` prints the peer line and `return 0` (agentcli.py:345-347).
A configured peer whose agent is asleep, refuses the Host, or rejects the token
contributes **zero** to doctor's problem count. The local half returns 1 for
`unreachable` (agentcli.py:298-300); the peer half returning 0 is the
asymmetry. The final `print("agent: loaded and answering — peer {peer}")`
(agentcli.py:348) is reached for any status not 401/403, including 500.
**repro/verification** Read agentcli.py:288-348; stub `agentclient.command` to
return `Result(None, None, refused=True)` for the peer host → `agent_check()`
returns 0. Compare agentcli.py:298 (local, returns 1) with agentcli.py:345
(peer, returns 0).

### B5 — `model_dir` guard misses a bare `.` / `./`, so `rm` and `sync prune` can target the shared models root
**file:line** `src/mlxshard/config.py:403-407`; delete sites `src/mlxshard/cli.py:1286`
and `cli.py:1350`, `src/mlxshard/sync.py:291`.
**severity** data-loss (latent: needs a registry/tombstone/pull name of `.`)
**confidence** medium
**evidence** `model_dir` refuses absolute paths and any `..` part (config.py:405-406).
`Path(".").parts == ()`, so `model_dir(".")` returns the models root itself
(verified: `model_dir('.') -> /…/mlx-cluster/models`). Registry keys are raw JSON
names (`registry.py:90-93`), tombstones accept any string (`sync.py:245-250`), and
`pull --name` (`cli.py:1411` → `cmd_pull` → `plan_pull(name=…)`) records the
user's name verbatim. `cmd_rm` then runs `shutil.rmtree(model_dir(entry.name))`
(cli.py:1293-1294) → the models root; `sync prune` runs `rm -rf {models root}` on
the peer (sync.py:291). No shipped code path writes `.` as a name today, so this
is latent (medium), not observed.
**repro/verification** `python3 -c "from mlxshard.config import model_dir;
print(model_dir('.'))"` prints the models root; read cli.py:1286 and sync.py:291.
A `not candidate.parts` guard in `model_dir` closes it for every caller.

### B6 — supervisor `forward` and `api.chat` both assume a complete, unchunked body; SSE and a mid-body death are mis-answered
**file:line** `src/mlxshard/supervisor.py:466-486` (`forward`), `src/mlxshard/api.py:44-45`.
**severity** correctness
**confidence** medium
**evidence** `forward` does `response.read()` inside `try/finally` with **no
`except`** (supervisor.py:475-486); `handle_connection`'s blanket `except
Exception` (supervisor.py:528-536) turns any failure into `503 "model unavailable:
{exc}"`. For `"stream": true` the upstream sends `text/event-stream` with **no**
`Content-Length` (server.py:1229-1231), so `read()`-to-EOF is correct — but a
generation-thread death mid-stream becomes a 503 that drops the partial bytes,
and an `IncompleteRead` from a short body is re-labelled "model unavailable",
losing the cause. On the `api.py` side B1 already shows the same body is fatal
rather than a `Reply`.
**repro/verification** Read supervisor.py:466-486 vs server.py:1229-1231.
`[INFERENCE]` on the live proxy path (needs a live server); the code genuinely
has no `except` in `forward` and defers all error text to the outer handler.

### B7 — `config` parses numeric env overrides with an unguarded `int(...)`, so a mistyped variable kills every import
**file:line** `src/mlxshard/config.py:142` (`AGENT_PORT`), `config.py:229`
(`API_PORT`), `config.py:312` (`LAMQ_CONTEXT`).
**severity** crash
**confidence** high
**evidence** `AGENT_PORT = int(os.environ.get("MLX_AGENT_PORT", "8422"))` etc.,
unguarded. Since `config` is imported by `agent`, `supervisor`, `cli` and
`launchd`, one bad value turns every command and both launchd jobs into an import
traceback — and launchd restarts the agent on every non-zero exit (KeepAlive
`{SuccessfulExit: false}`), giving a crash loop instead of a message. The module
already has the forgiving pattern elsewhere (`ModePolicy.from_env`, config.py:537-550).
**repro/verification** `MLX_AGENT_PORT=abc python -c "import mlxshard.config"` →
`ValueError: invalid literal for int() with base 10: 'abc'` at config.py:142.

### B8 — `agentcli._status` calls any 200-with-a-dict "loaded and answering"
**file:line** `src/mlxshard/agentcli.py:176-191`
**severity** usability
**confidence** low
**evidence** `_status` requires only `result.ok` (status 200 + a dict) and then
formats *optional* `version`/`uptime` (agentcli.py:180-191). Any process on 8422
answering `200 {"x":1}` with the right token reads as "loaded and answering". It
is gated by the Host allowlist and token, so impact is limited; recorded as a
weak probe signal, not a defect to fix blindly.

---

## DISPROVEN hypotheses (with evidence)

- **Hypothesis B1 (an error path returns a `Reply` readable as success)** —
  *disproven for `api.py`.* Every failure branch builds `Reply(False, …)`
  (api.py:71,73,77-79) and `healthy()` returns a bool. The actual defect on this
  axis is the opposite: error paths **raise** (findings B1/B2) rather than return
  a failure `Reply`. `Reply.completed=True` with empty content (api.py:87-89) is
  intentional and tested (`tests/unit/test_core.py:397-403`,
  `test_readiness_accepts_a_choice_even_when_content_is_empty`); readiness means
  "a well-formed choice came back" (api.py:26-28). No path makes `ok` true for a
  non-2xx.

- **Hypothesis B2 (timeout → retried → duplicated side effect)** — *disproven.*
  Every retry loop in scope was enumerated (`api.wait_port`'s poll, no side
  effect; `agent._drain_body`'s read loop). Each verb is issued exactly once:
  `agentcli.py:198,210,226`, `agent.py:427`, `sync.py:482,496`. `mirror_token`'s
  failed `/reload` returns 1 and keeps the old token; it does **not** re-run the
  peer write (sync.py:482-489). No automatic duplicate write/spawn exists.

- **Hypothesis B3 (agent auth accepts more than intended / unsafe compare /
  logs a secret / reachable without auth)** — *core auth disproven as broken.*
  The agent binds `0.0.0.0:8422` (`agent.py:616`); the **only** authorization is
  the bearer token — Origin (`_origin_ok`, agent.py:247-250) and Host
  (`_host_ok`, agent.py:226-245) are DNS-rebinding guards, and `_loopback` is
  defence-in-depth for `/shutdown` only (agent.py:378-384). The compare is
  `hmac.compare_digest` over bytes with an explicit empty-presented refusal
  before it (`launchd.py:160-166`). Missing/empty/0644 tokens make the agent
  refuse to start (`token_state`, launchd.py:84-96) precisely because
  `compare_digest(b"","")` is True. `/control` uses the same predicate and
  re-reads the file per call (control.py:80-82, launchd.py:143-150), so a bad
  token file yields 503, never open. Nothing logs the token bytes: `agent token`
  prints path + mode + verdict (agentcli.py:250-268), `_reload` prints peer only
  (agent.py:484-489). **Exact exposure:** TCP 8422 on all interfaces, auth = one
  shared bearer token per cluster; a leaked token is full control plane on both
  Macs (the tool warns about this at agentcli.py:31-39). The holes that do exist
  are finding B3 above (a token `token_state` mis-certifies — a client break, not
  an auth bypass). No `compare_digest` timing attack is feasible here.

- **Hypothesis B4 (`wait_port` succeeds against a foreign listener)** —
  *disproven as a live defect; the function is dead code.* `api.wait_port`
  (api.py:107-116) does `connect_ex` and returns True for any listener, which is
  the hypothesised weakness — but it has **zero production callers** (`rg
  wait_port` hits only api.py:107, the plan doc, and
  `tests/unit/test_core.py:318,437`). Live code uses `_await_listener` (lsof
  `-sTCP:LISTEN`, never connects — pair.py:1299-1310) and `_port_free` (pair.py:1331-1340),
  both correct. `test_core.py:437` still stubs the dead `wait_port` — the leftover
  the docstring at test_core.py:314-320 describes; it masks nothing live because
  nothing calls it. `[INFERENCE]`: delete it.

- **Hypothesis B5 (single-shot vs streaming disagree on completion/finish_reason)**
  — *disproven.* There is one client path: `api.chat` sends `"stream": False`
  (api.py:62), and there is no streaming client in `src/` (`rg stream` finds only
  this flag and `supervisor.forward`'s comment). The supervisor's proxy relays
  SSE verbatim but is not a `Reply` consumer, so there is no second contract.
  `finish_reason` is handled once (api.py:84,93).

- **Hypothesis B6 (subprocess argv from registry/user data not shell-quoted)** —
  *disproven for the launch paths in scope.* `rank1_command` `shlex.join`s the
  flag tail (pair.py:740); `pair.stop`/`peer_kill` single-quote `SERVER_PATTERN`
  (pair.py:243, shell.py:389-391 — a constant with no metacharacters);
  `sync.prune_peer` and `cli._delete_on_peer` `shlex.quote` the path
  (sync.py:291, cli.py:1350); `write_hostfile` quotes both content and path
  (pair.py:776-780). Commands do reach a peer shell via `ssh … full`
  (shell.py:246,307), so quoting matters, and every user-influenced value is
  quoted. `MLX_HOSTFILE={hostfile}`/`MLX_RING_SOURCE_IPS={ip}` in
  `rank1_command` are unquoted but take `$HOME/…` and `ifconfig`-derived input
  (pair.py:788-795), not arbitrary text. Not a finding.

- **Extra negative result — client/server endpoint seam** — *verified consistent.*
  Every `agentclient._ENDPOINTS` value is served (`GET_ENDPOINTS ∪
  POST_ENDPOINTS ∪ {/control}`), checked programmatically; no unserved question
  and no orphan route. `command` hard-fails an unknown question rather than
  inventing a path (agentclient.py:304-311) — the class that produced the
  `address`→`/addresses` 404 is closed.

- **Extra negative result — the "partial commit" class** — *not present.* All
  module-level names referenced by `agentcli`/`agentclient`/`api`/`config` exist
  (checked by attribute enumeration after import); the modules compile clean
  (`python -m compileall src/mlxshard`).

---

## Notes for the fix epics (not findings)

- B1/B2/B6 share one root: transport catches `OSError`/`URLError` but not
  `http.client.HTTPException`/`IncompleteRead`/`ValueError`. One catch tuple at
  `api._post`, `api.healthy` and `agentclient.command` converts all three crash
  classes into the documented `Reply(False)` / `Result(None)`.
- B3 (the token) and B2 (the client) are the same fault from both sides; fix at
  `launchd.token_state` (require UTF-8 and no CR/LF) so the agent refuses to
  start on a token no client can present.
- B5 is a one-line guard in `config.model_dir` (`not candidate.parts` → refuse),
  which every delete path already inherits.
