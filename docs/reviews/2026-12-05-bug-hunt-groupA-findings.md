# Bug hunt: Group A (pair lifecycle / supervisor): 2026-12-05

Scope: `src/shardly/pair.py`, `src/shardly/supervisor.py`,
`src/shardly/launchd.py`, `src/shardly/shell.py`. Read-only: no source edits,
no services started/stopped, nothing killed. Every `file:line` was read in the
file at HEAD `aa4d7c4`.

Dynamic checks used this machine's live supervisor (`pid 40936`, launchd job
`local.mlxshard.supervisor` — the legacy label, `dev.shardly.supervisor` since  # allow-private-domain: records the label in force on the day
2026-12-06)` allow-private-domain, its supervised upstream on `127.0.0.1:8421`,
the peer's ssh holder, the real `~/shardly-cluster/logs/supervised.log`, and
throwaway processes under `/tmp` for `pgrep`/`pkill`/`subprocess` semantics.
Findings that are reasoned from code but not directly observed carry
`[INFERENCE]`.

Ordered by severity. Schema:
`id, file:line, description, severity, confidence, evidence, repro/verification`.

Finding IDs (`A1`, `A2`, …) are this document's identifiers and are independent
of the plan's hypothesis labels (`A1`–`A6`), which are named "Hypothesis An" in
the DISPROVEN section.

---

## Findings, most severe first

Severity ranking (see each section for evidence): **A1**, **A4** (both high
correctness, and together they defeat the supervisor's whole purpose) → **A2**,
**A2b**, **A3**, **A5** (high correctness, wrong decisions from wrong probes) →
**A6**, **A7**, **A8** (medium-high) → **A10** (medium correctness) → **A9**,
**A11**, **A12**, **A13** (usability, latent today).

### A1: the repair probe goes through the client port and resets the idle clock, so idle eviction never fires in shard mode
**file:line** `src/shardly/supervisor.py:292-294` (the probe), `src/shardly/pair.py:1247-1252`
(`api.chat`), `src/shardly/config.py:486` (`api_base`), `src/shardly/supervisor.py:523,538`
(`idle.begin()` / `idle.end()`), `src/shardly/supervisor.py:256-260` (loop order),
`src/shardly/supervisor.py:94-97` (`Idle.end` writes `last_activity`).

**severity** correctness (the documented product behaviour "unloads after N seconds idle" never happens) / performance (a one-token completion every 5 s, forever)
**confidence** high (code); medium that it is the *only* cause of the observed non-eviction

**evidence** `_repair_if_collapsed` runs on every idle tick when the mode is shard:

```python
# supervisor.py:292-294
if _healthy_once(self.upstream) and not is_wedged(
    self.cluster, probe_timeout=REPAIR_PROBE_TIMEOUT, expect_idle=True
):
    return
```

`is_wedged(self.cluster)` calls `api.chat(cluster, ...)` (`pair.py:1247`), and
`api.chat` posts to `cluster.api_base` (`config.py:486`:
`f"http://127.0.0.1:{self.api_port}"` = **8420**), not to `self.upstream` (8421).
So the supervisor's own liveness probe arrives at its own listener,
`handle_connection` runs `supervisor.idle.begin()` (523) and
`supervisor.idle.end()` (538), and `Idle.end` sets `last_activity = time.monotonic()`
(94-97). `Idle.should_evict` is checked **before** `_repair_if_collapsed` on each
tick (256-260), so the ordering is: tick → probe → touch → 5 s later
`now - last_activity == 4-6 s`, never `>= 300`.

Live signature, and it is unmistakable. Each tick emits `GET /health` (once or
twice) plus one `POST /v1/chat/completions` whose prompt is **one token** : 
`is_wedged`'s `"hi"` with `max_tokens=1`, not a user turn. Measured in
`supervised.log`: over 05:24:47–05:55:23 on 2026-12-05 there were **305** POSTs
with prompt total `1` (and 2 with total `6`); over 20:00:00–20:01:48, **18**
POSTs, all total `1`. That is one probe every ~6 s: `idle_loop(interval=5)` plus
~1 s per request: sustained for half an hour. A real turn on this pair is
29,988–36,008 prompt tokens; none appear in those windows.

`_healthy_once` calls `http://127.0.0.1:{self.upstream}/health` directly
(supervisor.py:427 → 8421) and so does not touch the timer, but `is_wedged`
calls `api.healthy(cluster)` and then `api.chat(cluster, …)` (pair.py:1247),
both of which resolve to `cluster.api_base` = **8420** (config.py:486), i.e. the
supervisor's own client listener. Each of those arrives at `handle_connection`,
runs `supervisor.idle.begin()` (523) and `idle.end()` (538), and `Idle.end` sets
`last_activity = time.monotonic()` (94-97). The POST is necessarily proxied : 
`api.chat` has no other destination: and it is the one that resets the clock.

Consequence: while a sharded pair is healthy (the only state in which eviction
can do useful work), the repair probe re-arms the idle clock every 5 s and
`should_evict` never sees 300 s. The documented "unload after N seconds idle"
(`supervisor.py:1-30`, `launchd.DEFAULT_IDLE_SECONDS`) is therefore not
achieved in shard mode: the mode the resident GLM-4.7 model resolves to
(`pair.fit_report` → `fits: False`; `pair._serving_mode` → `"shard"`, verified
against this machine's registry).

**repro/verification sketch** Run the supervisor on a sharded model, send one
completion, then stop. Watch `supervised.log`: a `POST /v1/chat/completions`
appears every ~6 s. Run `shardly ps` and observe the model still resident well
past `--idle`. Unit-level: monkeypatch `pair.is_wedged` to assert it is *called*
on an idle healthy pair (it is), and note that `api.chat` resolves to
`CLUSTER_DEFAULT.api_port`, i.e. the proxy's own listener.

---

### A2: `Supervisor.start()` treats any HTTP 200 on the upstream port as "our model started", so a foreign listener is adopted and survives eviction forever
**file:line** `src/shardly/supervisor.py:158-203` (no upstream-port check, then
`_await_health(self.upstream, ...)`), `src/shardly/supervisor.py:433-446`
(`_await_health` asks only the port), `src/shardly/supervisor.py:138-139`
(`running()` is `self._process.poll() is None`), `src/shardly/supervisor.py:230-234`
(`evict` gates on `running()`), `src/shardly/supervisor.py:525-526` (start again
on every request).

**severity** correctness (a model the supervisor no longer tracks keeps 8421, keeps the weights resident, and cannot be unloaded by the thing whose job is unloading)
**confidence** high
**evidence** `start()` spawns and then waits on the *port*:

```python
# supervisor.py:177-180
argv = _supervised_argv(self.cluster, path, self.upstream, mode=mode)
self._process = shell.spawn(argv, log_path=log_path, env=_server_env(self.cluster, mode))
...
# supervisor.py:198-203
if not _await_health(self.upstream, STARTUP_TIMEOUT, self._stopping):
    self._kill()
    raise RuntimeError(...)
return True
```

There is no `_port_free(self.upstream)` precheck anywhere in `start()` (contrast
`pair.start`, which checks `_port_free(cluster.ring_port)` at pair.py:926). If
*something else* already listens on 8421: an earlier supervisor instance's
child, or one whose `Popen` was overwritten: the newly spawned rank 0 dies with
`OSError: [Errno 48] Address already in use` (present twice in
`~/shardly-cluster/logs/supervised.log`, at 13:23:16 and 19:53:01, each followed by
`GET /health … 200` from the *old* server), `_await_health` sees the old
server's 200, and `start()` returns `True` while `self._process` points at a
corpse. `running()` is then `False` (poll() != None), so `evict()` is a no-op
(232) and `_kill()` in a later repair only signals the dead Popen. The foreign
server is never killed and never appears in `self._process`, so it is invisible
to eviction, to `/control stop`, and to `_repair_if_collapsed`'s `running()` gate.

`handle_connection` makes it worse: with `running()` False it calls `start()` on
**every** request (525-526), spawning another doomed process and appending
another traceback per request, while the adopted server answers.

**repro/verification sketch** Bind a dummy HTTP server returning 200 on /health
to 8421 (`python3 -m http.server` plus a tiny handler). Start the supervisor
with any resident model. `start()` returns True; `running()` is False; kill the
dummy and observe the supervisor never learns. Live corroboration of the first
half: the two `Address already in use` tracebacks in `supervised.log` (13:23:16,
19:53:01) each occur while `GET /health` on 8421 answers 200 seconds later: a
spawn that died on a port another server already held. [INFERENCE] that the
supervisor then adopted that server rather than raising: `_await_health` only
asks the port, and the code has no other check that could tell the difference.
A2b supplies the missing half: who the other server is (an orphan left by the
previous supervisor's SIGTERM): so the two together are the full observed
sequence: restart supervisor → orphan still holds 8421 → new child dies on
`Errno 48` → `_await_health` sees the orphan's 200 → orphan is now unmanaged.

---

### A2b: the supervisor installs no SIGTERM handler and spawns its server with `start_new_session=True`, so `launchctl bootout` / `kill` leaves the model server running on 8421 (hypothesis A2, concrete mechanism)
**file:line** `src/shardly/supervisor.py:648-662` (only `KeyboardInterrupt`/`finally`), `src/shardly/shell.py:253-268` (`spawn`, `start_new_session=True` at 265), `src/shardly/launchd.py:397-400` (`_bootout` → SIGTERM), `src/shardly/supervisor.py:198-203` (the health-wait that then adopts it).

**severity** correctness (evict/restart of the supervisor does not unload the model; the weights stay resident and the next supervisor adopts a server it cannot manage)
**confidence** high for the code path; high that it produced the observed bind failures

**evidence** `serve_forever`'s cleanup runs only via `finally` after the accept
loop exits normally or via `KeyboardInterrupt`:

```python
# supervisor.py:648-661
try:
    while not supervisor._stopping.is_set():
        ...
except KeyboardInterrupt:
    pass
finally:
    listener.close()
    supervisor.stop()
```

`grep -n "import signal\|SIGTERM" src/shardly/supervisor.py` → none (only
`agent.py:40,614` installs SIGTERM handling). Python's default SIGTERM action
terminates the process *without* unwinding, so `supervisor.stop()` never runs : 
verified directly: a child with a `try/finally` writing a file, sent
`Popen.terminate()` (SIGTERM), exited `rc=-15` and the `finally` never wrote.
`launchctl bootout`: which `launchd.uninstall`/`install` call (283, 293) : 
sends SIGTERM, and the operator's `kill <pid>` does too. Meanwhile the child was
started detached (`start_new_session=True`, shell.py:265), so it is in its own
session and survives its parent.

The next supervisor instance then spawns a rank 0 that cannot bind 8421. That is
exactly the two `OSError: [Errno 48] Address already in use` tracebacks in
`supervised.log` (13:23:16, 19:53:01), each followed within seconds by
`GET /health … 200`: the orphan answering. `supervisor.log` contains 11
`supervisor on http://…` startup lines, i.e. the supervisor was (re)started ten
times; that is the restart pattern that produces the orphans.

**repro/verification sketch** Start the supervisor, let a model load, then
`kill <supervisor pid>` (SIGTERM). `ps` still shows `mlx_lm.server` and the ssh
holder; `lsof -nP -iTCP:8421 -sTCP:LISTEN` still shows it. Restart the
supervisor: its own child dies on `Errno 48` while `/health` on 8421 answers 200.
Fix shape: install a SIGTERM handler that sets `_stopping` and runs `stop()` (or
`atexit` + signal), and/or kill the process group.

---

### A3: `supervisor_running()` matches on an unanchored regex with `.` wildcards, so unrelated processes are read as a supervisor and `use`/`serve` silently do nothing
**file:line** `src/shardly/pair.py:72` (`SUPERVISOR_PATTERN`), `src/shardly/pair.py:1362-1378`
(`supervisor_running`), `src/shardly/pair.py:1381-1407` (`_supervisor_children`),
consumers `src/shardly/cli.py:708-716` and `:820-822` (hand-off), `:831-846`
(`_hand_to_supervisor`).

**severity** correctness (a wrong `True` turns `shardly use`/`serve` into a silent no-op, and exempts unrelated pids from leak detection)
**confidence** high

**evidence**

```python
# pair.py:72
SUPERVISOR_PATTERN = "shardly.supervisor|shardly.cli supervisor"
```

`pgrep -f` compiles this as a regex, so every `.` matches any character and
there is no anchor. Controlled test (throwaway processes under `/tmp`):

```
$ pgrep -fl "shardly.supervisor|shardly.cli supervisor"
40936 … -m shardly.supervisor --idle 300          # real
51188 vim /x/shardly/supervisor.py 4              # FALSE POSITIVE
51189 tail -f /tmp/shardly/supervisor.log 4       # FALSE POSITIVE
51194 python -m shardly.supervisor 4
51195 python -m shardly.cli supervisor 4
```

and the escaped form `shardly[.]supervisor` matched only the three real
spellings, confirming `.` (not anchoring) is the cause. The false positive is
reachable in ordinary use: `vim src/shardly/supervisor.py`, `grep -rn …
shardly/supervisor`, `tail -f …/supervisor.log`.

False positive consequence: `cmd_use`/`cmd_serve` (cli.py:708, 820) take the
hand-off branch, which calls `_hand_to_supervisor` → `pair.stop()` and
`set_default`, then prints "the supervisor loads it on the next request"
(831-846): while no supervisor exists. The model never starts; the user sees
success. `_supervisor_children` (1387-1407) likewise treats the editor's
children as "owned by the supervisor" and excludes them from leak detection.

False negative: measured and then disproven by the same experiment: the console
entry `shardly supervisor` (`[project.scripts]`, pyproject.toml:39) was
returned by the unescaped pattern (`77239 shardly supervisor --idle 300`),
because the `.` between `shardly` and `supervisor` matches the space. It is
matched *by accident*: escaping the dot alone drops it (`pgrep -f
"shardly[.]supervisor|shardly[.]cli supervisor"` returned only 40936 and
`python -m shardly.cli supervisor`). So the correct fix must add an explicit
console-script alternative; a naive escape would introduce the false negative:
`(^|/)shardly supervisor\b` matched it when added. The false negative is
therefore latent in *any* regex-tightening fix, not present today.

**repro/verification sketch** The pgrep invocations above, run against
throwaway processes: with `vim /x/shardly/supervisor.py`, `tail -f
/tmp/shardly/supervisor.log`, and `exec -a "shardly supervisor --idle 300"
sleep` live, the unescaped pattern returned all three plus the real supervisor;
the escaped form returned only the real supervisor and `python -m
shardly.cli supervisor`. Fix shape: anchor and escape and add the console form,
e.g. `(^|/)(python -m )?shardly[.]supervisor\b|shardly[.]cli supervisor\b|(^|/)shardly supervisor\b`.

---

### A4: every `/health` read of the client port cold-starts the model, so `ps`, `doctor`, `find_leaks` and `media` load 15.7 GiB as a side effect; and `find_leaks`' early return hides orphans whenever the upstream is unhealthy
**file:line** `src/shardly/supervisor.py:510-529` (all non-control requests go
through `start()`), `src/shardly/supervisor.py:198-203` + `:427` (`start`
returns as soon as the *upstream* answers `/health`, which upstream answers
before the weights load), `src/shardly/api.py:98-104` (`healthy` → client port),
`src/shardly/pair.py:1273-1285` (`status` → `healthy`), `src/shardly/pair.py:1491-1496`
(`find_leaks` early return), `src/shardly/cli.py:435-441`, `:478`, `:1197-1200`,
`src/shardly/media.py:187-195`.

**severity** correctness (a "read" probe loads a 15.7 GiB model: the supervisor exists to avoid exactly that: and a leak check that is supposed to be diagnostic starts the thing it is checking for)
**confidence** high for the cold start (code path is unconditional); high for the early return

**evidence** `handle_connection` treats `/health` like any other proxied request:

```python
# supervisor.py:510-529
if control.is_control_request(path):
    ...
    return
supervisor.idle.begin()
try:
    if not supervisor.running():
        supervisor.start()
    status, response_headers, payload = forward(...)
```

There is no exemption for `GET /health` (or `/v1/models`, which `ps` also uses
via `_served_model_name`). So `api.healthy(cluster)`: the "is rank 0 answering
HTTP?" probe used by `pair.status`, `find_leaks`, `doctor`, `media`: is a
**start** trigger whenever the supervisor is up and idle. Worse, the caller's
timeout is shorter than a cold load: `api.healthy` uses `timeout=2.0`
(`api.py:98`), and `pair.status`/`find_leaks`/`doctor` all go through it. The
request thread therefore aborts after 2 s and the caller reads "not serving"
while `handle_connection` keeps running `start()` and loads 15.7 GiB in the
background: the probe reports the opposite of the state it causes.

`start()` returns as soon as `_await_health` sees 200 on the upstream, and
`mlx_lm.server` creates `/health` before the weights finish loading (the `api.py`
module docstring: "`/health` answers 200 before the weights finish loading"). So
`start()` itself returns in seconds of the spawn while the machine begins a
multi-minute cold load, and the client's proxied request is then forwarded to a
server that answers `/health` 200 before its weights are ready. The log's
`Starting httpd` followed by five `GET /health` in one second (20:24:22) is
`_await_health`'s 0.5 s poll loop, i.e. the startup path itself.

For `find_leaks` specifically, the early return is still a defect, just for the
other state:

```python
# pair.py:1491-1496
if supervisor_running():
    if not api.healthy(cluster):
        return leaks          # []: never looks at local server pids
```

If the supervisor's child is alive but unhealthy (the collapse shape the repair
path exists for, or a 503 from a half-formed ring), `find_leaks` returns `[]`
without listing orphaned rank-0 processes. The docstring at 1480-1487 says this
early return was removed because it hid a second rank 0; it was only narrowed to
`and not healthy`.

Second, smaller instance of the same gating: in the unsupervised branch,
`serving = api.healthy(cluster)` gates *all* leak reporting (1506-1523). A
healthy server plus a second orphan reports "none leaked".

**repro/verification sketch** With the supervisor up and no model loaded,
`curl -s http://127.0.0.1:8420/health` and then watch `supervised.log` for
`Starting httpd` plus a multi-minute prompt-processing run; `ps` shows a new
`mlx_lm.server`. `shardly ps` does the same (`pair.status` → `api.healthy`), so
merely inspecting an idle pair loads the model. For the leak half, SIGSTOP the
upstream (health 503) with a stray local server present and call `find_leaks`:
`[]`. Fix shape: special-case `GET /health` (and `/v1/models`) to answer from
`self.running()` without starting, and make leak detection ask the process
table, not the API.

---

### A5: `kill_leaks` kills by blanket pattern plus a peer kill, not by the pids it reported, so a live supervised pair can be torn down for one local orphan
**file:line** `src/shardly/pair.py:1528-1536` (`kill_leaks`),
`src/shardly/pair.py:1497-1500` (own child excluded from the list),
`src/shardly/shell.py:389-391` (`peer_kill`), callers `src/shardly/cli.py:707`,
`:819`, `:864-865`, `:1244-1248`.

**severity** correctness (a healthy model and its peer rank 1 are killed without being reported; an in-flight request is lost)
**confidence** high

**evidence**

```python
# pair.py:1530-1536
shell = shell or Shell(cluster)
leaks = find_leaks(cluster, shell=shell)
if not leaks:
    return []
shell.local(["pkill", "-9", "-f", SERVER_PATTERN])
shell.peer_kill()
return leaks
```

The pids in `leaks` are never used. In the supervised branch, `find_leaks`
deliberately excludes the supervisor's own server (`if pid in own: continue`,
1499-1500) and returns only the orphan: then `kill_leaks` runs
`pkill -9 -f SERVER_PATTERN`, which matches **every** `mlx_lm.server`, the
supervisor's healthy child included, and `peer_kill()` kills the peer's rank 1
even though the leak was purely local. `_report_and_clear_leaks` runs this
before `use`/`serve` (cli.py:707, 819) and reports "cleared 1 leaked server"
while two healthy processes died.

**repro/verification sketch** With the supervisor running a healthy pair, spawn
a second local `mlx_lm.server` (or just let one linger). `find_leaks` → one
orphan; `kill_leaks` → the supervisor's child and the peer rank 1 are gone too
(check `ps -Ao ppid=` before/after and the ssh holder's disappearance).

---

### A6: TOCTOU in `_repair_if_collapsed`: `in_flight` is sampled once, then a request arriving during the 10 s probe is read as "hung", and the pair is killed
**file:line** `src/shardly/supervisor.py:286-298`, `src/shardly/pair.py:1234-1260`
(`expect_idle` turns a timeout into `True`), `src/shardly/supervisor.py:223-228`
(the kill that follows).

**severity** correctness (a healthy pair and an in-flight generation are destroyed)
**confidence** medium-high (the race is real; its width is the probe's 10 s window, which is exactly when a real turn is most likely to be slow)

**evidence**

```python
# supervisor.py:286-298
with self.idle.lock:
    busy = bool(self.idle.in_flight)
if busy:
    return
from .pair import is_wedged

if _healthy_once(self.upstream) and not is_wedged(
    self.cluster, probe_timeout=REPAIR_PROBE_TIMEOUT, expect_idle=True
):
    return
try:
    self._kill()
    self.start()
```

The lock is released before the probe. If a client request begins after the
`busy` read and before/during the probe, the probe queues behind it (the server
is single-request), times out at 10 s, and `is_wedged(expect_idle=True)` returns
`True`: "a server that has taken a request and produced no token in
`probe_timeout` with nothing else in flight" (pair.py:1255-1260): even though
there *is* something in flight. `_kill()` then tears both ranks down mid-turn.

**repro/verification sketch** `_healthy_once`→True, `is_wedged`→True (stubbed)
with `in_flight` incremented between the two: the unit test at
tests/unit/test_core.py:1451 asserts "must not probe mid-turn", but only for the
case where `in_flight` was already >0 when sampled. Add the interleaving: sample
0, `idle.begin()` from a second thread, probe times out → `_kill` is called.
Fix shape: hold `idle.lock` (or a separate repair lock) across sample-*and*-act,
or re-check `in_flight` after a failed probe before killing.

---

### A7: a wedged *single-Mac* model is never repaired
**file:line** `src/shardly/supervisor.py:281-282` (`self._mode != "shard"` gate),
`src/shardly/supervisor.py:240-260` (the loop), `src/shardly/config.py:267-268`
(the documented "generation thread died → 404 until restarted").

**severity** correctness (the repair path is the only automatic recovery; a one-Mac install has none)
**confidence** high

**evidence**

```python
# supervisor.py:281-282
if not self.running() or self._mode != "shard":
    return
```

`_repair_if_collapsed` is the only thing that restarts a live-but-unusable
server. The shard gate excludes `single`, yet `mlx_lm.server` dies the same way
in single mode: the project documents it at config.py:267-268 ("`mlx_lm.server`
kills its generation thread on an over-window prompt and then answers 404
'generation thread died' until the pair restarts"). A single-Mac model in that
state is left serving 404s until the idle timer fires (which, per A1, may be
never).

**repro/verification sketch** Force `_mode = "single"` and stub
`is_wedged → True`; `_repair_if_collapsed` returns without killing. Compare a
sharded instance, which kills and restarts. The `running()` half of the gate is
justified; the `_mode` half is not.

---

### A8: `_read_request` trusts `Content-Length` with no size cap
**file:line** `src/shardly/supervisor.py:565-577` (header cap only at 552-553),
`src/shardly/supervisor.py:642-646` (non-loopback bind is a supported option).

**severity** security (memory exhaustion on the unauthenticated client port)
**confidence** medium (needs a client that sends/holds a large body; loopback-only by default)

**evidence** the 10 MB guard applies to the *header* only:

```python
# supervisor.py:552-553
if len(data) > 10 * 1024 * 1024:
    return None
...
# supervisor.py:565-577
length = int(headers.get("Content-Length") or 0)
...
body = rest
while len(body) < length:
    chunk = conn.recv(CHUNK)
    ...
    body += chunk
return method, path, headers, body[:length]
```

Nothing bounds `length`. `Content-Length: 5000000000` drives `body` toward 5 GB
(and `body += chunk` is O(n²) in copies). The 30 s socket timeout (545) is an
*idle* timeout, so a slow-drip client keeps the read alive. `--host 0.0.0.0` is
documented as an explicit option (supervisor.py:617-623, cli.py:1759-1765), and
that endpoint carries no authentication. Secondary: a negative `Content-Length`
makes `body[:-5]` truncate a valid body, and chunked requests
(`Transfer-Encoding: chunked`, no `Content-Length`) are silently forwarded with
an empty body because `length` is 0.

**repro/verification sketch** `nc 127.0.0.1 8420` and send
`POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2000000000\r\n\r\n` then a
slow stream; watch RSS grow (`top -pid <supervisor>`). Fix shape: cap `length`
at a stated maximum and answer 413.

---

### A9: `launchd._launchctl` runs without a timeout
**file:line** `src/shardly/launchd.py:402-422`; callers `:284` (`bootstrap`),
`:299` (`print`), `:397-400` (`bootout`).

**severity** usability (a hung `launchctl` hangs `doctor`, `autostart status/install`, `agent status/install` indefinitely)
**confidence** medium-low

**evidence** `subprocess.run(["launchctl", *args], capture_output=capture_text,
text=capture_text, check=False)`: no `timeout=`. The module explicitly handles
`FileNotFoundError` so a non-macOS box degrades to a returncode, but a launchd
that is slow or wedged (a known failure mode while the job database is being
rebuilt) blocks the whole CLI. Every other external call in these four files is
bounded (`Shell.local`/`remote`, `swap_used_fraction` 5 s,
`_interface_address` 10 s, `_listening_pids` has no timeout but lsof on the
local socket table answers in 0.03 s measured today).

**repro/verification sketch** None needed beyond reading; a `timeout=` of a few
seconds returning `CompletedProcess(..., 124, ...)` matches `Shell.local`'s
existing convention.

---

### A10: `weights_bytes` returns 0 on any `OSError` mid-walk, inverting the single/shard decision
**file:line** `src/shardly/pair.py:385-391`, used by `fit_report` (`:421`)
and `_serving_mode` (`:1067`, decision at `:1089-1090`); the supervisor calls
`_serving_mode` at `supervisor.py:412-421`.

**severity** correctness (a model that fits one Mac is sharded because one file under it was unreadable)
**confidence** medium

**evidence**

```python
# pair.py:385-391
total = 0
try:
    for entry in Path(model_path).rglob("*.safetensors"):
        total += entry.stat().st_size
except OSError:
    return 0
return total
```

One permission-denied file anywhere in the tree discards the whole (possibly
correct) accumulated total and reports 0 bytes. `fit_report` then returns
`"fits": bool(weights and budget and weights <= budget)` → False, and
`_serving_mode(path, "")` (`:1089-1090`: `if not fits_one_mac(model_path): return
"shard"`) decides to shard a model that fits. `weights_bytes`'s own docstring
says a 0-byte answer "inverts 'does not fit' into 'fits trivially'"; the reverse
inversion (shard when it fits) is the one that costs the user a second Mac and
a slower pair.

**repro/verification sketch** Make one `*.safetensors` under a model dir
unreadable (`chmod 000`, as a non-owner) and call
`fit_report(path)["fits"]` → False with `weights_gib: 0.0` while the rest of the
tree is fine. Fix shape: `continue` on per-entry `OSError` and keep `total`; only
return 0 when nothing could be stat'ed.

---

### A11: `peer_kill` reports "gone" when it merely cannot ask
**file:line** `src/shardly/pair.py:230-244`, `src/shardly/shell.py:366-387`
(`peer_running` returns False when the agent cannot answer).

**severity** usability (a false "rank 1 is gone" hides a live peer process)
**confidence** high (behaviour is documented and deliberate in `peer_running`, but the docstring of `peer_kill` promises verified death)

**evidence**

```python
# pair.py:237-244
shell.peer_kill()
for _ in range(10):
    if not shell.peer_running():
        return True
    time.sleep(0.5)
shell.remote(f"pkill -9 -f {shlex.quote(SERVER_PATTERN)} 2>/dev/null || true", timeout=30)
return not shell.peer_running()
```

`peer_running` returns False for "no answer" (shell.py:384-387), so an
unreachable agent makes the first loop return `True` on the first iteration,
without ever running the ssh fallback at 243. The function's contract is
"True when it is gone afterwards" (231) and the docstring insists on
verification (`pkill` exit 0 ≠ dead). Callers currently ignore the value
(`pair.stop` at 152, `kill_leaks` at 1535), so the impact is latent: but it is
the same "probe answers one question, callers read another" class the file's
docstrings are built around.

**repro/verification sketch** Point `SHARDLY_PEER` at an unreachable host with the
token file present; `pair.peer_kill()` returns True in ~0 s while the peer's
rank 1 (if it exists) is untouched.

---

### A12: `_state_command` takes `head -1` of `pgrep`, which can be the local ssh wrapper rather than the server
**file:line** `src/shardly/pair.py:170-185` (`pgrep -f … | head -1`),
`:200-208` (`local_state`), `src/shardly/agent.py:299-300` (`/state` uses
`local_state`).

**severity** usability (a wrong pid/model is reported as this Mac's rank 1)
**confidence** high for the code path (reproduced); latent in production today because the agent's `/state` runs on the peer, where no wrapper exists

**evidence** `SERVER_PATTERN` matches the ssh holder (`ssh … exec env … python -m
mlx_lm.server … --model …`), verifiably:

```
$ pgrep -f "mlx_lm.server|shardly.server_shim"
40538 … -m mlx_lm.server …        # real
41054 … -m mlx_lm.server …        # real
41076 ssh -o BatchMode=yes … python -m mlx_lm.server … --model …   # wrapper
```

`_state_command` picks `head -1`, then `ps -o args= -p "$p" | tr " " "\n" | grep
-A1 -- --model | tail -1`. Reproduced: with **only** a wrapper-style process
live (`exec -a "ssh -o BatchMode=yes host exec env python -m mlx_lm.server
--model /fake/ONLYWRAPPER"`), `pair.local_state()` returned
`{'running': True, 'pid': '81393', 'model': '/fake/ONLYWRAPPER'}`: a live
"server" that is an ssh client. With both live it happened to pick the real
server (pgrep order is ascending pid), so the failure is load-order dependent,
not impossible. `_local_server_pids` (1410-1442) already solved this by
filtering on `comm`; `_state_command` did not.

**repro/verification sketch** Kill the local rank 0 leaving its ssh holder
(observed at 20:21: the pid list contained only the ssh holder), then run
`pair.local_state()`: `running=yes`, `pid=<ssh pid>`, `model=<peer model>`.

---

### A13: `live_ranks`/`local_running` count the ssh holder as "this Mac has a server"
**file:line** `src/shardly/pair.py:1288-1296`, `src/shardly/shell.py:109-134`;
consumers `src/shardly/cli.py:784`, `src/shardly/sync.py:281`,
`src/shardly/media.py:187-195`.

**severity** usability (one-shots and prune refuse, and `media` claims "a stopped pair still holds memory", on a Mac whose only matching process is an ssh client holding no weights)
**confidence** high (reproduced)

**evidence** `live_ranks` = `local_running(shell, SERVER_PATTERN)`: a bare
`pgrep -f`, no `comm` filter (contrast `_local_server_pids` at 1433). Measured
today:

```
$ pgrep -f "mlx_lm.server|shardly.server_shim"
40538, 41054, 41076
$ ps -o comm= -p 41076
ssh
```

so `live_ranks()[0]` is True because of an `ssh` process. Reproduced with only a
wrapper-style process live: `pair.local_running(shell, "mlx_lm.server")` →
`True`, `pair.live_ranks()` → `(True, True)`. `media._refuse_while_serving`
then prints "a stopped pair still holds memory" (media.py:194) with no weights
resident, and `sync.prune_peer` refuses to prune (sync.py:281-283). These are
wrong *decisions* driven by a probe that measures "a command line mentions
mlx_lm.server", not "a server is resident": the plan's known-bad item 5.

**repro/verification sketch** Kill the rank 0 whose ssh holder is running (or
start one manually: `ssh host 'exec … python -m mlx_lm.server …'`), then
`pair.live_ranks()` → `(True, …)` with `ps` showing only `ssh` for the local
pid. Fix shape: reuse `_local_server_pids`' comm filter.

---

## DISPROVEN (negative results)

### Hypothesis A1 (narrow form: the `ps` RSS / `footprint` probe drives a decision in these four files): DISPROVEN
No `rss`, `footprint`, or `ps -o rss` parsing exists in `pair.py`, `supervisor.py`,
`launchd.py`, or `shell.py` (`grep -n "rss\|footprint"` → none). The unified-memory
misreading is real but lives on the reporting path owned by Groups C (models/omp/cli),
not here. The *pgrep-wrapper* half of A1 is real and recorded as A12/A13.

### Hypothesis A2 (narrow form: `terminate()`/`kill()` silently fails, so `evict` reports evicted while the process lives): DISPROVEN
`Popen.terminate()` on a child that has already exited but not been reaped does
not raise and `poll()` already reports the exit code (verified with a throwaway
child: `terminate()` → no error, `poll() == 0`). `process.wait(timeout=20)` then
`kill()`/`wait(10)` (supervisor.py:223-228) genuinely kills the tracked pid. The
surviving-server case is real but arrives through the *untracked foreign
listener* path recorded as A2 above, not through a failing signal.

### Hypothesis A3 (narrow form: `kill_leaks` kills a *serving* process in the unsupervised branch): DISPROVEN
When the unsupervised branch sees `serving = api.healthy(cluster)` True it appends
no local leaks (pair.py:1506-1514), so `kill_leaks` hits `if not leaks: return []`
(1532-1533) and sends no signal. The wrong-kill requires the *supervised* branch,
recorded as A5.

### Hypothesis A3 (narrow form: `_local_server_pids`' `"python" not in comm` filter drops the packed runtime): DISPROVEN
A console-script executable run directly is still `comm = …/Python` (tested: a
shebang script's `ps -o comm=` is the interpreter path). `lamq serve` and
`python -m runtime_mlx serve` both report a python comm, and `SERVER_PATTERN`
already includes `runtime_mlx serve|bin/lamq serve` (config.py:288), so the filter
does not hide a real packed server.

### Hypothesis A4 (narrow form: `_repair_if_collapsed` restarts a *healthy* rank because `_healthy_once` samples only once): DISPROVEN
`_healthy_once` (5 s) plus a real one-token completion with a 10 s budget is 12×
the measured 0.55–0.83 s TTFT (supervisor.py:66-71) and the code requires both to
succeed before returning early; the health branch itself does not produce a false
"hung". A healthy pair can still be restarted, but only via the busy TOCTOU
recorded as A6.

### Hypothesis A5 (narrow form: `should_evict` can observe `in_flight == 0` while a request is being served): DISPROVEN
`Idle.begin()` is called in the same handler thread, before `start()`/`forward`,
and both `begin`/`end` and `should_evict` take `self.lock` (supervisor.py:85-107,
523, 538). There is no interleaving in which `should_evict` sees 0 while a
request that already reached `begin()` is proxying. The request *loss* in A6 and
the pinning in A1 are different mechanisms; the counter itself is sound.

### Hypothesis A6 (narrow form: a timeout is applied where the kernel blocks past it): DISPROVEN
`subprocess.run(timeout=1)` under CPython 3.12 (the serving interpreter) against
`/bin/sh -c 'sleep 6 & echo started'` raised `TimeoutExpired` at 1.01 s: the
pipe-holding grandchild does **not** extend the timeout (with the grandchild's
stdout redirected, it returns in 0.02 s). So `Shell.local`'s timeout bounds the
call. (It does leave the grandchild running; no caller in these files uses
`sh -c` with backgrounding, so that is not a finding here.)

### Hypothesis A6 (narrow form: the model spawn itself lacks a timeout): DISPROVEN
`Shell.spawn` and `remote_detached` are `Popen` without `wait()` by design
(shell.py:253-317); every *wait* that follows has a deadline
(`_await_health`/`_await_listener` with `time.monotonic()` deadlines,
`STARTUP_TIMEOUT`, `READY_TIMEOUT`). The missing timeout is in `launchctl`
(A9), not in the model spawn.

### Historical bug check: `SUPERVISOR_PATTERN` missing a supervisor spelling: DISPROVEN for the two spellings it names
The live launchd job runs `python -m shardly.supervisor --idle 300`
(`launchctl print` output), which the pattern matches (verified: pid 40936), and
`python -m shardly.cli supervisor` matches directly. The console script
`shardly supervisor` is also matched, but only by accident: the `.` wildcard
matches the space. The real defect in this predicate is the unanchored dot
(recorded as A3), not a missing alternative.
