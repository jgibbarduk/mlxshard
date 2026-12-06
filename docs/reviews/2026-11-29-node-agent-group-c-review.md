# Node agent — group C review (`38a29d2`, MLXS-16)

Four reviewers in parallel: code-reviewer, architect-reviewer, security-reviewer,
python-pro. Controller-verified baseline: **591 passed** (`pytest tests/unit -q`) and
`ruff check src tests` clean, run after the commit — not taken from the report.

`test_launchd.py` is 22 tests in **0.03 s**; the suite's 245 s wall time came from
machine load, not new tests.

## BLOCKING

### C-sec: `_tmp_file` follows a pre-planted symlink — token disclosure

`store._tmp_file` opened its temp at a **predictable per-pid name** with no
`O_NOFOLLOW`/`O_EXCL`:

```python
tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
```

Reproduced by the controller against this commit:

```
victim.txt = "IMPORTANT DATA"
agent.token.<pid>.tmp -> symlink victim.txt      # pre-planted by a local attacker
store.write_bytes_atomic(agent.token, b"secret-token", 0o600)
=> victim.txt now contains 'secret-token'        # truncated THROUGH the symlink
=> and agent.token was written as well
```

This is worse than data loss: an attacker who presets that path makes the installer
**write the bearer token into a file they can read**. Fix goes in `_tmp_file` — the
one writer every atomic write passes through — using `tempfile.mkstemp` (random name
plus `O_EXCL`), `O_NOFOLLOW`, `fchmod` after open, the existing fsync/replace/dir-fsync
sequence, and an `unlink` of the temp on any exception.

### C-python: the LaunchAgents path is derived twice

`launchd.py:39` has `PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"`
and `launchd.py:257` has `_launch_agents()` returning the same directory.
`supervisor()` uses the **frozen** constant; `agent()` uses the **call-time** helper.
One path, two spellings, two resolution policies — and the supervisor's path silently
ignores a test that redirects `_launch_agents()`. The owner's DRY rule names a second
copy of a constant as blocking. Fix: both services build from `_launch_agents()`; the
golden pin proves the bytes are unchanged.

## SHOULD-FIX

| # | item | source |
|---|---|---|
| 1 | `launchd.py:176` and `config.py` docstrings claim "an empty peer creates no file"; `set_peer("")` **does** create `{}` at 0600 and rewrites it every install. | code, python |
| 2 | `store.py:145-153` `_write_bytes_locked`'s docstring says `ensure_token` "cannot re-enter the non-reentrant flock", but `_locked` is now reentrant and `ensure_token` calls `write_bytes_atomic`. Two adjacent docstrings assert opposite mechanisms. | python |
| 3 | `launchd.py` `_launchctl` defaults `capture_text=False`, so `launchctl bootstrap` **dumps its output** where it used to be captured — a CLI regression in `autostart install`. | python |
| 4 | The reentrancy test's failure mode is a **hang**, not a red test (no `pytest-timeout`). Add a guard and a different-path nesting case. | python |
| 5 | "Two concurrent installs mint one token" is asserted in three docstrings and tested by nothing. A regression hoisting generation out of the critical section passes green. | code |
| 6 | `set_peer` on a corrupt `config.json` silently overwrites it with `{}` (inherited `read_json` behaviour, but this is the first writer to persist CLUSTER state through it). | python |
| 7 | `sync.py:393-396` tells the user to run `agent install`, which does not exist until group D — instructions pointing at a hole. | code |
| 8 | No CLI entry point yet: `install_agent()` has zero callers outside tests, so no real machine mints a token. **Correct for this ticket** (D owns cli.py) but must be stated on the board, not implied by the commit message. | code |

## Verified sound — do not re-litigate

- **Supervisor byte-identity is real.** Independently reconstructed from
  `git show 38a29d2~1:src/mlxshard/launchd.py` (that commit predates the rename) and diffed against
  `render(supervisor(...))`: identical, including paths with spaces. The golden in
  `test_launchd.py` matches the *old* renderer's output, so it is meaningful, not
  hand-written.
- `plistlib.dumps` defaults `sort_keys=True`, so byte-identity does **not** depend on
  dict insertion order.
- `SHARDLY_PEER` has no route into either plist; pinned by test.
- `ensure_token`'s critical section **blocks across threads** (event-ordered test) and
  collapses relative/absolute spellings via `Path.resolve()`. 12 threads → one token.
- No `_locked` caller can deadlock; every one goes through the same reentrant door.
- `sweep_stale` cannot touch a deliberate service (refuses the current supervisor and
  agent labels, including not booting them out).
- `TokenRefused` names both remediations and the path.
- No zero-length token can publish (`_write_all` raises; temp unlinked on raise).

## Judged, not fixed

**`config.py` 653 lines / ~336 NLOC.** All four reviewers judged KEEP honest. The 300
line was crossed *before* this commit (`set_peer` is ~15 NLOC beside the reader it must
agree with). One module owning `CLUSTER_CONFIG`'s reader, writer and precedence rule is
the DRY answer; splitting now would scatter that rule across an import boundary. Two
reviewers independently named the real bloat: the 60-line `_PROBE_BODY` subprocess
source string at `config.py:533-592` — a future split should lift *that*, not the
config reader/writer pair. Split when `config.json` gains its second key.

**Cross-Mac token distribution is owned by nobody.** The plan's Auth section says the
token is "copied to the peer by `sync`"; `sync.py` contains **zero** token code
(verified: `grep -c token src/shardly/sync.py` → 0). Until that lands, doctor's
cross-machine probe reads 401 by design. Routed to group D.

## Carried to group D

- `install_agent` is the single entry point and does every side effect in order
  (sweep → token → peer → plist). D must **call it**, not sequence the steps.
- `installed()` (token file exists) is **not** a sufficient "installed here" verdict
  after `agent uninstall` or a failed bootstrap — combine with `launchd.status`.
- `install()` ignores `bootstrap`'s return code, so `agent install` can print
  "installed" with nothing loaded. Surface it.
- The repo/python derivation will repeat across CLI sites; add one factory.
- Route the missing `sync`-copies-token step, or doctor will report 401 by design.

## Resolution (commit `c977688`)

**Controller-verified after the last edit: 599 passed** (`pytest tests/unit -q`, 110 s)
and `ruff check src tests` clean.

| item | outcome |
|---|---|
| Temp-symlink disclosure | `tempfile.mkstemp` (random name, `O_EXCL`) + `fchmod` immediately after; temp unlinked on any exception. **The exploit was re-run against the fix: victim untouched, token written at 0600.** |
| Duplicated LaunchAgents path | `supervisor()` uses `_launch_agents()`; module `PLIST` deleted (only `PLIST_MODE` survives). |
| Reentrancy keyed on path | keyed on `os.fstat(...).st_ino`, per thread. |
| `sweep_stale` blacklist | now `SWEEPABLE_LABELS = frozenset({LEGACY_AGENT_LABEL})` — allowlist. |
| False "no file created" docstring | `set_peer` skipped when peer empty **and** file absent; test pins it. |
| Contradictory lock docstrings | rewritten to describe the actual reentrant call path. |
| `launchctl` capture regression | `capture_text` defaults `True`. |
| Reentrancy test could hang | `_run_with_timeout` helper + a different-path nesting case. |
| Concurrent-token untested | two barrier-synchronised threads, same bytes observed. |
| Corrupt `config.json` overwritten | `_UNREADABLE` sentinel; refuses rather than clobbers. |
| `keep_alive: object` | `bool | dict[str, bool]`, with `__hash__` over `label`. |
| `sync` names a missing command | reworded to something true today. |

### On the CLI gap (code reviewer's C1)

Correctly **not** fixed here: group D (MLXS-17) owns `cli.py`, and the dispatch said so.
What mattered was honesty, and that landed — `install_agent`'s docstring now states it
is a library entry point with no CLI caller, and the ticket records the same so the
board does not read as "install works end to end".

### Verdict

Group C is closed. The launchd layer is one renderer with two policies, the supervisor
plist is provably byte-identical, the token lifecycle is atomic and tested under
concurrency, and the writer every atomic write passes through is now symlink-safe.
The one genuinely dangerous finding of this feature — a local attacker redirecting the
bearer token through a pre-planted symlink — is closed and pinned by the test that
reproduces it.
