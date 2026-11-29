# Node agent — group D review (`8ef227c`, MLXS-17)

Three reviewers in parallel: code-reviewer, architect-reviewer, python-pro.
Controller-verified after the last edit: **633 passed** (`pytest tests/unit -q`, 103 s)
and `ruff check src tests` clean.

Pre-edit gates: `cli.py` was the worst-scoring large file at **5.69/10, 1035 NLOC,
CCN 18** — which is why the structure constraint was to put the command group in a
new module rather than grow it. `agentclient.command` was flagged for branching and
deliberately left alone: group D is a caller, not its owner.

## BLOCKING (all three reproduced or verified before fixing)

### D1 — `agent token` certified a token the daemon refused

Three copies of the token-validity policy existed (`agent._Token.load`,
`launchd.ensure_token`, and the new `agentcli._token`), and the new one had already
diverged. Reproduced:

```
empty agent.token, mode 0600
  mlxshard agent token  -> "token: …/agent.token (0o600)", rc 0     # certified GOOD
  agent._Token().load() -> False, reason "… is empty"              # daemon REFUSES
```

A diagnostic verb certifying a token that makes the daemon exit 2 is the worst
possible answer from it. Now one predicate, `launchd.token_state(path) -> (code,
reason)` with `token_problem()` as its boolean face, serving all three sites. After
the fix the same input answers:

```
token: …/agent.token (0o600) — the daemon would refuse it: … is empty    rc 1
```

### D2 — doctor used the token as the "installed" marker, contradicting its own docstring

`agentcli`'s module docstring argues at length that the token survives `uninstall`
and a failed bootstrap, so it is *not* the installation marker — then the doctor path
short-circuited on `AGENT_TOKEN_FILE.is_file()` and returned 0 ("not installed here").
With a plist present, launchd loaded, and the token deleted, every request 401s, the
daemon exits 2, and doctor reported no problem. Found **independently by two
reviewers** (python BLOCKING 2, architect B-D1), which is what made it a confirmed
defect rather than an opinion.

Now: absence of **both** plist and token is the single-Mac OK state; a plist with no
token is a real fault (`the daemon refuses to start; fix: mlxshard agent install`).

### D3 — the "wrote it but launchd refused" diagnostic was duplicated

`cli.py` (autostart) and `agentcli.py` (agent install) printed the same sentence with
the same remedy, differing only in noun — and it is the logic that decides two
independent install commands' exit codes. Now one `install_result(installed, subject,
fix)`. The autostart branch had **no test at all** (grep found no `cmd_autostart`
caller), so deleting it passed green; `TestAutostartSharesTheInstallPolicy` now covers
both branches.

## A user-facing falsehood, removed

`agent uninstall` told the operator *"the peer's copy stays valid; delete the file to
revoke it"*, and `ensure_token`'s docstring said *"`sync` mirrors it to the peer"*.
`sync.py` contains **zero** token code — logged in the group C review, owned by
MLXS-20, and now rewritten into user-facing output by this commit. Reworded to what is
true today: the token is kept so a reinstall does not invalidate this Mac's token; the
peer does **not** yet have a copy (MLXS-20). Pinned by a test asserting the old phrase
is absent.

## SHOULD-FIX, all landed

| # | item |
|---|---|
| 4 | `Installed(plist, loaded: bool, error: str = "")` admitted the contradictory `Installed(plist, False, "")`; now `error: str | None = None` plus a `loaded` property, so it is unconstructable. |
| 5 | agentcli's numpydoc documented four parameters that do not exist; now documents the single `action`. |
| 6 | The action list was stated twice (Typer `Literal`, dispatch dict). One `ACTIONS` tuple builds both. |
| 7 | `idle: int = 300` hardcoded twice while `DEFAULT_IDLE_SECONDS` owns it; now the constant. |
| 8 | `except OSError` collapsed `EACCES`/`ENOTDIR` into "not created yet"; `FileNotFoundError` is now distinct. |
| 9 | `install` could traceback on an unwritable plist/log dir; `OSError` caught and reported. |
| 10 | `_launchctl`'s "never fatal" was false when `launchctl` is absent; it now synthesises `returncode=127` + stderr so doctor names it instead of mislabelling "not loaded". |
| 11 | `_service_root()` was a fourth spelling of the package root; now `config.REPO_ROOT / "src"`. |
| 12 | `agent status` printed `up ?s` for a version-less agent; now renders cleanly without `version`. |
| 13 | Unknown action raised `KeyError` for a library caller; now `EXIT_USAGE`. `_uninstall` says "already absent" when the plist was gone. |

## Structure

`cli.py` **1350 → 1379 (+29)** = the registration wrapper, the `_check_agent` delegate,
and factory calls *replacing* two duplicated derivations. Every action and both state
machines live in `agentcli.py` (242 lines). The keep-or-split decision was: **the split
is made, not deferred.**

| module | role |
|---|---|
| `cli.py` | app surface, thin |
| `agentcli.py` | agent verbs, doctor line, service factories |
| `launchd.py` | launchctl mechanics |
| `agentclient.py` | the wire |

## One step from usable?

**Single Mac: yes.** install / status / doctor / shutdown / token all behave as
specified, and no false success is possible.

**Cross-Mac: no** — and it is owned. `sync` has no token code, so the peer has no token
and every cross-machine read is 401 by design (MLXS-20). The supervisor split is
MLXS-18, untouched by this commit.

## Filed, because nobody owned them

**MLXS-21** — (1) pin `agentclient`'s import set with a five-line test: the
"no import cycle" guard is prose only, recommended twice and written neither time; (2)
unify the repo-root derivation — `config.REPO_ROOT`, `agentcli._service_root()` and
`pair.py:968` were three spellings of the same thing, and `pair.py`'s is misnamed
`repo_root`.

## Judged, not changed

- `supervisor_service()` living in `agentcli.py` is misplaced by name, not by harm. Move
  it (and possibly `agent_service`) into `launchd.py` when group E reskins the
  supervisor — do not move it twice.
- `launchd.status` returns a bare `tuple[bool, str]` beside the new named dataclass. Fold
  into a named pair when E next touches the file.
- `Installed` as a return value rather than a raised error is the right shape: a refused
  bootstrap is partial success with recoverable state, and the caller needs the plist
  path to say so.
