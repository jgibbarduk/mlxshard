# Node agent — Phase 3 final review (`7402ab9..HEAD`)

Full diff: 11 commits at the time of dispatch, **+5463/−267, 27 files, 3 subsystems**.
Four reviewers in parallel: architect-reviewer, code-reviewer, content-quality-editor,
security-reviewer — each reading the *whole* diff, not one group's slice.

Controller-verified at close: **670 passed** (`pytest tests/unit -q`, 120 s) and
`ruff check src tests` clean, run after the last edit.

repowise: `risk 7402ab9..HEAD` = **98th percentile by size**, no bug-fix history,
"range contains a fix" (the branch carries its own security fix). Full-surface health
**8.52/10**; worst file is pre-existing `cli.py` at 4.91 (1057 NLOC, CCN 18). New
modules: `control.py` 9.23 (75 NLOC), `agentcli.py` 9.23 (237), `agent.py` 8.31 (467).

## What this pass found that no per-group review could

Every finding below is a **cross-group** defect: each group made a locally-correct
decision, and the failure is in the seam between two of them.

### BL1 — the CLI leg of the lifecycle verbs had a 5-second budget

Group E derived honest budgets for the **agent→supervisor** leg
(`START_BUDGET ≈ 660 s`, `STOP_BUDGET ≈ 181 s`) precisely so a timeout could not be
mistaken for absence. The CLI leg — `agentcli._lifecycle` →
`agentclient.command("start", method="POST")` — passed **no timeout**, so `timeout_for`
fell through to `DEFAULT_PROBE_BUDGET = 5.0`.

A cold load is 4–18 s at best and a sharded start ~660 s worst case. So
`shardly agent start` timed out at 5 s, printed `unreachable: no answer within 5s`, and
exited FAIL — **while the model came up 30–600 s later.** Group D's contract ("the exit
code follows the RESULT") was contradicted, and the misdiagnosis E's budgets existed to
prevent was reintroduced on the leg E did not own.

The suite could not see it: `test_agentcli` stubs `agentclient.command` outright, and
the budget test pins the agent leg only. No test called `command("start")` *without* a
timeout — which is exactly what the CLI does.

### BL2 — the data plane could bind the LAN

`_supervised_argv` rewrote `--port` to the private upstream but left `--host` alone, and
the argv comes from `rank0_command`/`packed.serve_argv` with `--host API_HOST`. With
`SHARDLY_API_HOST=0.0.0.0` — the value `config.py` still *advertised* — the supervised model
bound every interface, putting the unauthenticated completion server on the LAN. The
plan forbids exactly this: *"it must never pick up the SHARDLY_API_HOST value."*

Reproduced before the fix (dense **and** shard):

```
SHARDLY_API_HOST=0.0.0.0 -> argv[argv.index('--host')+1] == '0.0.0.0'
```

Confirmed independently by the security reviewer as BLOCKING, who added the detail that
makes it purely bad: the supervisor's **front** already binds loopback, so the export now
has zero upside. Fixed by pinning `--host 127.0.0.1` beside the `--port` rewrite, covering
the packed branch (which previously skipped *both* rewrites).

### BL3 — `start`/`stop` were missing from `_ENDPOINTS`: B1's silent-404 class, reopened

Group B's B1 was a wire name that 404'd behind a green suite. Group E added the verbs but
did not add them to the table, so they resolved through `_ENDPOINTS.get(kind, f"/{kind}")`
— **string concatenation**, which the module docstring explicitly denies. And because the
seam test iterated `_ENDPOINTS`, it was structurally blind to them.

Fixed: both entries added, the fallback **deleted** (an unknown question is now an error,
not a default), the seam test made strict set equality.

## SHOULD-FIX, all landed

| item | outcome |
|---|---|
| Relay presented the file's current bytes, not the bytes admission validated | `command(..., bearer=...)`; `_supervisor_verb` passes `self.server.token.bytes`, so a post-rotation stale token fails closed |
| Header case: agent used a case-insensitive `Message`, `/control` a case-sensitive dict | `bearer_ok` folds header names; a lowercased `authorization:` now 200s |
| Doctor could not say "your peer rejected your token" | on 401/403 it prints *"the peer agent answered 401 — its token differs; MLXS-20 syncs it"* |
| `sync`'s message said "not installed (or down)" | now names the token divergence that MLXS-20 creates |
| Shared-token consequence documented nowhere an operator reads | one sentence in `agent install` and `agent token` |
| `agentclient` docstring said "two verbs" / "`mlx_lm.server` binds 8420" | four verbs; supervisor binds 8420, model binds `api_port + 1` |
| Plan's Auth section still said `sync` copies the token | corrected to "local to this Mac; not yet mirrored (MLXS-20)" |
| Plan said the agent does not take over lifecycle | now records the `/control` relay |

## The decision that came back to the owner

The security reviewer proposed gating `/start`/`/stop` to loopback-or-Thunderbolt. That
**contradicts a decision recorded earlier in the feature**: *the token is the boundary; an
IP check must never graduate to authorisation.* Escalated rather than guessed (MLXS-22).
**Owner chose token-only.** Recorded in the plan with the accepted consequences stated
plainly: a shared token means a compromised peer holds this Mac's control-plane credential,
and the token travels cleartext (plain HTTP; TLS was out of scope). If either stops being
acceptable, the fix is TLS plus per-host tokens — not an address check.

## Verified sound — do not re-litigate

- **The read path is genuinely ssh-free.** All seven questions route through
  `Shell.probe → agentclient.probe`; the seven remaining `.remote(` calls are all
  mutations or transfers, each justified in place (rank-1's held session is load-bearing
  for the ring and NECP, measured).
- **Two-plane separation is real** apart from the fixed `--host` gap: the agent serves
  `/state`-class reads and lifecycle verbs only — **no completion endpoint** — so prompts
  and model output never traverse the wide listener.
- **The supervisor plist is byte-identical** through one renderer (golden captured from
  the old code, not hand-written).
- **One of each:** one transport (`command` + `_ENDPOINTS`), one token predicate
  (`token_state`/`bearer_ok`; exactly one `compare_digest` in `src`), one install policy,
  one atomic writer with a write-all loop, one temp-file path that cannot be symlinked.
- Cross-group decisions that converged: the port set (8420/8421/8422/8423) with a
  pairwise-distinctness test, `peer_config()` as the single peer source, and the four
  HTTP surfaces all authenticating identically.

## Routed, not fixed

- **MLXS-20** — token not mirrored to the peer; every cross-machine read is 401 by design.
  The delivery half now includes doctor's peer-401 line.
- **MLXS-21** — the `agentclient` import-set pin is still prose, and `pair.py:968` still
  derives `parents[1]` under the misnomer `repo_root`.
- `shardly stop` (direct rank kill) vs `shardly agent stop` (supervised) remain two true
  answers, deliberately unreconciled; the help text disambiguates.
- `agentclient.AGENT_PORT` is still bound at module level — the one remaining import-time
  freeze, harmless because it is only a default.

## Learning gate — what this feature taught, now recorded

Five decision records, each from a defect that actually bit:

1. **Mutable default arguments freeze config paths at import** (broke `/reload`).
2. **`os.write` may short-write** — a discarded return publishes truncation atomically.
3. **A test that passes for the wrong reason is a defect** (the loopback test would pass
   with the gate deleted).
4. **A fixture that disables the mechanism under test proves nothing** (`idle_seconds=0`
   hid `/start` being evicted; the second false-green).
5. **A derived port is a port** — assert the whole set is distinct (`api_port + 1` vs
   `AGENT_PORT` collided for four review rounds).
6. **A diagnostic verb must not certify what the daemon refuses** (three copies of the
   token rule, already divergent).

## Net

**Better than found.** Two silent-failure classes are structurally dead (a question that
404s behind a green suite; a timeout mistaken for absence), the security hole of the branch
is closed and pinned by the test that reproduces it, and four separate "two copies of one
policy" defects were collapsed into single definitions. The residue is honestly ticketed,
not hidden: one unowned decision became MLXS-22, two gaps are MLXS-20/21, and the two things
that remain debt (the two stop paths, the module-level `AGENT_PORT`) are named with reasons.

**Ship-ready for single-Mac use.** Not ship-ready for the pair until MLXS-20 lands — and no
surface now claims otherwise.
