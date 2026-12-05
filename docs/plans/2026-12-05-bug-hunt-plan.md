# Bug hunt plan — mlxshard — 2026-12-05

Read-only investigation. No fixes during the hunt; fixes become epics afterwards.

## Scope

Production code in `src/mlxshard/` (35 file pages, 62 analyzable files). Tests,
tooling and history-only files excluded per Repowise's own eligibility rule.

## Grounding (Repowise, index at `aa4d7c4`)

`repowise health`: **7.9/10 Good**, production 7.07, worst file `cli.py` 3.72.
Three refactoring-eligible complexity items, all recorded as *shape*, not bugs:
`pair.start` (857), `agentclient.command` (258), `sync.mirror_token` (429).

`repowise context` signals that matter for a bug hunt:

| file | signals |
|---|---|
| `src/mlxshard/pair.py` | **hotspot**, 2 bug fixes in 6 months, 2 episodes, imported by 20 files, changed 14×/90d |
| `src/mlxshard/supervisor.py` | hotspot |
| `src/mlxshard/api.py` | (no hotspot signal) |

Flow areas, from the file summaries:

1. **Pair lifecycle** — `pair.py` (StartResult:140, Leak:1347, start:857,
   rank0_command:573, rank1_command:709, is_wedged:1221, swap_used_fraction:339)
   and `supervisor.py` (Supervisor:110, Idle:75, _repair_if_collapsed:262,
   should_evict:99, evict:230, serve_forever:605).
2. **Client protocol** — `api.py` (Reply:22, chat:48, healthy:98, _post:37,
   wait_port:107) plus `agentclient.py` (`command`:258) and the node agent.
3. **Context window arithmetic** — `models.py` (`context_budget`, the swap-halving
   rule), `omp.py` (`write_omp_entry`, `advertised_window`), and the `ps`/`list`
   reporting path in `cli.py`.

## Known-bad history to steer by

- Earlier this session a **partial commit** shipped: call sites without their
  helper definitions. It imported cleanly and crashed only at runtime
  (`mlxshard ps` → `int() ... not 'tuple'`). Lint cannot catch that class.
- `supervisor_running()` grepped the wrong command-line spelling and returned
  False for a live supervisor for weeks; tests masked it by stubbing the function.
- `advertised_window` first read past its own provider block into another one.
- A test wrote to the **real** `~/mlx-cluster/defaults.json`, changing which model
  the supervisor loaded.

Each is a concrete instance of a class worth hunting: **silent no-ops**,
**stale-until-restart state**, and **functions whose tests stub the thing under test**.

## Hypotheses per group

**Group A — pair lifecycle / supervisor**
- A1: process state read from a probe that can be stale or wrong (e.g. `pgrep -f`
  matching ssh wrappers) leads to a wrong decision, not just a wrong report.
- A2: the supervisor can leave a server running while believing it evicted it.
- A3: `find_leaks` / `kill_leaks` can kill something that is not a leak (or miss one).
- A4: a repair path restarts a rank that is actually healthy, or vice versa.
- A5: idle accounting (`Idle.touch`/`should_evict`) drops a request in flight.

**Group B — client protocol / agent**
- B1: an error path returns a `Reply` that reads as success.
- B2: timeouts treated as failures cause a retry that duplicates a side effect.
- B3: the agent's auth/token path accepts, or leaks, more than intended.
- B4: `wait_port` succeeds against a foreign listener.
- B5: the streaming/single-shot contract differs between the two call paths.

**Group C — context window arithmetic**
- C1: the advertised window and the enforced window can disagree.
- C2: swap/headroom arithmetic divides by zero or uses a stale measured value.
- C3: the config writer produces a file another reader cannot parse (the
  `advertised_window` bug class).
- C4: a window change is silently discarded by a later step.
- C5: a probe measures one thing and reports another (the "RSS lies for MLX" class).

Disproven hypotheses are recorded with evidence in each findings doc.

## Finding schema

```
id (<group><n>), file:line, description, severity
(crash|data-loss|correctness|performance|usability|security),
confidence (high|medium|low), evidence (quote or symbol+line),
repro/verification sketch
```

## Groups and owners

| group | files | owner |
|---|---|---|
| A | `pair.py`, `supervisor.py`, `launchd.py`, `shell.py` | python-pro |
| B | `api.py`, `agentclient.py`, `agentcli.py`, `config.py` | python-pro (different instance) |
| C | `models.py`, `omp.py`, `cli.py`, `formatting.py` | python-pro (third instance) |

Groups run in parallel, read-only. Each writes only
`docs/reviews/2026-12-05-bug-hunt-group<N>-findings.md`.

Per-group review pairs in parallel: `code-reviewer` (verify every file:line)
plus `python-pro` or `architect-reviewer` as the different-discipline second
reader; `security-auditor` joins Group B (token surface).
