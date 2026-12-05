# Plan review — `docs/plans/2026-12-05-bug-hunt-plan.md` — 2026-12-05

Reviewer: PlanReview (architect-reviewer). Read-only; the plan itself was not edited.
Index verified at HEAD `aa4d7c4` (`git rev-parse` = `aa4d7c42911e0ba8330a3d5386e77d9ce36d92fe`).
Every file:line below was checked by reading the file at this commit.

**Verdict: correct-then-proceed.** Every file:line claim in the plan resolves to the
right symbol, and the grounding numbers match `repowise health` exactly. Two gaps
need a correction before the hunt starts: `agent.py` is promised by the plan's own
flow-area 2 but assigned to no group, and `sync.py` appears in the plan's grounding
(`mirror_token:429` is one of the three refactoring-eligible items) but is assigned
to no group either.

---

## 1. Verified claims (all checked against source)

### 1.1 Flow-area symbol lines

| Plan claim | Verified at | OK? |
|---|---|---|
| `pair.py` `StartResult:140` | `pair.py:140` `class StartResult:` | ✓ |
| `pair.py` `Leak:1347` | `pair.py:1347` `class Leak:` | ✓ |
| `pair.py` `start:857` | `pair.py:857` `def start(` | ✓ |
| `pair.py` `rank0_command:573` | `pair.py:573` | ✓ |
| `pair.py` `rank1_command:709` | `pair.py:709` | ✓ |
| `pair.py` `is_wedged:1221` | `pair.py:1221` | ✓ |
| `pair.py` `swap_used_fraction:339` | `pair.py:339` | ✓ |
| `supervisor.py` `Supervisor:110` | `supervisor.py:110` | ✓ |
| `supervisor.py` `Idle:75` | `supervisor.py:75` | ✓ |
| `supervisor.py` `_repair_if_collapsed:262` | `supervisor.py:262` | ✓ |
| `supervisor.py` `should_evict:99` | `supervisor.py:99` | ✓ |
| `supervisor.py` `evict:230` | `supervisor.py:230` | ✓ |
| `supervisor.py` `serve_forever:605` | `supervisor.py:605` | ✓ |
| `api.py` `Reply:22` / `chat:48` / `healthy:98` / `_post:37` / `wait_port:107` | all four/five exact | ✓ |
| `agentclient.py` `command:258` | `agentclient.py:258` | ✓ |
| `models.py` `context_budget` | `models.py:622` (plan names it without a line; resolves) | ✓ |
| `omp.py` `write_omp_entry` / `advertised_window` | `omp.py:16` / `omp.py:67` | ✓ |
| grounding items `pair.start` (857), `agentclient.command` (258), `sync.mirror_token` (429) | `sync.py:429` confirmed | ✓ |

Repowise's `context` symbol export agrees on every line it prints (it truncates
`pair` at 15/71 and `supervisor` at 11 symbols, so the file itself was the
authority for the rest).

### 1.2 Grounding numbers vs `repowise health` live output

| Plan claim | Observed | OK? |
|---|---|---|
| health 7.9/10 Good | "Code health: 7.9/10 [Good] · Production code: 7.07/10" | ✓ |
| production 7.07 | as above | ✓ |
| worst file `cli.py` 3.72 | "Worst: 3.72/10 [At risk] (src/mlxshard/cli.py)" | ✓ |
| three refactoring-eligible items | exactly 3, same three at same lines | ✓ |
| `pair.py` hotspot, 2 bug fixes in 6 months, 2 episodes, imported by 20 files, changed 14×/90d | `repowise context src/mlxshard/pair.py` → "hotspot, 2 bug fixes in 6 months, last 5d ago, 2 episodes"; health table repeats the import/change counts | ✓ |
| `supervisor.py` hotspot | health table: 7.24, hotspot context confirmed | ✓ |
| `api.py` no hotspot signal | `repowise context src/mlxshard/api.py` shows only a Docs row, no Signals | ✓ |
| "62 analyzable files" | health distribution sums to 62 (50+4+5+2+1); perf coverage says 61/62 | ✓ |
| "35 file pages" | not directly checkable from any tool I ran — `[INFERENCE]` plausible, low stakes | unverified |
| swap-halving rule in `context_budget` | `models.py:686-691`: `_swap_pressure() >= pair.SWAP_DANGER` → `budget = min(budget, CONTEXT_TARGET_TOKENS // 2)`; `SWAP_DANGER = 0.80` at `pair.py:67` | ✓ |

### 1.3 Known-bad history claims vs code evidence

| Plan claim | Code evidence | OK? |
|---|---|---|
| partial commit shipped call sites without helpers; `int() ... not 'tuple'` in `ps` | `cli.py:1099` `as_int` now brackets `int(flag(name))` in try/ValueError, docstring: "`flag` yields '-' when absent, which `int()` rejects" | ✓ (as history) |
| `supervisor_running()` grep spelling bug | `pair.py:1362-1377`: docstring records the 2026-11-29 miss; `SUPERVISOR_PATTERN = "mlxshard.supervisor|mlxshard.cli supervisor"` at `pair.py:72` now covers both | ✓ |
| `advertised_window` read past its provider block (131072) | `omp.py:88-95` (scope comment, "Measured 2026-12-04 ... returned 131072") + commit `aa4d7c4` message | ✓ |
| test wrote to real `~/mlx-cluster/defaults.json` | `config.py:29-33`: "`MLX_REGISTRY` exists so the test suite cannot write to the real registry. It did: ..." | ✓ |
| `pgrep -f` matched ssh wrappers as model servers | `pair.py:1413-1416` (only "python processes count") and `cli.py:1131-1140` + `_is_server_process` `cli.py:1164-1181` (argv[0] not ssh) | ✓ |
| RSS reports 0.04 GB for a 9.56 GB process | **disproven in current code in the plan's sense**: nothing in `src/` reads `ps` RSS any more (`grep -rn rss/footprint src/` → one docstring hit in `media.py:183`). `ps` reports DISK size (`cli.py:489` `_dir_bytes(model_dir(name))`), and memory ceiling is `mx.device_info()["max_recommended_working_set_size"]` (`pair.py:322`) or the shared MLX probe (`pair.py:328-335`). The class is still hunt-relevant for C5, but the specific instance is gone, not dormant | ✓ (class) |

---

## 2. Wrong / dangling claims in the plan

Nothing in the plan's file:line or grounding numbers is wrong. The problems are
ownership and scope:

**P1 — `agent.py` is promised but unowned (severity of plan defect: blocking).**
Flow area 2 says the client-protocol area is `api.py` + `agentclient.py` "and the
node agent". The code node agent is `src/mlxshard/agent.py` (626 lines: token
holder, Host/Origin guards, POST verbs, supervisor forwarding). Group B's file
list is `api.py, agentclient.py, agentcli.py, config.py` — `agent.py` is in no
group. Hypothesis B3 ("the agent's auth/token path accepts, or leaks, more than
intended") cannot be answered from B's set: the enforcement half of the token
path lives in `agent.py` (`_Token` load/reload at `85-116`, `_admit` ordering at
`266-283`, MAX_WORKERS semaphore, `/shutdown` loopback gate) and the comparison
predicate lives in `launchd.py` (`bearer_ok:115`), which is Group A's file.

**P2 — `sync.py` is grounded but unowned (blocking for one grounded item).**
The plan's own grounding section names `sync.mirror_token` (429) as one of the
three refactoring-eligible complexity items, and `sync.py` is 741 lines — the
fourth-largest module — yet no group owns it. Either scope it out explicitly or
hand it to a group; as written it is silently dropped.

**P3 — hypothesis/group mismatches to reword (not blocking, but the hunt will
trip on them).**
- B5 ("streaming/single-shot contract differs between the two call paths"): the
  two paths are `api.chat` (`api.py:48`, Group B) and `supervisor.forward`
  (`supervisor.py:466`, which buffers the response fully and strips
  `Content-Length`/`Transfer-Encoding` as hop headers — Group A's file). B5 as
  stated is half-A, half-B.
- A1 (probe matches the wrong process): the guard lives in BOTH group A's
  `pair.py:1413` (python-filter) AND group C's `cli.py:1154-1181`
  (`_is_server_process`). Group A can verify the pattern class, but the cli twin
  is outside its file list.
- The token surface generally: `security-auditor joins Group B`, but the token
  bytes' lifecycle (`launchd.ensure_token:330`, `token_state:73`, token file mode
  as the secret, `store.write_bytes_atomic`) is split across A-owned
  `launchd.py`/`store.py` and unowned `agent.py`.

**P4 — "35 file pages": unverifiable.** `repowise health`/`context` expose file
counts (62 analyzable; 74 in inventory excluded) but not "35 pages". Low stakes.

---

## 3. Group-split judgement

**Shared files: none.** The three file lists are pairwise disjoint; each group
writes only its own findings doc, so there is no write conflict.

**Read dependencies across groups (real, but read-only so tolerable):**

| group | needs to read (owner) | why |
|---|---|---|
| A | `cli.py` (C) — `pgrep_count`/`_server_argv`/`_is_server_process` | A1's ssh-wrapper class has a second, independent guard here |
| B | `supervisor.py` (A) — `forward:466`, `handle_connection:489` | B5's second call path; also `agent.py` (nobody) for B3 |
| C | `registry.py` (nobody) — `context_window:169` | C1's "enforced/trained window" half is read here, not in C's files |

**Hypothesis answerability per group:**
- Group A: A2–A5 fully answerable inside `pair.py`/`supervisor.py`/`shell.py`.
  A1 answerable except for the cli.py twin (see P3).
- Group B: B1, B4 fully answerable (`Reply`/`chat` error shaping at
  `api.py:22-96`; `wait_port` connect-only contract at `api.py:107-116`).
  B2 and B3 only partially: no retry/serialization exists in `api.py` or
  `agentclient.py` (neither `_post` nor `command` retries — `[INFERENCE]` the
  duplicated-side-effect risk, if any, lives in `agent.py:_supervisor_verb` /
  `agentcli._lifecycle`, outside B's files). B3's accept/leak half is not in B's
  file set.
- Group C: C2, C3, C4 fully answerable. C1 needs `registry.context_window`
  (unowned) for the "enforced" half and `packed.py` (unowned) for packed
  checkpoints' `--context` behaviour. C5 answerable in `cli.py`/`models.py`
  (`_effective_prefill_step` at `models.py:695` is the existing instance of the
  "measures one thing" class).

**Missed high-risk areas given the health data — yes, one:**
`repowise` ranks `sync.py` third-worst (5.54, CCN 25, the highest CCN in the
table), and it is the ONLY one of the four lowest-scoring files left unassigned
(`cli.py` 3.72 → C, `pair.py` 4.67 → A, `sync.py` 5.54 → nobody,
`agentclient.py` 6.01 → B). Its `mirror_token` ordering logic (token byte
exchange with the peer under rotation) is also squarely a B-class correctness
surface. The plan's grounding quotes the finding and then assigns nothing to it.

Other unowned files, by descending risk: `agent.py` (626), `kinds.py` (285,
writes `defaults.json` — the exact known-bad surface), `registry.py` (281),
`store.py` (193, the atomic-write primitive every writer leans on),
`control.py` (101, the supervisor's auth path), `packed.py` (169),
`discover.py` (316), `proc.py` (54). Roughly 4,250 of 12,114 production lines
(~35%) fall in no group's list.

---

## 4. Plan assertions the code does not support

1. **"…and the node agent" (flow area 2, Group B's scope)** — the node agent
   (`agent.py`) is real code but is not in any group's file list. Contradiction
   between the plan's narrative and its group table (P1).
2. **Hypothesis A5 wording — "idle accounting (`Idle.touch`/`should_evict`)
   drops a request in flight."** The code already guards the obvious case:
   `supervisor.py:99-105` returns False while `in_flight > 0`, and
   `handle_connection` wraps forward in `idle.begin()/end()`
   (`supervisor.py:519-536`), with `/control start` touching the clock
   (`control.py:49-52`). The hypothesis is still worth hunting (begin/end
   imbalance, exception paths between begin and end), but it is not a virgin
   area; the plan should not imply the protection is absent.
3. **Hypothesis B2 assumes a retry exists.** Neither `api._post` (`api.py:37`)
   nor `agentclient.command` (`agentclient.py:258`) retries anything; both are
   single-shot by construction. If the class is to be hunted, its home is the
   agent→supervisor verb forwarding (`agent.py:402-459`) — again outside B's
   file list. Not wrong, just mis-targeted (P3).
4. **C5's motivating instance ("RSS lies for MLX") is already gone from the
   code** — no `ps` RSS read survives in `src/`; `ps` reports on-disk model
   bytes and Metal working-set ceilings via `mx.device_info()` / the MLX probe.
   The class (a probe measuring one thing and reporting another) still has live
   instances (`_effective_prefill_step` stale-env window at `models.py:695-725`,
   `peer_working_set` returning 0 read as absence), but the plan's anchor
   example should be retired to history.

---

## 5. Disproven hypotheses about the plan itself

- **"The plan forgot `cli.py`, the worst-scoring file"** — disproven;
  `cli.py` is Group C's, and C's hypotheses target its ps/list path
  (`servable_context:577`, `_context_cell:295`, `_check_duplicate_servers:1131`).
- **"The hotspot pair (`pair.py`, `supervisor.py`) is unassigned"** — disproven;
  both are Group A, and all 13 symbols the plan cites in them resolve.
- **"The grounding numbers are stale or wrong"** — disproven; every number in
  §1.2 matches live `repowise health` / `repowise context` output at `aa4d7c4`.
- **"Two groups share a file"** — disproven; the three lists are disjoint, and
  the findings-doc write targets are distinct per group.

## 6. Verdict

**Correct-then-proceed.** The plan's factual layer (lines, symbols, health data,
history) is fully accurate — verified claim-by-claim above, zero errors in ~30
file:line citations. Before the groups start, apply two corrections:

1. Assign `agent.py` to Group B (it completes flow area 2 and makes B3, B4, B5
   answerable in-set), and have the security-auditor's token-side review read
   Group A's `launchd.py` alongside it.
2. Assign `sync.py` to a group (or an explicit out-of-scope note) — it is the
   only grounded, top-4-worst-score file with no owner.

Optionally reword B2 (its subject is agent→supervisor forwarding, not the
client), A1 (name the cli.py twin as a C-side cross-check), and C1 (the
"enforced" half lives in `registry.context_window` + `packed.py`). With those,
each hypothesis becomes answerable inside its owner's file set, and every
grounded item in the plan is owned by someone.
