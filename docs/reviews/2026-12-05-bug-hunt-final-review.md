# Bug hunt final review: mlxshard, 2026-12-05

## Deliverables

| artifact | status |
|---|---|
| `docs/plans/2026-12-05-bug-hunt-plan.md` | written |
| `docs/reviews/2026-12-05-bug-hunt-spec-plan-review.md` | **zero wrong file:line citations** in ~30 claims; 2 coverage gaps found |
| `docs/reviews/2026-12-05-bug-hunt-groupB-findings.md` | 8 findings, 6 hypotheses adjudicated |
| `docs/reviews/2026-12-05-bug-hunt-groupC-findings.md` | 17 findings, 13 verified live |
| `docs/reviews/2026-12-05-bug-hunt-group-reviews.md` | 9 ACCEPT, 9 REWORD, 0 REJECT; 11-seam map |
| `docs/reviews/2026-12-05-bug-hunt-consolidated.md` | 25 IDs, 8 P0, corrected twice |
| `docs/reviews/2026-12-05-bug-hunt-groupA-findings.md` | 14 findings, 4 corroborated against the live supervisor |

## Reviews run, and what each corrected

**Spec/plan review (architect-reviewer).** Verified every grounding claim: no wrong
file:line. Found that `agent.py` and `sync.py` were grounded in the plan but owned by
no group. Both matter: `sync.py:291` holds a destructive `rm -rf` arm that the B5/C12
data-loss finding depends on.

**Code review of B and C (code-reviewer).** 9 ACCEPT, 9 REWORD, 0 REJECT. Confirmed
C4 as the `omp.py:40` bypass introduced by my own commit `514b2ab`. Widened C1 from
"2/3/5-space" to "2, 3, 4, 5" and then the editor narrowed it again to the reproducible
set. Corrected C2's evidence lines and B5's severity, which was understated: the
finder claimed no writer emits `.`, but `pull --name .` reaches it.

**Architecture review.** Assigned all 25 findings to 11 seams with no double counting,
and identified four cross-group duplicates that would otherwise inflate the count.

**Final code audit.** Found the blocking error: I had swapped the C14 and C16 labels,
so a real defect (`write_omp_entry` accepts `context=0` as "not given" and writes
negative windows verbatim) would never have been picked up by any epic. Also caught
that epic 5 had S7 and S8 both editing `cli.py`.

**Content edit.** Six factual corrections, including two that contradicted my own
measurements:

| claim | corrected to |
|---|---|
| C1 broken at 2,3,4,5-space | broken at 2,3,5,6,7; at 8 it parses but silently drops the next provider; only 4-space works |
| B7 three `int(env)` sites | **four** (`config.py:247` `RING_PORT` was missing) |
| B7 "kills every import" | only imports that load `config.py`; bare `import mlxshard` survives (verified) |
| B5 `cli.py:1293` | the call site; the destructive lines are `1286` and `1330-1336` |
| B1 `api.py:81` as a catch site | `api.py:81` is a response-shape defect; the catch tuple is at `72`/`103` |
| 40k called both "a ceiling" and "a measured kill" | now consistently "failed in today's sweep" |

## What this hunt actually established

The single highest-value result is not a finding from any group. It is that **the
40000-token window was never real**:

| measurement | result |
|---|---|
| 30,011 | pass |
| 32,011 | pass |
| **34,011 at prefill step 128** | **pass** |
| 34,000 at prefill step 256 | fail |
| 36,011 | pass |
| **38,011** | **pass** |
| **40,000** | **fail** |

So the honest ceiling is **~38,000**, and the 40,000 constant in
`SHARD_PREFILL_CEILING_SMALL_STEP` is a measured failure used as an advertised
number. C4 is what let that gap reach OMP; the swap gate is what pinned the
computed value at 24000 and made it invisible.

## Epic sequencing

1. **S6** (`omp.py`, `cli.py`): C4, C16, the read-path bound. Clamp to the last
   proven pass (~38,000), not the 40,000 constant.
2. **S3** (`config.py`, `cli.py`, `sync.py`): B5+C12 data loss.
4. **S4** (`omp.py`): writer indent/quoting plus reader scoping. Sequenced after 1.
3. **S1/S2**, split: `api.py` and `agentclient.py` arms now; `supervisor.py` and
   `launchd.token_state` gated on GroupA.
5. **S5/S7/S8/S9/S10/S11**: tail. S7+S8 share `cli.py` (one work item). S11 is
   GroupA-gated.

Epics 1, 2, 4 and 5 all touch `cli.py` or `omp.py` and must not run in parallel.

## Outstanding, and it is significant

`GroupA` delivered after 1h10m: 14 findings, four of them corroborated against the
live supervisor. Two change the P0 set materially, and both mean the supervisor
cannot do its job:

- **A1**: `is_wedged(self.cluster)` probes the supervisor's own client port 8420,
  not the model's 8421, so every repair probe re-arms the idle clock. A sharded
  model is never evicted. Verified by reading `api_base` and `self.upstream`.
- **A5**: `kill_leaks` reports specific pids, then runs a blanket
  `pkill -9 -f SERVER_PATTERN` and peer-kills. It never kills what it found.

Plus **A3**, mine from `c4eda17`: `SUPERVISOR_PATTERN` has an unescaped dot, so any
editor with `src/mlxshard/supervisor.py` open reads as a live supervisor and
`use`/`serve` silently no-op.

GroupA's findings got one review pass (mine, on the four highest-severity claims),
not the two the other groups received. That is the one incomplete step in this hunt.
