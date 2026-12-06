# S7 group-2 review: C4 (MLXS-25) + C16 — 2026-12-06

## Cross-review

Reviewer: CrossC4. Reviewed group 2 of `fix/s7-c4-b5` (`f7ea029` + `3ab748e`:
`src/mlxshard/omp.py`, `src/mlxshard/cli.py`,
`tests/unit/test_learned_behaviour.py`, `tests/unit/test_core.py`) against the
plan (`docs/plans/2026-12-06-s7-c4-b5-plan.md`, §Group 2), the bug-hunt
consolidation's seam map (S6), and the locked owner decision (hard ceilings
only). This section covers what a line reviewer misses; RevC4's line review
stands alongside.

**Verdict: approve.** The clamp has one write seam and one ceiling call, the
guards are shared, and the residual is recorded where the plan required. Three
non-blocking findings below, one of them (the missing in-code pointer to
MLXS-45) worth folding into the next allowed touch of that docstring.

---

### (a) One definition, correctly layered — with one naming tripwire and one dead alias

There are not three competing definitions of "what window may we advertise".
There are three **layers** answering three different questions, and the new code
threads them in the right order:

| function | question it answers | machine-dependent? |
|---|---|---|
| `registry.context_window(target)` | the model's hard ceiling: trained window, or the packed server's enforced `--context` | no — a fact about the weights |
| `models.context_budget(name, mode, bits)` | what KV this machine can afford once weights are resident (headroom, sharded share, prefill step, swap) | yes — by design |
| `omp._advertised_window(entry, mode, context)` | what goes in the YAML: explicit value clamped by layer 1, else derived via `omp_context_window` (= `min(trained, budget)` with the 32768 fallback) | only via the derive arm |

The seam is exactly where the owner decision put it: layer 1 clamps the
explicit value, layer 2 is barred from it, and `write_omp_entry` is the single
call site of `_advertised_window` — `cli.py` never computes a window for the
YAML itself (verified: every `cli` reference to a window is either the guard,
`servable_context` for display, or a pass-through of `context`).
`advertised_window(name)` (public) is not a fourth definition — it parses what
was written, and `servable_context` prefers it precisely so display follows the
one writer instead of drifting (the C8/`ps`-vs-`use` failure).

**The real seam is the meaning of `0`, which now has three policies stacked on
one probe**: `registry.context_window` returns 0 for unreadable and `_advertised_window`
correctly treats 0 as no-clamp; `omp_context_window` turns trained==0 into a
32768 default; `models._context_window` turns 0 into 8192. Each is documented in
place, but a future "simplification" that calls the wrong one silently changes
policy for unknown configs. Correctly layered today — not consolidated, and I
would not consolidate: the 8192/32768 defaults are policy answers at their own
call sites. Worth no code change.

Two small hygiene items (both optional):

1. **`omp._context_window` is dead.** Zero callers in `src` and `tests`; it
   predates the public rename and is not ruff-visible. The plan's tiered
   dead-code loop on touched files at group close calls for "delete proven" —
   this is proven. Delete next touch.
2. **`_advertised_window` vs `advertised_window`** are near-identical names doing
   different jobs (computes vs parses). Non-blocking, but if `omp.py` is ever
   touched again, renaming the private one (e.g. `_resolve_window`) removes a
   perpetual double-take.

Write size: `write_omp_entry` measured at 50 physical lines including its
docstring — at budget, not over. Nesting ≤3. Keep-or-split for `omp.py`: the
file is 222 lines with one job (point omp at the pair, plus its argv parsing);
keep-when-recorded is consistent with what is on disk.

### (b) The fp16/sharded wall is real, still reachable, correctly parked on MLXS-45 — but not pointed at from the code

The residual is genuine, not theoretical. The clamp's ceiling is
`registry.context_window` = the trained window. Measured walls recorded in this
repo sit **below** the trained window for sharded MLA runs: C5 priced GLM's
shard at budget 40000 against an fp16-affordable 38643, and
`SHARD_PREFILL_CEILING` (32000 at step 256, 40000 at step 128) exists precisely
because rank 1 died at 20,224 tokens of prefill inside a 40,028 prompt. So
`use --context 40000` on today's GLM shard: 40000 ≤ trained → written, and the
pair can still OOM mid-request on it. The asymmetry is visible in the code:
the **derived** path goes through `context_budget` and inherits the shard
prefill ceiling; the **explicit** path deliberately does not. That is the
owner decision, not an oversight.

Attribution check: the plan's §Group 2 "Recorded residual" paragraph names C5
and MLXS-45 explicitly ("KV priced at 8-bit, not this group's territory"), and
the test-class docstring records the not-`context_budget` rationale. What is
missing is any pointer **in `_advertised_window`'s own docstring**, which
currently says the ceiling is "a fact about the model" with no hint that a
measured wall below that ceiling remains unhandled and owned elsewhere. A
future reader of that docstring alone would conclude the trained clamp is
sufficient and might "fix" the asymmetry by folding the budget back in —
reintroducing `514b2ab`'s inert-flag bug. One sentence naming C5/MLXS-45 in
that docstring closes the trap. Non-blocking; fold in at the next allowed
touch.

One mechanical note worth recording: the explicit value never reaches the
server argv (`rank0_command` has no window flag; mlx-lm sizes from config), so
over-advertisement through the clamp gap cannot produce C4's clean server
refusal — it produces the C5 failure mode instead (client plans a turn, server
OOMs mid-request and takes the pair down). Strictly worse UX than the refusal,
which is why MLXS-45 should not idle forever.

### (c) Behaviour deltas — everything else unchanged, two intended, one new-visible exit code

- **`--idle 0`: unchanged.** The idle plumbing (`cmd_autostart`,
  `cmd_install`, `launchd.supervisor`, `pair._supervisor`) is untouched by
  `f7ea029`/`3ab748e`; the diff adds only `_reject_bad_context` plus two call
  sites and the window logic.
- **Derived path (`--context` unset): unchanged in all modes.** `_advertised_window`
  with `context=None` calls `omp_context_window(entry, mode=mode)` verbatim —
  sharded models keep the stage-share arithmetic (48000-class figure),
  single-Mac keeps 20679-class, packed keeps the enforced window, and the
  "unset still derives" test pins the mode dispatch.
- **Single-Mac explicit: changed, and that is the fix.** `use --context 100000`
  on Qwen3-14B wrote 100000 before and 40960 now. Unchanged where under the
  ceiling; over becomes the trained figure rather than a rejection, per plan.
- **Packed models: changed.** An explicit value is now clamped to
  `LAMQ_CONTEXT` (0 ceiling never written: covered by
  `test_zero_ceiling_never_writes_zero` and the `is_packed` arm of the table).
  Unset remains the enforced window. No regression path seen.
- **Bad flags (`0`, negatives): new rejection, new exit code.** `use --context 0`
  previously wrote the derived window silently and `-5` wrote verbatim; both now
  return `EXIT_USAGE` before `with_disk`, before any write or start, for BOTH
  `use` and `serve`. Two deltas worth naming: (1) for a non-`llm` entry, the
  guard now fires before the `_use_one_shot` dispatch, so `use image-model
  --context 0` reports the flag, not the kind — correct, but it is a new
  precedence; (2) `serve` gains a usage-error path it never had. Tests pin the
  no-write/no-start ordering for both commands and the pass-through of a
  positive value.
- Mode selection still consults `context_tokens` (`_serving_mode`), so a huge
  explicit value can flip fit-single to shard — pre-existing, untouched, and
  the clamped window then describes a sharded pair consistently.

Checks to run on this branch before believing me: `uvx ruff check src tests &&
uvx ruff format --check src tests` and `pytest tests/unit -q` (the implementer
reported 765 passing and ruff clean; I reviewed the source and tests, I did not
re-run the suite).
