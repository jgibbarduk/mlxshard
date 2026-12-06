# S7 (A3) / C4 / B5+C12 plan review — 2026-12-06

Reviewer: Plan3Arch (architect-reviewer). Read-only; `docs/plans/2026-12-06-s7-c4-b5-plan.md`
was not edited. Checked at HEAD `67006e0` by reading `pair.py`, `omp.py`, `config.py`,
`cli.py`, `registry.py`, `packed.py`, `models.py`, `launchd.py`, `agentcli.py`,
`pyproject.toml`, the test harness, and the 2026-12-05 hunt records — plus live shell
tests of every `pgrep`/`pathlib` behaviour the verdict depends on. Owner decisions 1–4
are respected, not re-argued.

## Verdict: correct-then-proceed

Every file:line claim in the plan checks out and the owner decisions are the right
ones. But **two corrections are required before implementation** and one more before
the `rm` test can be trusted:

- **C1 (A3, showstopper):** the anchored pattern makes `pgrep` parse `-m` as an
  *option* — measured here, `pgrep -f "-m mlxshard\.supervisor|…"` exits 2 with
  `illegal option -- m`, stdout empty, so `supervisor_running()` returns **False
  unconditionally**. The anchored literal cannot be passed as-is; the argv needs `--`.
- **C2 (C4):** the plan's two-branch ceiling (`packed.context_window()` vs
  `context_window(path)`) duplicates logic `registry.context_window` already owns —
  one call gives both — and must state the `ceiling == 0` fallback.
- **C3 (B5):** the guard as literally worded ("refuse when the resolved candidate
  equals MODELS") also refuses `model_dir("")`, which `sync.py` depends on in three
  places. The non-empty guard is trivial but must be stated.
- **C4 (C12):** `cmd_rm` gets **two** targets after routing through `entry.path`:
  the local target is `entry_path(entry)`, but the peer target must stay
  `model_dir(entry.name)` — the identical-paths rule makes the peer delete an
  external-store string on the peer otherwise.

No group blocks another; the three-group sequential-commit shape (decision 4) stands.

---

## 1. Verified claims (all checked against source or a live run)

| Plan claim | Verified at | OK |
|---|---|---|
| `SUPERVISOR_PATTERN = "mlxshard.supervisor\|mlxshard.cli supervisor"` | `pair.py:73` (the comment block citing both spellings is at `:71-72`) | ✓ |
| `window = context if context else omp_context_window(entry, mode=mode)` | `omp.py:40` | ✓ |
| `omp_context_window` returns `min(trained, servable)`, servable = `context_budget` | `omp.py:144-173`; packed branch `:160-163` | ✓ |
| `model_dir` rejects absolute and `..`, not `'.'`; guard at `config.py:403-406` | `config.py:403-407` | ✓ |
| `Path('.').parts == ()` and `MODELS / '.' == MODELS` | live run: both True; `'./'` also collapses to `MODELS` | ✓ |
| `target = model_dir(entry.name)` then `rmtree` | `cli.py:1286`; rmtree at `cli.py:1330` and `:1336` inside `_delete_here` (`:1318-1337`) | ✓ |
| `pull --name .` flows through `plan_pull`/`cmd_pull` unvalidated, registering `"."` | `cli.py:65-67` → `models.plan_pull:214-246`; `name or default_name(repo)` keeps `'.'`; `cmd_pull` records `entry.path = str(model_dir(plan.name))` at `cli.py:129` | ✓ |
| `packed.context_window()` returns the started `--context` (`LAMQ_CONTEXT`) | `packed.py:106-113`; `serve_argv` passes the same constant at `packed.py:97` | ✓ |
| `context_window(path)` returns 0 when unreadable | `registry.py:169-200` (`OSError`/`ValueError`/missing-key → 0) | ✓ |
| Plan's measured Qwen3-14B / Inkling repros | match findings `2026-12-05-bug-hunt-groupC-findings.md` C4, verified there with `advertised_window` round-trips | ✓ |

One wording inaccuracy (not a defect): the plan cites the pattern at `pair.py:72`;
the literal is at `:73`.

---

## 2. Group 1 — A3: the anchor is right, the argv is wrong (correction C1)

**The regex itself is correct.** `-m mlxshard\.supervisor|-m mlxshard\.cli supervisor`
matches both real launch argvs — launchd writes
`program=[str(python), "-m", "mlxshard.supervisor", "--idle", str(idle)]`
(`launchd.py:250`), and the documented hand-start is
`python -m mlxshard.cli supervisor` (`docs/agent-clients.md:258`). It rejects
`vim src/mlxshard/supervisor.py`. Measured against the three command lines as the
plan states — no dispute.

**But `pgrep` never sees the pattern as a regex: it sees it as an argv element that
starts with `-m`, and its getopt pass eats it.** Both call sites pass the pattern as
one `argv` element (`pair.py:1378` and `:1393`):

```
$ pgrep -f "-m mlxshard\.supervisor|-m mlxshard\.cli supervisor"
pgrep: illegal option -- m          exit 2, stdout empty
$ pgrep -f -- "-m mlxshard\.supervisor|-m mlxshard\.cli supervisor"
(no supervisor running)             exit 1, normal
```

`subprocess.run(..., check=False)` turns that exit-2 into `stdout == ""` →
`supervisor_running()` returns False every time → every `use`/`serve` starts a
second rank 0 that dies with "Address already in use", and `_supervisor_children`
loses all ownership tracking. This is strictly worse than today's over-match, and it
is invisible to the plan's table test, which exercises the regex, not the argv
contract that consumes it. The old pattern only ever worked because it happened to
start with `m`.

**Correction C1 (concrete replacement) for the plan's Fix paragraph:**

> **Fix:** anchor to the module invocation, and tell `pgrep` the pattern is not an
> option. Both `pgrep -f` call sites (`supervisor_running`, `_supervisor_children`)
> become
> `subprocess.run(["pgrep", "-f", "--", SUPERVISOR_PATTERN], ...)`.
> `SUPERVISOR_PATTERN` becomes
> `r"-m mlxshard\.supervisor|-m mlxshard\.cli supervisor"`. Verified live: with
> `--`, pgrep parses the alternation as an ERE and matches
> `python -m mlxshard.supervisor --idle 300` and
> `python -m mlxshard.cli supervisor --idle 0`; without it, pgrep exits 2 and the
> helper reports False unconditionally.

**Add one pin to the plan's test:** monkeypatch `subprocess.run` to capture argv and
assert both helpers pass `--` before the pattern. That is the regression this fix
actually buys; the string table alone would have let C1 through.

**Console-script question (assignment item 4):** `pyproject.toml:38-39` publishes
`mlxshard = "mlxshard.cli:main"`, so `mlxshard supervisor --idle 0`
(`cli.py:1749`) is a real third spelling whose flattened argv is
`…/mlxshard supervisor --idle 0` — matched by **neither** the old nor the new
pattern. No *launch path* uses it (launchd uses `-m`; the docs' recorded hand-start
uses `-m mlxshard.cli`), so the plan regresses nothing — but the plan should say in
one sentence that the console-script spelling stays undetected, exactly as before,
so the docstring does not quietly claim full coverage. Not a correction; do not
widen the pattern in this group.

---

## 3. Group 2 — C4: implementable, and simpler than the plan says (correction C2)

**Yes, the clamp is implementable without touching `context_budget`.** Better: the
plan's two-branch ceiling is one existing call. `registry.context_window(target)`
(`registry.py:169-200`) already owns the packed-vs-trained branch:

- packed weights (checked by `manifest.json`, `packed.is_packed:40-52`) → returns
  `packed.context_window()` — the `LAMQ_CONTEXT` the server was started with
  (`registry.py:191`, `packed.py:106-113`);
- otherwise → trained `max_position_embeddings`/`model_max_length` from
  `config.json` (`registry.py:194-200`);
- 0 when nothing is readable (`registry.py:197`).

Using it from `omp.py` is also convention-cleanest: `omp.py:8` already imports
`context_window`, and `omp_context_window` itself calls it (`:164`). Re-branching
`packed.is_packed` + `packed.context_window()` in `write_omp_entry` would duplicate
that body — a second ceiling-selection convention, which the plan's own "no second
convention" clause forbids.

**Correction C2 (concrete replacement) for the plan's Fix paragraph:**

> **Fix:** keep the explicit value winning, clamped by the one hard-ceiling source
> the package already has. In `write_omp_entry`:
> `ceiling = context_window(entry)` — `registry.context_window` returns the packed
> `--context` for a packed checkpoint and the trained window otherwise, and takes a
> registered name or weights path. Write `min(context, ceiling)` when
> `context is not None and ceiling > 0`; write `context` unchanged when
> `ceiling == 0`. Do **not** re-branch on `packed.is_packed` here — that branch
> already lives in `registry.context_window` — and do not clamp by
> `context_budget`, per owner decision 1.

**Does `context_window(path)` return 0 where a fallback is needed? Yes, two cases.**
`config.json` unreadable/invalid, or no window key present (`registry.py:197-200`).
The packed branch never returns 0 (`LAMQ_CONTEXT`, env-tunable, default 32768,
`config.py:312`). The fallback for 0 is **no clamp**: a ceiling of 0 means the model
made no claim about itself, and an explicit value must not be silently rewritten to
32768 (that would be a clamp by policy, not by ceiling — decision 1's boundary).
The derived branch is unaffected: `omp_context_window`'s own `not trained → 32768`
stays exactly as is.

**Does the hard-ceiling clamp leave a path where an explicit value still exceeds a
real hardware limit (assignment item a)? Yes, and it is decision 1, not a plan
defect.** For an mlx-lm model in shard mode, the *served* ceiling is the sharded
prefill budget, priced fp16 in the real world where `context_budget` prices 8-bit
(finding C5) — e.g. an explicit 40,960 on a sharded dense model whose fp16 afford
is ~34k will still be written and still OOM at prefill; the server argv carries no
`--context` at all (`rank0_command`, `pair.py:587-607`), so nothing downstream
renegotiates it. The owner has explicitly assigned that to `context_budget`/S5 and
out of C4's scope. Two smaller residuals, both acceptable and worth recording in
the plan: (1) a `config.json` with no readable window leaves an explicit value
unclamped (see C2 fallback); (2) `LAMQ_CONTEXT` is env-configurable, so a write
under one value of `MLX_LAMQ_CONTEXT` clamps to a server started under another —
they read the same constant the same way today, but the coupling is worth one
sentence. The C16 arm (reject `<= 0`) should live at the CLI flag entry (the
`cmd_test`/`cmd_use`/`cmd_serve` wrappers' shared check, returning `EXIT_USAGE`),
per the consolidation's "flag-validation arm owned by S6".

**Is the clamp's interaction with the rest safe? Yes.** The clamp touches only what
omp is *told*; `context` still flows to `pair.start(context_tokens=...)` for mode
selection (`cli.py:705/717`), and the supervisor hand-off path (`cli.py:713`) is
unchanged pending C13 (different finding, out of scope). Callers:
`cmd_use` hand-off (`cli.py:713`) and `_record_and_point_omp` → `write_omp_entry`
(`cli.py:763`) — both get the clamp by editing `write_omp_entry` alone.

## 4. Test plan — CI-runnable? (assignment items 3, 6, 7)

| group | proposed check | CI, no model, no second Mac? | condition |
|---|---|---|---|
| A3 | string table (three cmd lines + absolute argv) | ✓ direct | pure regex; add the capture-argv pin from C1 |
| A3 | editor-line regression pin | ✓ | — |
| C4 | table over (trained, packed, explicit) | ✓ | monkeypatch `omp.OMP_MODELS` to tmp + `omp.context_window` — the exact harness of `tests/unit/test_core.py:1998-2009` |
| C4 | over-train clamped, not rejected | ✓ | table case; assert written `contextWindow` equals the ceiling |
| C4 | `ceiling == 0` → explicit passes through | ✓ (add) | monkeypatch `context_window` → 0 |
| C4 | integration: write, read back via `advertised_window` | ✓ | `advertised_window` parses the file only (`omp.py:76+`); tmp `MLX_OMP_MODELS`, no model |
| C4 | CLI `--context 0`/negative → EXIT_USAGE | ✓ (add) | cmd-level with stubs |
| B5 | table: `'.'`, `'./'`, `'..'`, absolute, normal, external | ✓ | existing shape `tests/unit/test_core.py:742-756`; `MODELS` redirectable via `MLX_CLUSTER` |
| B5 | `model_dir('')` still returns `MODELS` | ✓ (add) | pins C3 |
| C12 | `rm` on external-`path` entry deletes that dir, nothing under `MODELS` | ✓ **only if** `Shell.peer_running`, `api.healthy`, `pair.stop` and `Shell.remote` are monkeypatched — `cmd_rm` dials health, `_delete_on_peer` runs `shell.remote("rm -rf …")` *before* its config check (`cli.py:1344+`), so an un-stubbed test would ssh | existing `cmd_rm` test at `test_learned_behaviour.py:992` provides the shape |

Nothing in any group needs a live model or the peer. The plan's per-group
`uvx ruff check …` + `pytest tests/unit -q` gate stays; the manual live check worth
naming (as S13 did) is `mlxshard use --context 100000` on Qwen3-14B observing the
clamped round-trip in `models.yml` — machine-truth, not CI.

## 5. Budgets and conventions (assignment items 4, 5)

- **Cross-group breakage: none.** A3 touches only `pair.py:73` + two `pgrep` argv
  sites; C4 touches only `omp.py:40-40` region + CLI flag validation; B5/C12 touch
  `config.model_dir` + four `cli` sites. `context_budget` and `model_dir` callers
  outside these files are untouched; the C2 form adds no callers of
  `context_budget`.
- **Second-convention check: clean except as flagged.** G1 reuses a pgrep idiom; G2
  must use the C2 single-call form or it forks `registry.context_window`'s branch
  logic; G3's `entry_path` routing *adopts* the documented single resolver
  (`config.entry_path`, docstring `config.py:422-428`), it does not add one —
  `model_dir` keeps exactly one role, the guarded join (`config.py:394-407`).
- **Function length:** `write_omp_entry` gains ~3 lines of clamp, stays far under
  the 50-line rule; `model_dir` gains one guard clause.
- **Sequencing (assignment item c):** the groups are independent — different seams,
  no shared test fixture beyond the registry stubs both already use, and `cmd_use`
  is touched by C4 only at a line range far from C12's sites. Order as planned;
  sequential commits are right so the pgrep fix ships first if anything slips.
- **Plane ids** match the hunt's consolidation table (S7/MLXS-36 → C11/C17's owning
  seam per `2026-12-05-bug-hunt-group-reviews.md`; the mapping is the plan's to
  track, nothing contradicts it).

## 6. Corrections summary

1. **C1 (A3, showstopper).** Pass `"--"` before `SUPERVISOR_PATTERN` at **both**
   `pgrep` call sites (`pair.py:1378`, `:1393`); otherwise the anchored literal is
   eaten by getopt and `supervisor_running()` is permanently False. Add a
   capture-argv pin asserting the separator.
2. **C2 (C4).** Compute the ceiling with one call — `context_window(entry)` — which
   already owns the packed-vs-trained branch; clamp only when
   `ceiling > 0`; on 0 the explicit value passes through. No second
   `packed.is_packed` branch in `omp.py`; no `context_budget` anywhere in the clamp.
3. **C3 (B5).** The guard must ignore the empty name:
   `if name: … refuse when the joined candidate resolves to `MODELS`'` —
   `model_dir('')` must keep returning `MODELS` (`sync.py:54, 72, 93` call it three
   times for the models root). `'.'` and `'./'` are caught by the same predicate
   (both join to `MODELS` exactly); a normal name does not.
4. **C4 (C12).** `cmd_rm` splits its target: local delete through
   `entry_path(entry)`, peer delete through `model_dir(entry.name)` —
   `entry.path` is a *local* external store, and the identical-paths rule
   (`config.py` header) would otherwise make the peer `rm -rf` that same string.
   The size sites (`cli.py:266/268`, `:489`, `:618`) route through `entry_path` with
   no peer involvement.
5. **Note (B5, not a correction).** After the guard, a *legacy* `"."` entry in the
   registry raises `ValueError` from `model_dir` at `cli.py:266/489/618` — the same
   degraded-but-caught failure a `/`-named entry already produces today. Name the
   message path in the plan (entry refused, remove by hand) or add a load-time skip
   of guard-refusing names in `with_disk` if the team prefers silent self-heal;
   either is one line beyond the plan's own scope line.
