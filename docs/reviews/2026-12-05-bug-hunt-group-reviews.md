# Bug hunt consolidation — architecture review (2026-12-05)

Read-only consolidation of `2026-12-05-bug-hunt-groupB-findings.md` (B1–B8) and
`2026-12-05-bug-hunt-groupC-findings.md` (C1–C17). Not a re-verification of every
citation (another reviewer covers that): this section assigns each finding one
owning seam, merges duplicate root causes across groups, and names findings the
groups missed within their own file sets.

## Owning seam per finding (no double-counting)

| Seam (owner module) | Findings |
|---|---|
| S1 — HTTP body/exception contract: transport catch set | B1, B2 (api/healthy half), B2 (agentclient send half), B6 (supervisor.forward arm), B8 |
| S2 — Bearer token bytes: generation, certification, presentation | B2 (`_token` half), B3 (sole fix site: `launchd.token_state`) |
| S3 — Name/path authority in `config.model_dir` | B5, C12 |
| S4 — YAML block writer/parser in `omp.py` | C1, C2, C10, C16 |
| S5 — Context-window arithmetic (`models.py` pricing) | C5, C6, C14 |
| S6 — Explicit context plumbing (flag → server → omp) | C4, C8, C9, C13, C16 (flag-validation arm) |
| S7 — Process identity / argv reporting (`cli.py` probe) | C11, C17 |
| S8 — Serve-default selection (`cli.cmd_serve`) | C7 |
| S9 — Doctor/exit-code contract (`agentcli.agent_check`) | B4 |
| S10 — Peer-pull file selection (`cli._pull_peer`) | C3 |
| S11 — Swap-pressure parser (`pair.swap_used_fraction`) | C15 |

Notes on the deliberate overlaps (each is counted once at its fix site, listed there only):

- C16 appears in both S4 (writer accepts anything) and S6 (flag contract); the
  validation belongs to the flag entry point, so its fix is owned by S6.
- B8 is the weak-probe symptom read through S1's catch set, not a distinct defect.

## Same root cause described twice (across groups)

1. **B1 + B2 (catch-set arms) + B6 (no-except arm) are one defect**: transport
   code catches `OSError`/`URLError` but not `http.client.IncompleteRead`,
   `BadStatusLine` (HTTPException) or `ValueError`/`UnicodeDecodeError`. B1 and
   the `api.healthy`/`agentclient` halves of B2 are three instances of the same
   missing tuple; B6's `forward` (no `except` at all inside its try/finally) is
   the same class in the supervisor. GroupB's own closing notes say this; the
   consolidation confirms it as **one fix**, not four findings.
2. **B2 (`_token` half) + B3 are the same fault from both sides**: the token's
   bytes are the defect; generation is where to fix it, presentation is just
   where it blows up. Count as **one** finding (`launchd.token_state`).
3. **B5 + C12 are the same seam** (`config.model_dir` vs `entry.path`):
   GroupB found the guard hole (`.`/`./`), GroupC found the bypassed authority
   (raw `entry.name` at four call sites). Different symptoms, same root —
   `model_dir` is not the single resolver; fix as **one** change (guard `.` and
   route every caller through `entry_path`).
4. **C4 + C6 + C16 share the entry point** (`--context` handling), but C6 is a
   distinct arithmetic bug (mode-blind prompt sizing) that also affects
   gate-only paths with no flag. Keep C6 separate; the flag plumbing (C4), the
   mode recomputation (C8), and the no-op flag (C9) are the two-endpoint halves
   of one broken pipe (C4 = no upper gate, C8 = wrong mode label,
   C9/C13 = flag silently dropped).
5. **C1 + C10 are the same module writing and reading at hard-coded indent**:
   the writer (C1) and the reader's latent multi-entry scoping (C10) both stem
   from treating `models.yml`'s 4-space layout as a constant. One rework
   (indent-aware writer splicing + per-entry parser) covers both; still track
   them separately because C1 is data-loss and C10 is latent.

## Findings the groups missed (within their own file sets)

1. **Agent name/label injection (GroupB's files, `agent.py`, `api.py`)**: B1
   proved `choice.get(...)` can raise on a non-object, which is the same
   "peer is a shape we did not negotiate" class as B3's relay `decode()` and
   B8's 200-with-a-dict probe, but nobody flagged the `name:` value B2's
   repro (`b"\xff\xfe"`) and B3's relay produce: both swallow errors via
   `handle_error`/bare FIN (agentcli.py:180-191, agent.py:579-583), so a
   corrupted peer looks "unreachable" rather than malformed — masking, not
   surfacing, the fault the doctor (B4) should count.
2. **`advertised_window`'s parse of a hand-edited `contextWindow`** (GroupC's
   files, `omp.py`): C10 covers the multi-entry scoping bug, but the parser
   accepts any `int(key.split(...))` with no range/bound check; the same "no
   upper gate" defect C4 documents on the write path is unguarded on the read
   path, so a hand-edited YAML value bypasses `min(trained, servable)` too.
3. **`model_report`/`_ps_row` sizing is mode-blind at the formatting layer**
   (GroupC's `formatting.py`): none of the group's 17 findings actually cite a
   `formatting.py` line, yet C5 (wrong `per_token`) and C6/C14 (mode-blind
   `servable_context`) both feed a row cell whose column header says CONTEXT
   with no way to tell the reader which mode priced it — a usability gap, not a
   crash; recorded as an opportunity, not a defect (see next list).

## Opportunities, not bugs

- **C17** (`pgrep_count` dead code) — correctly self-flagged as maintainability,
  not a defect; the consolidation treats this as cleanup attached to the S7 fix.
- **Missed item 3 above** (CONTEXT column provenance in `formatting.py`) — a
  UX/opportunity to surface which mode priced the window; not proposed as a
  GroupC defect because `formatting.py` contains no computation.
- **B1's `IncompleteRead` note in B6** describes an observability improvement
  (label 503s with the underlying transport exception instead of the generic
  "model unavailable"); the defect itself is B1/B6, but the *message* quality is
  an opportunity, not a separate bug.
