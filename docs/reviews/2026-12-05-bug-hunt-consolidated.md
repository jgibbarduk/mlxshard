# Bug hunt consolidated: mlxshard, 2026-12-05

Hunt scope: `src/mlxshard/`, groups A/B/C. Index at HEAD `aa4d7c4`.
Status: **B and C complete and reviewed; A still writing.** A's findings are not in
this doc and are tracked as outstanding.

Counting rule: one row per **owning seam**, not per finding. Where GroupB and
GroupC described the same root cause twice, the seam row names both IDs and counts
once. Verdicts are the code reviewer's (9 ACCEPT, 9 REWORD, 0 REJECT) plus my own
re-reads of the ones I introduced.

## P0: crash, data-loss, or permanently-bad state

| id | seam | severity | what breaks | evidence |
|---|---|---|---|---|
| C4 | S6 explicit-context | **correctness (server-refused turns)** | `--context` beats every ceiling, so omp plans turns the server refuses | `omp.py:40` `window = context if context else ...`, no clamp. Introduced in `514b2ab`. Sweep today: 38,011 passed and 40,000 failed in the same run; Qwen3-14B (trained 40960) accepts explicit 100000 round-trip |
| B5+C12 | S3 `model_dir` authority | **data-loss** | `model_dir(".")` → models root; `rm` → `rmtree` of the root | `config.py:403-407`, `cli.py:1286` (`target = model_dir(entry.name)`), `cli.py:1330-1336` (the `rmtree`). Reviewer **corrected** the finder: `pull --name .` *does* reach this path, so it is not latent |
| C3 | S10 peer-pull selection | **data-loss (disk)** | peer downloads the whole allow-pattern set, not `plan.files` | `cli.py:230-235` |
| C1 | S4 YAML writer | **data-loss / crash** | writer emits 4-space blocks but the block-end test is indentation-prefix, so a 2/3/5-space file gets the old body spliced in and `yaml.safe_load` raises | `omp.py:123-136`. Reproduced against the real writer: broken at 2, 3, 5, 6, 7; at 8 the file parses but the next provider is silently dropped; only the 4-space layout works |
| C2 | S4 YAML writer | **data-loss** | registry name interpolated unquoted; `#` truncates, `*`/`[` make the file unparseable | `omp.py:49`. `#` truncates the parsed name to `Foo`; `*`/`[` make the file unparseable; `&` mis-names but parses |
| B1+B2+B6 | S1 transport catch set | **crash** | `IncompleteRead`, `BadStatusLine`, header `ValueError`, `UnicodeDecodeError` escape "never raises" contracts | catch sites `api.py:44,68,72,103`, `agentclient.py:337`, `supervisor.py:466-486` (the shape defect at `api.py:81` is separate). Reproduced on loopback sockets |
| B3 | S2 token bytes | **security/correctness** | `token_state` certifies CR/LF and non-UTF-8 tokens as "ok", so the agent serves while every client crashes | `launchd.py:84-96`, consumed at `agent.py:609,434` |
| B7 | import-time env parsing in `config.py` (own seam; absent from the group-reviews map, so add it there as S12) | **crash** | unguarded `int(env)` kills any import that loads `config.py`; four sites | `config.py:142,229,247,312` |

## P1: correctness

| id | seam | what is wrong | evidence |
|---|---|---|---|
| C5 | S5 window pricing | KV always priced at 8-bit (`bits` never passed); MLA/sharded runs fp16, so budget overstates the wall | `models.py:658-661`. Reviewer measured GLM shard: budget 40000 vs fp16-affordable 38643 |
| C6 | S5 window pricing | `context` gate calls `context_budget(name)` with no mode, proving a window the pair cannot serve | `models.py:737`, `:413` |
| C7 | S8 serve-default | `serve` with no name starts the alphabetically-first verified LLM, ignoring `defaults.json` | `cli.py:800-811` |
| C8 | S6 | `use` resolves mode without `context_tokens`, `pair.start` with them, so omp's label and window describe a different mode than the one served | `cli.py:705` vs `:717` |
| C9 | S6 | `test --context` is a silent no-op | `cli.py:632,648` |
| C10 | S4 YAML reader | `contextWindow`/`name` paired by last-seen, not per-entry | `omp.py:101-110`. Reviewer narrowed: the 111111 case needs a *nameless* trailing entry |
| C11 | S7 process probe | `_server_argv` takes `pgrep`'s first PID, not the listener; a failed duplicate can supply the prefill step | `cli.py:873-885`. Verified live: two PIDs, rank0.log ends `Address already in use` |
| B4 | S9 doctor exits | peer unreachable/401/403 falls through to `return 0` while the local branch returns 1 | `agentcli.py:329-348` vs `298` |
| C15 | S11 swap parser | a `G` suffix parses to 0.0, so swap pressure reads as zero | verified: returns 0.0 |

## P2: usability / maintainability

C13 (supervised context discarded at the hand-off), C14 (`show` prices the window with no mode
while `ps` uses the served mode, `cli.py:623` vs `:481-484`), C16 (`write_omp_entry` treats an
explicit `0` as "not given" and accepts negatives, writing `contextWindow: 0`/`-5`, same
`omp.py:40` entry point as C4, fix owned by S6), C17 (`pgrep_count` dead code, opportunity not
a bug), B8 (`_status` accepts any 200 dict).

## Seam map (from the architecture review)

S1 transport catch set · S2 token bytes · S3 `model_dir` authority · S4 omp YAML
writer/reader · S5 window pricing · S6 explicit-context plumbing · S7 process probe ·
S8 serve-default · S9 doctor exits · S10 peer-pull selection · S11 swap parser.

Four cross-group duplicates that must be counted once:
B1+B2+B6 (one catch tuple) · B2-token+B3 (one fault, both sides) · **B5+C12** (one
resolver) · C4+C8+C9+C13 (two ends of one broken pipe).

## Findings the groups missed

1. **Corrupted-peer masking.** B2/B3's repro shows the relay turns decode/handler
   errors into a bare FIN the client reads as "unreachable", hiding from the doctor
   the exact fault it should count.
2. **`advertised_window` has C4's bug on the read path**. It accepts an unbounded
   hand-edited `contextWindow`.
3. ~~`formatting.py` produced no finding; the CONTEXT column never states which
   mode priced it~~ This is GroupC's C14, not a missed finding. `formatting.py`
   contains no computation, so the fix belongs to the `ps`/`show` call sites in `cli.py`.

## Disproven (recorded so they are not re-hunted)

Real `sysctl` swap parsing works on today's `M`-suffixed output (0.9328 measured); the residual
defect is C15's fail-open on any other unit, where 0.0 reads as "safe", not the historical
field-shift bug · no divide-by-zero anywhere ·
no cached working-set/swap · `advertised_window` does **not** read past its provider
block on the current 4-space file · `use --context` is not recomputed-over on the
direct path · no RSS/`memory_pressure` probe survives in these files · `wait_port`
is dead code (zero production callers) · no streaming client, so the single-shot
contract cannot diverge · all user-influenced shell words are quoted.

## Epic sequencing (one seam owner per file)

1. **S6** (`omp.py`, `cli.py`): C4 first, plus C16's validation and the
   `advertised_window` read-path bound. It is the bug behind today's peer kills:
   40,000 failed in the same sweep as a 38,011 pass, and 34,000 failed at prefill
   step 256 while 34,011 passed at step 128. The step-128 ceiling holds only because
   `MLX_PREFILL_STEP=128` is now pinned in the launchd plist.
   Clamp the explicit value by the *hard* ceilings (packed `context_window()`,
   trained window, sharded prefill ceiling at the pinned step) and by the last
   PROVEN pass (~38,000), not by the 40,000 constant, which failed in today's sweep.
   Not by the swap-derived figure either: that is what made the flag inert.
   Touches `cli.py` like epic 2: sequence, never parallel.
2. **S3** (`config.py`, `cli.py`, `sync.py`): B5+C12, the data-loss path; `sync.py:291`
   holds the destructive `rm -rf` arm. Spans two groups' files and one with no group,
   so it is not a single-owner epic. Touches `cli.py` like epic 1: sequence.
3. **S1/S2** (`api.py`, `agentclient.py`, `supervisor.py`, `launchd.py`): one catch
   tuple plus token validation.
4. **S4** (`omp.py`): writer quoting/indent handling *and* the reader side (C10
   per-entry scoping plus a range check on a hand-edited `contextWindow`). Shares
   `omp.py` with epic 1: sequence, not parallel. Moved up: it can follow epic 1
   immediately while the supervisor arms are gated on GroupA.
5. **S5/S10/S7/S8/S9/S11**: the remaining single-seam fixes. S7 and S8 both edit `cli.py` (`:873-885` vs
   `:800-811`): dispatch as one work item or serially. S11's fix site is
   `pair.swap_used_fraction` (`pair.py:339`), a GroupA file, so it is GroupA-gated
   rather than free to start.

## Outstanding

GroupA (`pair.py`, `supervisor.py`, `launchd.py`, `shell.py`) has not delivered its
findings doc. Given `pair.py` and `supervisor.py` are two of the repo's four lowest-scoring files and
carry the 2-bug-fix history, that group is the largest coverage gap in this hunt and
is not done.
