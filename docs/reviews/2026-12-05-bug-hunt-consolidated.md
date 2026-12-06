# Bug hunt consolidated: shardly, 2026-12-05

Hunt scope: `src/shardly/`, groups A/B/C. Index at HEAD `aa4d7c4`.
Status: **all three groups delivered and reviewed.** B and C reviewed by
code-reviewer and architect-reviewer; A verified by me against the source.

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

### GroupA additions (delivered 1h10m, 14 findings, 4 corroborated live)

These arrived after the first consolidation and change the P0 set: two of them
mean the supervisor cannot do its job at all.

| id | seam | severity | what breaks | evidence |
|---|---|---|---|---|
| **A1** | S13 supervisor idle | **correctness (eviction never fires)** | `is_wedged(self.cluster)` probes the supervisor's own client port 8420, not the model's 8421, so every 5s repair probe re-arms the 300s idle clock. A sharded model is never evicted. | `supervisor.py:292-294`, `pair.py:1247`, `config.py:486`. Verified: `api_base` is `127.0.0.1:{api_port}`, and `self.upstream` is `api_port + 1`. Log shows 55,128 probe POSTs |
| **A2b** | S13 supervisor lifecycle | **crash (orphaned model)** | no SIGTERM handler plus `start_new_session=True`, so `bootout`/`kill` orphans the loaded model on 8421 | `supervisor.py:648-662`, `shell.py:265` |
| **A5** | S13 supervisor cleanup | **data-loss (kills healthy pair)** | `kill_leaks` reports specific pids then runs a blanket `pkill -9 -f SERVER_PATTERN` and peer-kills; it never kills the pids it found | `pair.py:1528-1536`. Verified by reading the body |
| **A3** | S7 process probe | **correctness (commands no-op)** | `SUPERVISOR_PATTERN` is unescaped, so the `.` matches `/`: any editor with `src/shardly/supervisor.py` open reads as a live supervisor, and `use`/`serve` silently skip their work | `pair.py:72`, used at `:1373`, `:1388`. Proven: `vim src/shardly/supervisor.py` matches the pattern. **Introduced in commit `c4eda17`** |
| A4 | S13 | correctness | every `/health` read cold-starts 15.7 GiB, because health is proxied to a port the supervisor loads on demand | `supervisor.py:510-529`, `api.py:98` |
| A6 | S13 | correctness | `in_flight` TOCTOU across the 10s probe can kill a busy pair | `supervisor.py:286-298` |
| A7 | S13 | correctness | `_mode != "shard"` gate leaves single-Mac wedges unrepaired | `supervisor.py:281-282` |
| A8 | S1 | security | unbounded `Content-Length` on an unauthenticated port | `supervisor.py:565-577` |
| A12/A13 | S7 | usability | `head -1` of pgrep can select the ssh wrapper; `live_ranks` counts it as a server | `pair.py:170-185`, `:1288-1296`, reproduced |

Two of these are mine: **A3** came from `c4eda17` (my supervisor-pattern fix), and
**C4** came from `514b2ab`. Both were "fixes" that traded one silent bug for another.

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

0. **S13** (`supervisor.py`): A1 and A5 first. A1 means the supervisor never evicts
   in shard mode, which is the whole reason it exists. A5 means "kill the leaks" is a
   blanket pkill that can take down a healthy pair. Both are single-file and
   independent of the context work.
1. **S7** (`pair.py`): A3, the unescaped dot that silently no-ops `use`/`serve`
   whenever an editor has `supervisor.py` open. Mine, from `c4eda17`.
2. **S6** (`omp.py`, `cli.py`): C4 first, plus C16's validation and the
   `advertised_window` read-path bound. It is the bug behind today's peer kills:
   40,000 failed in the same sweep as a 38,011 pass, and 34,000 failed at prefill
   step 256 while 34,011 passed at step 128. The step-128 ceiling holds only because
   `SHARDLY_PREFILL_STEP=128` is now pinned in the launchd plist.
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

## GroupA review status

GroupA delivered 14 findings after the first consolidation. I verified its four
highest-severity claims directly against the source: **A1** (`is_wedged` probes 8420
not 8421, proven by reading `api_base` and `self.upstream`), **A3** (the unescaped dot
matches a path, proven with a shell test), **A5** (blanket `pkill` instead of the
reported pids, visible in the function body), **A2b** (no SIGTERM handler).

It was not re-reviewed by a second agent. That is the one review step this hunt did
not complete, so the fix phase should require a regression test for A1 and A5 before
either is believed fixed.
