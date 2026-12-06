# Plan: S6 — explicit context plumbing (C4, C8, C9, C13, C16)

Worktree `fix/s6-context-plumbing`, base `5dac1fb`.

One seam, one pipe: `flag -> omp write -> process start -> omp read`. Each finding
is a place the pipe loses the user's decision, or invents one.

| id | state at `5dac1fb` | evidence |
|---|---|---|
| **C9** | **already fixed** | `cmd_test` rejects `--context` with `EXIT_USAGE` (`cli.py:709-711`) and says why |
| **C16** | **CLI arm fixed, API arm open** | `_reject_bad_context` exists (`cli.py:742-759`) and both `use`/`serve` call it; `write_omp_entry(..., context=-5)` still writes `-5` |
| **C4** | **PARTIAL** | the trained window is clamped; the sharded prefill ceiling is not |
| **C8** | open | `cli.py:794` resolves the mode without `context_tokens`; `:809` passes them |
| **C13** | open | `_hand_to_supervisor` carries no mode and no window |

Nothing is proposed for C9. It is verified fixed and will be closed on evidence.

---

## C4: the explicit window is clamped by the model, not by the pair

`omp._advertised_window`:

```python
    if context is None:
        return omp_context_window(entry, mode=mode)
    ceiling = context_window(_model_path(entry))
    return min(context, ceiling) if ceiling else context
```

`context_window` answers the **model's** ceiling (`max_position_embeddings`, or a
packed server's enforced `--context`). It knows nothing about the **pair's**
ceiling, which is a property of prefill memory, not of the checkpoint.

**Measured** on `Qwen3-14B-4bit` (trained 40,960, sharded ceiling 32,000 at the
pinned step 256):

| `--context` | omp `contextWindow` | pair can serve |
|---|---|---|
| 100,000 | 40,960 | 32,000 |
| **40,000** | **40,000** | **32,000** |
| 32,000 | 32,000 | 32,000 |
| unset | 24,000 | 24,000 |

So an explicit 40,000 tells omp to plan 8,000 tokens that die at prefill — and
`SHARD_PREFILL_CEILING`'s own docstring records 40,028 OOM'ing at 20,224 tokens of
prefill. The derive path already respects this ceiling because it goes through
`models.context_budget`; the explicit path bypasses it entirely.

**Fix.** Clamp the explicit value by the ceiling that applies to the mode it will
run in:

```python
    if context is None:
        return omp_context_window(entry, mode=mode)
    ceiling = _hard_ceiling(entry, mode=mode)
    return min(context, ceiling) if ceiling else context
```

The `if ceiling` is not defensive noise: `0` means *unknown*, and
`min(context, 0)` writes `contextWindow: 0` — the exact bug C16 opens with. The
existing model-term code already has this shape (`omp.py:56-57`), so it is not a
new convention. Every ceiling below states when it can be 0.

with one helper, so the rule is written once:

**Packed first.** `registry.context_window` already returns a packed server's
enforced `--context` (32,768), which is the real ceiling for those weights and
must never be lowered by the pair's shard ceiling — packed weights never shard.
So `_hard_ceiling` returns the packed value outright when `packed.is_packed`,
and only otherwise takes the smaller non-zero of the model term and
`prefill_ceiling(mode)`.

```python
def _hard_ceiling(entry: ModelEntry, *, mode: str = "") -> int:
    """The largest window this model can be served at, in this mode.

    Two independent facts, whichever is smaller: what the model accepts (its
    trained window, or a packed server's enforced `--context`), and what the pair
    survives. The second is not a property of the checkpoint — a 40,960-token
    model still dies at 40,000 tokens of prefill on this pair — so it cannot come
    from `context_window`.

    `0` means "unknown" for both, and unknown clamps nothing: `min(v, 0)` would
    write `contextWindow: 0`.
    """
```

Ceiling selection reuses what `context_budget` already does — do not re-derive
it. `models.context_budget:788-805` computes exactly this pair term:
`SHARD_PREFILL_CEILING` when `_effective_prefill_step(PREFILL_STEP_SIZE) <= 128`
else `SHARD_PREFILL_CEILING_SMALL_STEP`, applied when `pair.is_sharded(mode)`.

**Extract it as `models.prefill_ceiling()` with NO step argument.** The step must
be resolved inside the function, not supplied by the caller: two callers able to
pass different steps is precisely the hazard `_effective_prefill_step` exists to
close (its docstring records a server running 256 while the configured value said
otherwise). `prefill_ceiling` therefore does its own
`_effective_prefill_step(PREFILL_STEP_SIZE)`, returns 0 when `pair.is_sharded`
is false for the mode it is asked about, and both `context_budget` and
`omp._hard_ceiling` call it. `context_budget` keeps its swap-halving and KV
arithmetic; only the ceiling choice moves out.

Signature: `prefill_ceiling(mode: str) -> int`, returning `0` for an unsharded
mode so the caller's `if ceiling` guard covers both "not sharded" and "unknown"
with one test.

The epic note said to bound by "the last PROVEN pass (~38,000), not by the 40,000
constant". That instruction is already satisfied by the constants themselves,
which were measured after the note was written: `SHARD_PREFILL_CEILING_SMALL_STEP`
is 40,000 *because* a 40,030-token prompt completed 3/3 at step 128, and 32,000 is
the step-256 figure with a clean 3/3. Inventing a 38,000 between them would be a
number with no measurement behind it; using the proven ceiling for the step the
server is actually running with is the same intent, done honestly.

Deliberately **not** clamped by the swap-derived figure: that is what made
`--context` inert in `514b2ab`, and the flag exists so a user can override a
pessimistic reading after freeing memory.

### The read path has the same bug

`omp.advertised_window(name)` returns the file's integer verbatim, and
`cli.servable_context` gives it absolute priority (`cli.py:621-645`). So a
hand-edited or stale `contextWindow: 100000` propagates into `ps`, `list`, `show`
and `_warn_if_window_short` as if it were servable. The consolidated review filed
this as "a finding the groups missed" rather than a numbered one; it belongs to
this seam and is fixed here for the same reason as the write path.

**Fix.** Bound what the read returns, at the reader:

```python
def advertised_window(name: str, *, entry: ModelEntry | None = None, mode: str = "") -> int:
```

Too many call sites to change shape: instead add the bound inside
`servable_context` (the single place that *interprets* the number), which already
holds the entry and the mode:

```python
    advertised = advertised_window(entry.name)
    if advertised:
        ceiling = _hard_ceiling(entry, mode=mode)
        return min(advertised, ceiling) if ceiling else advertised
```

Same `if ceiling` guard as the write path, for the same reason: in single mode
with an unreadable config, `_hard_ceiling` is 0 and `min(advertised, 0)` would
report a window of **0 tokens** — turning a working machine's read path into the
`contextWindow: 0` bug rather than merely failing to bound it.

`advertised_window` therefore stays an honest mirror of the file — useful for
"what is configured" — while every consumer reads a window that can actually be
served. A test pins that a hand-edited 100,000 reports the ceiling.

**One consumer stays unbounded, deliberately**: `cli._served_window`
(`cli.py:528`, `:1647`) is `ps`'s fallback for a model that is *serving but not in
the registry*. There is no entry to price and no known mode, so any ceiling there
would be invented. It reports the file's number, which is all that is known about
an unregistered model, and the plan names it rather than silently bounding it.

## C8: the mode is resolved twice, from different inputs

`cli.cmd_use`:

```python
    serving_mode = pair._serving_mode(path, mode)          # :794  no context
    _warn_if_window_short(name, entry, serving_mode)
    ...
    started = pair.start(..., mode=mode, context_tokens=context)   # :809  with context
```

`pair.start` recomputes `_serving_mode(path, mode, context_tokens=context)`, and
mode is chosen by context length, so the two answers differ exactly when the flag
matters. **Measured** on `Qwen3-14B-4bit` (fits one Mac):

```
_serving_mode(p, "")                    -> single
_serving_mode(p, "", context_tokens=40000) -> shard
```

`_record_and_point_omp(entry, serving_mode, ...)` then writes
`_mode_label(path, mode="single")` = `" (this Mac)"` and a single-Mac window — for
a pair that started sharded.

**Fix.** Resolve once, with the same inputs `pair.start` will use — **except for
packed weights**, where resolving at all is wrong:

```python
    packed_model = packed.is_packed(_weights_path(entry))
    serving_mode = "" if packed_model else pair._serving_mode(path, mode, context_tokens=context)
```

and pass `serving_mode` to `pair.start`. For mlx-lm that makes the recomputation
a no-op rather than a second opinion: `_serving_mode` returns early on
`if mode in ("single", "shard")`, and it can only ever answer one of those two,
so every resolved value re-resolves to itself (verified for all four
mode/context combinations). `_warn_if_window_short` then warns about the mode
that will actually run, which is the point of resolving it early.

**The packed exception is not a detail; getting it wrong is a regression.**
`pair.start` dispatches packed *before* it resolves the mode (`pair.py:1025-1030`)
and that branch refuses `mode == "shard"` outright. `_serving_mode` decides by
context length, which assumes sharding is available — a packed checkpoint has no
`shard()` at all, so its answer is meaningless there. Measured:

| model | packed | `_serving_mode(ctx=40000)` | `pair.start(mode=that)` |
|---|---|---|---|
| `Inkling-2-Mini-LMq-12.8GB` | **yes** | `shard` | **refused** |
| `Qwen3-14B-4bit` | no | `shard` | starts |

So passing the resolved mode unconditionally would break
`use Inkling --context 40000`, which works today. Packed keeps the user's flag and
lets `pair.start` be the authority, with its own refusal message.

## C13: the supervisor discards the decision

When a supervisor owns the port, `cmd_use` writes the omp entry and calls
`_hand_to_supervisor(entry)`, which records the default and returns. The
supervisor then starts the child from `_resident_mode(path)` →
`_serving_mode(path, "")` — **no context, no mode** — so:

- `use --context 40000` on a model that fits one Mac advertises sharded-sized
  windows to omp while the supervisor loads it single-Mac;
- `use --mode shard` is discarded the same way.

There is no channel: `Supervisor.start` takes a path and nothing else.

**Fix.** Record the decision where both processes already agree on facts: the
same `defaults.json` the supervisor already reads for *which* model to load.

**The shape matters, and the obvious one is wrong.** `defaults.json` is a flat
map of `kind -> name`, and every reader depends on that: `kinds.default_name`
does `str(blob.get(normalize(kind)) or "")`. Writing an OBJECT there is not an
extension, it is corruption — measured:

| file content | `default_name("llm")` |
|---|---|
| `{"llm": "GLM-4.7", "llm_mode": "shard"}` | `"GLM-4.7"` ✓ |
| `{"llm": {"name": "GLM-4.7", ...}}` | `"{'name': 'GLM-4.7', ...}"` ✗ |

So the decision goes in **sibling keys**, leaving every existing value a string:

```json
{"llm": "GLM-4.7-Flash-MLX-4bit", "llm_mode": "shard", "llm_context": 32000}
```

`default_name` is untouched and still answers correctly; `kinds` gains
`default_choice(kind) -> (mode, context)` for the two new keys, and `set_default`
gains the optional arguments:

```python
def set_default(kind: str, name: str, *, mode: str = "", context: int | None = None) -> bool:
```

Both default to empty, so every existing caller keeps working unchanged and an
old file reads as `("", None)` — the supervisor then behaves exactly as today.
Keys are per-kind (`llm_mode`) rather than global because `defaults.json` already
keys by kind, and a global pair would silently apply a vision model's window to
the LLM.

The supervisor reads them in `_resident_mode`/`start`, and
`_hand_to_supervisor(entry, mode=serving_mode, context=context)` writes them. This
is the smallest honest channel: same file, already consulted for *which* model, so
no second source of truth, and it survives a supervisor restart — which is exactly
the "stale until restart" the finding describes.

A recorded mode that no longer fits the machine is not a new hazard: the
supervisor already resolves the mode from the weights path on every start, so the
recorded value is a *request* passed as `mode=` to `_serving_mode`, which honours
an explicit mode only when it is valid and falls back otherwise.

## C16: the API accepts what the CLI rejects

`_reject_bad_context` guards `use` and `serve`. `write_omp_entry` itself still
writes whatever it is given — **measured**: `context=-5` → `contextWindow: -5`,
`context=0` → `0`, `context=1` → `1`.

The docstring justifies this ("that returns `bool` for write failures, and a bad
flag must not look like a failed write"), and the CLI-level check is the right
*primary* guard because a usage error deserves a usage exit code. But the API is
public within the package and the invariant is stated in its own docstring, so the
function must not silently violate it.

**Fix.** Keep `_reject_bad_context` as the user-facing guard, and make
`_advertised_window` enforce the invariant instead of documenting it:

```python
    if context is not None and context <= 0:
        raise ValueError(f"context must be positive, not {context}")
```

A `raise` rather than a silent `None`: a caller that skipped validation has a bug,
and a silently-corrected window is how the `0`-means-unset bug hid in the first
place. `write_omp_entry`'s docstring then describes behaviour that is true.

## Tests

Each fails at `5dac1fb` unless marked.

**C4**
- `test_an_explicit_window_is_clamped_by_the_shard_prefill_ceiling`: shard mode,
  step 256 `--context 40000` → 32,000. Fails at base (returns 40,000).
- `test_an_explicit_window_is_not_clamped_by_swap`: pin swap above the danger
  line, explicit 30,000 on a shard with a 32,000 ceiling → 30,000, NOT 15,000.
  Guards the `514b2ab` property that the flag is not inert. Passes at base; it is
  a guard, and its docstring says so.
- `test_a_packed_server_clamps_to_its_enforced_context`: packed entry, explicit
  above `packed.context_window()` → that value.
- `test_a_hand_edited_window_is_not_reported_as_servable`: write 100,000 into the
  file directly, `servable_context` reports the ceiling. Fails at base.

**C8**
- `test_use_resolves_the_mode_with_the_context_it_was_given`: `cmd_use` with
  `--context` above the crossover records the shard mode label. Fails at base
  (records `single`).
- `test_the_warning_describes_the_mode_that_will_run`: `_warn_if_window_short`
  receives the context-derived mode.

**C13**
- `test_the_supervisor_is_told_the_mode_and_window`: `_hand_to_supervisor` records
  both; `_resident_mode`/`start` reads them. Fails at base (nothing recorded).
- `test_a_default_without_a_recorded_mode_still_loads`: an old `defaults.json`
  naming only a model behaves exactly as today. Passes at base; a migration guard.

**C16**
- `test_a_zero_context_is_refused_by_the_writer`: `ValueError`. Fails at base
  (writes 0).
- `test_a_negative_context_is_refused_by_the_writer`: `ValueError`. Fails at base.

**C9** — no test; already covered by the existing `EXIT_USAGE` path. Verify it
still passes.

## Non-goals

- **C10** (`advertised_window` pairing name and window per entry) is already fixed
  in the read path's rewrite; the code above it is the fixed version. Not re-opened.
- **C17** (`pgrep_count` dead code) is S7's leftover and not context plumbing.
- Not changing `CONTEXT_TARGET_TOKENS`, either prefill ceiling, or the swap
  halving rule: this work item changes *where* the ceilings are applied, not what
  they are.
- Not adding a supervisor control endpoint; see C13.

## Verification

`uvx ruff check` + `format --check`, the full unit suite (951 at base), then the
measurement table re-run for C4 (40000 → 32000), C8 (`_serving_mode` single vs
shard), and C16 (the three rejected values), plus a live `mlxshard list` to
confirm no advertised window exceeds its model's ceiling.
