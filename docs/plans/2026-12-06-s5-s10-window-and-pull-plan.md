# Plan: S5 (window pricing) + S10 (peer-pull selection)

Worktree `fix/s5-s10-window-and-pull`, base `b1a9438`.

Four findings were assigned: **C5, C6, C14** (seam S5) and **C3** (seam S10).
One of them is already fixed, and verifying the other three turned up a fourth
defect that the assigned fix would otherwise have reintroduced. Stated plainly
so the scope is not guessed at:

| id | state at `b1a9438` | evidence |
|---|---|---|
| **C3** | **already fixed** | `cli._pull_peer:240-244` sends `plan.files` when populated, with the fallback documented; `sync.pull_to_peer:218-225` builds a real plan rather than the empty stub that used to trigger the fallback; `tests/unit/test_delete_authority.py:324` covers it |
| **C5** | open | `models.context_budget:661` |
| **C14** | open | `cli.cmd_show:669` |
| **C6** | open | `models._gate_context:737`, reached from `test_model:413` |
| **A14 (new)** | open | `pair.kv_bits_for:681` |

C3 needs no code. Its ticket gets the evidence trail and closes; there is nothing
to change, and writing a fresh downloader would be the second implementation this
repo's rules forbid.

---

## The arithmetic core

One function prices every window: `models.context_budget(name, *, bits, mode)`
(`models.py:622`). Two production paths reach it.

**Path 1 — advertise to omp, and the read-back used by `list`/`ps`/`show`/`use`:**

```
write_omp_entry        omp.py:81
  _advertised_window   omp.py:54   -> context_budget(path, mode=mode)
omp_context_window     omp.py:300  -> context_budget(path, mode=mode)
servable_context       cli.py:644  -> omp_context_window(entry, mode=mode)
  _context_cell        cli.py:346   (list, passes plan mode)
  _ps_row              cli.py:530   (ps, passes served mode)
  cmd_show             cli.py:669   (show, passes NOTHING)          <- C14
```

**Path 2 — the `context` gate:**

```
test_model             models.py:413  -> _gate_context(cluster, path)
  _gate_context        models.py:737  -> context_budget(name)       <- C6
```

Neither gate path passes `mode`, and **no** path passes `bits`.

## C5: KV priced at 8-bit for every model, including fp16 runs

`models.py:661`:

```python
per_token = {
    4: KV_BYTES_PER_TOKEN_4BIT,
    8: KV_BYTES_PER_TOKEN,
}.get(bits or 8, KV_BYTES_PER_TOKEN)
```

Two defects in one line.

1. **`bits` is never passed** by any caller, so every window is priced at 8-bit.
2. **`bits or 8` maps `0` to 8.** `0` is this codebase's spelling of *fp16* —
   `kv_bits_for` returns it, with the docstring "0 means fp16 cache". So even a
   caller that passes the real width gets the 8-bit price for an fp16 run.
3. `KV_BYTES_PER_TOKEN_FP16` (`models.py:68`) is defined and **referenced
   nowhere**. The fp16 branch was never wired up.

**Computed, not measured** (single mode, 16 GiB weights, 17.76 GiB working set,
idle). This is a CONSTRUCTED unit-test case, not something this machine can
reach: `SINGLE_RANK_BUDGET = 0.75` (`pair.py:103`) makes a 16 GiB checkpoint
always plan `shard`, so these three numbers exist to expose the width in the
arithmetic, and they are reproduced by `test_an_fp16_cache_is_priced_at_fp16`:

| pricing | window |
|---|---|
| 8-bit (what every caller gets today) | 14,757 |
| true fp16 width | ~4,150 |
| 4-bit | 26,563 |

Reproduced independently in review, including `ACTIVATION_RESERVE_BYTES`:
headroom 17.76 − 16 − 1 = 816,043,786 B gives 14,757 / 4,150 / 26,563 for the
three widths; the 48,000 target does not bind (14,757 < 48,000), the shard
ceilings do not apply in single mode, and swap was pinned to 0.0.

The window is 3.5× too high for exactly the models that have least headroom —
and `context_budget`'s own docstring says a wrong window here "makes a loaded
machine fail a turn the user was told would fit". Note the ceiling that usually
binds (48,000 target, 32,000/40,000 shard prefill ceiling) hides this on roomy
machines, which is why it survived review — but it does NOT hide everywhere.
Measured on this machine with swap neutralised (`_swap_pressure` → 0, step 256),
the real per-entry delta at `b1a9438` is **not** zero: `gpt-oss-20b-MXFP4-Q4`
plans `single` and runs an fp16 cache (`kv_bits_for` → 0), yet was priced at
8-bit. Its real geometry is 12 full-attention of 24 layers, 8 KV heads, head_dim
64 — 48 KiB/token, so 48,000 is right for it and a flat 192 KiB would have cut it
to 34,674. It was over-advertised only against the flat constant, which is why
the fp16 tier must be derived rather than assumed:

| entry | plan | kv | B/token | window at `b1a9438` | after |
|---|---|---|---|---|---|
| GLM-4.7-Flash-MLX-4bit | pipeline | 0 | 196,608 | 32,000 | 32,000 |
| Inkling-2-Mini-LMq-12.8GB | single | 8 | 196,608 | 32,768 | 32,768 |
| Qwen3-14B-4bit | single | 8 | 327,680 | 40,960 | 40,960 |
| Qwen3-4B-OBL-262k | single | 8 | 294,912 | 48,000 | 48,000 |
| Qwen3-Coder-30B-A3B-Instruct-3bit | single | 8 | 196,608 | 48,000 | 48,000 |
| Qwen3.8-27B-BusinessRewriter-4bit-g128 | single | 8 | 131,072 | 48,000 | 48,000 |
| Ternary-Bonsai-27B-mlx-2bit | single | 8 | 131,072 | 48,000 | 48,000 |
| gpt-oss-20b-MXFP4-Q4 | single | 0 | 49,152 | 48,000 | 48,000 |
| libra-tts | single | 8 | 196,608 | 8,192 | 8,192 |

No entry's advertised window changes. The 8-bit rows are unchanged by
construction; gpt-oss keeps 48,000 because its derived fp16 width (48 KiB) is
cheaper than 8-bit (54 KiB), so passing its real width cannot shrink it.

**Fix.** A new parameter, because the sentinel must be distinguishable:

```python
def context_budget(name: str, *, kv_bits: int | None = None, mode: str = "") -> int:
```

`None` = "not told, use the documented 8-bit default"; `0` = fp16. The fp16
tier is **derived from the model's attention geometry** rather than taken from
the flat measured constant, because that constant describes full-attention
families only:

```python
def kv_bytes_per_token(model_path: str) -> int:
    # 2 (K and V) * full_attention_layers * kv_heads * head_dim * 4 bytes,
    # falling back to KV_BYTES_PER_TOKEN_FP16 when the config cannot be read.
```

Lookup in `context_budget`:

```python
if kv_bits is None:
    kv_bits = 8
if kv_bits == 0:
    per_token = kv_bytes_per_token(directory)
else:
    per_token = {4: KV_BYTES_PER_TOKEN_4BIT,
                 8: KV_BYTES_PER_TOKEN}.get(kv_bits, KV_BYTES_PER_TOKEN)
```

The 4-bit and 8-bit tiers keep their measured constants: they are
post-quantization figures and are what serving actually uses. `context_budget`
already resolves its directory via `weights_dir(name)`; the derived width reuses
that resolved path and does not resolve twice.

Sliding-window layers are omitted from the derived figure, deliberately: they
hold `min(sequence, sliding_window)` tokens, so their per-token cost collapses
past the window, and no sequence length is available where the width is priced.
Omitting them understates by at most their bounded share — and the architecture
that hits this path (`gpt_oss`) is in `pair.MLA_MODEL_TYPES`, so it never gets a
quantized cache but does run fp16, which is exactly the case the derived width
serves.

Rename `bits` → `kv_bits` rather than keeping the name: `bits` reads as
"quantization bits of something" at every call site, and half the callers would
be tempted to pass the *weights* quantization (4, 3, 2) — an error worth making
impossible in the signature.

The keyword is not public API. Corrected caller inventory, verified:
**two production** callers, both keyword-free and unchanged (`models.py:737`,
`omp.py:300`), and **five** test call sites, all in `tests/unit/test_core.py` —
`:616`, `:627`, `:2512`, `:2642` call it without the keyword and need nothing,
while **`:2438` passes `bits=bits` by keyword and must be edited**. There is no
`context_budget` call in `test_learned_behaviour.py`; `:585` there records that
it deliberately does not use this function.

One property of the lookup is deliberate and worth stating: an **unknown** width
falls to the 8-bit default. 8-bit is the tier serving uses unless told otherwise,
so an unpriced width keeps today's number; and where fp16 is the more expensive
tier (a full-attention model at 192 KiB against 54 KiB) that choice only ever
shrinks the window, never widens it past what the machine holds. A
mixed-attention model's derived fp16 width can be *cheaper* than 8-bit (gpt-oss:
48 KiB against 54 KiB), and there the 8-bit fallback is the more conservative
answer too — it prices the cache at more than it costs, which can only make the
advertised window smaller than the truth.

Callers stop guessing and ask the authority: `pair.kv_bits_for(path, mode=mode)`.

## A14 (new, found while fixing C5): `kv_bits_for` mishandles the sharded spellings

`pair.py:681`:

```python
if mode == "shard":
    return 0
```

But `serve_plan`/`_serving_mode` return `SERVE_SINGLE`, `SERVE_PIPELINE` or
`SERVE_TENSOR` (`pair.py:452-454`) — the literal `"shard"` is a test-only
spelling. **Measured** on `Qwen3-Coder-30B-A3B-Instruct-3bit` (non-MLA, so the
MLA branch does not mask it):

```
mode=single    -> 8
mode=shard     -> 0     <- the only one handled
mode=pipeline  -> 8     <- sharded, but reports a quantized cache
mode=tensor    -> 8
```

This contradicts the function's own first line, "Always 0 when sharding. […] the
quantized cache's dtype takes part in the attention collectives, so the two ranks
disagree numerically as soon as it is on." The launcher is safe today only
because `rank0_command:635` gates the flag on `mode == "single"`, so the bad `8`
is computed and discarded. It still lies to `rank1_flags:698` and would lie to my
C5 caller, which would then price a pipelined run as 8-bit — reintroducing C5
under a new name.

**Fix.** One predicate, one place:

```python
SHARDED_MODES = frozenset({"shard", SERVE_PIPELINE, SERVE_TENSOR})

def is_sharded(mode: str) -> bool:
    """Whether `mode` splits the model across ranks.

    Three spellings: `serve_plan` returns the pipeline/tensor variants, while
    `"shard"` is the older request spelling that `_serving_mode` normalizes.
    """
    return mode in SHARDED_MODES
```

`kv_bits_for` uses it, and `context_budget`'s existing shard-ceiling test
(`models.py:681`, `mode in ("shard", SERVE_PIPELINE, SERVE_TENSOR)`) is replaced
by it — same condition, already written three different ways in two modules.
`rank0_command`'s `mode == "single"` gate is left alone: it asks the opposite
question and is correct.

## C6: the gate proves a window the pair cannot serve

`test_model:380` resolves `serving_mode` from `pair._serving_mode` and uses it for
`_gate_memory`, then throws it away:

```python
serving_mode = pair._serving_mode(path, mode)     # :380
results["memory"] = _gate_memory(path, shell, mode=serving_mode)
...
results["context"] = _gate_context(cluster, path)  # :413  no mode
```

so `_gate_context` calls `context_budget(name)` with no mode and no bits. For a
sharded model that prices the **whole checkpoint** against this Mac's headroom
instead of its own stage (`resident_weights` is mode-aware), producing a number
the pair cannot serve. The gate then asks the server for that many tokens — the
turn fails — or, when the shard ceiling happens to bind, passes while having
proven nothing about the mode actually being served.

**Fix.** Thread the resolved mode, and take the width from the same authority:

```python
def _gate_context(cluster: Cluster, name: str, *, mode: str = "") -> bool:
    kv = pair.kv_bits_for(str(weights_dir(name)), mode=mode or "single")
    target_tokens = context_budget(name, kv_bits=kv, mode=mode)
```

`test_model` passes the `serving_mode` it already holds. The packed branch is
untouched — it has its own budget (`_gate_context_packed`), because `lamq serve`
enforces `--context` rather than an MLX KV cache.

## C14: `show` prices with no mode, `ps` with the served one

`cli.cmd_show:669` calls `servable_context(entry)` with no mode while `_ps_row`
passes `served_mode or "shard"` (`cli.py:530`). The two commands then print
different CONTEXT numbers for the same model — which is the exact complaint
`servable_context`'s docstring records ("`mlxshard ps` printed the config's
trained window while `mlxshard use` told omp the servable one").

**Measured here**, with swap pressure removed so the term is visible
(`advertised_window` neutralised so omp's recorded value does not short-circuit
the computation):

```
serve_plan(GLM-4.7-Flash-MLX-4bit) -> pipeline
  show  (no mode)  -> 20679
  ps    (pipeline) -> 32000
  ps    (shard)    -> 32000
  single           -> 20679
```

**11,321 tokens of disagreement for one model**, and `show` prints the
whole-checkpoint figure that `servable_context`'s own docstring names as the bug
it was written to fix. On a machine under swap pressure both read 24,000 and the
defect hides — which is why it survived.

**Fix.** Resolve the mode the way `ps` does, and reuse this tree's existing
resolver rather than a second one:

```python
from .pair import serve_plan, is_sharded
plan = serve_plan(str(path))
served = servable_context(entry, mode=("shard" if plan == SERVE_SINGLE else plan))
```

Note `serve_plan` returns `"unsupported"` too, so the mapping is explicit rather
than `plan or "shard"`. `_ps_row`'s `served_mode or "shard"` stays as it is: it
describes a *running* server, and `_served_mode` legitimately returns `""` when
nothing is up.

C14's wording in the consolidated review says the CONTEXT column "never states
which mode priced it". Printing the mode beside the number is a **formatting**
change that the `ps` table's column set would have to grow for, and
`formatting.py` contains no computation (recorded in the review itself). Out of
scope for this work item: the fix here is that the two commands agree.

## Tests

Each fails at `b1a9438`, and each is named for the bug it pins.

**C5** — `tests/unit/test_core.py`, beside the existing budget helper (:2427):

- `test_an_fp16_cache_is_priced_at_fp16`: tight headroom so the KV term binds;
  `kv_bits=0` must be **strictly lower** than `kv_bits=8` and equal to the
  arithmetic expectation. Fails at HEAD because `kv_bits` does not exist, and
  would fail a naive `bits or 8` fix by returning the 8-bit value.
- `test_the_default_is_the_documented_eight_bits`: `kv_bits=None` equals
  `kv_bits=8`, pinning that the sentinel did not silently become fp16.
- `test_an_unknown_width_is_priced_as_eight_bits`: `kv_bits=3` does not raise and
  does not divide by a missing key.
- `test_a_mixed_attention_model_is_not_priced_at_192_kib`: a temp config with 24
  layers, 12 full-attention, 8 KV heads and head_dim 64 derives 48 KiB/token, and
  `context_budget` at that width is **above** the 8-bit figure rather than the 28%
  cut a flat 192 KiB gives (real measurement: 48,000 → 34,674).
- `test_an_unreadable_config_keeps_the_measured_constant`: an empty directory
  yields `KV_BYTES_PER_TOKEN_FP16`, so nothing regresses when geometry cannot be
  read.

**A14** — `tests/unit/test_core.py` (pair section):

- `test_pipeline_and_tensor_are_sharded`: `is_sharded` true for the three
  spellings, false for `"single"` and `"unsupported"`.
- `test_a_pipelined_run_is_priced_with_an_fp16_cache`: `kv_bits_for(non-MLA,
  mode="pipeline") == 0`. Construct against a real non-MLA model directory, else
  monkeypatch `model_type_of` to a non-MLA type — the MLA branch must not be what
  makes it pass.

**C6** — `tests/unit/test_core.py`, and **two existing fixtures must be updated
in the same edit** because adding a keyword breaks them:

- `tests/unit/test_core.py:593` monkeypatches `_gate_context` as `lambda *a: True`
- `tests/unit/test_learned_behaviour.py:128` monkeypatches it as
  `lambda cluster, name: True`

Both raise `TypeError: unexpected keyword argument 'mode'` when `test_model`
starts passing it — verified in the REPL, not assumed. Give each `**kw`.

New test, `test_the_context_gate_proves_the_served_mode`: monkeypatch
`_gate_context` to record its kwargs, assert `mode` equals what `_serving_mode`
returned, and that the `memory` and `context` gates agree. Fails at HEAD with
`mode` absent from the call.

**C14** — `tests/unit/test_core.py`:

- `test_show_and_ps_agree_on_the_context`: pin `servable_context` to echo its
  `mode`, assert `cmd_show` passes the same mode `_ps_row` would. Fails at HEAD
  because `show` passes none.

## Non-goals, stated so they are not silently widened

- **C3**: no code change; the ticket closes on evidence.
- **The CONTEXT column naming its mode** (C14's literal wording): a `ps` table
  format decision, not pricing. Follow-up ticket if wanted.
- **C13** (supervised context discarded at the hand-off) is seam S6, not S5.
- **`_advertised_window` accepting an unbounded hand-edited `contextWindow`** —
  the "findings the groups missed" list item — is a *validation* fix in `omp.py`
  and would change what an existing configured value means. Not this work item.
- No new module, no second resolver: `kv_bits_for` stays the single authority for
  cache width, `serve_plan` the single authority for mode.

## Verification

`uvx ruff check` + `format --check`, then the full unit suite (919 at base).
Plus a live read: `mlxshard list` and `mlxshard ps` on this machine must print
CONTEXT values consistent with each other and with `show`, and the values must be
unchanged for the models whose plan is `single` with 8-bit KV (no regression on
the eight entries measured above).
