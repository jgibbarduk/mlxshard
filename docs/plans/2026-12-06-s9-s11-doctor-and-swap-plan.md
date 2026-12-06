# Plan: S9 (doctor exits) + S11 (swap parser)

Worktree `fix/s9-s11-doctor-exits`, base `4a881f9`.

Two findings, one per seam, and they are unrelated except that both are about a
fault being reported as health:

| id | seam | state | evidence |
|---|---|---|---|
| **C15** | S11 swap parser | open, reproduced | `pair.swap_used_fraction` returns `0.0` — "safe" — for every unit but `M` |
| **B4** | S9 doctor exits | open, but part of it is *deliberate* | `agentcli.agent_check` `:329-348` vs `:298` |

---

## C15: `swap_used_fraction` fails open on any unit but `M`

`pair.py` today:

```python
numbers = re.findall(r"(?:total|used)\s*=\s*([\d.]+)M", out)
if len(numbers) < 2:
    return 0.0
total, used = float(numbers[0]), float(numbers[1])
return used / total if total > 0 else 0.0
```

The `M` is a literal in the pattern, so any other unit matches nothing and the
function answers `0.0`. **Reproduced** by feeding it the five plausible forms:

| `vm.swapusage` output | result |
|---|---|
| `total = 7168.00M used = 6897.00M …` (today) | 0.962 ✓ |
| `total = 7.00G used = 6.00G …` | **0.0** |
| `total = 7168000K used = 6897000K …` | **0.0** |
| `total = 14.00G used = 13.20G` | **0.0** |
| `total = 7516192768 used = 7230263296` (bytes) | **0.0** |

`0.0` is not a neutral value in this codebase: it is read as "no pressure". Every
consumer compares `>= SWAP_DANGER` (0.80) —
`models.context_budget:807` (halves the advertised window),
`pair.start:945` (warns before a load),
`pair.py:1036`, `cli.py:1238` — so a unit change on a macOS update silently
disables the entire swap-safety policy, and the failure it guards against is a
prefill OOM that looks like a model that is too large.

**Fix.** Parse the unit, and do not invent a number when nothing parses:

```python
_UNIT_BYTES = {"K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40}

def _swap_bytes(raw: str) -> float | None:
    """`'6897.00M'` -> bytes. A bare number is bytes. None when unreadable."""
    match = re.fullmatch(r"\s*([\d.]+)\s*([KMGT])?\s*", raw)
    if match is None:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    unit = match.group(2)
    return value * _UNIT_BYTES[unit] if unit else value
```

and `swap_used_fraction` matches `(?:total|used)\s*=\s*([\d.]+\s*[KMGT]?)` — unit
optional rather than literal — converting each through `_swap_bytes`. A ratio is
unit-free, so `7G / 6G` and `7168M / 6897M` give the same answer; that is the
property worth pinning.

**The unmeasurable case must not answer 0.0.** Returning "safe" when the format
changed is the defect. But the first draft of this plan proposed returning
`SWAP_DANGER` as a sentinel, and review disproved it: **a genuine reading can be
exactly `0.80`** (`14336.0/17920.0` and `2048.0/2560.0` both compare `== 0.80`,
verified in this repo's Python, and `.00M` granularity on macOS output makes such
a ratio real). A sentinel that is a legal value cannot be told apart from it,
and every attempt to force the distinction then corrupts the policy — the first
draft changed two consumers to `> SWAP_DANGER`, which would have **silently
muted a genuine at-the-line machine's load warning and doctor exit**, while
`context_budget` kept halving on `>=`. Three consumers, two boundaries, one
number.

**The signature becomes `float | None`.** `None` is the only value a division can
never produce, so it is the honest failure channel:

```python
def swap_used_fraction() -> float | None:
    """Fraction of swap in use, or None when the output could not be parsed.

    0.0 means MEASURED AND IDLE. The two were the same value before, which is
    how a unit change on a macOS update made an unreadable machine look safe:
    every consumer reads 0.0 as "no pressure" and the whole swap-safety policy
    is silently disabled.
    """
```

and a single mapping helper beside it, so no caller writes the fallback itself:

```python
def swap_pressure() -> float:
    """`swap_used_fraction` for the policy comparisons: unparseable reads at the line.

    AT the line, not over it: every consumer tests `>= SWAP_DANGER`, so this
    halves the advertised window and warns before a load, but no gate refuses to
    start. A format nobody has seen degrades to "conservative and loud", never to
    "shardly will not run".
    """
    measured = swap_used_fraction()
    return SWAP_DANGER if measured is None else measured
```

`models._swap_pressure` (`models.py:853`) delegates to `swap_pressure()` and
keeps its `>=` test; `pair.py:944` and `pair.py:1036` call `swap_pressure()` and
keep `>=`; `cli._check_swap` calls `swap_used_fraction()` directly so it can tell
the two apart. **No threshold, direction or constant changes.**

**The sentinel must not be rendered as a measurement.** `cli._check_swap` builds
`f"memory: {pressure:.0%} of swap allocated"`, so an unparseable machine would
print "80% of swap allocated" — a fabricated reading in the one command whose job
is honest readings. One formatter in `pair` (both consumers already import it):

```python
def swap_text(measured: float | None) -> str:
    """A reading for a message, or the word for one that could not be read."""
    return "unmeasurable" if measured is None else f"{measured:.0%}"
```

`_check_swap` prints `f"memory: swap {pair.swap_text(measured)} allocated"` and
returns 1 only for a real reading above `SWAP_DANGER`; an unparseable one is
reported as unmeasurable and does not fail the check, because the gate that
matters (`context_budget`) has already gone conservative.

A genuinely unreadable `sysctl` (missing binary, timeout) still returns `0.0`:
the probe is an optimisation and a machine without `sysctl` is not a machine in
swap danger. Only *parsed-nothing-from-real-output* is ambiguous, and that is the
case being changed.

## B4: the peer half of `doctor` cannot fail

`agentcli.agent_check` has two halves. The local half returns `1` for
`unreachable`, `401`, `403`, and "not healthy" (`:288-315`). The peer half
(`:329-348`) prints a diagnosis for `401`, `403` and `unreachable` and returns
**`0`** in all three, so:

- a configured peer whose agent is asleep contributes **zero** to doctor's
  problem count — and the local half returning `1` for the identical condition is
  the asymmetry the finding names;
- the final `print("agent: loaded and answering — peer …")` is reached for any
  status that is not 401/403, **including 500**.

**The 401 must stay `0`, and this is not an oversight to "fix".** The comment at
`:334-337` records why: a fresh pair has not run `sync token` yet, so failing
doctor would make every new pair look broken. That reasoning is correct and the
fix must not discard it. The asymmetry is only wrong for the two cases the
comment does *not* cover:

| peer state | today | after |
|---|---|---|
| 401 (token differs, fresh pair) | 0, named | **0**, named — unchanged, documented |
| 403 (Host refused) | 0 | **1** — a real misconfiguration |
| unreachable (peer asleep/off) | 0 | **1** — a configured peer that cannot be reached |
| 500 / any non-OK | 0, prints "answering" | **1** — a server error is not health |
| 200 | 0 | 0 |

403 and "unreachable" are genuine faults: they are not the fresh-pair state, they
cannot be fixed by the fix the message names, and the local half already fails for
the equivalent condition.

**One gate, not a status ladder.** Rather than adding arms for 500 and whatever
comes next, the fall-through after the 401 branch becomes:

```python
    if not answer.ok:
        print(f"agent: loaded and answering; the peer agent is NOT healthy "
              f"({answer.error()}) — fix: shardly agent install --peer")
        return 1
    print(f"agent: loaded and answering — peer {peer}")
    return 0
```

That single test covers a 500, a malformed 200 (a body that is not a dict leaves
`payload=None`, so `Result.ok` is False), and any future non-OK status — one
branch instead of one per code, reusing the constant the local half already
tests. It also stops a broken peer being reported as "answering".

**The unreachable sentence must keep `answer.error()`.** Review found that this
branch is reached by two different faults: a peer that is genuinely asleep, and
a target `agentclient` refuses to dial at all (a peer named by an ssh alias with
no `SHARDLY_AGENT_URL`, which `config.py:151-160` documents as a Host-allowlist
misconfiguration). Reporting the second as "peer asleep" would send the operator
to the wrong machine, so the existing `unreachable: <reason>` text stays.

**The 403 sentence stays verbatim** — it already names a Host/Origin check and
the allowlist entry the peer needs, which is the right fix to name.

The 401 exception gets a one-line comment saying it is load-bearing rather than a
missed `return 1`, because that is exactly what a future reader will try to
"correct". An existing test already pins it (`test_agentcli.py:356-367`); that
test's docstring gets the rationale extended rather than a duplicate test being
added beside it.

## Tests

**C15** — `tests/unit/test_core.py`, beside whatever covers `swap_used_fraction`:

- `test_every_unit_parses_to_the_same_ratio`: parametrised over the same sample
  expressed in K, M, G, T and bare bytes; every case must return the same
  fraction (within a tolerance) — fails at HEAD for all but `M`, which returns 0.0.
- `test_an_unparseable_sample_is_not_reported_as_safe`: `"swap.usage: none"` (or
  `""`) returns `SWAP_DANGER`, not `0.0` — fails at HEAD (returns 0.0).
- `test_a_measured_idle_machine_still_reads_zero`: `total = 7G used = 0G` returns
  `0.0`, pinning that the new fallback did not replace the real zero.
- `test_a_missing_sysctl_is_not_a_swap_problem`: `OSError` from `subprocess.run`
  still returns `0.0` — pins the deliberate split between "cannot run" and
  "cannot parse".

**Three EXISTING tests assert the old contract and must be updated in the same
edit**, or the suite goes red on the fix itself. Review found these; they are not
optional clean-up:

| test | asserts today | becomes |
|---|---|---|
| `tests/unit/test_agentcli.py:370-374` `test_a_peer_403_is_reported_as_a_refusal` | `== 0` | `== 1` |
| `tests/unit/test_agentcli.py:377-381` `test_an_absent_peer_is_named_but_not_a_problem` | `== 0` | `== 1`; its NAME is now false and must change |
| `tests/unit/test_learned_behaviour.py:686-691` `test_unmeasurable_swap_is_zero_not_a_false_alarm` | `== 0.0` | `is None`, and the name must change — it asserts exactly the policy this work item inverts |

**B4** — `tests/unit/test_agentcli.py`:

- `test_a_configured_peer_that_is_asleep_fails_doctor`: peer answer
  `unreachable` -> `agent_check()` returns **1** and the output keeps
  `answer.error()`; fails at HEAD (returns 0).
- `test_a_peer_that_refuses_the_host_fails_doctor`: peer `403` -> **1**; fails at
  HEAD. (Replaces the old `..._is_reported_as_a_refusal` assertion above; do not
  duplicate — rename and flip that test.)
- `test_a_peer_server_error_is_not_health`: peer `500` -> **1**, and the message
  must NOT claim the peer is answering; fails at HEAD (returns 0, prints
  "answering").
- `test_a_peer_200_with_a_malformed_body_is_not_health`: `Result(200, None)` ->
  **1**; fails at HEAD. This is the state the original table missed.
- The peer-401 -> 0 guard already exists at `test_agentcli.py:356-367`: extend
  its docstring with the fresh-pair rationale, do not add a second copy.

## Non-goals

- **B5** (`model_dir` accepting `.`), **B6** (`forward` with no `except`), **B7**
  (unguarded `int()` in config) are other seams and other work items.
- Not changing `SWAP_DANGER`, the halving rule, or any consumer's threshold: this
  work item makes the *input* honest, which is what C15 asks.
- **The duplicated warning block** at `pair.py:947-950` and `pair.py:1039-1042`
  is folded into one `_warn_swap(pressure)` beside `swap_text`: the plan replaces
  both message texts, and leaving two copies of a sentence we just changed is the
  DRY defect this repo's rules exist to stop.
- **`tests/smoke/mode_bench/run.py:294-299` parses `vm.swapusage` independently**
  with the same hardcoded `"M"`. It is outside the product seam and outside the
  unit suite, so it is named here rather than fixed: a future macOS unit change
  turns its reported `swap_used_gib` into `unknown`, which is a wrong benchmark
  label, not a wrong safety decision.
- Not making `doctor` refuse to run when swap is unmeasurable — see the C15
  argument above; a diagnostic must still diagnose.

## Verification

`uvx ruff check` + `format --check`, then the full unit suite (930 at base), then
the C15 repro table re-run to show all five forms agree, and a live
`shardly doctor` on this machine (which has a configured peer) to show the exit
code and the peer sentence.
