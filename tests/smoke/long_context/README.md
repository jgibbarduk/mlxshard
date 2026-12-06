# Long-context coding task

Answers one question with evidence: **can the served model actually repair code
when the bug sits tens of thousands of tokens back?** Passing the `context` gate
only proves a prompt of that length completes, not that the model can use it.

```sh
shardly use <name>                               # serve a verified model
task smoke:longctx                               # ~9 min, ~52k-token prompt
```

Exit code 0 only when the reply, written back over the module, makes the real
test suite pass. An answer that merely *describes* the fix scores zero.

## What it builds

`generate.py` writes a seeded 25-module project (~32k tokens of source, ~52k in
the assembled prompt). `plant_bugs.py` then puts two bugs in
`pkg/store/index.py` — chosen because it sorts mid-alphabet, so it lands in the
middle of the prompt, far from both the question and the failing-test output:

| Bug | Symptom |
|---|---|
| `return total / (len(values) - 1)` | mean of `[1,2,3]` is `3.0`, not `2.0` |
| `low, high = 0, len(sorted_values) - 2` | binary search never finds the last element |

Both are the kind a reviewer skims past: one is off by one in a divisor, the
other still returns a plausible number.

## Why the grading is strict

It applies the reply to the file and runs pytest. This caught a real failure: the
model identified both bugs correctly and still scored zero, because it returned
only the two repaired functions and dropped the dataclass the module defines —
`NameError` at import. A grader that counted "did it mention the bugs" would have
called that a pass.

`plant_bugs.check_planted` also refuses to proceed unless the corpus fails for the
right reason. A collection error (missing pytest, broken import) is not a failing
test; that distinction was itself a bug here, which reported "0 failing tests" as
ready.

## Measured

| Run | Prompt tokens | Result |
|---|---|---|
| upstream defaults | 51,608 | both bugs found, repair **failed** — returned only the two functions, dropped the dataclass |
| tuned config, 1st attempt | 51,620 | **PASS** — 4 tests green, reply in 543 s |
| rerun on a memory-pressured machine | 51,620 | prefill OOM'd at ~26k — inherited pressure, not the config |

The pass is end to end: the reply's complete module replaced the file and the real
suite went green. ~9 min per run, dominated by prefill at 256 tokens/step.

## Caveats worth knowing

- **Memory pressure is inherited.** Repeat runs leave the compressor holding many
  GiB, and the next 52k prefill then OOMs at ~26k tokens looking exactly like a
  config regression. `shardly stop`, wait, then rerun. 16 GiB free is comfortable.
- **A pass is not a quality verdict.** One task, one seeded corpus. It shows the
  model can retrieve and repair at depth; it says little about how reliably it
  does so over ten consecutive turns.
- **512 tokens/step is the speed/headroom dial.** It prefills faster than 256 and
  failed above ~34k tokens here; 256 completed 52k.
