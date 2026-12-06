# Plan: S7 + S8 as one work item (C7 serve default, C11 process probe)

Both findings edit `cli.py`, and the sequencing note says to dispatch them
together. Worktree `fix/s7-s8-serve-and-probe`.

## S8 / C7: `serve` with no name ignores what the user chose

`cmd_serve` (cli.py:858-894) resolves the entry like this:

```python
entry = (
    models.get(name)
    if name
    else next(
        (m for m in models.values()
         if m.verified and kinds.normalize(m.kind) == kinds.DEFAULT_KIND),
        None,
    )
)
```

`models` is the registry, written name-sorted, so "first verified entry" is
**alphabetical**, not what `use` recorded. The supervisor already learned this
lesson and says so in its own docstring: *"'whichever verified entry sorts
first' was the old behaviour and it silently served the wrong model after an idle
eviction"*. `_resident_path` (supervisor.py:406-443) fixed it there. `serve` was
never fixed, so the two commands can start **different models** from the same
state.

### Fix: extend `kinds.pick`, do not fork it — and keep the kind gate

`kinds.pick(models, kind, name)` (kinds.py:190-205) is the right rule
("named, else the kind's default, else the only one"), but **it is not a
drop-in**, and review proved both gaps from source:

- **It does not filter on `verified`.** `pick` counts kind matches only
  (kinds.py:203) while `cmd_serve`'s unnamed branch requires `m.verified`
  (cli.py:867-876). No default, one verified + one unverified model: HEAD serves
  the verified one, `pick` refuses. A regression, not an improvement.
- **A stale default is silently swallowed.** `pick`'s `if default and default in
  models` (kinds.py:201) falls through when the default names a model that is not
  in the registry, so the user gets *"no verified model — run: mlxshard pull …
  && mlxshard test …"* — which is a lie. The models are verified; the truth is
  that the recorded default names a model that no longer exists. That is the
  exact sentence the supervisor's source-2 comment warns against
  (supervisor.py:430-434).

**And a third gap, measured:** `pick`'s default branch does not check the kind at
all. With `defaults.json` naming an image entry, `pick(models, "llm")` returned
`ModelEntry(name='Pic', kind='image')`. So the extension is two things:

1. **Kind-check the default branch** — a default naming a model of another kind
   must not be served as this kind. This is a latent bug in `pick` today, not
   something `serve` introduces.
2. **A keyword-only `verified` flag**, passed `True` from `cmd_serve`, applied to
   the default and only-one branches.

`pick` has exactly one other caller, `media.py:155`, and the flag defaults to
`False`, so its behaviour is unchanged. **But the kind fix does reach it**, and
that is the right direction: `media.py` would otherwise render with an LLM when
`defaults.json` names one. Its own post-`pick` `verified` message stays where it
is — do not move that check inside `pick` for media's path, or the message
becomes the vaguer "no {kind} model chosen".

`cmd_serve` keeps the explicit kind gate (cli.py:880-883) — it is **not** dead,
and removing it loses two messages:

- `pick`'s default branch returns `models[default]` without re-checking the
  entry's kind, so a hand-edited `defaults.json` naming an image model would be
  served as an LLM. The gate turns that into `"…is a image model: mlxshard image
  …"`.
- The named-wrong-kind case: `mlxshard serve SomeImageModel` currently finds the
  entry and prints the run hint; through `pick` it becomes `None` and prints the
  misleading "no verified model".

**Collapse only the unnamed branch:**

```python
entry = models.get(name) if name else kinds.pick(
    models, kinds.DEFAULT_KIND, name, verified=True
)
```

**Add the stale-default message.** When the unnamed resolution fails *and*
`kinds.default_name(kinds.DEFAULT_KIND)` names something absent from the
registry, print the supervisor's sentence instead of "no verified model":

```
the recorded default 'X' is not in the registry — run: mlxshard use <name>
```

Mirroring supervisor.py:439-445, so the two commands speak the same language
about the same state.

Do **not** port the supervisor's omp-provider source 2 into `serve`: `serve` is a
start command, and its only-verified fallthrough is correct. The supervisor's
three-source rule answers a different question (what to *restart* after an
eviction, where the omp block is evidence).

## S7 / C11: the process probe takes `pgrep`'s first hit, not the listener

`_server_argv` (cli.py:939-951):

```python
pids = subprocess.run(["pgrep", "-f", SERVER_PATTERN], ...).stdout.split()
if not pids:
    return []
out = subprocess.run(["ps", "-o", "args=", "-p", pids[0]], ...).stdout
return out.split()
```

`SERVER_PATTERN` is `mlx_lm.server|mlxshard.server_shim|runtime_mlx serve|bin/lamq serve`.
Two things match it that are not the serving process:

1. **The ssh child holding rank 1 open.** Its command line carries the remote
   command, so `pgrep -f` matches it while it is `ssh`. `pair._local_server_pids`
   documents this and filters on `comm` containing `python`.
2. **Any duplicate or leftover attempt.** The finding records a live case: two
   PIDs, with `rank0.log` ending `Address already in use`. The loser is still
   alive and still matches, and `pids[0]` can be it.

Reproduced on this machine: `pgrep` returned **three** PIDs (41902, 42398,
80423) while `lsof` showed **one** listener on 8420 (35320). `pids[0]` is chosen
with no check at all.

The consequence is not cosmetic: `_server_argv` feeds three consumers, and one of
them decides a ceiling.

| consumer | what a wrong PID causes |
|---|---|
| `models._effective_prefill_step` (models.py:695-728) | reads `--prefill-step-size` from a dead/decoy process, so the token ceiling is computed for the wrong step — the failure that produces "omp planned a turn the server refused" |
| `cli._served_mode` (cli.py:442) | `ps` reports the wrong SERVING column |
| `cli._report_serving_flags` (cli.py:1154) | prints flags from a process that is not serving |

### Fix: reuse the listener lookup, don't write a fourth probe

`pair._listening_pids(port)` (pair.py:1327-1343) already answers "PIDs with a
LISTEN socket on this port" with `lsof`, and its docstring explains why lsof and
not a connect probe. It is the right primitive and it already exists.

But which port? The running server binds **8421** in supervised mode (the
supervisor owns 8420 and forwards), and `api_port` in single mode. Reproduced
above: the real argv carries `--port 8421`. So the probe must ask for the union
of the candidate ports and prefer a real server over an ssh holder:

```
listener_pids = _listening_pids(api_port) + _listening_pids(api_port + 1)
```

**Then intersect with `SERVER_PATTERN` argv membership — not `comm`.** This is
the correction that makes the union safe, and it was measured:

| pid | argv (first 60 chars) | `SERVER_PATTERN` | port |
|---|---|---|---|
| 35320 | `… -m mlxshard.supervisor --idle 300` | **False** | 8420 |
| 41902 | `… -m mlx_lm.server --model … --port 8421` | **True** | 8421 |

The supervisor binds `api_port` **in its own process** (supervisor.py:778-779)
and its `comm` contains `python`, so a `comm` filter lets it win — and its argv
has no `--prefill-step-size`, which silently drops `_effective_prefill_step` to
the configured value: precisely the stale-config failure C11 exists to prevent.

`SERVER_PATTERN` is `mlx_lm.server|mlxshard.server_shim|runtime_mlx serve|bin/lamq serve`.
The supervisor's argv matches none of the four; every real launch path matches
one (`-m mlx_lm.server`, `-m mlxshard.server_shim`, `runtime_mlx serve`,
`bin/lamq serve`). The "Address already in use" loser matches the pattern but is
not a listener, so it drops out of the intersection too. Order then does not
matter, and a `comm` check can stay as a cheap second filter.

**Ports must be injectable.** The probe reads lsof on real ports, so a unit test
would collide with the user's live supervisor (this machine currently has
listeners on BOTH 8420 and 8421). `_server_argv` takes the port pair (or a
cluster) so tests pass fake ports, and every probe test monkeypatches
`pair._listening_pids`.

**Cost: cache it per command.** `cmd_list` reaches `_server_argv` once per row
(`_context_cell` → `servable_context` → `context_budget` →
`_effective_prefill_step`), so replacing one `pgrep` + `ps` with two `lsof` + `ps`
per row would make `list` slower, against that file's own "one bulk probe serves
the whole table" note. Resolve once per command and pass it down, or memoise on
the port pair.

**A second defect the empty-argv answer hides.** `_served_mode` returning `""`
makes `ps` print `"-"` for SERVING — honest — but `cli.py:514` then prices the
CONTEXT column with `served_mode or "shard"`, i.e. it silently prices a
single-Mac model as sharded. That is pre-existing for a cold machine and becomes
reachable while a server is mid-start. Do not paper over it with the probe: it is
recorded as a follow-up, because choosing what to print when the mode is unknown
is a product decision, not a probe decision.

**Fallback.** When nothing listens (a cold machine, or a server starting up),
return `[]` rather than falling back to the first pgrep hit. An empty argv is
already handled by all three consumers, and a *wrong* argv is worse than none —
that is the whole finding.

### One helper, three consumers

`_server_argv` is the single probe; the three consumers keep calling it. No new
public surface. Two existing helpers overlap with it:
- `cli._server_pids` — bare `pgrep -f`, used by `_check_duplicate_servers` to
  count candidates. Correct for that job (it *wants* the ssh holder to count as a
  possible duplicate); leave it.
- `cli._is_server_process` — `argv[0]` not `ssh`. Subsumed by the `comm` filter
  for argv purposes; note it, do not delete it, because `_check_duplicate_servers`
  uses it for a different question.

Record that split in `_server_argv`'s docstring so the next reader does not
"unify" them.

## A12/A13: out of scope, and why

The consolidated doc assigns A12 (`_state_command` uses `pgrep | head -1`) and
A13 (`live_ranks` bare pgrep) to S7, but both live in `pair.py`, not `cli.py`,
and A13's fix is the same `comm` filter in a different file. Doing them here
would make this work item span four files and two seams.

Recorded as follow-up with the exact primitive to reuse:
`pair._local_server_pids` already returns only python processes with start
stamps, which is what A13 needs; A12 needs the listener lookup instead of
`head -1`.

## Verification

1. `uvx ruff@0.15.21 check src tests` + `format --check`.
2. Full unit suite green (901 at HEAD).
3. **C7**: with `defaults.json` naming `B` and the registry holding `A`
   (alphabetically first, verified) and `B` (verified), `cmd_serve()` starts
   **B**. Against HEAD it starts A.
4. **C7 with no default and two verified models**: refuses with a message naming
   how to choose, instead of silently picking one.
5. **C7 with no default and exactly one verified model**: starts it.
6. **C11**: with a decoy `mlx_lm.server` process alive and one real listener,
   `_server_argv()` returns the **listener's** argv, not the decoy's. Reproduce
   the decoy with a subprocess and assert the `--prefill-step-size` value comes
   from the listener.
7. **C11 no listener**: `_server_argv()` returns `[]`, and
   `_effective_prefill_step` falls back to the configured value.

## Tests to add

Each marked with whether it fails at HEAD — a test that passes on current code is
a regression pin, not a fix proof, and that distinction goes in the docstring.

- **Fails at HEAD**: default-wins (`defaults.json` names B, registry holds A then
  B, both verified → serves B; HEAD serves A).
- **Fails at HEAD**: several verified, no default → refuses; HEAD silently picks A.
- **Fails at HEAD**: a stale default naming an absent model → the "recorded
  default 'X' is not in the registry" sentence, not "no verified model".
- **Fails at HEAD**: unverified-default + one verified model → serves the verified
  one (the `pick(verified=True)` gap).
- **Fails at HEAD**: decoy `mlx_lm.server` started **first** (so it is `pids[0]`)
  plus a real listener → the listener's argv. Three construction details are
  load-bearing, and the test must state them: the decoy starts first (otherwise
  HEAD passes by luck); the "listener" is a **python subprocess whose argv
  carries `mlx_lm.server` and `--prefill-step-size`**, not a bare socket (a bare
  socket's `ps args` is the pytest command line, which makes the assertion
  unconstructible and would also fail the `SERVER_PATTERN` filter on the fixed
  code).
- **Fails at HEAD**: the no-listener case must still spawn a decoy pgrep hit, or
  on a quiet machine HEAD already returns `[]` and the test pins nothing.
- **Passes at HEAD (pins)**: only-one-starts-it; named-entry;
  `_effective_prefill_step` falling back to the configured value — the last is
  already covered by `tests/unit/test_core.py:2719-2764`, so do not duplicate it.
- **Passes at HEAD unless it asserts text**: the non-LLM refusal must assert the
  run-hint message, not just a non-zero exit, or it proves nothing.
- **Supervisor-vs-model**: with both listening (the supervisor on `api_port`, the
  model on `api_port+1`), `_server_argv` returns the **model's** argv. This is the
  test the `SERVER_PATTERN` filter exists for.

## Non-goals

- A12/A13 (`pair.py`), recorded above with the primitive each needs.
- No new PID helper. `_listening_pids` and the `comm` filter are reused.
- No change to `kinds.pick` unless a test proves it cannot answer `serve`'s
  question; extend `pick` rather than forking it.
