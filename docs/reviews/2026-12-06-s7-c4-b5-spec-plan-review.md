# Review: S7 (A3), C4, B5+C12 spec plan

Reviewed: `docs/plans/2026-12-06-s7-c4-b5-plan.md` at HEAD `b5aafb0`.
Mode: read-only. No edits to the plan.

## Verdict: **correct-then-proceed**

The three findings are real and the three fixes are the right *shape*. Two of the
four mechanisms in the plan do not work as written, and both fail in the direction
that reintroduces a silent bug:

1. **A3's replacement pattern makes `supervisor_running()` return `False` always.**
   The pattern now starts with `-m`, which `pgrep` parses as an option, not as a
   pattern. `pgrep` exits 2, stdout is empty, and the function returns `False` for
   every process — including a live supervisor. That is strictly worse than the
   unescaped dot it replaces: the dot produced false positives (no-op commands),
   this produces false negatives (duplicate rank 0 on the client port, 420 s
   "pair did not generate", the exact failure `c4eda17` fixed). Measured on this
   machine:

   ```
   $ python3 -c 'subprocess.run(["pgrep","-f",r"-m mlxshard\.supervisor|..."])'
   rc 2  err "pgrep: illegal option -- m"
   $ pgrep -f -- "-m mlxshard\.supervisor|-m mlxshard\.cli supervisor"
   rc 0  35320          # the live supervisor
   ```

2. **A3's pattern also misses the third launch spelling**, the console script
   `mlxshard supervisor`, which the repo's own docs call the manual form
   (`config.py:71`, `launchd.py:42`, `tests/unit/test_launchd.py:527`). Measured:
   `/Users/j/.local/bin/mlxshard supervisor --idle 0` → no match.

3. **B5's predicate is right but incomplete without three guards the plan does not
   state**: the empty-name accessor must stay allowed, `resolve()` can raise
   `RuntimeError` on a symlink loop, and every list/ps/show caller iterating the
   registry must tolerate the new `ValueError` or one bad entry kills the command.

4. **B5's "route delete sites through `entry.path`" must not be applied to the peer
   delete.** `_delete_on_peer` deletes on the *peer* at an absolute path that is
   only valid because it is identical on both machines (`config.MODELS` docstring:
   "that identity is load-bearing"). An external `entry.path` exists on one Mac.

5. **C4's clamp is implementable without `context_budget`** — one call,
   `registry.context_window(path)` — but `packed.context_window()` is **not** "the
   `--context` the server was started with": it takes no path and returns the
   module constant `LAMQ_CONTEXT` (`config.py:312`, env `MLX_LAMQ_CONTEXT`, default
   32768). The plan's parenthetical is wrong and the clamp needs a stated
   behaviour for `context_window()` returning 0.

6. **Two touched functions already exceed the 50-line budget** the plan asserts:
   `cmd_rm` is 52 lines (`cli.py:1266-1317`) and `write_omp_entry` is 51
   (`omp.py:16-66`).

Everything else in the plan's evidence checks out. Details below.

---

## 1. Every file:line claim, verified

| claim | verdict |
|---|---|
| `pair.py:72` is `"mlxshard.supervisor|mlxshard.cli supervisor"` | **off by one.** The constant is `pair.py:73`; 72 is the comment's second line. The string itself is exactly as quoted. |
| Its `.` is an unescaped wildcard; `vim src/mlxshard/supervisor.py` matches | **true**, reproduced. |
| `omp.py:40` is `window = context if context else omp_context_window(entry, mode=mode)` | **true**, exact. |
| `omp_context_window` returns `min(trained, servable)`, servable = `context_budget` | **true** (`omp.py:144-174`, servable at 169, `return min(...)` at 173). |
| `config.py:403-407` rejects absolute and `..`, not `'.'` | **true**; 403-407 is the `if name:` block inside `model_dir` (394-407). |
| `Path('.').parts == ()` | **true** (`()`, and so are `'./'`, `'.//'`, `'./.'`, `''`). |
| `cli.py:1286` `target = model_dir(entry.name)`; `cli.py:1330-1336` rmtree | **true**; `rmtree` calls at 1330 and 1336 inside `_delete_here` (1318-1341). |
| `pull --name .` reaches this path | **true and verified by reading the code**: `cmd_pull` → `plan_pull(name='.')` → `shutil.disk_usage(model_dir(name or default_name(repo)).parent)` (`models.py:249`). `'.'` is truthy, so `model_dir('.')` is called and returns `MODELS`. |
| "Three groups, all three touch different files" | **false.** Group 2 (validation) and Group 3 both need `cli.py`; Group 3 additionally needs `sync.py` for the peer-side half. Sequential commits make it safe, but the plan's factual claim should go. |

Two measured claims about C16 are also wrong and are corrected in §3.

---

## 2. C4: is "hard ceilings only" implementable without `context_budget`?

**Yes.** The exact functions, all existing:

```python
from . import packed                      # omp.py already imports lazily; registry does already
from .config import entry_path            # omp._model_path already returns this
from .registry import context_window      # already imported at omp.py:13

path = _model_path(entry)                 # = config.entry_path(entry)
ceiling = context_window(path)            # packed -> packed.context_window(); else trained; 0 = unknown
window = context if not ceiling else min(context, ceiling)
```

`registry.context_window` (`registry.py:169-207`) **already** branches on
`packed.is_packed(path)` and returns `packed.context_window()` for a packed
checkpoint. So the plan's two-branch description collapses to one call; do not
write a second `is_packed` branch in `omp.py` (that would be the second convention
the plan says it is avoiding). Neither call touches `models.context_budget`, so the
owner's constraint holds and `--context` stays authoritative below the ceiling.

### Does `context_window(path)` return 0 where a fallback is needed? Yes, three ways

- normal model, `config.json` missing/unreadable/unparseable → 0 (`registry.py:192-195`);
- normal model, config present but none of `max_position_embeddings` /
  `text_config.max_position_embeddings` / `model_max_length` → 0 (fall-through at the
  end of the loop);
- any directory whose `manifest.json` is absent or unreadable is `not packed`
  (`packed.is_packed` returns False on `OSError`/`ValueError`), so a packed
  checkpoint that lost its manifest also returns 0 rather than `LAMQ_CONTEXT`.

The clamp must therefore be **fail-open on an unknown ceiling, not clamp-to-zero**:
`min(context, 0)` writes `contextWindow: 0`. The one-liner above does this
(`if not ceiling: window = context`). It is the same direction as today, so it is
not a regression, but the plan should say so explicitly instead of implying every
path has a numeric ceiling.

### `packed.context_window()` is not per-checkpoint

`packed.py:106-112` returns `LAMQ_CONTEXT`, a module constant read once from
`MLX_LAMQ_CONTEXT` with default 32768. It is not recorded on the checkpoint and not
read from the running process's argv. Consequence: `mlxshard use --context 50000`
run from a shell where `MLX_LAMQ_CONTEXT=65536` against a supervisor launched by
launchd (whose env sets only `PYTHONPATH`, `launchd.py:241-253`) clamps to 32768
while the served process runs 32768 — correct. Inverted (explicit 50000 in a
32768 shell against a `MLX_LAMQ_CONTEXT=65536` child) it under-advertises by 2x.
Under-advertising is the safe direction, and the launchd path pins both ends to the
default, but the plan must not state it as "the `--context` the server was started
with". Replace that parenthetical with:

> packed: `context_window(path)`, i.e. `packed.context_window()`, the module
> constant `MLX_LAMQ_CONTEXT` (default 32768) that the packed server is started
> with in the same environment. Approximate when the serving env differs from the
> invoking env; under-advertising is the safe direction.

### Where the clamp goes, and what else it must not break

Clamp inside `write_omp_entry` (one place, both `cmd_use` paths already funnel
there: `cli.py:713` and `:763`). `cmd_serve` does not write omp at all (`cli.py:795-830`),
so it needs no clamp — but it *does* accept `--context` and passes it to
`pair.start`, which uses it only for the mode threshold (`pair.py:1092-1093`);
that is pre-existing and out of scope.

`_warn_if_window_short` (`cli.py:724-747`) and `servable_context`
(`cli.py:577-600`) read `advertised_window` first, so they inherit the clamped
value automatically. No second change needed.

### Missing from Group 2: the read-path bound

The bug-hunt epic for S6 says "plus the `advertised_window` read-path bound"
(consolidated review, epic 2, and finding "`advertised_window` has C4's bug on the
read path"). The plan omits it. Measured: a hand-edited `contextWindow: 100000` is
returned verbatim by `advertised_window`, so `ps` and `show` will print 100000
after the write-path clamp exists — the two commands then disagree with what `use`
would write, which is the exact class of disagreement `servable_context`'s
docstring exists to prevent. Fold it in at the same site:

```python
advertised = advertised_window(name)
if advertised:
    ceiling = context_window(weight)
    return min(advertised, ceiling) if ceiling else advertised
```

(`servable_context` gets `entry`, so `entry_path(entry)` is available there.)

### C16: the plan's rationale is wrong on one measured point

Measured against a temp `models.yml` with `omp_context_window` pinned to 24000:

| `context` | written |
|---|---|
| `0` | `24000` — **0 is already treated as "not given"**, it does not write `contextWindow: 0` |
| `-5` | `-5` |
| `1` | `1` |

So the defect is: negatives and 1..1023 are written verbatim; 0 is silently the
derived value. The plan says "`context if context else ...` treats an explicit `0`
as 'not given' **and accepts negatives** … a silently-written `contextWindow: 0`".
The last clause never happens. Fix the sentence; the fix itself (`None` means unset,
`<= 0` is a usage error) is right.

Note the plan also silently narrows C16's stated contract `[1024, window]` to
`(0, window]`. Keep the narrower rule (a 1024 floor is a new rule nobody asked for)
but record the deviation in the plan so it is a decision, not an oversight.

A `<= 0` check cannot live only in `write_omp_entry`: it returns `bool`, and its two
callers map `False` to `EXIT_FAIL` ("omp config could not be updated"), not
`EXIT_USAGE`. Validate before any work, in the command layer:

```python
# cli.py, top of cmd_use and cmd_serve
if context is not None and context <= 0:
    log(f"--context must be a positive token count, got {context}")
    return EXIT_USAGE
```

---

## 3. B5: is "refuse when the resolved candidate equals MODELS" the right predicate?

**Yes — it is strictly stronger than testing `'.'`, and it is the only predicate
that also covers a name that is a symlink to the models root**, which is the same
data-loss shape because `_delete_here` resolves a symlink and `rmtree`s the target
(`cli.py:1327-1331`). Truth table, measured:

| name | `Path(n).parts` | `(MODELS/n).resolve() == MODELS.resolve()` |
|---|---|---|
| `'.'` | `()` | **True** |
| `'./'` | `()` | **True** |
| `'.//'` | `()` | **True** |
| `'./.'` | `()` | **True** |
| `'models/..'` | `('models','..')` | **True** (also caught by the existing `..` rule) |
| `'foo/..'` | `('foo','..')` | **True** (existing rule) |
| `'foo/.'` | `('foo',)` | False |
| `'..'` | `('..',)` | False (existing rule refuses it) |
| `'/etc'` | `('/', 'etc')` | False (existing absolute rule refuses it) |
| `'Foo'` | `('Foo',)` | False → allowed |
| `'Foo/'` | `('Foo',)` | False → allowed |
| `'x'` where `x` is a symlink to MODELS | `('x',)` | **True** |
| `''` | `()` | **True** — and this must stay allowed |

So the answer to "does it miss `'.'`/`'./'`/`'models/..'`-style forms" is **no**, it
catches all of them; `'.'` is caught by identity, not by `parts`. And for a normal
name it resolves to `MODELS/<name>` and compares unequal — verified for a name that
does not yet exist (`resolve()` on a missing path does not raise on Python 3.12 or
3.15; it returns the joined path).

Three things the plan does not state, all of which bite:

**(a) The empty name is the root accessor.** `model_dir("")` is deliberately `MODELS`
and has three production callers: `sync.py:54`, `:72`, `:93` (the `for d in …`,
`df -k`, and `iterdir` root). A guard written as a bare `if (MODELS / name).resolve() == …`
breaks `sync status`/`mirror`/`prune`. The guard must sit inside the existing
`if name:` block from `config.py:403`.

**(b) `resolve()` can raise something that is not `OSError`.** On a symlink loop,
Python 3.12 raises `RuntimeError: Symlink loop from '…'` — measured:

```
$ python3.12 -c 'Path("/tmp/loop2/a").resolve()'
RuntimeError: Symlink loop from '/private/tmp/loop2/a'
```

If the guard lets that escape, `model_dir` acquires a new exception type for a
name that is merely broken, and every caller that catches `OSError` (there are
fourteen) now tracebacks. Catch `(OSError, RuntimeError)` and **refuse** (fail
closed: an unresolvable name cannot be proven to be under `MODELS`).

**(c) One bad registry entry will kill `list`, `ps` and `show`.** Three size sites
call `model_dir(name)` in a loop over every registry name:
`cli.py:266` (dict comprehension over `models`), `cli.py:489` (`_ps_row`),
`cli.py:618` (`cmd_show`). A `'.'` entry already in someone's `registry.json`
(half the point of the finding) makes the guard raise `ValueError` out of a
comprehension: `mlxshard ls` dies instead of listing the other forty models.
`_registered_name_for` is worse — it catches `except OSError: continue`
(`cli.py:569-573`), so a `'.'` name aborts the search and `ps` reports
`(unknown)` for a running model it could have named.

The plan's "route size sites through `entry.path`" does not fix this, because
`entry_path` falls back to `model_dir(entry.name)` and the guard fires either way.
Concrete replacement for item 1 of Group 3:

```python
def model_dir(name: str) -> Path:
    """… (existing docstring, plus one sentence) …
    A name that resolves to the models root itself is refused too: `Path('.').parts`
    is empty, so `'.'`, `'./'` and `''`-spelled aliases join to `MODELS`, and `rm`
    would `rmtree` every model on the disk.
    """
    if name:
        candidate = Path(name)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError(f"model name escapes the models directory: {name!r}")
        try:
            at_root = (MODELS / candidate).resolve() == MODELS.resolve()
        except (OSError, RuntimeError):
            at_root = True
        if at_root:
            raise ValueError(f"model name resolves to the models directory itself: {name!r}")
    return MODELS / name
```

and, for the callers, one helper used at the three size sites:

```python
def _entry_bytes(target: Path) -> int:
    """`_dir_bytes`, but an unnameable/unprintable entry reads 0 rather than
    aborting the whole table."""
    try:
        return _dir_bytes(target)
    except ValueError:
        return 0
```

with `_registered_name_for` widened to `except (OSError, ValueError): continue`.

### The `entry.path` half: local only, never the peer

| site | target | why |
|---|---|---|
| `cmd_rm` → `_delete_here` | `Path(entry_path(entry))` | the external store exists on *this* Mac |
| `cmd_rm` → `_delete_on_peer` | **`model_dir(entry.name)`** | identical absolute path on both machines is load-bearing (`config.MODELS` docstring: `mlx_lm.server` sends the path to rank 1 and each rank resolves it locally) |
| `sync.prune_peer` | `model_dir(name)` | runs on the peer; `entry.path` may not exist there |
| list / ps / show size | `entry_path(entry)` for the local figure | the bytes are where the weights are |

So the plan's blanket "route delete/size sites through `entry.path`" must be
narrowed to the local delete and the three local size readings. Applying it to
`_delete_on_peer` would send `rm -rf /Volumes/External/foo` to a peer that has
`~/mlx-cluster/models/foo`, i.e. delete nothing and leave the real copy — a new
instance of the "reported success, freed nothing" bug this module was just fixed
for (`_delete_here` docstring).

**And the guard does not cover `entry.path`.** A hand-edited registry entry
`{"name": "x", "path": "<MODELS>/../models"}` or `path == MODELS` bypasses
`model_dir` entirely once `cmd_rm` believes `entry.path`. Add the same identity
check at the one destructive site, after computing `target`:

```python
if target.exists() and target.resolve() == MODELS.resolve():
    log(f"refusing to delete the models directory itself: {target}")
    return EXIT_FAIL
```

This is not paranoia for its own sake: it is the second half of the same "one
resolver" fix, and it is the only one of the two halves that a tampered registry
cannot route around.

---

## 4. A3: is the anchored pattern safe for every launch path?

**No, on two counts.** There are three spellings in this repo, not two, and the
pattern as written cannot be passed to `pgrep` at all.

### (a) `pgrep` option parsing — the blocking one

`S = "-m mlxshard\.supervisor|-m mlxshard\.cli supervisor"` starts with `-m`.
`pgrep` sees an option:

```
$ python3 -c 'subprocess.run(["pgrep","-f",S])'      # S exactly as the plan writes it
rc 2  err "pgrep: illegal option -- m"
```

`supervisor_running()` reads `.stdout.strip()` only (`pair.py:1377-1385`) and
ignores `returncode`, so it returns `False` unconditionally. Same for
`_supervisor_children()` (`pair.py:1386-1394`), which drives the leak comparison.
Net effect: every `use`/`serve` starts a second rank 0 on the bound client port,
`find_leaks` never compares parentage, and the 2026-11-29 regression that
`c4eda17` fixed comes back. The A3 test as planned (table of three strings through
`re.match`) would pass, because `re` has no option parser. **This is the failure
the test plan is shaped to miss.**

### (b) The third spelling

The console script is a real manual path: `[project.scripts] mlxshard =
"mlxshard.cli:main"` and `cli.py` exposes a `supervisor` command (`cli.py:1749-1767`),
so `mlxshard supervisor --idle 300` runs the same thing as
`python -m mlxshard.cli supervisor`. The repo documents exactly that form:

- `config.py:71` — "a manual `mlxshard supervisor` run";
- `launchd.py:42` — "the launchd service and a manual `mlxshard supervisor` run";
- `tests/unit/test_launchd.py:527` — same sentence.

No *automated* launcher uses it (checked `launchd.supervisor` → `-m
mlxshard.supervisor`, `agentcli.supervisor_service`, all five `Taskfile*.yml`,
`scripts/`, `.github/workflows/ci.yml`), so it is user-driven only — which is
precisely the case a process probe must handle.

### Concrete replacement

```python
#: How the idle-eviction supervisor appears in `ps`. Three spellings: launchd
#: (`-m mlxshard.supervisor`), the module entry by hand (`-m mlxshard.cli
#: supervisor`), and the console script the docs tell a user to run (`mlxshard
#: supervisor`). The leading group keeps the pattern from beginning with `-m`,
#: which pgrep parses as an option and answers with exit 2 and no output.
SUPERVISOR_PATTERN = (
    r"(^|[ ])-m[ ]mlxshard[.]supervisor([ ]|$)"
    r"|(^|[ ])-m[ ]mlxshard[.]cli supervisor([ ]|$)"
    r"|(^|/)mlxshard supervisor([ ]|$)"
)
```

Measured, in Python `re`, in `pgrep -f` (against the live supervisor, pid 35320),
and in `grep -E`:

| argv | matches |
|---|---|
| `…/Python -m mlxshard.supervisor --idle 300` | yes |
| `…/Python -m mlxshard.cli supervisor --idle 0` | yes |
| `/Users/j/.local/bin/mlxshard supervisor --idle 300` | yes |
| `mlxshard supervisor --idle 0` | yes |
| `vim src/mlxshard/supervisor.py` | no |
| `less /logs/mlxshard.supervisor.log` | no |
| `grep -r 'mlxshard supervisor' docs` | no |
| `python -m mlxshard.supervisority` | no |

`[.]` rather than `\.` keeps the string portable through both `pgrep` (BRE-ish
on macOS for some flags, ERE for `-f`) and `re` without a double-escape question;
both work, `[.]` is one fewer thing to get wrong. `[ ]` rather than `\s` because
POSIX ERE has no `\s`. Do not use `(?:…)`: `grep -E` rejects it outright
(`repetition-operator operand invalid`), measured, even though Python accepts it.

Alternative if the author prefers the literal plan text: keep
`-m mlxshard\.supervisor|…` and change both call sites to
`pgrep -f -- <pattern>`. Measured `rc 0` with the live pid. But the `(^|[ ])`
form is safer — it needs no change at three call sites and cannot regress if
another caller is added.

### Test plan for A3

The proposed table test is necessary but not sufficient. Add:

```python
def test_the_supervisor_pattern_is_not_parsed_as_a_pgrep_option():
    assert not pair.SUPERVISOR_PATTERN.startswith("-")

def test_supervisor_running_passes_the_pattern_as_a_pgrep_argv_element(monkeypatch):
    seen = []
    def fake_run(argv, **kw):
        seen.append(argv)
        return type("R", (), {"stdout": "", "returncode": 2})()
    monkeypatch.setattr(pair.subprocess, "run", fake_run)
    pair.supervisor_running()
    assert seen == [["pgrep", "-f", pair.SUPERVISOR_PATTERN]]
```

The second one fails loudly if anyone reintroduces the leading `-m` without
`--`. It needs no live process, so it is CI-safe.

---

## 5. Do the groups break each other?

All three land in sequence, so no textual conflict. The interactions are semantic:

1. **B5 → Group 2 and every listing command.** `model_dir` starts raising
   `ValueError` for a `'.'` name. `omp._model_path`/`config.entry_path` call it for
   path-less entries, so `write_omp_entry` on a `'.'` entry now raises out of a
   function typed `-> bool`; `cli.main` catches it as a generic failure
   (`cli.py:1785-1787`, logs `ValueError: …`, returns 1), which is safe but not the
   shape the signature promises. The list/ps/show comprehensions and
   `_registered_name_for` need the `except (OSError, ValueError)` treatment from §3
   or `mlxshard ls` becomes unusable for anyone who already has the bad entry.
2. **Group 2's clamp → `ps`/`show`.** Intended: `servable_context` reads
   `advertised_window` first, so the clamped value propagates. But this only stays
   consistent if the *read* path is bounded too (§2); otherwise a value written
   before the fix, or hand-edited, still prints unclamped.
3. **Group 2's `context <= 0` rejection → `cmd_serve`.** If validation lives only in
   `cmd_use`, `serve --context -5` still reaches `pair.start` (harmless there, it
   only feeds a `>= 750` comparison) while `use --context -5` errors. Validate in
   both command bodies, not in `write_omp_entry`.
4. **Group 3's peer delete.** Covered in §3: `entry.path` for the local delete,
   `model_dir(name)` for the peer.

No group invalidates another's tests; the only shared file is `cli.py`, and the
functions are disjoint.

---

## 6. Test plan: CI-runnable?

CI is `macos-latest`, Python 3.12, `pytest tests/unit`, no model weights, no second
Mac (`ci.yml`). Per proposed test:

| test | CI-runnable? | note |
|---|---|---|
| A3 table over argv strings | yes | pure `re.search`; but it cannot catch the `pgrep`/`-m` failure — add the argv-shape test above |
| C4 table over (trained, packed, explicit) | yes | monkeypatch `omp.context_window` (imported at `omp.py:13`, so patch `omp.context_window`, not `registry.context_window`) and `omp.packed`; no model needed |
| C4 "writes the entry and reads it back through `advertised_window`" | yes | needs a temp `models.yml` with a `mlx-shard:` provider block; the existing test at `tests/unit/test_core.py:1994-2010` is the pattern (`monkeypatch.setattr(omp, "OMP_MODELS", target)`) |
| B5 name table incl. `'.'`, `'./'`, `'..'`, absolute, normal, external `path` | yes | `MODELS = ~/mlx-cluster/models` need not exist; `resolve()` on a missing path returns the joined path (measured on 3.12), so `model_dir('Foo')` works in CI. Extend the existing `TestModelNameCannotEscapeTheModelsDir` at `test_core.py:735-756` |
| B5 "`rm` on an entry whose `path` is a temp dir deletes that dir and nothing under `MODELS`" | yes, but the draft shape is a false pass | if the test monkeypatches `cli.model_dir` (as the existing symlink test does at `test_learned_behaviour.py:979`), `entry_path` never calls the guard and the "nothing under MODELS" half is untested. Set `entry.path = str(tmp_path/…)` and assert on the *real* `MODELS` directory listing before/after, with `cli.model_dir` unpatched |
| B5 regression "`model_dir('.')` raises" | yes | direct call, no filesystem needed |

One more: the guard's `resolve()` failure mode (symlink loop → `RuntimeError`)
needs a test, because a `pytest.raises(ValueError)` table without it will keep
passing after someone "simplifies" the `except` clause back to `except OSError`.

---

## 7. Structure and budget

The plan claims "Every touched function stays under 50 lines". Two do not:

- `cmd_rm` — `cli.py:1266-1317`, **52 lines**, and Group 3 adds to it;
- `write_omp_entry` — `omp.py:16-66`, **51 lines**, and Group 2 adds a branch to it.

`model_dir` is 16 lines (`config.py:394-409`); `omp_context_window` is 31.
Fix by extraction, not by ignoring the rule:

- `cmd_rm`: pull `target, drafter = _removal_target(entry)` out (also the natural
  home for the `MODELS`-identity refusal from §3), bringing the command back under
  40;
- `write_omp_entry`: `window = _advertised_window(entry, mode, context)` — the clamp
  and the C16 rule become a three-line helper, which is also the unit the C4 table
  tests should call.

Also in scope while this file is open: `omp._context_window` (`omp.py:175-177`) is
a zero-caller "backwards-compatible alias" — the plan's dead-code step should delete
it, or say why not.

---

## 8. Corrections, as concrete replacements

1. **A3 pattern** — replace the constant with §4's three-spelling pattern, and the
   docstring's "Two spellings because it is started two ways" with the three-way
   version. Change `pair.py:71-73` only; the two call sites need no edit.
2. **A3 test** — keep the table, add the two tests in §4 (no-option-prefix, argv
   shape).
3. **C4 clamp** — one call, `context_window(_model_path(entry))`, clamp only when
   non-zero, and say so; drop the separate `is_packed` branch and the
   "--context the server was started with" parenthetical (it is `LAMQ_CONTEXT`).
4. **C4 read path** — clamp `advertised_window` inside `servable_context`; it is in
   the S6 epic and without it `ps`/`show` still print an unbounded number.
5. **C16 rationale** — 0 is already treated as unset (measured); only negatives and
   1..1023 are written. State the `(0, ceiling]` narrowing against C16's
   `[1024, window]` as a decision.
6. **C16 plumbing** — validate `context <= 0 → EXIT_USAGE` at the top of `cmd_use`
   *and* `cmd_serve`; `write_omp_entry`'s `bool` cannot express a usage error.
7. **B5 predicate** — resolve-identity guard inside the existing `if name:` block,
   `except (OSError, RuntimeError)` → refuse. `Path('.').parts == ()` is the reason,
   not the predicate.
8. **B5 callers** — add the `ValueError` tolerance to `_registered_name_for` and the
   three size sites (`cli.py:266/268`, `:489`, `:618`), or `list`/`ps`/`show` abort
   on one stale entry.
9. **B5 `entry.path` scope** — local delete and local sizes only; `_delete_on_peer`
   and `sync.prune_peer` keep `model_dir(name)`. Add the `target.resolve() ==
   MODELS.resolve()` refusal in `cmd_rm`.
10. **B5 test** — do not monkeypatch `cli.model_dir` in the external-`path` test;
    assert against the real `MODELS` listing.
11. **Budget** — extract `_removal_target` from `cmd_rm` and `_advertised_window`
    from `write_omp_entry`; both are over 50 today and Group 2/3 grow them.
12. **Factual** — `pair.py:73`, not 72; "all three touch different files" is false
    (`cli.py` is in Groups 2 and 3).

None of these changes the owner's four locked decisions. They are the mechanism
inside them.
