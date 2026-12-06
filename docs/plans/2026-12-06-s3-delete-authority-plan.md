# Plan: S3 — one delete authority (B5+C12 remainder)

Epic 2 of the bug-hunt sequencing, third pass. Worktree `fix/s3-delete-authority`.

B5 (the `model_dir` root guard) and C12 (`rm` routing through `entry.path`) already
shipped in `143d7cd`. What remains is the third delete site and two holes the
first pass left open.

## What is already correct, verified

- `config.model_dir` refuses an absolute path, any `..` component, and any name
  whose resolve equals `MODELS.resolve()` (`'.'`, `'./'`, a symlink to the root).
  It deliberately returns `MODELS` for the **empty** name, because `sync` lists
  and measures the models root through it.
- `cli._rm_paths` splits the targets correctly: the local delete uses
  `_entry_dir(entry)` (honours `entry.path` for an external store), the peer
  delete stays `model_dir(entry.name)` (the registry is mirrored at identical
  absolute paths).
- `cli._entry_dir` turns the guard's `ValueError` into `None`, so one bad legacy
  entry cannot abort `list`/`ps`/`show`.

## Three holes that remain

### H1: `prune_peer` has no name validation (the destructive one)

`sync.prune_peer` (sync.py:277-298) builds its peer command as

```python
res = shell.remote(f"rm -rf {shlex.quote(str(model_dir(name)))}", timeout=600)
```

`model_dir` is the ONE join, and by design it does not reject the empty name.
Measured:

| tombstone name | command sent to the peer |
|---|---|
| `""` | `rm -rf /Users/<user>/shardly-cluster/models` — **the whole models root** |
| `"ok"` | `rm -rf …/models/ok` |

`models` is user-supplied (`shardly sync prune ""` passes
`list(models)` straight through, sync.py:601 — note the positional form; `sync --action prune ""`
is rejected by cyclopts 5.5.3 with `ArgumentOrderError`, so it reaches nothing, and `removed_names()` accepts any
string from `removed.json`. So `shardly sync prune ""` — measured to reach `prune_peer([''])` with the real
app — deletes every model on the peer. `models` is `['']`, which is truthy, so
`models or ()` and `list(models) or pending_prunes(...)` both keep it.

**The live route is the CLI argument only.** A tombstone can never be `""`:
`pending_prunes` intersects with `peer_models`, whose keys are basenames of real
directories. And there is a precondition the first draft omitted: `cmd_sync`
returns 1 unless a peer is configured and reachable (sync.py:575-594), so this is
reachable on a paired, awake Mac. Still data-loss.

### H2: a refused name raises out of `prune_peer`

The same line calls `model_dir(name)`, which **raises** `ValueError` for `'.'`,
`'..'` or an absolute path. `prune_peer` has no guard, so

```
name='.'  -> RAISES ValueError (uncaught in prune_peer)
name='..' -> RAISES ValueError (uncaught in prune_peer)
```

One bad tombstone aborts the whole prune with a traceback instead of reporting a
single bad entry and continuing — the opposite of `_entry_dir`'s "one bad entry
must not abort the command" rule.

### H3: `_delete_here` has no root-identity refusal

`cli._delete_here` (cli.py:1384-1403) `rmtree`s whatever it is handed. `_rm_paths`
already refuses a local target of `None`, and `model_dir` refuses a
root-resolving *name* — but the LOCAL target comes from `entry.path`, which is a
string read out of `registry.json` and is **not** passed through `model_dir`.
An entry whose recorded path *is* the models root, or a symlink that resolves
there, reaches `rmtree` with the root and deletes every model.

This is the same class as B5, one layer out: the guard lives on the name join, and
this path never joins a name.

## Design

### One predicate: is this directory safe to delete in place?

Add to `config.py`, beside `model_dir` and `MODELS`, because it is the same
authority and both `cli` and `sync` already import `config`. No cycle: `config`
imports only `proc` and `kinds`.

```python
def is_deletable(target: Path) -> bool:
    """False for the models root itself, and for anything that resolves to it.

    A name join already refuses `'.'` / `'..'` / an absolute path, but a delete
    can also arrive with a path that never went through a join: `entry.path` is a
    string from `registry.json`. One predicate, asked by every delete site, means
    "never delete the root" has one definition.
    """
```

**Two corrections the first draft had wrong, both measured.**

**Identity must be inode-based, not resolve-equality.** APFS is case-insensitive
by default, and `Path.resolve()` does not canonicalise case:

```
exact root      stat = dev 16777232 / ino 97342143
root, wrong case stat = dev 16777232 / ino 97342143
resolve() equal? False
```

So an `entry.path` recorded as `.../Models` would pass a resolve-equality test
and rmtree the root. Use `os.stat` identity (`st_dev`, `st_ino`) when both paths
exist — that is spelling- and symlink-proof — and fall back to
`os.path.realpath` equality when the target does not exist.

**The symlink-loop rule must not name `RuntimeError`.** Measured:

| interpreter | `Path.resolve()` on a loop |
|---|---|
| 3.12 (CI) | raises `RuntimeError` |
| 3.14 (this workstation) | **silently returns the loop path** |

`requires-python` is `>=3.11`, so a `RuntimeError`-based rule fails differently
per interpreter. `os.path.realpath(target, strict=True)` raises
`OSError(errno 62)` on **both**, which is the version-independent answer: any
`OSError` from identity establishment means fail closed — do not delete.

So: a target is deletable only when its identity can be established and it is
not the root. Unestablishable -> False.

### Apply it at EVERY delete site

The full sweep of destructive calls in `src/` (review caught two the first draft
missed):

| site | call | action |
|---|---|---|
| `cli.py:1396-1397` | `rmtree(real)` + `unlink()` | guard **both** `target` and `real` — a symlink-to-root hides in `real` |
| `cli.py:1402` | `rmtree(target)` | guard `target` |
| `cli.py:1416` | `rm -rf` on the peer (`_delete_on_peer`) | guard `target` |
| `cli.py:1436` | `rmtree(drafter)` (`_delete_drafter`) | guard `drafter` **and** refuse before `packed.drafter_for` runs |
| `sync.py:291` | `rm -rf` on the peer (`prune_peer`) | guard each `model_dir(name)` |
| `image/tts/video .unlink(missing_ok=True)`, `launchd` plist unlink, `store` temp unlink | output files, not model data | out of scope |

`_delete_drafter` needs the guard because `packed.drafter_for` derives
`resolved.parent / f"{name}-drafter"` and then **iterates `resolved.parent`**
(packed.py:131-143). With an `entry.path` pointed at the models root, that is a
`*-drafter` scan of the cluster root: drafter-shaped blast radius, but a delete
site all the same. Cheapest correct place: refuse at the top of `cmd_rm` when
`is_deletable(target)` is False, before `drafter_for` is called at all.

### The tombstone rule: forget a refused name

`prune_peer` must distinguish "this name is unusable" from "the peer delete
failed", because the exit code depends on it.

**A refused name is forgotten, not retained.** The first draft said "retain it so
the user can see and fix it" — that was wrong, and review proved it: nothing
lists tombstones. `removed.json` is read only by `removed_names`/`pending_prunes`,
there is no CLI that prints it, and `rm` cannot create such a name in the first
place (`_rm_paths` refuses it before `_forget_entry`). A retained bad tombstone is
silent permanent residue the user can never see or clear.

Retention also creates no loop, for the record: `pending_prunes` intersects with
`peer_models`, whose keys are basenames of real directories, so a refused name is
never re-offered. Forgetting is both simpler and honest.

### DRY: one guard, three call sites

No second predicate. `is_deletable` lives in `config.py` next to `MODELS`, and the
peer-side validation in `prune_peer` is a thin loop over `model_dir` + `is_deletable`
that reports and continues — not a re-implementation.

## Verification

1. `uvx ruff@0.15.21 check src tests` + `format --check`.
2. Full unit suite green (872 at HEAD).
3. **H1**: `prune_peer([""], shell, dry_run=False)` sends **no** `rm` command and
   reports a refusal; the same for a name whose `model_dir` raises.
4. **H2**: `prune_peer([".", "ok"], …)` refuses `"."`, continues to `"ok"`, and
   the tombstone for `"."` is **kept**.
5. **H3**: `_delete_here(MODELS)` frees nothing and logs a refusal; a symlink at
   `entry.path` resolving to `MODELS` is likewise refused; a normal subdirectory
   still deletes.
6. The existing B5/C12 pins still pass unchanged (`test_core.py:830-877`,
   `test_learned_behaviour.py:1414-1462`).

## Tests to add

- Parametrised `is_deletable` (a unit test of a NEW predicate, not a regression
  test — the function does not exist at HEAD): root, `root/.`, a symlink to root,
  **a differently-cased spelling of the root on a case-insensitive volume**, a
  real subdirectory, a missing subdirectory, a symlink loop (assert False on
  whatever interpreter runs it; do not assume `RuntimeError`).
- `_delete_on_peer` and `_delete_drafter` refuse the root and a symlink to it.
- `prune_peer` with `""`, `"."`, `".."`, `"/etc"` each: no `rm` sent, a refusal
  logged, and the tombstone **forgotten** (so it cannot linger invisibly).
- `prune_peer` with a mixed list: the bad name refused, the good name pruned.
- `_delete_here` on the models root and on a symlink resolving there: nothing
  deleted, refusal logged.
- A pin that a normal model directory still deletes and frees its bytes.

## Non-goals

- No change to `model_dir`'s empty-name behaviour: `sync` depends on it, and
  changing it would break listing/measuring the root.
- No new CLI flag or prompt. Refusal is a log line and a non-zero count, matching
  how `prune_peer` already reports a failed peer delete.
- C3 (peer-pull selection) is S10 and separate.
