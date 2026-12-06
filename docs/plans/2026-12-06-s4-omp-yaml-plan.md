# Plan: S4 — omp's models.yml writer (C1, C2) and reader (C10)

Epic 4 of the bug-hunt sequencing. Worktree `fix/s4-omp-yaml`.

## Constraints that shape every decision

- **PyYAML is not a dependency** and `omp.py` does not import it. The writer is
  manual on purpose: the tool env must stay small and interpreter-agnostic for
  `uv tool install`. **The fix stays manual.** No parser, no emitter.
- `omp.py` is only reachable through `cli.py:49` (`omp_context_window`,
  `write_omp_entry`). `advertised_window` has no production caller today; it is
  the reader `ps`/`show` answer from, and C10 is its defect.

## The three defects, reproduced

### C1: the block-end test is a hardcoded indent, not the block's own

`_replace_provider_block` (omp.py:143-166) finds the provider by `line.strip()`
and then decides where the block ends with:

```python
if stripped.startswith("    ") and not stripped.startswith("        "):
    end = index
```

That is "exactly 4 spaces, not 8" — the layout the writer itself emits — tested
regardless of what indent the file actually uses. Reproduced across indents 2-9
using the real function and real `yaml.safe_load`:

| file indent | result |
|---|---|
| 2 | parses, **`mlx-shard` gone entirely** — the block was overwritten and the provider silently vanished |
| 3 | `ParserError` |
| 4 | correct (the only layout that works) |
| 5, 6, 7, 8, 9 | `ParserError` |

Worse than the findings doc: it records "at 8 the file parses but the next
provider is silently dropped". Measured, 8 is a hard `ParserError`, and the
*only* silent-loss case is indent 2, where the provider disappears with no error
at all. Both are unacceptable; silent loss is the one that reaches a user.

**Root cause in one sentence:** the block's extent is inferred from a constant
instead of from the indent of the line that started it.

### C2: the name is interpolated raw

`write_omp_entry` (omp.py:~78) emits `f"              name: {entry.name}…"`.
Reproduced:

| registry name | parses as |
|---|---|
| `Foo # bar` | `'Foo'` — **truncated at the comment** |
| `Foo: bar` | `ScannerError` — unparseable |
| `- Foo` | `ScannerError` — unparseable |
| `Foo*`, `Foo[1]`, `Foo&anchor`, `Foo {x}`, quotes | correct |

**The findings doc is wrong about which characters break it.** It says
"`*`/`[` make the file unparseable"; measured, those parse fine as plain
scalars. The real breakers are a colon-space anywhere and a leading `- `, plus
the silent `#` truncation.

### C10: the reader pairs by last-seen, not per-entry

`advertised_window` (omp.py:~101-140) walks the provider block keeping one
`window` and one `names_this`, and returns `window if names_this`. An entry
without a `name:` never resets `names_this`, so a nameless trailing entry hands
its window to whatever name was last seen. Reproduced: a block whose first entry
names GLM with `contextWindow: 20000` and whose second entry is nameless with
`contextWindow: 111111` returns **111111** for GLM.

Consequence: `ps` and `show` report a number omp is not planning against.

## Design

### One indent-aware block scan, used by both the writer and the reader

Both `_replace_provider_block` and `advertised_window` currently re-implement
"find the provider, then walk its children". Extract:

```python
def _provider_span(lines: list[str]) -> tuple[int, int, int] | None:
    """(start, end, base_indent) of the mlx-shard provider block, or None."""
```

Rules, all measured against the files we must not corrupt:
- `start` is the first line whose `strip()` is exactly `f"{PROVIDER}:"`.
- `base_indent` is that line's indent. **This is the whole fix.** Nothing
  compares against a constant.
- `end` is the first later line that is non-blank and has `indent <= base_indent`.
- Blank lines inside the block do not end it (a blank line cannot dedent).

Then `_replace_provider_block` replaces `lines[start:end]` with the new block
**re-indented to `base_indent`**, and `advertised_window` iterates
`lines[start+1:end]`. One scan, two consumers, no second convention.

The emitted block must therefore be generated at `base_indent`, not at a fixed
4. `write_omp_entry` builds it from `_provider_block(entry, window, indent)`.

### Quote the COMPOSED display string, not the bare name

**Correction from review, and it is load-bearing.** The emitted scalar is
`f"name: {entry.name}{_mode_label(...)}"` (omp.py:59) — name **plus** a
`" (2 Macs, sharded)"` / `" (this Mac)"` label, in one YAML scalar. Quoting only
`entry.name` would emit:

```yaml
name: "Foo: bar" (2 Macs, sharded)
```

which is a `ScannerError`: a double-quoted scalar ends at its closing quote and
the trailing plain text on the same line is not legal YAML. So the predicate runs
on the **composed display string** and quotes the whole thing:

```yaml
name: "Foo: bar (2 Macs, sharded)"
```

The plain case is untouched: `m (this Mac)` contains no trigger character, so it
stays unquoted and `test_learned_behaviour.py:196` (`"name: m (this Mac)" in text`)
still passes byte for byte.

### Two readers, one unquote — or the writer fix breaks the readers

`advertised_window` is not the only consumer of the emitted name.
`supervisor._model_named_in_omp` (supervisor.py:453-471, called at :435 for
`_resident_path`) does the same thing: strips `name:`, then
`value.split(" (")[0].strip()`. If the writer starts quoting, that reader sees
`"Foo: bar` and never matches the registry name, so `_resident_path` mis-resolves
what to serve after an eviction. Fixing only `advertised_window` would recreate
exactly the writer/reader split this plan exists to remove.

So: **one unquote helper, both readers.** `_unquote_name(value)` strips one
matching pair of surrounding double quotes and unescapes the two escapes the
writer emits.

**Order of operations is load-bearing:** unquote FIRST, then split on `" ("` for
the label, then compare. Splitting first yields `"Foo:` garbage. That order goes
in both readers and in the tests.

### Quoting: a whitelist, not a blacklist — measured

**My first draft used a blacklist of YAML metacharacters. Review proved it
incomplete, and I measured every claim before accepting it.** Registry names are
POSIX directory basenames (`registry.py` does `ModelEntry(name=path.name, …)`),
so any of these is reachable, and each one broke the blacklist:

| name | emitted plain | verdict |
|---|---|---|
| `[Foo]`, `{Foo}`, `,Foo`, `]Foo`, `}Foo` | `ParserError` | unparseable |
| `%Foo` | `ScannerError` | unparseable |
| `!Foo` | `ConstructorError` | unparseable |
| `Foo:` | `ScannerError` (the `: ` check missed it: the label supplies the space) | unparseable |
| `Foo\nbar` | `ScannerError` | unparseable |
| `Foo\x01bar` | `ReaderError` | unparseable |
| `  lead` | parses as `lead (this Mac)` | **silently wrong** |
| `""` (empty name) | parses as `(this Mac)` | **silently wrong** |
| `Foo # bar` | parses as `Foo` | **silently truncated** |

A blacklist cannot be proved complete. A whitelist can:

```python
_PLAIN_NAME = re.compile(r"[A-Za-z][A-Za-z0-9 ._()+/-]*\Z")

def _name_scalar(entry_name: str, label: str) -> str:
    """The YAML scalar for the display name: plain when provably safe, else quoted."""
    composed = f"{entry_name}{label}"
    if _PLAIN_NAME.match(composed):
        return composed            # keeps "m (this Mac)" byte-identical
    return json.dumps(composed, ensure_ascii=False)
```

`json.dumps` emits a valid YAML double-quoted scalar for everything except one
class. **Measured:** quoting fixes 16 of the 17 names above, including the
silent-wrong and silent-truncation ones. The exception is a raw control
character such as DEL (`\x7f`), which no YAML plain or double-quoted scalar can
carry — `ReaderError` either way. Names come from directory basenames, and a
name holding DEL is not a model directory anyone can create and use, so this is
recorded as a known limit rather than a fix: `json.dumps` still quotes it, and
the failure is a clear parse error on write, not silent corruption.

The whitelist is deliberately narrow. It covers every name in the registry today
(`Qwen3-Coder-30B-A3B-Instruct-3bit`, `GLM-4.7-Flash-MLX-4bit`, `Ternary-Bonsai-27B-mlx-2bit`)
and the composed ` (2 Macs, sharded)` / ` (this Mac)` labels, and quotes anything
unusual. Over-quoting is harmless: a quoted plain name reads back identically.

### Reader: per-entry state, reset at each `- `

`advertised_window` becomes: split the span into entries at lines whose stripped
form starts `- `; for each entry, collect its own `contextWindow` and `name`;
return the window of the entry whose name matches. A nameless entry can then
never donate its window. An entry with several keys keeps last-wins within
itself, which matches YAML mapping semantics.

## Verification

1. `uvx ruff@0.15.21 check src tests` + `format --check`.
2. Full unit suite green (currently 809).
3. **C1 closed**: for indents 2..9, the writer produces a file that parses,
   keeps `mlx-shard`, keeps every other provider, and carries the new window.
   Same script that reproduced the breakage.
4. **C2 closed**: for each of `#`, `: `, leading `- `, plus the benign set,
   the emitted name round-trips through `yaml.safe_load` unchanged.
5. **C10 closed**: the nameless-trailing-entry file returns 20000, not 111111.
6. Quoted name written by the writer is read back by `advertised_window`
   (the two halves agree).

## Tests to add

- Parametrised writer test over indents 2..9: parses, `mlx-shard` present, all
  other providers present, window updated.
- Parametrised name round-trip: `#`, `: `, leading `- `, quotes, backslash,
  plus the plain set, each read back by `yaml.safe_load` and by
  `advertised_window`.
- Nameless-trailing-entry test returning the named entry's window (C10).
- A pin that a blank line inside the provider block does not end it, **and the
  sharper shape**: a blank line then a sibling provider at `base_indent`, asserting
  the sibling survives byte for byte. The blank-only pin does not fail if someone
  later "simplifies" the rule into skipping indents; this one does.
- A pin that `supervisor._model_named_in_omp` and `omp.advertised_window` return
  the same registry name for a quoted entry (both readers, one unquote).
- A byte-identical pin: for the canonical 4-space file, the new block builder's
  output equals today's block, guarding the "no key reordering" non-goal
  mechanically.
- A pin that a file with the provider ABSENT still reports "no block found"
  rather than corrupting anything.

## Non-goals

- No YAML library. The manual writer stays manual.
- No change to what `write_omp_entry` writes beyond indentation and the name
  scalar (no key reordering, no `baseUrl`/`maxTokens` changes).
- No new consumer for `advertised_window`; C10 is about its correctness, not
  about wiring it somewhere.
- Deeper-indented comments *inside* the block are assimilated into the span and
  overwritten on write, exactly as today (a comment at child indent passes the
  same prefix tests a key does). The blank-line rule is not a broader "any
  non-key junk ends the block" guarantee and must not be generalised into one.
