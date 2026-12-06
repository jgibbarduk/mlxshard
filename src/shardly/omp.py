"""Pointing omp at whatever is being served.

omp's provider entry is rewritten rather than extended, because `mlx_lm.server`
treats any model id other than `default_model` as a filesystem path and reloads,
destroying the resident model. Only one model is resident, so a second live entry
would be a broken one.
"""

from __future__ import annotations

import json
import re

from . import store
from .config import OMP_MODELS, PROVIDER, CLUSTER_DEFAULT
from .registry import ModelEntry, context_window
from .shell import log

#: Names that are provably safe as a YAML plain scalar. A whitelist, not a
#: blacklist: measured 2026-12-06, a blacklist of YAML metacharacters missed
#: `[Foo]`/`{Foo}`/`,Foo` (ParserError), `%Foo` (ScannerError), `!Foo`
#: (ConstructorError), `Foo:` (the `: ` check missed it because the mode label
#: supplies the space), and the two silent ones — `  lead` parsed as `lead` and
#: `Foo # bar` parsed as `Foo`. A blacklist cannot be proved complete; this can.
_PLAIN_NAME = re.compile(r"[A-Za-z][A-Za-z0-9 ._()+/-]*\Z")


def _advertised_window(entry: ModelEntry, *, mode: str = "", context: int | None = None) -> int:
    """The `contextWindow` to write: an explicit request, clamped by what can serve it.

    Unset (`None`) derives the window from the serving mode, exactly as before.
    A given value is the user's own decision and is honoured — but only up to the
    hard ceiling for the mode it will run in, never past it. That ceiling is
    `_hard_ceiling`: the model's own window AND the pair's prefill wall, whichever
    is smaller, because a model trained to 40,960 tokens still dies at 40,000
    tokens of prefill on this pair. Clamping by `context_budget` instead would
    fold live swap back in and make `--context` inert again, which is the bug
    `514b2ab` fixed.

    A ceiling of 0 means *unknown*, and unknown clamps nothing: `min(context, 0)`
    would write `contextWindow: 0`, the exact bug C16 opens with.

    The value must be positive. `0` and negatives are rejected here rather than
    written: `write_omp_entry` reports write failures with `False`, so a bad flag
    must not reach it looking like one, and a silently-corrected window is how the
    `0`-means-unset bug hid in the first place. `_reject_bad_context` is the
    user-facing guard; this is the invariant.
    """
    if context is not None and context <= 0:
        raise ValueError(f"context must be positive, not {context}")
    if context is None:
        return omp_context_window(entry, mode=mode)
    ceiling = _hard_ceiling(entry, mode=mode)
    return min(context, ceiling) if ceiling else context


def _hard_ceiling(entry: ModelEntry, *, mode: str = "") -> int:
    """The largest window this model can be served at, in this mode.

    Two independent facts, whichever is smaller: what the model accepts (its
    trained window, or a packed server's enforced `--context`), and what the pair
    survives. The second is not a property of the checkpoint — a 40,960-token
    model still dies at 40,000 tokens of prefill on this pair — so it cannot come
    from `context_window`.

    A packed checkpoint is the exception to the pair term, not an example of it:
    it decodes on one Mac and has no `shard()` at all, so the pair ceiling can
    never apply whatever a stray `mode` says. Its enforced `--context` IS its
    ceiling, so that is returned outright rather than min'd with a pair figure
    that would cut a packed server's 32,768 down to 32,000.

    `0` means "unknown" for both, and unknown clamps nothing: `min(v, 0)` would
    write `contextWindow: 0`.
    """
    from . import models, packed

    path = _model_path(entry)
    if packed.is_packed(path):
        return packed.context_window()
    pair_ceiling = models.prefill_ceiling(mode)
    known = [c for c in (context_window(path), pair_ceiling) if c]
    return min(known) if known else 0


def write_omp_entry(entry: ModelEntry, *, mode: str = "", context: int | None = None) -> bool:
    """Point omp's provider at the running pair.

    The id is always `default_model`: mlx_lm.server treats any other string as a
    literal path and reloads, destroying the resident model. Several ids cannot
    all be live at once either, since only one model is resident — so the entry
    is rewritten rather than added alongside. The packed runtime accepts any id,
    so the same value serves both runtimes unchanged.

    `mode` is the mode the pair was started in, and it has to be passed: the
    window is a function of it. Without it this wrote the whole-model figure —
    measured: `use` put 20,679 into omp's config for GLM while `ps` reported the
    48,000 the sharded pair actually serves, so omp planned turns the server
    would refuse.

    `context` is an explicit window from `--context`: unset derives one, and a
    given value beats that derived figure — the flag was inert before `514b2ab`
    because every write recomputed the window from live swap. It does NOT beat the
    hard ceiling: `_advertised_window` clamps it to the smaller of the model's own
    window and the pair's prefill wall for the mode it will run in. A ceiling of 0
    means unknown, so it clamps nothing rather than clamping to a default.

    The value must be POSITIVE. A `0` or negative is a `ValueError`, not a silent
    fallback or a verbatim write: `0` used to read as "not given" and a negative
    was written as `contextWindow: -5`. There is deliberately no upper bound
    beyond the ceiling check above — the contract is "positive", not "[1024,
    window]", because a 1-token window is silly but it is still the caller's
    decision.
    """
    window = _advertised_window(entry, mode=mode, context=context)
    try:
        text = OMP_MODELS.read_text()
    except OSError as exc:
        log(f"cannot read {OMP_MODELS}: {exc}")
        return False

    # One scan, and its answer decides both the extent and the indentation of
    # the replacement. A second scan here is how the two halves drift apart.
    lines = text.splitlines(keepends=True)
    span = _provider_span(lines)
    if span is None:
        log(f"no '{PROVIDER}:' provider block found in {OMP_MODELS}")
        return False
    start, end, base_indent = span
    block = _provider_block(entry, window, base_indent, mode=mode)
    # NOT `write_text`: this is the user's own omp config, and a crash mid-write
    # would truncate every provider they have, not just ours. C1 and C2 exist to
    # protect this file; a non-atomic writer is the one way left to lose it. The
    # same helper already guards the plists and the token (`launchd.py:319`,
    # `sync.py:380`), and it takes the `_locked` flock with it, so two concurrent
    # `shardly use` runs cannot read-modify-write over each other either.
    # 0644, not the token writer's 0600: a models.yml is not a secret.
    store.write_bytes_atomic(
        OMP_MODELS, "".join(lines[:start] + [block] + lines[end:]).encode("utf-8"), 0o644
    )
    return True


def advertised_window(name: str) -> int:
    """The contextWindow omp is currently told this model has, or 0 when unset.

    Read from the entry rather than recomputed, so `shardly ps`, `list` and `show`
    report the number the client is actually planning against. Returns 0 when the
    entry is absent, names a different model, or carries no window, and the caller
    then falls back to deriving one.
    """
    try:
        text = OMP_MODELS.read_text(encoding="utf-8")
    except OSError:
        return 0
    lines = text.splitlines()
    span = _provider_span(lines)
    if span is None:
        return 0
    start, end, _ = span
    # Scope to ONE provider: another provider's block is indented too, so a bare
    # indentation check runs straight through it. Measured 2026-12-04: `mlx-shard`
    # is not last in models.yml, so the loop kept reading the ollama block and
    # returned 131072 -- some other provider's last window.
    #
    # State is per ENTRY, reset at every `- `: one `window` plus one `names_this`
    # for the whole block let a nameless trailing entry donate its window to the
    # last name seen. Measured 2026-12-06: GLM's 20,000 came back as 111,111.
    entries: list[dict[str, str]] = []
    for line in lines[start + 1 : end]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("- "):
            entries.append({})
            stripped = stripped[2:].strip()
        if not entries:
            # A provider-level key (`baseUrl`, `models`, ...), not a model entry.
            continue
        key, _, value = stripped.partition(":")
        entries[-1][key.strip()] = value.strip()
    for entry in entries:
        if "name" not in entry:
            # A nameless entry must never donate its window to a named one.
            continue
        # Unquote FIRST, then drop the mode label: the writer quotes the whole
        # `name (2 Macs, sharded)` scalar, and splitting a quoted scalar first
        # compares `"Foo:` against `Foo`.
        # No `.strip()` after the split: the label always begins with " (", so
        # everything before it IS the registry name. Stripping would eat the
        # leading space of a name like `  lead`, which the writer now preserves by
        # quoting — the exact silent-wrong case C2 fixes.
        if _unquote_name(entry["name"]).split(" (")[0] != name:
            continue
        try:
            return int(entry["contextWindow"])
        except (KeyError, ValueError):
            return 0
    return 0


def _provider_span(lines: list[str]) -> tuple[int, int, int] | None:
    """`(start, end, base_indent)` of the mlx-shard provider block, or None.

    `base_indent` is the indent of the `mlx-shard:` line itself, and it is the
    only thing that decides where the block ends. The old test was "exactly 4
    spaces, not 8" -- the layout this writer emits -- applied to whatever indent
    the file actually used. Measured 2026-12-06 across file indents 2-9: at 2 the
    provider was overwritten and `mlx-shard` vanished with no error at all; 3 and
    5-9 raised ParserError; only 4 worked.

    A blank line cannot dedent, so it never ends the block. A non-blank line at or
    below `base_indent` does. A deeper-indented comment inside the block is part
    of it and is overwritten, exactly as it always was.
    """
    start = None
    for index, line in enumerate(lines):
        if line.strip() == f"{PROVIDER}:":
            start = index
            break
    if start is None:
        return None
    base_indent = _indent(lines[start])
    for index in range(start + 1, len(lines)):
        line = lines[index]
        if not line.strip():
            continue
        if _indent(line) <= base_indent:
            return start, index, base_indent
    return start, len(lines), base_indent


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _unquote_name(value: str) -> str:
    """The registry name behind a `name:` scalar written by `_name_scalar`.

    The writer quotes anything outside `_PLAIN_NAME`, so a reader that compares
    the raw scalar never matches a quoted name. `json.loads` is the exact inverse
    of the `json.dumps` the writer uses; a value that is not a JSON string is
    returned unchanged, so a hand-written plain scalar is untouched.
    """
    if len(value) >= 2 and value.startswith('"') and value.endswith('"'):
        try:
            decoded = json.loads(value)
        except ValueError:
            return value
        if isinstance(decoded, str):
            return decoded
    return value


def _name_scalar(entry_name: str, label: str) -> str:
    """The YAML scalar for the display name: plain when provably safe, else quoted.

    The scalar is the COMPOSED name+label, not the bare name: quoting only the
    name emits `name: "Foo: bar" (2 Macs, sharded)`, a ScannerError, because a
    double-quoted scalar ends at its closing quote and the trailing text on the
    line is not legal YAML.

    Measured 2026-12-06: quoting the composed string fixes 16 of the 17 names the
    raw interpolation broke, including the silent ones (`Foo # bar` truncated at
    the comment, `  lead` stripped, an empty name). The known limit is a raw
    control character such as DEL, which no plain or double-quoted YAML scalar can
    carry: `json.dumps` still quotes it, so the failure is a clear parse error on
    write rather than silent corruption.
    """
    composed = f"{entry_name}{label}"
    if _PLAIN_NAME.match(composed):
        return composed
    return json.dumps(composed, ensure_ascii=False)


def _provider_block(entry: ModelEntry, window: int, base_indent: int, *, mode: str = "") -> str:
    """The provider's YAML block, written at the indent the file already uses.

    The body is built with the provider at column 0 and every key at its offset
    from it (keys +4, the `- ` marker +8, the entry's continuation keys +10), then
    shifted once by `base_indent`. Nothing here compares an indent against a
    constant: the only input is the indent of the `mlx-shard:` line that
    `_provider_span` measured. At `base_indent == 4` this is byte-for-byte what the
    old hardcoded literal emitted.
    """
    lines = [
        f"{PROVIDER}:",
        f"    baseUrl: http://127.0.0.1:{CLUSTER_DEFAULT.api_port}/v1",
        "    api: openai-completions",
        "    auth: none",
        "    models:",
        f"        - contextWindow: {window}",
        "          id: default_model",
        f"          name: {_name_scalar(entry.name, _mode_label(_model_path(entry), mode=mode))}",
        "          maxTokens: 8192",
        "          reasoning: true",
    ]
    prefix = " " * base_indent
    if prefix:
        lines = [prefix + line for line in lines]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Argument parsing
# --------------------------------------------------------------------------


def omp_context_window(entry: ModelEntry, *, mode: str = "") -> int:
    """Prompt window to advertise to omp: what this machine can actually serve.

    Capped by KV headroom, not by the trained window. Measured here: 17.76 GiB
    of Metal working set, so a 7.49 GiB model leaves ~9 GiB for KV — about 48k
    tokens at 41 KiB/token, against a config that advertises 262,144. Telling
    omp the trained figure makes it plan turns the server cannot hold, which
    surfaces as an out-of-memory mid-request rather than a clean refusal.

    `mode` is the serving mode the window is being advertised for: sharded models
    hold only their share of the weights here, so they have far more KV headroom
    than a whole-model calculation gives them.
    """
    from . import models, packed

    path = _model_path(entry)
    if packed.is_packed(path):
        # A packed server refuses anything past the --context it was started
        # with; its trained window is pure fiction for a client.
        return packed.context_window()

    trained = context_window(path)
    if not trained:
        # No readable config, so the model's own window is unknown. The PAIR's
        # wall is not unknown, though: a sharded model dies at the same prefill
        # whatever its config says, and the old flat 32768 sat 768 tokens past
        # the proven step-256 ceiling of 32,000 — in the fail-loud direction, but
        # still a window the pair cannot hold. Use the pair figure when there is
        # one, and only fall back to a conservative constant when there is not.
        return models.prefill_ceiling(mode) or 32768

    servable = models.context_budget(path, mode=mode)
    # context_budget falls back to min(target, window) when it cannot measure
    # the machine; in that case the trained window is the honest answer.
    return min(trained, servable) if servable else trained


def _mode_label(model_path: str, *, mode: str = "") -> str:
    """State where the model actually runs, so omp's display name is not a lie.

    The entry previously always said "2x Mac, sharded", including when the model
    was served on this Mac alone. `mode` is the mode it was started in, which can
    differ from the fit answer (an explicit `--mode shard` on a model that fits).
    """
    from .pair import fits_one_mac

    if mode:
        sharded = mode != "single"
    else:
        sharded = not fits_one_mac(model_path)
    return " (2 Macs, sharded)" if sharded else " (this Mac)"


def _model_path(entry: ModelEntry) -> str:
    """Resolved weights directory for an entry."""
    from .config import entry_path

    return entry_path(entry)
