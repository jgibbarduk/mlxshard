"""Pointing omp at whatever is being served.

omp's provider entry is rewritten rather than extended, because `mlx_lm.server`
treats any model id other than `default_model` as a filesystem path and reloads,
destroying the resident model. Only one model is resident, so a second live entry
would be a broken one.
"""

from __future__ import annotations

from .config import OMP_MODELS, PROVIDER, CLUSTER_DEFAULT
from .registry import ModelEntry, context_window
from .shell import log


def _advertised_window(entry: ModelEntry, *, mode: str = "", context: int | None = None) -> int:
    """The `contextWindow` to write: an explicit request, clamped by the model.

    Unset (`None`) derives the window from the serving mode, exactly as before.
    A given value is the user's own decision and is honoured — but only up to the
    model's hard ceiling, never past it. The ceiling is a fact about the model,
    not about current machine pressure: `registry.context_window` already returns
    the packed server's enforced `--context` for packed weights and the trained
    window otherwise, so one call covers both. Clamping by `context_budget`
    instead would fold live swap back in and make `--context` inert again, which
    is the bug `514b2ab` fixed.

    `context_window` returns 0 when the config is unreadable; 0 means *unknown*
    and clamps nothing, because `min(context, 0)` would write `contextWindow: 0`.

    The asymmetry is deliberate and must not be "fixed": the derive path goes
    through `context_budget`, so it inherits the sharded prefill ceiling, while an
    explicit value does not. Folding the budget back in here is the exact change
    that made `--context` inert in the first place. An explicit value above the
    fp16 prefill wall is still possible and is a real OOM risk on this pair; that
    is hunt finding C5 (MLXS-45), which owns the KV-pricing fix.

    A value <= 0 is a usage error, rejected by the caller while the `int | None`
    is still in hand; this helper only sees `None` or a positive value.
    """
    if context is None:
        return omp_context_window(entry, mode=mode)
    ceiling = context_window(_model_path(entry))
    return min(context, ceiling) if ceiling else context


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
    model's own ceiling: `_advertised_window` clamps it to the window the model can
    actually serve. A ceiling of 0 means the config was unreadable, so it clamps
    nothing rather than clamping to a default.
    """
    window = _advertised_window(entry, mode=mode, context=context)
    block = (
        f"    {PROVIDER}:\n"
        f"        baseUrl: http://127.0.0.1:{CLUSTER_DEFAULT.api_port}/v1\n"
        f"        api: openai-completions\n"
        f"        auth: none\n"
        f"        models:\n"
        f"            - contextWindow: {window}\n"
        f"              id: default_model\n"
        f"              name: {entry.name}{_mode_label(_model_path(entry), mode=mode)}\n"
        f"              maxTokens: 8192\n"
        f"              reasoning: true\n"
    )
    try:
        text = OMP_MODELS.read_text()
    except OSError as exc:
        log(f"cannot read {OMP_MODELS}: {exc}")
        return False

    replaced, ok = _replace_provider_block(text, block)
    if not ok:
        log(f"no '{PROVIDER}:' provider block found in {OMP_MODELS}")
        return False
    OMP_MODELS.write_text(replaced)
    return True


def advertised_window(name: str) -> int:
    """The contextWindow omp is currently told this model has, or 0 when unset.

    Read from the entry rather than recomputed, so `mlxshard ps`, `list` and `show`
    report the number the client is actually planning against. Returns 0 when the
    entry is absent, names a different model, or carries no window, and the caller
    then falls back to deriving one.
    """
    try:
        text = OMP_MODELS.read_text(encoding="utf-8")
    except OSError:
        return 0
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.strip() == f"{PROVIDER}:":
            start = index
            break
    if start is None:
        return 0
    window = 0
    names_this = False
    # Scope to ONE provider: another provider's block is indented too, so a bare
    # indentation check runs straight through it. Measured 2026-12-04: `mlx-shard`
    # is not last in models.yml, so the loop kept reading the ollama block and
    # returned 131072 -- some other provider's last window.
    base_indent = len(lines[start]) - len(lines[start].lstrip())
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        if indent <= base_indent:
            break
        key = stripped.removeprefix("- ").strip()
        if key.startswith("contextWindow:"):
            try:
                window = int(key.split(":", 1)[1].strip())
            except ValueError:
                return 0
        elif key.startswith("name:"):
            # `name: GLM-... (2 Macs, sharded)` -> the registry name.
            names_this = key[len("name:") :].strip().split(" (")[0].strip() == name
    return window if names_this else 0


def _replace_provider_block(text: str, block: str) -> tuple[str, bool]:
    """Swap the provider's YAML block, keeping every other provider intact."""
    lines = text.splitlines(keepends=True)
    start = None
    for index, line in enumerate(lines):
        if line.strip() == f"{PROVIDER}:":
            start = index
            break
    if start is None:
        return text, False
    end = len(lines)
    for index in range(start + 1, len(lines)):
        stripped = lines[index]
        if (
            stripped.strip()
            and not stripped.startswith("        ")
            and not stripped.startswith("    ")
        ):
            end = index
            break
        if stripped.startswith("    ") and not stripped.startswith("        "):
            end = index
            break
    return "".join(lines[:start] + [block] + lines[end:]), True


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
        return 32768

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
