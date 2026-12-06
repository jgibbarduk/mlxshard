"""Terminal formatting for `list` / `ps`.

Sizes are decimal (1000-based), matching ollama's `format/bytes.go`, so the
numbers a user already reads in ollama look the same here.
"""

from __future__ import annotations

import shutil
import sys
import time

_UNITS = ("B", "KB", "MB", "GB", "TB")


def human_size(n: float) -> str:
    """Bytes to ollama-style decimal size."""
    value = float(n)
    for unit in _UNITS:
        if abs(value) < 1000 or unit == _UNITS[-1]:
            if unit == "B":
                return f"{value:.0f} B"
            return f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} TB"


def size_text(size: int | None) -> str:
    """Human size for a table cell, or "unknown" when there is no directory.

    None means the entry's name cannot be resolved to a directory at all (a
    legacy `'.'` entry), not that the directory is empty: printing "0 B" there
    would claim the weights are missing rather than unmeasurable.
    """
    return "unknown" if size is None else human_size(size)


def human_duration(seconds: float) -> str:
    """Coarse duration: '5 seconds', '3 minutes', '2 hours'. Not a timestamp.

    Separate from `human_age` because passing a duration where a timestamp is
    expected silently produced "20783 days ago" for a process 5 minutes old.
    """
    seconds = max(0.0, seconds)
    for limit, div, unit in (
        (60, 1, "second"),
        (3600, 60, "minute"),
        (86400, 3600, "hour"),
    ):
        if seconds < limit:
            count = int(seconds / div)
            return f"{count} {unit}{'' if count == 1 else 's'}"
    return f"{int(seconds / 86400)} days"


def human_age(ts: float, now: float | None = None) -> str:
    """Coarse relative time: '3 hours ago', 'Never' for a missing stamp.

    The minute unit is `min`/`mins`, not `minute`/`minutes`: this string is a
    MODIFIED column in a table that has to fit a terminal, and it is the only unit
    long enough to shift the right-hand column.
    """
    if ts <= 0:
        return "Never"
    delta = max(0.0, (now or time.time()) - ts)
    for limit, div, plural, singular in (
        (60, 1, "seconds", "second"),
        (3600, 60, "mins", "min"),
        (86400, 3600, "hours", "hour"),
    ):
        if delta < limit:
            count = int(delta / div)
            return f"{count} {singular if count == 1 else plural} ago"
    days = int(delta / 86400)
    return f"{days} day{'' if days == 1 else 's'} ago"


#: Spaces between columns. One number, because the width arithmetic below and the
#: row rendering must agree or columns drift by a character per section.
GAP = 2


def column_widths(rows: list[tuple[str, ...]]) -> list[int]:
    """Widest cell in each column."""
    return [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]


def column_start(widths: list[int], index: int) -> int:
    """x position where column `index` begins, gaps included.

    The single definition of "where does this column start". Callers that align
    two tables derive from it instead of re-deriving `sum(...) + 2 * n`, which is
    the arithmetic that produced an off-by-one when it was written out by hand.
    """
    return sum(widths[:index]) + GAP * index


def terminal_width() -> int:
    """Usable terminal width, or 0 when stdout is not a terminal.

    Zero means "lay out naturally": piping `mlxshard list` into a file or a pager
    must not pad every line to a width nobody is looking at.
    """
    if not sys.stdout.isatty():
        return 0
    return shutil.get_terminal_size().columns


def fill_growth(widths: list[int], target: int, columns: int = 2) -> list[int]:
    """Extra width for the LEAD columns, to spread a table across `target`.

    Only NAME and SIZE grow, and that is deliberate: they are the two columns
    every section has (`list` prints one 8-column table and three 6-column ones),
    so growing them by the same amounts keeps all four tables lined up down the
    page. A per-index vector would widen VERIFIED in one table and RESOLUTIONS in
    another, which is the misalignment the shared lead widths already exist to
    prevent. The space also belongs there -- model names are what run long.

    The slack is split evenly, with the remainder going to the earlier column, so
    no column grows by two before every column has grown by one. Nothing is ever
    shrunk: truncating a model name is worse than a table that misses the width.
    """
    slack = target - (sum(widths) + GAP * (len(widths) - 1))
    if slack <= 0 or columns <= 0:
        return [0] * max(columns, 0)
    share, extra = divmod(slack, columns)
    return [share + (1 if index < extra else 0) for index in range(columns)]


def _apply_growth(widths: list[int], growth: list[int]) -> list[int]:
    """`widths` widened by the shared growth vector (lead columns only)."""
    return [width + (growth[i] if i < len(growth) else 0) for i, width in enumerate(widths)]


def table(
    rows: list[tuple[str, ...]], widths: list[int] | None = None, *, growth: list[int] | None = None
) -> str:
    """Left-align columns, `GAP` apart, trailing space trimmed.

    `widths` lets a caller align several tables to the same columns. Without it
    each call pads to its own widest cell, which is right for a lone table and
    wrong for `list`, whose LLM table and per-kind tables then put VERIFIED and
    MODIFIED at different x positions -- the sections read as separate tables
    rather than one report.

    `growth` is `fill_growth`'s per-column extra width. It arrives as one vector
    computed for the whole report rather than a target width per table, so every
    section widens its columns by the same amounts and the sections keep lining
    up; the space moves out of the right margin.
    """
    if not rows:
        return ""
    if widths is None:
        widths = column_widths(rows)
    if growth:
        widths = _apply_growth(widths, growth)
    return "\n".join(
        (" " * GAP).join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
        for row in rows
    )


LIST_HEADER = ("NAME", "SIZE", "ARCH", "KIND", "LAYERS", "PLAN", "CONTEXT", "VERIFIED", "MODIFIED")
KIND_HEADER = ("NAME", "SIZE", "RUNTIME", "RESOLUTIONS", "VERIFIED", "MODIFIED")


def list_table(rows: list[tuple[str, ...]], *, growth: list[int] | None = None) -> str:
    """NAME / SIZE / ARCH / KIND / LAYERS / PLAN / CONTEXT / VERIFIED / MODIFIED.

    ARCH and KIND answer "will this shard well?" before a download or a serve:
    a MoE model keeps only ~0.70-0.79x of its decode when split, a dense model is
    at parity. PLAN answers the question that follows: what `use` would actually
    do with it here — one Mac, pipeline, tensor sharding, or unsupported.
    CONTEXT is the servable window, marked when it is below what an agent client
    needs for its system prompt and tool schemas.
    """
    if not rows:
        return "no models — run: mlxshard pull <hf-repo>"
    return table([LIST_HEADER, *sorted(rows)], growth=growth)


def list_widths(rows: list[tuple[str, ...]]) -> list[int]:
    """Column widths of the LLM table, header included."""
    return column_widths([LIST_HEADER, *rows])


def _lead_widths(tables: list[list[tuple[str, ...]]]) -> tuple[int, int]:
    """Widest NAME and SIZE across every section, header included.

    Those two columns exist in every table, so they get one width for the whole
    report. A reader scanning sizes should not have to re-find the column after
    each heading.
    """
    name = max([len(LIST_HEADER[0])] + [len(r[0]) for rows in tables for r in rows])
    size = max([len(LIST_HEADER[1])] + [len(r[1]) for rows in tables for r in rows])
    return name, size


def model_report(
    llm_rows: list[tuple[str, ...]],
    sections: list[tuple[str, list[tuple[str, ...]]]],
    *,
    width: int = 0,
) -> str:
    """The whole `list` report: the LLM table, then one table per non-LLM kind.

    Layout is owned here, once, because it spans sections: NAME and SIZE are
    measured across every table so those columns line up down the page, and
    VERIFIED / MODIFIED are aligned by widening each kind's RESOLUTIONS -- the
    column immediately before them -- until they start where the LLM table's
    VERIFIED does.

    `sections` is `[(heading, rows)]` in print order; an empty kind prints
    nothing at all rather than a heading over no rows.

    `width` spreads every section across the terminal so the tables share one
    right edge instead of each ending at its own last cell.
    """
    live = [(heading, rows) for heading, rows in sections if rows]
    if not llm_rows and not live:
        return list_table([])
    name_w, size_w = _lead_widths([r for r in [llm_rows] if r] + [r for _, r in live])

    # One width list per section, so the alignment below can be expressed once.
    blocks: list[tuple[str, list[tuple[str, ...]], list[int]]] = []
    if llm_rows:
        widths = list_widths(llm_rows)
        blocks.append(("", llm_rows, widths))
    for heading, rows in live:
        widths = column_widths([KIND_HEADER, *sorted(rows)])
        blocks.append((heading, rows, widths))
    for _, _, widths in blocks:
        widths[0], widths[1] = name_w, size_w

    # VERIFIED is column 7 in the LLM table, 4 in a kind table. Anchor on the LLM
    # table; with no LLMs, on the widest kind table so the kinds still agree.
    anchor = next((w for h, _, w in blocks if not h), None)
    verified_x = (
        column_start(anchor, 7) if anchor else max(column_start(w, 4) for _, _, w in blocks)
    )

    # One growth vector for the whole page, from the widest block. It only spans
    # NAME and SIZE -- the columns every section has -- so all four tables stay
    # aligned while the page still reaches the terminal width.
    head = blocks[0][2] if blocks else []
    growth = fill_growth(head, width) if width and head else None

    out: list[str] = []
    for heading, rows, widths in blocks:
        if heading:
            widths[3] += max(0, verified_x - column_start(widths, 4))
            out.extend(["", heading, table([KIND_HEADER, *sorted(rows)], widths, growth=growth)])
        else:
            out.append(table([LIST_HEADER, *sorted(rows)], widths, growth=growth))
    return "\n".join(out)


def filled(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    """A standalone table spread across the terminal, or laid out naturally.

    The one-liner form of "print this with the page filled": `history`,
    `discover` and `sync audit` each print a single table, and each had its own
    `table([header, *rows])` that stopped at the last cell. `list`/`ps` cannot use
    this -- they align several sections -- so they compute one `fill_growth` for
    the whole report instead.
    """
    width = terminal_width()
    growth = fill_growth(column_widths([header, *rows]), width) if width else None
    return table([header, *rows], growth=growth)


def kind_table(rows: list[tuple[str, ...]], align_left: int | None = None) -> str:
    """NAME / SIZE / RUNTIME / RESOLUTIONS / VERIFIED / MODIFIED for a non-LLM kind.

    RUNTIME is the program that loads the model and RESOLUTIONS the sizes its gates
    proved, which is the pair of facts that decides whether it can run here at all.

    `align_left` is where the LLM table's VERIFIED column starts
    (`column_start(list_widths(...), 7)`). This table has one column fewer, so
    widening RESOLUTIONS until its VERIFIED starts there too is what makes the
    sections line up. Without it every section pads itself and the page reads as
    three unrelated tables.
    """
    if not rows:
        return ""
    all_rows = [KIND_HEADER, *sorted(rows)]
    widths = column_widths(all_rows)
    if align_left is not None:
        # VERIFIED is column 4 here; widening column 3 shifts its start right by
        # exactly the amount added, because column 3 precedes it.
        widths[3] += max(0, align_left - column_start(widths, 4))
    return table(all_rows, widths)


def kind_label(kind: str) -> str:
    """Table heading for a kind: `Image`, `Tts` and `Video` read badly, so name them."""
    return {"image": "Image", "tts": "Speech", "video": "Video"}.get(kind, kind.upper())


def ps_table(
    rows: list[tuple[str, str, str, str, str, str]], *, growth: list[int] | None = None
) -> str:
    """NAME / SIZE / CONTEXT / SERVING / PLAN / STATUS for the running pair.

    SERVING is what the process was actually started as; PLAN is what `use` would
    start now. Two columns rather than one because they can disagree, and that
    disagreement is the thing a reader needs to see: a stale process left in the
    slower of two modes looks healthy on every other line.
    """
    if not rows:
        return "no model running — run: mlxshard use <name>"
    header = ("NAME", "SIZE", "CONTEXT", "SERVING", "PLAN", "STATUS")
    return table([header, *rows], growth=growth)
