"""Point editors at the running model.

Only Zed is wired: it is the editor installed here, and it speaks the OpenAI
protocol directly. Xcode has no such facility, so nothing is written for it rather
than inventing a config it does not read.

Zed's `language_models.openai_compatible` takes a provider map, and the model id
must be `default_model` — the same rule as omp. Any other id makes
`mlx_lm.server` treat the string as a filesystem path and reload, destroying the
resident weights.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .config import API_PORT, DEFAULT_MODEL_ID

ZED_SETTINGS = Path.home() / ".config" / "zed" / "settings.json"


def zed_block() -> dict:
    """The `language_models` fragment Zed needs for this server."""
    return {
        "openai_compatible": {
            "mlx": {
                "api_url": f"http://127.0.0.1:{API_PORT}/v1",
                "available_models": [
                    {
                        "name": DEFAULT_MODEL_ID,
                        "display_name": "Qwen3-Coder 30B (local)",
                        "max_tokens": 32768,
                    }
                ],
            }
        }
    }


def merge_zed(settings: dict) -> dict:
    """Add or replace the `mlx` provider, leaving every other setting alone.

    Zed's settings.json is JSON with comments in the default file, so callers must
    have parsed it already; this function only returns the merged structure.
    """
    models = settings.setdefault("language_models", {})
    compatible = models.setdefault("openai_compatible", {})
    compatible["mlx"] = zed_block()["openai_compatible"]["mlx"]
    return settings


def strip_jsonc(text: str) -> str:
    """Remove `//` and `/* */` comments and trailing commas from JSON-with-comments.

    Zed ships its default settings.json full of `//` documentation and trailing
    commas, so a strict `json.loads` rejects a file Zed itself wrote. Rewriting it
    with comments stripped is a real trade: the comments are lost. They are only
    documentation of defaults, and Zed shows those via `zed: open default
    settings`, so the cost is small and the alternative is not configuring Zed at
    all.

    The scan is a single pass with two states: inside a string, where `//` is
    data, and outside it, where a comment starts. Splitting those states into
    helpers keeps this loop at one level of nesting.
    """
    out: list[str] = []
    index, length = 0, len(text)
    while index < length:
        char = text[index]
        if char == '"':
            # Copy the whole literal including both quotes, so that a comment
            # marker inside it is never mistaken for one.
            end = _string_end(text, index)
            out.append(text[index:end])
            index = end
            continue
        end = _comment_end(text, index)
        if end is not None:
            index = end
            continue
        out.append(char)
        index += 1
    # Trailing commas before a closing brace or bracket are not valid JSON.
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def _string_end(text: str, start: int) -> int:
    """Index just past the string literal opening at `start`.

    A backslash escapes the next character, so an escaped quote does not close
    the literal. An unterminated literal runs to the end of the text.
    """
    index = start + 1
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == '"':
            return index + 1
        index += 1
    return len(text)


def _comment_end(text: str, start: int) -> int | None:
    """Index just past a comment beginning at `start`, or None if there is none.

    A line comment ends at the newline (which is kept, so line structure and
    error positions survive). A block comment ends after `*/`. Either runs to
    the end of the text when unterminated.
    """
    if text.startswith("//", start):
        newline = text.find("\n", start)
        return len(text) if newline == -1 else newline
    if text.startswith("/*", start):
        end = text.find("*/", start + 2)
        return len(text) if end == -1 else end + 2
    return None


def write_zed(path: Path = ZED_SETTINGS) -> bool:
    """Rewrite Zed's settings with the provider added. False if unparseable."""
    try:
        raw = path.read_text()
    except OSError:
        return False
    try:
        settings = json.loads(raw)
    except ValueError:
        try:
            settings = json.loads(strip_jsonc(raw))
        except ValueError:
            return False
    path.write_text(json.dumps(merge_zed(settings), indent=2) + "\n")
    return True
