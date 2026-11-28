"""Generate a realistic multi-module Python project, deterministically.

The corpus exists to test retrieval across distance: it must be large enough that
a bug placed in the middle is far from the question and from the failing tests, so
answering requires attending back over tens of thousands of tokens rather than
completing a local pattern.

Seeded, so the same "project" is produced every run and a failure is reproducible.
"""

from __future__ import annotations

import random
from pathlib import Path

#: Where the corpus is written when the harness does not choose.
DEFAULT_ROOT = Path("/tmp/mlx-longctx/proj")

MODULES = {
    "geo": ["point", "vector", "bbox", "polygon", "transform"],
    "store": ["record", "table", "index", "query", "cursor"],
    "net": ["request", "response", "header", "route", "session"],
    "text": ["token", "lexer", "parser", "pattern", "render"],
    "time": ["instant", "span", "schedule", "clock", "zone"],
}

#: Dataclasses and function triplets per module. Tuned so the whole corpus lands
#: around 32k tokens: far past a trivial prompt, inside what this pair can prefill.
DATACLASSES = 9
FUNCTIONS = 6


def module_source(pkg: str, name: str) -> str:
    """One module of plausible, boring, self-similar code."""
    rnd = random.Random(f"{pkg}.{name}")
    lines = [
        f'"""{pkg}.{name}: {name} primitives."""',
        "",
        "from dataclasses import dataclass, field",
        "",
        "",
    ]
    for index in range(DATACLASSES):
        lines += [
            "@dataclass",
            f"class {name.title()}{index}:",
            f'    """A {name} value used by the {pkg} package."""',
            f"    ident: int = {rnd.randint(1, 999)}",
            f"    weight: float = {rnd.uniform(0.1, 9.9):.3f}",
            "    tags: list[str] = field(default_factory=list)",
            "",
            "    def scaled(self, factor: float) -> float:",
            '        """Scale the weight, keeping a floor so callers never see zero."""',
            "        return max(self.weight * factor, 0.0) if factor > 0 else 0.0",
            "",
            "    def describe(self) -> str:",
            '        return f"{self.ident}:{self.weight:.2f}"',
            "",
        ]
    for index in range(FUNCTIONS):
        lines += [
            f"def {name}_helper_{index}(values: list[{name.title()}0]) -> float:",
            f'    """Aggregate a series of {name} values."""',
            "    total = 0.0",
            "    for value in values:",
            "        total += value.weight",
            "    return total / len(values) if values else 0.0",
            "",
            "",
            f"def {name}_filter_{index}(values: list[{name.title()}0], floor: float)"
            f" -> list[{name.title()}0]:",
            '    """Keep values at or above a floor."""',
            "    return [v for v in values if v.weight >= floor]",
            "",
            "",
            f"def {name}_merge_{index}(a: {name.title()}0, b: {name.title()}0)"
            f" -> {name.title()}0:",
            '    """Merge two values, preferring the heavier."""',
            "    return a if a.weight >= b.weight else b",
            "",
            "",
        ]
    return "\n".join(lines)


def build(root: Path = DEFAULT_ROOT) -> tuple[Path, int]:
    """Write the corpus. Returns (root, module count)."""
    root.mkdir(parents=True, exist_ok=True)
    count = 0
    for pkg, names in MODULES.items():
        directory = root / "pkg" / pkg
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "__init__.py").write_text("")
        for name in names:
            (directory / f"{name}.py").write_text(module_source(pkg, name))
            count += 1
    (root / "pkg" / "__init__.py").write_text("")
    return root, count


if __name__ == "__main__":
    path, modules = build()
    words = sum(len(p.read_text().split()) for p in path.rglob("*.py"))
    print(f"{modules} modules at {path}, ~{words * 1.35 / 1000:.1f}k tokens")
