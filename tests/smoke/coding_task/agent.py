"""A real tool-use loop: the model must read, edit and verify on its own."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from mlxshard import api
from mlxshard.config import CLUSTER_DEFAULT

ROOT = Path(os.environ.get("CODING_TASK_DIR", "/tmp/mlx-coding-task"))
# The interpreter running this harness. It used to hardcode an absolute path to
# a py3.10 venv inside the checkout, so the harness only worked on one machine;
# pytest needs nothing but a working Python, so this one is the honest answer.
VENV = sys.executable

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file in the project.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Overwrite a file with new content.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the project's pytest suite and return the output.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def call(name: str, args: dict) -> str:
    if name == "read_file":
        return (ROOT / args["path"]).read_text()
    if name == "write_file":
        (ROOT / args["path"]).write_text(args["content"])
        return f"wrote {args['path']}"
    if name == "run_tests":
        out = subprocess.run(
            [VENV, "-m", "pytest", "test_stats.py", "-q"], cwd=ROOT, capture_output=True, text=True
        )
        return (out.stdout + out.stderr)[-4000:]
    return f"unknown tool {name}"


def prepare() -> None:
    """Copy the broken module in, so the task is repeatable and read-only here."""
    here = Path(__file__).resolve().parent
    ROOT.mkdir(parents=True, exist_ok=True)
    shutil.copy(here / "broken_stats.py", ROOT / "stats.py")
    shutil.copy(here / "test_stats.py", ROOT / "test_stats.py")


def main() -> int:
    prepare()
    messages = [
        {
            "role": "user",
            "content": (
                "The pytest suite in this project has failures. Investigate with "
                "run_tests, read stats.py, then write a corrected stats.py.\n"
                "Known required behaviour:\n"
                "- mean([]) must raise ValueError\n"
                "- variance is the SAMPLE variance: divide by (n - 1), not n\n"
                "- median of an even-length list is the average of the two middle values\n"
                "Do not modify test_stats.py. Run run_tests after writing, confirm all "
                "tests pass, then reply DONE."
            ),
        }
    ]

    for turn in range(1, 9):
        reply = api.chat(
            CLUSTER_DEFAULT, messages=messages, tools=TOOLS, max_tokens=2048, timeout=600
        )
        if not reply.ok:
            print(f"[turn {turn}] request failed: {reply.error}")
            return 1
        messages.append(
            {"role": "assistant", "content": reply.text or "", "tool_calls": reply.tool_calls or []}
        )
        if not reply.tool_calls:
            print(f"[turn {turn}] FINAL: {reply.text.strip()[:300]}")
            break
        for call_spec in reply.tool_calls:
            fn = call_spec["function"]
            name = fn["name"]
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            result = call(name, args)
            print(
                f"[turn {turn}] {name}({', '.join(args)[:40]}) -> {result.splitlines()[0][:70] if result.strip() else '(empty)'}"
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_spec.get("id", ""),
                    "name": name,
                    "content": result,
                }
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
