# Coding-task smoke test

Proves the served model can do agent work with tools, not just chat: it must
read a file, run the test suite, rewrite the broken module, and re-run until
green.

Measured on Qwen3-Coder-30B-A3B-Instruct-3bit (one Mac, 24 GiB): 6 tests green
after 3 tool turns, ~13s wall.

```sh
shardly serve                  # or: shardly use <name>
uv run python tests/smoke/coding_task/agent.py
```

`agent.py` copies `broken_stats.py` over `stats.py` in a temp dir first, so it is
repeatable and never touches this directory.
