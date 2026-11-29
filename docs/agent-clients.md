# Using the pair from a coding agent: the window is the client's problem

Date: 2026-11-28. Everything here was measured on this pair unless marked
`[INFERENCE]` or cited. Companion to `AGENTS.md`'s "Agent clients" section,
which carries the short version.

## The failure that started this

`omp` (a Claude-Code-class agent) got `404 generation thread died` on every
request against a healthy, pipelined GLM-4.7-Flash pair. The server was
healthy; the window was too small.

Root cause: omp's first request was **31,565 prompt tokens** and the model served
**20,679**. `mlx_lm.server` kills its generation thread when a prompt exceeds the
window, and then answers 404 to everything until restarted
(`mlx_lm/server.py`: `_run_generate` logs
`mlx_lm.server generation thread died: <e>` and sets `_generation_failed`).

Two independent things were wrong, and both are now fixed.

## 1. The server's window was under-reported

`context_budget` charged the **whole** checkpoint against this Mac's working set.
A pipelined model holds only its stage — measured on the running pair:

| Rank | Resident |
|---|---|
| rank 0 (this Mac) | 4.17 GiB |
| rank 1 (peer) | 4.53 GiB |
| checkpoint | 15.70 GiB |

So GLM was billed 15.70 GiB of a 17.76 GiB working set, leaving 1.06 GiB for KV,
and reported **20,679** tokens. Sized by its actual stage the arithmetic gives
**48,000**, which was never achievable. Measured: prefill completed at **34,030**
tokens (twice, on an idle machine) and killed rank 1 at **40,028**. Under load it
died earlier — at 24,320 with swap at 92% of 14 GiB from an unrelated Xcode build
— so pressure lowers the ceiling without explaining it: the peer is a 16 GiB Mac
holding most of the layers. Treat **~34k** as the measured ceiling, and note that
`context_budget` halves the advertised window past `pair.SWAP_DANGER` only
because that is the factor visible before a load. The guard is not a full model
of the limit.

Only *sharded* models were affected, and those are the models too big for one
Mac. The bug therefore penalised every large model, and made the largest look
like the smallest. Fixed in `models.resident_weights`, which accepts both
mode vocabularies (`shard` from the launcher, `pipeline`/`tensor` from the plan).

## 2. The client's fixed prompt is the real constraint

Measured with `omp -p … "Reply: DONE"`, reading the prompt size the server
reports for the run's largest request:

| omp configuration | First-request prompt |
|---|---|
| default (12 MCP servers) | 29,668 → 31,565 (two runs, the higher one included omp's housekeeping calls) |
| `disabledServers` trims MCP to 4 | **18,105** (3 identical runs) |
| `--no-tools` | **138** |

The same 20,679-token window therefore failed at 31.5k and worked at 18.1k on
*identical weights* — the requirement belongs to the client's config, which
`mlxshard` cannot see. That is why `use` warns rather than refuses.

Confirmed end to end after trimming: `omp -p --model mlx-shard/default_model
"Reply with exactly: GLM_OMP_OK"` → `GLM_OMP_OK`, through the pipelined pair.

## What actually reduces omp's prompt

`omp config list` is authoritative for keys; `omp://settings.md` documents them.

### MCP: `disabledServers`, not `disabled`

A per-server `"disabled": true` is **silently ignored** — omp's MCP schema sets
`additionalProperties: false` and has no such field. The documented key is the
top-level denylist in `~/.omp/agent/mcp.json`:

```json
{
  "$schema": "https://raw.githubusercontent.com/can1357/oh-my-pi/main/packages/coding-agent/src/config/mcp-schema.json",
  "mcpServers": { "...": {} },
  "disabledServers": ["unifi-network", "fastmail", "ticktick", "posthog",
                      "dfs-mcp", "plane", "termix", "home-assistant"]
}
```

Measured: 29,668 → 18,105. Per-server `"instructions": false` drops a server's
guidance block while keeping its tools.

### Flags, measured individually (baseline 18,105)

| Flag | Effect |
|---|---|
| `--no-tools` | → **138** (tool schemas are ~99% of the fixed cost) |
| `--no-context-files` | −609 |
| `--no-extensions` | −289 |
| `--no-lsp` | −81 |
| `--no-rules` | ±0 |
| `--no-skills` | **+494** — reproducible, and it *increases* the prompt |

`--tools` alone is **not** an allowlist; `--no-tools` is what restricts the
session to the names in `--tools`. `--no-skills` increasing the prompt is
counterintuitive and unexplained by the docs; treat the measurement as the fact.

### Why tool schemas dominate

Anthropic report 58 tools from 5 MCP servers at **~55k tokens** (worst case
134k), of which **81% is machine-generated JSON Schema**, not prose. So
"shorten the descriptions" recovers ~16% at best. Their tool-search tool cuts
>85% *and* raises accuracy (49% → 74% on MCP evals). omp already implements the
same idea: `tools.commands` (default true) mounts non-essential tools as bash
subcommands with a one-line catalogue entry, fetching schemas on demand.

Sources: [Anthropic, advanced tool use](https://www.anthropic.com/engineering/advanced-tool-use),
[LeanZero MCP cost measurement](https://leanzero.net/blog/mcp-tool-definitions-context-cost).

## The bigger lever: harness choice

The 31.5k is not an omp quirk — it is the whole Claude-Code-class family
(third-party benchmark series, not measured here):

| Harness | First-call tokens | Custom endpoint | Can drop tools |
|---|---|---|---|
| mini-SWE-agent | 1,171 | yes | one tool by design |
| aider | ~1,400 (591 with `--map-tokens 0`) | yes | no tool schemas at all |
| Cline | 5,382 | yes | compact mode removed |
| goose | 9,617 | yes | no clean group disable |
| OpenCode | 13,437 | yes | per-tool `false` |
| Codex CLI | 14,768 | yes | partly |
| Crush | 16,263 | yes | `options.disabled_tools` |
| **omp** | **31,565** | yes | `--no-tools` → 138 |

Sources: [TestDino 11-agent token benchmark](https://dev.to/gautam_dodiya_7b7fb66602/i-sent-one-word-to-11-coding-agents-here-is-how-many-tokens-each-one-sent-before-reading-it-7fi),
[Systima harness overhead](https://systima.ai/blog/claude-code-vs-opencode-token-overhead),
[harness cost comparison](https://projedefteri.com/en/blog/coding-agent-harness-cost-comparison/).

## Model choice: weights bind before KV does

On 24 GiB with ~19 GB usable, weights bind before KV/token does. A model with few
KV heads still leaves far more room for the window. Figures computed
from public `config.json` files `[INFERENCE]`; none measured on this box.

| Model | 4-bit | KV/token | Window on 24 GiB | Note |
|---|---|---|---|---|
| gpt-oss-20b | 11.2 GB | 24 KiB | 131k (native cap) | sliding + full-attn mix; ~77 tok/s published |
| Nemotron-3-Nano-30B-A3B | 17.8 GB | 6 KiB | 262k cap | Mamba2 hybrid; ~95 tok/s published |
| GLM-4.7-Flash | 16.9 GB | 54 KiB | 43k f16 / 82k q8 | MLA, KV is compressed |
| Qwen3-Coder-30B-A3B | 17.2 GB | 96 KiB | 20.5k | the class this pair has been using |

gpt-oss-20b is the standout: 24 KiB/token is 4× better than Qwen3-Coder and it
fits with ~8 GB to spare.

Sources: [gpt-oss-20b config](https://huggingface.co/openai/gpt-oss-20b/raw/main/config.json),
[Nemotron-3-Nano config](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/raw/main/config.json),
[GLM-4.7-Flash config](https://huggingface.co/zai-org/GLM-4.7-Flash/raw/main/config.json),
[Qwen3-Coder config](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/raw/main/config.json).

## Techniques that do NOT help here

- **Prompt caching** reduces latency. A cached prefix still occupies context, so
  it is irrelevant to a cold start.
- **Sliding-window / `--context-shift` / RoPE scaling** help *generation*
  length; they do not let a 31.5k prompt into a 20k window.
- **Compaction / summarisation** operate on history — there is no history on
  turn one, which is exactly the failing case.

## Measurement notes (so the next person does not repeat the mistakes)

Three harness bugs produced wrong numbers before the table above was trustworthy:

1. Taking the **max** prompt across a run measured a follow-up tool turn, not the
   first request — `--no-skills` looked like a 494-token *increase* for the wrong
   reason (it is an increase, but the max hid what was being compared).
2. Taking the **first** progress line picked up omp's own housekeeping calls
   (title generation, 9 tokens) — `--no-tools` appeared to send 9 tokens.
3. `--config <(process substitution)` **silently did nothing**; overlays only
   applied from a real file, so three "no effect" results were bogus.

The reliable method: read the server's own `Prompt processing progress: n/total`
line for the run, sum the distinct totals, and report the largest.

## gpt-oss-20b: fast, and not an agent (yet)

Measured on this pair after `mlxshard pull mlx-community/gpt-oss-20b-MXFP4-Q4`
(11.2 GB, fits one Mac):

| Gate | Result |
|---|---|
| load | pass (8 s once the KV bug below was fixed) |
| generate | pass |
| context | pass to 34,030 measured; 40,028 kills the peer |
| memory | pass |
| **tools** | **fail** |
| decode | **50.6 tok/s on one Mac** (against ~30 for GLM pipelined) |

Two separate things were found, one fixed and one not:

1. **Fixed: KV quantisation crashes gpt-oss.** Its sliding-window attention gets
   a `RotatingKVCache`, and mlx-lm does not implement quantisation for it —
   `NotImplementedError: RotatingKVCache Quantization NYI`, raised *after* the
   weights load (332 s in the failing run). `pair.MLA_MODEL_TYPES` is the
   exclusion list; `gpt_oss` is now on it, and the load went to 8 s.
2. **Not fixed: mlx-lm cannot parse its tool calls.** gpt-oss emits OpenAI's
   harmony format as raw text:

   ```
   <|channel|>commentary to=functions.get_time <|constrain|>json<|message|>{"city":"Paris"}
   ```

   `mlx_lm.tool_parsers` in 0.32.2 ships 16 parsers and none is harmony, and
   `_infer_tool_parser` has no harmony branch, so `tool_parser` stays `None` and
   the call arrives as `content` with `finish_reason: "stop"`. The model's call
   is *correct*; the runtime just never turns it into `tool_calls`.

   The `tools` gate therefore fails for a runtime reason, and `_gate_tools` now
   says so (`UNPARSEABLE_TOOL_FORMATS`). Until mlx-lm grows a harmony parser,
   **gpt-oss is a chat model here, not an agent**, despite decoding at 50.6 tok/s.

## Peer control: ssh, not a service

Rank 1 is controlled over the existing ssh transport. A REST or gRPC service on
the peer was considered and rejected: it would need a daemon, a port, auth, a
plist and a version handshake to answer four questions (running, pid, model,
kill), and the peer is headless **without this package installed** — `uv tool
install` is per-machine.

| Verb | What it does |
|---|---|
| `pair.peer_state()` | one ssh round trip: running, pid, model |
| `pair.peer_kill()` | kill, then *verify* it is gone (`pkill` exit 0 is "matched", not "dead") |
| `pair.peer_start(model_path=…)` | detached launch, then verify it is still alive |

Measured, and it shapes the design: **a detached rank 1 does not rejoin a
ring.** After killing rank 1 on a healthy pair, `nohup`-launching it again left
the pair at "rank 1 is down" indefinitely; a full stop/start reformed it in 13 s.
The peer's NECP policy denies the connect from a process with no controlling
session (`Shell.remote_detached`). So the repair that works is a **restart**, and
that is what `Supervisor._repair_if_collapsed` does — on the idle tick, only for
a sharded pair, only when rank 0 is alive, and never while a request is in
flight.

The supervisor also now launches BOTH ranks itself (it previously spawned rank 0
only, so an autostarted sharded model could never form a ring at all).

## Why the advertised window collapsed to 24,000

Measured 2026-11-29 against a pair that reported `2 ranks up`. Two independent
faults, both now fixed, and together they cost 40% of the window:

**A restart orphaned the previous rank 0.** Killing the previous supervisor left
its `mlx_lm.server` child running with `ppid=1` while the new supervisor started
its own. Both ranks held a ring to the peer, so the Mac ran two full servers:
9.7 GiB + 8.8 GiB on 24 GiB, and swap climbed to 92%. `find_leaks` could not see
it — it returned early whenever `supervisor_running()` was true, and the
supervised server made the pair look healthy. It now compares parentage: a
server whose parent is not the supervisor is a leak, however healthy the pair is.

**`supervisor_running()` matched the wrong command line.** It grepped for
`mlxshard.supervisor`, the spelling the LaunchAgent uses, but a supervisor
started by hand is `python -m mlxshard.cli supervisor`. A supervisor that had
been up for nine minutes reported False. Both spellings are now
`SUPERVISOR_PATTERN`.

**`_local_server_pids` counted ssh.** `pgrep -f` matched the peer launcher's own
`ssh … export PATH=… mlx_lm.server` command line, reporting two ssh clients as
model servers. Only python processes count.

The visible symptom was `context_budget` returning exactly `CONTEXT_TARGET_TOKENS
// 2` = 24,000, because swap crossed `SWAP_DANGER` at 0.80. Reclaiming the orphan
put swap at 0.774 and the same arithmetic returned 40,000 — the cap was never a
model or Metal limit. `MLXS-23` tracks a page that would have shown this directly.

## Open items

- Whether `--no-skills` increasing the prompt is intended or a bug — undocumented;
  worth reporting upstream.
- `gpt-oss-20b` and `Nemotron-3-Nano` have not been pulled or gated on this pair.
  The window figures are computed from their configs, not measured.
- A lean omp profile (`.omp/config.yml` per project, `personality: none`,
  `skills.enabled: false`) against GLM's window is untested. The advertised window
  is now derived, not fixed: 40,000 at prefill step 128 and 32,000 at 256, halved
  again past `pair.SWAP_DANGER`, so the profile has to be measured at several
  points. All of those figures are inside the measured ceiling; the 48,000 this
  used to promise was above it and is gone.
