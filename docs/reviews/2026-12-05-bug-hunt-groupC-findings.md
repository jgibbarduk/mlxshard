# Bug hunt — Group C (context-window arithmetic)

Scope: `src/mlxshard/models.py`, `src/mlxshard/omp.py`, `src/mlxshard/cli.py`,
`src/mlxshard/formatting.py`. Read-only. Every file:line quoted from the file at
HEAD `aa4d7c4`. Dynamic checks were run against this machine's real registry,
real `~/.omp/agent/models.yml`, real `sysctl` output and the live pair, in a
temporary copy wherever a write was needed.

Ordered by severity. Schema:
`id, file:line, description, severity, confidence, evidence, repro/verification sketch`.

---

## Crash / data-loss

### C1
`src/mlxshard/omp.py:42-52` (block literal) and `:123-136` (`_replace_provider_block`),
`src/mlxshard/omp.py:40` (write path)
**The omp YAML writer hard-codes 4/8-space indentation but replaces a block at whatever indent the file actually uses, producing a file `yaml` cannot parse and a duplicated provider block.** The written block starts `f"    {PROVIDER}:\n"` / `f"        baseUrl..."`. The replacement loop decides the block's end by *absolute* prefixes (`startswith("        ")`, `startswith("    ")`) and then splices `lines[:start] + [block] + lines[end:]`. On a `models.yml` indented with two spaces per level the splice ends the old block only at the next two-space key, so the old body survives below the new one; the resulting text is invalid YAML and omp fails to load *every* provider in the file, not just `mlx-shard`.
**severity:** crash (silent config corruption). **confidence:** high.
**evidence:** with a 2-space `providers:`/`mlx-shard:` file, `write_omp_entry` returned `True` and wrote:
```
providers:
    mlx-shard:
        ...new block...
    baseUrl: http://127.0.0.1:8420/v1      # leftover old body, now at provider level
    api: openai-completions
    models:
      - contextWindow: 24000
        ...
  ollama:
```
`yaml.safe_load` then raised `ParserError: expected <block end>, but found '<block mapping start>' ... line 18, column 3: ollama:`.
**repro:** copy a 2-space-indented models.yml to a temp dir, point `MLX_OMP_MODELS` at it, call `write_omp_entry(ModelEntry(name="GLM-4.7-Flash-MLX-4bit"), mode="shard")`, then `yaml.safe_load` the file. Real `~/.omp/agent/models.yml` happens to be 4-space, so this is latent today.

### C2
`src/mlxshard/omp.py:49`
**The writer interpolates the registry name into YAML unquoted, so a name containing YAML syntax characters is truncated or turns the file into a parse error.**
`f"              name: {entry.name}{_mode_label(...)}\n"`. Registry names come from directory basenames (`registry.discover`), which nothing restricts to YAML-safe characters.
**severity:** data-loss (config corruption) / crash. **confidence:** high.
**evidence:** writing each name into a temp copy and re-parsing with `yaml.safe_load`:
- `"Foo #bar"` → YAML name `'Foo'` (comment swallowed the rest) → `advertised_window("Foo #bar")` returns 0 and `ps`/`use` disagree about what omp was told.
- `"*Foo"` → `found undefined alias 'Foo'`.
- `"&Foo"` → name parsed as `'(2 Macs, sharded)'`.
- `"[Foo]"` → `while parsing a block mapping`.
**repro:** `omp.write_omp_entry(ModelEntry(name="[Foo]"), mode="shard", context=30000)` then `yaml.safe_load`.

### C3
`src/mlxshard/cli.py:230-235` (`_pull_peer`), contrasted with `models.py:261-263,276`
**The peer pull downloads the whole allowlist glob instead of the files the plan chose, so a peer can receive multiple complete shard sets (or files the local pull deliberately refused) — contradicting the plan the user approved and the "same allowlist as the local pull" claim in the docstring.**
`_pull_peer` builds `patterns = ", ".join(repr(pat) for pat in MLX_ALLOW_PATTERNS)` and passes `allow_patterns=[{patterns}]`; the local path passes `models._patterns(plan)`, which is `list(plan.files) or list(MLX_ALLOW_PATTERNS)` and is the *exact* index-derived file set.
**severity:** data-loss (disk), performance. **confidence:** high.
**evidence:** `models.select_files` exists specifically because "a glob allowlist downloads every one of them, which for that repo is 102 GiB where the model's own index asks for 52"; the peer path still uses that glob. `cli.py:233` embeds `plan.repo`/`plan.revision` but not `plan.files`.
**repro:** `plan_pull` a repo with two shard sets + an index (OBLITERATUS-style), then inspect the inline program at cli.py:230-235: it contains all of `MLX_ALLOW_PATTERNS`, not `plan.files`.

---

## Correctness

### C4
`src/mlxshard/omp.py:40,47`
**An explicit `--context` is written into omp's `contextWindow` with no upper bound against what the running runtime enforces, so for a packed checkpoint omp is told a window the server refuses, and for an mlx-lm checkpoint it can exceed the model's trained window.**
`window = context if context else omp_context_window(entry, mode=mode)` then `contextWindow: {window}`. `omp_context_window` clamps with `min(trained, servable)` for mlx-lm and returns `packed.context_window()` for packed — the explicit branch bypasses both.
**severity:** correctness (client plans turns the server rejects / the model cannot hold). **confidence:** high.
**evidence:** packed Inkling: `packed.context_window() == 32768`, `packed.serve_argv(...)` contains `--context 32768`; after `write_omp_entry(..., context=40000)`, `advertised_window` returns 40000. mlx-lm Qwen3-14B: trained window `40960` (`registry.context_window`), `write_omp_entry(..., context=100000)` → `advertised_window` 100000.
**repro:** as above against a temp `MLX_OMP_MODELS` copy; compare `packed.serve_argv` / `registry.context_window`.

### C5
`src/mlxshard/models.py:658-661` with `src/mlxshard/pair.py:656-666`
**`context_budget` always prices KV at 8-bit (54 KiB/token) because no caller ever passes `bits`, while the server actually runs fp16 (0 bits) for every sharded model and for MLA/rotating-cache models even single-Mac. The advertised window therefore overstates the KV the server can hold.**
`per_token = {4: ..., 8: KV_BYTES_PER_TOKEN}.get(bits or 8, KV_BYTES_PER_TOKEN)`. `grep` of both call sites (`models.py:737`, `omp.py:169`) shows neither passes `bits`. `pair.kv_bits_for` returns `0` (= fp16) when `mode == "shard"` and for `MLA_MODEL_TYPES` (which includes `gpt_oss`, `glm4_moe_lite`, `deepseek*`, `kimi_k25`).
**severity:** correctness (window larger than the cache can hold → OOM during prefill, the exact failure this arithmetic exists to prevent). **confidence:** high.
**evidence:** measured on this machine (working set 19 069 665 280 B):
- `gpt-oss-20b-MXFP4-Q4`, single: `kv_bits_for` → 0 (fp16), budget → 48000, fp16-affordable headroom → 34 674 tokens (`headroom // KV_BYTES_PER_TOKEN_FP16`).
- `GLM-4.7-Flash-MLX-4bit`, shard: kv 0; 8-bit afford 137 398 but fp16 afford 38 643, below the 40 000 ceiling `context_budget` can return.
- single-Mac MLA models generally: budget is a flat 48000 while the fp16 afford is a hard lower number.
The fp16 constant `KV_BYTES_PER_TOKEN_FP16` is defined at `models.py:68` and referenced nowhere in the package.
**repro:** `models._swap_pressure = lambda: 0.0` then compare `models.context_budget(n, mode=...)` with `max(0, local_working_set - resident_weights - ACTIVATION_RESERVE_BYTES) // KV_BYTES_PER_TOKEN_FP16` for a model where `pair.kv_bits_for(...) == 0`.

### C6
`src/mlxshard/models.py:737` and `:413`
**The `context` gate sizes its prompt without the serving mode, so on a sharded pair it proves a 48 000-token prompt while the pair is capped at 40 000 (step 128) or 32 000 (step 256).** `_gate_context` calls `context_budget(name)` with the default `mode=""`; `test_model` passes only `path` at line 413, though it has already resolved `serving_mode` at line 381.
**severity:** correctness (false gate failure / gate verifies a different configuration than the one served). **confidence:** high.
**evidence:** with swap neutralised, `Qwen3-Coder-30B-A3B-Instruct-3bit`: `context_budget(n)` = 48000, `context_budget(n, mode="shard")` = 40000. Same for the other shardable models tested. `models.py:413` is `results["context"] = _gate_context(cluster, path)`.
**repro:** neutralise swap, call `models._gate_context` indirectly via `test_model` logging "target N tokens" and compare to `servable_context(entry, mode="shard")`.

### C7
`src/mlxshard/cli.py:800-811`
**`mlxshard serve` (no name) ignores the recorded default and starts the alphabetically first verified LLM.** The docstring says "Start the pair on whatever `use` last verified"; the code is `next(m for m in models.values() if m.verified and kind == llm, None)`. `save_registry` writes names sorted, so `load_registry` iterates alphabetically — not `defaults.json`, which the supervisor correctly reads (`supervisor._resident_path`).
**severity:** correctness (serves the wrong model, silently). **confidence:** high.
**evidence:** registry order on this machine is `GLM-4.7-Flash-MLX-4bit, Inkling…, Qwen3-14B-4bit, …`; `next(verified llm)` = `GLM-4.7-Flash-MLX-4bit` even when `defaults.json` says another model. `defaults.json` currently `{"llm": "GLM-4.7-Flash-MLX-4bit"}`, which masks it.
**repro:** set `defaults.json`'s `llm` to a non-first verified entry and run `cmd_serve()` with a stubbed `pair.start` capturing `model_path`.

### C8
`src/mlxshard/cli.py:705` vs `:717` (and `omp.py:40,49`)
**`cmd_use` computes `serving_mode` WITHOUT `context_tokens`, then `pair.start` recomputes the mode WITH them; when `--context >= 750` on a model that fits one Mac, the server starts sharded while omp's entry and the window-short warning describe single-Mac.**
`serving_mode = pair._serving_mode(path, mode)` (line 705) has no context; line 717 `pair.start(CLUSTER_DEFAULT, path, mode=mode, context_tokens=context)` recomputes `_serving_mode(model_path, mode, context_tokens=context)` and returns `"shard"`. `_record_and_point_omp(entry, serving_mode, ...)` then writes `_mode_label(path, mode="single")` = `" (this Mac)"` and a single-Mac window.
**severity:** correctness (omp's display name and derived window describe a different serving mode than the one launched). **confidence:** high.
**evidence:** for `Qwen3-14B-4bit` (fits one Mac), `pair._serving_mode(p, "")` = `"single"`, `pair._serving_mode(p, "", context_tokens=40000)` = `"shard"`. `write_omp_entry(..., mode="single")` writes `name: … (this Mac)`.
**repro:** monkeypatch `pair.start` to record `mode`/`context_tokens`, call `cmd_use("Qwen3-14B-4bit", context=40000)` against a temp omp file, compare the recorded start mode to the omp block's mode label.

### C9
`src/mlxshard/cli.py:632,648` and `:1451-1452`
**`mlxshard test --context N` is a silent no-op.** `cmd_test` accepts `context` but never uses it: `results = models_ops.test_model(CLUSTER_DEFAULT, entry, mode=mode)`; `test_model` takes no context parameter (`models.py:326-328`). The command help still documents "Expected prompt tokens; sharding is chosen above MLX_MODE_MIN_CONTEXT."
**severity:** correctness/usability (the flag is documented as controlling sharding and does nothing). **confidence:** high.
**evidence:** grep of `cmd_test` body (cli.py:632-672) finds `context` only in the signature; `models.test_model` signature has `shell` and `mode` only.
**repro:** `cmd_test("Qwen3-14B-4bit", context=40000)` — the gate still runs in the fit-derived mode; no call carries 40000 anywhere.

### C10
`src/mlxshard/omp.py:101-110`
**`advertised_window` pairs a `contextWindow` with `name:` by "last one seen wins" rather than per model entry, so a provider block holding more than one model reports another entry's window (or 0).** The loop keeps a single `window` and a single `names_this`; `contextWindow` from entry 2 overwrites entry 1's before/after the name line. The writer only ever emits one model, so this is latent until the block is hand-edited or a second runtime writes another id.
**severity:** correctness (ps/list/show report a window the client is not using — the same "read past its own entry" class as the historical 131072 bug, one level down). **confidence:** high.
**evidence:** temp file with entries `other(999999)` then `GLM(24000)` then `third(111111)` → `advertised_window("GLM-4.7-Flash-MLX-4bit")` = **111111**. Two entries where GLM is last → 0; three entries where a nameless trailing entry follows → the trailing window is returned.
**repro:** write those three entries into a temp models.yml and call `advertised_window`.

### C11
`src/mlxshard/cli.py:873-885`
**`_server_argv` reports the argv of `pgrep`'s first PID, which is not necessarily the server listening on the port; with a failed/duplicate server present the flags printed by `doctor` and used by `_effective_prefill_step` belong to a process that is not serving.**
`pids = pgrep(...).stdout.split(); ... ps -o args= -p pids[0]`. No liveness or listener check, and no `_is_server_process` filter (unlike `_check_duplicate_servers`, which added exactly that filter for the ssh-wrapper case).
**severity:** correctness (the prefill-step probe can read a failed process's flags; the dangerous direction is reading 128 from a server that is not running while the live one runs 256). **confidence:** medium-high.
**evidence:** live on this machine `pgrep -f SERVER_PATTERN` returned two `mlx_lm.server` PIDs (40538, 41054) plus an ssh holder; `~/mlx-cluster/logs/rank0.log` ends in `OSError: [Errno 48] Address already in use` for one of them. `lsof -iTCP:8421 -sTCP:LISTEN` names only one PID. `_server_argv()` picked whichever PID sorted first.
**repro:** with a stale failed `mlx_lm.server` whose PID is lower than the live one, run `_server_argv()` and compare `--prefill-step-size` to the listening PID's argv (`lsof` + `ps`).

### C12
`src/mlxshard/cli.py:266,268` (list), `:489` (ps), `:618` (show), `:1286` (rm)
**Four reporting/destructive paths use `model_dir(entry.name)` instead of the authoritative `entry.path`, so an entry pulled to an external directory reports 0 B / the 8192 fallback window and `rm` deletes the wrong directory.**
`config.entry_path` is the documented single rule ("Four modules had their own copy of this line"), but these sites bypass it; `cli.cmd_list` even computes `facts` from `model_dir(name)`.
**severity:** correctness / data-loss-adjacent (rm frees nothing and drops the registry row while the real weights remain). **confidence:** medium (latent: every current registry `path` equals `model_dir(name)`).
**evidence:** `_dir_bytes(model_dir(name))` at 266/489/618; `target = model_dir(entry.name)` at 1286; `entry.path` is displayed separately at 617 (`path {entry.path or model_dir(...)}`), proving the two can differ.
**repro:** create a registry entry with `path=/tmp/elsewhere/weights` and nothing under `MODELS/<name>`; `cmd_show` prints the path but `size 0 B`, `_context_cell` falls back to the trained window / 8192, and `cmd_rm` logs "does not exist; removing the registry entry only" while `/tmp/elsewhere/weights` survives.

---

## Usability / performance / low

### C13
`src/mlxshard/cli.py:713-716`, `src/mlxshard/supervisor.py:412-421`
**When a supervisor owns the port, `use --context/--mode` writes the omp entry but hands off to `_hand_to_supervisor`, and the supervisor recomputes both from scratch (`_serving_mode(path, "")`, no context).** The explicit window is advertised but never applied to the process that will serve, and the mode used for the omp label can differ from the mode the supervisor picks on reload.
**severity:** usability (stale-until-restart: the entry records a decision the live process does not share). **confidence:** medium-high (code read; no supervisor restart performed during a read-only hunt).
**evidence:** cli.py 713 writes `context=context`, 716 `_hand_to_supervisor`; supervisor `_resident_mode` line 421 `_serving_mode(path, "")` — no `context_tokens`, and `Supervisor.start` has no context parameter.
**repro:** start a supervisor, `use Qwen3-14B-4bit --context 40000`, then read the supervisor's child argv: it has neither `--context` nor a shard flag if the model fits.

### C14
`src/mlxshard/cli.py:623` vs `:481-484`
**`show` derives the window with no mode while `ps` derives it with the served mode, so for a sharded model with no omp entry the two commands print different windows (20 679 vs 40 000 for GLM).** `cmd_show` calls `servable_context(entry)` (default mode), `_ps_row` calls `servable_context(entry, mode=served_mode or "shard")`.
**severity:** usability (the exact disagreement `servable_context`'s docstring claims was fixed). **confidence:** medium (masked today because the omp entry carries 24 000 and wins for both).
**evidence:** with `advertised_window` forced to 0, `servable_context(GLM_entry)` = 20679, `servable_context(GLM_entry, mode="shard")` = 40000.
**repro:** point `MLX_OMP_MODELS` at a file with no `mlx-shard:` block; `cmd_show` vs `cmd_ps`.

### C15
`src/mlxshard/pair.py:360-363`
**`swap_used_fraction` fails open: any `vm.swapusage` output it cannot match returns 0.0, which the swap policy reads as "safe".** The regex requires a literal `M` suffix (`([\d.]+)M`); macOS reports swap in M today, but a `G`/`K` suffix or a changed spacing on another OS/macOS version makes every consumer (`context_budget` `:686`, `doctor` `:1050`, `pair.start` `:913`) believe pressure is zero. `len(numbers) < 2` also silently returns 0.0.
**severity:** correctness (policy silently disabled; direction is fail-open). **confidence:** medium (failure mode inferred from the regex; current output parses).
**evidence:** current output `total = 7168.00M  used = 6897.00M  free = 271.00M  (encrypted)` parses to 0.9328 — correct. The `M` requirement is the risk.
**repro:** feed the function a `sysctl`-style line with `total = 7.00G used = 6.00G` (monkeypatch `subprocess.run`); result is 0.0.

### C16
`src/mlxshard/omp.py:40`
**`context if context else ...` treats an explicit `0` as "not given" and accepts negatives, writing `contextWindow: 0` / `-5` into the config.** No validation against `[1024, window]`. Also contradicts the task's stated contract that the value stays in `[1024, model window]`.
**severity:** usability. **confidence:** high.
**evidence:** `write_omp_entry(..., context=-5)` returned True and `advertised_window` read back `-5`; `context=1` read back `1`.
**repro:** temp models.yml copy, call with 0 / -5 / 1.

### C17
`src/mlxshard/cli.py:888-891`
**`pgrep_count` is dead code — no caller in `src/` or `tests/`.** Not a bug, but it is a leftover of the "count every process that mentions a server" approach that `_is_server_process` replaced; deleting it removes a trap for the next reader.
**severity:** usability (maintainability). **confidence:** high.
**evidence:** `grep -rn "pgrep_count" src/ tests/` matches only the definition.
**repro:** grep.

---

## DISPROVEN

### D1 — C2 "the swap parser misreads real `sysctl -n vm.swapusage` output; fields shift when the unit suffix is gsubbed"
Disproven for the real output. `sysctl -n vm.swapusage` here prints
`total = 7168.00M  used = 6897.00M  free = 271.00M  (encrypted)`; the function's regex
`(?:total|used)\s*=\s*([\d.]+)M` captured `['7168.00', '6897.00']` and returned
`used/total = 0.9328`. The parser does not gsub the suffix, so the historical field-shift
trap is not present; the failure mode is instead the fail-open one in C15.

### D2 — C2 "the arithmetic divides by zero"
Disproven. Every division is guarded or has a constant denominator:
`pair.py:364` `used / total if total > 0 else 0.0`; `models.py:664` `headroom / per_token`
with `per_token` a non-zero constant (`54*1024`, `30*1024`, `192*1024`);
`models.py:618` `... // per_layer if per_layer else 0`; `models.py:615` `per_layer = total / layers`
guarded by `if layers <= 0: return total` at 607-610. No reachable ZeroDivisionError found.

### D3 — C2 "uses a stale cached value"
Disproven. `pair.local_working_set()` re-probes per call (in-process `mlx` or a fresh
subprocess), measured 0.03 s in the serving venv and 0.05 s in the tool env; there is no
`lru_cache`/module global holding the result. `_swap_pressure()` re-reads `sysctl` on every
call. Three `context_budget` calls for three models took 0.14 s total, i.e. one probe each.
(The one genuinely stale value is the module constant `PREFILL_STEP_SIZE`, but
`_effective_prefill_step` exists to compensate — its remaining weakness is C11, not caching.)

### D4 — C3 "`advertised_window` reads past its own provider block"
Disproven for the current 4-space layout. With the real `models.yml` (mlx-shard followed by
the ollama block at 4-space indent), `advertised_window("GLM-4.7-Flash-MLX-4bit")` = 24000,
and the `indent <= base_indent` break at `omp.py:99` stops at `ollama:`. The residual bug is
within the block (C10) and in the writer's indentation assumption (C1), not the historical
cross-provider read.

### D5 — C1 (as stated: "`use` recomputes over an explicit `--context`")
The narrower claim that `use` recomputes the *window* over `--context` is disproven:
`write_omp_entry` takes the explicit value verbatim (`omp.py:40`), and `servable_context`
returns `advertised_window` first (`cli.py:597-599`), so a recorded window wins. What is
real is the adjacent failure: the *mode* is recomputed inconsistently (C8), the explicit
value is unvalidated against enforcement/trained windows (C4), and the supervisor path
discards it entirely (C13).

### D6 — C4 "a window change is silently discarded by a later step" (general form)
Not reproducible for the non-supervisor `use`/`serve` path: the value reaches
`omp.write_omp_entry` and survives in the file (verified 40000 round-trip). Discarded
cases are specific and recorded above: `test --context` (C9) and the supervisor hand-off
(C13).

### D7 — C5 "`ps` RSS is reported for MLX" (the historical RSS-lies class)
Disproven in these four files: none of them reads `ps` RSS or `memory_pressure`. The only
memory probe is `MLX_WORKING_SET_PROBE` (`mx.device_info()['max_recommended_working_set_size']`),
read fresh in `pair.local_working_set`/`models.local_working_set_of`. The "measures one thing,
reports another" defect in this group is instead C11 (argv of the wrong process) and C5
(prices 8-bit KV while the server runs fp16).
