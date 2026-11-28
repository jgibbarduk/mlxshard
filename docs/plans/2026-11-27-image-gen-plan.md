# Image generation as a full peer — plan

Date: 2026-11-27. Branch `image-gen`. Research:
`docs/research/2026-11-27-image-generation-research.md`.

## Owner decisions locked this session

| question | answer |
|---|---|
| Shape | **Full peer**: in `list`, gets `pull`/`test`/`use`; auto-stops the LLM |
| Weights | `mflux-community/qwen-image-2-1-turbo-mflux-q4` (9.28 GB, 4-bit encoder) |
| `list` presentation | **Separate table below text models**, columns `NAME SIZE RUNTIME RESOLUTIONS VERIFIED MODIFIED` |
| `test` gates | **Two resolutions**: 512² then 1024² |
| Output directory | **`~/Pictures/mlxshard/`**, printed on completion |
| Final scope | mflux (Qwen-Image, FHDR) + **Libra-TTS** + **LTX-2.5 video** — 3 runtimes, 3 tables |
| Oversized models | **Refuse at pull** before downloading (Nemotron needs 29.5 GB / 36 GB Mac) |

## Measured facts the plan depends on

- 512² = 26.5 s, 1024² = 105.2 s, **peak 5.52 GiB for both**. No memory gate needed.
- **Two resolutions in ONE process peaks at 18.69 GiB**, not 5.52 — the resident
  transformer survives. So it is *one generation per subprocess*, absolutely.
- `--low-ram` needs an `argparse.Namespace` with `low_ram`,
  `stepwise_image_output_dir`, `battery_percentage_stop_limit` (`output` is only
  read by the canny/depth savers, which are off).
- **`QwenImage21(model_path=…)` without `model_config` loads the TURBO weights on
  the BASE schedule** — `is_turbo=False`, `sigma_shift=True`, 40 steps. It does
  not crash; it silently produces the wrong picture. The config must be resolved
  explicitly and asserted.
- `GeneratedImage.save()` appends `_1` instead of overwriting unless
  `overwrite=True`.
- tqdm writes to stderr; stdout carries only the payload.
- `pull`'s allowlist matches **0.01 GB of 9.28** for this pack (measured).
- mflux cannot shard; image gen is single-machine.

## Review findings folded in (9 blockers, 5 measured)

| # | blocker | fix |
|---|---|---|
| 1 | turbo weights on base schedule | resolve `ModelConfig.qwen_image_21_turbo()` explicitly; `assert is_turbo(cfg)` |
| 2 | `parse_result(stdout)` reports success on failure | take `(returncode, stdout)`; gate on rc; require a `MLXSHARD_RESULT ` sentinel line |
| 3 | `weights_bytes` reads 0 (nested safetensors) | `rglob("*.safetensors")` |
| 4 | pull allowlist misses the pack | add `*.safetensors`; add `*.sh`, `*.onnx` for the other runtimes |
| 5 | image gate names discarded by `record_gates` | `GATES_BY_KIND` + `gates_for(kind)`; registry/show/test read the entry's kind |
| 6 | two resolutions in one process → 18.69 GiB | `_test_image` spawns twice |
| 7 | `use <image>` has nothing to serve | route by kind **before** `pair.start`; image/video `use` sets the default and exits |
| 8 | `kind` never persists | add to `to_json`/`from_json` |
| 9 | PIL is not in the tool env | verify in the child; parent checks the PNG signature + size |

## Architecture: a third runtime, same shape as `packed`

`packed.py` is the precedent — a non-`mlx_lm` runtime behind the same command
surface, selected by a predicate rather than caller-side branching. Image gen
follows it exactly.

### New module: `src/mlxshard/image.py`

Pure where possible; the subprocess seam is thin.

```python
IMAGE_PREFIX = "qwen-image"          # registry kind discriminator

def is_image(model_path) -> bool      # config says so, or name/repo matches
def weights_bytes(model_path) -> int  # sum *.safetensors (unlike packed: real safetensors)
def generate_argv(python, model_path, *, prompt, out, width, height, steps, seed) -> list[str]
def parse_result(stdout) -> dict      # {"path", "width", "height", "seconds"}
```

`generate_argv` builds a `python -c` invocation that imports mflux, builds the
Namespace, registers callbacks, generates, saves with `overwrite=True`, and
prints one JSON line. Keeping it as a subprocess (not an in-process import)
matches `packed` and avoids mflux's CLI reading `sys.argv`.

### `pair.py` — no change

Image models never reach `pair.start()` because `serve`/`use` route by kind
first. That is deliberate: `pair` owns the two-rank ring and an image model has
no rank 1.

### `models.py` — a second, smaller gate set

`test_model()` currently runs five LLM gates. Image models get
`_test_image(path)`: generate 512², verify the PNG opens and is non-empty, then
generate 1024² and record both timings. Three gates, not five — and the gate
names are the resolutions, so a `show` records *which* sizes were proven.

### `registry.py` — a `kind` discriminator

`ModelEntry` gains `kind: str = "llm"`. This is a real schema change, so the
loader defaults it for existing entries (a missing `kind` is an LLM — there was
nothing else). No migration script: the default IS the migration.

### `cli.py` — a new command

```
mlxshard image "a red ceramic cup" [-o PATH] [--size 1024x1024]
                [--steps 8] [--seed N] [--model NAME] [--json]
```

Defaults: output `~/Pictures/mlxshard/<slug>-<seed>.png`, size 1024×1024,
steps 8, random seed. Refuses (does not auto-stop) if an LLM is serving —
`image` is one-shot, and silently killing a resident model mid-session is the
"switch under the user" failure the auto-stop decision was meant to avoid for
`use`. `use`/`test` on an *image* model are the ones that stop the LLM.

### `list` — dashes for LLM-only columns

`KIND` shows `image`; `ARCH`, `LAYERS` show `-`. `VERIFIED`/`MODIFIED` work
unchanged because the gate results are recorded the same way.

## Negative scope

- **Not** adding an OpenAI `/v1/images/generations` endpoint. Research §6: no
  coding agent consumes it, and the file-output CLI is what comparable tools do.
  It can be layered on later without changing this design.
- **Not** changing `pair.py`, the ring, or anything about sharded LLM serving.
- **Not** adding `mflux` to the tool env (`uv tool install`). It belongs in the
  serving runtime, like `mlx-lm`, for the same isolation reason.
- **Not** touching the five LLM gates or their names.

## Groups

**G1 — `image.py` + subprocess seam + tests.**
`is_image`, `weights_bytes`, `generate_argv`, `parse_result`; unit tests for
argv construction and result parsing (both pure). Integration test: build argv,
run it against the real model at 512², assert a valid PNG comes back. That is
the one gate that needs the hardware, so it is the integration level.

**G2 — registry `kind`, `models._test_image`, `list` columns.**
Unit tests for the default-`kind` migration. Integration: `test` an image model
end to end, assert both resolutions recorded.

**G3 — `use`/`test` auto-stop, `image` command, help text.**
Unit tests for output-path slugging and the refuse-when-serving branch.
Integration: `image` produces a PNG at the default path.

## Risks

| risk | mitigation |
|---|---|
| 105 s feels broken with no output | stream mflux's step progress to **stderr**, keep stdout for the path/JSON |
| mflux's `Namespace` API changes | pinned `mflux==0.24.0`; the probe asserts the four attributes exist before use |
| Text encoder released → second prompt fails | one subprocess per prompt, by construction |
| `save()` appending `_1` | pass `overwrite=True` and report the resolved path |
| 9.28 GB download | `pull` already streams with progress; the repo is ungated |

## Verification

1. `uv run --with pytest pytest tests/unit` — target: existing 199 + new, all green.
2. `mlxshard image "a red ceramic cup" --size 512x512` → PNG exists, opens, correct dimensions.
3. `mlxshard test <image-model>` → both resolutions recorded in `show`.
4. `mlxshard list` → image row with dashes.
5. `mlxshard use <image-model>` while GLM serves → warns, stops, swaps.
6. Restore GLM afterwards; health 200.
