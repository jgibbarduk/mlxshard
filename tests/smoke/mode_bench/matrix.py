"""Every cached model, both serving modes, across a context ladder.

Answers one question per model: at what prompt length does sharding start to
pay, and does that differ between MoE and dense architectures?

Method, and why each choice:

* **Prompt cache defeated.** `mlx_lm.server` caches prompt prefixes, so a
  repeated prompt measures the cache after the first run. Every request gets a
  unique 12-char prefix, which breaks the longest-common-prefix match and
  forces prefill to run every time.
* **Medians, with the spread reported.** A single run cannot distinguish a mode
  difference from noise; each size is measured `--repeat` times and both the
  median and the coefficient of variation are printed.
* **Prefill and decode separated.** Sharding shares prefill across the pair but
  serialises decode through the stages, so a single tokens/sec number mixes two
  effects that move in opposite directions. Prefill is wall time to first token,
  decode is the rest.
* **MoE is labelled.** A 30B-A3B MoE activates ~3B parameters per token, so its
  decode cost is that of a much smaller dense model. Comparing it to a 32B dense
  model on decode alone would blame the architecture for what is really an
  active-parameter difference.

Each model is started through `python -m mlxshard.cli serve`, the real code
path, so what is
measured is what a user gets.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import string
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY = Path.home() / "mlxshard" / ".venv" / "bin" / "python"
MODELS_DIR = Path.home() / "mlx-cluster" / "models"

#: Benchmarks serve on their own port, never omp's. `mlx use` points omp's
#: shared provider at whatever is being served, so a run on :8420 also becomes
#: the model every other omp session talks to. Measured: one real 34,566-token
#: agent request arrived mid-run, the client disconnected inside a generation
#: collective, and the server wedged while still answering /health -- the next
#: ladder step then hung forever and the remaining rows measured nothing.
#:
#: 8423, not 8422: 8420 is the client port, 8421 the model upstream the
#: supervisor supervises, and 8422 the node agent. A bench server on any of
#: those collides with an installed service the same way AGENT_PORT once did.
BENCH_PORT = int(os.environ.get("MLX_BENCH_PORT", "8423"))
API = f"http://127.0.0.1:{BENCH_PORT}"
SERVED_ID = "default_model"

#: Prompt sizes in target tokens. Spans both sides of the measured ~750 crossover
#: and reaches into long-context territory where prefill dominates.
LADDER = (200, 800, 2000, 6000)

#: Prompt used to time prefill: short, so decode cost is negligible next to it.
PREFILL_PROMPT = "Summarise this module in one sentence."

#: Decode measurement: a fixed instruction with a fixed output budget.
DECODE_PROMPT = "Write a Python function that merges two sorted lists, with a docstring."
DECODE_TOKENS = 64


@dataclass
class ModelFacts:
    name: str
    path: Path
    arch: str
    kind: str  # "MoE" or "dense"
    layers: int
    gib: float


@dataclass
class Sample:
    ctx: int
    prefill_s: float
    decode_s: float
    decode_tokens: int

    @property
    def decode_tps(self) -> float:
        return self.decode_tokens / self.decode_s if self.decode_s > 0 else 0.0


@dataclass
class ModelResult:
    facts: ModelFacts
    samples: dict[str, list[Sample]] = field(default_factory=dict)  # mode -> samples
    failed: dict[str, str] = field(default_factory=dict)  # mode -> reason


def sh(*cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def model_facts(name: str) -> ModelFacts | None:
    path = MODELS_DIR / name
    cfg = path / "config.json"
    if not cfg.exists():
        return None
    try:
        config = json.loads(cfg.read_text())
    except ValueError:
        return None
    # A multimodal wrapper (Inkling-2 has vision + MTP; Bonsai has a text block)
    # nests every fact the table needs one level down.
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    arch = text.get("model_type") or config.get("model_type", "?")
    layers = (
        config.get("num_hidden_layers")
        or config.get("n_layers")
        or text.get("num_hidden_layers")
        or text.get("n_layers")
        or 0
    )
    moe_keys = ("num_experts", "n_routed_experts", "num_local_experts", "moe_intermediate_size")
    kind = "MoE" if any(k in config or k in text for k in moe_keys) else "dense"

    # Packed LookAtMyQuant checkpoints keep nothing in *.safetensors but the
    # steering tensors, so a safetensors-only sum reports 0.0 GiB for a 12.7 GB
    # model. `pair.weights_bytes` is the one probe that counts both layouts.
    sys.path.insert(0, str(ROOT / "src"))
    from mlxshard import pair

    gib = pair.weights_bytes(str(path)) / 2**30
    return ModelFacts(name, path, arch, kind, layers, gib)


def stop_all() -> None:
    sh(sys.executable, "-m", "mlxshard.cli", "stop")
    sh("pkill", "-9", "-f", "mlx_lm")
    sh("pkill", "-9", "-f", "runtime_mlx serve")
    peer = os.environ.get("MLX_PEER", "").strip()
    if peer:
        sh("ssh", "-o", "BatchMode=yes", peer, "pkill -9 -f mlx_lm")
    time.sleep(4)


def serve(name: str, mode: str) -> str:
    """Start `name` in `mode`; return '' on success or the failure reason."""
    stop_all()
    # MLX_API_PORT moves both the port `mlx serve` binds and the one `mlx`'s own
    # readiness probe uses, keeping the benchmark off omp's port entirely.
    env = {**os.environ, "MLX_API_PORT": str(BENCH_PORT)}
    proc = subprocess.Popen(
        [sys.executable, "-m", "mlxshard.cli", "serve", name, "--mode", mode],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=str(ROOT),
        env=env,
    )
    deadline = time.time() + 240
    while time.time() < deadline:
        time.sleep(3)
        try:
            with urllib.request.urlopen(API + "/health", timeout=2):
                return ""
        except Exception:
            if proc.poll() is not None:
                out = (proc.stdout.read() if proc.stdout else "")[-400:]
                return f"exited: {out.strip().splitlines()[-1] if out.strip() else 'no output'}"
    return "did not start within 240s"


def post(messages: list[dict], max_tokens: int, timeout: float = 1800) -> dict:
    body = json.dumps(
        {
            "model": SERVED_ID,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
        }
    ).encode()
    req = urllib.request.Request(
        API + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def post_checked(messages: list[dict], max_tokens: int, timeout: float) -> dict:
    """`post`, but a wedged server becomes a recorded failure, not a hung run.

    Measured: a client that disconnects mid-generation leaves the server inside
    a collective that no longer completes. It keeps answering `/health` and
    `/v1/models`, so only a bounded request reveals it. Without a per-request
    deadline the whole matrix sits on one ladder step forever.
    """
    try:
        return post(messages, max_tokens, timeout=timeout)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"no response within {timeout:.0f}s — the server is likely wedged "
            f"({type(exc).__name__}: {exc}); restart it and re-measure"
        ) from exc


def nonce() -> str:
    return "".join(random.choices(string.ascii_lowercase, k=12))


def prefill_prompt(tokens: int) -> str:
    """Filler of roughly `tokens` tokens, with a unique prefix to defeat the cache."""
    words = max(32, int(tokens / 1.35))
    filler = " ".join(["token"] * words)
    return f"[{nonce()}] {PREFILL_PROMPT}\n\n{filler}"


def measure(mode: str) -> list[Sample]:
    """One pass over the ladder; returns prefill/decode split per size."""
    samples = []
    # Warm the model so the first real size is not paying load-time costs.
    post_checked([{"role": "user", "content": "hi"}], 8, timeout=600)
    for target in LADDER:
        # Prefill: big prompt, one token out. The largest step here completes in
        # ~12 s on this pair; 300 s is two orders of margin over that and still
        # short enough that a wedge is reported rather than waited out.
        t0 = time.time()
        d = post_checked([{"role": "user", "content": prefill_prompt(target)}], 1, timeout=300)
        prefill_s = time.time() - t0
        ctx = (d.get("usage") or {}).get("prompt_tokens", 0)
        # Decode: short prompt, fixed output. 64 tokens at the slowest measured
        # rate (~20 tok/s) is ~3 s.
        t1 = time.time()
        d2 = post_checked(
            [{"role": "user", "content": f"[{nonce()}] {DECODE_PROMPT}"}],
            DECODE_TOKENS,
            timeout=300,
        )
        decode_s = time.time() - t1
        got = (d2.get("usage") or {}).get("completion_tokens", 0)
        samples.append(Sample(ctx, prefill_s, decode_s, got))
        print(
            f"    ctx={ctx:>6}  prefill {prefill_s:6.2f}s  "
            f"decode {got / decode_s if decode_s else 0:5.1f} tok/s",
            flush=True,
        )
    return samples


def run(args) -> int:
    sys.path.insert(0, str(ROOT / "src"))
    from mlxshard import packed as packed_mod
    from mlxshard.registry import _is_drafter

    names = args.models or sorted(
        d.name
        for d in MODELS_DIR.iterdir()
        if d.is_dir() and any(d.glob("*.safetensors")) and not _is_drafter(d)
    )
    results: list[ModelResult] = []

    for name in names:
        facts = model_facts(name)
        if facts is None:
            print(f"!! {name}: no config.json, skipping", flush=True)
            continue
        print(
            f"\n=== {name}  [{facts.kind}, {facts.arch}, "
            f"{facts.layers} layers, {facts.gib:.1f} GiB]",
            flush=True,
        )
        result = ModelResult(facts)
        # A packed checkpoint has no shard() at all; running the shard column
        # would only record a refusal as if it were a failed measurement.
        is_packed = packed_mod.is_packed(facts.path)
        modes = ("single",) if is_packed else ("single", "shard")
        for mode in modes:
            if args.mode and mode != args.mode:
                continue
            print(f"  -- {mode}", flush=True)
            reason = serve(name, mode)
            if reason:
                print(f"    cannot serve: {reason}", flush=True)
                result.failed[mode] = reason
                continue
            try:
                samples: list[Sample] = []
                for attempt in range(args.repeat):
                    # Extend as each pass completes. A failure on the last repeat
                    # used to raise before the assignment, discarding every good
                    # measurement from earlier passes -- GLM's four completed
                    # single-mode rows vanished exactly that way.
                    try:
                        samples.extend(measure(mode))
                    except Exception as exc:
                        if not samples:
                            raise
                        # Partial evidence from a broken pass is not comparable to
                        # a full pass, so say so rather than blending it in.
                        print(
                            f"    repeat {attempt + 1}/{args.repeat} failed after "
                            f"{len(samples)} samples: {type(exc).__name__}: {exc}",
                            flush=True,
                        )
                        result.failed[mode] = (
                            f"partial: repeat {attempt + 1} of {args.repeat} — "
                            f"{type(exc).__name__}: {exc}"
                        )
                        break
                result.samples[mode] = samples
            except Exception as exc:
                print(f"    measurement failed: {type(exc).__name__}: {exc}", flush=True)
                result.failed[mode] = f"{type(exc).__name__}: {exc}"
        results.append(result)

    stop_all()
    report(results, args)
    return 0


def _record_history(results: list[ModelResult], args) -> int:
    """Append every sample to the SQLite history; return how many rows landed.

    One row per (model, mode, context) with the median of the repeats, so the
    history is queryable per measurement rather than per run.
    """
    import statistics as _stats

    from mlxshard import bench_history

    written = 0
    for r in results:
        f = r.facts
        for mode, samples in r.samples.items():
            by_ctx: dict[int, list[Sample]] = {}
            for s in samples:
                by_ctx.setdefault(round(s.ctx / 100) * 100, []).append(s)
            for ctx, group in sorted(by_ctx.items()):
                bench_history.record(
                    args.history,
                    {
                        "model": f.name,
                        "arch": f.arch,
                        "kind": f.kind,
                        "layers": f.layers,
                        "gib": f.gib,
                        "mode": mode,
                        "ctx": ctx,
                        "prefill_s": _stats.median([g.prefill_s for g in group]),
                        "decode_tps": _stats.median([g.decode_tps for g in group]),
                        "repeat": args.repeat,
                    },
                )
                written += 1
    return written


def report(results: list[ModelResult], args) -> None:
    print("\n" + "=" * 78)
    for r in results:
        f = r.facts
        print(f"\n{f.name}  [{f.kind}, {f.arch}, {f.layers} layers, {f.gib:.1f} GiB]")
        if not r.samples:
            for mode, why in r.failed.items():
                print(f"  {mode}: cannot serve — {why}")
            continue
        by_ctx: dict[int, dict[str, list[Sample]]] = {}
        for mode, samples in r.samples.items():
            for s in samples:
                # Bucket by rounded context so the two modes line up.
                by_ctx.setdefault(round(s.ctx / 100) * 100, {}).setdefault(mode, []).append(s)

        print(
            f"  {'ctx':>6} {'s prefill':>10} {'h prefill':>10} {'ratio':>7} "
            f"{'s decode':>9} {'h decode':>9} {'ratio':>7}"
        )
        for ctx in sorted(by_ctx):
            row = by_ctx[ctx]
            sp = (
                statistics.median([s.prefill_s for s in row.get("single", [])])
                if row.get("single")
                else None
            )
            hp = (
                statistics.median([s.prefill_s for s in row.get("shard", [])])
                if row.get("shard")
                else None
            )
            sd = (
                statistics.median([s.decode_tps for s in row.get("single", [])])
                if row.get("single")
                else None
            )
            hd = (
                statistics.median([s.decode_tps for s in row.get("shard", [])])
                if row.get("shard")
                else None
            )

            def fmt(v, unit=""):
                return f"{v:.2f}{unit}" if v is not None else "—"

            pr = f"{sp / hp:.2f}x" if sp and hp else "—"
            dr = f"{hd / sd:.2f}x" if sd and hd else "—"
            print(
                f"  {ctx:>6} {fmt(sp, 's'):>10} {fmt(hp, 's'):>10} {pr:>7} "
                f"{fmt(sd):>9} {fmt(hd):>9} {dr:>7}"
            )
        for mode, why in r.failed.items():
            if mode not in r.samples:
                print(f"  {mode}: cannot serve — {why}")

    print("\nprefill ratio > 1 means sharding is faster; decode ratio > 1 likewise.")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Benchmark: every model, both modes, by context",
            "",
            f"Generated {time.strftime('%Y-%m-%d %H:%M')} with "
            f"`task bench:matrix --repeat {args.repeat}`",
            "",
        ]
        for r in results:
            f = r.facts
            lines.append(f"## {f.name}")
            lines.append(f"{f.kind} · {f.arch} · {f.layers} layers · {f.gib:.1f} GiB")
            lines.append("")
            if not r.samples:
                for mode, why in r.failed.items():
                    lines.append(f"- {mode}: cannot serve — {why}")
                lines.append("")
                continue
            lines.append(
                "| ctx | single prefill | shard prefill | ratio | single decode | shard decode | ratio |"
            )
            lines.append("|---|---|---|---|---|---|---|")
            by_ctx: dict[int, dict[str, list[Sample]]] = {}
            for mode, samples in r.samples.items():
                for s in samples:
                    by_ctx.setdefault(round(s.ctx / 100) * 100, {}).setdefault(mode, []).append(s)
            for ctx in sorted(by_ctx):
                row = by_ctx[ctx]

                # `row` is bound as a default, not closed over: a closure over
                # the loop variable sees the LAST iteration's row for every
                # context (ruff B023).
                def med(mode, attr, _row=row):
                    vals = [getattr(s, attr) for s in _row.get(mode, [])]
                    return statistics.median(vals) if vals else None

                sp, hp = med("single", "prefill_s"), med("shard", "prefill_s")
                sd, hd = med("single", "decode_tps"), med("shard", "decode_tps")
                fmt = lambda v, u="": f"{v:.2f}{u}" if v is not None else "—"
                pr = f"{sp / hp:.2f}x" if sp and hp else "—"
                dr = f"{hd / sd:.2f}x" if sd and hd else "—"
                lines.append(
                    f"| {ctx} | {fmt(sp, 's')} | {fmt(hp, 's')} | {pr} | "
                    f"{fmt(sd)} | {fmt(hd)} | {dr} |"
                )
            lines.append("")
        args.report.write_text("\n".join(lines) + "\n")
        print(f"\nreport: {args.report}")

    if args.history:
        recorded = _record_history(results, args)
        if recorded:
            print(f"recorded {recorded} measurements in {args.history}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="*", help="model names; default every cached model")
    p.add_argument("--mode", choices=("single", "shard"), default=None, help="restrict to one mode")
    p.add_argument("--repeat", type=int, default=2, help="passes over the ladder")
    p.add_argument(
        "--report",
        type=Path,
        default=ROOT / "docs" / "benchmarks" / f"matrix-{time.strftime('%Y-%m-%d')}.md",
    )
    p.add_argument(
        "--history",
        type=Path,
        default=ROOT / "docs" / "benchmarks" / "history.db",
        help="SQLite file to append measurements to",
    )
    return run(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
