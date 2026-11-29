"""Real forward pass at length: fp16 vs 8-bit KV. One model load, two runs."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import cache as C

MODEL = os.environ.get("MLX_MODEL_PATH") or str(
    Path.home() / "mlx-cluster" / "models" / "Qwen3-Coder-30B-A3B-Instruct-3bit"
)
model, tok = load(MODEL)
mx.eval(model.parameters())
base = mx.get_active_memory()
ids = mx.zeros((1, 20000), dtype=mx.int32)
step = 2048
for bits in (8, None):  # 8-bit first: it is the case that must pass
    label = "8-bit" if bits else "fp16"
    mx.reset_peak_memory()
    caches = [C.KVCache() for _ in range(48)]
    if bits:
        caches = [c.to_quantized(group_size=64, bits=bits) for c in caches]
    try:
        for s in range(0, 20000, step):
            logits = model(ids[:, s : s + step], cache=caches)
            mx.eval(logits, [c.state for c in caches])
        print(
            f"  {label:<6} real forward 20k OK | peak {mx.get_peak_memory() / 2**30:.2f} GiB "
            f"({(mx.get_peak_memory() - base) / 2**30:+.2f} over weights)",
            flush=True,
        )
    except Exception as e:
        print(f"  {label:<6} FAILED at step {s}: {type(e).__name__}: {str(e)[:80]}", flush=True)
    del caches
    mx.clear_cache()
