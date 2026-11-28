# Archive

Code kept for its *knowledge*, not for use. Nothing here is imported or run.

## 2026-11-19-pipeline-sharding-reference.py

The custom MLX pipeline-parallel implementation this repo used before deferring
to upstream `mlx_lm`'s `--pipeline`. It came from
`backends/metal-mlx-distributed/sharding.py`, which lived inside a gitignored
directory (an unpacked LocalAI OCI backend image), so deleting it would have
destroyed it outright.

Kept because four findings in it are not obvious and are not restated anywhere
in `src/`:

- The layer split is **reverse**: rank 0 holds the *last* layers, so activations
  flow rank N -> ... -> rank 0 and rank 0 ends up with the final hidden state and
  runs the `lm_head`.
- Each shard's first layer does `recv_like` from rank+1, its last layer does
  `send` to rank-1, anchored into the KV cache with `mx.depends` so the send
  stays in the compute graph. Force-evaluating it serializes the stages — that
  is what produced multi-second stalls.
- MLX also **broadcasts** the hidden state with `all_gather`. That is required,
  not redundant.
- Sampling stays on **every** rank, as MLX does.

Superseded by upstream, but these are the traps a future reimplementation would
hit again.
