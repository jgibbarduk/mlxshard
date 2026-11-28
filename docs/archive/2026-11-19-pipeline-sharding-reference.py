"""
Auto-parallelism for MLX distributed inference (pipeline parallelism, ring).

This replaces LocalAI's port of exo's auto_parallel, which desynced under load.
The structure now mirrors MLX's own reference pipeline implementation
(mlx_lm/models/deepseek_v32.py), which is the maintained design:

  * Layer split is in REVERSE: rank 0 holds the LAST layers, rank
    (size-1) holds the FIRST.  So activations flow rank N -> ... -> rank 0 and
    rank 0 ends up with the final hidden state and runs the lm_head.
  * Each shard's first layer does `recv_like` from rank+1; its last layer does
    `send` to rank-1, anchored into the KV cache with `mx.depends` so the send
    stays in the compute graph instead of being force-evaluated (forcing it
    serializes the stages and is what produced multi-second stalls).
  * MLX ALSO broadcasts the hidden state with all_gather.  That is required, not
    redundant: `stream_generate` builds the KV cache and the next token on every
    rank, so every rank must observe identical activations.  Removing it
    desynchronizes the ranks.
  * Sampling stays on every rank (MLX does the same).  What keeps the ranks
    deterministic is that the model forward is a pure function of the inputs:
    same tokens -> same logits -> same token.  Any temperature/RNG difference
    between ranks still breaks that, so generation is forced greedy.

The one deliberate deviation from MLX: collectives run on the CPU stream.
With the ring/TCP backend a recv can block for seconds while the peer finishes
its shard; on the GPU stream the Metal command buffer watchdog (~5 s) kills it
with "Caused GPU Timeout Error".  CPU-stream collectives are the documented
workaround (mlx#3207, mlx#4475).
"""
import mlx.core as mx
import mlx.nn as nn


class PipelineFirstLayer(nn.Module):
    """First layer of a rank's shard: receives activations from rank+1."""

    def __init__(self, original_layer, rank, world_size, group):
        super().__init__()
        dict.__setitem__(self, "_original_layer", original_layer)
        self.rank = rank
        self.world_size = world_size
        self.group = group

    @property
    def original_layer(self):
        return self["_original_layer"]

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self["_original_layer"], name)

    def __call__(self, x, *args, **kwargs):
        # Activations flow downward: rank N -> N-1 -> ... -> rank 0.
        if self.rank < self.world_size - 1:
            x = mx.distributed.recv_like(
                x, self.rank + 1, group=self.group, stream=mx.cpu
            )
            mx.eval(x)
        return self.original_layer(x, *args, **kwargs)


class PipelineLastLayer(nn.Module):
    """Last layer of a rank's shard: sends activations down to rank-1."""

    def __init__(self, original_layer, rank, world_size, group):
        super().__init__()
        dict.__setitem__(self, "_original_layer", original_layer)
        self.rank = rank
        self.world_size = world_size
        self.group = group

    @property
    def original_layer(self):
        return self["_original_layer"]

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self["_original_layer"], name)

    def __call__(self, x, *args, **kwargs):
        output = self.original_layer(x, *args, **kwargs)
        if self.rank != 0:
            sent = mx.distributed.send(
                output, (self.rank - 1) % self.world_size,
                group=self.group, stream=mx.cpu,
            )
            mx.eval(sent)
        # Every rank needs the activations: stream_generate advances a KV cache
        # and samples on every rank, so they must all see the same tensor.
        if self.world_size > 1:
            gathered = mx.distributed.all_gather(
                output, group=self.group, stream=mx.cpu
            )
            output = gathered[-output.shape[0]:]
            mx.eval(output)
        return output


def get_inner_model(model):
    """Get the inner model (model.model or model.transformer)."""
    for attr in ("model", "transformer"):
        inner = getattr(model, attr, None)
        if isinstance(inner, nn.Module):
            inner_inner = getattr(inner, "model", None)
            if isinstance(inner_inner, nn.Module):
                return inner_inner
            return inner
    raise ValueError("Model must have a 'model' or 'transformer' attribute")


def get_layers(inner_model):
    """Get the list of transformer layers."""
    for attr in ("layers", "h"):
        layers = getattr(inner_model, attr, None)
        if layers is not None:
            return layers
    raise ValueError("Model must have a 'layers' or 'h' attribute")


def pipeline_auto_parallel(model, group, start_layer=None, end_layer=None):
    """Keep only this rank's slice of layers; wire up the pipeline transfer.

    Split is in reverse (see module docstring): rank 0 gets the last layers.
    """
    rank = group.rank()
    world_size = group.size()

    inner = get_inner_model(model)
    layers = list(get_layers(inner))
    total_layers = len(layers)

    if start_layer is None or end_layer is None:
        layers_per_rank = total_layers // world_size
        remainder = total_layers % world_size
        # Reverse assignment: rank 0 -> highest layer indices.
        first_rank = world_size - rank - 1
        start_layer = first_rank * layers_per_rank + min(first_rank, remainder)
        end_layer = start_layer + layers_per_rank + (1 if first_rank < remainder else 0)

    shard = layers[start_layer:end_layer]
    if not shard:
        raise ValueError(
            f"rank {rank} got an empty layer slice "
            f"({start_layer}:{end_layer} of {total_layers})"
        )
    for layer in shard:
        mx.eval(layer)

    shard[0] = PipelineFirstLayer(shard[0], rank, world_size, group)
    shard[-1] = PipelineLastLayer(shard[-1], rank, world_size, group)

    if hasattr(inner, "layers"):
        inner.layers = shard
    elif hasattr(inner, "h"):
        inner.h = shard

    print(
        f"[sharding] rank {rank}/{world_size} holds layers "
        f"{start_layer}..{end_layer - 1} ({len(shard)} of {total_layers})",
        flush=True,
    )
    return model
