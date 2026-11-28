"""mlxshard — run one MLX model sharded across two Macs.

Public surface is the `mlx` command (see `cli.py`). Nothing here implements
generation: upstream `mlx_lm.server` does that, and it is the only thing that
has ever worked on this pair, because it sends each request over the same
collective the model uses.
"""
