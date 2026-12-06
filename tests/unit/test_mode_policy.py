"""Choosing single-Mac vs sharded serving.

Measured on this pair, same prompts:

  decode (short prompt, 200 tok out)   single 60.0 tok/s   sharded 41.3
  prefill (11.6k-token prompt)         single 134  tok/s   sharded 230

So the crossover is prompt length, not model size. A short coding turn is
faster on one Mac; a long-context request is faster sharded. The default policy
therefore decides on context length, and stays configurable because the
crossover moves with model, quantization and machine.
"""

from mlxshard.config import ModePolicy


class TestPolicyDefaults:
    def test_default_policy_is_context_length(self):
        """The measured crossover makes context the right default."""
        assert ModePolicy().by == "context"

    def test_default_threshold_sits_at_the_measured_crossover(self):
        """Measured wall time on Qwen3-Coder-30B, 64 tokens out:

             ctx  307   1177   3497   7267
          single  0.9s   1.8s   5.0s  10.2s
           shard  1.1s   1.7s   4.1s   7.8s

        Sharding overtakes single between 307 and 1177 tokens, around 850 by
        Cache defeated (unique prefix per request), 5 repeats, stdev 0.1-1.3%:

             ctx      197    488    950   1879   3503
             single  0.59s  1.03s  1.77s  3.41s  6.79s
             shard   0.77s  1.13s  1.70s  2.98s  5.45s
             ratio    0.77   0.91   1.04   1.14   1.25

        Bracketing every pair of points puts the crossover at 690-760 tokens.
        """
        policy = ModePolicy()
        assert policy.min_context_tokens == 750

    def test_policy_is_overridable(self, monkeypatch):
        monkeypatch.setenv("MLX_MODE_BY", "fit")
        monkeypatch.setenv("MLX_MODE_MIN_CONTEXT", "8000")
        policy = ModePolicy.from_env()
        assert policy.by == "fit"
        assert policy.min_context_tokens == 8000

    def test_a_nonsense_strategy_falls_back_to_the_default(self, monkeypatch):
        """A typo in the environment must not choose a mode at random."""
        monkeypatch.setenv("MLX_MODE_BY", "vibes")
        assert ModePolicy.from_env().by == "context"

    def test_a_nonsense_threshold_falls_back_to_the_default(self, monkeypatch):
        monkeypatch.setenv("MLX_MODE_MIN_CONTEXT", "lots")
        assert ModePolicy.from_env().min_context_tokens == 750


class TestPolicyDecides:
    def test_long_context_shards_even_when_the_model_fits(self, monkeypatch):
        """The whole point: fitting no longer implies single."""
        from mlxshard import pair

        monkeypatch.setattr(pair, "fits_one_mac", lambda p: True)
        assert pair._serving_mode("/m", "", context_tokens=8000) == "shard"

    def test_short_context_stays_single_when_the_model_fits(self, monkeypatch):
        from mlxshard import pair

        monkeypatch.setattr(pair, "fits_one_mac", lambda p: True)
        assert pair._serving_mode("/m", "", context_tokens=500) == "single"

    def test_a_model_that_does_not_fit_always_shards(self, monkeypatch):
        """Context cannot rescue a model that is too big for one Mac."""
        from mlxshard import pair

        monkeypatch.setattr(pair, "fits_one_mac", lambda p: False)
        assert pair._serving_mode("/m", "", context_tokens=10) == "shard"

    def test_unknown_context_falls_back_to_the_fit_rule(self, monkeypatch):
        """No context information must not mean 'assume long'."""
        from mlxshard import pair

        monkeypatch.setattr(pair, "fits_one_mac", lambda p: True)
        assert pair._serving_mode("/m", "", context_tokens=None) == "single"

    def test_fit_strategy_ignores_context_entirely(self, monkeypatch):
        """`by = "fit"` restores the previous behaviour exactly."""
        from mlxshard import pair

        monkeypatch.setattr(pair, "fits_one_mac", lambda p: True)
        policy = ModePolicy(by="fit", min_context_tokens=1000)
        assert pair._serving_mode("/m", "", context_tokens=100_000, policy=policy) == "single"

    def test_an_explicit_mode_still_wins(self, monkeypatch):
        from mlxshard import pair

        policy = ModePolicy(by="context", min_context_tokens=1)
        assert pair._serving_mode("/m", "single", context_tokens=999_999, policy=policy) == "single"
        assert pair._serving_mode("/m", "shard", context_tokens=0, policy=policy) == "shard"


class TestStartUsesTheContext:
    def test_start_accepts_a_context_estimate_and_applies_the_policy(self, monkeypatch, tmp_path):
        """`mlx serve --context 8000` must shard even when the model fits."""
        from mlxshard import pair
        from mlxshard.config import Cluster

        cluster = Cluster(hostfile=tmp_path / "hosts.json", peer_override="peer@example.test")
        seen = []
        monkeypatch.setattr("mlxshard.models.supports_sharding", lambda p: (True, ""))
        monkeypatch.setattr(pair, "write_hostfile", lambda c, s: None)
        monkeypatch.setattr(pair, "_await_listener", lambda port, **kw: True)
        monkeypatch.setattr(pair, "fits_one_mac", lambda p: True)
        monkeypatch.setattr(pair, "_await_generation", lambda *a, **k: True)

        class Shell:
            def spawn(self, cmd, *, log_path, env=None):
                seen.append("spawn0")

            def remote_detached(self, cmd, *, timeout=60):
                seen.append("spawn1")

            def rank1_failed(self):
                return ""

            def peer_running(self):
                return True

            def peer_kill(self, pattern="mlx_lm.server"):
                pass

            def probe(self, kind, **params):
                return {"running": False} if kind == "processes" else None

            def local(self, cmd, **kwargs):
                return None

        model = tmp_path / "m"
        model.mkdir()
        (model / "config.json").write_text('{"model_type": "qwen3"}')
        pair.start(cluster, str(model), shell=Shell(), ready_timeout=0.5, context_tokens=8000)
        assert "spawn1" in seen, "a long context must shard"
