"""The shard memory gate must respect a non-even layer split.

GLM-4.7-Flash is 15.70 GiB over 47 layers, 0.334 GiB/layer. At the 0.55 budget
this Mac's 17.76 GiB working set takes 29 layers and the peer's 11.84 GiB takes
19 -- 48 of 47, so the model fits with one layer to spare. An even 24/24 split
asks the peer for 7.85 GiB when it can afford 6.51, so a gate that hardcodes
`weights / 2` rejects a model this pair can actually serve.
"""

import pytest

from mlxshard import models as model_ops

GIB = 2**30


@pytest.fixture
def glm(monkeypatch):
    """GLM's real numbers, with the probes stubbed so the maths is what is tested."""
    monkeypatch.setattr(model_ops, "_weights_bytes", lambda path: int(15.70 * GIB))
    monkeypatch.setattr(model_ops, "peer_working_set", lambda shell=None: int(11.84 * GIB))
    monkeypatch.setattr(model_ops, "_layer_count", lambda path: 47, raising=False)
    # This Mac's ceiling is a probe too, and the whole point of the fixture is
    # that no probe runs. Left unstubbed it reads 0 anywhere MLX is absent (CI)
    # and the gate fails for a missing library rather than for the split.
    monkeypatch.setattr(model_ops.pair, "local_working_set", lambda: int(17.76 * GIB))
    return "/models/GLM-4.7-Flash-4bit"


class TestEvenSplitIsTooStrict:
    def test_even_split_would_reject_glm(self, glm):
        """Documents the old behaviour: 24/24 needs 7.85 GiB on an 11.84 GiB Mac."""
        assert 15.70 / 2 > 11.84 * 0.55

    def test_gate_accepts_glm_although_even_split_would_not(self, glm):
        """The pair can hold all 47 layers if the peer only takes 19."""
        assert model_ops._gate_memory(glm, mode="shard") is True


class TestCapacityBoundaries:
    def test_rejects_a_model_larger_than_the_pair_can_hold(self, monkeypatch):
        """Combined budget is 16.28 GiB, so a 20 GiB model cannot fit however split.

        The point of comparing capacity rather than halves is to serve models an
        even split rejects, not to accept models that genuinely do not fit.
        """
        monkeypatch.setattr(model_ops, "_weights_bytes", lambda path: int(20.0 * GIB))
        monkeypatch.setattr(model_ops, "peer_working_set", lambda shell=None: int(11.84 * GIB))
        monkeypatch.setattr(model_ops.pair, "local_working_set", lambda: int(17.76 * GIB))
        monkeypatch.setattr(model_ops, "_layer_count", lambda path: 47, raising=False)
        assert model_ops._gate_memory("/m", mode="shard") is False

    def test_still_rejects_when_the_peer_has_too_little_memory(self, monkeypatch):
        """A tiny peer cannot help however the layers are divided."""
        monkeypatch.setattr(model_ops, "_weights_bytes", lambda path: int(40.0 * GIB))
        monkeypatch.setattr(model_ops, "peer_working_set", lambda shell=None: int(4.0 * GIB))
        monkeypatch.setattr(model_ops.pair, "local_working_set", lambda: int(17.76 * GIB))
        monkeypatch.setattr(model_ops, "_layer_count", lambda path: 47, raising=False)
        assert model_ops._gate_memory("/m", mode="shard") is False

    def test_unknown_layer_count_falls_back_to_the_even_split(self, monkeypatch):
        """Can't count the layers? Then the old conservative rule applies."""
        monkeypatch.setattr(model_ops, "_weights_bytes", lambda path: int(15.70 * GIB))
        monkeypatch.setattr(model_ops, "peer_working_set", lambda shell=None: int(11.84 * GIB))
        monkeypatch.setattr(model_ops.pair, "local_working_set", lambda: int(17.76 * GIB))
        monkeypatch.setattr(model_ops, "_layer_count", lambda path: 0, raising=False)
        assert model_ops._gate_memory("/m", mode="shard") is False

    def test_single_mode_is_unaffected(self, glm, monkeypatch):
        """Single mode has no split; it must keep using fits_one_mac."""
        monkeypatch.setattr(model_ops.pair, "fits_one_mac", lambda p: True)
        assert model_ops._gate_memory(glm, mode="single") is True
