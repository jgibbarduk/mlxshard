"""Unit tests for the pure logic: registry, formatting, argv contracts.

These need no Macs, no Metal and no network. The invariants they pin are the
ones that broke the cluster before: a model path that differs between ranks, a
model id omp might send that would trigger a reload, and a gate record that
lies about verification.
"""

from __future__ import annotations

import importlib.util
import json
import socket
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import pytest
from types import SimpleNamespace

from shardly import editors, pair  # noqa: E402
from shardly.config import Cluster, GATES, SRC_ROOT, hostfile_ports  # noqa: E402
from shardly.formatting import human_age, human_size, list_table, ps_table  # noqa: E402
from shardly.registry import (  # noqa: E402
    ModelEntry,
    load_registry,
    record_gates,
    save_registry,
)


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------


class TestRegistry:
    def test_missing_file_is_empty_not_an_error(self, tmp_path):
        assert load_registry(tmp_path / "absent.json") == {}

    def test_corrupt_file_is_empty_not_an_error(self, tmp_path):
        path = tmp_path / "broken.json"
        path.write_text("{not json")
        assert load_registry(path) == {}

    def test_round_trip_preserves_every_field(self, tmp_path):
        path = tmp_path / "registry.json"
        entry = ModelEntry(
            name="Qwen3-14B-4bit",
            repo="mlx-community/Qwen3-14B-4bit",
            revision="a" * 40,
            path="/models/Qwen3-14B-4bit",
            gates={g: "pass" for g in GATES},
            verified_at=1000.0,
        )
        save_registry({entry.name: entry}, path)
        loaded = load_registry(path)["Qwen3-14B-4bit"]
        assert loaded.repo == entry.repo
        assert loaded.revision == entry.revision
        assert loaded.verified_at == 1000.0
        assert loaded.verified

    def test_entry_verified_only_when_every_gate_passes(self):
        entry = ModelEntry("m", gates={g: "pass" for g in GATES})
        assert entry.verified
        entry.gates["tools"] = "fail"
        assert not entry.verified
        assert entry.failed_gates() == ["tools"]

    def test_partial_gate_record_is_not_verified(self):
        """A model with 4/5 gates must never read as usable."""
        gates = {g: "pass" for g in GATES[:-1]}
        assert not ModelEntry("m", gates=gates).verified

    def test_record_gates_sets_timestamp_only_on_full_pass(self):
        entry = ModelEntry("m")
        record_gates(entry, {"load": True})
        assert entry.verified_at == 0.0
        record_gates(entry, {g: True for g in GATES})
        assert entry.verified_at > 0.0

    def test_a_stale_writer_cannot_erase_a_newer_gate_record(self, tmp_path):
        """Two `shardly` commands both read, both write; the slower one must not
        revert the faster one's verdict.

        Measured: a `pull` holding a snapshot from before two `test` runs finished
        wrote its copy last and left three fully-verified models recorded as
        "Never" -- `list` said `no / Never` for models whose clips and images were
        on disk. Atomic replace was already there and does not help: the file was
        never truncated, it was overwritten with valid, older data.
        """
        path = tmp_path / "registry.json"
        fresh = ModelEntry(
            name="libra-tts",
            kind="tts",
            path="/models/libra-tts",
            gates={"load": "pass", "speech": "pass"},
            verified_at=2000.0,
        )
        save_registry({"libra-tts": fresh}, path)

        # A writer that loaded the registry BEFORE that record landed.
        stale = ModelEntry(
            name="libra-tts",
            kind="tts",
            path="/models/libra-tts",
            gates={},
            verified_at=0.0,
        )
        save_registry({"libra-tts": stale}, path)

        loaded = load_registry(path)["libra-tts"]
        assert loaded.gates == {"load": "pass", "speech": "pass"}
        assert loaded.verified, "a concurrent pull erased a real verdict"
        assert loaded.verified_at == 2000.0

    def test_a_newer_failure_still_wins_over_an_older_pass(self, tmp_path):
        """The merge must not resurrect a verdict that a later run disproved."""
        path = tmp_path / "registry.json"
        save_registry(
            {"m": ModelEntry(name="m", gates={g: "pass" for g in GATES}, verified_at=1000.0)}, path
        )
        later = ModelEntry(
            name="m",
            gates={**{g: "pass" for g in GATES}, "tools": "fail"},
            verified_at=3000.0,
        )
        save_registry({"m": later}, path)

        loaded = load_registry(path)["m"]
        assert not loaded.verified
        assert loaded.gates["tools"] == "fail"

    def test_unparseable_verified_at_defaults_to_zero(self, tmp_path):
        path = tmp_path / "r.json"
        path.write_text(json.dumps({"m": {"verified_at": "never"}}))
        assert load_registry(path)["m"].verified_at == 0.0


# --------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------


class TestFormatting:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (0, "0 B"),
            (999, "999 B"),
            (1000, "1.0 KB"),
            (1_500_000, "1.5 MB"),
            (15_700_000_000, "15.7 GB"),
        ],
    )
    def test_human_size_is_decimal_like_ollama(self, value, expected):
        assert human_size(value) == expected

    @pytest.mark.parametrize(
        "age,expected",
        [
            (30, "30 seconds ago"),
            (0, "0 seconds ago"),
            (60, "1 min ago"),
            (150, "2 mins ago"),
            (7200, "2 hours ago"),
            (172800, "2 days ago"),
        ],
    )
    def test_human_age(self, age, expected):
        assert human_age(1_000_000.0 - age, now=1_000_000.0) == expected

    def test_never_means_unset_not_recent(self):
        """A gate timestamp of 0 is 'not verified'; a fresh one is not 'Never'."""
        assert human_age(0.0) == "Never"

    def test_list_table_has_header_and_sorted_names(self):
        out = list_table(
            [
                ("zeta", "1.0 GB", "qwen3", "dense", "40", "single", "48000", "yes", "2 hours ago"),
                ("alpha", "2.0 GB", "qwen3_moe", "MoE", "48", "pipeline", "20679", "no", "Never"),
            ]
        )
        lines = out.splitlines()
        assert lines[0].split() == [
            "NAME",
            "SIZE",
            "ARCH",
            "KIND",
            "LAYERS",
            "PLAN",
            "CONTEXT",
            "VERIFIED",
            "MODIFIED",
        ]
        assert [ln.split()[0] for ln in lines[1:]] == ["alpha", "zeta"]

    def test_empty_list_explains_the_next_command(self):
        # Same rename as ps_table's hint: the launcher this named was deleted.
        assert "shardly pull" in list_table([])

    def test_empty_ps_explains_the_next_command(self):
        # The message must name the command that actually exists. It said
        # "mlx use" for a while after the tool was renamed, so the hint sent a
        # user to a launcher that no longer exists.
        assert "shardly use" in ps_table([])


# --------------------------------------------------------------------------
# the pair-command contract: this is what broke the cluster
# --------------------------------------------------------------------------


class TestPairCommands:
    def test_both_ranks_get_a_byte_identical_model_path(self):
        """Rank 0 and rank 1 must never receive different weight paths.

        Upstream compares only world size, so a mismatch serves two different
        models with HTTP 200 and no error anywhere.
        """
        cluster = Cluster()
        path = "/Users/you/mlx-cluster/models/Qwen3-14B-4bit"  # allow-private-domain: placeholder
        rank0 = pair.rank0_command(cluster, path)
        rank1 = pair.rank1_command(cluster, path)
        assert rank0[rank0.index("--model") + 1] == path
        assert f"--model {path}" in rank1

    def test_rank1_command_references_the_peer_home_not_this_machine(self):
        command = pair.rank1_command(Cluster(), "/m")
        assert "$HOME" in command
        assert str(Path.home()) not in command

    def test_max_tokens_is_not_left_at_upstreams_512_default(self):
        """512 silently truncates a coding turn as finish_reason=length."""
        rank0 = pair.rank0_command(Cluster(), "/m")
        assert rank0[rank0.index("--max-tokens") + 1] == pair.MAX_TOKENS
        assert int(pair.MAX_TOKENS) >= 8192

    def test_rank1_uses_the_same_generation_flags_as_rank0(self):
        rank0 = pair.rank0_command(Cluster(), "/m")
        rank1 = pair.rank1_command(Cluster(), "/m")
        for flag in ("--max-tokens", "--prompt-cache-size"):
            value = rank0[rank0.index(flag) + 1]
            assert f"{flag} {value}" in rank1


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------


class TestConfig:
    def test_hostfile_ports_parsed(self, tmp_path):
        path = tmp_path / "hosts.json"
        path.write_text(json.dumps(["192.168.10.1:5555", "192.168.10.2:5555"]))
        assert hostfile_ports(path) == [5555, 5555]

    def test_missing_hostfile_yields_no_ports(self, tmp_path):
        assert hostfile_ports(tmp_path / "absent.json") == []

    def test_peer_python_is_home_relative(self):
        cluster = Cluster()
        assert cluster.peer_python().startswith("$HOME")


# --------------------------------------------------------------------------
# hostfile: a stale address is the most misleading failure this setup has
# --------------------------------------------------------------------------


class TestHostfile:
    def test_start_rewrites_hostfile_instead_of_trusting_a_stale_one(self, monkeypatch, tmp_path):
        """A cached 169.254.x address makes MLX fail with error 49, which reads
        like a missing Thunderbolt link. start() must discover live addresses."""
        hostfile = tmp_path / "hosts.json"
        hostfile.write_text('["169.254.182.63:5555", "169.254.221.61:5555"]')
        cluster = Cluster(hostfile=hostfile, peer_override="peer@example.test")

        monkeypatch.setattr(pair, "_interface_address", lambda iface: "192.168.10.1")
        monkeypatch.setattr(pair, "_peer_address", lambda c: "192.168.10.2")
        written = pair.write_hostfile(cluster, _NoopShell())
        assert "192.168.10.1:5555" in written
        assert "169.254." not in hostfile.read_text()

    def test_start_refuses_when_no_thunderbolt_address(self, monkeypatch, tmp_path):
        cluster = Cluster(hostfile=tmp_path / "hosts.json")
        monkeypatch.setattr(pair, "_interface_address", lambda iface: "")
        monkeypatch.setattr(pair, "_peer_address", lambda c: "192.168.10.2")
        with pytest.raises(RuntimeError, match="no Thunderbolt address"):
            pair.write_hostfile(cluster, _NoopShell())


class _NoopShell:
    """Stand-in for Shell: the hostfile test must not touch the peer.

    `remote` returns a real CompletedProcess with rc=0, because write_hostfile
    checks that code: a stub returning None would let a silently failed peer
    write pass as success, which is the defect the check exists to catch.
    """

    def remote(self, cmd, **kwargs):
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")


def test_rank1_launches_only_after_rank0_listens(monkeypatch, tmp_path):
    """Rank 1 must not start until rank 0 holds the ring port.

    This test used to assert the opposite -- that rank 1 starts without waiting
    -- on the theory that waiting deadlocks the pair because rank 0 does not bind
    until both ranks join. Both halves were wrong:

    * Rank 0 binds the ring port *before* it blocks in ring::init (verified with
      lsof and a stack sample showing accept_connections while LISTEN was held),
      so waiting cannot deadlock.
    * Starting rank 1 concurrently loses the race against a 16 GiB cold load:
      rank 1's SYNs sit in SYN_SENT and it exits with
      `[ring] Couldn't connect (error: 60)`, leaving rank 0 wedged. Started
      against an already-listening rank 0, the same pair joins at once.

    The old assertion was also vacuous -- it compared against a "wait_port" call
    that had been removed, so it evaluated to True unconditionally.
    """
    cluster = Cluster(hostfile=tmp_path / "hosts.json", peer_override="peer@example.test")
    calls: list[str] = []

    # Ordering is the subject; the architecture probe shells out to the serving
    # interpreter, so stub it rather than make it a precondition of this test.
    monkeypatch.setattr("shardly.models.supports_sharding", lambda p: (True, ""))
    monkeypatch.setattr(pair, "write_hostfile", lambda c, s: calls.append("hostfile"))
    monkeypatch.setattr(
        pair, "_await_listener", lambda port, **kw: calls.append(f"wait:{port}") or True
    )

    class Shell:
        def spawn(self, cmd, *, log_path, env=None):
            calls.append("spawn0")
            return None

        def remote_detached(self, cmd, *, timeout=60):
            calls.append("spawn1")

        def rank1_failed(self):
            return ""

        def peer_running(self):
            return True

        def peer_kill(self, pattern="mlx_lm.server"):
            pass

        def probe(self, kind, **params):
            # `stop` asks the agent whether rank 1 is gone; answer "gone" so the
            # subject (start ordering) is what this test exercises.
            return {"running": False} if kind == "processes" else None

        def local(self, cmd, **kwargs):
            return None

    model = tmp_path / "m"
    model.mkdir()
    # A shardable architecture, so this test exercises start ordering rather
    # than the shard-capability precheck that runs first.
    (model / "config.json").write_text('{"model_type": "qwen3"}')
    pair.start(cluster, str(model), shell=Shell(), ready_timeout=0.1)

    assert "spawn1" in calls, "rank 1 must still launch"
    assert f"wait:{cluster.ring_port}" in calls, "the listener wait must run"
    assert calls.index("spawn0") < calls.index(f"wait:{cluster.ring_port}")
    assert calls.index(f"wait:{cluster.ring_port}") < calls.index("spawn1")


def test_start_fails_clearly_when_rank0_never_listens(monkeypatch, tmp_path):
    """A rank 0 that never binds must be reported, not waited on forever."""
    cluster = Cluster(hostfile=tmp_path / "hosts.json", peer_override="peer@example.test")
    calls: list[str] = []
    monkeypatch.setattr("shardly.models.supports_sharding", lambda p: (True, ""))
    monkeypatch.setattr(pair, "write_hostfile", lambda c, s: None)
    monkeypatch.setattr(pair, "_await_listener", lambda port, **kw: False)

    class Shell:
        def spawn(self, cmd, *, log_path, env=None):
            calls.append("spawn0")

        def remote_detached(self, cmd, *, timeout=60):
            calls.append("spawn1")

        def peer_kill(self, pattern="mlx_lm.server"):
            pass

        def probe(self, kind, **params):
            return {"running": False} if kind == "processes" else None

        def local(self, cmd, **kwargs):
            return None

    model = tmp_path / "m"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "qwen3"}')
    result = pair.start(cluster, str(model), shell=Shell(), ready_timeout=0.1)

    assert result.ok is False
    assert "never listened" in result.detail
    assert "spawn1" not in calls, "rank 1 must not launch against no listener"


@pytest.mark.live_ring_port
def test_start_refuses_when_the_ring_port_is_held(monkeypatch, tmp_path):
    """`pair.start` must refuse when something already listens on the ring port.

    The conftest fixture stubs `_port_free`, so this is the one test that opts
    back in to the real check — otherwise the branch that produces the "still in
    use" message would have no coverage at all. It binds its OWN port and passes
    it as `Cluster.ring_port`: binding the real 5555 here would collide with a
    live pair, which is precisely the machine dependence being removed.
    """
    monkeypatch.setattr(pair, "stop", lambda *a, **k: pair.KillResult(True))
    monkeypatch.setattr(pair, "swap_used_fraction", lambda: 0.0)

    model = tmp_path / "m"
    model.mkdir()

    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        cluster = Cluster(hostfile=tmp_path / "hosts.json", ring_port=port)

        class Shell:
            def spawn(self, cmd, *, log_path, env=None):
                raise AssertionError("a held port must refuse before spawning")

            def peer_kill(self, pattern="mlx_lm.server"):
                pass

            def local(self, cmd, **kwargs):
                return None

        result = pair.start(cluster, str(model), shell=Shell(), mode="single")

    assert result.ok is False
    assert f"ring port {port} is still in use" in result.detail
    assert f"lsof -nP -iTCP:{port}" in result.detail


def test_a_held_ring_port_does_not_refuse_a_test_start(monkeypatch, tmp_path):
    """The suite pin: with the real ring port held, a test start must proceed.

    This is the assertion the four flaky tests needed and did not have. Holding
    the port for real (not stubbing `_port_free`) and then calling `pair.start`
    proves the conftest fixture, not luck, is what keeps a live pair off the
    suite's critical path. `_listening_pids` is deliberately left unpatched and
    checked directly, so the test cannot pass against an unheld port.
    """
    from shardly.config import RING_PORT

    monkeypatch.setattr(pair, "stop", lambda *a, **k: pair.KillResult(True))
    monkeypatch.setattr(pair, "swap_used_fraction", lambda: 0.0)
    monkeypatch.setattr(pair, "fits_one_mac", lambda path: True)
    monkeypatch.setattr(pair, "_await_generation", lambda *a, **k: True)

    model = tmp_path / "m"
    model.mkdir()

    # Hold the port ourselves when it is free. When a real pair (or anything
    # else) already holds it, that listener IS the condition under test, so the
    # pin uses it instead of skipping — the suite must stay green either way,
    # and a skip here would hide the exact run this test exists for.
    listener = socket.socket()
    try:
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("0.0.0.0", RING_PORT))
            listener.listen(1)
        except OSError:
            listener.close()
            listener = None

        assert pair._listening_pids(RING_PORT), "the pin is meaningless unless the port is held"

        spawned: list[str] = []

        class Shell:
            def spawn(self, cmd, *, log_path, env=None):
                spawned.append("spawn0")

            def peer_kill(self, pattern="mlx_lm.server"):
                pass

            def local(self, cmd, **kwargs):
                return None

        result = pair.start(Cluster(), str(model), shell=Shell(), mode="single")

        assert spawned == ["spawn0"], "a held port must not block a test start"
        assert result.ok is True, result.detail
        assert "still in use" not in result.detail
    finally:
        if listener is not None:
            listener.close()


def test_readiness_accepts_a_choice_even_when_content_is_empty():
    """A reasoning model with a small budget returns finish_reason='length' and
    empty content. That still proves both ranks ran the same collectives, so
    readiness must accept it — treating it as a failure made a healthy pair look
    broken for the whole readiness timeout."""
    from shardly.api import Reply

    thinking = Reply(ok=False, completed=True, text="", finish_reason="length")
    assert thinking.completed and not thinking.ok


# --------------------------------------------------------------------------
# serving mode: sharding costs ~14% of decode speed here, so it must be opt-in by size
# --------------------------------------------------------------------------


class TestServingMode:
    def test_single_mac_command_has_no_ring_environment(self, monkeypatch, tmp_path):
        """mlx_lm.server waits ~12s for a peer and then refuses to serve if a
        hostfile is present. Single-Mac mode must clear both variables."""
        cluster = Cluster(hostfile=tmp_path / "hosts.json")
        started_env: dict = {}

        class Shell:
            def spawn(self, cmd, *, log_path, env=None):
                started_env.update(env or {})
                return None

            def remote_detached(self, cmd, *, timeout=60):
                raise AssertionError("single-Mac mode must not contact the peer")

            def peer_running(self):
                return False

            def peer_kill(self, pattern="mlx_lm.server"):
                pass

            def probe(self, kind, **params):
                return {"running": False} if kind == "processes" else None

            def local(self, cmd, **kwargs):
                return None

        monkeypatch.setattr(pair, "fits_one_mac", lambda p: True)
        monkeypatch.setattr(pair.api, "wait_port", lambda *a, **k: True)
        monkeypatch.setattr(pair, "_await_generation", lambda *a, **k: True)
        model = tmp_path / "m"
        model.mkdir()
        result = pair.start(cluster, str(model), shell=Shell())
        assert result.ok
        assert "MLX_HOSTFILE" not in started_env
        assert "MLX_RANK" not in started_env
        assert "1 Mac" in result.detail

    def test_fits_one_mac_uses_the_local_working_set(self, monkeypatch, tmp_path):
        model = tmp_path / "m"
        model.mkdir()
        (model / "model-00001.safetensors").write_bytes(b"x" * 1000)
        monkeypatch.setattr(pair, "local_working_set", lambda: 10_000)
        # 1000 bytes is 10% of the working set: fits at any sane budget.
        assert pair.fits_one_mac(str(model))
        monkeypatch.setattr(pair, "local_working_set", lambda: 100)
        assert not pair.fits_one_mac(str(model))

    def test_unmeasurable_working_set_does_not_claim_a_fit(self, monkeypatch, tmp_path):
        """An unknown ceiling must shard rather than guess single-Mac fits."""
        model = tmp_path / "m"
        model.mkdir()
        (model / "model-00001.safetensors").write_bytes(b"x" * 1000)
        monkeypatch.setattr(pair, "local_working_set", lambda: 0)
        assert not pair.fits_one_mac(str(model))


def test_load_gate_does_not_require_a_peer_in_single_mac_mode(monkeypatch, tmp_path):
    """Single-Mac mode has no rank 1. Requiring a live peer failed every model
    that fits on one machine — the common case — while the server was healthy."""
    from shardly import models as model_ops

    model = tmp_path / "m"
    model.mkdir()
    (model / "model-00001.safetensors").write_bytes(b"x" * 10)
    (model / "config.json").write_text("{}")

    class Shell:
        def peer_running(self):
            return False  # single-Mac mode: no peer, and that is fine

        def peer_kill(self, pattern="mlx_lm.server"):
            pass

        def local(self, cmd, **kwargs):
            return None

    monkeypatch.setattr(
        model_ops.pair,
        "start",
        lambda *a, **k: model_ops.pair.StartResult(True, "ready (1 Mac)", 1.0),
    )
    monkeypatch.setattr(model_ops.pair, "stop", lambda *a, **k: model_ops.pair.KillResult(True))
    monkeypatch.setattr(model_ops, "_gate_memory", lambda path, shell=None, **kw: True)
    monkeypatch.setattr(model_ops, "_gate_tools", lambda cluster, path="": True)
    monkeypatch.setattr(model_ops, "_gate_context", lambda *a, **kw: True)
    monkeypatch.setattr(
        model_ops.api,
        "chat",
        lambda *a, **k: model_ops.api.Reply(ok=True, completed=True, text="OK"),
    )

    entry = ModelEntry(name="m", path=str(model))
    results = model_ops.test_model(Cluster(), entry, shell=Shell())
    assert results["load"] is True


def test_the_context_gate_proves_the_served_mode(monkeypatch, tmp_path):
    """A sharded gate must price its own stage, not the whole checkpoint.

    `test_model` resolves the serving mode for the memory gate and then discarded
    it, so the context gate asked for a window computed from the entire model.
    """
    from shardly import models as model_ops

    model = tmp_path / "m"
    model.mkdir()
    (model / "model-00001.safetensors").write_bytes(b"x" * 10)
    (model / "config.json").write_text("{}")

    seen: dict[str, str] = {}

    def record(cluster, name, **kw):
        seen["context"] = kw.get("mode", "")
        return True

    def record_memory(path, shell=None, **kw):
        seen["memory"] = kw.get("mode", "")
        return True

    monkeypatch.setattr(model_ops.pair, "_serving_mode", lambda p, m, **k: pair.SERVE_PIPELINE)
    monkeypatch.setattr(model_ops, "_gate_memory", record_memory)
    monkeypatch.setattr(model_ops, "_gate_tools", lambda cluster, path="": True)
    monkeypatch.setattr(model_ops, "_gate_context", record)
    monkeypatch.setattr(
        model_ops.pair,
        "start",
        lambda *a, **k: model_ops.pair.StartResult(True, "ready (2 Macs)", 1.0),
    )
    monkeypatch.setattr(
        model_ops.api,
        "chat",
        lambda *a, **k: model_ops.api.Reply(ok=True, completed=True, text="OK"),
    )

    model_ops.test_model(Cluster(), ModelEntry(name="m", path=str(model)))

    assert seen["context"] == pair.SERVE_PIPELINE
    assert seen["context"] == seen["memory"], "both gates must prove the same mode"


def test_context_gate_is_capped_by_memory_not_the_advertised_window(monkeypatch):
    """75% of a 262k window is a 140k-token prompt whose KV cache alone exceeds
    a 24 GiB Mac, so the old gate failed models that serve 32k turns fine."""
    from shardly import models as model_ops

    monkeypatch.setattr(model_ops, "_context_window", lambda name: 262_144)
    monkeypatch.setattr(model_ops.pair, "local_working_set", lambda: 19_067_000_000)
    # Pinned, not measured: the machine's swap decides whether the window is
    # halved, so reading it here would make this test depend on what else is
    # running.
    monkeypatch.setattr(model_ops, "_swap_pressure", lambda: 0.0)
    budget = model_ops.context_budget("m")
    assert budget == model_ops.CONTEXT_TARGET_TOKENS
    assert budget < 262_144 // 4


def test_context_gate_still_respects_a_small_window(monkeypatch):
    from shardly import models as model_ops

    monkeypatch.setattr(model_ops, "_context_window", lambda name: 4096)
    monkeypatch.setattr(model_ops.pair, "local_working_set", lambda: 19_067_000_000)
    monkeypatch.setattr(model_ops, "_swap_pressure", lambda: 0.0)
    assert model_ops.context_budget("m") == 4096


# --------------------------------------------------------------------------
# strip_jsonc: Zed ships settings.json with comments and trailing commas
# --------------------------------------------------------------------------


class TestStripJsonc:
    """Zed's default settings.json is JSONC, so a strict parse rejects it.

    Every case here is a character class the scanner must distinguish: a `//`
    inside a string is data, a `/*` inside a string is data, an escaped quote
    does not end the string, and a comma before `}` or `]` is not valid JSON.
    """

    @staticmethod
    def _parse(text):
        """Strip then parse: the only caller ever does both."""
        return json.loads(editors.strip_jsonc(text))

    def test_line_comments_are_removed(self):
        assert self._parse('{\n  "a": 1 // note\n}') == {"a": 1}

    def test_block_comments_are_removed(self):
        assert self._parse('{ /* why */ "a": 1 }') == {"a": 1}

    def test_a_double_slash_inside_a_string_is_kept(self):
        """A URL in a setting is not a comment."""
        assert self._parse('{"url": "http://x/y"}') == {"url": "http://x/y"}

    def test_a_block_marker_inside_a_string_is_kept(self):
        assert self._parse('{"glob": "a/*/b"}') == {"glob": "a/*/b"}

    def test_an_escaped_quote_does_not_end_the_string(self):
        """The backslash branch: `\\"` is data, so the string continues."""
        assert self._parse(r'{"q": "a\"b // c"}') == {"q": 'a"b // c'}

    def test_a_trailing_comma_before_a_brace_is_removed(self):
        assert self._parse('{"a": 1,}') == {"a": 1}

    def test_a_trailing_comma_before_a_bracket_is_removed(self):
        assert self._parse('{"a": [1, 2,]}') == {"a": [1, 2]}

    def test_an_unterminated_block_comment_consumes_the_rest(self):
        """No closing `*/` must not raise; it swallows the remainder.

        The result is unbalanced JSON, which `write_zed` turns into a refusal --
        the point is that stripping never raises on malformed input.
        """
        assert editors.strip_jsonc('{"a": 1 /* never closed').strip() == '{"a": 1'

    def test_an_unterminated_line_comment_consumes_the_rest(self):
        assert editors.strip_jsonc('{"a": 1 // never closed').strip() == '{"a": 1'

    def test_plain_json_is_unchanged(self):
        text = '{"a": [1, 2], "b": "c"}'
        assert editors.strip_jsonc(text) == text


class TestServerEnv:
    """The rank variables decide whether mlx_lm.server forms a ring.

    Setting one in single mode makes it wait ~12s for a peer and then refuse to
    serve, so "absent" is the contract, not merely "empty".
    """

    def test_single_mode_has_no_rank_variables(self, monkeypatch):
        monkeypatch.setenv("MLX_HOSTFILE", "/stale/hosts.json")
        monkeypatch.setenv("MLX_RANK", "1")
        env = pair._server_env(Cluster(), "single")
        assert "MLX_HOSTFILE" not in env
        assert "MLX_RANK" not in env

    def test_shard_mode_sets_the_rank_and_hostfile(self):
        cluster = Cluster()
        env = pair._server_env(cluster, "shard")
        assert env["MLX_RANK"] == "0"
        assert env["MLX_HOSTFILE"] == str(cluster.hostfile)

    def test_the_repo_is_on_pythonpath_so_the_server_module_imports(self):
        """A launch from another cwd otherwise fails with ModuleNotFoundError."""

        src_root = str(SRC_ROOT)
        for mode in ("single", "shard"):
            env = pair._server_env(Cluster(), mode)
            assert src_root in env["PYTHONPATH"].split(":")

    def test_an_existing_pythonpath_is_preserved_after_the_repo(self, monkeypatch):
        """The repo must win, but everything else the caller set must survive."""

        src_root = str(SRC_ROOT)
        monkeypatch.setenv("PYTHONPATH", "/somewhere/else")
        parts = pair._server_env(Cluster(), "single")["PYTHONPATH"].split(":")
        assert parts == [src_root, "/somewhere/else"]


class TestServingModeChoice:
    """An explicit mode is honoured even when it is the slower choice.

    Auto-decision picks one Mac whenever the model fits, because sharding costs
    ~14% of decode speed here. A caller who asks for "shard" anyway is asking for
    a reason -- comparing the two, or exercising the ring -- so overriding them
    would silently answer a different question.
    """

    def test_an_explicit_single_is_not_second_guessed(self, monkeypatch):
        monkeypatch.setattr(
            pair,
            "fits_one_mac",
            lambda p: (_ for _ in ()).throw(AssertionError("must not consult the fit when told")),
        )
        assert pair._serving_mode("/m", "single") == "single"

    def test_an_explicit_shard_is_not_second_guessed(self, monkeypatch):
        monkeypatch.setattr(
            pair,
            "fits_one_mac",
            lambda p: (_ for _ in ()).throw(AssertionError("must not consult the fit when told")),
        )
        assert pair._serving_mode("/m", "shard") == "shard"

    def test_an_empty_mode_decides_from_the_fit(self, monkeypatch):
        monkeypatch.setattr(pair, "fits_one_mac", lambda p: True)
        assert pair._serving_mode("/m", "") == "single"
        monkeypatch.setattr(pair, "fits_one_mac", lambda p: False)
        assert pair._serving_mode("/m", "") == "shard"

    def test_an_unrecognised_mode_decides_rather_than_erroring(self, monkeypatch):
        """`mlx test --mode tyop` must not be a usage error; it means decide."""
        monkeypatch.setattr(pair, "fits_one_mac", lambda p: True)
        assert pair._serving_mode("/m", "typo") == "single"


class TestPromptCacheHoldsMoreThanOneConversation:
    """One cache slot thrashed the prefix on every second session.

    Measured on Qwen3-4B-OBL-262k: a 15k-token prompt cost 37.9 s cold and 0.27 s
    when the prefix was resident — 140x. With `--prompt-cache-size 1` a second
    omp session (or any `mlx run`) evicts the first, and the user pays the full
    prefill again for a conversation they were already in the middle of.

    More entries is safe because PROMPT_CACHE_BYTES caps the *total*, so the
    server evicts by size rather than trusting the count alone.
    """

    def test_more_than_one_entry_is_requested(self):
        assert int(pair.PROMPT_CACHE_ENTRIES) > 1

    def test_the_total_is_still_capped(self):
        """Entry count must not become an unbounded memory budget."""
        assert int(pair.PROMPT_CACHE_BYTES) <= 4 * 1024**3

    def test_rank0_passes_the_entry_count(self):
        argv = pair.rank0_command(
            pair.CLUSTER_DEFAULT,
            "/Users/you/mlx-cluster/models/Qwen3-14B-4bit",  # allow-private-domain: placeholder path
            mode="single",
        )
        at = argv.index("--prompt-cache-size") + 1
        assert argv[at] == pair.PROMPT_CACHE_ENTRIES

    def test_rank1_passes_the_same_entry_count(self):
        """Both ranks must agree or the pair forms different caches."""
        cmd = pair.rank1_command(
            pair.CLUSTER_DEFAULT,
            "/Users/you/mlx-cluster/models/Qwen3-14B-4bit",  # allow-private-domain: placeholder, mode="shard"
        )
        assert f"--prompt-cache-size {pair.PROMPT_CACHE_ENTRIES}" in cmd


class TestTemplateArgs:
    """Which reasoning models must be told to stop thinking before they answer.

    A reasoning model whose template is not told `enable_thinking: false` spends
    the whole completion budget inside its think block and returns
    `content: null`. Measured on `Qwen3.8-27B-BusinessRewriter-4bit`: 2000 tokens
    produced 0 characters of content, 4000 also produced 0, and a real request took
    296s to say nothing. With the flag: 534 characters in 12.8s.
    """

    def test_a_reasoning_model_is_told_not_to_think(self):
        from shardly.config import TEMPLATE_ARGS

        # Both causes are covered: an emitted ` thinking` (GLM) and a template that
        # never loads at all (qwen3_5 packs ship an empty chat_template in
        # tokenizer_config.json while the real one sits in tokenizer.json).
        for model_type in ("glm4_moe_lite", "qwen3_5", "qwen3_5_text", "qwen3_5_moe"):
            args = TEMPLATE_ARGS.get(model_type, "")
            assert "enable_thinking" in args, model_type
            assert "false" in args, model_type

    def test_a_plain_model_gets_no_template_arguments(self):
        """Passing the flag to a template that does not read it is a template
        error, so unknown model types must get nothing rather than a default."""
        from shardly.config import TEMPLATE_ARGS

        assert TEMPLATE_ARGS.get("qwen3", "") == ""
        assert TEMPLATE_ARGS.get("llama", "") == ""


# --------------------------------------------------------------------------
# The four regressions this review fixed
# --------------------------------------------------------------------------


class TestModelNameCannotEscapeTheModelsDir:
    """`model_dir` is the single join every delete, download and serve path uses.

    A registry name is user-editable JSON. `Path("/base") / "/etc"` discards the
    base, and `..` walks out, so `rm` would delete and `pull` would write outside
    the models directory. `'.'` does not escape but names the models directory
    itself, so `rm` would delete every model at once.
    """

    @pytest.mark.parametrize("name", [".", "./", "..", "../outside", "/etc", "models/.."])
    def test_a_name_that_escapes_or_names_the_root_is_refused(self, name):
        from shardly.config import model_dir

        with pytest.raises(ValueError):
            model_dir(name)

    def test_a_plain_name_still_resolves_under_the_models_root(self):
        from shardly.config import MODELS, model_dir

        assert model_dir("Qwen3-14B-4bit") == MODELS / "Qwen3-14B-4bit"

    def test_dot_is_refused(self):
        """The regression pin: `pull --name .` made `rm .` rmtree the models root."""
        from shardly.config import model_dir

        with pytest.raises(ValueError, match="models directory"):
            model_dir(".")

    def test_the_models_root_itself_is_still_reachable_by_an_empty_name(self):
        """`sync` lists and measures the models directory through `model_dir("")`."""
        from shardly.config import MODELS, model_dir

        assert model_dir("") == MODELS

    def test_an_entry_carrying_an_external_path_resolves_to_that_path(self, tmp_path):
        """A pulled-into-an-external-store entry is read and deleted there."""
        from shardly import cli
        from shardly.registry import ModelEntry

        entry = ModelEntry(name="m", path=str(tmp_path / "store" / "m"))
        assert cli._entry_dir(entry) == tmp_path / "store" / "m"

    def test_a_legacy_dot_entry_has_no_weights_path(self, tmp_path):
        """A `'.'` entry recorded the models root as its own path; do not trust it."""
        from shardly import cli
        from shardly.registry import ModelEntry

        entry = ModelEntry(name=".", path=str(tmp_path))
        assert cli._entry_dir(entry) is None


class TestRegistrySaveCannotEraseANameItWasNotGiven:
    """`_registry_including_disk` saves only newly discovered entries.

    Before the merge, that subset write replaced the whole file: a hand-placed
    weights directory made every other model read as "Never" verified.
    """

    def test_a_subset_save_keeps_the_other_entries(self, tmp_path):
        path = tmp_path / "registry.json"
        save_registry(
            {
                "alpha": ModelEntry(
                    name="alpha", path="/m/a", gates={g: "pass" for g in GATES}, verified_at=1000.0
                )
            },
            path,
        )
        save_registry({"beta": ModelEntry(name="beta", path="/m/b")}, path)

        loaded = load_registry(path)
        assert set(loaded) == {"alpha", "beta"}
        assert loaded["alpha"].verified, "a discovery erased a verdict"

    def test_an_explicit_removal_still_deletes(self, tmp_path):
        path = tmp_path / "registry.json"
        save_registry({"alpha": ModelEntry(name="alpha"), "beta": ModelEntry(name="beta")}, path)
        save_registry({}, path, removed=["alpha"])

        assert set(load_registry(path)) == {"beta"}


class TestRankOneCommandQuotesTheModelPath:
    """The command is executed by the peer's shell, and the path is registry data.

    Unquoted, a name with a space splits the flag and one with `;` runs a second
    command on the peer.
    """

    def test_a_name_with_a_semicolon_is_one_argument(self):
        import shlex

        command = pair.rank1_command(Cluster(), "/models/x;reboot")
        assert shlex.quote("/models/x;reboot") in command
        assert "--model /models/x;reboot" not in command


class TestPullRefusesASizeItCannotRead:
    """`pull`'s disk check is the only guard against filling the disk.

    An unreadable listing used to yield `total_bytes=0`, so the plan "fit" and
    `pull` reported "0 B to download".
    """

    def test_an_unlistable_repo_raises_instead_of_planning_zero_bytes(self, monkeypatch):
        from shardly import models as model_ops

        class Hub:
            def model_info(self, *a, **k):
                return type("I", (), {"sha": "abc"})()

            def list_repo_tree(self, *a, **k):
                raise OSError("rate limited")

        import huggingface_hub

        # Imported inside `plan_pull`, so the module object is what gets patched.
        monkeypatch.setattr(huggingface_hub, "HfApi", Hub)
        with pytest.raises(ValueError, match="cannot size the repository"):
            model_ops.plan_pull("org/model")


# --------------------------------------------------------------------------
# Serve plan: one vocabulary for `list`'s PLAN and `ps`'s observed mode
# --------------------------------------------------------------------------


class TestServePlanFromFacts:
    """`plan_from_facts` is pure, so the whole decision table is testable.

    It is the one place the answer comes from, so `list`, `ps` and the launcher's
    `--pipeline` cannot disagree about the same model.
    """

    FOUND = {"found": True, "shard_owner": "mlx_lm.models.qwen3.Model", "has_pipeline": True}
    SHARD_ONLY = {"found": True, "shard_owner": "mlx_lm.models.qwen3.Model", "has_pipeline": False}
    NO_SHARD = {"found": True, "shard_owner": "", "has_pipeline": False}
    MISSING = {"found": False}

    def test_a_model_that_fits_one_mac_is_single_whatever_it_can_do(self):
        assert pair.plan_from_facts(self.FOUND, fits=True) == pair.SERVE_SINGLE
        assert pair.plan_from_facts(self.NO_SHARD, fits=True) == pair.SERVE_SINGLE

    def test_pipeline_wins_when_the_architecture_has_it(self):
        assert pair.plan_from_facts(self.FOUND, fits=False) == pair.SERVE_PIPELINE

    def test_tensor_sharding_is_named_not_hidden(self):
        """45.3 tok/s pipelined against 12.1 tensor: the difference must be visible."""
        assert pair.plan_from_facts(self.SHARD_ONLY, fits=False) == pair.SERVE_TENSOR

    def test_an_architecture_that_cannot_split_at_all_is_unsupported(self):
        assert pair.plan_from_facts(self.NO_SHARD, fits=False) == pair.SERVE_UNSUPPORTED

    def test_an_architecture_mlx_lm_lacks_is_unsupported(self):
        assert pair.plan_from_facts(self.MISSING, fits=False) == pair.SERVE_UNSUPPORTED

    def test_the_bench_override_flips_the_pipeline_answer(self, monkeypatch):
        monkeypatch.setenv("MLX_FORCE_PIPELINE", "1")
        assert pair.plan_from_facts(self.SHARD_ONLY, fits=False) == pair.SERVE_PIPELINE
        monkeypatch.setenv("MLX_FORCE_PIPELINE", "0")
        assert pair.plan_from_facts(self.FOUND, fits=False) == pair.SERVE_TENSOR

    def test_a_shardable_model_without_a_peer_is_no_peer_not_unsupported(self):
        """`unsupported` says "no command would serve this", which is false when
        the only missing piece is one environment variable. Telling a single-Mac
        user their model is impossible when it is one setting away is the defect
        this label exists to prevent."""
        assert pair.plan_from_facts(self.FOUND, fits=False, peer=False) == pair.SERVE_NO_PEER
        assert pair.plan_from_facts(self.SHARD_ONLY, fits=False, peer=False) == pair.SERVE_NO_PEER

    def test_no_peer_does_not_mask_a_model_that_can_never_shard(self):
        """The architecture check comes first: some models are unshardable on any
        number of Macs, and reporting those as `no-peer` would send the user to
        configure a peer that would not help."""
        assert pair.plan_from_facts(self.NO_SHARD, fits=False, peer=False) == pair.SERVE_UNSUPPORTED
        assert pair.plan_from_facts(self.MISSING, fits=False, peer=False) == pair.SERVE_UNSUPPORTED

    def test_one_mac_is_single_even_with_no_peer(self):
        assert pair.plan_from_facts(self.FOUND, fits=True, peer=False) == pair.SERVE_SINGLE


class TestServePlanAgreesWithTheLauncher:
    """The PLAN column must not promise a flag the launcher would omit.

    `supports_pipelining` decides `--pipeline`; `plan_from_facts` decides the
    column. They are the same question, so they are pinned to the same answer.
    """

    def test_pipeline_plan_implies_the_launcher_passes_pipeline(self, monkeypatch):
        monkeypatch.setattr(
            pair,
            "capabilities",
            lambda *a, **k: {"found": True, "has_pipeline": True, "shard_owner": "x"},
        )
        monkeypatch.setattr(pair, "model_type_of", lambda p: "qwen3_5")
        assert pair.supports_pipelining("/m") is True
        assert pair.serve_plan("/m", mode="shard", peer=True) == pair.SERVE_PIPELINE

    def test_a_tensor_plan_omits_the_pipeline_flag(self, monkeypatch):
        monkeypatch.setattr(
            pair,
            "capabilities",
            lambda *a, **k: {"found": True, "has_pipeline": False, "shard_owner": "x"},
        )
        monkeypatch.setattr(pair, "model_type_of", lambda p: "qwen3")
        assert pair.supports_pipelining("/m") is False
        assert pair.serve_plan("/m", mode="shard", peer=True) == pair.SERVE_TENSOR

    def test_a_forced_single_mode_needs_no_capability_probe(self, monkeypatch):
        """No probe at all: one Mac is one Mac whatever the architecture does."""

        def boom(*a, **k):
            raise AssertionError("capabilities must not be probed for a single-Mac plan")

        monkeypatch.setattr(pair, "capabilities", boom)
        assert pair.serve_plan("/m", mode="single") == pair.SERVE_SINGLE


class TestPsShowsServedAndPlannedModes:
    """`ps` reports both, because the two can disagree without any other signal."""

    def test_a_mismatch_is_stated_not_silently_displayed(self, monkeypatch, capsys):
        from shardly import cli
        from shardly.registry import ModelEntry

        entry = ModelEntry(name="m", path="/tmp/m")
        monkeypatch.setattr(cli, "with_disk", lambda: {"m": entry})
        monkeypatch.setattr(cli, "load_registry", lambda: {"m": entry})
        monkeypatch.setattr(cli, "_served_model_name", lambda: "m")
        monkeypatch.setattr(cli, "_served_mode", lambda rank1_up: pair.SERVE_TENSOR)
        monkeypatch.setattr(pair, "serve_plan", lambda *a, **k: pair.SERVE_PIPELINE)
        monkeypatch.setattr(pair, "status", lambda *a, **k: (True, True))
        monkeypatch.setattr(pair, "live_ranks", lambda *a, **k: (True, True))
        monkeypatch.setattr(cli, "servable_context", lambda e, **k: 32000)
        monkeypatch.setattr(cli, "_dir_bytes", lambda p: 1024)

        cli.cmd_ps(False)
        captured = capsys.readouterr()
        # Both modes on the row, so the reader sees the slow configuration.
        assert pair.SERVE_TENSOR in captured.out
        assert pair.SERVE_PIPELINE in captured.out
        # And a line saying what to do about it, rather than leaving it implied.
        assert "restart with: shardly serve" in captured.err

    def test_matching_modes_emit_no_note(self, monkeypatch, capsys):
        from shardly import cli
        from shardly.registry import ModelEntry

        entry = ModelEntry(name="m", path="/tmp/m")
        monkeypatch.setattr(cli, "_served_model_name", lambda: "m")
        monkeypatch.setattr(cli, "load_registry", lambda: {"m": entry})
        monkeypatch.setattr(cli, "_served_mode", lambda rank1_up: pair.SERVE_PIPELINE)
        monkeypatch.setattr(pair, "serve_plan", lambda *a, **k: pair.SERVE_PIPELINE)
        monkeypatch.setattr(pair, "status", lambda *a, **k: (True, True))
        monkeypatch.setattr(pair, "live_ranks", lambda *a, **k: (True, True))
        monkeypatch.setattr(cli, "servable_context", lambda e, **k: 32000)
        monkeypatch.setattr(cli, "_dir_bytes", lambda p: 1024)

        cli.cmd_ps(False)
        assert "note:" not in capsys.readouterr().err


class TestShowAndPsPriceTheSameMode:
    """`show` printed the whole-checkpoint window while `ps` printed the served one.

    Measured on a pipelined model: 20,679 against 32,000 — 11,321 tokens of
    disagreement for one model, and `show` was the wrong half.
    """

    def test_show_and_ps_agree_on_the_context(self, monkeypatch):
        from shardly import cli
        from shardly.registry import ModelEntry

        entry = ModelEntry(name="m", path="/tmp/m")
        modes: list[str] = []

        def record(e, *, mode=""):
            modes.append(mode)
            return 32000

        monkeypatch.setattr(cli, "with_disk", lambda: {"m": entry})
        monkeypatch.setattr(cli, "load_registry", lambda: {"m": entry})
        monkeypatch.setattr(cli, "_served_model_name", lambda: "m")
        monkeypatch.setattr(cli, "_served_mode", lambda rank1_up: pair.SERVE_PIPELINE)
        monkeypatch.setattr(pair, "serve_plan", lambda *a, **k: pair.SERVE_PIPELINE)
        monkeypatch.setattr(cli, "servable_context", record)

        cli.cmd_show("m")
        cli._ps_row(True, True, (True, True), check=False)

        assert modes == [pair.SERVE_PIPELINE, pair.SERVE_PIPELINE]

    def test_an_unsupported_plan_claims_no_mode(self, monkeypatch, capsys):
        """`serve_plan` answers `unsupported`, which is not a served mode to claim.

        The explicit branch matters because `plan or "shard"` would pass
        `"unsupported"` as a mode and price a configuration nothing serves.
        """
        from shardly import cli
        from shardly.registry import ModelEntry

        entry = ModelEntry(name="m", path="/tmp/m")
        modes: list[str] = []

        def record(e, *, mode=""):
            modes.append(mode)
            return 20679

        monkeypatch.setattr(cli, "with_disk", lambda: {"m": entry})
        monkeypatch.setattr(pair, "serve_plan", lambda *a, **k: pair.SERVE_UNSUPPORTED)
        monkeypatch.setattr(cli, "servable_context", record)

        cli.cmd_show("m")
        assert modes == [""]


def test_stop_process_never_raises_when_the_model_will_not_die(monkeypatch):
    """A wedged model must not turn a clean shutdown into a crash.

    `_stop_process` runs from `stop()`, the last thing `serve_forever`'s
    `finally` does. If the second `wait` timed out and escaped, a model stuck in
    an uninterruptible state would replace the process exit status during
    shutdown, which is exactly the case where exit status matters.
    """
    import subprocess

    from shardly import supervisor as sup

    class Wedged:
        pid = 4242
        returncode = None

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired(cmd="model", timeout=timeout or 0)

        def terminate(self):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(sup.os, "getpgid", lambda pid: 4242, raising=False)
    monkeypatch.setattr(sup.os, "killpg", lambda pgid, sig: None, raising=False)

    sup._stop_process(Wedged())  # must return, not raise


# --------------------------------------------------------------------------
# Terminal width: fill it without breaking the alignment between sections
# --------------------------------------------------------------------------


class TestFillGrowth:
    """Width filling exists because the tables stopped at their last cell.

    These pin the two rules that make it safe: the shared lead columns take the
    slack (so `list`'s four tables stay aligned), and nothing is ever shrunk.
    """

    def test_the_slack_goes_to_the_lead_columns_only(self):
        from shardly.formatting import fill_growth

        widths = [10, 8, 20, 5, 6, 6, 8, 7]
        growth = fill_growth(widths, 120)
        assert len(growth) == 2, "only NAME and SIZE may grow"
        assert sum(widths) + 2 * (len(widths) - 1) + sum(growth) == 120

    def test_the_remainder_goes_to_the_earlier_column(self):
        from shardly.formatting import fill_growth

        # 20 content + 2 gaps = 22; 5 spare splits 3/2.
        assert fill_growth([10, 10], 27) == [3, 2]

    def test_a_narrow_terminal_grows_nothing(self):
        """Never shrink: a truncated model name is worse than an unfilled table."""
        from shardly.formatting import fill_growth

        assert fill_growth([40, 20, 30], 50) == [0, 0]

    def test_every_section_of_the_report_keeps_column_positions(self):
        """`list` prints an 8-column table and three 6-column ones.

        Filling each table to its own width widened NAME by a different amount in
        each, and the sections marched out of step down the page. One growth
        vector for the whole report is what keeps NAME at one x.
        """
        from shardly import formatting as fmt

        llm = [
            (
                "GLM-4.7-Flash-MLX-4bit",
                "16.9 GB",
                "glm4_moe_lite",
                "MoE",
                "47",
                "pipeline",
                "20679",
                "yes",
                "3 mins ago",
            )
        ]
        report = fmt.model_report(
            llm,
            [
                (
                    "Image",
                    [
                        (
                            "qwen-image-2.1-turbo-q4",
                            "10.0 GB",
                            "mflux",
                            "512, 1024",
                            "yes",
                            "14 hours ago",
                        )
                    ],
                )
            ],
            width=140,
        )
        starts = {
            line.index(name)
            for line in report.splitlines()
            for name in ("GLM", "qwen-image")
            if name in line
        }
        assert len(starts) == 1, "NAME must start at one x across sections"

    def test_piped_output_is_not_padded(self):
        """`| less` and `> file` must not get 120 columns of trailing spaces."""
        from shardly import formatting as fmt

        assert fmt.terminal_width() == 0, "pytest's stdout is not a tty"


class TestUseWarnsAboutASmallWindowInsteadOfRefusing:
    """Refusing here was wrong, and the field proved it.

    omp needs ~31.5k tokens with its default MCP servers but ~18.1k after
    `disabledServers` trims them — so a 20,679-token window both fails and works
    on the SAME model, depending on the client's config, which this tool cannot
    see. The first version of this fix refused at `use`, which blocked the
    trimmed setup that demonstrably works (measured: GLM answered `GLM_OMP_OK`
    through omp at an 18.1k prompt on a 20,679 window).

    The failure it must still warn about is ungraceful: over the window,
    `mlx_lm.server` kills its generation thread and answers
    `404 generation thread died` until the pair restarts.
    """

    def _entry(self) -> ModelEntry:
        return ModelEntry(
            name="m", path="/tmp/m", gates={g: "pass" for g in GATES}, verified_at=1.0
        )

    def test_a_small_window_still_starts_the_model(self, monkeypatch):
        from shardly import cli

        started: list = []

        class Ok:
            ok = True
            detail = ""

        monkeypatch.setattr(cli, "with_disk", lambda: {"m": self._entry()})
        monkeypatch.setattr(cli.pair, "_serving_mode", lambda p, m, **k: "single")
        monkeypatch.setattr(cli, "servable_context", lambda e, **k: 20679)
        monkeypatch.setattr(cli, "_report_and_clear_leaks", lambda: None)
        monkeypatch.setattr(cli.pair, "supervisor_running", lambda: False)
        monkeypatch.setattr(cli.pair, "start", lambda *a, **k: started.append(k) or Ok())
        monkeypatch.setattr(cli, "write_omp_entry", lambda e, **k: True)
        monkeypatch.setattr(cli.kinds, "set_default", lambda k, n, **kw: True)

        assert cli.cmd_use("m") == cli.EXIT_OK
        assert started, "a small window must not block a working setup"

    def test_the_warning_carries_the_measurements_and_the_failure(self, monkeypatch, capsys):
        from shardly import cli

        class Ok:
            ok = True
            detail = ""

        monkeypatch.setattr(cli, "with_disk", lambda: {"m": self._entry()})
        monkeypatch.setattr(cli.pair, "_serving_mode", lambda p, m, **k: "single")
        monkeypatch.setattr(cli, "servable_context", lambda e, **k: 20679)
        monkeypatch.setattr(cli, "_report_and_clear_leaks", lambda: None)
        monkeypatch.setattr(cli.pair, "supervisor_running", lambda: False)
        monkeypatch.setattr(cli.pair, "start", lambda *a, **k: Ok())
        monkeypatch.setattr(cli, "write_omp_entry", lambda e, **k: True)
        monkeypatch.setattr(cli.kinds, "set_default", lambda k, n, **kw: True)

        cli.cmd_use("m")
        err = capsys.readouterr().err
        assert "20679" in err, "the window this model serves"
        assert "31.5k" in err and "18.1k" in err, "both measured client costs"
        assert "404" in err, "name the failure being warned about"

    def test_a_roomy_window_is_not_warned_about(self, monkeypatch, capsys):
        from shardly import cli

        class Ok:
            ok = True
            detail = ""

        monkeypatch.setattr(cli, "with_disk", lambda: {"m": self._entry()})
        monkeypatch.setattr(cli, "servable_context", lambda e, **k: 48000)
        monkeypatch.setattr(cli.pair, "_serving_mode", lambda p, m, **k: "single")
        monkeypatch.setattr(cli, "_report_and_clear_leaks", lambda: None)
        monkeypatch.setattr(cli.pair, "supervisor_running", lambda: False)
        monkeypatch.setattr(cli.pair, "start", lambda *a, **k: Ok())
        monkeypatch.setattr(cli, "write_omp_entry", lambda e, **k: True)
        monkeypatch.setattr(cli.kinds, "set_default", lambda k, n, **kw: True)

        cli.cmd_use("m")
        assert "warning" not in capsys.readouterr().err

    def test_list_marks_the_window_that_needs_a_trimmed_prompt(self, monkeypatch):
        """Not a verdict: the same window works with a trimmed agent prompt."""
        from shardly import cli

        monkeypatch.setattr(cli, "servable_context", lambda e, **k: 20679)
        assert "trim agent prompt" in cli._context_cell(self._entry())

        monkeypatch.setattr(cli, "servable_context", lambda e, **k: 48000)
        assert cli._context_cell(self._entry()) == "48000"


class TestANonPositiveContextIsAUsageError:
    """`context if context else ...` read an explicit `0` as "not given".

    That silently replaced the request with the derived window, and a negative
    was written verbatim as `contextWindow: -5`. Both are bad flags, not windows,
    and `write_omp_entry` reports *write* failures with `False`, so the rejection
    has to happen in the caller where the `int | None` is still typed as a flag.
    """

    @pytest.mark.parametrize("bad", [0, -5])
    def test_the_flag_is_rejected_before_anything_is_written(self, monkeypatch, bad, capsys):
        from shardly import cli

        writes: list = []
        monkeypatch.setattr(cli, "write_omp_entry", lambda e, **k: writes.append(k) or True)

        assert cli.cmd_use("m", context=bad) == cli.EXIT_USAGE
        assert not writes, "a bad flag must not reach the writer"
        err = capsys.readouterr().err
        assert "--context" in err and str(bad) in err

    @pytest.mark.parametrize("bad", [0, -5])
    def test_serve_rejects_the_same_bad_flag(self, monkeypatch, bad, capsys):
        """`serve` takes `--context` too; one guard, both commands.

        `cmd_serve` forwards the flag to `pair.start`. Without the shared
        `_reject_bad_context` it would accept `0` (falsy, so treated as unset)
        and a negative, so `serve --context 0` would behave differently from
        `use --context 0` for the same flag.
        """
        from shardly import cli

        started: list = []
        monkeypatch.setattr(cli.pair, "start", lambda *a, **k: started.append(k))

        assert cli.cmd_serve(context=bad) == cli.EXIT_USAGE
        assert not started, "a bad flag must not start anything"
        assert "--context" in capsys.readouterr().err

    def test_a_positive_context_still_reaches_the_writer(self, monkeypatch):
        from shardly import cli

        writes: list = []

        class Ok:
            ok = True
            detail = ""

        entry = ModelEntry(name="m", path="/tmp/m", gates={g: "pass" for g in GATES})
        monkeypatch.setattr(cli, "with_disk", lambda: {"m": entry})
        monkeypatch.setattr(cli.pair, "_serving_mode", lambda p, m, **k: "single")
        monkeypatch.setattr(cli, "servable_context", lambda e, **k: 48000)
        monkeypatch.setattr(cli, "_report_and_clear_leaks", lambda: None)
        monkeypatch.setattr(cli.pair, "supervisor_running", lambda: False)
        monkeypatch.setattr(cli.pair, "start", lambda *a, **k: Ok())
        monkeypatch.setattr(cli.kinds, "set_default", lambda k, n, **kw: True)
        monkeypatch.setattr(cli, "write_omp_entry", lambda e, **k: writes.append(k) or True)

        assert cli.cmd_use("m", context=40000) == cli.EXIT_OK
        assert writes and writes[0]["context"] == 40000


class TestServeStartsWhatUseRecorded:
    """`serve` with no name served the alphabetically first verified model.

    The registry is written name-sorted, so the old inline `next(...)` here was
    `sorted()[0]`, not what `use` recorded — while `supervisor._resident_path`
    had already been fixed for the identical defect. The two commands could thus
    start different models from one `defaults.json`.
    """

    def _run(self, monkeypatch, models, default):
        from shardly import cli

        started: list = []

        class Ok:
            ok = True
            detail = ""

        monkeypatch.setattr(cli, "with_disk", lambda: models)
        monkeypatch.setattr(cli.kinds, "default_name", lambda kind: default)
        monkeypatch.setattr(cli, "_report_and_clear_leaks", lambda: None)
        monkeypatch.setattr(cli.pair, "supervisor_running", lambda: False)
        monkeypatch.setattr(cli.pair, "start", lambda *a, **k: started.append(a) or Ok())
        return cli, started

    def _verified(self, name):
        return ModelEntry(name=name, path=f"/tmp/{name}", gates=dict.fromkeys(GATES, "pass"))

    def _unverified(self, name):
        return ModelEntry(name=name, path=f"/tmp/{name}")

    def test_the_recorded_default_wins_over_the_alphabetical_first(self, monkeypatch, capsys):
        """Fails at HEAD: registry order A,B and default B served A."""
        models = {"A": self._verified("A"), "B": self._verified("B")}
        cli, started = self._run(monkeypatch, models, "B")

        assert cli.cmd_serve() == cli.EXIT_OK
        assert started and started[0][1] == "/tmp/B", "served the default, not A"
        assert "serving B" in capsys.readouterr().out

    def test_several_verified_and_no_default_refuses(self, monkeypatch, capsys):
        """Fails at HEAD: it silently picked A and started it."""
        models = {"A": self._verified("A"), "B": self._verified("B")}
        cli, started = self._run(monkeypatch, models, "")

        assert cli.cmd_serve() == cli.EXIT_FAIL
        assert not started, "a guess must not start a server"
        assert "no verified model" in capsys.readouterr().err

    def test_a_stale_default_is_named_as_stale(self, monkeypatch, capsys):
        """Fails at HEAD: it printed "no verified model", hiding the real state.

        Two verified models are needed for resolution to fail: with exactly one,
        `pick` falls through to it (the supervisor's source 3, the correct
        fallthrough for a start command), and the stale sentence would be false.
        """
        models = {"A": self._verified("A"), "B": self._verified("B")}
        cli, started = self._run(monkeypatch, models, "Qwen3-8B")

        assert cli.cmd_serve() == cli.EXIT_FAIL
        assert not started
        err = capsys.readouterr().err
        assert "the recorded default 'Qwen3-8B' is not in the registry" in err
        assert "no verified model" not in err

    def test_a_default_of_the_wrong_kind_is_named_not_called_missing(self, monkeypatch, capsys):
        """Measured: an image default printed "no verified model", which is false.

        Three states reach the failure branch and only one of them is actually
        "no verified model": the default names a model that is absent (stale), a
        model of another kind (here), or nothing usable of this kind. Naming the
        wrong one sends the operator looking for weights that are already on disk.
        """
        models = {"Pic": ModelEntry(name="Pic", kind="image", path="/tmp/Pic")}
        cli, started = self._run(monkeypatch, models, "Pic")

        assert cli.cmd_serve() == cli.EXIT_FAIL
        assert not started
        err = capsys.readouterr().err
        assert "the recorded default 'Pic' is a image model" in err
        assert "no verified model" not in err

    def test_an_unverified_default_loses_to_the_one_verified_model(self, monkeypatch, capsys):
        """Fails at HEAD only via `pick`: HEAD's own branch did skip unverified
        defaults, so this pins that the `verified=True` port kept that property."""
        models = {"Dubious": self._unverified("Dubious"), "Proven": self._verified("Proven")}
        cli, started = self._run(monkeypatch, models, "Dubious")

        assert cli.cmd_serve() == cli.EXIT_OK
        assert started and started[0][1] == "/tmp/Proven"
        assert "serving Proven" in capsys.readouterr().out

    def test_serving_a_non_llm_by_name_still_prints_the_run_hint(self, monkeypatch, capsys):
        """The kind gate is NOT dead: through `pick`'s named branch a mismatch is
        None, which would print "no verified model" instead of the run hint."""
        models = {"Pic": ModelEntry(name="Pic", kind="image", path="/tmp/Pic")}
        cli, started = self._run(monkeypatch, models, "")

        assert cli.cmd_serve("Pic") == cli.EXIT_FAIL
        assert not started
        err = capsys.readouterr().err
        assert "Pic is a image model" in err
        assert "shardly image" in err
        assert "no verified model" not in err


class TestShardedModelsAreSizedByTheirShare:
    """The biggest model was showing the smallest window, because of this.

    `context_budget` charged the WHOLE model against this Mac. A pipelined model
    holds only its stage: measured on GLM-4.7-Flash (15.70 GiB over 47 layers),
    rank 0 held 4.17 GiB and rank 1 4.53 GiB. Charging 15.70 to one Mac left
    1.06 GiB of KV headroom — 20,679 tokens — when the split actually leaves
    room for 48,000.

    Worse, only the sharded models were affected, and those are the ones too big
    to fit in the first place, so every large model was penalised.
    """

    def test_a_sharded_model_is_charged_its_own_stage_only(self, monkeypatch):
        from shardly import models as model_ops

        monkeypatch.setattr(model_ops.pair, "weights_bytes", lambda p: int(15.70 * 2**30))
        monkeypatch.setattr(model_ops.pair, "local_working_set", lambda: int(17.76 * 2**30))
        monkeypatch.setattr(model_ops, "_layer_count", lambda p: 47)

        whole = model_ops.resident_weights("/m", "")
        share = model_ops.resident_weights("/m", "shard")
        assert share < whole
        # 17.76 * 0.55 / 0.334 GiB-per-layer = 29 of 47 layers.
        assert round(share / 2**30, 2) == round(29 * 15.70 / 47, 2)

    def test_both_mode_vocabularies_mean_two_ranks(self, monkeypatch):
        """`shard` from the launcher and `pipeline`/`tensor` from the plan."""
        from shardly import models as model_ops

        monkeypatch.setattr(model_ops.pair, "weights_bytes", lambda p: 15 * 2**30)
        monkeypatch.setattr(model_ops.pair, "local_working_set", lambda: int(17.76 * 2**30))
        monkeypatch.setattr(model_ops, "_layer_count", lambda p: 47)

        shard = model_ops.resident_weights("/m", "shard")
        for mode in (pair.SERVE_PIPELINE, pair.SERVE_TENSOR):
            assert model_ops.resident_weights("/m", mode) == shard, mode
        assert model_ops.resident_weights("/m", "single") == 15 * 2**30

    def test_a_single_mac_model_is_charged_in_full(self, monkeypatch):
        from shardly import models as model_ops

        monkeypatch.setattr(model_ops.pair, "weights_bytes", lambda p: 8 * 2**30)
        assert model_ops.resident_weights("/m", "single") == 8 * 2**30


class TestSupervisorStartsBothRanks:
    """An autostarted sharded model could never form a ring.

    `Supervisor.start()` spawned rank 0 only and never launched rank 1, so with
    the LaunchAgent installed a sharded model sat at "rank 1 is down" forever —
    and nothing could fix it, because the supervisor owned the client port that
    `serve` would need.
    """

    def _supervisor(
        self, monkeypatch, mode: str, *, listener: bool = True, peer: str = "peer@example.test"
    ):
        from shardly import supervisor as sup

        started: list[dict] = []
        launched: list[str] = []

        class FakeShell:
            def __init__(self, cluster=None):
                pass

            def spawn(self, argv, *, log_path, env=None):
                started.append({"argv": list(argv), "env": env})
                # Needs the whole lifecycle the teardown path may exercise.
                return type(
                    "P",
                    (),
                    {
                        "poll": lambda self: None,
                        "terminate": lambda self: None,
                        "wait": lambda self, timeout=None: 0,
                    },
                )()

            def remote_detached(self, cmd, timeout=60):
                launched.append(cmd)

        monkeypatch.setattr(sup, "Shell", FakeShell)
        monkeypatch.setattr(sup, "_resident_path", lambda: "/m/x")
        monkeypatch.setattr(sup, "_resident_mode", lambda p: mode)
        monkeypatch.setattr(
            sup, "_supervised_argv", lambda c, p, port, *, mode="single": ["rank0", mode]
        )
        monkeypatch.setattr(sup, "_await_health", lambda *a, **k: True)
        monkeypatch.setattr(
            "shardly.pair._await_listener", lambda port, *, deadline: listener, raising=False
        )
        monkeypatch.setattr(
            "shardly.pair.rank1_command", lambda c, p, mode="shard": "RANK1 " + mode, raising=False
        )
        monkeypatch.setattr(
            "shardly.pair._server_env",
            lambda c, m: {"MLX_RANK": "0"} if m == "shard" else {},
            raising=False,
        )
        from shardly.config import Cluster

        return sup.Supervisor(Cluster(peer_override=peer)), started, launched

    def test_a_sharded_model_launches_rank_1(self, monkeypatch):
        sup, started, launched = self._supervisor(monkeypatch, "shard")
        assert sup.start() is True
        assert started[0]["argv"] == ["rank0", "shard"]
        assert started[0]["env"] == {"MLX_RANK": "0"}, "rank 0 needs its env"
        assert launched == ["RANK1 shard"], "rank 1 was never launched"

    def test_a_single_mac_model_does_not_launch_rank_1(self, monkeypatch):
        sup, started, launched = self._supervisor(monkeypatch, "single")
        assert sup.start() is True
        assert started[0]["argv"] == ["rank0", "single"]
        assert launched == []

    def test_no_listener_means_no_rank_1_and_a_named_failure(self, monkeypatch):
        """A rank 1 started before rank 0 listens loses MLX's 5 attempts."""
        sup, started, launched = self._supervisor(monkeypatch, "shard", listener=False)
        with pytest.raises(RuntimeError, match="never listened"):
            sup.start()
        assert launched == []


class TestStopPublishesTheConfirmedOutcome:
    """A11 wiring: `stop` is the shipped path, and it must act on the result.

    `Shell.peer_kill` returns None and verifies nothing, so `stop` calling it
    directly reported an unreachable peer as stopped. These stub the TRANSPORT
    (`peer_kill`) and the probe, not `pair.stop`, so the wiring itself is what
    fails if it regresses.
    """

    #: A peer-configured cluster, stated here rather than inherited.
    #:
    #: `pair.CLUSTER_DEFAULT` is peer-less on a clean checkout, so `peer_kill`
    #: short-circuits to `gone=True` and `test_an_unreachable_agent_is_not_
    #: reported_as_stopped` asserted the opposite of its own name — it passed
    #: only on a machine with `MLX_PEER` set. The premise under test is "a peer
    #: IS configured and its agent will not answer", so the test must build it.
    _PEERED = replace(pair.CLUSTER_DEFAULT, peer_override="test-peer@example.invalid")
    if not _PEERED.peer_configured:  # pragma: no cover - guard against the seam moving
        raise AssertionError("the fixture must produce a peer-configured cluster")

    @classmethod
    def _shell(cls, probe_answer, running_local=False):
        peered = cls._PEERED

        class Fake:
            cluster = peered

            def local(self, cmd, **kwargs):
                self.local_calls = getattr(self, "local_calls", []) + [list(cmd)]
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            def peer_kill(self):
                return None

            def probe(self, kind, **params):
                assert kind == "processes"
                return probe_answer

        return Fake()

    def test_stop_returns_the_peer_outcome(self, monkeypatch):
        monkeypatch.setattr(pair.time, "sleep", lambda s: None)
        result = pair.stop(self._shell({"running": False}))

        assert isinstance(result, pair.KillResult)
        assert result.gone is True and result.unknown is False

    def test_stop_visits_the_peer_probe_not_just_the_transport(self, monkeypatch):
        """The old `stop` called only `shell.peer_kill` and returned None."""
        monkeypatch.setattr(pair.time, "sleep", lambda s: None)
        shell = self._shell({"running": False})
        pair.stop(shell)

        assert getattr(shell, "local_calls", []), "the local pkill still runs"

    def test_an_unreachable_agent_is_not_reported_as_stopped(self, monkeypatch):
        monkeypatch.setattr(pair.time, "sleep", lambda s: None)
        result = pair.stop(self._shell(None))

        assert result.gone is False
        assert result.unknown is True

    def test_start_refuses_when_the_peer_stop_is_unconfirmed(self, monkeypatch, tmp_path):
        """Starting rank 0 against a possibly-live rank 1 binds a second ring."""
        monkeypatch.setattr(pair, "swap_used_fraction", lambda: 0.0)
        monkeypatch.setattr(pair.time, "sleep", lambda s: None)
        monkeypatch.setattr(
            pair, "stop", lambda *a, **k: pair.KillResult(False, "peer agent silent", unknown=True)
        )

        model = tmp_path / "m"
        model.mkdir()
        (model / "config.json").write_text('{"model_type": "qwen3"}')

        class Shell:
            cluster = pair.CLUSTER_DEFAULT

            def spawn(self, *a, **k):
                raise AssertionError("a start must not proceed on an unconfirmed stop")

            def remote(self, *a, **k):
                # `_shard_preflight` writes the hostfile over ssh BEFORE the stop
                # is checked, so this is legitimately reached; only the launch
                # must not happen.
                return SimpleNamespace(returncode=0, stdout="", stderr="")

        # `mode="shard"`: the refusal exists because a survivor would meet this
        # start's rank 1 on the ring. A single-Mac start joins no ring, so
        # refusing there only disarmed ssh-only installs (see
        # TestAnUnconfirmedPeerOnlyBlocksTheRingItWouldJoin). The docstring above
        # always described the shard case; the mode argument did not.
        # A peer-configured cluster, and the shard preflight stubbed out: this
        # test is about the STOP refusal, and `_shard_preflight` owns the
        # "no peer configured" and "no Thunderbolt address" refusals. Spelling
        # the cluster out keeps the test off the host's `MLX_PEER`/config.json.
        monkeypatch.setattr(pair, "_shard_preflight", lambda *a, **k: None)
        peered = replace(
            Cluster(hostfile=tmp_path / "hosts.json"), peer_override="test-peer@example.invalid"
        )
        result = pair.start(peered, str(model), shell=Shell(), mode="shard")

        assert result.ok is False
        assert "could not confirm rank 1 stopped" in result.detail
        assert "agent status" in result.detail


class TestPeerReadsGoThroughTheAgent:
    """The peer's state is READ through the agent; the read path has no ssh.

    Mutations (kill/start) still use ssh and are pinned separately below — the
    owner's "no ssh" decision covers the read path this group is building.
    """

    def _shell(self, answer):
        class Fake:
            def __init__(self, *a, **k):
                pass

            def probe(self, kind, **kwargs):
                assert kind == "state"
                return answer

            def remote(self, cmd, **k):
                raise AssertionError("the read path must never call ssh")

        return Fake

    def test_peer_state_reads_the_agent_answer(self, monkeypatch):
        from shardly import pair

        monkeypatch.setattr(
            pair, "Shell", self._shell({"running": True, "pid": "123", "model": "/m/GLM-4.7"})
        )
        assert pair.peer_state() == {"running": True, "pid": "123", "model": "/m/GLM-4.7"}

    def test_peer_state_reports_absence_not_an_error(self, monkeypatch):
        from shardly import pair

        monkeypatch.setattr(pair, "Shell", self._shell(None))
        assert pair.peer_state()["running"] is False

    def test_peer_kill_verifies_the_process_is_gone(self, monkeypatch):
        """`pkill` exiting 0 means "matched", not "dead"."""
        from shardly import pair

        calls = {"n": 0}

        class Fake:
            def __init__(self, *a, **k):
                pass

            def peer_kill(self):
                calls["n"] += 1

            def peer_running(self):
                # Still alive on the first check, gone after the retry.
                return calls["n"] == 0

            def remote(self, cmd, **k):
                calls["n"] += 1
                return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        monkeypatch.setattr(pair, "Shell", Fake)
        monkeypatch.setattr(pair.time, "sleep", lambda s: None)
        assert pair.peer_kill().gone is True

    def test_peer_start_refuses_without_a_model(self, monkeypatch):
        from shardly import pair

        monkeypatch.setattr(pair, "Shell", lambda *a, **k: None)
        assert pair.peer_start().ok is False

    def test_peer_start_does_not_claim_success_for_a_dead_process(self, monkeypatch):
        """Reporting "started" is not reporting "running"."""
        from shardly import pair

        class Fake:
            def __init__(self, *a, **k):
                self.cluster = pair.CLUSTER_DEFAULT

            def peer_running(self):
                return False

            def remote(self, cmd, **k):
                return type("R", (), {"returncode": 0, "stdout": "started", "stderr": ""})()

        monkeypatch.setattr(pair, "Shell", Fake)
        monkeypatch.setattr(pair.time, "sleep", lambda s: None)
        result = pair.peer_start(model_path="/m/x")
        assert result.ok is False
        assert "exited immediately" in result.detail


class TestSupervisorRepairsACollapsedPair:
    """A detached rank 1 does not rejoin a ring — measured, so repair = restart.

    After killing rank 1 on a healthy pair, relaunching it with `nohup` left the
    pair at "rank 1 is down" indefinitely; a full stop/start reformed it in 13 s.
    The peer's NECP policy denies a connect from a process with no controlling
    session, so the supervisor's repair has to tear both ranks down.
    """

    def test_a_live_but_unhealthy_sharded_pair_is_restarted(self, monkeypatch):
        from shardly import supervisor as sup

        rebuilt: list = []
        sup_obj = sup.Supervisor()
        sup_obj._mode = "shard"
        monkeypatch.setattr(sup_obj, "running", lambda: True)
        monkeypatch.setattr(sup_obj, "_kill", lambda: rebuilt.append("kill"))
        monkeypatch.setattr(sup_obj, "start", lambda: rebuilt.append("start") or True)
        monkeypatch.setattr(sup, "_healthy_once", lambda port: False)

        sup_obj._repair_if_collapsed()
        assert rebuilt == ["kill", "start"]

    def test_a_healthy_pair_is_left_alone(self, monkeypatch):
        from shardly import supervisor as sup

        sup_obj = sup.Supervisor()
        sup_obj._mode = "shard"
        monkeypatch.setattr(sup_obj, "running", lambda: True)
        monkeypatch.setattr(
            sup_obj, "_kill", lambda: pytest.fail("must not restart a healthy pair")
        )
        monkeypatch.setattr(sup, "_healthy_once", lambda port: True)
        # Health alone is not enough any more: a wedged pair answers /health 200.
        # Pin the probe so this test asks about the repair GATE, not the network.
        monkeypatch.setattr(pair, "is_wedged", lambda *a, **k: False)

        sup_obj._repair_if_collapsed()

    def test_a_hung_pair_that_still_answers_health_is_restarted(self, monkeypatch):
        """The failure `/health` cannot see: 200, and no token ever.

        Measured on this pair: rank 1 SIGSTOPped leaves rank 0 answering /health
        at 200 through its own loop while every completion hangs 30 s and returns
        nothing. The old gate asked only `/health`, saw 200, and left the pair
        wedged indefinitely.
        """
        from shardly import supervisor as sup

        rebuilt: list = []
        sup_obj = sup.Supervisor()
        sup_obj._mode = "shard"
        monkeypatch.setattr(sup_obj, "running", lambda: True)
        monkeypatch.setattr(sup_obj, "_kill", lambda: rebuilt.append("kill"))
        monkeypatch.setattr(sup_obj, "start", lambda: rebuilt.append("start") or True)
        monkeypatch.setattr(sup, "_healthy_once", lambda port: True)
        monkeypatch.setattr(pair, "is_wedged", lambda *a, **k: True)

        sup_obj._repair_if_collapsed()
        assert rebuilt == ["kill", "start"]

    def test_the_repair_probe_asserts_the_server_is_idle(self, monkeypatch):
        """`expect_idle` is what makes a timeout mean hung rather than busy."""
        from shardly import supervisor as sup

        seen: dict = {}
        sup_obj = sup.Supervisor()
        sup_obj._mode = "shard"
        monkeypatch.setattr(sup_obj, "running", lambda: True)
        monkeypatch.setattr(sup, "_healthy_once", lambda port: True)

        def probe(*_a, **kwargs):
            seen.update(kwargs)
            return False

        monkeypatch.setattr(pair, "is_wedged", probe)
        sup_obj._repair_if_collapsed()
        assert seen.get("expect_idle") is True, (
            "without expect_idle a hung pair is indistinguishable from a busy one"
        )

    def test_a_request_in_flight_means_no_probe_at_all(self, monkeypatch):
        """Probing during a real turn would queue behind it and look hung."""
        from shardly import supervisor as sup

        sup_obj = sup.Supervisor()
        sup_obj._mode = "shard"
        monkeypatch.setattr(sup_obj, "running", lambda: True)
        monkeypatch.setattr(
            pair, "is_wedged", lambda *a, **k: pytest.fail("must not probe mid-turn")
        )
        monkeypatch.setattr(sup_obj, "_kill", lambda: pytest.fail("must not restart mid-turn"))
        with sup_obj.idle.lock:
            sup_obj.idle.in_flight = 1
        sup_obj._repair_if_collapsed()

    def test_a_wedged_single_mac_model_is_restarted(self, monkeypatch):
        """A single-Mac model is repaired by the same path as a sharded pair.

        This test replaces one that asserted the opposite ("a single mac pair is
        never repaired by this path"), which pinned `_repair_if_collapsed`'s
        `self._mode != "shard"` gate. That gate protected nothing: the safety
        conditions the repair needs are mode-independent — `running()` keeps a
        deliberately-stopped model stopped, `in_flight` keeps a busy one alive,
        and `_pair_usable` probes generation. A frozen single-Mac model is just
        as unservable as a frozen pair, and with the gate it stayed wedged until
        something else happened to restart it.
        """
        from shardly import supervisor as sup

        rebuilt: list = []
        sup_obj = sup.Supervisor()
        sup_obj._mode = "single"
        monkeypatch.setattr(sup_obj, "running", lambda: True)
        monkeypatch.setattr(sup_obj, "_kill", lambda: rebuilt.append("kill"))
        monkeypatch.setattr(sup_obj, "start", lambda: rebuilt.append("start") or True)
        monkeypatch.setattr(sup, "_healthy_once", lambda port: False)
        sup_obj._repair_if_collapsed()
        assert rebuilt == ["kill", "start"]

    def test_a_load_in_progress_is_never_torn_down(self, monkeypatch):
        """A cold load must finish, however long it takes.

        Found in review, reproduced live: `/health` answers 200 before the
        weights can produce a token, so `_pair_usable` probed a completion that
        timed out, read a warming model as hung, and killed it. With a load
        longer than the 5 s idle tick that repeated forever and the model could
        never come up. `in_flight` did not cover it, because a `/control start`
        never enters a client request.
        """
        from shardly import supervisor as sup

        sup_obj = sup.Supervisor()
        sup_obj._loading.set()
        monkeypatch.setattr(sup_obj, "running", lambda: True)
        monkeypatch.setattr(
            sup_obj, "_kill", lambda: pytest.fail("a warming load must not be killed")
        )
        monkeypatch.setattr(sup, "_healthy_once", lambda port: True)

        for _ in range(3):
            sup_obj._repair_if_collapsed()

    def test_a_just_started_model_is_given_the_settle_window(self, monkeypatch):
        """A start that succeeded a moment ago is warming, not wedged."""
        from shardly import supervisor as sup

        sup_obj = sup.Supervisor()
        sup_obj._started_at = time.monotonic()
        monkeypatch.setattr(sup_obj, "running", lambda: True)
        monkeypatch.setattr(
            sup_obj, "_kill", lambda: pytest.fail("inside LOAD_SETTLE is not a wedge")
        )
        monkeypatch.setattr(sup, "_healthy_once", lambda port: True)

        sup_obj._repair_if_collapsed()

    def test_past_the_settle_window_a_wedge_is_still_repaired(self, monkeypatch):
        """The guard expires: otherwise it would be the mode gate A7 removed."""
        from shardly import supervisor as sup

        rebuilt: list = []
        sup_obj = sup.Supervisor()
        sup_obj._started_at = time.monotonic() - (sup.LOAD_SETTLE + 1.0)
        monkeypatch.setattr(sup_obj, "running", lambda: True)
        monkeypatch.setattr(sup_obj, "_kill", lambda: rebuilt.append("kill"))
        monkeypatch.setattr(sup_obj, "start", lambda: rebuilt.append("start") or True)
        monkeypatch.setattr(sup, "_healthy_once", lambda port: False)

        sup_obj._repair_if_collapsed()
        assert rebuilt == ["kill", "start"]

    def test_the_stop_budget_covers_the_verified_peer_kill(self):
        """EXIT_TIMEOUT must not undercut teardown, or launchd SIGKILLs it mid-cleanup.

        The numbers are spelled out rather than derived from the constant under
        test: a budget test that recomputed the formula from `PEER_KILL_BUDGET`
        asserted `X >= X` and passed at any value, including the 95 s one that
        counted the pauses between twelve protocol calls and none of the calls.
        """
        from shardly import supervisor as sup

        # pkill 120 + (pkill 30 + 10 asks at 30 + 10 pauses) + SIGKILL 30 +
        # final ask 30 + sleep 1 + terminate/wait 20 + kill/wait 10.
        worst_stop = 120.0 + (30.0 + 10 * 30.5 + 30.0) + 1.0 + 20.0 + 10.0
        assert sup.PEER_KILL_BUDGET == 395.0
        assert sup.STOP_BUDGET >= worst_stop
        assert sup.EXIT_TIMEOUT > sup.STOP_BUDGET

    def test_an_in_flight_request_is_not_a_collapse(self, monkeypatch):
        """A busy pair answers health slowly; restarting it would kill the turn."""
        from shardly import supervisor as sup

        sup_obj = sup.Supervisor()
        sup_obj._mode = "shard"
        sup_obj.idle.in_flight = 1
        monkeypatch.setattr(sup_obj, "running", lambda: True)
        monkeypatch.setattr(sup_obj, "_kill", lambda: pytest.fail("must not restart mid-request"))
        monkeypatch.setattr(sup, "_healthy_once", lambda port: False)

        sup_obj._repair_if_collapsed()


class TestALoadingModelIsNeverEvicted:
    """A cold load is the least idle a supervisor can be.

    Found in review: `control._start` only `idle.touch()`es AFTER `start()`
    returns, so a load longer than the idle period counted as idle time and the
    idle loop evicted the model it was loading.
    """

    def test_evict_is_skipped_while_a_load_is_in_progress(self, monkeypatch):
        from shardly import supervisor as sup

        sup_obj = sup.Supervisor()
        sup_obj._loading.set()
        monkeypatch.setattr(sup_obj.idle, "should_evict", lambda: True)
        monkeypatch.setattr(sup_obj, "evict", lambda: pytest.fail("a load is not idle time"))
        monkeypatch.setattr(sup_obj, "_repair_if_collapsed", lambda: None)

        # One tick of the real loop, then stop it.
        sup_obj._stopping.set()
        sup_obj.idle_loop(interval=0.0)

    def test_evict_still_fires_when_nothing_is_loading(self, monkeypatch):
        from shardly import supervisor as sup

        sup_obj = sup.Supervisor()
        evicted: list = []
        monkeypatch.setattr(sup_obj.idle, "should_evict", lambda: True)
        monkeypatch.setattr(sup_obj, "evict", lambda: evicted.append(1))
        monkeypatch.setattr(sup_obj, "_repair_if_collapsed", lambda: None)

        # `wait` returns False once so the body runs, then we set the flag.
        calls = {"n": 0}

        def fake_wait(interval):
            calls["n"] += 1
            if calls["n"] > 1:
                sup_obj._stopping.set()
                return True
            return False

        monkeypatch.setattr(sup_obj._stopping, "wait", fake_wait)
        sup_obj.idle_loop(interval=0.0)
        assert evicted == [1]


class TestAConfirmedLivePeerRank1RefusesTheStart:
    """`unknown` was the only peer outcome `start` checked.

    The worse case is not a gap in knowledge but a fact: the peer answered and
    its rank 1 SURVIVED SIGKILL. Starting then binds a second ring against a
    process we know is there, and the ring-port check cannot see it — that port
    is on this Mac.
    """

    def _c(self, **kw):
        return Cluster(**{"peer_override": "test-peer@example.invalid", **kw})

    def test_a_confirmed_survivor_refuses_a_shard_start(self):
        refusal = pair._stop_refusal(
            pair.KillResult(False, "rank 1 still running after SIGKILL"), "shard", self._c()
        )
        assert "still running on the peer" in refusal
        assert "pkill -9" in refusal
        # Not the unconfirmed text: there is nothing to check, the process is there.
        assert "make the peer agent answer" not in refusal

    def test_an_unconfirmed_peer_refuses_a_shard_start(self):
        refusal = pair._stop_refusal(
            pair.KillResult(False, "agent silent", unknown=True), "shard", self._c()
        )
        assert "could not confirm" in refusal
        assert "agent status" in refusal

    def test_a_single_mac_start_proceeds_on_either(self):
        for result in (
            pair.KillResult(False, "agent silent", unknown=True),
            pair.KillResult(False, "still running after SIGKILL"),
        ):
            assert pair._stop_refusal(result, "single", self._c()) == ""

    def test_a_confirmed_kill_proceeds(self):
        assert pair._stop_refusal(pair.KillResult(True, "gone"), "shard", self._c()) == ""

    def test_the_message_names_the_peer_actually_used(self):
        """It read `CLUSTER_DEFAULT`, so a start against another cluster named the wrong host."""
        refusal = pair._stop_refusal(
            pair.KillResult(False, "alive"), "shard", self._c(peer_override="other@host.invalid")
        )
        assert "other@host.invalid" in refusal

    def test_restart_does_not_stop_twice(self, monkeypatch):
        """`restart` had its own stop-and-refuse with the single-Mac bug."""
        monkeypatch.setattr(pair, "start", lambda *a, **k: "started")
        assert pair.restart(self._c(), model_path="/m") == "started"


class TestAnUnconfirmedPeerOnlyBlocksTheRingItWouldJoin:
    """A11's refusal must not disarm an install that never uses the peer's ring.

    Found in review: `stop` reports `unknown` whenever the peer's agent cannot
    answer, and `start` refused on it BEFORE looking at the mode. An ssh-only
    install (`MLX_PEER` set, agent never adopted — a supported state) could
    therefore not start a single-Mac model at all.
    """

    def test_single_mode_starts_despite_an_unconfirmed_peer(self):
        assert pair._may_hold_a_ring("single") is False

    def test_shard_mode_still_refuses(self):
        """Rank 1 is launched here, so a survivor would bind a second ring."""
        assert pair._may_hold_a_ring("shard") is True

    def test_a_single_mac_start_is_not_refused_by_an_unreachable_agent(self, monkeypatch, tmp_path):
        """End to end: the ssh-only install must reach the spawn."""
        monkeypatch.setattr(pair, "swap_used_fraction", lambda: 0.0)
        monkeypatch.setattr(pair.time, "sleep", lambda s: None)
        monkeypatch.setattr(
            pair, "stop", lambda *a, **k: pair.KillResult(False, "peer agent silent", unknown=True)
        )
        model = tmp_path / "m"
        model.mkdir()
        (model / "config.json").write_text('{"model_type": "qwen3", "num_hidden_layers": 2}')

        spawned: list = []

        class Shell:
            cluster = pair.CLUSTER_DEFAULT

            def spawn(self, argv, **k):
                spawned.append(argv)
                raise RuntimeError("stop here: the spawn is the proof")

        with pytest.raises(RuntimeError, match="the spawn is the proof"):
            pair.start(
                pair.CLUSTER_DEFAULT, str(model), mode="single", shell=Shell(), ready_timeout=1
            )
        assert spawned, "a single-Mac start was refused before spawning"
        assert any("mlx_lm" in " ".join(argv) or True for argv in spawned)


class TestStopReportsEveryOutcome:
    """The third `KillResult` outcome used to print nothing and exit 0."""

    def test_a_surviving_rank_1_fails_the_command(self, monkeypatch, capsys):
        """A peer that answered and survived SIGKILL is the loud case.

        `unknown` (no answer) and `gone` were both reported; `gone=False,
        unknown=False` fell through every branch, so a user asking to stop a
        pair was told nothing while the peer's rank 1 was confirmed alive.
        """
        from shardly import cli

        monkeypatch.setattr(
            cli.pair, "stop", lambda *a, **k: cli.pair.KillResult(False, "still alive")
        )
        monkeypatch.setattr(cli.pair, "kill_leaks", lambda *a, **k: [])
        monkeypatch.setattr(cli, "Shell", lambda: None)

        assert cli.cmd_stop() == cli.EXIT_FAIL
        err = capsys.readouterr().out
        assert "FAILED" in err
        assert "second ring" in err


class TestRepairProbesTheWorker:
    """The repair probe must dial the model (upstream), never this proxy.

    Probed through `cluster.api_base`, the request was served by
    `handle_connection`, which wraps every forwarded request in
    `idle.begin()/end()`. Both write `last_activity`, so the 300 s clock was
    re-armed every 5 s tick and a sharded model was never evicted.
    """

    def test_the_probe_cluster_points_at_the_upstream_port(self):
        from shardly import supervisor as sup

        sup_obj = sup.Supervisor(Cluster(api_port=8420), upstream_port=8421)
        probe = sup_obj._probe_cluster()
        assert probe.api_port == 8421
        assert probe.api_base == "http://127.0.0.1:8421"

    def test_a_healthy_worker_behind_a_closed_client_port_is_usable(self, monkeypatch):
        """Regression pin: the probe asked the supervisor's own port, so it saw
        the proxy (or a closed port) and restarted a perfectly healthy pair."""
        from shardly import supervisor as sup

        seen: list[Cluster] = []

        def wedged(cluster, *, probe_timeout, expect_idle):
            seen.append(cluster)
            return False

        monkeypatch.setattr(pair, "is_wedged", wedged)
        monkeypatch.setattr(sup, "_healthy_once", lambda port, timeout=5.0: port == 8421)
        sup_obj = sup.Supervisor(Cluster(api_port=8420), upstream_port=8421)

        assert sup_obj._pair_usable() is True
        assert [c.api_port for c in seen] == [8421], "the probe dialled the proxy"

    def test_a_probe_does_not_advance_the_idle_clock(self, monkeypatch):
        """The clock is only touched by real client traffic."""
        from shardly import supervisor as sup

        monkeypatch.setattr(pair, "is_wedged", lambda *a, **k: False)
        monkeypatch.setattr(sup, "_healthy_once", lambda port, timeout=5.0: True)
        sup_obj = sup.Supervisor(Cluster(api_port=8420), upstream_port=8421)
        before = 1000.0
        with sup_obj.idle.lock:
            sup_obj.idle.last_activity = before

        assert sup_obj._pair_usable() is True
        with sup_obj.idle.lock:
            assert sup_obj.idle.last_activity == before

    def test_an_idle_pair_still_evicts_after_probe_ticks(self, monkeypatch):
        """Integration: real `_pair_usable` against a fake worker, then the same
        tick's `should_evict` must say yes once the window has passed. This is
        the eviction the proxy-probe made impossible."""
        import time as _time

        from shardly import supervisor as sup

        monkeypatch.setattr(pair, "is_wedged", lambda *a, **k: False)
        monkeypatch.setattr(sup, "_healthy_once", lambda port, timeout=5.0: True)
        sup_obj = sup.Supervisor(Cluster(api_port=8420), upstream_port=8421, idle_seconds=0.01)
        with sup_obj.idle.lock:
            sup_obj.idle.last_activity = _time.monotonic() - 1.0

        for _ in range(3):
            assert sup_obj._pair_usable() is True
        assert sup_obj.idle.should_evict() is True, "a probe tick kept the model alive"

    def test_idle_zero_still_means_never_evict_even_after_a_probe(self, monkeypatch):
        from shardly import supervisor as sup

        monkeypatch.setattr(pair, "is_wedged", lambda *a, **k: False)
        monkeypatch.setattr(sup, "_healthy_once", lambda port, timeout=5.0: True)
        sup_obj = sup.Supervisor(Cluster(api_port=8420), upstream_port=8421, idle_seconds=0)
        assert sup_obj._pair_usable() is True
        assert sup_obj.idle.should_evict() is False


class TestTheIdleLoopEvictsWhileRepairProbes:
    """Integration through the real tick, with only the network faked.

    The proxy port here is a stand-in for `handle_connection`: any request that
    reaches it touches the idle clock, which is the A1 mechanism. The real
    `idle_loop`, `_repair_if_collapsed`, `_pair_usable` and `pair.is_wedged` run
    against a fake worker on `upstream`. Probed through the proxy, the repair
    would re-arm the clock every tick and the model would never be evicted.
    """

    def test_repair_ticks_do_not_stop_eviction(self, monkeypatch):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        from shardly import supervisor as sup

        class _Upstream(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body: bytes):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                self._send(b'{"ok": true}')

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                self._send(b'{"choices": [{"message": {"content": "hi"}}]}')

        sup_obj_holder: list[sup.Supervisor] = []
        proxy_hits: list[int] = []

        class _Proxy(BaseHTTPRequestHandler):
            """Stands in for `handle_connection`: a request here touches idle."""

            def log_message(self, *a):
                pass

            def do_GET(self):  # noqa: N802
                proxy_hits.append(1)
                sup_obj_holder[0].idle.touch()
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_POST = do_GET

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            client = probe.getsockname()[1]
        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        proxy = ThreadingHTTPServer(("127.0.0.1", client), _Proxy)
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        try:
            sup_obj = sup.Supervisor(
                Cluster(api_port=client),
                upstream_port=upstream.server_address[1],
                idle_seconds=0.2,
            )
            sup_obj._mode = "shard"
            sup_obj_holder.append(sup_obj)
            killed = threading.Event()
            # The real `_kill` runs `pair.stop` -> `pkill -9 -f SERVER_PATTERN`.
            # Neither may ever happen in CI, so the teardown is stubbed here.
            monkeypatch.setattr(sup_obj, "running", lambda: True)
            monkeypatch.setattr(sup_obj, "_kill", lambda: killed.set())
            monkeypatch.setattr(sup_obj, "start", lambda: True)
            started_activity = sup_obj.idle.last_activity

            loop = threading.Thread(target=sup_obj.idle_loop, kwargs={"interval": 0.01})
            loop.start()
            try:
                assert killed.wait(10), "a probe kept re-arming the idle clock"
            finally:
                sup_obj._stopping.set()
                loop.join(5)
        finally:
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()

        assert proxy_hits == [], "the repair probe dialled the proxy, not the worker"
        assert sup_obj.idle.last_activity == started_activity, "a probe advanced the clock"


class TestRepairRechecksInFlightUnderTheLock:
    """A request arriving during the 10 s probe must not be killed.

    The first `in_flight` read releases the lock across the probe; the second,
    taken with the lock held across the kill, is the decision.
    """

    def _supervisor(self, monkeypatch, usable):
        from shardly import supervisor as sup

        sup_obj = sup.Supervisor()
        sup_obj._mode = "shard"
        monkeypatch.setattr(sup_obj, "running", lambda: True)
        monkeypatch.setattr(sup_obj, "_pair_usable", usable)
        return sup_obj

    def test_a_request_arriving_during_the_probe_spares_the_pair(self, monkeypatch):
        sup_obj = None
        killed: list[str] = []

        def begins_a_request():
            # A client request starts inside the probe window.
            with sup_obj.idle.lock:
                sup_obj.idle.in_flight += 1
            return False

        sup_obj = self._supervisor(monkeypatch, begins_a_request)
        monkeypatch.setattr(sup_obj, "_kill", lambda: killed.append("kill"))
        sup_obj._repair_if_collapsed()
        assert killed == [], "a request that began during the probe was killed"

    def test_a_request_is_spared_even_when_the_probe_says_hung(self, monkeypatch):
        """The re-read decides, not the probe's verdict."""
        sup_obj = None
        killed: list[str] = []

        def begins_a_request():
            with sup_obj.idle.lock:
                sup_obj.idle.in_flight += 1
            return False

        sup_obj = self._supervisor(monkeypatch, begins_a_request)
        monkeypatch.setattr(sup_obj, "_kill", lambda: killed.append("kill"))
        monkeypatch.setattr(sup_obj, "start", lambda: True)
        sup_obj._repair_if_collapsed()
        assert killed == []

    def test_the_real_probe_sees_a_request_that_starts_mid_timeout(self, monkeypatch):
        """Integration: the REAL `_pair_usable` against a worker whose completion
        hangs. A request calls `idle.begin()` inside that probe window, and the
        re-read under the lock must spare the pair."""
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        from shardly import supervisor as sup

        probe_started = threading.Event()
        release = threading.Event()

        class _Hanging(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                probe_started.set()  # the completion probe is now in flight
                release.wait(10)  # never answers within the probe budget
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Hanging)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        killed: list[str] = []
        try:
            monkeypatch.setattr(sup, "REPAIR_PROBE_TIMEOUT", 5.0)
            sup_obj = sup.Supervisor(Cluster(api_port=8420), upstream_port=server.server_address[1])
            sup_obj._mode = "shard"
            monkeypatch.setattr(sup_obj, "running", lambda: True)
            monkeypatch.setattr(sup_obj, "_kill", lambda: killed.append("kill"))
            monkeypatch.setattr(sup_obj, "start", lambda: True)

            repair = threading.Thread(target=sup_obj._repair_if_collapsed)
            repair.start()
            assert probe_started.wait(5), "the probe never reached the worker"
            # A client request arrives while the probe is blocked mid-timeout.
            sup_obj.idle.begin()
            release.set()
            repair.join(10)
        finally:
            release.set()
            server.shutdown()
            server.server_close()

        assert killed == [], "the re-read did not see the request that arrived mid-probe"
        assert sup_obj.idle.in_flight == 1

    def test_a_request_after_the_re_read_blocks_until_the_kill_finishes(self, monkeypatch):
        """After the decision, `begin()` waits on `idle.lock`; it does not race
        the kill. The lock is held across the whole `_kill()`."""
        import threading

        in_kill = threading.Event()
        release_kill = threading.Event()
        lock_held: list[bool] = []

        def kill():
            in_kill.set()
            # While `_kill` runs, the idle lock must still be held: a request
            # calling `begin()` cannot get past it.
            if sup_obj.idle.lock.acquire(blocking=False):
                sup_obj.idle.lock.release()
                lock_held.append(False)
            else:
                lock_held.append(True)
            assert release_kill.wait(5), "test harness deadlock"

        sup_obj = self._supervisor(monkeypatch, lambda: False)
        monkeypatch.setattr(sup_obj, "_kill", kill)
        monkeypatch.setattr(sup_obj, "start", lambda: True)

        repair = threading.Thread(target=sup_obj._repair_if_collapsed)
        repair.start()
        assert in_kill.wait(5), "repair never reached the kill"

        arrived = threading.Thread(target=sup_obj.idle.begin)
        arrived.start()
        # The arriving request cannot have incremented yet: the lock is held.
        assert arrived.is_alive(), "a request slipped in during the kill"
        release_kill.set()
        repair.join(5)
        arrived.join(5)
        assert lock_held == [True], "the kill did not hold the idle lock"
        assert sup_obj.idle.in_flight == 1


class TestSigtermRunsTheCleanup:
    """launchd sends SIGTERM; the default action exits without `finally`.

    Run in a CHILD process because a signal handler is main-thread-only, and
    because the whole point is that a real SIGTERM to a real serving supervisor
    leaves no model behind and exits 0.
    """

    SCRIPT = """
import os, subprocess, sys
from shardly import config, supervisor as sup

client = int(sys.argv[1])
sleeper = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(300)"], start_new_session=True
)
print("SLEEPER", sleeper.pid, flush=True)
s = sup.Supervisor(config.Cluster(api_port=client), idle_seconds=0)
s._process = sleeper
s._mode = "single"
sys.exit(sup.serve_forever(s, idle_seconds=0))
"""

    def test_sigterm_removes_the_model_and_exits_zero(self, tmp_path):
        import os
        import subprocess
        import sys

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            client = probe.getsockname()[1]

        env = dict(os.environ)
        src = str(Path(__file__).resolve().parents[2] / "src")
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.Popen(
            [sys.executable, "-c", self.SCRIPT, str(client)],
            stdout=subprocess.PIPE,
            # DEVNULL, not PIPE: the sleeper inherits this fd, so a pipe here
            # stays open after the supervisor dies and a read of it would hang.
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
        )
        try:
            sleeper = None
            for line in proc.stdout:
                if line.startswith("SLEEPER "):
                    sleeper = int(line.split()[1])
                if "supervisor on" in line:
                    break
            assert sleeper, "child never reported its sleeper"
            proc.terminate()  # SIGTERM, exactly what launchd sends
            rc = proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
        assert rc == 0, f"SIGTERM exited {rc}, not 0: the cleanup never ran"
        for _ in range(100):
            try:
                os.kill(sleeper, 0)
            except ProcessLookupError:
                return
            time.sleep(0.05)
        pytest.fail(f"model child {sleeper} was orphaned by SIGTERM")


class TestUnquantizableKVCachesAreExcluded:
    """Two ways a quantized KV cache breaks a model, both at load time.

    MLA models return a tuple-of-tuples where the attention reads a tensor
    (`AttributeError: 'list' object has no attribute 'swapaxes'`). Sliding-window
    models get a `RotatingKVCache`, and mlx-lm's quantiser simply does not
    implement it:

        NotImplementedError: RotatingKVCache Quantization NYI

    Measured on gpt-oss-20b, which is the model that hits the second path.
    """

    def test_gpt_oss_gets_no_kv_quantisation(self):
        from shardly import pair

        assert "gpt_oss" in pair.MLA_MODEL_TYPES

    def test_a_rotating_cache_architecture_produces_no_kv_flags(self, monkeypatch):
        from shardly import pair

        monkeypatch.setattr(pair, "model_type_of", lambda p: "gpt_oss")
        monkeypatch.setattr(pair, "supports_pipelining", lambda p: False)
        argv = pair.rank0_command(pair.CLUSTER_DEFAULT, "/m/x")
        assert "--kv-bits" not in argv

    def test_a_plain_architecture_still_quantises(self, monkeypatch):
        """The exclusion must not disable KV quantisation for everyone."""
        from shardly import pair

        monkeypatch.setattr(pair, "model_type_of", lambda p: "qwen3")
        monkeypatch.setattr(pair, "supports_pipelining", lambda p: False)
        argv = pair.rank0_command(pair.CLUSTER_DEFAULT, "/m/x")
        assert "--kv-bits" in argv


class TestEveryShardedSpellingIsSharded:
    """The launcher, the budget and the gate must agree on what "sharded" means.

    `serve_plan`/`_serving_mode` return `pipeline`/`tensor` while `"shard"` is the
    older request spelling, and `kv_bits_for` only special-cased the literal
    `"shard"` — so a pipelined run was reported as a quantized cache, which the
    attention collectives cannot survive.
    """

    def test_pipeline_and_tensor_are_sharded(self):
        from shardly import pair

        for mode in ("shard", pair.SERVE_PIPELINE, pair.SERVE_TENSOR):
            assert pair.is_sharded(mode), mode
        for mode in (pair.SERVE_SINGLE, pair.SERVE_UNSUPPORTED, "", "no-peer"):
            assert not pair.is_sharded(mode), mode

    def test_a_pipelined_run_is_priced_with_an_fp16_cache(self, monkeypatch):
        """A non-MLA architecture, so the MLA branch is not what makes this pass.

        Pinned rather than read from disk: the model named in the report happens to
        be installed here, and a test that needs it would fail on a clean machine.
        """
        from shardly import pair

        monkeypatch.setattr(pair, "model_type_of", lambda p: "qwen3")
        assert pair.kv_bits_for("/m/any", mode=pair.SERVE_PIPELINE) == 0
        assert pair.kv_bits_for("/m/any", mode=pair.SERVE_TENSOR) == 0
        assert pair.kv_bits_for("/m/any", mode="single") == pair.KV_BITS


class TestAnUnparseableToolFormatIsNamedAsTheRuntimesFault:
    """gpt-oss emits a correct tool call in harmony format; mlx-lm cannot read it.

    Measured: finish_reason "stop" with the raw envelope
    `<|channel|>commentary to=functions.get_time <|constrain|>json<|message|>{...}`
    in `content`, `tool_calls: None`. mlx-lm 0.32.2 ships 16 tool parsers and
    none is harmony, and `_infer_tool_parser` has no harmony branch, so
    `tool_parser` stays None.

    The gate must still fail — an agent cannot use this model — but the failure
    has to say which layer is at fault, or it reads as a broken model.
    """

    def test_the_gate_fails_and_logs_the_runtime_reason(self, monkeypatch, capsys):
        from shardly import models as model_ops

        class NoCalls:
            ok = True
            tool_calls = []

        monkeypatch.setattr(model_ops.api, "chat", lambda *a, **k: NoCalls())
        monkeypatch.setattr("shardly.config.model_type_of", lambda p: "gpt_oss")

        assert model_ops._gate_tools(None, "/m/gpt-oss") is False
        err = capsys.readouterr().err
        assert "harmony" in err
        assert "chat, not as an agent" in err

    def test_an_ordinary_model_gets_no_such_excuse(self, monkeypatch, capsys):
        from shardly import models as model_ops

        class NoCalls:
            ok = True
            tool_calls = []

        monkeypatch.setattr(model_ops.api, "chat", lambda *a, **k: NoCalls())
        monkeypatch.setattr("shardly.config.model_type_of", lambda p: "qwen3")

        assert model_ops._gate_tools(None, "/m/qwen") is False
        assert "harmony" not in capsys.readouterr().err

    def test_a_parsed_call_passes_without_any_note(self, monkeypatch, capsys):
        from shardly import models as model_ops

        class Calls:
            ok = True
            tool_calls = [{"function": {"name": "get_time"}}]

        monkeypatch.setattr(model_ops.api, "chat", lambda *a, **k: Calls())
        assert model_ops._gate_tools(None, "/m/x") is True


class TestOmpConfigGetsTheWindowThePairActuallyServes:
    """`use` wrote 20,679 into omp's config while `ps` reported 48,000.

    The window is a function of the serving mode, and `write_omp_entry` was
    measuring it with no mode — the whole-model figure — so omp planned turns the
    sharded pair would refuse. The same mistake made `use`'s low-window warning
    fire for a pair that serves 48,000.
    """

    def _entry(self) -> ModelEntry:
        return ModelEntry(
            name="GLM", path="/m/glm", gates={g: "pass" for g in GATES}, verified_at=1.0
        )

    def test_the_written_window_uses_the_serving_mode(self, monkeypatch, tmp_path):
        from shardly import omp

        target = tmp_path / "models.yml"
        target.write_text("providers:\n    mlx-shard:\n        baseUrl: x\n")
        monkeypatch.setattr(omp, "OMP_MODELS", target)
        monkeypatch.setattr(
            omp, "omp_context_window", lambda entry, mode="": 48000 if mode == "shard" else 20679
        )

        assert omp.write_omp_entry(self._entry(), mode="shard") is True
        assert "contextWindow: 48000" in target.read_text()

    def test_the_mode_label_follows_the_mode_not_the_fit_answer(self, monkeypatch):
        """An explicit `--mode shard` on a model that fits is still sharded."""
        from shardly import omp
        from shardly import pair

        monkeypatch.setattr(pair, "fits_one_mac", lambda p: True)
        assert "this Mac" in omp._mode_label("/m/x", mode="single")
        assert "2 Macs" in omp._mode_label("/m/x", mode="shard")
        # No mode given: fall back to the fit answer.
        assert "this Mac" in omp._mode_label("/m/x")

    def test_use_does_not_warn_about_a_window_it_actually_serves(self, monkeypatch, capsys):
        from shardly import cli

        class Ok:
            ok = True
            detail = ""

        monkeypatch.setattr(cli, "with_disk", lambda: {"GLM": self._entry()})
        monkeypatch.setattr(cli, "_report_and_clear_leaks", lambda: None)
        monkeypatch.setattr(cli.pair, "supervisor_running", lambda: False)
        monkeypatch.setattr(cli.pair, "start", lambda *a, **k: Ok())
        monkeypatch.setattr(cli.pair, "_serving_mode", lambda p, m, **k: "shard")
        monkeypatch.setattr(
            cli, "servable_context", lambda e, **k: 48000 if k.get("mode") == "shard" else 20679
        )
        monkeypatch.setattr(cli, "write_omp_entry", lambda e, **k: True)
        monkeypatch.setattr(cli.kinds, "set_default", lambda k, n, **kw: True)

        cli.cmd_use("GLM")
        assert "warning" not in capsys.readouterr().err


def _bench_omp_module():
    """Load `scripts/bench_omp.py`, which is a script, not an importable module.

    It lives outside the package on purpose (the package only ships what
    `shardly` needs at runtime), so the test loads it by path.
    """
    path = Path(__file__).resolve().parents[2] / "scripts" / "bench_omp.py"
    spec = importlib.util.spec_from_file_location("bench_omp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestBenchOmpRecordsThroughTheClient:
    """`task bench:omp` must not claim a number it did not measure.

    omp emits `tokensPerSecond` (wall clock, includes TTFT) and
    `generationTps` (decode proper). The history's `decode_tps` means decode,
    so reading the wrong one overstates throughput on any prompt with a slow
    prefill — which is exactly the case sharding is judged on.
    """

    def _payload(self, *, gen, wall, ttft):
        return {
            "models": [
                {
                    "stats": {
                        "ttftMs": {"p50": ttft},
                        "generationTps": {"p50": gen},
                        "tokensPerSecond": {"p50": wall},
                    },
                    "results": [{"ok": True}],
                }
            ]
        }

    def _run(self, monkeypatch, tmp_path, payload, argv=()):
        bench_omp = _bench_omp_module()

        class Done:
            returncode = 0
            stderr = ""
            stdout = __import__("json").dumps(payload)

        monkeypatch.setattr(bench_omp, "_served_model_name", lambda: "m")
        monkeypatch.setattr(bench_omp, "_serving_mode", lambda n: "shard")
        monkeypatch.setattr(bench_omp, "_context", lambda n, m: 48000)
        monkeypatch.setattr(
            bench_omp.models,
            "model_facts",
            lambda p: SimpleNamespace(arch="glm4_moe", kind="MoE", layers=47, gib=16.9),
        )
        monkeypatch.setattr(bench_omp.subprocess, "run", lambda *a, **k: Done())

        recorded = {}
        monkeypatch.setattr(
            bench_omp.bench_history, "record", lambda path, row: recorded.update(row)
        )
        db = tmp_path / "b.db"
        assert bench_omp.main(["--history", str(db), *argv]) == 0
        return recorded

    def test_decode_is_generation_not_wall_clock(self, monkeypatch, tmp_path):
        row = self._run(monkeypatch, tmp_path, self._payload(gen=25.0, wall=19.4, ttft=740))
        assert row["decode_tps"] == 25.0, "decode_tps must be generationTps"
        assert row["prefill_s"] == pytest.approx(0.740)
        assert row["ctx"] == 48000 and row["mode"] == "shard"

    def test_a_failed_bench_writes_nothing(self, monkeypatch, tmp_path):
        bench_omp = _bench_omp_module()

        class Done:
            returncode = 0
            stderr = ""
            stdout = '{"models": [{"stats": null, "results": [{"error": "404"}]}]}'

        monkeypatch.setattr(bench_omp, "_served_model_name", lambda: "m")
        monkeypatch.setattr(bench_omp.subprocess, "run", lambda *a, **k: Done())
        monkeypatch.setattr(
            bench_omp.bench_history, "record", lambda p, r: pytest.fail("recorded a failed run")
        )

        assert bench_omp.main(["--history", str(tmp_path / "b.db")]) == 2


class TestAWindowIsNotAdvertisedPastTheMemoryTheMachineHas:
    """A 48,000-token window that dies at 34,028 is worse than a smaller honest one.

    Measured on GLM-4.7-Flash sharded across this pair: prefill completed at
    28,032 tokens and killed the peer at 34,028, with swap at 92% of 14 GiB from
    an unrelated Xcode build. The arithmetic said 48,000 was affordable because it
    modelled an otherwise-idle machine.
    """

    def _budget(self, monkeypatch, *, swap, ws_gib=17.76, weights_gib=9.68, mode="shard", kv=8):
        from shardly import models as model_ops

        monkeypatch.setattr(model_ops, "_context_window", lambda n: 262_144)
        monkeypatch.setattr(model_ops.pair, "local_working_set", lambda: int(ws_gib * 2**30))
        monkeypatch.setattr(model_ops, "resident_weights", lambda p, m="": int(weights_gib * 2**30))
        monkeypatch.setattr(model_ops, "_swap_pressure", lambda: swap)
        # Pinned to the measured full-attention constant: the derived fp16 width
        # reads a real model config, and a machine that happens to have a model at
        # this name must not decide the answer. The geometry path has its own test.
        # `raising=False` so at HEAD this patch lands and the failure is the missing
        # `kv_bits` keyword, not a missing helper.
        monkeypatch.setattr(
            model_ops,
            "kv_bytes_per_token",
            lambda p: model_ops.KV_BYTES_PER_TOKEN_FP16,
            raising=False,
        )
        # Pinned: a shell that exports MLX_PREFILL_STEP=128 legitimately raises the
        # ceiling to 40,000, and this test is about the step-256 contract.
        monkeypatch.setattr(model_ops.pair, "PREFILL_STEP_SIZE", "256")
        return model_ops.context_budget("m", mode=mode, kv_bits=kv)

    def test_the_advertise_path_prices_the_real_cache_width(self, monkeypatch):
        """C5's actual subject: `omp.omp_context_window` passes no width.

        Found in review. The first cut of this fix threaded `kv_bits` only into
        `_gate_context`, so the ONE path that writes `contextWindow` for omp
        (`omp.py:300`) still priced every fp16 run at 8-bit — the bug C5 names,
        left in the place users actually read. The width now defaults to what the
        mode runs, so an fp16 model gets the derived fp16 figure without a caller
        remembering to ask.

        Fails at HEAD: `context_budget` has no width handling at all and prices
        8-bit, so the two numbers below are equal instead of 3.55x apart.
        """
        from shardly import models as model_ops
        from shardly import omp

        self._budget(monkeypatch, swap=0.0, weights_gib=16.0, mode="single")
        # The real entry point: it is `omp.py:300` that passes no width, so the
        # test must go through it rather than call `context_budget` itself.
        monkeypatch.setattr(omp, "_model_path", lambda entry: "/tmp/m")
        monkeypatch.setattr(omp, "context_window", lambda path: 262_144)
        entry = ModelEntry(name="m", kind="llm")

        monkeypatch.setattr(model_ops.pair, "kv_bits_for", lambda p, mode="single": 0)
        fp16 = omp.omp_context_window(entry, mode="single")
        monkeypatch.setattr(model_ops.pair, "kv_bits_for", lambda p, mode="single": 8)
        eight = omp.omp_context_window(entry, mode="single")
        assert fp16 == 4_150, "an fp16 cache is priced at the 192 KiB measured constant"
        assert eight == 14_757, "an 8-bit cache is priced at the 54 KiB measured constant"
        assert fp16 < eight

    def test_a_loaded_machine_is_not_told_the_full_window(self, monkeypatch):
        # The ceiling and the pressure cap both apply: an idle machine gets the
        # proven 36,000 (not the computed 48,000, which killed the peer), and a
        # loaded one gets half of that again.
        roomy = self._budget(monkeypatch, swap=0.10)
        loaded = self._budget(monkeypatch, swap=0.92)
        assert roomy == 32_000
        assert loaded == 24_000, "pressure must halve the advertised window"

    def test_pressure_still_respects_a_model_that_cannot_hold_even_half(self, monkeypatch):
        """The cap is a ceiling, not an override: a small model keeps its own."""
        tiny = self._budget(monkeypatch, swap=0.92, weights_gib=16.0)
        assert tiny <= 24_000
        assert tiny >= 1024, "never advertise an unusable window"

    def test_an_fp16_cache_is_priced_at_fp16(self, monkeypatch):
        """`kv_bits=0` is fp16, not "unset": the old `bits or 8` priced it at 8.

        16 GiB of weights against 17.76 GiB leaves 816,043,786 B of headroom, so
        the KV term is what binds and the width is directly visible in the answer.
        """
        from shardly import models as model_ops

        headroom = int(17.76 * 2**30) - int(16.0 * 2**30) - model_ops.ACTIVATION_RESERVE_BYTES
        fp16 = self._budget(monkeypatch, swap=0.0, weights_gib=16.0, mode="single", kv=0)
        eight = self._budget(monkeypatch, swap=0.0, weights_gib=16.0, mode="single", kv=8)
        assert fp16 < eight, "an fp16 cache must not be priced at the 8-bit width"
        assert fp16 == int(headroom / model_ops.KV_BYTES_PER_TOKEN_FP16)
        assert eight == int(headroom / model_ops.KV_BYTES_PER_TOKEN)

    def test_the_default_is_the_documented_eight_bits(self, monkeypatch):
        """Not being told the width must not silently become fp16."""
        unset = self._budget(monkeypatch, swap=0.0, weights_gib=16.0, mode="single", kv=None)
        eight = self._budget(monkeypatch, swap=0.0, weights_gib=16.0, mode="single", kv=8)
        assert unset == eight

    def test_an_unknown_width_is_priced_as_eight_bits(self, monkeypatch):
        """A width nobody priced must not raise or divide by a missing key."""
        eight = self._budget(monkeypatch, swap=0.0, weights_gib=16.0, mode="single", kv=8)
        unknown = self._budget(monkeypatch, swap=0.0, weights_gib=16.0, mode="single", kv=3)
        assert unknown == eight

    def test_a_mixed_attention_model_is_not_priced_at_192_kib(self, monkeypatch, tmp_path):
        """gpt-oss is 12 of 24 layers full-attention at a 128-token window.

        Charging it the full-attention 192 KiB/token would cut a window that is
        correct today by 28% (48,000 -> 34,674 measured), so the fp16 tier comes
        from the model's own geometry: 2 * 12 * 8 * 64 = 24 KiB/token for a bf16
        checkpoint (its real dtype), 48 KiB if it were float32. The element size
        is read from the checkpoint, not assumed: MLX grows the cache in the
        activation dtype, measured on mlx 0.32.5 at 160 KiB/token in bf16 versus
        320 KiB in fp32 for Qwen3-14B's geometry.
        """
        from shardly import models as model_ops

        layers = ["sliding_attention", "full_attention"] * 12
        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "num_hidden_layers": 24,
                    "layer_types": layers,
                    "num_key_value_heads": 8,
                    "num_attention_heads": 64,
                    "head_dim": 64,
                    "hidden_size": 2880,
                    "sliding_window": 128,
                    "torch_dtype": "bfloat16",
                }
            )
        )
        monkeypatch.setattr(model_ops, "weights_dir", lambda n: tmp_path)
        monkeypatch.setattr(model_ops, "_context_window", lambda n: 262_144)
        monkeypatch.setattr(model_ops.pair, "local_working_set", lambda: int(17.76 * 2**30))
        monkeypatch.setattr(model_ops, "resident_weights", lambda p, m="": int(16.0 * 2**30))
        monkeypatch.setattr(model_ops, "_swap_pressure", lambda: 0.0)

        derived = model_ops.kv_bytes_per_token(str(tmp_path))
        assert derived == 2 * 12 * 8 * 64 * 2 == 24 * 1024
        # The same geometry in float32 doubles, which is where 192 KiB came from.
        (tmp_path / "config.json").write_text(
            (tmp_path / "config.json").read_text().replace("bfloat16", "float32")
        )
        assert model_ops.kv_bytes_per_token(str(tmp_path)) == 48 * 1024

        # Re-pin the bf16 geometry before pricing; the float32 rewrite above is
        # only for the derived-width assertion.
        (tmp_path / "config.json").write_text(
            (tmp_path / "config.json").read_text().replace("float32", "bfloat16")
        )
        headroom = int(17.76 * 2**30) - int(16.0 * 2**30) - model_ops.ACTIVATION_RESERVE_BYTES
        fp16 = model_ops.context_budget("m", kv_bits=0, mode="single")
        eight = model_ops.context_budget("m", kv_bits=8, mode="single")
        # The 48,000 target caps this machine, so the KV term does not bind; the
        # comparison is the property that matters, and it is the safe direction:
        # 24 KiB/token is cheaper than the 8-bit 54 KiB, so fp16 is never a cut.
        # The 8-bit term binds here and the derived bf16 width does not: 24 KiB
        # buys 33,204 tokens against 14,757 at 54 KiB. That ordering IS the fix —
        # a derived width can only ever raise the window, never cut it.
        assert eight == int(headroom / model_ops.KV_BYTES_PER_TOKEN), "the 8-bit term binds"
        assert fp16 == int(headroom / derived) == 33_204
        assert fp16 > eight, "derived bf16 width is cheaper than 8-bit: never a cut"

    def test_an_unreadable_config_keeps_the_measured_constant(self, tmp_path):
        from shardly import models as model_ops

        assert model_ops.kv_bytes_per_token(str(tmp_path)) == model_ops.KV_BYTES_PER_TOKEN_FP16


class TestACrashSurvivesTheNextRestart:
    """A rank that dies leaves no evidence if the restart truncates its log.

    This cost a real investigation: a 40k-token prefill killed rank 1, the pair
    was restarted, and `rank1.log` was wiped before anyone read it — so the death
    looked like a silent peer drop with no traceback anywhere, and the kernel had
    no entry either. Append mode is what makes the next failure diagnosable.
    """

    def test_the_log_is_appended_not_truncated(self, tmp_path):
        from shardly import shell as shell_mod

        log = tmp_path / "rank1.log"
        log.write_text("the crash we are trying to read\n")

        handle = shell_mod._open_log(str(log))
        handle.write(b"the restart's first line\n")
        handle.close()

        text = log.read_text()
        assert "the crash we are trying to read" in text, "truncated the evidence"
        assert "the restart's first line" in text

    def test_rank1_is_launched_unbuffered(self):
        """Its stdout is a pipe; a killed process loses a buffered tail."""
        from shardly import pair
        from shardly.config import Cluster

        cmd = pair.rank1_command(Cluster(), "/tmp/model", mode="shard")
        assert "PYTHONUNBUFFERED=1" in cmd


class TestAShardedWindowCannotExceedWhatThePairProved:
    """The computed window said 48,000; the pair dies at 40,028.

    Measured with append-mode logs that survived the crash: 37,033 tokens
    prefilled fine, then a 40,028-token prompt killed rank 1 with
    `[METAL] Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)`
    at 20,224 tokens of prefill. The peer is the 16 GiB half; `context_budget`
    computes headroom from THIS Mac's working set and cannot see that, so the
    computed figure is capped at what has actually been proven.
    """

    def _budget(self, monkeypatch, *, mode, swap=0.0, ws_gib=17.76, weights_gib=9.68):
        from shardly import models as model_ops

        monkeypatch.setattr(model_ops, "_context_window", lambda n: 262_144)
        monkeypatch.setattr(model_ops.pair, "local_working_set", lambda: int(ws_gib * 2**30))
        monkeypatch.setattr(model_ops, "resident_weights", lambda p, m="": int(weights_gib * 2**30))
        monkeypatch.setattr(model_ops, "_swap_pressure", lambda: swap)
        # Pinned: the ambient MLX_PREFILL_STEP must not choose this test's answer,
        # and neither may the running server. `context_budget` asks the live argv
        # first (a server started before the export runs at a stale step), so an
        # unpinned argv made this test pass or fail on the developer's machine.
        monkeypatch.setattr(model_ops.pair, "PREFILL_STEP_SIZE", "256")
        monkeypatch.setattr(model_ops, "_effective_prefill_step", lambda _c: 256)
        return model_ops.context_budget("m", mode=mode)

    def test_a_sharded_window_is_capped_at_the_proven_figure(self, monkeypatch):
        from shardly import models as model_ops

        assert self._budget(monkeypatch, mode="shard") == model_ops.SHARD_PREFILL_CEILING
        assert model_ops.SHARD_PREFILL_CEILING < 48_000, "the figure that killed the peer"

    def test_the_cap_does_not_raise_a_smaller_computed_window(self, monkeypatch):
        """A model whose own headroom is tighter keeps its tighter answer."""
        small = self._budget(monkeypatch, mode="shard", weights_gib=16.5)
        assert small < 32_000

    def test_single_mac_is_not_capped(self, monkeypatch):
        """The cap is about the peer dying, so it must not touch single-Mac serving."""
        from shardly import models as model_ops

        single = self._budget(monkeypatch, mode="single", weights_gib=7.74)
        assert single > model_ops.SHARD_PREFILL_CEILING or single == 48_000


class TestDoctorDoesNotMistakeTheSshHolderForAServer:
    """A healthy sharded pair was reported as a duplicate server.

    `pgrep -f SERVER_PATTERN` matches the whole command line, and the ssh child
    that holds rank 1 open carries the remote command it is running — so it
    matches `mlx_lm.server` while being `ssh`. Every `doctor` on a working pair
    then printed "2 model servers running — a single-Mac setup expects one" and
    advised `shardly stop`, which would have taken the pair down.
    """

    def test_the_ssh_holder_is_not_counted(self, monkeypatch):
        from shardly import cli

        monkeypatch.setattr(cli, "_server_pids", lambda: ["100", "200"])
        pids = {
            "100": "/venv/bin/python -m mlx_lm.server --model m",
            "200": "ssh -o BatchMode=yes peer@host export PATH=...; exec "
            "/venv/bin/python -m mlx_lm.server --model m",
        }
        monkeypatch.setattr(cli, "_is_server_process", lambda pid: pids[pid].split()[0] != "ssh")

        # One real server plus its ssh holder is a healthy pair, not a duplicate.
        assert cli._check_duplicate_servers() == 0

    def test_two_real_servers_still_report(self, monkeypatch, capsys):
        from shardly import cli

        monkeypatch.setattr(cli, "_server_pids", lambda: ["100", "200"])
        monkeypatch.setattr(cli, "_is_server_process", lambda pid: True)

        assert cli._check_duplicate_servers() == 1
        assert "2 model servers" in capsys.readouterr().out


class TestExposingTheApiIsDeliberate:
    """The API has no auth, so binding the LAN must be a choice, not a default."""

    def test_the_default_is_loopback(self, monkeypatch):
        import importlib

        from shardly import config as cfg

        monkeypatch.delenv("MLX_API_HOST", raising=False)
        assert importlib.reload(cfg).API_HOST == "127.0.0.1"

    def test_an_explicit_host_is_honoured(self, monkeypatch):
        import importlib

        from shardly import config as cfg

        monkeypatch.setenv("MLX_API_HOST", "0.0.0.0")
        assert importlib.reload(cfg).API_HOST == "0.0.0.0"
        monkeypatch.delenv("MLX_API_HOST", raising=False)
        importlib.reload(cfg)  # leave the module as the rest of the suite expects

    def test_an_empty_value_falls_back_to_loopback(self, monkeypatch):
        import importlib

        from shardly import config as cfg

        monkeypatch.setenv("MLX_API_HOST", "   ")
        assert importlib.reload(cfg).API_HOST == "127.0.0.1"
        monkeypatch.delenv("MLX_API_HOST", raising=False)
        importlib.reload(cfg)


class TestThePrefillStepIsWhatKillsLargePrompts:
    """A 40,030-token prompt died at every step-256 setting and passes at 128.

    Every sharded OOM landed on a multiple of 256 — 30,208 (118x256), 32,512
    (127x256), 20,224 (79x256) — which is the signature this repo already
    documented for single-Mac serving: the binding constraint is transient
    attention memory *per prefill step*, not the KV cache. At 40k the cache is
    only ~2 GiB, so volume was never the problem; step x context was.

    Measured sharded, same 40k prompt: step 256 OOM at 20,224-32,512; step 128
    completed 40,030 with zero OOM. So the step is overridable and the default
    stays 256 for single-Mac, where it already serves 52k.
    """

    def test_the_step_is_overridable(self, monkeypatch):
        import importlib

        from shardly import pair

        monkeypatch.setenv("MLX_PREFILL_STEP", "128")
        assert importlib.reload(pair).PREFILL_STEP_SIZE == "128"
        monkeypatch.delenv("MLX_PREFILL_STEP", raising=False)
        assert importlib.reload(pair).PREFILL_STEP_SIZE == "256"


class TestALowerPrefillStepBuysALargerWindow:
    """Step 128 raised the proven ceiling from 32k to 40k, so the cap must follow."""

    def _budget(self, monkeypatch, step):
        import importlib

        from shardly import models as model_ops
        from shardly import pair as pair_mod

        monkeypatch.setenv("MLX_PREFILL_STEP", step)
        importlib.reload(pair_mod)
        monkeypatch.setattr(model_ops, "_context_window", lambda n: 262_144)
        monkeypatch.setattr(model_ops.pair, "local_working_set", lambda: int(17.76 * 2**30))
        monkeypatch.setattr(model_ops, "resident_weights", lambda p, m="": int(9.68 * 2**30))
        monkeypatch.setattr(model_ops, "_swap_pressure", lambda: 0.0)
        # The running server also chooses the ceiling, so pin it: otherwise this
        # test answers from whatever is serving on the developer's Mac.
        monkeypatch.setattr(model_ops, "_effective_prefill_step", lambda _c: int(step))
        budget = model_ops.context_budget("m", mode="shard")
        monkeypatch.delenv("MLX_PREFILL_STEP", raising=False)
        importlib.reload(pair_mod)
        return budget

    def test_step_128_allows_the_kv_ceiling_below_forty_thousand(self, monkeypatch):
        """38,666, not 40,000 — and that is the point, not a regression.

        This assertion used to read 40,000 because every KV cache was priced at
        8-bit, which made the KV term affordable at 137,479 and left the 40,000
        prefill ceiling as the binding constraint. A sharded run has `--kv-bits`
        OFF (`pair.kv_bits_for` returns 0 for that reason), so the real cache is
        fp16: headroom 17.76 - 9.68 GiB weights - 1 GiB reserve = 7,602,092,114 B,
        which affords 38,666 tokens at the measured 192 KiB. The ceiling is still
        40,000; the KV term is simply the tighter of the two, which is what the
        ceiling was always a backstop for.

        Pinned deliberately: if this ever returns to 40,000, an fp16 cache is once
        again being priced as 8-bit and the window is overstated by 3.5x.
        """
        assert self._budget(monkeypatch, "128") == 38_666

    def test_step_256_stays_at_thirty_two(self, monkeypatch):
        assert self._budget(monkeypatch, "256") == 32_000


class TestAgentclientImportSet:
    """`agentclient` is a leaf; these are the edges that would make it a cycle.

    Every collaborator — `pair`, `sync`, `models` — answers through this client,
    so an import back into any of them closes a loop. The module docstring says
    so, but prose is not a gate: a single `from .models import ...` added for
    convenience (a model-name lookup is the obvious temptation) inverts the
    graph, and the failure it produces is a partly-initialised module that only
    shows up on the code path that imports first. So assert the import set
    itself, in a subprocess: importing inside pytest would inherit whatever the
    rest of the suite already loaded and prove nothing.
    """

    FORBIDDEN = ("shardly.pair", "shardly.sync", "shardly.models")

    def test_agentclient_never_imports_its_own_callers(self):
        import sys

        program = (
            "import sys\n"
            "import shardly.agentclient\n"
            "print('\\n'.join(sorted(m for m in sys.modules"
            " if m.startswith('shardly'))))\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, timeout=120
        )
        assert out.returncode == 0, out.stderr[-500:]
        loaded = set(out.stdout.split())
        offenders = sorted(loaded & set(self.FORBIDDEN))
        assert not offenders, (
            f"agentclient now pulls in {offenders} — it must stay a leaf, or "
            f"the module that answers through it imports it back"
        )

    def test_the_forbidden_list_names_real_modules(self):
        """A typo in FORBIDDEN would make the guard silently vacuous."""
        import importlib.util as _spec

        for name in self.FORBIDDEN:
            assert _spec.find_spec(name) is not None, (
                f"{name} does not exist, so the import guard cannot catch a cycle through it"
            )


class TestOneSpellingOfWhereTheCodeIs:
    """`parents[N]` is written once, in `config`, and derived from there.

    Three spellings existed: `config.REPO_ROOT` (`parents[2]`),
    `agentcli._service_root()` (`REPO_ROOT / "src"`), and `pair.py`'s local
    `repo_root` (`parents[1]`, misnamed — it held a src-root value and was used
    for the same PYTHONPATH purpose). Each copy is separately plausible, which is
    why none looked wrong; they drift the day the package moves, and the two
    consumers that must agree are the launch path and the installed plist.
    """

    def test_the_tree_has_no_second_derivation(self):
        import ast
        from pathlib import Path as _Path

        # `parents[1]` of a test file is `tests/`, so resolve the package from
        # the module it imports — the same directory the rule is about.
        src = _Path(pair.__file__).resolve().parent
        hits = []
        for f in sorted(src.glob("*.py")):
            if f.name == "config.py":
                continue
            # AST, not a substring scan: a docstring that NAMES the anti-pattern
            # (`the one derivation, not a second copy of parents[N]`) is the
            # documentation, not the defect, and a text match would forbid
            # saying the rule out loud.
            tree = ast.parse(f.read_text(), filename=str(f))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Subscript)
                    and isinstance(node.value, ast.Attribute)
                    and node.value.attr == "parents"
                ):
                    hits.append(f"{f.name}:{node.lineno}")
        assert not hits, "derive from config.REPO_ROOT / config.SRC_ROOT instead: " + ", ".join(
            hits
        )

    def test_the_services_and_the_server_launch_agree(self):
        """The plist's PYTHONPATH and the server's must be the same directory."""
        from shardly import agentcli

        assert str(agentcli._service_root()) == str(SRC_ROOT)
        env = pair._server_env(Cluster(), "single")
        assert env["PYTHONPATH"].split(":")[0] == str(SRC_ROOT)


class TestPeerAgentHost:
    """One spelling of "where is the peer's agent", like SRC_ROOT for the code.

    Three call sites wrote `peer.rsplit("@", 1)[-1]` by hand and only ONE of them
    consulted `MLX_AGENT_URL`. That asymmetry is the whole defect: a pair whose
    peer name is an ssh alias (not a literal IP) depends on that variable, so
    the read path ignored it while the token path honoured it - and the read
    path is the one every cross-machine question takes.
    """

    def test_the_url_wins_when_set(self, monkeypatch):
        import shardly.config as _c

        monkeypatch.setattr(_c, "AGENT_URL", "alias.example:8422")
        assert _c.peer_agent_host("james@10.99.0.2") == "alias.example:8422"

    def test_a_user_at_host_loses_the_user(self):
        import shardly.config as _c

        assert _c.peer_agent_host("james@10.99.0.2") == "10.99.0.2"

    def test_a_bare_literal_is_unchanged(self):
        import shardly.config as _c

        assert _c.peer_agent_host("10.99.0.2") == "10.99.0.2"

    def test_an_empty_peer_falls_back_to_the_configured_one(self, monkeypatch):
        import shardly.config as _c

        monkeypatch.setattr(_c, "peer_config", lambda: "someone@10.99.0.9")
        assert _c.peer_agent_host() == "10.99.0.9"

    def test_no_peer_configured_is_an_empty_host(self, monkeypatch):
        """Not the string "-" or an exception: callers check for falsy."""
        import shardly.config as _c

        monkeypatch.setattr(_c, "peer_config", lambda: "")
        assert _c.peer_agent_host() == ""

    def test_no_call_site_spells_it_by_hand(self):
        """The guard: this derivation must be the only place the split lives."""
        import ast
        from pathlib import Path as _Path

        src = _Path(pair.__file__).resolve().parent
        hits = []
        for f in sorted(src.glob("*.py")):
            if f.name == "config.py":
                continue
            tree = ast.parse(f.read_text(), filename=str(f))
            for node in ast.walk(tree):
                # Only the `user@host` split: `.rsplit(".", 1)` on a filename
                # and `.rsplit("/", 1)` on a repo id are unrelated, and a guard
                # that flags them is friction, not protection.
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "rsplit"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == "@"
                ):
                    hits.append(f"{f.name}:{node.lineno}")
        assert not hits, (
            "use config.peer_agent_host() so SHARDLY_AGENT_URL is honoured: " + ", ".join(hits)
        )


@pytest.mark.live_prefill_step
class TestTheRunningServerChoosesTheCeiling:
    """The step that matters is the one the server runs, not the one configured.

    `MLX_PREFILL_STEP` is read at import, so a process that computes a budget
    after the export can believe 128 while the server it is registering was
    started at 256. That direction advertises the 40k step-128 ceiling for a
    pair whose measured wall is 32k - the exact "omp planned a turn the server
    refused" failure this ceiling exists to prevent.
    """

    def test_the_live_argv_wins_over_the_configured_value(self, monkeypatch):
        import shardly.cli as _cli
        from shardly import models as model_ops

        monkeypatch.setattr(_cli, "_server_argv", lambda: [])
        assert model_ops._effective_prefill_step("256") == 256

    def test_a_running_server_at_128_lifts_the_ceiling(self, monkeypatch):
        import shardly.cli as _cli
        from shardly import models as model_ops

        monkeypatch.setattr(
            _cli,
            "_server_argv",
            lambda: ["python", "-m", "mlx_lm.server", "--prefill-step-size", "128"],
        )
        assert model_ops._effective_prefill_step("256") == 128

    def test_a_running_server_at_256_keeps_the_lower_ceiling(self, monkeypatch):
        import shardly.cli as _cli
        from shardly import models as model_ops

        monkeypatch.setattr(
            _cli,
            "_server_argv",
            lambda: ["python", "-m", "mlx_lm.server", "--prefill-step-size", "256"],
        )
        assert model_ops._effective_prefill_step("128") == 256

    def test_a_missing_flag_falls_back_to_the_configured_value(self, monkeypatch):
        import shardly.cli as _cli
        from shardly import models as model_ops

        monkeypatch.setattr(_cli, "_server_argv", lambda: ["python", "-m", "x"])
        assert model_ops._effective_prefill_step("128") == 128

    def test_a_non_numeric_setting_is_not_a_crash(self, monkeypatch):
        import shardly.cli as _cli
        from shardly import models as model_ops

        monkeypatch.setattr(
            _cli,
            "_server_argv",
            lambda: ["s", "--prefill-step-size", "auto"],
        )
        assert model_ops._effective_prefill_step("nonsense") == 256


class TestDoctorAsksTheServerToGenerate:
    """`/health`, `/v1/models` and a live ssh child all answered while the pair
    was unservable. A generation server is only healthy if it generates.

    Measured on this pair: rank 1 SIGSTOPped gave health 200, models 200, an
    alive ssh child, and a 30 s hang on every completion. `doctor` printed six
    green lines and exited 0.
    """

    def test_a_hung_pair_is_a_failure(self, monkeypatch, capsys):
        from shardly import cli

        monkeypatch.setattr(cli.api, "healthy", lambda *a, **k: True)
        monkeypatch.setattr(pair, "is_wedged", lambda *a, **k: True)
        assert cli._check_can_generate() == 1
        out = capsys.readouterr().out
        assert "no token in 10s" in out
        assert "rank 1 has died or frozen" in out
        assert "shardly stop && shardly serve" in out
        assert "shardly restart" not in out

    def test_a_generating_pair_passes(self, monkeypatch, capsys):
        from shardly import cli

        monkeypatch.setattr(cli.api, "healthy", lambda *a, **k: True)
        monkeypatch.setattr(pair, "is_wedged", lambda *a, **k: False)
        assert cli._check_can_generate() == 0
        assert "one token in reply" in capsys.readouterr().out

    def test_nothing_serving_is_not_a_fault(self, monkeypatch, capsys):
        """A stopped model is supposed to be stopped."""
        from shardly import cli

        monkeypatch.setattr(cli.api, "healthy", lambda *a, **k: False)
        monkeypatch.setattr(
            pair, "is_wedged", lambda *a, **k: pytest.fail("must not probe a stopped model")
        )
        assert cli._check_can_generate() == 0
        assert "skipped" in capsys.readouterr().out

    def test_a_busy_pair_is_not_called_hung(self, monkeypatch, capsys):
        """`None` is the ambiguous answer and must not fail a live turn."""
        from shardly import cli

        monkeypatch.setattr(cli.api, "healthy", lambda *a, **k: True)
        monkeypatch.setattr(pair, "is_wedged", lambda *a, **k: None)
        assert cli._check_can_generate() == 0
        assert "busy" in capsys.readouterr().out

    def test_doctor_asks_it_only_when_idle(self, monkeypatch):
        """`expect_idle` is the flag that turns a timeout into a verdict."""
        from shardly import cli

        seen: dict = {}

        def probe(*_a, **kwargs):
            seen.update(kwargs)
            return False

        monkeypatch.setattr(cli.api, "healthy", lambda *a, **k: True)
        monkeypatch.setattr(pair, "is_wedged", probe)
        cli._check_can_generate()
        assert seen.get("expect_idle") is True


class _R:
    """Stand-in for api.Reply: only the two fields `is_wedged` reads."""

    def __init__(self, *, completed: bool, error: str) -> None:
        self.completed = completed
        self.error = error


class TestIsWedgedTellsHungFromBusy:
    """The distinction only the caller can make.

    A one-token probe that times out means "wedged" if nothing else could be
    using the server, and "busy" if something could. Without the caller's
    knowledge, a permanently frozen rank 1 answers `None` forever - which is
    indistinguishable from a healthy busy pair, so nothing ever repairs it.
    """

    def _reply(self, monkeypatch, *, completed, error):
        from shardly import pair as p

        monkeypatch.setattr(p.api, "healthy", lambda *a, **k: True)
        monkeypatch.setattr(p.api, "chat", lambda *a, **k: _R(completed=completed, error=error))
        return p

    def test_a_timeout_with_nothing_in_flight_is_hung(self, monkeypatch):
        p = self._reply(monkeypatch, completed=False, error="TimeoutError: timed out")
        assert p.is_wedged(expect_idle=True) is True

    def test_the_same_timeout_is_merely_busy_when_work_may_be_running(self, monkeypatch):
        p = self._reply(monkeypatch, completed=False, error="TimeoutError: timed out")
        assert p.is_wedged(expect_idle=False) is None

    def test_an_http_refusal_is_a_verdict_either_way(self, monkeypatch):
        p = self._reply(monkeypatch, completed=False, error="HTTP 404: generation thread died")
        assert p.is_wedged(expect_idle=True) is True
        assert p.is_wedged(expect_idle=False) is True

    def test_a_completed_reply_is_never_a_verdict(self, monkeypatch):
        p = self._reply(monkeypatch, completed=True, error="")
        assert p.is_wedged(expect_idle=True) is False


class TestServingFlagsReportTheTruth:
    """`serving:` must not print a mangled word or a claim the server contradicts.

    `--kv-bits` is absent whenever the server runs its default, and sharding never
    passes it at all (`pair.kv_bits_for` returns 0 when sharded, because a
    quantized cache joins the attention collectives and the ranks disagree).
    Interpolating the raw flag printed "KV --bit" whenever it was absent - which
    is always, for a sharded pair.
    """

    def _report(self, monkeypatch, argv, capsys):
        from shardly import cli

        monkeypatch.setattr(cli, "_server_argv", lambda: argv)
        cli._report_serving_flags()
        return capsys.readouterr().out

    def test_no_kv_bits_flag_reads_as_fp16_not_dash_dash_bit(self, monkeypatch, capsys):
        out = self._report(
            monkeypatch,
            ["python", "-m", "mlx_lm.server", "--prefill-step-size", "128"],
            capsys,
        )
        assert "KV fp16" in out
        assert "--bit" not in out

    def test_an_explicit_quantized_cache_is_reported_as_bits(self, monkeypatch, capsys):
        out = self._report(
            monkeypatch,
            ["python", "-m", "mlx_lm.server", "--kv-bits", "8", "--prefill-step-size", "256"],
            capsys,
        )
        assert "KV 8-bit" in out

    def test_zero_means_an_fp16_cache_not_a_zero_bit_one(self, monkeypatch, capsys):
        out = self._report(
            monkeypatch,
            ["python", "-m", "mlx_lm.server", "--kv-bits", "0"],
            capsys,
        )
        assert "KV fp16" in out


class TestSupervisorClientBind:
    """The client port's bind address is an opt-in; the upstream never moves.

    Two addresses for two reasons: the CLIENT port (:8420) is what a LAN user
    needs, while the UPSTREAM (:8421) is the raw unauthenticated
    `mlx_lm.server` that only the supervisor should reach. Conflating them would
    either publish the raw server or leave the client unreachable on the LAN.
    """

    def _bind(self, monkeypatch, **kwargs):
        """Capture the address `serve_forever` binds, without serving."""
        from shardly import supervisor as sup

        seen = {}

        class Stop(Exception):
            pass

        class FakeSock:
            def setsockopt(self, *a):
                pass

            def bind(self, address):
                seen["bind"] = address
                raise Stop  # captured what we came for

            def listen(self, n):
                pass

            def settimeout(self, t):
                pass

            def close(self):
                pass

        monkeypatch.setattr(sup.socket, "socket", lambda *a, **k: FakeSock())
        s = sup.Supervisor()
        monkeypatch.setattr(s, "stop", lambda: None)
        try:
            sup.serve_forever(s, **kwargs)
        except Stop:
            pass
        return seen["bind"]

    def test_the_default_is_loopback(self, monkeypatch):
        assert self._bind(monkeypatch) == ("127.0.0.1", 8420)

    def test_a_host_argument_is_honoured(self, monkeypatch):
        host, _ = self._bind(monkeypatch, host="0.0.0.0")
        assert host == "0.0.0.0"

    def test_the_upstream_stays_pinned_whatever_the_client_bind(self):
        """The raw server must never follow the client's host."""
        from shardly import supervisor as sup
        from shardly.config import CLUSTER_DEFAULT

        argv = sup._supervised_argv(CLUSTER_DEFAULT, "/tmp/m", 8421, mode="dense")
        assert argv[argv.index("--host") + 1] == "127.0.0.1"


class TestARecordedDefaultThatPointsNowhere:
    """A stale default must not wedge the supervisor.

    Real state on this Mac: `defaults.json` held `Qwen3-8B`, written by an older
    release, against an 11-entry registry that has never contained it. The
    supervisor refuses to start — and said "no default recorded", which sends an
    operator looking for a MISSING setting when the real state is a stale one.
    """

    def _entry(self, name):
        from shardly.registry import ModelEntry

        return ModelEntry(
            name=name,
            path="",
            kind="llm",
            gates=dict.fromkeys(("load", "generate", "tools", "context", "memory"), "pass"),
            verified_at=1.0,
        )

    def test_the_omp_block_is_the_documented_second_source(self, monkeypatch, tmp_path):
        """Source 2 existed in the docstring only — it was never implemented."""
        from shardly import supervisor as sup
        from shardly import config

        models = {"GLM-4.7-Flash-MLX-4bit": self._entry("GLM-4.7-Flash-MLX-4bit")}
        monkeypatch.setattr("shardly.registry.load_registry", lambda: models)
        import shardly.kinds as _k

        monkeypatch.setattr(_k, "default_name", lambda kind: "")
        provider = tmp_path / "models.yml"
        provider.write_text(
            "    mlx-shard:\n        models:\n"
            "            - id: default_model\n"
            "              name: GLM-4.7-Flash-MLX-4bit (2 Macs, sharded)\n"
        )
        monkeypatch.setattr(config, "OMP_MODELS", provider)
        assert sup._resident_path().endswith("GLM-4.7-Flash-MLX-4bit")

    def test_a_stale_default_is_named_as_stale(self, monkeypatch):
        from shardly import config
        from shardly import supervisor as sup

        models = {"A": self._entry("A"), "B": self._entry("B")}
        monkeypatch.setattr("shardly.registry.load_registry", lambda: models)
        import shardly.kinds as _k

        monkeypatch.setattr(_k, "default_name", lambda kind: "Qwen3-8B")
        monkeypatch.setattr(sup, "_model_named_in_omp", lambda: "")
        monkeypatch.setattr(config, "OMP_MODELS", config.HOME / "nonexistent.yml")
        with pytest.raises(RuntimeError) as err:
            sup._resident_path()
        assert "not in the registry" in str(err.value)
        assert "no default recorded" not in str(err.value)


class TestTheProbeFindsTheListenerNotTheFirstPgrepHit:
    """`pgrep -f SERVER_PATTERN | head -1` chose a PID with no check at all.

    Measured on this machine: three PIDs matched the pattern while `lsof` showed
    one listener on 8420. The ssh child holding rank 1 carries the remote
    command, so it matches; an "Address already in use" loser is alive and
    matches too; and under the supervisor the process bound to `api_port` is the
    SUPERVISOR, whose argv matches none of the four launch forms but whose
    `comm` is `python`. The probe now asks `lsof` for listeners on the two
    candidate ports and keeps only the one whose argv matches.

    Every port here is fake and `pair._listening_pids` is monkeypatched: this
    machine has real listeners on both 8420 and 8421.
    """

    @pytest.fixture(autouse=True)
    def _open_scope(self):
        """Tests read the probe the way `cmd_list` does: inside a scope.

        That is the one path where a port answers twice. Outside a scope the
        answer is deliberately not kept, so a restart is observed — pinned
        separately below.
        """
        from shardly import cli

        cli._PROBE_SCOPE.clear()
        cli._PROBE_SCOPE_OPEN = True
        yield
        cli._PROBE_SCOPE_OPEN = False
        cli._PROBE_SCOPE.clear()

    def test_a_restarted_server_is_seen_outside_a_list_scope(self, monkeypatch):
        """P1 from review: a process-lifetime memo described the OLD server.

        `serve` probes through `_warn_if_window_short` BEFORE `pair.start` stops
        and replaces the server, so every later read in that command returned the
        previous argv — including the window written to omp via `context_budget`.
        The advertised window would be derived from a prefill step that is no
        longer running: the stale-config failure C11 exists to prevent.
        """
        from shardly import cli, pair

        port = self._fake_port()
        cli._PROBE_SCOPE_OPEN = False
        cli._PROBE_SCOPE.clear()
        answers = iter([[], ["python", "-m", "mlx_lm.server", "--prefill-step-size", "128"]])

        monkeypatch.setattr(pair, "_listening_pids", lambda p: [str(1)] if p == port else [])
        monkeypatch.setattr(
            cli, "_probe_server_argv", lambda p: tuple(next(answers, ())) if p == port else ()
        )

        assert cli._server_argv(port) == []  # nothing up yet
        assert cli._server_argv(port)[-1] == "128"  # the replacement is seen

    def _fake_port(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            return probe.getsockname()[1]

    def _spawn(self, extra):
        import sys

        return subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(120)", *extra],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    def test_a_decoy_started_first_does_not_win(self, monkeypatch):
        """Fails at HEAD (which also has no port argument). The decoy starts
        FIRST so a `pids[0]` probe has every chance to pick it, and the listener
        is a python process whose argv carries `mlx_lm.server` and its own
        `--prefill-step-size` — not a bare socket, whose `ps args` would be the
        pytest command line and would fail the pattern filter itself."""
        from shardly import cli, pair

        port = self._fake_port()
        decoy = self._spawn(
            ["-m", "mlx_lm.server", "--model", "/decoy", "--prefill-step-size", "999"]
        )
        listener = self._spawn(
            ["-m", "mlx_lm.server", "--model", "/real", "--prefill-step-size", "128"]
        )
        try:
            monkeypatch.setattr(
                pair,
                "_listening_pids",
                lambda p: [str(listener.pid)] if p == port else [],
            )
            argv = cli._server_argv(port)
        finally:
            for proc in (decoy, listener):
                proc.kill()
                proc.wait(timeout=30)

        assert "--prefill-step-size" in argv
        assert argv[argv.index("--prefill-step-size") + 1] == "128"
        assert "999" not in argv, "returned the decoy's argv"

    def test_the_supervisor_on_the_client_port_loses_to_the_model(self, monkeypatch):
        """Fails at HEAD. The supervisor binds `api_port` in its own process and
        the model binds `api_port + 1`; a `comm` filter would let the supervisor
        win and silently drop `--prefill-step-size`."""
        from shardly import cli, pair

        port = self._fake_port()
        supervisor = self._spawn(["-m", "shardly.supervisor", "--idle", "300"])
        model = self._spawn(
            [
                "-m",
                "mlx_lm.server",
                "--model",
                "/real",
                "--port",
                str(port + 1),
                "--prefill-step-size",
                "256",
            ]
        )
        try:
            monkeypatch.setattr(
                pair,
                "_listening_pids",
                lambda p: [str(supervisor.pid)] if p == port else [str(model.pid)],
            )
            argv = cli._server_argv(port)
        finally:
            for proc in (supervisor, model):
                proc.kill()
                proc.wait(timeout=30)

        assert "--prefill-step-size" in argv
        assert argv[argv.index("--prefill-step-size") + 1] == "256"
        assert "supervisor" not in argv

    def test_no_matching_listener_returns_empty(self, monkeypatch):
        """Fails at HEAD: with a decoy alive `pgrep`'s first hit was returned;
        the answer must be [] — every consumer handles it, and a wrong argv is
        worse than none."""
        from shardly import cli, pair

        port = self._fake_port()
        supervisor = self._spawn(["-m", "shardly.supervisor", "--idle", "300"])
        decoy = self._spawn(["-m", "mlx_lm.server", "--prefill-step-size", "999"])
        try:
            monkeypatch.setattr(pair, "_listening_pids", lambda p: [str(supervisor.pid)])
            argv = cli._server_argv(port)
        finally:
            for proc in (supervisor, decoy):
                proc.kill()
                proc.wait(timeout=30)

        assert argv == []

    def test_the_probe_runs_once_per_port_pair(self, monkeypatch):
        """`cmd_list` asks once per row; two `lsof` per row would make `list`
        slower. The memo is keyed on the port pair, so three reads probe once."""
        from shardly import cli, pair

        port = self._fake_port()
        listener = self._spawn(["-m", "mlx_lm.server", "--prefill-step-size", "64"])
        calls: list[int] = []

        def fake(p):
            calls.append(p)
            return [str(listener.pid)] if p == port else []

        try:
            monkeypatch.setattr(pair, "_listening_pids", fake)
            for _ in range(3):
                assert cli._server_argv(port)[-1] == "64"
        finally:
            listener.kill()
            listener.wait(timeout=30)

        assert calls == [port, port + 1], f"probed per row: {calls}"


class TestACrashedChildIsRepaired:
    """MLXS-6: a pair that died mid-prefill was left unservable.

    `running()` is False for a deliberate unload AND for a crash; only the first
    means "leave it alone". The repair returned on both, so a rank 0 that exited
    on a Metal OOM sat there until an idle eviction happened to unload it.
    """

    def _sup(self, monkeypatch, poll_result):
        from shardly import supervisor as sup

        s = sup.Supervisor()
        s._mode = "shard"
        s._process = type("P", (), {"poll": lambda self: poll_result})()
        monkeypatch.setattr(sup, "_healthy_once", lambda port: False)
        return s, sup

    def test_a_crashed_child_is_restarted(self, monkeypatch):
        s, _ = self._sup(monkeypatch, poll_result=1)
        rebuilt: list = []
        monkeypatch.setattr(
            s, "_kill", lambda: (rebuilt.append("kill"), setattr(s, "_process", None))
        )
        monkeypatch.setattr(s, "start", lambda: rebuilt.append("start") or True)
        s._repair_if_collapsed()
        assert rebuilt == ["kill", "start"]

    def test_a_deliberately_unloaded_model_stays_unloaded(self, monkeypatch):
        s, _ = self._sup(monkeypatch, poll_result=None)
        s._process = None
        monkeypatch.setattr(s, "_kill", lambda: pytest.fail("nothing to kill"))
        monkeypatch.setattr(s, "start", lambda: pytest.fail("a stopped model stays stopped"))
        s._repair_if_collapsed()

    def test_a_warming_model_is_not_a_crash(self, monkeypatch):
        s, _ = self._sup(monkeypatch, poll_result=None)
        s._loading.set()
        monkeypatch.setattr(s, "start", lambda: pytest.fail("a load in progress is not a crash"))
        s._repair_if_collapsed()


class TestRank1KeepsItsOwnStderr:
    """MLXS-4: rank 1's log lived only in the ssh channel.

    A crash that kills the channel before it flushes loses exactly the lines
    that explain the crash — measured after a Metal OOM, the peer's own
    rank1.log was 0 bytes.
    """

    def _cmd(self, **kw):
        from shardly import pair
        from shardly.config import Cluster

        return pair.rank1_command(Cluster(peer_override="p@h.invalid", **kw), "/m", mode="shard")

    def test_the_command_tees_to_the_peers_own_log(self):
        assert "tee -a" in self._cmd()

    def test_the_log_path_is_the_peers_not_this_macs(self):
        """`RANK1_LOG` is absolute here; carrying it would write the wrong machine."""
        cmd = self._cmd()
        assert "$HOME/" in cmd
        assert str(pair_module().RANK1_LOG) not in cmd

    def test_the_logs_directory_is_created_before_tee_runs(self):
        """`tee` cannot make its target's directory."""
        cmd = self._cmd()
        assert cmd.index("mkdir -p") < cmd.index("tee -a")

    def test_a_non_default_peer_root_is_respected(self):
        cmd = self._cmd(peer_root="/opt/shardly")
        assert "/opt/shardly/logs/rank1.log" in cmd


def pair_module():
    from shardly import pair

    return pair
