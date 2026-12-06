"""Packed LookAtMyQuant checkpoints: a second runtime behind the same commands.

Each test here covers a way the packed path silently diverged from the mlx-lm
path when the runtime was first wired in — weight probes that read 0 bytes, a
pull that fetched 62 files and none of the 12.7 GB of weights, a server that
`stop` could not kill, and a context window advertised at 1M tokens that the
server refuses past 32k.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


from mlxshard import packed, pair
from mlxshard.config import SERVER_PATTERN


def write_packed(
    path: Path,
    *,
    fmt: str = "inkling2-packed-v1-sqyfr",
    npz_bytes: int = 1000,
    steering_bytes: int = 100,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "manifest.json").write_text(json.dumps({"format": fmt}))
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "inkling2_loop",
                "text_config": {"model_type": "inkling2_loop_text", "model_max_length": 1048576},
            }
        )
    )
    (path / "layer_00_packed.npz").write_bytes(b"x" * npz_bytes)
    (path / "steering.safetensors").write_bytes(b"x" * steering_bytes)
    return path


class TestTheRuntimeIsSelectedByManifest:
    def test_a_packed_manifest_selects_the_runtime(self, tmp_path):
        assert packed.is_packed(write_packed(tmp_path / "m"))

    def test_plain_mlx_weights_do_not(self, tmp_path):
        """A normal mlx-lm model has a config and no manifest at all."""
        model = tmp_path / "plain"
        model.mkdir()
        (model / "config.json").write_text('{"model_type": "qwen3_moe"}')
        (model / "model.safetensors").write_bytes(b"x" * 10)
        assert packed.is_packed(model) is False

    def test_a_half_downloaded_model_is_not_mistaken_for_packed(self, tmp_path):
        """No safetensors and no manifest is an incomplete download, not a packed
        checkpoint. Sending it to a runtime that cannot load it hides the real
        problem behind a format error."""
        model = tmp_path / "partial"
        model.mkdir()
        (model / "config.json").write_text('{"model_type": "llama"}')
        assert packed.is_packed(model) is False


class TestWeightBytesCountPackedMembers:
    def test_packed_weights_are_seen_although_they_are_not_safetensors(self, tmp_path):
        """A safetensors-only probe reads 0 for a 12.7 GB model, and 0 bytes
        means 'fits trivially' to the serving-mode decision."""
        model = write_packed(tmp_path / "m", npz_bytes=5000, steering_bytes=500)
        assert pair.weights_bytes(str(model)) == 5500

    def test_an_empty_packed_directory_reports_nothing_rather_than_a_lie(self, tmp_path):
        model = tmp_path / "m"
        model.mkdir()
        (model / "manifest.json").write_text('{"format": "inkling2-packed-v1"}')
        assert packed.weights_bytes(model) == 0

    def test_one_unreadable_member_does_not_zero_the_total(self, tmp_path):
        """A10, packed half: same rule, same helper as `pair.weights_bytes`.

        A dangling `steering.safetensors` used to zero the whole checkpoint, so a
        12.7 GB model read as 0 bytes and the memory gate planned it as tiny.
        """
        model = write_packed(tmp_path / "m", npz_bytes=5000, steering_bytes=500)
        (model / "steering.safetensors").unlink()
        (model / "steering.safetensors").symlink_to(tmp_path / "nowhere")

        assert packed.weights_bytes(model) == 5000
        assert pair.weights_bytes(str(model)) == 5000


class TestTheDrafterIsFoundBesideTheModel:
    def test_a_sibling_drafter_is_picked_up(self, tmp_path):
        model = write_packed(tmp_path / "Model-12.8GB")
        drafter = tmp_path / "Model-12.8GB-drafter"
        drafter.mkdir()
        (drafter / "manifest.json").write_text(
            json.dumps(
                {
                    "format": "inkling2-dspark-4bit-v1",
                    "weights": "mtp_4bit.safetensors",
                }
            )
        )
        (drafter / "mtp_4bit.safetensors").write_bytes(b"x" * 10)
        assert packed.drafter_for(model) == str(drafter)

    def test_a_nested_drafter_is_picked_up(self, tmp_path):
        model = write_packed(tmp_path / "m")
        nested = model / "drafter"
        nested.mkdir()
        (nested / "manifest.json").write_text(
            json.dumps(
                {
                    "format": "inkling2-dspark-4bit-v1",
                    "weights": "mtp_4bit.safetensors",
                }
            )
        )
        (nested / "mtp_4bit.safetensors").write_bytes(b"x" * 10)
        assert packed.drafter_for(model) == str(nested)

    def test_a_drafter_beside_a_symlinked_model_is_found(self, tmp_path):
        """A model dir may be a symlink, so the drafter sits beside
        the *target*. Scanning the link's parent found nothing and silently
        dropped a 12.7 GB model to serial decoding."""
        real = write_packed(tmp_path / "store" / "Model-12.8GB")
        drafter = tmp_path / "store" / "Model-drafter"
        drafter.mkdir()
        (drafter / "manifest.json").write_text(
            json.dumps(
                {
                    "format": "inkling2-dspark-4bit-v1",
                    "weights": "mtp_4bit.safetensors",
                }
            )
        )
        (drafter / "mtp_4bit.safetensors").write_bytes(b"x" * 10)

        link = tmp_path / "models" / "Model-12.8GB"
        link.parent.mkdir()
        link.symlink_to(real)

        assert packed.drafter_for(link) == str(drafter)

    def test_a_missing_drafter_is_not_an_error(self, tmp_path):
        """Serial decoding is correct, just slower; a absent drafter must not
        stop a model from being served."""
        assert packed.drafter_for(write_packed(tmp_path / "m")) == ""

    def test_a_directory_of_unrelated_weights_is_not_a_drafter(self, tmp_path):
        """A wrong 'drafter' would be loaded as one and corrupt decode; the
        format string is the test, not the directory name."""
        model = write_packed(tmp_path / "m")
        other = tmp_path / "m-drafter"
        other.mkdir()
        (other / "manifest.json").write_text('{"format": "something-else"}')
        (other / "mtp_4bit.safetensors").write_bytes(b"x")
        assert packed.drafter_for(model) == ""


class TestServingUsesThePackedRuntime:
    def test_the_launch_is_the_runtime_module_not_mlx_lm(self):
        from mlxshard.config import LAMQ_PY

        argv = packed.serve_argv(model_path="/models/m")
        assert argv[:4] == [str(LAMQ_PY), "-m", "runtime_mlx", "serve"]
        assert "mlx_lm.server" not in argv

    def test_the_served_context_is_passed_explicitly(self):
        """The default would drift from what `mlx ps` and omp advertise."""
        argv = packed.serve_argv(model_path="/models/m")
        assert argv[argv.index("--context") + 1] == str(packed.context_window())

    def test_sharding_a_packed_model_is_refused_before_loading(self, tmp_path):
        """It has no shard(), so a shard request must fail immediately rather
        than cold-load 12.7 GB on both machines first."""
        model = write_packed(tmp_path / "m")
        started = pair.start(None, str(model), mode="shard")
        assert started.ok is False
        assert "one Mac" in started.detail


class TestTheContextWindowIsTheServedOne:
    def test_a_packed_model_reports_the_enforced_window_not_the_trained_one(
        self, tmp_path, monkeypatch
    ):
        """Its config declares 1,048,576 tokens; the server refuses past 32k.
        Advertising the trained window makes clients plan rejected turns."""
        assert packed.context_window() == 32768
        assert packed.context_window() != 1048576


class TestStopReachesThePackedServer:
    def test_the_process_pattern_matches_both_launcher_spellings(self):
        """The console script's argv starts with `.../bin/lamq`, the module form
        with `-m runtime_mlx`. Matching one left a live server on the port."""
        pattern = re.compile(SERVER_PATTERN)
        assert pattern.search("/venv/bin/python /venv/bin/lamq serve /models/m --port 8420")
        assert pattern.search("/venv/bin/python -m runtime_mlx serve /models/m --port 8420")

    def test_a_one_shot_generate_is_not_killed(self):
        """`pkill -f` matches the whole argv, so a bare `lamq` would kill a
        generate run that has nothing to do with serving."""
        pattern = re.compile(SERVER_PATTERN)
        assert not pattern.search("/venv/bin/lamq generate /models/m -p hello")
        assert not pattern.search("/venv/bin/python -m runtime_mlx generate /m")


class TestPipelineFlagIsGated:
    """`--pipeline` is not universal, and passing it to an architecture without
    `pipeline()` kills rank 1 while rank 0 serves HTTP 503 forever.

    Measured on Qwen3-14B: `qwen3` implements tensor `shard()` but no
    `pipeline()`, so its shard column could never start. `qwen3_moe` (the coder)
    implements both.
    """

    def _argv(self, model_type, mode="shard"):
        import json as _json
        import tempfile
        from pathlib import Path as _Path

        from mlxshard import pair

        d = _Path(tempfile.mkdtemp())
        (d / "config.json").write_text(_json.dumps({"model_type": model_type}))
        return (
            pair.rank0_command(pair.CLUSTER_DEFAULT, str(d), mode=mode),
            pair.rank1_command(pair.CLUSTER_DEFAULT, str(d), mode=mode),
        )

    def test_an_architecture_without_pipeline_gets_no_flag(self):
        rank0, rank1 = self._argv("qwen3")
        assert "--pipeline" not in rank0
        assert "--pipeline" not in rank1

    def test_an_architecture_with_pipeline_gets_it_on_both_ranks(self):
        rank0, rank1 = self._argv("qwen3_moe")
        assert "--pipeline" in rank0
        assert "--pipeline" in rank1

    def test_both_ranks_always_agree(self):
        """One rank with the flag and one without form different groups."""
        for model_type in ("qwen3", "qwen3_moe", "qwen3_5"):
            rank0, rank1 = self._argv(model_type)
            assert ("--pipeline" in rank0) == ("--pipeline" in rank1)

    def test_single_mode_never_passes_pipeline(self):
        rank0, _ = self._argv("qwen3_moe", mode="single")
        assert "--pipeline" not in rank0


class TestShardPreflightChecksThePeer:
    """A shard launch must refuse before spawning when the peer lacks the weights.

    Measured: with the model absent from the peer, rank 1 handed the local path
    to huggingface_hub, which rejected it as a malformed repo id ("Repo id must
    be in the form 'repo_name'") while rank 0 answered HTTP 503 for a minute.
    Nothing in that output named the real fault.
    """

    #: Distinguishes "no probe override" from "the agent gave no answer".
    _DEFAULT = object()

    def _shell(self, *, present: bool, probe=_DEFAULT):
        """A Shell double for preflight: only the agent probe is exercised.

        There is no ssh branch in the read path any more, so `remote` raises:
        a read that still reached for ssh would fail here, not pass quietly.
        """
        from mlxshard.shell import Shell

        answer = {"present": present} if probe is self._DEFAULT else probe

        class Fake(Shell):
            def __init__(self):
                self.cluster = None

            def probe(self, kind, **kwargs):
                return answer

            def remote(self, cmd, *, timeout=120, stdin=None):
                raise AssertionError("the read path must never call ssh")

        return Fake()

    def _model(self, tmp_path, model_type="qwen3"):
        import json

        (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
        return str(tmp_path)

    def _cluster(self):
        """A cluster with a peer, since these tests are about the peer checks.

        Without one the preflight refuses at the no-peer guard before reaching
        either check, so every test here would pass for the wrong reason.
        """
        import dataclasses

        from mlxshard import pair

        return dataclasses.replace(pair.CLUSTER_DEFAULT, peer_override="peer@example.test")

    def test_refuses_when_the_peer_lacks_the_model(self, tmp_path):
        from mlxshard import pair

        refused = pair._shard_preflight(
            self._cluster(), self._model(tmp_path), self._shell(present=False), 0.0
        )
        assert refused is not None and refused.ok is False

    def test_the_refusal_names_the_sync_command(self, tmp_path):
        """The message must say what to DO — the old failure said nothing useful."""
        from mlxshard import pair

        refused = pair._shard_preflight(
            self._cluster(), self._model(tmp_path), self._shell(present=False), 0.0
        )
        assert "sync mirror" in refused.detail
        assert tmp_path.name in refused.detail

    def test_proceeds_when_the_peer_has_the_model(self, tmp_path):
        from mlxshard import pair

        # write_hostfile will fail without a real link; assert only that the peer
        # check itself did not refuse, by looking at the reason.
        refused = pair._shard_preflight(
            self._cluster(), self._model(tmp_path), self._shell(present=True), 0.0
        )
        assert refused is None or "peer does not have" not in refused.detail

    def test_an_unanswerable_probe_does_not_refuse_the_start(self, tmp_path):
        """No agent answer must not block a launch that might work — the start
        itself fails loudly if the peer genuinely cannot load."""
        from mlxshard import pair

        broken = self._shell(present=False, probe=None)
        refused = pair._shard_preflight(self._cluster(), self._model(tmp_path), broken, 0.0)
        assert refused is None or "peer does not have" not in refused.detail

    def test_a_definite_absence_must_refuse(self, tmp_path):
        """`{"present": False}` is an answer, and an absent model must refuse.

        Shipped this backwards once: treating every non-answer as "present" is
        right, but treating a real "absent" the same way meant the check never
        fired.
        """
        from mlxshard import pair

        shell = self._shell(present=False, probe={"present": False})
        assert pair._peer_has_model(self._model(tmp_path), shell) is False

    def test_no_answer_means_unknown_and_must_not_refuse(self, tmp_path):
        """An unreachable agent is no answer, not a verdict."""
        from mlxshard import pair

        shell = self._shell(present=False, probe=None)
        assert pair._peer_has_model(self._model(tmp_path), shell) is True
