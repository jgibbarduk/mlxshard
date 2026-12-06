# Flakiness investigation: the intermittent unit-test failures

Date: 2026-12-06. Read-only investigation, no fix applied.

## Verdict

**Not random, not environmental, and not one test.** It is a deterministic test
isolation defect: four tests reach the real ring port 5555 and fail whenever
anything else holds it. Reproduced on demand, twice, with a controlled holder.

## The mechanism

`pair.start` checks the ring port before spawning:

```python
# pair.py:941
if not _port_free(cluster.ring_port):
    return StartResult(False, f"ring port {cluster.ring_port} is still in use ...")
```

`Cluster` has `ring_port: int = RING_PORT`, and `RING_PORT` is
`int(os.environ.get("SHARDLY_RING_PORT", "5555"))` at import. A test that writes
`Cluster(hostfile=tmp_path / "hosts.json")` therefore carries the REAL port, and
`_port_free` asks `lsof` about the machine's actual 5555.

`tests/conftest.py` redirects exactly one real resource, the registry, and says
so in a comment at line 13: "It also points the REGISTRY at a temp file, because
the suite and the tool share one." The ring port is the same class of shared
resource and has no such redirect.

## Reproduction (both runs, clean machine, no model server)

Held 5555 with a throwaway listener, then ran the suites.

Run 1, two tests:

```
FAILED test_core.py::test_start_fails_clearly_when_rank0_never_listens
  assert 'never listened' in 'ring port 5555 is still in use ...'
FAILED test_core.py::TestServingMode::test_single_mac_command_has_no_ring_environment
  StartResult(ok=False, detail='ring port 5555 is still in use ...')
2 failed in 2.61s
```

Run 2, three suites (wider sweep):

```
FAILED test_core.py::test_rank1_launches_only_after_rank0_listens
  AssertionError: rank 1 must still launch
FAILED test_core.py::test_start_fails_clearly_when_rank0_never_listens
FAILED test_core.py::TestServingMode::test_single_mac_command_has_no_ring_environment
FAILED test_mode_policy.py::TestStartUsesTheContext::test_start_accepts_a_context_estimate_and_applies_the_policy
  AssertionError: a long context must shard
4 failed, 297 passed in 47.82s
```

Releasing the port makes all of them pass. The same set failed and passed
across this session's runs, and each time the observed failure text named the
real port.

## Which tests are affected

Four call `pair.start` without stubbing `_port_free`. Verified by grep: none of
them stubs it.

| test | file |
|---|---|
| `test_start_fails_clearly_when_rank0_never_listens` | `tests/unit/test_core.py:367` |
| `test_rank1_launches_only_after_rank0_listens` | `tests/unit/test_core.py:359` |
| `TestServingMode::test_single_mac_command_has_no_ring_environment` | `tests/unit/test_core.py:443` |
| `TestStartUsesTheContext::test_start_accepts_a_context_estimate_and_applies_the_policy` (the one reported as a one-off flake) | `tests/unit/test_mode_policy.py:139` |

Two more tests call `pair.start`. `test_learned_behaviour.py:378` aborts inside
the swap guard, which runs before the port check, so it is genuinely unaffected
(`pytest.raises(Abort)` and the observed message confirm it). `:849` passed with
the port held and was not traced to its exit path.

## Why the "one-off flake" was actually this

Three agents independently reported a single failure that never reproduced, in
different tests each time. Each of those tests is in the affected set above, and
each was run while a real model server or a leftover supervisor had 5555 bound at
some point during this session. The flake signature (different test each time,
passes in isolation, always after a run that touched the real pair) is exactly
what port contention produces.

## Why it is not just cosmetic

The failure mode is not a test that reports a port problem. It is a test that
asserts something else entirely and reports a misleading message:

- `assert 'never listened' in 'ring port 5555 is still in use'` reads like a
  `pair.start` bug, not a test-isolation bug.
- `assert 'a long context must shard'` reads like a mode-policy bug.

Both were real-looking assertions about the code under test, failing for a
reason that has nothing to do with that code. That is how a flake hides a
genuine regression: a future real failure in `pair.start` looks identical to
this.

## Root cause, stated once

`tests/conftest.py` isolates the registry but not the ring port. The fix belongs
there, not in four individual tests: a session-scoped autouse fixture that
rebinds the ring port to a free ephemeral one (or patches `pair._port_free` to
True), so no test can ever observe the machine's real 5555.

## Recommended fix shape (not applied)

1. In `tests/conftest.py`, an autouse fixture that makes the ring port
   non-observable: either bind `config.RING_PORT` to 0 and let the OS pick, or
   monkeypatch `pair._port_free` to return True unless a test explicitly opts in
   to the contention path.
2. Keep one test that deliberately binds the port and asserts the refusal
   message, so the contention branch stays covered. Today no test covers it.
3. Add a pin: hold 5555 in a fixture and assert the four tests still pass. That
   is the pin that would have caught this.

## What I did not do

No fix, per the read-only rule. No audit of `swap_used_fraction` or
`local_working_set` call sites for the same class of leak, beyond noting they are
the other two real-probe functions a test could reach.
