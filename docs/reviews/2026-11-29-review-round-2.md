# Code review + audit — `2e5b5ee..2c09176` (MLXS-20, MLXS-21, format gate)

Four reviewers in parallel — security-reviewer, code-reviewer, architect-reviewer,
content-quality-editor — each reading the whole diff, plus a fifth agent verifying
six third-party claims against primary sources (OpenSSH man pages, CPython docs,
RFC 9110, Apple docs).

**Verified at close**, after the last edit: `691 passed` (`pytest tests/unit -q`,
128 s); `ruff check` and `ruff format --check` clean across `src/ tests/ scripts/`.

## The finding that mattered: a ceiling read from the wrong source

`models.context_budget` picked the shard prefill ceiling from the **configured**
`SHARDLY_PREFILL_STEP`, which is read at import time. But the step that decides
whether a prefill OOMs is the one the **running server** was started with.

So a process that computed a budget after `SHARDLY_PREFILL_STEP=128` was exported,
against a server actually started at 256, would advertise the 40,000-token
step-128 ceiling for a pair whose measured wall is 32,000. That is exactly the
failure the ceiling exists to prevent — *omp plans a turn the server refuses* —
and it is silent, because both numbers are individually defensible.

Now the live argv wins. `SHARDLY_PREFILL_STEP=128` and a live `--prefill-step-size
128` agree on 24,000 today (swap pressure is the binding cap at 92%).

**The test-suite consequence was its own bug**, and worth recording: four
separate assertions about the 32k-vs-40k ceiling started answering from whatever
was serving on the developer's Mac — green on an idle machine, red the moment a
pair was up at step 128, and reading exactly like a code regression. Fixed with
an autouse `conftest` fixture plus a `live_prefill_step` marker for the tests
that are *about* that function.

## Same class one level up: three spellings of "where is the peer's agent"

`sync.py`, `agentcli.py` and `shell.py` each wrote `peer.rsplit("@", 1)[-1]`, and
**only the sync copy consulted `SHARDLY_AGENT_URL`**. That variable exists for the
peer whose name is an ssh alias rather than a literal IP — so it was honoured on
the token path and silently ignored on the read path, which is every
cross-machine question. This is verbatim the defect MLXS-21 had just cured for
`SRC_ROOT`, one level over. Now one `config.peer_agent_host()`, with an AST guard
narrowed to the `"@"` split (a guard that flags `.rsplit(".", 1)` on a filename is
friction, not protection).

## Two misdiagnoses, each verified against the source

| surface | said | actually |
|---|---|---|
| doctor, peer 403 | "its token differs; run `sync token`" | On `/health` a 403 comes **only** from `_origin_ok`/`_host_ok`; `bearer_ok` answers 401. No amount of token sync fixes a Host rejection. Now split: 401 names the token, 403 names the Host allowlist. |
| `sync`, silent peer | "the peer's agent is not installed (or down)" | `Shell.probe` returns `None` **before dialling** when *this* Mac has no token. The commonest cause was reported as a fact about a machine that was never contacted — and `sync token` then failed on the same missing local file. Now names the local gate and `agent install`. |

## The message that was false in both directions

`_SHARED_TOKEN_WARNING` asserted "the token is shared with the peer" and was
printed on a single-Mac install, where the very next line says there is no peer.
My first fix over-corrected to "the peer does NOT hold this token yet" — false
after a sync. The reviewer caught that within the same session.

Final shape: **silent** without a peer, an invariant true in both pair states
("the peer holds a copy only after `sync token`"), and the flat consequence
printed by `sync token` itself at the moment it becomes true.

## Security: no blocking findings

Independently confirmed, with file:line:

- **No token in argv, env, logs, shell history, or a weak-mode temp file** — on
  either machine. The program rides ssh **stdin** (a kernel pipe), the secret is
  embedded as a `repr()` bytes literal (verified injective against a token
  containing quotes, backslashes, newlines, NUL, `$(id)` and `rm -rf /`), and
  failure-path logs echo only the peer's stderr, never its stdout.
- **The base64 channel fails closed.** stdout contamination either raises a
  `ValueError` or yields junk, which `/reload` then 401s.
- **Symlink-safe.** `write_bytes_atomic` replaces the directory *entry*, so a
  pre-planted symlink is replaced, not followed.
- **`rc 0` has no false path**: it requires `/health` 200 with the new token,
  which proves the agent's in-memory bytes are the new ones.

## Verified third-party claims

Five of six confirmed against primary sources. The sixth is worth stating
plainly: **the directory-`fsync` durability guarantee is unproven on APFS.**
Neither Apple's `fsync(2)`/`rename(2)` docs nor the OpenSSH pages state that a
directory fsync makes a rename's directory entry durable, and Apple's own forum
thread says they could not find such a statement. The code's write-temp → fsync
→ rename → dir-fsync is the standard best practice and harmless; it should not
be *described* as a documented APFS guarantee.

Also confirmed: `token_urlsafe(32)` = 256 bits, 43 URL/header-safe chars;
`BatchMode=yes` fails rather than prompting; `ssh` propagates the remote exit
status but returns 255 for its own failures (so "any non-zero = the peer
refused" is imprecise, though no caller is harmed); RFC 9110 §5.1 makes
field-name case-insensitivity mandatory, which is what made the lowercase
`authorization:` fix a correctness fix rather than a preference.

## Format gate

`2c09176` applied `ruff format` to the tree (50 of 56 files) and added
`format --check` to `task lint` and CI. Spot-checked for behaviour change: none
found; the two suspicious hunks (the discover sort key, the bench grade f-string)
are rewrap-identical. `scripts/` was reformatted but no gate covered it — now
covered in all four command sites, and `task lint:fix` formats so it cannot hand
back a tree that fails the `lint` task beside it.

## Recorded, not fixed

- **Peer-side importability is now load-bearing.** `sync token` runs
  `from shardly import config, launchd, store` on the peer, while the plan said
  the agent needs "no packaging beyond copying `agent.py`". Corrected in the
  plan: the package must be importable there (true of any pair running
  `shardly` on both Macs).
- **Guard blind spots, both latent, neither false-green:** the import guard
  observes a plain `import` only, so a *function-local* back-import from
  `agentclient` would evade it; the `parents[N]` guard does not see
  `.parent.parent`, and excludes `config.py` (where a second derivation would be
  invisible). Both are honest design trades, named in the guards' docstrings.
- **`mirror_token`'s refusal exits 1, not 3.** The subprocess exits 3; the user's
  command returns 1. The reason survives in the message, so nothing is hidden.
- **The token feature's extraction trigger:** when a second token verb (per-host
  tokens, rotation) arrives, move the concern out of `sync.py`. One verb does not
  earn a module.
