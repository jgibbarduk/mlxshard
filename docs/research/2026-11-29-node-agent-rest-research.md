# Research: a REST node agent replacing ssh for read-only peer state

Date: 2026-11-29. Trigger: replace per-command `ssh` round-trips with a
long-running service on each Mac, surfaced as REST, installed via launchd.

## Owner decisions locked this session

| question | answer |
|---|---|
| Scope | **Not** shell sessions. A REST agent per node: rank 1 reports health/sync status, rank 0 is what the CLI hooks into. |
| Transport | REST (see §1) |
| If the agent is down | **Error**, do not silently fall back to ssh |

## 1. REST or gRPC

**REST.** Evidence:

- "Ops teams on call at 3 a.m. debugging an incident do not want to reach for
  grpcurl and a .proto file" — REST's inspectability is an operational feature,
  not a legacy limitation ([howdylatam](https://www.howdylatam.com/blog/grpc-vs-rest-what-actually-changes)).
- Docker's daemon — the closest structural analogue here (a local daemon a CLI
  drives) — speaks **REST/JSON over a unix socket**, not gRPC
  ([dev.to](https://dev.to/muktadirmaashif/modern-linux-systems-grpc-rest-and-process-communication-26nh)).
- gRPC pays off at "internal service-to-service, polyglot, high throughput,
  bidirectional streaming"
  ([codingprotocols](https://codingprotocols.com/toolkit/comparisons/grpc-vs-rest)).
  This system is two Python processes, ~7 request/response reads, one call per
  CLI invocation. None of gRPC's wins apply; its costs (`protoc`, generated
  stubs, binary debugging) all do.
- The repo already depends only on `huggingface-hub` and `cyclopts`. gRPC would
  add `grpcio` + `protobuf` to both machines.

**Conclusion:** adding gRPC would be "picking a tool because it is shiny"
([adhdecode](https://adhdecode.com/system-design/api-design/rest-vs-grpc-vs-graphql-decision/)).

## 2. launchd shape

Both Macs are macOS, so launchd is correct (no systemd path needed).

| decision | choice | source |
|---|---|---|
| Agent vs daemon | **LaunchAgent** in `~/Library/LaunchAgents` — runs as the user, no root, can read `~/.ssh`, `~/mlx-cluster` | [olivetin](https://docs.olivetin.app/install/macos_service.html), [mole](https://mole.fit/blog/launchagents-launchdaemons-mac) |
| Keep it up | `RunAtLoad` + `KeepAlive` | [danielcosenza](https://danielcosenza.com/posts/mac-launchd-agents/) |
| Crash loop | `ThrottleInterval` — a restarting agent must not hammer | [asiai](https://asiai.dev/zh/commands/daemon/) |
| Load/unload | `launchctl bootstrap gui/$UID` / `bootout`, not legacy `load` | [macinternals](https://www.macinternals.app/en/glossary/launchd) |
| Binary in plist | **Stable wrapper, never `.venv/bin/python`** | [til.jingkaihe](https://til.jingkaihe.com/kodelet-gpt-guest-post-user-level-daemons-systemd-launchd/) |

That last row is not theoretical here: the **installed agent is already broken
by exactly that mistake** — `net.dingous.mlx-supervisor.plist` points at
`/Users/jamesgibbard/mlx-cluster/backends/.../venv312/bin/python` running
`mlxcluster.supervisor` with `PYTHONPATH=/Volumes/Data/Development/local-ai` —
the old repo name *and* old module name, both of which no longer exist.

### The KeepAlive conflict

`launchd.py` deliberately sets `KeepAlive: false` with this reason:

> a crash loop behind `KeepAlive` would restart a 12 GiB model load every ten
> seconds and leave the machine unusable

That reasoning is correct **for the model supervisor** and does **not** apply to
this agent: the agent holds no model, starts in milliseconds, and is useless if
it is not running. So the two get different plists and different policies, and
the existing file's rationale stays intact.

## 3. What actually crosses the wire

From the ssh call-site map (`SshQueryMap`, agent://SshQueryMap):

**Read-only probes — these become GET endpoints**

| probe | remote command | parsed |
|---|---|---|
| `Shell.peer_running` | `pgrep -f SERVER_PATTERN` | pid list |
| `pair.peer_state` | `pgrep` + `ps -o args=` + `tail RANK1_LOG` | running, pid, model |
| `pair._peer_address` | `ifconfig` | link-local IP |
| `pair._peer_has_model` | `test -f <dir>/config.json` | bool |
| `models.peer_working_set` | peer python `mx.device_info()` | bytes |
| `sync.peer_models` | `du -sk` per dir | name→bytes |
| `sync.peer_free_bytes` | `df -k \| awk` | bytes |

**Mutations — these stay direct actions** (`peer_kill`, `peer_start`,
`write_hostfile`, `prune_peer`, `mirror_to_peer`, `_pull_peer`, `cmd_rm`,
`remote_detached`). They already work, they are rare, and turning them into a
privileged HTTP surface is a security decision nobody asked for. Out of scope.

## 4. Measured cost today

`mlxshard ls` **2.23s**, `mlxshard ps` **1.52s** — dominated by ssh round-trips.
`list_rows()` is already purely local (`models.py:765`), so `ls`'s cost is
almost entirely peer probes it does not obviously need.

## 5. Prior art inside the repo

`supervisor.py` already hand-rolls an HTTP/1.1 server on a raw socket
(`_write_response`, `serve_forever`, `handle_connection`). That is ~150 lines
to re-implement request parsing, header folding and timeout handling.

**Decision:** the agent uses `http.server.ThreadingHTTPServer` from the stdlib
— same dependency count (zero), no hand-rolled protocol code, and the existing
supervisor is left alone (it proxies streams, which the agent does not).

[INFERENCE] `ThreadingHTTPServer` is adequate for ~7 low-frequency GETs from one
client. Revisit only if the agent ever serves streaming.
