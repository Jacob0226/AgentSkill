---
name: crusoe-login-node
description: >-
  Keep heavy work off the Crusoe login nodes (crsuse2-slog-*), where each user gets 1 CPU and 4 GiB
  before throttling, shared with the Cursor remote server; run it on a held compute node through
  spur exec instead. Use before parsing torch-profiler traces (*.trace.json.gz), running Python
  analysis over large files, builds, pip installs or wide searches over /shared_nfs on Crusoe, and
  when a tool call on Crusoe comes back "interrupted" or the Cursor session dropped.
---

# Heavy work on Crusoe goes to a compute node

## Why

The login nodes put every user in a cgroup (`/sys/fs/cgroup/user.slice/user-$(id -u).slice`):

| Limit | Value |
| --- | --- |
| `cpu.max` | `100000 100000` = 1 CPU |
| `memory.high` | 4 GiB; above it the kernel throttles every process in the cgroup |
| `memory.max` | 6 GiB |

The Cursor remote server (node processes, about 1 GB) lives in the same cgroup, and the node is shared by about 48 users on 16 cores. One heavy process throttles the Cursor server too. Its pty host misses heartbeats (`No ptyHost heartbeat after 6 seconds` in `~/.cursor-server/data/logs/<session>/remoteagent.log`), the running tool call returns "interrupted", the agent's turn ends, and nothing resumes until the user writes again.

This happened on 12-27 twice, each time while `json.load` read 1000-step SGLang traces (56 MB gzip each, several GB parsed) on `crsuse2-slog-005`: 13:29 UTC (Cursor server restarted 15:18) and 16:14 UTC (no work until 01:30 the next day, with four held nodes idle).

A held compute node (`crsuse2-m2m-v3-*`) has 236 CPUs, about 2.7 TB RAM and host Python 3.12.

## What may run on the login node

- Reading logs and small text files, `rg` over a known small tree, `tail`, `wc`.
- `squeue`, `sbatch`, `scancel`, `scontrol`, `git`, `gh`, editing files.
- Launching work with `spur exec`.

Everything else goes to a compute node: any torch-profiler trace, any Python that loads more than about 100 MB, builds, `pip install`, `docker` work, and searches over all of `/shared_nfs`.

## How to run it on a compute node

1. Find a running hold: `squeue -u $USER -t R -o "%.8i %.32j %N"`. Use a node whose GPUs your own runs may share; the analysis needs no GPU.
2. Launch detached, writing to a file on NFS (`spur exec` blocks until its command exits):

```bash
J=473515   # running job id
O=/shared_nfs/jacchang/<dir>/prof_logs/<name>.txt
spur exec $J bash -c "cd /shared_nfs/jacchang/<dir> && nohup setsid python3 -P tools/<script>.py <args> > $O 2>&1 < /dev/null & disown" < /dev/null
```

3. Poll `$O` from the login node with short waits (at most 25 minutes each), then read the result.

Rules for `spur exec`: one call per node per shell call; never wrap it in `timeout`; never kill a stuck one. Host Python has no torch; use the node's container (`docker exec <container> python3 ...`) when the script needs it.

## Check the cgroup

```bash
U=/sys/fs/cgroup/user.slice/user-$(id -u).slice
cat $U/memory.current $U/memory.high $U/memory.events $U/memory.pressure
```

`memory.current` near `memory.high` and a growing `high` count in `memory.events` mean the session is being throttled.

## After an interrupted tool call

If a tool call on Crusoe returns "interrupted", or the session reconnected, check the cgroup, move the heavy step to a compute node, and continue the task in the same turn. Do not end the turn on the interruption.
