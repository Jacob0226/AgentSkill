---
name: reserve-crusoe
description: >-
  Reserve three exclusive 8-GPU nodes on the Crusoe amd-aifw-sglang-v2 partition in
  two weekly blocks: Monday 07:00 → Wednesday 07:00 (2d) and Wednesday 07:00 →
  Saturday 07:00 (3d) Asia/Taipei. Use when the user asks to borrow, reserve, or
  hold Crusoe or amd-spur nodes, says 借 node / 預約 node, or asks to fix a
  Jacob_GLM_hold job stuck in JobHoldMaxRequeue.
---

# Reserve Crusoe nodes

Standing reservation. Do not invent a different start time, duration, or node count unless the user explicitly overrides it for that request.

| | |
|---|---|
| Block 1 | Monday 07:00 → Wednesday 07:00 Asia/Taipei (48h / `2-00:00:00`) |
| Block 2 | Wednesday 07:00 → Saturday 07:00 Asia/Taipei (72h / `3-00:00:00`) |
| Nodes | 3 exclusive nodes per block, 8 GPUs each |
| Partition | `amd-aifw-sglang-v2` (partition `MaxTime=3-00:00:00`) |
| Account / QoS | `amd-aifw-sglang-v2` / `amd-aifw-sglang-v2-qos` |
| Weekend | nothing new starts Saturday or Sunday |

Cluster timestamps are UTC. 07:00 Taipei is 23:00 UTC the previous day. Partition `MaxTime` is 3 days (`3-00:00:00`), so the 2-day + 3-day split covers Monday 07:00 through Saturday 07:00 continuously without daily re-queuing. Do not pass `--requeue`.

The batch script sleeps until the block's scheduled 07:00 Taipei end and then exits. `--time` is only the Slurm cap, counted from the actual start. A job that starts late still releases the node at the block's end time, so it is not still holding a node when the next block becomes eligible at 07:00.

`amd-aifw-di` is no longer on this user. `amd-aifw-sglang` no longer exists; sbatch rejects it with "partition not found". Do not submit to either. This account has no per-user job or node cap. Three running holds do not cause Spur to reject the next three. Those jobs are already pending from Sunday. The `amd-aifw-sglang-v2-qos` group node cap is 8, shared with everyone on the account. If it is full the jobs stay pending; they are not cancelled.

`--begin` only delays eligibility. It does not reserve a node. Priority caps at 11000, tied with the rest of the queue, so submitting earlier does not make these jobs first. Say that when a job is pending `Resources`.

## Run the script

Do not hand-write `sbatch`. From any cwd:

```bash
python3 ~/AgentSkill/crusoe/reserve-crusoe/scripts/reserve_crusoe.py
```

- No dates: cover weekly blocks still open through Friday of this week. On Saturday or Sunday, cover next week's Mon–Wed and Wed–Sat blocks.
- Skip dates: `crusoe/reserve-crusoe/skip-dates.txt`, one `YYYY-MM-DD` per line (blank lines and `#` comments ignored). Listing a block's start date (Monday or Wednesday) skips that block. The Sunday timer reads this file, so a date stays skipped on later weeks until the line is removed.
- Every Sunday 08:00 Asia/Taipei a user timer on `crsuse2-slog-006` runs this script with no arguments, which books the coming week's two blocks. Units: `~/.config/systemd/user/reserve-crusoe.timer` and `.service`. `~/.config` is shared by all login nodes, so the timer is enabled everywhere; the service has `ConditionHost=crsuse2-slog-006` so only 006 submits (on 11/22 both 006 and 007 fired in the same second and booked every day twice). Keep that line. Leave it alone unless the user asks to change the schedule. Do not submit that week a second time by hand after the timer has run.
- A later end date: add `--through YYYY-MM-DD` (Taipei date, inclusive).
- Preview: `--dry-run`.

The script is idempotent. Pending `Jacob_GLM_hold_*` jobs for a target block on a partition other than `amd-aifw-sglang-v2` are cancelled and replaced. Pending holds on `amd-aifw-sglang-v2` that are not a standard 07:00 block slot are treated as one-off holds the user booked by hand. They are left alone and do not count toward the three, so the script still adds three standard slots on top of them. It never cancels `RUNNING` jobs. A block that already started is filled only for the time left until its scheduled 07:00 end, not a fresh full block.

Job names are `Jacob_GLM_hold_YYYYMMDD_{a,b,c}` using the Taipei date. Attach with `srun --jobid=<id> --pty bash`.

## After it runs

Report every job: id, Taipei window, state, and projected start converted to Asia/Taipei. Controller `StartTime` is UTC.

## JobHoldMaxRequeue

Spur holds a job after 5 requeues. The script releases a held job whose window is still open (`scontrol release`) and cancels one whose window has ended. Do not release a stale hold by hand; it will take a node outside the reservation.
