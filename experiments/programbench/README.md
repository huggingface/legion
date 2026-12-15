# ProgramBench

The [ProgramBench dataset](https://huggingface.co/datasets/HuggingFaceSwarms/ProgramBench/tree/fdf7efadb9f42aeec6459765c1cd3172aef629b8) contains 200 cleanroom reconstruction tasks. Each task gives the agent a compiled `./executable` and its documentation in `/workspace`; the agent writes an original program and a `./compile.sh` that builds `./executable` from it. The verifier rebuilds the submission in a separate sandbox and runs the task's hidden tests: the reward is the fraction that pass. Each task carries the upstream LICENSE and ATTRIBUTION files of its tests; the programs' and images' own terms apply.

The sweeps run the 160 tasks listed in [programbench-tasks.yaml](programbench-tasks.yaml): those whose Harbor reference solution (the oracle) scores at least 0.95 within a 30-minute verifier timeout on Podman. 93 of them score 1.0. The other 40 tasks are excluded: 30 score below 0.95, 3 fail verification with `ENAMETOOLONG` on Podman's `fuse-overlayfs` storage, and 7 exceed the verifier timeout.

| Spec | Evaluation |
| --- | --- |
| [serial.yaml](serial.yaml) | One agent on its own: `serial` |
| [team.yaml](team.yaml) | Four agents building one program in a shared repository, with a message board: Team@4 |

All specs use Qwen/Qwen3.5-9B with thinking off and default to local compute with Podman. Runs are bounded by wall-clock time, not output tokens: team agents work for up to 2 hours (`serial` for 6 hours) from their first turn, then get a final round of at most 20 minutes. Turns time out after 30 minutes, each prompt allows up to 1,000 model calls (`limits.agent_max_turns`), and each bash command may run for up to 10 minutes (`limits.command_timeout_seconds: 600`) so Rust and C++ builds can finish. `limits.run_timeout_seconds` is 3.5 hours for the team and 7.5 hours for `serial`, which leaves room for the final round and the verifier. Both arms ask for a `./compile.sh` that produces a self-contained `./executable` binary or standalone bundle rather than importing loose source files from `/workspace/<program>/`.

The team's controller-managed loop recovers a timed-out (`stuck`) agent with `loop.resume_prompt`: after 60 seconds, it can send a recovery prompt, at most once per 30 minutes. The prompt asks for a useful checkpoint within 10 minutes before ending the turn. Starting the next turn clears `stuck`; a non-timeout `turn_ended` event resets the nudge count even if the next loop round starts before an idle heartbeat. `loop.max_nudges: 12` covers serial's six-hour loop or a team run extended to six hours. Pauses, budget stops and completed loops suppress nudges; the normal final-round policy still applies.

Serial runs, including [the sweep](sweep-serial.yaml), record workspace changes every 10 minutes (`snapshot_interval_s: 600`) and attempt a final snapshot on normal exit. Snapshots require Git 2.25 or newer in the task image and skip `./executable`, which the verifier rebuilds from source. To grade intermediate versions, use the first-parent history of the `snapshots` branch in the exported `<job>/local_repo/repository.bundle`. For teams, use accepted updates to `main` in `repository.json`. See [snapshot trajectories](../../docs/export.md#snapshot-trajectories) for requirements and exclusions.

Serial uses a worker-side `turn_end` loop by default: after a timeout, the worker retries with the regular loop prompt and backoff, usually before a controller nudge is due. Its `resume_prompt`, ten-minute checkpoint instruction and `max_nudges: 12` are controller fallbacks, used if inference admission limits make its loop controller-managed. See [loop recovery](../../docs/loop.md#spec) for the full policy.

To extend the team loop to six hours, also extend the overall run timeout to leave room for finalization and grading:

```sh
uv run legion launch experiments/programbench/team.yaml \
  --loop.while.until 6h --limits.run_timeout_seconds 27000
```

In `team.yaml`, each agent's `/workspace` is a checkout of one repository on the worker ([shared repository](../../docs/local-repo.md)). `main` starts empty, the reference executable and documentation stay untracked, and agents sync, commit and publish small changes to `main`. Agents are prompted again every 20 minutes when idle, and sooner on @mentions or thread replies, capped at six wake prompts per agent per hour; board notices also surface on regular turns. Each loop prompt asks agents to read the board and sync from `main` first. [team.md](team.md) asks them to claim work early, share new code or concrete blockers, and keep implementing missing behavior. They run `./compile.sh` and check that it succeeds before every push to `main`, and check teammates' changes against the reference `./executable`. In the final round they stop pushing and sync from `main`, so each Trial grades the team's program. The task image needs `git` 2.9 or newer.

Start an OpenAI-compatible vLLM server with tool calling enabled, reachable from the controller and Trial containers. Set `HF_TOKEN` if required for dataset access. If inference requires authentication, set `INFERENCE_API_KEY_ENV` to the name of the variable holding the key. The pinned tasks use allowlist networking; use Podman or local Docker as described in the [local guide](../../docs/local.md). Each task's `task.toml` asks for 12 CPUs and 8 GiB per Trial. Choose a task with `TASK_ID` (default `rvben--rumdl.2d75c4d`) and a team size with `N` (default 4):

```sh
export SERVER_URL=http://model-host:8000/v1
TASK_ID=wfxr--csview.8ac4de0 uv run legion launch experiments/programbench/team.yaml
uv run legion export .legion/team-4-YYYYMMDD-HHMMSS --output_dir exports/team
uv run legion results exports/team --metric reward
```

For the 160 tasks, configure a [Slurm profile](../../docs/slurm.md), export `VENV` and `BUCKET_ID`, and use the same profile, endpoint and output root when resuming. The team sweep runs 17 CPUs and 32G per worker, the serial sweep 9 CPUs and 16G. Each sweep's `run_timeout` (4 hours for the team, 8 hours for `serial`) leaves 30 minutes past `run_timeout_seconds` for startup and grading. Export the team results before starting the serial sweep: `--match-tokens` caps each serial task's output tokens at the team's total output tokens on that task, with the 6-hour limit still in force. Without `--match-tokens`, only the 6-hour limit bounds `serial`.

```sh
sweep_mode() {
  mode=$1
  shift
  uv run legion sweep "experiments/programbench/sweep-$mode.yaml" --profile hfc-slurm \
    --inference.urls "$SERVER_URL" --secrets secrets.env --root "runs/programbench-$mode" "$@"
}
sweep_mode team
uv run legion export runs/programbench-team --output_dir exports/team
sweep_mode serial --match-tokens exports/team
uv run legion export runs/programbench-serial --output_dir exports/serial
uv run legion results exports/serial exports/team --metric reward --baseline serial
```

`--metric reward` compares the hidden-test pass rate rather than all-or-nothing accuracy. `serial` reports its single Trial. Team@4 is the team's mean Trial reward: in the final round every agent syncs its workspace from `main`, so each Trial grades the team's shared program. Latency is derived from recorded token usage and configured throughput rates, not measured wall-clock time. See the [results guide](../../docs/results.md) for scoring, rate overrides and limitations.
