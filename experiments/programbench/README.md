# ProgramBench

The [ProgramBench dataset](https://huggingface.co/datasets/HuggingFaceSwarms/ProgramBench/tree/fdf7efadb9f42aeec6459765c1cd3172aef629b8) contains 200 cleanroom reconstruction tasks. Each task gives the agent a compiled `./executable` and its documentation in `/workspace`; the agent writes an original program and a `./compile.sh` that builds `./executable` from it. The verifier rebuilds the submission in a separate sandbox and runs the task's hidden tests: the reward is the fraction that pass. Each task carries the upstream LICENSE and ATTRIBUTION files of its tests; the programs' and images' own terms apply.

The sweeps run the 160 tasks listed in [programbench-tasks.yaml](programbench-tasks.yaml): those whose Harbor reference solution (the oracle) scores at least 0.95 within a 30-minute verifier timeout on Podman. 93 of them score 1.0. The other 40 tasks are excluded: 30 score below 0.95, 3 fail verification with `ENAMETOOLONG` on Podman's `fuse-overlayfs` storage, and 7 exceed the verifier timeout.

| Spec | Evaluation |
| --- | --- |
| [serial.yaml](serial.yaml) | One agent with the output budget of four: `serial` |
| [team.yaml](team.yaml) | Four agents building one program in a shared repository, with a message board: Team@4 |

All specs use Qwen/Qwen3.5-9B with thinking off and default to local compute with Podman. Team agents work for up to 2 hours (`serial` for 6 hours) from their first turn, with 32,768 output tokens each and 2,048 more for the final round; `serial` gets 137,216 plus 2,048. Both arms ask for a `./compile.sh` that produces a self-contained `./executable` binary or standalone bundle rather than importing loose source files from `/workspace/<program>/`.

In `team.yaml`, each agent's `/workspace` is a checkout of one repository on the worker ([shared repository](../../docs/local-repo.md)). `main` starts empty, the reference executable and documentation stay untracked, and agents sync, commit and publish small changes to `main`. Agents are prompted again every 20 minutes when idle, and sooner when a teammate posts on `#general`. [team.md](team.md) asks them to split the program into components early, run `./compile.sh` and check that it succeeds before every push to `main`, and in the final round stop pushing and sync from `main`, so each Trial grades the team's program. The task image needs `git` 2.9 or newer.

Start an OpenAI-compatible vLLM server with tool calling enabled, reachable from the controller and Trial containers. Set `HF_TOKEN` if required for dataset access. If inference requires authentication, set `INFERENCE_API_KEY_ENV` to the name of the variable holding the key. The pinned tasks use allowlist networking; use Podman or local Docker as described in the [local guide](../../docs/local.md). Each task's `task.toml` asks for 12 CPUs and 8 GiB per Trial. Choose a task with `TASK_ID` (default `rvben--rumdl.2d75c4d`) and a team size with `N` (default 4):

```sh
export SERVER_URL=http://model-host:8000/v1
TASK_ID=wfxr--csview.8ac4de0 uv run legion launch experiments/programbench/team.yaml
uv run legion export .legion/team-4-YYYYMMDD-HHMMSS --output_dir exports/team
uv run legion results exports/team --metric reward
```

For the 160 tasks, configure a [Slurm profile](../../docs/slurm.md), export `VENV` and `BUCKET_ID`, and use the same profile, endpoint and output root when resuming. The team sweep runs 16 CPUs and 32G per worker, the serial sweep 8 CPUs and 16G. Export team results before starting the serial sweep with per-task token budgets matched to team usage. Without `--match-tokens`, serial uses its configured budget.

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
