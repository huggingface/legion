---
name: grade-trajectories
description: Grade intermediate commits from Legion team or solo exports with the original Harbor verifier and report reward against derived latency.
---

# Grade trajectories

Use this for any continuous-reward Harbor coding benchmark whose Linux task
verifier can score a restored workspace, including Harbor tasks for ProgramBench,
EdgeBench, RE-Bench, MLE-bench, Commit0 and KernelBench. Each uncached commit
gets a fresh Harbor Trial with no model calls.

## Run locally

The grader runs in the Legion project environment to reuse Harbor and Legion replay.
From the checkout, run `uv sync --all-extras`. Choose one [exported
job](../../../docs/export.md#snapshot-trajectories) containing
`local_repo/repository.bundle` and `latency.jsonl`. Preview the plan without
starting containers or writing grades, then grade and inspect the result.

```bash
job=exports/run-01
scripts=.agents/skills/grade-trajectories/scripts
uv run "$scripts/grade_snapshots.py" "$job" --dry-run
uv run "$scripts/grade_snapshots.py" "$job" --workers 2 --max-snapshots 12
uv run legion results "$job" --json
```

Podman is the default. Use `--engine docker` for a local Docker daemon.
The task image needs Bash, GNU coreutils and findutils, plus Git for solo
history. Use the pinned task in `snapshot-task.json` or pass `--task DIR`
containing `task.toml`. Solo restore uses the task workdir or the image's
`WORKDIR`. Team exports must record the workspace and seed commit.
Use `--workspace /workspace` to override the restore path,
`--reward-key score` for a different metric and repeated `--verifier-secret NAME`
for required host variable names. Keep secret values out of command lines.

## Run on Slurm

Submit from the synced checkout on shared storage. The wrapper sets up
node-local rootless Podman and cleans up on exit. Inside an existing allocation,
run the wrapper directly on the allocated node.

```bash
sbatch --wait --partition=hopper-cpu --nodes=1 --cpus-per-task=8 \
  .agents/skills/grade-trajectories/scripts/grade_snapshots_slurm.sh \
  exports/run-01 --workers 2 --max-snapshots 12
```

## Read the result

The grader samples up to 12 tips by elapsed time, always ending with HEAD.
Use `--spacing log-time` for denser early samples. Teams use accepted main
updates with fractional server timestamps (`push_log`), falling back to the
known seed and HEAD without a push log (`seed_head`). Solo runs follow
`snapshots` first parents (`first_parent`). Solo and `seed_head` cutoffs are
approximate because Git records whole seconds. Without a push log, the HEAD
cutoff uses the later of the commit time and the last replay event.

The job's `trajectory.json` has format `legion-trajectory/1`. Each entry in
`snapshots` contains `commit`, Unix `timestamp`, `wall_s`, `derived_lat_s`,
`prefix_output_tokens` and `reward`. [Legion results](../../../docs/results.md#snapshot-trajectories-in-json)
includes the document in `trajectories[].trajectory` for the selected job or export.
Replay uses rates recorded in `latency.json` and includes events at the cutoff.
Missing required or malformed board files stop grading before any Trial starts.
Incomplete replay, including unresolved prompt messages, sets `latency_complete`
to false and `derived_lat_s` to null. See `latency_evidence` for affected agents.
Rewards and prefix token counts remain available.

A zero reward is a score. A failed Trial leaves `reward` null, sets `complete`
to false and records a scrubbed error in `grading_errors`. Exit code 1 means
some grades failed. Exit code 2 indicates a fatal input or setup error.
Rerun with `--retry-errors` to retry failures. The job's
`.snapshot-grades/` holds receipts and scrubbed diagnostics. Successful grades
are reused by commit, task fingerprint, workspace, branch, seed, reward key
and verifier secret names.
