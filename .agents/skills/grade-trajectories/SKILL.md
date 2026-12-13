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

From the Legion checkout, run `uv sync --all-extras`. Choose one [exported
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
The task image needs Bash and GNU coreutils, plus Git and GNU find for solo
history. Use the pinned task in `snapshot-task.json` or pass `--task DIR`
containing `task.toml`. Use `--workspace /workspace` to override the image path,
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
`snapshots` first parents (`first_parent`).

The job's `trajectory.json` has format `legion-trajectory/1`. Each entry in
`snapshots` contains `commit`, Unix `timestamp`, `wall_s`, `derived_lat_s`,
`prefix_output_tokens` and `reward`. [Legion results](../../../docs/results.md#snapshot-trajectories-in-json)
includes the document in `trajectories[].trajectory` for the selected job or export.
Replay uses rates recorded in `latency.json` and includes events at the cutoff.
Check `latency_evidence` for incomplete sessions. Missing required or malformed
board evidence stops grading before any Trial starts.

A zero reward is a score. A failed Trial leaves `reward` null, sets `complete`
to false, records a scrubbed error in `grading_errors` and returns a nonzero
exit code. Rerun with `--retry-errors` to retry failures. The job's
`.snapshot-grades/` holds receipts and scrubbed diagnostics. Successful grades
are reused by commit, task fingerprint, workspace, branch, seed, reward key
and verifier secret names.
