# Sweeps on Slurm

`legion sweep` runs an independent matrix of pinned Harbor experiments. It uses
the regular `legion init`, launch and release lifecycle for each cell. Run the
driver on a compute node when the cluster limits long-running login processes.

Use a cluster profile and a private bucket as for a [single Slurm run](slurm.md).
The [s³ aggregation example](../experiments/s3-aggregation/sweep.yaml) uses two
team sizes, exact per-agent task selectors and an existing vLLM endpoint.

```sh
uv run legion sweep experiments/s3-aggregation/sweep.yaml --profile hfc-slurm --plan \
  --inference.urls http://model-host:8000/v1
uv run legion sweep experiments/s3-aggregation/sweep.yaml --profile hfc-slurm \
  --secrets secrets.env --root runs/aggregation-sweep --inference.urls http://model-host:8000/v1
```

Create the named YAML profile as described in [cluster profiles](../README.md#cluster-profiles);
Slurm jobs require `VENV`. With a YAML profile, export it in the driver's environment;
each attempt's `init` saves it in `run.env` unless the run or cluster already sets it.
Export `SLURM_PARTITION` (or set `CTL_PARTITION` and `WORLD_PARTITION`) for controller and
world jobs. The profile's `compute.partition` selects worker jobs. Alternatively,
`--profile cluster.env` supplies these environment settings and `${VAR}` placeholders.
Resume an existing sweep with its original profile and the same overrides.

The YAML names a base `spec` relative to the matrix file, defaulting to `spec.yaml`.
Layers apply in this order: base spec → sweep `overrides:` → YAML `--profile` →
`matrix` axes in name order → CLI `--dotted.arg` overrides → placeholder substitution.
Each matrix axis names one or more choices, each of which can override multiple spec fields.
Profile fields override sweep `overrides:`, so keep per-experiment sizing out of reusable profiles.
Mappings merge, lists and scalars replace, and `null` removes a
field from the base. The matrix expands into one cell per combination. Sweep attempt names are
generated; `--name` is not supported. `--plan` prints JSON, and `--plan --json` is equivalent.

Give each role a loop and pin `task.revision` to a commit SHA. The sweep waits
for every planned agent to finish and grade. `max_runs` bounds concurrent
attempts and `max_agents` optionally bounds their total agent reservation.
`run_timeout` includes startup and defaults to one hour. `stuck_timeout`
defaults to 15 minutes: once every type's loop has stopped and nothing is
pending, an attempt whose remaining agents are still stuck in a turn past
`stuck_timeout` is interrupted so its Trials can close and verify. To complete,
the cell needs graded Trials and a clean drain. If the spec configures an in-run
selector, the cell also needs a recorded selection after release, with every loop
done and the full cohort drained and synced. An incomplete selection yields
`selector_incomplete` unless worker evidence identifies a cause. The sweep-level
selector runs later over completed cells.

Use an output directory outside the experiment folder. Run the same command
again to resume. Legion checks the inputs against the saved plan, adopts
existing attempts before starting new cells, and skips completed cells. It
pauses if an unconfirmed submission (`launching`) or an edited swarm cannot be
verified. Check the attempt's Slurm state and logs before resuming, or use
`legion sweep SWEEP_YAML --root DIR --abandon ATTEMPT_ID` to cancel an open
attempt's Slurm jobs and mark it `abandoned` so a resume can retry it.

Resume fingerprints include the experiment folder contents, the parsed sweep
configuration, and the bytes of `--profile` when supplied. Editing a spec or sweep
file in the experiment folder, or the profile file, changes the fingerprint and
prevents resume.

Sweep controllers run with `CTL_NO_REQUEUE=1` (`sbatch --no-requeue`) so Slurm
does not requeue a reclaimed controller as a zombie; set `CTL_PARTITION` in
`cluster.env` to place controllers on a non-Spot partition. If a running or
draining controller dies or stays unreachable past its grace period, the sweep
cancels that attempt's lingering Slurm jobs, marks only that attempt
`infrastructure_failure` (`controller_lost`), retries it up to
`infrastructure_retries`, and keeps the other attempts running.

A failed checkpoint keeps the current attempt in `draining`, with its controller
and any retained selector servers still owning their slots. The sweep retries
checkpoint acknowledgement with backoff; other cells can use the available slots.
On exhaustion, the attempt entry in `rows.jsonl` and `attempt.json` shows
`checkpoint_blocked: true`. Run the same sweep command to re-arm recovery for
that attempt. If both the controller and Slurm confirm the controller is gone,
resume settles it as `controller_lost`. An explicit `--abandon` tries a
checkpoint on a reachable controller before cancelling the attempt and reports
when uncheckpointed state will be discarded.

An agent whose worker cannot start its Trials leaves its loop with an infrastructure reason
after 3 failed starts in a row ([loop](loop.md)). An example is `egress_probe_failed`, when
Harbor's egress kernel probe keeps failing on that worker. The sweep ends the attempt at once
as `infrastructure_failure` with that reason as its `failure`, in `attempt.json`,
`rows.jsonl` and `legion results`. It retries the attempt on fresh workers rather than waiting
for `run_timeout`.

`infrastructure_retries` defaults to zero. A confirmed infrastructure failure
can get a new attempt directory and run name with an incremented `-rN` suffix.
Legion checks worker accounting and verifier artifacts after release. A
participating slot needs one readable `exit: drained` record for the same worker
and job ID, and a single Slurm allocation that finished `COMPLETED` (`0:0`) or
was `CANCELLED` after draining. A graded zero counts as a completed result.
An accepted early win can complete with unstarted or cancelled peers when the
winner's exact Trial and placement verify. The driver pauses and keeps the
attempt open if Slurm accounting is late. Launch files show submission attempts.
Matching allocation and incarnation evidence can establish a clean drain even if
a failed submission left another launch file. Open legacy attempts use the same
checks, and completed receipts are kept for historical attempts.
[Slurm result preservation](https://github.com/huggingface/legion/issues/121)

The receipt distinguishes confirmed OOM (`worker_oom`), node failure
(`node_fail`), memory self-preemption (`worker_memory_pressure`),
preemption (`worker_preempted`), and termination with ambiguous provenance
(`worker_terminated`). A `SIGTERM` or an exit code of 75 alone is ambiguous.
When more than one job failed, earlier timestamped evidence takes precedence over
later cleanup symptoms. The [results guide](results.md#outcomes) lists receipt
causes and their result outcomes.

`rows.jsonl` has one row per cell with its `run_id`, task pin, input fingerprint,
attempt history (each attempt's `attempt_id` is its run directory's name) and the
selected completed artifact directory. Each attempt's `attempt.json` records the
same `run_id` and its attempt number, so `legion.results.load(<attempt dir>)` gives
matching IDs, with each agent's outcome and reward ([run results](results.md)). Its
`run.env` also keeps the values the spec's `${VAR}`s took from your shell (`VLLM_URL`, say), so
the attempt reads the same offline. The sweep never copies a secret from your shell there:
not a name the spec uses as a key or token, not a secret-looking name, and not a value from
`--secrets`. A value with a line break or a single quote is left out too. Names that `cluster.env`
or `--secrets` set keep those values. `run.env` (mode 600) still holds what `legion init` writes
to it: the per-run tokens and the `--secrets` keys the spec reads.
Each Trial's score is its Harbor verifier's reward; aggregate rewards across cells from
`legion.results`, not a per-experiment scorer ([grading](tasks.md#grade-in-the-verifier)).
`legion results --vote` gives maj@k per cell or across seed cells ([majority vote](results.md#majority-vote)).

## Single-mode sweeps

Give each sweep its own base spec and output root. A matrix axis can point to a YAML
mapping of choices relative to the sweep file. The
[AoPS sweeps](../experiments/aops-math/README.md) share `aops-math-tasks.yaml` on the problem
axis and use `parallel.yaml`, `serial.yaml` and `team.yaml` as their respective specs.

A parallel or team spec can set `selector.enabled: true` to use the workers' model and inference settings
for a controller-side selection after the Trials have finished and synced. The run
stores its choice and call usage before the sweep tears down the controller. Export
with the bucket and compare the resulting summaries using
[`legion results`](results.md#single-mode-results).

A sweep can use `stop_on_success: true` with a trusted `success_check`. The driver's
completion check recognizes the controller's success release, then waits for workers to
drain and Harbor to grade. A sweep with a full cohort uses the verifier results even if
they disagree with the sidecar. A short cohort or cancelled losing Trials require a verified
pass from the recorded winning Trial. Other Trial errors still fail the attempt.

### Match serial budgets to team usage

Run and export the team sweep, then run the parallel sweep and the serial sweep with the
team export. The team and parallel sweeps can also run concurrently. For the full commands, see the
[AoPS sweep example](../experiments/aops-math/README.md#per-task-token-matching).

`--match-tokens PATH` accepts an export directory, `summary.json`, or `index.jsonl` (for a
[tracked leaf](export.md#track-evals), its `index.jsonl`).
The export needs one identifiable team arm and a positive output-token total for each
single-agent cell's task. Task names can include a dataset prefix when their final
components are unique. Legion rounds the team total, subtracts the cell's configured final
output allowance, and assigns at least one token to the main loop. These budgets are
included in the plan fingerprints. Use the same matched budgets when resuming.

## Trajectory selection

Add an optional selector to the sweep YAML to select from completed single-agent cells while
their inference endpoints are available:

```yaml
selector:
  size: 4
  draws: 4
  seed: 0
  artifact:
    - /app/proof.md
  cache: selector-cache.jsonl
```

Single-agent cells supply the solo pool. `solo` and `team` can select cell keys or matrix
choice labels; `team` is retained for sweep configuration compatibility and does not affect selection.
`model` and `inference` may override the solo configuration. `--plan` reports the
selector without contacting a model. The cache is relative to the sweep root. Match the seed,
artifacts and draws when replaying it:

```sh
legion results runs/solo-export --select 4 --selector-cache runs/selector-cache.jsonl \
  --selector-seed 0 --selector-artifact /app/proof.md
```
Managed inference servers are kept until selection finishes, then cancelled before their
controllers are shut down. A complete cache resumes offline; an incomplete managed-server cache
starts a selector-only server and cancels it after selection. If cancellation cannot be confirmed,
the sweep retains its controller and reports a cleanup error.
