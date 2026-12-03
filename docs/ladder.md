# Equal-budget ladder

Compare completed team runs with independent solo rollouts of the same tasks:

```sh
legion ladder --team team/index.jsonl --solo solo/index.jsonl --serial serial/index.jsonl --size 4 --json
```

Repeat `--team`, `--solo`, and `--serial` for additional paths. Paths may be export indexes,
export roots, individual exported jobs, Slurm run directories, sweep roots, or local run bundles.
The serial arm is optional. The reward threshold defaults to 1, and `--seed` controls sampling.
The JSON reports per-task values and missing telemetry alongside aggregate estimates.

The output-token budget includes all solo rollout costs, including abstentions, divided by the
number of answers. The mean team cost divided by this unit cost gives `n_B`; total input plus
output and incremental prefill plus output are reported as additional budget axes when available.
Only tasks matched between team and solo arms with team output telemetry enter the ladder. A
missing solo cost prevents calculation of the corresponding axis; a missing team cost excludes
that task from that axis. Multiple trials from the same agent are deduplicated to its latest.
Each solo or serial run must contain one agent. Runs containing multiple tasks cannot be assigned
one run-level token total and are rejected.

Voting groups answer text after removing whitespace, without using the reward to form groups.
A tied winning group contributes its fraction of the tie; missing answers abstain. Identical
answers with conflicting rewards are rejected. Vote estimates enumerate subsets up to 2,000 and
otherwise sample 2,000 subsets with a fixed seed. Pass estimates use the hypergeometric formula.
Fractional budgets interpolate adjacent integers, with values below one evaluated at one. Budgets
above a pool size are capped at that pool size and make level 3 ungradable. Level assignment uses
sequential one-sided paired normal tests at 0.025; confidence intervals bootstrap matched tasks.

Derived latency is the critical-path estimate, not wall time. The parallel voting latency uses
the exact expected maximum over subsets. The serial speedup is the ratio of mean serial to mean
team latency on tasks with both. Exported latency can be a lower bound when sessions or the board
are missing; inspect the export's `latency.json` for its completeness. Raw local bundles can use a `latency.json` or a `latency.jsonl` summary at the bundle root.
The unique-context axis requires a complete `latency.jsonl` with call records.
