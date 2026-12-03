# Equal-budget ladder

Compare completed team runs with independent solo rollouts of matched tasks:

```sh
legion ladder --team team/index.jsonl --solo solo/index.jsonl --serial serial/index.jsonl --size 4 --json
```

Repeat path options for additional exports or runs. `--serial` is optional; `--size N` requests
Vote@N from all solo rollouts, including abstentions. Vote@N is null when any task has fewer than
N rollouts. The reward threshold defaults to 1; `--seed` controls Monte Carlo and bootstrap draws.
Sweep roots discard unselected retries and reject unsettled or unselected cells. Each sweep root
must contain a single arm: for mixed-arm sweeps, pass individual attempt paths or separate per-arm
exports to `--team` and `--solo`. Inputs with failed
infrastructure or missing verified rewards are rejected. Run totals cannot be assigned across
multiple tasks in one run.

The output-token unit cost `c1` is the mean of each eligible matched task's mean solo rollout
cost, including unanswered rollouts. Benchmark `n_B` is the mean team cost divided by `c1`;
total input plus output and incremental prefill plus output are secondary axes. Equal task
weighting prevents unequal rollout counts from distorting the budget. This rollout-based unit
cost treats an abstention as a sampled attempt. A missing solo cost invalidates that axis; tasks
without team cost are excluded from that axis. JSON exposes excluded and unmatched tasks.
Per-task `task_n_B` is that team's cost ratio; per-task baseline curves and cap flags use the
benchmark `n_B`.

V(1) averages single-rollout accuracy, including abstentions. Budgeted Vote@n_B and Pass@n_B draw
from all solo rollouts without replacement. Voting groups reference-free canonical answer text,
including simple equivalent fractions and numbers; a tied winning group receives its share of
the tie. Conflicting rewards for the same canonical answer are rejected. Vote estimates enumerate
at most 2,000 subsets and otherwise sample 2,000 with a task-specific deterministic seed. Pass
estimates use the hypergeometric formula. Fractional budgets interpolate adjacent integers;
values below one use one. Values above a task's solo pool are capped and levels 2 and 3 are
ungradable.

The ladder assigns level 0 by default. Level 1 requires team accuracy to exceed V(1), level 2
requires it to exceed Vote@n_B after level 1, and level 3 requires it to exceed Pass@n_B after
level 2. Each gate uses a one-sided paired task-level t-test at 0.025; the confidence interval
bootstraps tasks. A zero-variance positive difference uses the exact sign probability. One task
has no confidence interval and cannot establish a level.

Derived latency is the critical-path estimate, not wall time. For raw local bundles, agent session
summaries are reconstructed from `agents/_harbor/<agent>/pi/sessions/`, with parent and board
synchronization when available. Export latency and unique-context budgets require complete
summaries; missing sessions, skipped records, and missing team boards suppress latency. Parallel voting latency is the exact expected maximum across sampled solo rollouts, including
abstentions. A capped straggler estimate is a lower bound. The serial speedup is mean serial latency divided by mean
team latency over paired tasks with complete data.
