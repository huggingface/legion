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

## Model selection

Add `--selector MODEL` to compare solo trajectories with an OpenAI-compatible chat completions
server. This also works for proof, code, and open-ended tasks; the selected trial inherits its
existing verifier reward. For example, for AoPS math:

```sh
legion ladder --team aops-team --solo aops-solo --selector my-model \
  --selector-url http://localhost:8000/v1 --selector-cache aops-select.jsonl --json
```

For IMO-ProofBench, specify the submitted proof when it is available:

```sh
legion ladder --team imo-team --solo imo-solo --selector my-model \
  --selector-url http://localhost:8000/v1 --selector-artifact /app/proof.md \
  --selector-cache imo-select.jsonl --json
```

`--selector-artifact` is repeatable, relative to a trial or its `artifacts/` directory (a leading
slash denotes a container path). The first nonempty file wins, followed by the standard answer,
extracted answer, and final assistant trajectory message. The first user trajectory message is
included as problem context when available. Candidate text is truncated to fit a bounded prompt.
The server URL defaults to `OPENAI_BASE_URL`, then `https://api.openai.com/v1`;
`--selector-api-key-env NAME` reads an optional bearer key from that environment variable. Without
it requests have no authorization header, suitable for local vLLM. No model requests occur without
`--selector`.

Selection samples 16 subsets per task and size without replacement, shuffles their numbering with
`--seed`, and asks for a single candidate number. A malformed response is retried once; a draw
that remains malformed is unscored. `select_N` and `select_n_B` report task-weighted accuracy and
bootstrap intervals, with per-task draw counts. Fractional `n_B` interpolates adjacent sizes and
is capped at the pool size. The JSONL cache records completed draws, including their usage and
latency; reusing it avoids repeat calls for the same model, endpoint, prompt, seed and draw. Cache
files contain candidate text indirectly through a hash and selector responses and should be kept
with the evidence. Selection latency combines the maximum sampled candidate latency with the
selector request time, including retries; missing candidate latency leaves it unavailable.

In selector mode, a trial without an extracted answer is treated as a distinct vote for the
existing vote-based ladder calculations, so proof or open-ended evidence does not prevent selection.
Those vote-based comparisons depend on answer extraction and should not be interpreted as proof
agreement. Selection itself uses the candidate text and the chosen trial's verifier reward.
