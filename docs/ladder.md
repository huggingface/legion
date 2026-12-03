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

`--selector-artifact` is repeatable. A leading slash names a container path under
`artifacts/`; a relative path may name a trial file or an artifact. Root and multi-step
artifacts are searched, followed by `artifacts/app/answer.txt`, the extracted answer, the
final ATIF assistant message, and Pi session messages. The first available user message is
included as problem context. Candidate text is truncated to bound the prompt.

The server URL defaults to `OPENAI_BASE_URL`, then `https://api.openai.com/v1`. The optional
`--selector-api-key-env NAME` must name a set, nonempty environment variable without line
breaks. If omitted, requests have no authorization header. No model requests occur without
`--selector`.

Selection samples 16 subsets per task and size without replacement, shuffles their numbering
with `--seed`, and inherits the selected trial's verifier reward. At size one it computes the
exact mean over the solo pool without a model call. A malformed response receives one corrective
retry; a draw that remains malformed is unscored. Transient server and transport errors receive
bounded retries. Fractional `n_B` interpolates adjacent sizes and is capped at the pool size.

The JSON `selector` object reports task-weighted `select_N` and `select_n_B` means and bootstrap
intervals, with scored, unscored and insufficient-pool task counts. Select@N is null if any task
has fewer than N candidates; unscored tasks are excluded from its mean and counted. `per_task`
contains `select_N`, `select_n_B`, and per-size `draws_by_size` accuracy and draw counts.
`tokens_by_size` reports prompt and completion token means and medians per model call, including
malformed-output retries, grouped by candidate count. The JSONL cache stores a hash of the request,
selected index (or null for an unscored draw), size, and token usage; it contains no candidate or
response text. Both scored and unscored draws are cached and reused, so remove an unscored record
if a new attempt is desired.

Selection latency adds the maximum sampled candidate's derived latency to selector token usage
modeled with Legion's fixed prefill and decode rates, including malformed-output retries. It is
unavailable for a task if any candidate latency or required selector usage is missing. The
`selector.latency` summaries report task means and medians. At size one there is no selector cost.

For tasks with no extracted answers at all, selector mode treats each trial as a distinct vote in
the existing vote-based ladder calculations. Those vote comparisons do not measure agreement
between proofs. On answer-bearing tasks, abstentions retain their ordinary vote behavior.
