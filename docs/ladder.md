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

`--selector` compares solo trajectories using the model and `inference` resolved by their runs.
All solo runs must agree on those settings. Use `--selector-spec` to supply a standard Legion
spec instead; `${VAR}` substitution follows the launch spec rules. Both modes can use a
read/write cache:

```sh
legion ladder --team aops-team --solo aops-solo --selector \
  --selector-cache aops-select.jsonl --json
```

A cache created by `legion sweep` or a live ladder pass can be scored strictly offline:

```sh
legion ladder --team imo-team --solo imo-solo --selector-cache imo-select.jsonl \
  --selector-artifact /app/proof.md --json
```

The cache-only mode fails if a required draw is absent. Use the same `--size`, `--seed`,
`--selector-draws` and artifact paths as the live pass. `--selector-draws` defaults to four.
A `--selector-spec` can provide settings for older exports without recorded inference metadata.
OpenAI and vLLM Chat Completions are supported; the selector uses the `Inference` endpoint,
model, key environment, reasoning and token settings. Requests are balanced across endpoints
and limited by `inference.max_working` when set. With no selector options, the ladder stays
strictly offline and its output is unchanged.

`--selector-artifact` is repeatable. A leading slash names a container path under
`artifacts/`; a relative path can name a trial file or an artifact. Explicit artifacts take
precedence; otherwise the selector uses assistant messages from the final trajectory or Pi session,
appending the extracted answer when available. The answer alone is a fallback. The first
available user message supplies problem context. Candidate text is bounded by the configured
context window. The maximum is approximately 64,000 characters across candidates; smaller
context windows tighten that limit.

Selection draws subsets without replacement, shuffles their numbering with `--seed`, and
inherits the selected trial's verifier reward. A size-one selection computes the exact mean
without a model call. The model finishes with `<choice>k</choice>`; one corrective retry follows
an invalid response. A draw still malformed is unscored. Fractional `n_B` interpolates adjacent
sizes and is capped at the pool size.

The JSON `selector` object reports task-weighted `select_N` and `select_n_B` means and bootstrap
intervals, with scored, unscored and insufficient-pool task counts. Select@N is null if any task
has fewer than N candidates; unscored tasks are excluded and counted. `per_task` contains
`select_N`, `select_n_B`, and per-size `draws_by_size`. `tokens_by_size` reports prompt and
completion token means and medians per model call. The JSONL cache stores non-secret model and
inference metadata, request hashes, selected indices (or null for unscored draws), and token
usage, not candidate or response text. Both scored and unscored draws are reused.

Selection latency adds the maximum sampled candidate's derived latency to selector token usage
modeled with Legion's fixed prefill and decode rates, including malformed-output retries. It is
unavailable if a candidate latency or required selector usage is missing. At size one there is no
selector cost. For tasks with no extracted answers at all, selector mode treats each trial as a
distinct vote in the existing vote-based ladder calculations. Those vote comparisons do not
measure agreement between proofs; answer-bearing tasks retain their ordinary abstention behavior.
