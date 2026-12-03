# SmallMath

600 exact-integer tasks, 100 at each difficulty level 1–6. Each agent writes `/app/answer.txt`; the Harbor verifier grades it offline. [Dataset](https://huggingface.co/datasets/HuggingFaceSwarms/SmallMath), pinned at [`57dbf3f7e83aa8c5c980387a2216d7bb87e4e7cc`](https://huggingface.co/datasets/HuggingFaceSwarms/SmallMath/tree/57dbf3f7e83aa8c5c980387a2216d7bb87e4e7cc).

Adapted from [MathArena/smallmath](https://huggingface.co/datasets/MathArena/smallmath), source revision `13ef9727659718de8bcba221cfe8f8a65bf88a99`. The dataset is CC-BY-NC-SA-4.0; retain MathArena attribution and observe its noncommercial and share-alike terms.

## Network backend

The pinned Harbor tasks require `network_mode = "allowlist"` for both the agent and verifier. Harbor 0.25.0 **refuses** these tasks on `hf-sandbox` (`network_mode='allowlist' is not supported by HF_SANDBOX`, tracked in [huggingface/legion#140](https://github.com/huggingface/legion/issues/140)). Use `team.yaml` and `solo.yaml` with `podman` (default) or local `--environment.backend docker`, passing a reachable model server with `--inference.urls`. Use `hf-jobs-nothink.yaml` and `hf-jobs-thinking.yaml` only with `legion serve` to start a model server until `#140` lands; do not pass `hf-jobs-*.yaml` directly to `legion launch`.

## Prerequisites and cost

Install Legion with `uv sync --all-extras`. Set `HF_TOKEN` to a token able to read the dataset (and run HF Jobs when using `legion serve`); set `HF_INFERENCE_TOKEN` to a separate token that can access the model endpoint. Never use the infrastructure token as the agents' inference key. See [mini-swarm's token setup](../mini-swarm/README.md#tokens) and [billing](../../docs/billing.md).

Each team run uses four task containers and a local board; each solo run uses one container and no board. A shared `h200` server started with `legion serve` remains billed until stopped (see mini-swarm for approximate pricing and check current rates before launching). Team runs stop once every agent has been idle with nothing pending for `90s` (`while.quiet: 90s`), or `30m` after the first turn (`while.until: 30m`, `while.until_from: first_turn`), plus up to `2 × turn_timeout` for an in-flight turn and the final submission round (maximum team phase: `42m` at 6m turns, `90m` at 30m thinking turns).

## Cluster and thinking notes

Pi's per-request cap defaults to 65,536 tokens in `team.yaml`, `solo.yaml`, and
`hf-jobs-thinking.yaml`. Use `--inference.max_tokens` to override it in those specs. The standalone
non-thinking HF Jobs specs use a 32,768-token cap.

Team specs also cap each agent's output across all its turns with
`loop.while.agent_output_tokens`, which counts reasoning tokens. It defaults to 65,536 in
`team.yaml` and `hf-jobs-thinking.yaml` (use `--loop.while.agent_output_tokens` to override it) and is
32,768 in `hf-jobs-nothink.yaml`. Pi clamps each model call to the remaining loop budget, so
a call gets the smaller of the per-request cap and what is left: with the defaults, one call
can spend the whole budget. Once the budget is spent, the turn ends cleanly and the agent
leaves the loop; the final submission round is exempt from the budget
([loop budgets](../../docs/loop.md)). `solo.yaml` runs a single kickoff with no loop, so it
has no cumulative budget and only the per-request cap applies.

Solo and thinking variants allow `30m` per turn. Thinking-off teams default to `6m`. For a
shared thinking server, set `--inference.reasoning_effort xhigh` (Qwen3.8 accepts `xhigh`, `medium`, or
`low`) and `--workers.turn_timeout 30m`. For multi-round thinking teams, consider raising
`--loop.while.agent_output_tokens`.

`team.yaml` and `solo.yaml` inherit the shared vLLM server's thinking defaults when
`inference.reasoning_effort` is unset. Pass `--inference.reasoning_effort off` to disable thinking, `on`
to enable it at the model's default effort, or choose a
[supported effort](../../docs/open-models.md#reasoning) such as `low`.
The standalone `hf-jobs-*nothink.yaml` specs are for `legion serve`.

## Launch (local)

`team.yaml` and `solo.yaml` default to `compute: local` with Podman Trials, writing each finished run bundle under `./.legion/<swarm>-<time>/` (including worker incarnation records read by `legion.results`). To start a shared vLLM server on HF Jobs first, use `legion serve` with `hf-jobs-nothink.yaml` or `hf-jobs-thinking.yaml` (or pass the server URL with `--inference.urls` to use any local/Slurm vLLM server; see [open models](../../docs/open-models.md)):

```sh
export RUN_NAME=smallmath-team-0015
# Optional: start a shared HF Jobs server (BOARD_SPACE is required to load the server spec):
export BOARD_SPACE="$RUN_NAME"
export SERVER_RUN_NAME="${RUN_NAME}-server"
uv run legion serve experiments/smallmath/hf-jobs-nothink.yaml --timeout 4h --name "$SERVER_RUN_NAME" --task.selector smallmath-0015
# Or for thinking:
# uv run legion serve experiments/smallmath/hf-jobs-thinking.yaml --timeout 4h --name "$SERVER_RUN_NAME" --task.selector smallmath-0015

# Launch a 4-agent local team run. For thinking, use --inference.reasoning_effort xhigh
# and --workers.turn_timeout 30m.
uv run legion launch experiments/smallmath/team.yaml \
  --name "$RUN_NAME" --inference.reasoning_effort off \
  --inference.urls https://example.hf.jobs/v1 --task.selector smallmath-0015
uv run legion status "$RUN_NAME"

# Stop the shared server when all tasks finish:
uv run legion serve experiments/smallmath/hf-jobs-nothink.yaml --stop --name "$SERVER_RUN_NAME" --task.selector smallmath-0015
```

## Slurm

`team.yaml` and `solo.yaml` default to `compute: local`. To run on Slurm ([docs/slurm.md](../../docs/slurm.md)), supply `--name "$RUN_NAME" --compute.kind slurm --compute.partition "$SLURM_PARTITION" --bucket_id "$BUCKET_ID"` to `legion init` (or use `overrides:` in a `legion sweep` YAML, following [`experiments/aops-math/sweep.yaml`](../aops-math/sweep.yaml) and setting `spec: team.yaml`). Before `legion init`, prepare an experiment folder containing `spec.yaml` (copy `team.yaml` to that name alongside its prompt files). Pass spec overrides to `legion init` so they are saved in the run copy; keep cluster settings and secrets in the profile and secrets files. On Slurm, drain finished runs with `legion stop "$RUN_NAME" --release` so Trials are verified and preserved in `<RUN_DIR>/results`. Because `legion sweep` requires a `loop:`, use `team.yaml` with `aops-math/sweep.yaml`'s `solo-s1` overrides (1 agent, no board, no `team_file`, `loop.on: []`) for looped N=1 sweep cells rather than `solo.yaml`.

## Solo versus team evaluation

`solo.yaml` is a single-kickoff, loop-less baseline: it waits for one explicit prompt, has `turn_timeout: 30m`, has no loop output-token budget or final reminder prompt, and does not self-terminate. Team runs (`team.yaml`) use a loop with a local board, wakes, `quiet: 90s`, `until: 30m` (`until_from: first_turn`), `agent_output_tokens`, and a final reminder. (For a matched-loop N=1 cell, use `team.yaml` with the `solo-s1` override pattern described above.)

For a local 4× solo vs. 4-agent team comparison on one task (each run writes its own bundle under `./.legion/`):

```sh
# Run four independent solos (i=1, 2, 3, 4):
i=1
export RUN_NAME="smallmath-solo-$i"
uv run legion launch experiments/smallmath/solo.yaml \
  --name "$RUN_NAME" --inference.reasoning_effort off \
  --inference.urls https://example.hf.jobs/v1 --task.selector smallmath-0015
uv run legion status "$RUN_NAME"
uv run legion prompt --swarm "$RUN_NAME" --type agent "Solve the task and write your final submission to /app/answer.txt."
# Wait until the turn finishes and agent-001 is idle, then drain and verify:
uv run legion stop "$RUN_NAME" --delete --yes

# Launch one 4-agent team on the same task:
export RUN_NAME="smallmath-team"
uv run legion launch experiments/smallmath/team.yaml \
  --name "$RUN_NAME" --inference.reasoning_effort off \
  --inference.urls https://example.hf.jobs/v1 --task.selector smallmath-0015
```

## Grading and results

Grading runs natively inside each task's Harbor verifier (`tests/test.sh`): it validates `/app/answer.txt` offline against the task's exact integer reference and writes the binary reward (`0` or `1`) to Harbor's `verifier_result.rewards` (and `verifier/` artifacts). Load finished `.legion/` bundles, Slurm `RUN_DIR`s, or `legion sweep` directories through [`legion.results`](../../docs/results.md) to read per-agent rewards, outcomes, token counts, and exported board posts.
