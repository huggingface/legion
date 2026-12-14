# IMO-AnswerBench

400 short-answer tasks. Each agent writes `/app/answer.txt`; the Harbor verifier grades it offline. [Dataset](https://huggingface.co/datasets/HuggingFaceSwarms/IMO-AnswerBench), pinned at [`40d9d407c8b5e4b62c6b2047e21c807214f2a068`](https://huggingface.co/datasets/HuggingFaceSwarms/IMO-AnswerBench/tree/40d9d407c8b5e4b62c6b2047e21c807214f2a068).

Copyright 2025 Google LLC and the IMO-Bench authors. Upstream software is Apache-2.0; problem statements and answers are CC-BY-4.0. See the [upstream license](https://github.com/google-deepmind/superhuman/blob/main/imobench/README.md#license-and-disclaimer).

## Network backend

The pinned Harbor tasks require `network_mode = "allowlist"` for both the agent and verifier.
These phase overrides change the public startup policy. HF Sandbox uses a static
policy, so Harbor reports `cannot change network policy`. See
[Network policies](../../docs/tasks.md#network-policies) for how to configure the
agent and a separate verifier at creation.

Use `team.yaml` and `solo.yaml` with Podman (default) or local `--environment.backend docker`
and a reachable model server via `--inference.urls`. Use the `hf-jobs-*.yaml` specs only
with `legion serve` to start a model server. Launching those specs directly selects
the incompatible HF Sandbox configuration.

## Prerequisites and cost

Install Legion with `uv sync --all-extras`. Set `HF_TOKEN` to a token able to read the dataset (and run HF Jobs when using `legion serve`); set `HF_INFERENCE_TOKEN` to a separate token that can access the model endpoint. Never use the infrastructure token as the agents' inference key. See [mini-swarm's token setup](../mini-swarm/README.md#tokens) and [billing](../../docs/billing.md).

Each team run uses four task containers and a local board; each solo run uses one container and no board. A shared `h200` server started with `legion serve` remains billed until stopped (check current pricing before launching). Team runs stop once every agent has been idle with nothing pending for `90s` (`while.quiet: 90s`), or `30m` after the first turn (`while.until: 30m`, `while.until_from: first_turn`), plus up to `2 × turn_timeout` for an in-flight turn and the final submission round (maximum team phase: `42m` at 6m turns, `90m` at 30m thinking turns).

## Cluster and thinking notes

Each spec sets `inference.max_tokens` explicitly: `32768` in the non-thinking specs, and `65536` by default in `hf-jobs-thinking.yaml`. Solo and thinking variants allow `30m` per turn; thinking-off teams default to `6m`. For a shared thinking server, set `--inference.reasoning_effort xhigh` (Qwen3.8 accepts `xhigh`, `medium`, or `low`, and rejects `high`), `--workers.turn_timeout 30m`, `--inference.max_tokens 65536`, and optionally raise `--loop.while.agent_output_tokens` (default `32768` in `team.yaml`, `65536` in `hf-jobs-thinking.yaml`; counts reasoning tokens).

`team.yaml` and `solo.yaml` disable thinking by default (`reasoning_effort: 'off'`).
Pass `--inference.reasoning_effort on` to enable it at the model's default effort, or choose a
[supported effort](../../docs/open-models.md#reasoning) such as `xhigh` for Qwen3.8.
The standalone `hf-jobs-*nothink.yaml` specs are for `legion serve`.

## Launch (local)

`team.yaml` and `solo.yaml` default to `compute: local` with Podman Trials, writing each finished run bundle under `./.legion/<swarm>-<time>/` (including worker incarnation records read by `legion.results`). Start a shared vLLM server via `legion serve` or pass the server URL with `--inference.urls` to use any local/Slurm vLLM endpoint (see [open models](../../docs/open-models.md)):

```sh
# Choose fresh names for each independent run. Start a shared HF Jobs server:
uv run legion serve experiments/imo-answerbench/hf-jobs-nothink.yaml --timeout 4h \
  --name imo-answerbench-server --task.selector imo-bench-algebra-001 --resources.message_board.space_id imo-answerbench-server
# Or for thinking:
# uv run legion serve experiments/imo-answerbench/hf-jobs-thinking.yaml --timeout 4h \
#   --name imo-answerbench-server --task.selector imo-bench-algebra-001 --resources.message_board.space_id imo-answerbench-server

# Launch a 4-agent local team run. For thinking, use the overrides described above:
uv run legion launch experiments/imo-answerbench/team.yaml \
  --name imo-answerbench-team-001 --inference.urls https://example.hf.jobs/v1 --task.selector imo-bench-algebra-001
uv run legion status imo-answerbench-team-001

# Stop the shared server when all tasks finish:
uv run legion serve experiments/imo-answerbench/hf-jobs-nothink.yaml --stop \
  --name imo-answerbench-server --task.selector imo-bench-algebra-001 --resources.message_board.space_id imo-answerbench-server
```

## Slurm

`team.yaml` and `solo.yaml` default to `compute: local`. To run on Slurm ([docs/slurm.md](../../docs/slurm.md)), supply `--name imo-answerbench-team-001 --compute.kind slurm --compute.partition "$SLURM_PARTITION" --bucket_id "$BUCKET_ID"` to `legion init` (or use `overrides:` in a `legion sweep` YAML, following [`experiments/aops-math/sweep-team.yaml`](../aops-math/sweep-team.yaml) and setting `spec: team.yaml`). Before `legion init`, prepare an experiment folder containing `spec.yaml` (copy `team.yaml` to that name alongside its prompt files). Pass spec overrides to `legion init` so they are saved in the run copy; keep cluster settings and secrets in the profile and secrets files. On Slurm, drain finished runs with `legion stop imo-answerbench-team-001 --release`.

## Solo versus team evaluation

`solo.yaml` is a single-kickoff, loop-less baseline: it waits for one explicit prompt, has `turn_timeout: 30m`, has no `32,768` loop output-token cap or final reminder prompt, and does not self-terminate. Team runs (`team.yaml`) use a loop with a local board, wakes, `quiet: 90s`, `until: 30m` (`until_from: first_turn`), `agent_output_tokens`, and a final reminder.

For a local 4× solo vs. 4-agent team comparison on one task (each run writes its own bundle under `./.legion/`):

```sh
# Run one solo; repeat with fresh names ending in 2, 3, and 4:
uv run legion launch experiments/imo-answerbench/solo.yaml \
  --name imo-answerbench-solo-1 --inference.urls https://example.hf.jobs/v1 --task.selector imo-bench-algebra-001
uv run legion status imo-answerbench-solo-1
uv run legion prompt --swarm imo-answerbench-solo-1 --type agent "Solve the task and write your final submission to /app/answer.txt."
# Wait until the turn finishes and agent-001 is idle, then drain and verify:
uv run legion stop imo-answerbench-solo-1 --delete --yes

# Launch one 4-agent team on the same task:
uv run legion launch experiments/imo-answerbench/team.yaml \
  --name imo-answerbench-team --inference.urls https://example.hf.jobs/v1 --task.selector imo-bench-algebra-001
```

## Grading and results

Grading runs natively inside each task's Harbor verifier (`tests/test.sh`): it validates `/app/answer.txt` offline with bundled SymPy/mpmath wheels against the hidden reference answer (numbers, sets, tuples, intervals, and symbolic expressions) and writes the binary reward (`0` or `1`) to Harbor's `verifier_result.rewards` (and `verifier/grade.json`). Load finished `.legion/` bundles, Slurm `RUN_DIR`s, or `legion sweep` directories through [`legion.results`](../../docs/results.md) to read per-agent rewards, outcomes, token counts, and exported board posts.

The team specs (`team.yaml`, `hf-jobs-nothink.yaml`, `hf-jobs-thinking.yaml`) are `mode: team` with `selector.enabled: true`: after the team's final round the controller asks the workers' model to choose one agent's Trial, read from its trajectory and final answer. `legion results` reports Team@4 (mean collaborating Trial accuracy) and Select(Team@4) (the chosen Trial), whose latency adds the selector call to the team's critical path and whose tokens add the selector's. A team export without a controller selection can be scored offline ([results guide](../../docs/results.md#team-selection)). The spec's `${SERVER_URL}` and `${TASK_ID}` must be set, as for a launch; rerun with only `--selector-cache` to replay the cache without a model call:

```sh
SERVER_URL=https://example.hf.jobs/v1 TASK_ID=imo-bench-algebra-001 uv run legion results exports/team --select 4 \
  --selector-spec experiments/imo-answerbench/team.yaml --selector-cache exports/team-selector.jsonl
```

Keeping `IMO-AnswerBench` zero-network and SymPy-only preserves fast offline grading without verifier API keys; optional Stage-2 LLM adjudication for non-numeric expressions may be added as a separate dataset revision or regrade workflow in the future.
