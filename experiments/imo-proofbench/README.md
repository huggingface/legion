# IMO-ProofBench

60 proof tasks. Each agent writes `/app/proof.md`; the Harbor verifier runs in a separate container and grades the proof against the task's reference solution and grading guidelines using QED-Nano's rubric LLM judge (`points ∈ {0, 1, 6, 7}`, `reward = round(points / 7, 6)`). [Dataset](https://huggingface.co/datasets/HuggingFaceSwarms/IMO-ProofBench), pinned at [`706935f0f3421427ede77f9bc47dc2d2b706f7de`](https://huggingface.co/datasets/HuggingFaceSwarms/IMO-ProofBench/tree/706935f0f3421427ede77f9bc47dc2d2b706f7de).

Adapted from Google DeepMind and IMO-Bench authors’ IMO-ProofBench v2. Software is Apache-2.0 and problem material is CC-BY-4.0; see the [upstream license](https://github.com/google-deepmind/superhuman/blob/main/imobench/README.md#license-and-disclaimer).

## Network backend

The pinned Harbor tasks require `network_mode = "allowlist"` for both the agent (no allowed hosts) and verifier (`allowed_hosts = ["router.huggingface.co"]`, `environment_mode = "separate"`).
These phase overrides change the public startup policy. HF Sandbox uses a static
policy, so Harbor reports `cannot change network policy`. See
[Network policies](../../docs/tasks.md#network-policies) for how to configure the
agent and a separate verifier at creation.

Use `team.yaml` and `solo.yaml` with Podman (default) or local `--environment.backend docker`
and a reachable model server via `--inference.urls`. Use the `hf-jobs-*.yaml` specs only
with `legion serve` to start a model server. Launching those specs directly selects
the incompatible HF Sandbox configuration.

## Prerequisites and cost

Install Legion with `uv sync --all-extras`. Set `HF_TOKEN` to a token able to read the dataset (and run HF Jobs when using `legion serve`); set `HF_INFERENCE_TOKEN` to a separate token that can access the model endpoint and the HF Router judge. The specs list it in `task.secrets`, the only names the verifier reads from the worker; to give the judge a dedicated key, set `JUDGE_API_KEY` and add it to `task.secrets` ([docs/tasks.md](../../docs/tasks.md#pass-values-to-a-task-workersenv)). Never use the infrastructure token as the agents' inference key. See [mini-swarm's token setup](../mini-swarm/README.md#tokens) and [billing](../../docs/billing.md).

Each team run uses four task containers and a local board; each solo run uses one container and no board. A shared `h200` server started with `legion serve` remains billed until stopped (check current pricing before launching). Team runs stop once every agent has been idle with nothing pending for `90s` (`while.quiet: 90s`), or `30m` after the first turn (`while.until: 30m`, `while.until_from: first_turn`), plus up to `2 × turn_timeout` for an in-flight turn and the final submission round (maximum team phase: `42m` at 6m turns, `90m` at 30m thinking turns).

## Judge and thinking notes

The task verifier (`tests/test.sh` + `tests/grade_task.py`) runs in a dedicated verifier container (`environment_mode = "separate"`) so agents cannot inspect or tamper with verifier credentials, and reads these variables via Harbor's `[verifier.env]`; under Legion, only those listed in the spec's `task.secrets` are read from the worker (and redacted in the Trial's output, so list only keys), and the others keep the task's defaults:

- `HF_INFERENCE_TOKEN` or `JUDGE_API_KEY` (**required** for non-empty proofs; `JUDGE_API_KEY` takes precedence when both are set).
- `JUDGE_MODEL` (default: `moonshotai/Kimi-K3.1-Pro`).
- `JUDGE_BASE_URL` (default: `https://router.huggingface.co/v1`; must match `allowed_hosts` when allowlisted).

Each spec sets `inference.max_tokens` explicitly: `32768` in the non-thinking specs, and `65536` by default in `hf-jobs-thinking.yaml`. Solo and thinking variants allow `30m` per turn; thinking-off teams default to `6m`. For a shared thinking server, set `--inference.reasoning_effort xhigh` (Qwen3.8 accepts `xhigh`, `medium`, or `low`, and rejects `high`), `--workers.turn_timeout 30m`, `--inference.max_tokens 65536`, and optionally raise `--loop.while.agent_output_tokens` (default `32768` in `team.yaml`, `65536` in `hf-jobs-thinking.yaml`; counts reasoning tokens).

`team.yaml` and `solo.yaml` disable thinking by default (`reasoning_effort: 'off'`).
Pass `--inference.reasoning_effort on` to enable it at the model's default effort, or choose a
[supported effort](../../docs/open-models.md#reasoning) such as `xhigh` for Qwen3.8.
The standalone `hf-jobs-*nothink.yaml` specs are for `legion serve`.

## Launch (local)

`team.yaml` and `solo.yaml` default to `compute: local` with Podman Trials, writing each finished run bundle under `./.legion/<swarm>-<time>/` (including worker incarnation records read by `legion.results`). Start a shared vLLM server via `legion serve` or pass the server URL with `--inference.urls` to use any local/Slurm vLLM endpoint (see [open models](../../docs/open-models.md)):

```sh
# Choose fresh names for each independent run. Start a shared HF Jobs server:
uv run legion serve experiments/imo-proofbench/hf-jobs-nothink.yaml --timeout 4h \
  --name imo-proofbench-server --task.selector pb-basic-001 --resources.message_board.space_id imo-proofbench-server
# Or for thinking:
# uv run legion serve experiments/imo-proofbench/hf-jobs-thinking.yaml --timeout 4h \
#   --name imo-proofbench-server --task.selector pb-basic-001 --resources.message_board.space_id imo-proofbench-server

# Launch a 4-agent local team run. For thinking, use the overrides described above:
uv run legion launch experiments/imo-proofbench/team.yaml \
  --name imo-proofbench-team-001 --inference.urls https://example.hf.jobs/v1 --task.selector pb-basic-001
uv run legion status imo-proofbench-team-001

# Stop the shared server when all tasks finish:
uv run legion serve experiments/imo-proofbench/hf-jobs-nothink.yaml --stop \
  --name imo-proofbench-server --task.selector pb-basic-001 --resources.message_board.space_id imo-proofbench-server
```

## Slurm

`team.yaml` and `solo.yaml` default to `compute: local`. To run on Slurm ([docs/slurm.md](../../docs/slurm.md)), supply `--name imo-proofbench-team-001 --compute.kind slurm --compute.partition "$SLURM_PARTITION" --bucket_id "$BUCKET_ID"` to `legion init` (or use `overrides:` in a `legion sweep` YAML, following [`experiments/aops-math/sweep-team.yaml`](../aops-math/sweep-team.yaml) and setting `spec: team.yaml`). Before `legion init`, prepare an experiment folder containing `spec.yaml` (copy `team.yaml` to that name alongside its prompt files). Pass spec overrides to `legion init` so they are saved in the run copy; keep cluster settings and secrets in the profile and secrets files. On Slurm, drain finished runs with `legion stop imo-proofbench-team-001 --release`.

## Solo versus team evaluation

`solo.yaml` is a single-kickoff, loop-less baseline: it waits for one explicit prompt, has `turn_timeout: 30m`, has no `32,768` loop output-token cap or final reminder prompt, and does not self-terminate. Team runs (`team.yaml`) use a loop with a local board, wakes, `quiet: 90s`, `until: 30m` (`until_from: first_turn`), `agent_output_tokens`, and a final reminder.

For a local 4× solo vs. 4-agent team comparison on one task (each run writes its own bundle under `./.legion/`):

```sh
# Run one solo; repeat with fresh names ending in 2, 3, and 4:
uv run legion launch experiments/imo-proofbench/solo.yaml \
  --name imo-proofbench-solo-1 --inference.urls https://example.hf.jobs/v1 --task.selector pb-basic-001
uv run legion status imo-proofbench-solo-1
uv run legion prompt --swarm imo-proofbench-solo-1 --type agent "Solve the task and write your final submission to /app/proof.md."
# Wait until the turn finishes and agent-001 is idle, then drain and verify:
uv run legion stop imo-proofbench-solo-1 --delete --yes

# Launch one 4-agent team on the same task:
uv run legion launch experiments/imo-proofbench/team.yaml \
  --name imo-proofbench-team --inference.urls https://example.hf.jobs/v1 --task.selector pb-basic-001
```

## Grading and results

Grading runs natively inside each task's separate Harbor verifier (`tests/test.sh`):

- Missing, invalid, or empty proofs (`< 20` non-whitespace chars) write `reward.json = {"reward": 0.0, "points": 0}` and `judgment.json` without calling the judge API.
- Structurally valid proofs are stripped of self-evaluation headings and graded with the verbatim [QED-Nano ProofBench prompt](https://github.com/CMU-AIRe/QED-Nano/blob/02a4699ed380f8e980a8d44c755b8bfd4e310718/eval/configs/prompts/proofbench.txt) against `tests/reference.json`. The verifier parses the first `<points>N out of 7</points>` tag (`N ∈ {0, 1, 6, 7}`) and writes `reward.json = {"reward": round(points / 7, 6), "points": points}` alongside `judgment.json` (model, base URL, parsed points, raw judge output, structural checks).
- If the judge API key is missing, HTTP calls fail after bounded retries, or `<points>` parsing fails, the verifier writes error diagnostics to `judgment.json`, omits `reward.json`, and exits non-zero so Harbor records a verifier error instead of a false `0`.
- Because `environment_mode = "separate"` collects `/app/proof.md` as an artifact, finished trials can also be re-scored with a different judge via `harbor jobs regrade`. Load finished `.legion/` bundles, Slurm `RUN_DIR`s, or `legion sweep` directories through [`legion.results`](../../docs/results.md) to read `verifier_result.rewards` (`reward` and `points`), outcomes, token counts, and exported board posts. LLM grades are estimates and may vary by model and run.

The team specs (`team.yaml`, `hf-jobs-nothink.yaml`, `hf-jobs-thinking.yaml`) are `mode: team` with a selector that reads each agent's graded `/app/proof.md` (`selector.artifact`): after the team's final round the controller asks the workers' model to choose one agent's Trial. `legion results` reports Team@4 and Select(Team@4) (the chosen Trial); Select(Team@4) latency adds the selector call to the team's critical path and its tokens add the selector's. By accuracy a chosen proof counts as correct only at full marks (reward 1); `--metric reward` reports Team@4's mean reward and Select(Team@4)'s chosen proof's reward. A team export without a controller selection can be scored offline ([results guide](../../docs/results.md#team-selection)). The spec's `${SERVER_URL}` and `${TASK_ID}` must be set, as for a launch. To replay the cache without a model call, drop `--selector-spec` but keep the spec's candidate file with `--selector-artifact`, or the prompts differ and the cache has no selection for them:

```sh
SERVER_URL=https://example.hf.jobs/v1 TASK_ID=pb-basic-001 uv run legion results exports/team --select 4 \
  --selector-spec experiments/imo-proofbench/team.yaml --selector-cache exports/team-selector.jsonl
uv run legion results exports/team --select 4 --selector-artifact /app/proof.md \
  --selector-cache exports/team-selector.jsonl  # cache only
```
