# IMO-ProofBench

60 proof tasks. Each agent writes `/app/proof.md`; the Harbor verifier runs in a separate container and grades the proof against the task's reference solution and grading guidelines using QED-Nano's rubric LLM judge (`points ∈ {0, 1, 6, 7}`, `reward = round(points / 7, 6)`). [Dataset](https://huggingface.co/datasets/HuggingFaceSwarms/IMO-ProofBench), pinned at [`706935f0f3421427ede77f9bc47dc2d2b706f7de`](https://huggingface.co/datasets/HuggingFaceSwarms/IMO-ProofBench/tree/706935f0f3421427ede77f9bc47dc2d2b706f7de).

Adapted from Google DeepMind and IMO-Bench authors’ IMO-ProofBench v2. Software is Apache-2.0 and problem material is CC-BY-4.0; see the [upstream license](https://github.com/google-deepmind/superhuman/blob/main/imobench/README.md#license-and-disclaimer).

## Network backend

The pinned Harbor tasks require `network_mode = "allowlist"` for both the agent (no allowed hosts) and verifier (`allowed_hosts = ["router.huggingface.co"]`, `environment_mode = "separate"`). Harbor 0.25.0 **refuses** these tasks on `hf-sandbox` (`network_mode='allowlist' is not supported by HF_SANDBOX`, tracked in [huggingface/legion#140](https://github.com/huggingface/legion/issues/140)). Use `team.yaml` and `solo.yaml` with `podman` (default) or local `--environment.backend docker`, passing a reachable model server with `--inference.urls`. Use `hf-jobs-nothink.yaml` and `hf-jobs-thinking.yaml` only with `legion serve` to start a model server until `#140` lands; do not pass `hf-jobs-*.yaml` directly to `legion launch`.

## Prerequisites and cost

Install Legion with `uv sync --all-extras`. Set `HF_TOKEN` to a token able to read the dataset (and run HF Jobs when using `legion serve`); set `HF_INFERENCE_TOKEN` to a separate token that can access the model endpoint and the HF Router judge. The specs list it in `task.secrets`, the only names the verifier reads from the worker; to give the judge a dedicated key, set `JUDGE_API_KEY` and add it to `task.secrets` ([docs/tasks.md](../../docs/tasks.md#pass-values-to-a-task-workersenv)). Never use the infrastructure token as the agents' inference key. See [mini-swarm's token setup](../mini-swarm/README.md#tokens) and [billing](../../docs/billing.md).

Each team run uses four task containers and a local board; each solo run uses one container and no board. A shared `h200` server started with `legion serve` remains billed until stopped (check current pricing before launching). Team runs stop once every agent has been idle with nothing pending for `90s` (`while.quiet: 90s`), or `30m` after the first turn (`while.until: 30m`, `while.until_from: first_turn`), plus up to `2 × turn_timeout` for an in-flight turn and the final submission round (maximum team phase: `42m` at 6m turns, `90m` at 30m thinking turns).

## Judge and thinking notes

The task verifier (`tests/test.sh` + `tests/grade_task.py`) runs in a dedicated verifier container (`environment_mode = "separate"`) so agents cannot inspect or tamper with verifier credentials, and reads these variables via Harbor's `[verifier.env]`; under Legion, only those listed in the spec's `task.secrets` are read from the worker (and redacted in the Trial's output, so list only keys), and the others keep the task's defaults:

- `HF_INFERENCE_TOKEN` or `JUDGE_API_KEY` (**required** for non-empty proofs; `JUDGE_API_KEY` takes precedence when both are set).
- `JUDGE_MODEL` (default: `moonshotai/Kimi-K3.1-Pro`).
- `JUDGE_BASE_URL` (default: `https://router.huggingface.co/v1`; must match `allowed_hosts` when allowlisted).

Each spec sets `inference.max_tokens` explicitly: `32768` in the non-thinking specs, and `65536` by default in `hf-jobs-thinking.yaml`. Solo and thinking variants allow `30m` per turn; thinking-off teams default to `6m`. For a shared thinking server, set `--inference.reasoning_effort xhigh` (Qwen3.8 accepts `xhigh`, `medium`, or `low`, and rejects `high`), `--workers.turn_timeout 30m`, `--inference.max_tokens 65536`, and optionally raise `--loop.while.agent_output_tokens` (default `32768` in `team.yaml`, `65536` in `hf-jobs-thinking.yaml`; counts reasoning tokens).

`team.yaml` and `solo.yaml` inherit the shared vLLM server's thinking defaults when
`inference.reasoning_effort` is unset. Pass `--inference.reasoning_effort off` to disable thinking, `on`
to enable it at the model's default effort, or choose a
[supported effort](../../docs/open-models.md#reasoning) such as `low`.
The standalone `hf-jobs-*nothink.yaml` specs are for `legion serve`.

## Launch (local)

`team.yaml` and `solo.yaml` default to `compute: local` with Podman Trials, writing each finished run bundle under `./.legion/<swarm>-<time>/` (including worker incarnation records read by `legion.results`). Start a shared vLLM server via `legion serve` or pass the server URL with `--inference.urls` to use any local/Slurm vLLM endpoint (see [open models](../../docs/open-models.md)):

```sh
export RUN_NAME=imo-proofbench-team-001
# Optional: start a shared HF Jobs server (BOARD_SPACE is required to load the server spec):
export BOARD_SPACE="$RUN_NAME"
export SERVER_RUN_NAME="${RUN_NAME}-server"
uv run legion serve experiments/imo-proofbench/hf-jobs-nothink.yaml --timeout 4h --name "$SERVER_RUN_NAME" --task.selector pb-basic-001
# Or for thinking:
# uv run legion serve experiments/imo-proofbench/hf-jobs-thinking.yaml --timeout 4h --name "$SERVER_RUN_NAME" --task.selector pb-basic-001

# Launch a 4-agent local team run; for thinking, use the overrides described above:
uv run legion launch experiments/imo-proofbench/team.yaml \
  --name "$RUN_NAME" --inference.reasoning_effort off \
  --inference.urls https://example.hf.jobs/v1 --task.selector pb-basic-001
uv run legion status "$RUN_NAME"

# Stop the shared server when all tasks finish:
uv run legion serve experiments/imo-proofbench/hf-jobs-nothink.yaml --stop --name "$SERVER_RUN_NAME" --task.selector pb-basic-001
```

## Slurm

`team.yaml` and `solo.yaml` default to `compute: local`. To run on Slurm ([docs/slurm.md](../../docs/slurm.md)), supply `--name "$RUN_NAME" --compute.kind slurm --compute.partition "$SLURM_PARTITION" --bucket_id "$BUCKET_ID"` to `legion init` (or use `overrides:` in a `legion sweep` YAML, following [`experiments/aops-math/sweep.yaml`](../aops-math/sweep.yaml) and setting `spec: team.yaml`). Before `legion init`, prepare an experiment folder containing `spec.yaml` (copy `team.yaml` to that name alongside its prompt files). Pass spec overrides to `legion init` so they are saved in the run copy; keep cluster settings and secrets in the profile and secrets files. On Slurm, drain finished runs with `legion stop "$RUN_NAME" --release`. Because `legion sweep` requires a `loop:`, use `team.yaml` with `aops-math/sweep.yaml`'s `solo-s1` overrides for looped N=1 sweep cells rather than `solo.yaml`.

## Solo versus team evaluation

`solo.yaml` is a single-kickoff, loop-less baseline: it waits for one explicit prompt, has `turn_timeout: 30m`, has no `32,768` loop output-token cap or final reminder prompt, and does not self-terminate. Team runs (`team.yaml`) use a loop with a local board, wakes, `quiet: 90s`, `until: 30m` (`until_from: first_turn`), `agent_output_tokens`, and a final reminder.

For a local 4× solo vs. 4-agent team comparison on one task (each run writes its own bundle under `./.legion/`):

```sh
# Run four independent solos (i=1, 2, 3, 4):
i=1
export RUN_NAME="imo-proofbench-solo-$i"
uv run legion launch experiments/imo-proofbench/solo.yaml \
  --name "$RUN_NAME" --inference.reasoning_effort off \
  --inference.urls https://example.hf.jobs/v1 --task.selector pb-basic-001
uv run legion status "$RUN_NAME"
uv run legion prompt --swarm "$RUN_NAME" --type agent "Solve the task and write your final submission to /app/proof.md."
# Wait until the turn finishes and agent-001 is idle, then drain and verify:
uv run legion stop "$RUN_NAME" --delete --yes

# Launch one 4-agent team on the same task:
export RUN_NAME="imo-proofbench-team"
uv run legion launch experiments/imo-proofbench/team.yaml \
  --name "$RUN_NAME" --inference.reasoning_effort off \
  --inference.urls https://example.hf.jobs/v1 --task.selector pb-basic-001
```

## Grading and results

Grading runs natively inside each task's separate Harbor verifier (`tests/test.sh`):

- Missing, invalid, or empty proofs (`< 20` non-whitespace chars) write `reward.json = {"reward": 0.0, "points": 0}` and `judgment.json` without calling the judge API.
- Structurally valid proofs are stripped of self-evaluation headings and graded with the verbatim [QED-Nano ProofBench prompt](https://github.com/CMU-AIRe/QED-Nano/blob/02a4699ed380f8e980a8d44c755b8bfd4e310718/eval/configs/prompts/proofbench.txt) against `tests/reference.json`. The verifier parses the first `<points>N out of 7</points>` tag (`N ∈ {0, 1, 6, 7}`) and writes `reward.json = {"reward": round(points / 7, 6), "points": points}` alongside `judgment.json` (model, base URL, parsed points, raw judge output, structural checks).
- If the judge API key is missing, HTTP calls fail after bounded retries, or `<points>` parsing fails, the verifier writes error diagnostics to `judgment.json`, omits `reward.json`, and exits non-zero so Harbor records a verifier error instead of a false `0`.
- Because `environment_mode = "separate"` collects `/app/proof.md` as an artifact, finished trials can also be re-scored with a different judge via `harbor jobs regrade`. Load finished `.legion/` bundles, Slurm `RUN_DIR`s, or `legion sweep` directories through [`legion.results`](../../docs/results.md) to read `verifier_result.rewards` (`reward` and `points`), outcomes, token counts, and exported board posts. LLM grades are estimates and may vary by model and run.
