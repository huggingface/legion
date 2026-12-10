# aops-math

Each Harbor Trial solves one AoPS competition problem and writes to `/app/answer.txt`.
The pinned [AoPS task dataset](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench)
has 200 numeric tasks graded by an offline exact verifier and 200 structured tasks that
can also use an LLM judge. The numeric sweeps use the same 200 numeric tasks;
the full sweeps include all 400.

| Spec | Agents | Scoring |
| --- | --- | --- |
| [parallel.yaml](parallel.yaml) | Four independent agents and a controller-side selector | S1, Vote@4, Pass@4, Select@4 |
| [serial.yaml](serial.yaml) | One agent with an extended output budget | Single-Trial accuracy |
| [team.yaml](team.yaml) | Four agents sharing one message board and a controller-side selector | Team@4 (mean Trial accuracy, team critical path) and Select(Team@4) |

Every spec defaults to Qwen/Qwen3.5-9B with thinking off. Start an OpenAI-compatible vLLM
server with tool calling enabled and use an address reachable from the controller and
Trial containers. Set `HF_TOKEN` with access to the private dataset. If inference requires
authentication, set `INFERENCE_API_KEY_ENV` to the name of the variable holding the key.
For structured tasks, pass `JUDGE_API_KEY` to the verifier through [task secrets](../../docs/tasks.md#pass-values-to-a-task-workersenv).

Run a single parallel task and export its finished local bundle.

```sh
export SERVER_URL=http://model-host:8000/v1
uv run legion launch experiments/aops-math/parallel.yaml --task.selector math-1e0f5b785c687e40
uv run legion export .legion/parallel-4-YYYYMMDD-HHMMSS --output_dir exports/parallel
uv run legion results exports/parallel
```

## Per-task token matching

On the HF cluster, use a [Slurm profile](../../docs/slurm.md) with a worker partition and
bucket. Export `VENV` for the Slurm scripts and `BUCKET_ID` for the sweeps' `bucket_id`
(each run's `run.env` keeps it, so `legion export` can fill the staged spec's `bucket_id`). Use the same
profile, endpoint and output root when resuming a sweep. The parallel selector ranks the
four solutions, giving S1, Vote@4, Pass@4 and Select@4 in the results. After the team's
final round, the team selector reads each agent's latest Trial the same way and picks one,
giving Team@4 and Select(Team@4). Select(Team@4)'s latency is the team's critical path plus
the selector's calls, and its tokens are the team's plus the selector's. Export the team
results before starting the serial sweep to match its output budget per problem. Without
`--match-tokens`, serial uses its configured budget.

```sh
for mode in team parallel serial; do
  uv run legion sweep "experiments/aops-math/sweep-$mode.yaml" --profile hfc-slurm --plan \
    --inference.urls "$SERVER_URL"
done
uv run legion sweep experiments/aops-math/sweep-team.yaml --profile hfc-slurm \
  --inference.urls "$SERVER_URL" --secrets secrets.env --root runs/aops-team
uv run legion export runs/aops-team --output_dir exports/team
uv run legion sweep experiments/aops-math/sweep-parallel.yaml --profile hfc-slurm \
  --inference.urls "$SERVER_URL" --secrets secrets.env --root runs/aops-parallel
uv run legion export runs/aops-parallel --output_dir exports/parallel
uv run legion sweep experiments/aops-math/sweep-serial.yaml --profile hfc-slurm \
  --inference.urls "$SERVER_URL" --secrets secrets.env --root runs/aops-serial \
  --match-tokens exports/team
uv run legion export runs/aops-serial --output_dir exports/serial
uv run legion results exports/parallel exports/serial exports/team --baseline S1
```

Score a team export without a controller selection offline: `--select 4` makes one
selector call per four-agent team with the settings in `team.yaml`'s `selector:` block and
caches it. Rerun with only `--selector-cache` to replay the cache without calling the model.

```sh
uv run legion results exports/parallel exports/serial exports/team --baseline S1 \
  --select 4 --selector-spec experiments/aops-math/team.yaml --selector-cache exports/team-selector.jsonl
```

See the [export guide](../../docs/export.md) for replay and the [results guide](../../docs/results.md)
for scoring and rate overrides.

## Full AoPS suite and checkpoint reuse

The numeric sweeps above contain 200 tasks. For all 400, use
`sweep-team-all.yaml`, `sweep-parallel-all.yaml`, or `sweep-serial-all.yaml` in
place of the corresponding numeric sweep. These declare `task.secrets: [JUDGE_API_KEY]`;
put an OpenAI `JUDGE_API_KEY` for the task's default judge endpoint in the mode-600
`secrets.env` passed with `--secrets`. A missing key can surface as verifier errors on
structured tasks that need the judge; saved answers can be re-graded with the verifier.
Plan before running:

```sh
export MODEL_ID=HuggingFaceSwarms/Qwen3.5-9B-SwarmMath
export MODEL_REVISION=v02.01-step-096
uv run legion sweep experiments/aops-math/sweep-team-all.yaml --profile hfc-slurm --plan \
  --model HuggingFaceSwarms/Qwen3.5-9B-SwarmMath --inference.revision v02.01-step-096 --inference.urls "$SERVER_URL"
uv run legion sweep experiments/aops-math/sweep-team-all.yaml --profile hfc-slurm \
  --model "$MODEL_ID" --inference.revision "$MODEL_REVISION" --inference.urls "$SERVER_URL" \
  --secrets secrets.env --root runs/aops-team-all
uv run legion export runs/aops-team-all --output_dir exports/aops-team-all \
  --secrets secrets.env --push_to_hub --hub_bucket_id HuggingFaceSwarms/swarm-evals
```

For the private Hub checkpoint and server setup, see [SmallMath checkpoint reuse](../smallmath/README.md#checkpoint-reuse).
Use the same model ID, revision and sampling for the other modes. Legion's explicit
`temperature: 1.0`, `top_p: 1.0`, `top_k: 40` and `reasoning_effort: 'off'` take
precedence over model generation defaults; the selector inherits these settings.
Offline `legion results --select 4 --selector-spec` reads the model from the spec directly;
use a selector spec naming the checkpoint model and revision for SFT replay.

The `swarm-evals` bucket has one leaf per arm:
`<org>/<name>/<revision>/<benchmark>/<mode>/<timestamp>_<digest>/`. The timestamp is
from the newest run and the digest identifies its runs.
