# aops-math

Each Harbor Trial solves one AoPS competition problem and writes to `/app/answer.txt`.
The pinned [AoPS task dataset](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench)
has 200 numeric tasks graded by an offline exact verifier and 200 structured tasks that
can also use an LLM judge. The sweeps use the same 200 numeric tasks.

| Spec | Agents | Scoring |
| --- | --- | --- |
| [parallel.yaml](parallel.yaml) | Four independent agents and a controller-side selector | S1, Vote@4, Pass@4, Select@4 |
| [serial.yaml](serial.yaml) | One agent with an extended output budget | Single-Trial accuracy |
| [team.yaml](team.yaml) | Four agents sharing one message board | Mean Trial accuracy and team critical path |

Every spec defaults to Qwen/Qwen3.5-9B with thinking off. Start an OpenAI-compatible vLLM
server with tool calling enabled and use an address reachable from the controller and
Trial containers. Set `HF_TOKEN` with access to the private dataset. If inference requires
authentication, set `INFERENCE_API_KEY_ENV` to the name of the variable holding the key.
For structured tasks, pass `JUDGE_API_KEY` to the verifier through [task secrets](../../docs/tasks.md#pass-values-to-a-task-workersenv).

Run a single parallel task and export its finished local bundle.

```sh
export SERVER_URL=http://model-host:8000/v1
uv run legion launch experiments/aops-math/parallel.yaml --task.selector math-1e0f5b785c687e40
uv run legion export .legion/parallel-4-YYYYMMDD-HHMMSS --out exports/parallel
uv run legion results exports/parallel
```

On the HF cluster, use a [Slurm profile](../../docs/slurm.md) with a worker partition and
bucket. Export `VENV` for the Slurm scripts and `BUCKET_ID` for export. Use the same
profile, endpoint and output root when resuming a sweep.

```sh
for mode in parallel serial team; do
  uv run legion sweep "experiments/aops-math/sweep-$mode.yaml" --profile hfc-slurm --plan \
    --inference.urls "$SERVER_URL"
  uv run legion sweep "experiments/aops-math/sweep-$mode.yaml" --profile hfc-slurm \
    --inference.urls "$SERVER_URL" --secrets secrets.env --root "runs/aops-$mode"
  uv run legion export "runs/aops-$mode" --bucket "hf://buckets/$BUCKET_ID" --out "exports/$mode"
done
uv run legion results exports/parallel exports/serial exports/team --baseline S1
```

See the [export guide](../../docs/export.md) for replay and the [results guide](../../docs/results.md)
for scoring and rate overrides.

## Per-task token matching

To compare the team against a serial budget matched on each problem, run the parallel and
team sweeps concurrently. Export the team results before starting the matched serial sweep.
The serial spec uses its own configured budget when run without `--match-tokens`.

```sh
sweep_mode() {
  mode=$1
  shift
  uv run legion sweep "experiments/aops-math/sweep-$mode.yaml" --profile hfc-slurm \
    --inference.urls "$SERVER_URL" --secrets secrets.env --root "runs/aops-$mode" "$@"
}
sweep_mode parallel &
parallel_pid=$!
sweep_mode team
uv run legion export runs/aops-team --bucket "hf://buckets/$BUCKET_ID" --out exports/team
sweep_mode serial --match-tokens exports/team
wait "$parallel_pid"
```
