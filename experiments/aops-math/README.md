# aops-math

Each Harbor Trial solves one AoPS competition problem and writes to `/app/answer.txt`.
The pinned [AoPS task dataset](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench)
has 200 numeric tasks graded by an offline exact verifier and 200 structured tasks that
can also use an LLM judge. All sweeps cover the full set of 400 tasks.

| Spec | Agents | Scoring |
| --- | --- | --- |
| [parallel.yaml](parallel.yaml) | Four independent agents and a controller-side selector | S1, Vote@4, Pass@4, Select@4 |
| [serial.yaml](serial.yaml) | One agent with an extended output budget | Single-Trial accuracy |
| [team.yaml](team.yaml) | Four agents sharing one message board and a controller-side selector | Team@4 (mean Trial accuracy, team critical path) and Select(Team@4) |

Every spec defaults to Qwen/Qwen3.5-9B with thinking off. Start an OpenAI-compatible vLLM
server with tool calling enabled and use an address reachable from the controller and
Trial containers. Set `HF_TOKEN` with access to the private dataset. If inference requires
authentication, set `INFERENCE_API_KEY_ENV` to the name of the variable holding the key.
For structured tasks, pass an OpenAI `JUDGE_API_KEY` for the default judge endpoint through
[task secrets](../../docs/tasks.md#pass-values-to-a-task-workersenv). The sweeps declare this
secret: put it in the mode-600 `secrets.env` passed with `--secrets`. A missing key can
surface as verifier errors on structured tasks that need the judge; saved answers can be
re-graded with the verifier.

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
results before starting the serial sweep to match its output budget per problem.
`serial.yaml` defaults to 78,810 total output tokens, including the 2,048-token final turn,
matching the Base Qwen/Qwen3.5-9B Team@4 realised mean across all 400 tasks. For other
models (such as SFT checkpoints), override `--loop.while.agent_output_tokens <N>` on
`legion sweep` or `legion launch`; for per-problem matching, use `--match-tokens <team-export>`
on `legion sweep`.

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
