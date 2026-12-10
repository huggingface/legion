# SmallMath

The [SmallMath dataset](https://huggingface.co/datasets/HuggingFaceSwarms/SmallMath/tree/57dbf3f7e83aa8c5c980387a2216d7bb87e4e7cc) contains 600 exact-integer Harbor tasks, 100 at each difficulty level 1–6. Each Trial writes `/app/answer.txt` and is graded offline by its verifier.

Adapted from [MathArena/smallmath](https://huggingface.co/datasets/MathArena/smallmath), source revision `13ef9727659718de8bcba221cfe8f8a65bf88a99`. The dataset is CC-BY-NC-SA-4.0; retain MathArena attribution and observe its noncommercial and share-alike terms.

| Spec | Evaluation |
| --- | --- |
| [parallel.yaml](parallel.yaml) | Four independent agents and a selector: S1, Vote@4, Pass@4, Select@4 |
| [serial.yaml](serial.yaml) | One agent with an extended output budget: `serial` |
| [team.yaml](team.yaml) | Four agents sharing a local message board and a selector: Team@4, Select(Team@4) |

All specs use Qwen/Qwen3.5-9B with thinking off and default to local compute with Podman. Start an OpenAI-compatible vLLM server with tool calling enabled, reachable from the controller and Trial containers. Set `HF_TOKEN` if required for dataset access. If inference requires authentication, set `INFERENCE_API_KEY_ENV` to the name of the variable holding the key. The pinned tasks use allowlist networking; use Podman or local Docker as described in the [local guide](../../docs/local.md).

```sh
export SERVER_URL=http://model-host:8000/v1
uv run legion launch experiments/smallmath/parallel.yaml --task.selector smallmath-0015
uv run legion export .legion/parallel-4-YYYYMMDD-HHMMSS --output_dir exports/parallel
uv run legion results exports/parallel
```

For all 600 tasks, configure a [Slurm profile](../../docs/slurm.md), export `VENV` and `BUCKET_ID`, and use the same profile, endpoint and output root when resuming. Run parallel and team concurrently; export team results before starting the serial sweep with per-task token budgets matched to team usage. Without `--match-tokens`, serial uses its configured budget.

```sh
sweep_mode() {
  mode=$1
  shift
  uv run legion sweep "experiments/smallmath/sweep-$mode.yaml" --profile hfc-slurm \
    --inference.urls "$SERVER_URL" --secrets secrets.env --root "runs/smallmath-$mode" "$@"
}
sweep_mode parallel &
parallel_pid=$!
sweep_mode team
uv run legion export runs/smallmath-team --output_dir exports/team
sweep_mode serial --match-tokens exports/team
wait "$parallel_pid"
uv run legion export runs/smallmath-parallel --output_dir exports/parallel
uv run legion export runs/smallmath-serial --output_dir exports/serial
uv run legion results exports/parallel exports/serial exports/team --baseline S1
```

S1 is single-agent accuracy; Vote@4 scores the majority answer, Pass@4 whether any independent Trial passes, and Select@4 the selector's chosen Trial. Team@4 reports mean collaborating Trial accuracy, and Select(Team@4) the Trial the selector chose among the four agents after the team's final round; `serial` reports the single Trial. Results derive critical-path latency from recorded token usage and configured throughput rates: S1 uses the mean worker clock; Vote@4 and Pass@4 use the largest worker clock, and Select@4 adds selector time to the largest worker clock; team latency accounts for message dependencies, and Select(Team@4) adds selector time to it. Select@4 and Select(Team@4) count the selector's tokens with the agents'. These are modeled latency estimates, not wall-clock measurements. See the [results guide](../../docs/results.md) for scoring, rate overrides and limitations.

A team export without a controller selection can be scored offline. `--select 4` replays one selector call per four-agent team with the settings in `team.yaml`'s `selector:` block and caches each choice; rerun with only `--selector-cache` to replay the cache without calling the model.

```sh
uv run legion results exports/parallel exports/serial exports/team --baseline S1 \
  --select 4 --selector-spec experiments/smallmath/team.yaml --selector-cache exports/team-selector.jsonl
uv run legion results exports/parallel exports/serial exports/team --baseline S1 \
  --select 4 --selector-cache exports/team-selector.jsonl
```

## Checkpoint reuse

Legion sends the model ID to the server; `inference.revision` records the model revision
in results and identifies the Hub revision for generation defaults. For an externally
served model, it does not load or verify the server's weights. Legion's explicit
`temperature: 1.0`, `top_p: 1.0`, `top_k: 40` and `reasoning_effort: 'off'` take
precedence over `generation_config.json`, including for the selector.

The SFT checkpoint is a bucket directory, not a Hub model revision. Stage it on the
GPU node under the script's `/scratch/$USER/hf` mount and serve that directory with
an alias. Run the following inside an allocation on that node (the sync downloads the
weights); alternatively pre-stage the same directory there before starting the server:

```sh
hf buckets sync hf://buckets/HuggingFaceSwarms/swarm-sft-checkpoints/Qwen3.5-9B-SwarmMath/sft/v02.01/step-96 \
  "/scratch/$USER/hf/swarm-sft-step-96"
export MODEL_ID=HuggingFaceSwarms/Qwen3.5-9B-SwarmMath
export MODEL_REVISION=sft-v02.01-step-96
SERVED_MODEL_NAME="$MODEL_ID" sbatch --nodelist "$(hostname)" scripts/slurm/serve-vllm.sbatch /hf/swarm-sft-step-96
```

`MODEL_ID` is the vLLM served alias and `MODEL_REVISION` is an identifying label,
not a claimed Hub revision. Set `SERVER_URL` to the running server, export both
variables on the sweep host, then reuse any of the configs:

```sh
uv run legion launch experiments/smallmath/team.yaml --dry-run \
  --model "$MODEL_ID" --inference.revision "$MODEL_REVISION" --inference.urls "$SERVER_URL"
uv run legion sweep experiments/smallmath/sweep-team.yaml --profile hfc-slurm --plan \
  --model "$MODEL_ID" --inference.revision "$MODEL_REVISION" --inference.urls "$SERVER_URL"
uv run legion sweep experiments/smallmath/sweep-team.yaml --profile hfc-slurm \
  --model "$MODEL_ID" --inference.revision "$MODEL_REVISION" --inference.urls "$SERVER_URL" \
  --secrets secrets.env --root runs/smallmath-team-sft
uv run legion export runs/smallmath-team-sft --output_dir exports/smallmath-team-sft \
  --secrets secrets.env --push_to_hub --hub_bucket_id HuggingFaceSwarms/swarm-evals
```

Use distinct output roots for each model and mode. Export leaves are grouped by model
ID, revision, benchmark, mode and run identifier. For a real Hub model revision,
`REVISION` can be passed to the Slurm server script; `HF_TOKEN` is forwarded when set.
