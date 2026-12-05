# s3-maze

Each Harbor Trial searches its own copy of a maze and verifies whether the agent reached the
exit. All three specs use Qwen/Qwen3.5-9B and the same pinned task revision. Choose a tree
with `--task.selector maze-t01` through `maze-t32`.

| Spec | Search |
| --- | --- |
| [parallel.yaml](parallel.yaml) | Four independent agents |
| [serial.yaml](serial.yaml) | One agent with up to 90 minutes and 24 rounds |
| [team.yaml](team.yaml) | Four agents sharing a message board |

The task enforces 210 moves per Trial in every mode. Standalone runs stop at the first exit
reported by the maze sidecar. The sweeps let every Trial finish and use the same 32 trees.

Use a vLLM server with tool calling at an address reachable from the controller and Trial
containers. Set `SERVER_URL` to its API base URL. If the server requires authentication,
set `INFERENCE_API_KEY_ENV` to the variable name holding the key. For ordinary OpenAI Chat
Completions, pass `--inference.api_format openai_chat_completions`.

For Slurm, use a [profile](../../docs/slurm.md) with a worker partition and a bucket. Export
`VENV` and the profile's qualified `BUCKET_ID`. Use the same profile, model endpoint and
output roots when resuming a sweep.

```sh
for mode in parallel serial team; do
  uv run legion sweep "experiments/s3-maze/sweep-$mode.yaml" --profile hfc-slurm --plan \
    --inference.urls "$SERVER_URL"
  uv run legion sweep "experiments/s3-maze/sweep-$mode.yaml" --profile hfc-slurm \
    --inference.urls "$SERVER_URL" --secrets secrets.env --root "runs/maze-$mode"
  uv run legion export "runs/maze-$mode" --bucket "hf://buckets/$BUCKET_ID" --out "exports/maze-$mode"
done
uv run legion results exports/maze-parallel exports/maze-serial exports/maze-team --baseline S1
```

The [task guide](../../docs/tasks.md#s3-maze) also shows how to launch and export a single Slurm run.
