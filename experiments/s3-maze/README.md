# s3-maze

Agents each search their own copy of a tree of rooms. Harbor verifies whether each agent
reached the exit. All three specs pin the same task revision and default to
`Qwen/Qwen3.5-9B` and `maze-t01`. Set `MAZE_TASK` or pass `--task.selector` to choose
another tree through `maze-t32`.

- [team.yaml](team.yaml) runs four searchers with a message board.
- [parallel.yaml](parallel.yaml) runs four independent searchers and reports Pass@4.
- [solo.yaml](solo.yaml) runs one searcher on the same task.

All three specs end the run when the maze sidecar reports the first exit. The Harbor
verifier grades the result. Set `STOP_ON_SUCCESS=false` to let every search finish
independently and measure S1 and Pass@4 from the parallel spec.

Use a vLLM server that supports the model's tool calls. Set `SERVER_URL` to an endpoint
reachable from the controller and Trial containers. Set `INFERENCE_API_KEY_ENV` to the
name of the API key variable if the endpoint requires authentication. For ordinary
OpenAI Chat Completions, pass `--inference.api_format openai_chat_completions`.

```sh
SERVER_URL=http://model-host:8000/v1 uv run legion launch experiments/s3-maze/parallel.yaml
uv run legion export .legion/s3-maze-parallel-YYYYMMDD-HHMMSS --out exports/maze-parallel
uv run legion results exports/maze-parallel
```

For Slurm, use the same specs with `--profile hfc-slurm --compute.kind slurm`. See the
[task guide](../../docs/tasks.md#s3-maze) for cluster setup and the success check.
