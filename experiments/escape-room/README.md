# escape-room

Each Harbor Trial solves its own copy of an AgentEscapeBench room. All three specs use
Qwen/Qwen3.5-9B and the same pinned dataset revision. The sweeps cover 45 held-out rooms.

| Spec | Evaluation |
| --- | --- |
| [parallel.yaml](parallel.yaml) | Four independent agents |
| [serial.yaml](serial.yaml) | One agent with a longer time and token budget |
| [team.yaml](team.yaml) | Four agents sharing discoveries on a message board |

Escape is self-verifying: the parallel sweep runs all four agents to measure S1 (one
agent) and Pass@4 (any agent). It does not need a trajectory selector. Team and serial
runs stop when the puzzle service reports success, then drain and grade the Trials.

Use a vLLM server with tool calling at an address reachable from the controller and Trial
containers. Set `SERVER_URL` to its API base URL. If authentication is needed, set
`INFERENCE_API_KEY_ENV` to the name of the variable holding the key. For OpenAI Chat
Completions, pass `--inference.api_format openai_chat_completions`.

For Slurm, use a [profile](../../docs/slurm.md) with a worker partition and a bucket.
Export `VENV` and the profile's qualified `BUCKET_ID`. Rootless Podman needs
`PODMAN_COMPOSE_DEFAULT_NET_BEHAVIOR_COMPAT=1` for the puzzle service network. Set it in
the environment used by local Podman and by Slurm's `worker.sbatch` and its
`podman-compose` provider. Alternatively, use Docker for local runs as shown below.
Use the same profile, model endpoint and output roots when resuming a sweep.

```sh
for mode in parallel serial team; do
  uv run legion sweep "experiments/escape-room/sweep-$mode.yaml" --profile hfc-slurm --plan \
    --inference.urls "$SERVER_URL"
  uv run legion sweep "experiments/escape-room/sweep-$mode.yaml" --profile hfc-slurm \
    --inference.urls "$SERVER_URL" --secrets secrets.env --root "runs/escape-$mode"
  uv run legion export "runs/escape-$mode" --bucket "hf://buckets/$BUCKET_ID" --out "exports/escape-$mode"
done
uv run legion results exports/escape-parallel exports/escape-serial exports/escape-team --baseline S1
```

For a token-matched serial sweep, pass `--match-tokens exports/escape-team` to the serial
sweep; see the [sweep guide](../../docs/sweeps.md#match-serial-budgets-to-team-usage) for the
matching rules and required exported results. For a local run on a machine with Docker
and Compose, override the default Podman backend:

```sh
uv run legion launch experiments/escape-room/team.yaml --environment.backend docker
```
