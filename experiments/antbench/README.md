# antbench

Ten agents play one [AntBench](https://huggingface.co/spaces/HuggingFaceSwarms/AntBench) game
together: each controls one ant, and the ants must carry a heavy load to its goal in a world
that runs in real time and does not wait for them. A game lasts at most one hour of game time
(3,600 s at speed 1), or until the load is in place.

The dataset `HuggingFaceSwarms/antbench` (private) holds both halves, pinned by commit in the
spec (`task.revision`): the world (`world/`: AntBench's service and `entrypoint.sh`) and 18
tasks (`tasks/<task>/`): the gates `antbench-ant`, the tunnel `antbench-ant-tunnel`, the boulder
`antbench-ant-boulder`, and five seeded variants of each (`antbench-ant-gates-spread-<seed>`,
`antbench-ant-tunnel-spread-<seed>`, `antbench-ant-boulder-random-<seed>`, seeds 881, 3834, 4065,
6751 and 9378). `ANTBENCH_TASK` (`task.selector`) picks the task; each task's `world.env` holds
the game's settings (layout, seed, comms), which the world reads: agents never read the file
(`observe` shows some settings, not the seed). The task text names no harness: legion adds how
to call the tools.

Each agent is a Trial of the task in its own HF Sandbox (`python:3.12-slim`), with one worker
and the controller on HF Jobs (`compute: hf-jobs`). Agents call AntBench's four routes
(`observe`, `ready`, `action`, `advertise`) with the `world.*` tools through the worker's
gateway, which adds each agent's own ant credential (docs/world.md, "Env worlds"), so sandboxes
hold neither an ant credential nor a key. The world runs in one trusted CPU job on port 8000 in
the run's network group, with no exposed port, so only the workers reach it. `agent-001` plays
ant 0, `agent-002` ant 1, and so on. Each credential is derived from `ANTBENCH_ENV_SECRET` and
the agent's name, by the gateway and by the world job's launcher (`python -m legion.harbor.env`)
alike. The world gets one ant per agent; half of them, rounded up, must lift together to move
the load (`ANT_REQUIRED_LIFTERS` overrides it).

The game's clock starts once every ant called `ready`. About 300 s after the first ant is ready
(`ANT_DEADLINE_S`), the world readies the ants still missing, once, so one agent that never comes
up blocks no one; such an ant stands still until its agent's first command. When the game ends,
the world saves its result and transcript, keeps serving for `ANT_DRAIN_S` (120) seconds so late
agents read `done`, and exits.

**The score** is the world's `result.json`, not a per-agent reward: every Trial's verifier writes
0. The world replays its log from the seed and checks the final state, so `success` and
`verified` are the team's score; `ticks` and `timing` say how long the game took. It lands with
the transcript (`episode.jsonl`) in `$BUCKET_ID` under `antbench/<RUN_NAME>/`; `python3
ant_service.py replay episode.jsonl` in the dataset's `world/antbench` re-scores it offline.

**Needs**

- `HF_TOKEN`: Jobs permission and bucket create/write access in your personal account, and read
  access to the dataset (it starts the jobs; the world job mounts the dataset with it). If
  `legion launch` cannot clone the dataset, give git your Hub login
  (`hf auth login --add-to-git-credential`).
- `HF_INFERENCE_TOKEN`: inference only; only the workers' gateways hold it, never a sandbox.
- `ANTBENCH_ENV_SECRET`: the run's secret, new for each run (`openssl rand -hex 24`); the
  worker and the world job get it as a job secret.
- `ANTBENCH_TASK`: the task to play (default `antbench-ant`); the world job plays the same one.
- `BUCKET_ID` (`<your-username>/<name>`: the world job writes the result into its `antbench/`
  folder); optional `RUN_NAME`. `legion init` writes every `${VAR}` of the spec into `run.env`.

The spec omits `namespace`: jobs and sandboxes use `HF_TOKEN`'s personal account and router
calls the inference key's default billing account ([billing and storage](../../docs/billing.md)).
The world job must run in the same namespace as the swarm (`hf jobs run --namespace <ns>` if the
spec sets one): a network group belongs to one namespace.

**Cost** (estimates, for one game of up to an hour):

- Tokens: a few dollars for ten agents at the spec's prices: almost all input is cached, at
  $0.003 per 1M tokens against $0.15 uncached. Re-read the router's `/v1/models` before a run.
  `limits.budget_usd` (10) stops the agents; after `done`, each extra loop round is a short turn per
  agent, bounded by `loop.while.max_rounds` (4).
- HF Jobs: the world job and the worker on `cpu-basic`, the controller on `cpu-upgrade`, ten
  `cpu-basic` sandboxes, and a small hourly rate per exposed port (the worker's gateway).

**Launch**

Use an `hf` CLI whose `hf jobs run` has `--network-group` and `--network-alias`
(huggingface_hub 2.5 has both).

```sh
# 1. legion's wheel from this checkout, and the run folder; fill in run.env
W=$(uv run scripts/publish-wheel.sh "hf://buckets/<your-username>/legion/dist")
uv run legion init $PWD/runs/antbench-1 --from experiments/antbench
set -a; . runs/antbench-1/run.env; set +a
hf buckets create "$BUCKET_ID" --private --exist-ok   # the world job mounts it before launch
export LEGION_NETWORK_GROUP=antbench-1
REV=7bc25ea719d9e734d58b0250db8dde047fe2c3eb   # the spec's task.revision
# 2. the world, in the run's network group as `antbench` (the spec's upstream); nothing public.
#    Legion's launcher gets a venv of its own; AntBench needs only the image's Python.
hf jobs run --detach --name antbench-world --flavor cpu-basic --timeout 2h \
  --network-group "$LEGION_NETWORK_GROUP" --network-alias antbench \
  --secrets ANTBENCH_ENV_SECRET -e ANTBENCH_TASK="${ANTBENCH_TASK:-antbench-ant}" \
  -e ANTBENCH_OUT="/out/${RUN_NAME:-antbench-1}" \
  -v "hf://datasets/HuggingFaceSwarms/antbench@$REV:/antbench" \
  -v "${W%/*}:/wheel:ro" -v runs/antbench-1/experiment:/spec \
  -v "hf://buckets/$BUCKET_ID/antbench:/out:rw" \
  python:3.12-slim bash -c 'set -e; export PIP_ROOT_USER_ACTION=ignore
    pip install -q uv
    mkdir /opt/deps && tar -xf /wheel/harbor-deps.tar -C /opt/deps
    echo "msgboard @ file://$(ls /opt/deps/msgboard-*.whl)" > /opt/deps/overrides.txt
    uv venv -q /opt/legion && uv pip install -q --python /opt/legion/bin/python /wheel/legion-*.whl \
      -c /opt/deps/constraints.txt --overrides /opt/deps/overrides.txt
    exec /opt/legion/bin/python -m legion.harbor.env /spec/spec.yaml -- \
      bash /antbench/world/entrypoint.sh "$ANTBENCH_TASK"'
# 3. the swarm, in the same group: a controller job starts too (docs/deploy-job.md)
export LEGION_RUN_DIR=$PWD/runs/antbench-1 LEGION_WHEEL_URL=$W
uv run legion launch runs/antbench-1/experiment
```

The launcher hands the world `ANT_TOKEN_0` ... (one per agent) and keeps `ANTBENCH_ENV_SECRET`
from it. The `/spec` folder is synced to your `jobs-artifacts` bucket first (`hf jobs run -v`).
Calls made before the world is up answer `upstream_unreachable` and agents retry; start the world
job first so it is up by the time the sandboxes are.

**Watch**

- `uv run legion status antbench-1`: agents, turns, cost.
- `hf jobs logs <world job id>`: `deadline: readied seats [...]` names the ants whose agents
  missed the start (ant `i` is agent `i+1`); `result: {...}` is the game's result, also saved
  as `result.json`.

**Stop**

```sh
export LEGION_NETWORK_GROUP=antbench-1       # else release finds no controller (it ends it)
uv run legion stop antbench-1 --interrupt --release   # ends turns and Trials, then the controller
hf jobs cancel <world job id>   # if it has not exited itself after the game and its drain
```

Another game needs a new world job (a new `ANTBENCH_ENV_SECRET`) and a new run.
