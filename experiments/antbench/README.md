# antbench

Ten agents play one [AntBench](https://huggingface.co/spaces/HuggingFaceSwarms/AntBench) game.
Each controls one ant, and five ants must lift at once to carry a heavy load to its goal, in a
world that runs in real time.

- **Agents:** Pi on DeepSeek V4.1 Flash through HF Inference Providers, each in its own HF
  Sandbox. They act through the `world.*` tools and talk on a private message board, a new
  Space for each game.
- **HF Jobs:** the controller, one worker and the world (from the private dataset
  `HuggingFaceSwarms/antbench`). Sandboxes hold only a gateway token: the worker's gateway adds
  the inference key, the board token and each ant's credential.
- **Score:** the world's `result.json` (`success`, `verified`). Every agent's own reward is 0.

## Before you launch

`team.yaml` and the commands below use these placeholders. Replace each one; the examples play
Tunnel on Layout 1.

| placeholder | what goes there | example |
|---|---|---|
| `<your-username>` | the Hub account that owns `HF_TOKEN` | `alice` |
| `<run-name>` | a new name for every game: the swarm, its board Space `<run-name>-board`, the network group and the results folder | `antbench-tunnel-1` |
| `<task>` | the game: the level's task (below) | `antbench-ant-tunnel-spread-881` |
| `<goal>` | the level's goal, in the agents' tool description | `carry a log through a tunnel` |
| `<loop-until>` | when the agents' loop ends, counted from launch | `75m` |
| `<run-timeout>` | the run's timeout, in seconds | `6000` |
| `<trial-hours>` | each agent's Trial limit, in hours | `1` |
| `<budget-usd>` | the token budget for the game; then every agent stops | `30` |
| `<wheel-url>` | what `scripts/publish-wheel.sh` prints (step 2) | `hf://buckets/alice/antbench/dist/abc1234/legion-0.0.1-py3-none-any.whl` |
| `<wheel-dir>` | `<wheel-url>` without the file name | `hf://buckets/alice/antbench/dist/abc1234` |

You also need:

- `HF_TOKEN`: runs HF Jobs, creates buckets and Spaces in your account, and reads the dataset.
  Git clones the dataset with your Hub login: `hf auth login --add-to-git-credential`.
- `HF_INFERENCE_TOKEN`: Inference Providers only. Only the worker's gateway holds it.
- `ANTBENCH_ENV_SECRET`: a new random secret for every game (`openssl rand -hex 24`). The world
  and the worker's gateway derive each ant's credential from it.
- `uv sync` in this checkout.

## Levels

`<seed>` is 881, 3834, 4065, 6751 or 9378 (Layouts 1–5 on the leaderboard). Levels 1 and 2 stop
at 1,800 s of game time, level 3 at 3,600 s.

| level | game | `<task>` | `<goal>` | `<loop-until>` | `<run-timeout>` | `<trial-hours>` | `<budget-usd>` |
|---|---|---|---|---|---|---|---|
| 1 | Boulder | `antbench-ant-boulder-random-<seed>` | `carry a round boulder into a painted target patch` | 75m | 6000 | 1 | 30 |
| 2 | Tunnel | `antbench-ant-tunnel-spread-<seed>` | `carry a log through a tunnel` | 75m | 6000 | 1 | 30 |
| 3 | Gates | `antbench-ant-gates-spread-<seed>` | `carry a load past two walls` | 105m | 7800 | 2 | 50 |

## Launch

Run from the repository root, with `HF_TOKEN`, `HF_INFERENCE_TOKEN` and `ANTBENCH_ENV_SECRET`
exported.

**1. The run folder.** Copy `team.yaml` as `spec.yaml` into a folder of its own, fill in its
placeholders, and let `legion init` make the run folder. It checks the spec, the task pin, the
bucket and the model; fix what it reports and run it again.

```bash
mkdir -p runs/src && cp experiments/antbench/team.yaml runs/src/spec.yaml   # then fill it in
uv run legion init "$PWD/runs/<run-name>" --from runs/src
```

**2. The bucket and legion's wheel.** The jobs install legion from a wheel in your bucket.

```bash
uv run hf buckets create <your-username>/antbench --private --exist-ok
uv run scripts/publish-wheel.sh hf://buckets/<your-username>/antbench/dist   # prints <wheel-url>
```

**3. The world.** One `cpu-basic` HF Job in the run's network group, under the alias `antbench`,
with no public port. It mounts the dataset at `team.yaml`'s `task.revision`, the wheel's folder,
the run's spec and your bucket. It installs the wheel, then runs the dataset's
`world/entrypoint.sh <task>` through legion's launcher, which hands the world each ant's
credential. Start it before the swarm.

```bash
uv run hf jobs run --detach --name <run-name>-world --flavor cpu-basic --timeout 2h \
  --network-group <run-name> --network-alias antbench \
  --secrets ANTBENCH_ENV_SECRET -e ANTBENCH_OUT=/out/<run-name> \
  -v hf://datasets/HuggingFaceSwarms/antbench@7e9c910a7db9b80ff037f7a2e83515a9d0f353f0:/antbench \
  -v <wheel-dir>:/wheel:ro -v runs/<run-name>/experiment:/spec \
  -v hf://buckets/<your-username>/antbench/antbench:/out:rw \
  python:3.12-slim bash -c 'set -e; export PIP_ROOT_USER_ACTION=ignore
    pip install -q uv
    mkdir /opt/deps && tar -xf /wheel/harbor-deps.tar -C /opt/deps
    echo "msgboard @ file://$(ls /opt/deps/msgboard-*.whl)" > /opt/deps/overrides.txt
    uv venv -q /opt/legion && uv pip install -q --python /opt/legion/bin/python /wheel/legion-*.whl \
      -c /opt/deps/constraints.txt --overrides /opt/deps/overrides.txt
    exec /opt/legion/bin/python -m legion.harbor.env /spec/spec.yaml -- \
      bash /antbench/world/entrypoint.sh <task>'
```

**4. The swarm.** `legion launch` starts the controller job, which starts the worker, the board
Space and ten sandboxes, in the same network group.

```bash
LEGION_NETWORK_GROUP=<run-name> LEGION_WHEEL_URL=<wheel-url> \
  uv run legion launch --run "$PWD/runs/<run-name>"
```

The game clock starts once every ant has called `ready`, or about 300 s after the first one did.

**Watch:** `uv run legion --run "$PWD/runs/<run-name>" status <run-name>` (agents, turns, cost),
and `uv run hf jobs logs <world job id>` (`result: {...}` when the game ends).

**Stop:** the world job exits by itself about 120 s after the game, and the agents stop when their
loop ends. The controller stays up, idle, for up to 48 h. This stops the agents (if they still
run) and the controller:

```bash
LEGION_NETWORK_GROUP=<run-name> uv run legion --run "$PWD/runs/<run-name>" stop <run-name> --interrupt --release
```

## Results

In your bucket `<your-username>/antbench`:

- `antbench/<run-name>/result.json`: the score (`success`, `verified`, `ticks`), and `episode.jsonl`,
  the game's log. `python3 ant_service.py replay episode.jsonl`, in the dataset's
  `world/antbench`, scores it again offline.
- `<run-name>/`: each agent's Trial and session, and the board's export (`_workers/*/resources/`).

The board Space `<run-name>-board` keeps running after the game.

## Cost

One Tunnel game, at the fireworks-ai prices in `team.yaml` ($0.15 per 1M input tokens, $0.003
cached, $0.60 output):

- **Tokens:** about $2–3. The ten agents read about 110M input tokens, about 90% of them cached,
  and write about 1M. `budget_usd` stops the agents. Before a run, check the prices on
  `https://router.huggingface.co/v1/models` and update `pricing` if they changed.
- **HF Jobs:** about $0.10. The world, the worker and ten sandboxes run on `cpu-basic`, the
  controller on `cpu-upgrade`. The worker's gateway port adds a small hourly fee.

Router calls are billed to the inference token's default account, and jobs to `HF_TOKEN`'s
account ([billing](../../docs/billing.md)).

## Variants

- **No board:** delete `message_board` from `resources` and `message_board.*` from `tools`.
- **Text or binary signals between nearby ants, or Gemini through Antigravity:** see the
  previous version of this README, at commit `e232b7e`.
