# antbench

Ten agents play one AntBench game
together: each controls one ant, and the ants must carry a heavy load to its goal in a world
that runs in real time and does not wait for them. A game lasts at most one hour of game time
(3,600 s at speed 1), or until the load is in place.

The dataset [`HuggingFaceSwarms/antbench`](https://huggingface.co/datasets/HuggingFaceSwarms/antbench)
holds both halves, pinned by commit in the spec (`task.revision`): the world (`world/`:
AntBench's service and `entrypoint.sh`) and 19 team tasks (`tasks/<task>/`): the paper Gates
`antbench-ant-paper-gates` (below), the gates `antbench-ant`, the tunnel `antbench-ant-tunnel`,
the boulder `antbench-ant-boulder`, and five seeded variants of each of the last three
(`antbench-ant-gates-spread-<seed>`, `antbench-ant-tunnel-spread-<seed>`,
`antbench-ant-boulder-random-<seed>`, seeds 881, 3834, 4065, 6751 and 9378). Each also has a
`-solo` twin for a one-ant `harbor run` (the gates' is `antbench-ant-gates-solo`), which this
experiment does not use. `ANTBENCH_TASK`
(`task.selector`) picks the task; each task's `world.env` holds the game's settings (layout, seed,
comms), which the world reads: agents never read the file (`observe` shows some settings, not
the seed). The task text names no harness: legion adds how to call the tools.

The seeded variants make three levels. A run plays one task; set the level's values in
`run.env` (quote `ANTBENCH_GOAL`). The task's `world.env` ends a level 1 or 2 game early, at `ANT_STOP_AFTER_S` of game
time (the world stops it); `-e ANT_STOP_AFTER_S=<s>` on the world job overrides it (0: no cap):

| level | tasks | game cap (`world.env`) | `ANTBENCH_GOAL` | `LOOP_UNTIL` | `RUN_TIMEOUT` | `TRIAL_HOURS` |
|---|---|---|---|---|---|---|
| 1 | `antbench-ant-boulder-random-<seed>` | 1800 | `carry a round boulder into a painted target patch` | 75m | 6000 | 1 |
| 2 | `antbench-ant-tunnel-spread-<seed>` | 1800 | `carry a log through a tunnel` | 75m | 6000 | 1 |
| 3 | `antbench-ant-gates-spread-<seed>` | unset (3,600 s) | `carry a load past two walls` | 105m | 7800 | 2 |

Level 3 also sets `TURN_TIMEOUT=70m` in `run.env`, so one agent turn can outlast the hour-long
game; levels 1 and 2 keep the spec's default, 30m.

`BUDGET_USD` (ten agents, one game) per level and model:

| model | level 1 | level 2 | level 3 |
|---|---|---|---|
| DeepSeek V4.1 Flash (the spec's) | 30 | 30 | 50 |
| Gemini 4 Hydrogen (below) | 50 | 50 | 150 |
| Gemini 4 Neon (below) | 15 | 100 | - |

**Paper Gates** (`antbench-ant-paper-gates`) is the headline level: the large-ant H2 arena of
Dreyer et al., PNAS 2025 ([doi:10.1073/pnas.2414274121](https://doi.org/10.1073/pnas.2414274121),
supplementary Table S1), with the load's start fitted from the paper's Movie S3, for comparison
with the real ants' games. It is a fixed layout (seed 7) with the published gap; the
[dataset's README](https://huggingface.co/datasets/HuggingFaceSwarms/antbench) has the geometry
and credit. Its `world.env` sets comms `none` and no cap, as
level 3. Play it with the settings below for comparable paper games; each is an option, set
where the table says:

| setting | value | where |
|---|---|---|
| task | `antbench-ant-paper-gates` | `run.env`: `ANTBENCH_TASK` |
| goal | `carry a load past two walls` | `run.env`: `ANTBENCH_GOAL` (the spec's default) |
| ants | 10 | the spec's `agents.count` (its default) |
| lifters | 5 | world job: `-e ANT_REQUIRED_LIFTERS=5` (half of 10, rounded up, is also the default) |
| steering | `all`: the load moves only while at least 5 attached ants apply force (lift = steer) | world job: `-e ANT_STEERING=all` |
| comms | text signals, up to 256 characters | world job: `-e ANT_COMMS=text`, and the spec's `advertise` route (Comms, below) |
| game cap | 3,600 s | world job: `-e ANT_STOP_AFTER_S=3600` (the native horizon; `result.json` records it as `stop_after_s`) |
| timing | `LOOP_UNTIL` 105m, `RUN_TIMEOUT` 7800, `TRIAL_HOURS` 2, `TURN_TIMEOUT` 70m | `run.env`, as level 3 |
| budget | `BUDGET_USD` 50 (DeepSeek V4.1 Flash, the spec's): measured $2.02 for one paper game (Dec 16) | `run.env` |
| team file | `team-paper.md`: there is no board and `advertise` is the only channel | the spec: `team_file: team-paper.md` |

```bash
# run.env, after `legion init`
ANTBENCH_TASK=antbench-ant-paper-gates
ANTBENCH_GOAL='carry a load past two walls'
LOOP_UNTIL=105m
RUN_TIMEOUT=7800
TRIAL_HOURS=2
TURN_TIMEOUT=70m
BUDGET_USD=50
```

```yaml
# paper Gates: the team file, at the spec's top level
team_file: team-paper.md
```

```bash
# Launch, step 1: the world job's extra settings
WORLD=(-e ANT_STEERING=all -e ANT_COMMS=text -e ANT_REQUIRED_LIFTERS=5 -e ANT_STOP_AFTER_S=3600)
```

`team_file` is read next to the spec (`legion init` copies the folder); legion adds its line to
every agent's instructions. Leave it out for comms `none` or with a board. The task text is the
same with or without `advertise` (it describes the tool "if you have it") and for either
steering mode (it explains both; `observe.settings.steering` says which applies).

**Replaying a paper game needs Python 3.12.** The world job runs `python:3.12-slim`; replay its
`episode.jsonl` with `python3.12` too. Python 3.12 changed floating-point `sum()`, which the paper
geometry uses, so a paper game replayed under 3.11 can give a different load centre of mass
and final fingerprint. See the dataset's
[`validation/PAPER_GATES.md`](https://huggingface.co/datasets/HuggingFaceSwarms/antbench/blob/main/validation/PAPER_GATES.md).

Each agent runs a Trial in its own HF Sandbox with Pi preinstalled. One worker and
the controller run on HF Jobs (`compute: hf-jobs`). Agents call AntBench's routes
(`observe`, `ready`, `action`; `advertise` with comms, below) with the `world.*` tools through the worker's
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
the transcript (`episode.jsonl`) in `$BUCKET_ID` under `antbench/<run name>/`; `python3.12
ant_service.py replay episode.jsonl` in the dataset's `world/antbench` re-scores it offline.

**Reporting a game.** `result.json` also records `clock_started_utc`, the seats that had not
called `ready` at the deadline, which the world then tried to ready (`deadline_readied_seats`),
and, per seat, `commands_applied` and `last_command_tick` (`null`: no command applied).

- Report deadline readiness on its own: it says nothing about when a seat played (an agent can
  queue a command before calling `ready`; it applies at the clock's first tick). When a seat
  took part, and whether it stopped, comes from the transcript and its agent's logs.
- Give the time since a seat's last command (`ticks` minus `last_command_tick`) only for a
  recorded tick. A command holds until replaced, and a control program may hold one for long:
  few commands are not inactivity.
- The task text states the level's cap; if you override `ANT_STOP_AFTER_S`, the text no longer
  matches. Count board and agent times from `clock_started_utc`, and report what agents did
  before it (pre-start coordination) separately.
- Compare only games with the same dataset revision, task text, harness and model provider,
  clock speed and seeds.

**Comms.** The tasks play with comms `none` (paper Gates settings use text, above): the spec
offers `observe`, `ready` and `action` only, with AntBench's own tool texts (`local-tools.json`), and agents coordinate through what
their ants sense. For the other modes, change the spec (in the run folder) and the world job:

- **Text** signals nearby ants see: add the route below under `resources.world.env.tools`, and
  `-e ANT_COMMS=text` to the world job.
- **Binary** signals (`0` or `1`): the same route with `advertisement`'s schema replaced by the
  one below, and `-e ANT_COMMS=binary`.
- **A message board** (comms stay `none` in the world): add the board resource and its tools
  below, and a new public board Space per run to `run.env`: `BOARD_SPACE=<your-username>/<run name>-board`.
  The worker deploys it at start (one worker per run) and the Space keeps running afterwards.

```yaml
# text or binary: under resources.world.env.tools
        advertise:
          method: POST
          path: /v1/advertise
          description: >-
            Replace your own persistent locally visible signal. It applies at the next tick.
            Increase signal_seq for new signals; retry identical seq/content. After restart
            continue above observe.signal.accepted_seq.
          parameters:
            type: object
            properties:
              run_id:
                type: string
              signal_seq:
                type: integer
                minimum: 1
              advertisement:            # binary: the schema below
                type: string
                maxLength: 256
            required: [run_id, signal_seq, advertisement]
            additionalProperties: false
# a board: under resources, and its tools next to world.*
  message_board:
    space_id: '${BOARD_SPACE}'
    private: false
tools:
  - world.*
  - message_board.*
```

```yaml
# binary: advertise's advertisement
              advertisement:
                type: integer
                enum: [0, 1]
```

**Gemini through Antigravity.** The spec plays Pi on DeepSeek V4.1 Flash. For Gemini 4 Hydrogen
or Neon, replace these keys of the spec, and put a Gemini API key in `GEMINI_API_KEY` (only the
workers' gateways hold it):

```yaml
harness: antigravity
model: gemini-4-hydrogen              # or gemini-4-neon
pricing: [1.5, 7.5, 0.075]            # gemini-4-neon: [3, 15, 0.15]
inference:
  urls: [https://generativelanguage.googleapis.com]
  api_key_env: GEMINI_API_KEY
  context_window: 1000000
```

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
  folder), and the level's values (above). `legion init` writes every
  `${VAR}` of the spec into `run.env`.

The spec omits `namespace`: jobs and sandboxes use `HF_TOKEN`'s personal account and router
calls the inference key's default billing account ([billing and storage](../../docs/billing.md)).
The world job must run in the same namespace as the swarm (`hf jobs run --namespace <ns>` if the
spec sets one): a network group belongs to one namespace.

**Cost** (estimates, for one game of up to an hour):

- Tokens: a few dollars for ten agents at the spec's prices: almost all input is cached, at
  $0.003 per 1M tokens against $0.15 uncached. Re-read the router's `/v1/models` before a run.
  `limits.budget_usd` (`BUDGET_USD`) stops the agents; after `done`, each extra loop round is a
  short turn per agent, bounded by `loop.while.max_rounds` (8).
- HF Jobs: the world job and the worker on `cpu-basic`, the controller on `cpu-upgrade`, ten
  `cpu-basic` sandboxes, and a small hourly rate per exposed port (the worker's gateway).

**Launch**

Use an `hf` CLI whose `hf jobs run` has `--network-group` and `--network-alias`
(huggingface_hub 2.5 has both). The commands need bash (they use arrays).

```bash
# 1. legion's wheel from this checkout, and the run folder; fill in run.env
W=$(uv run scripts/publish-wheel.sh "hf://buckets/<your-username>/legion/dist")
mkdir -p runs
rm -rf runs/antbench-source
cp -R experiments/antbench runs/antbench-source
mv runs/antbench-source/team.yaml runs/antbench-source/spec.yaml
uv run legion init $PWD/runs/antbench-1 --from runs/antbench-source --name antbench-1   # rerun to check
. runs/antbench-1/run.env
export HF_TOKEN HF_INFERENCE_TOKEN ANTBENCH_ENV_SECRET
hf buckets create "$BUCKET_ID" --private --exist-ok   # the world job mounts it before launch
REV=$(uv run python -c 'import sys; from legion.models import load_spec_yaml
print(load_spec_yaml(open(sys.argv[1]).read())["task"].get("revision") or "")' runs/antbench-1/experiment/spec.yaml)
: "${REV:?no task.revision in the run spec}"   # the world mounts the dataset at the spec's pin
WORLD=()   # extra ANT_* for the world, e.g. (-e ANT_STOP_AFTER_S=120 -e ANT_COMMS=text)
# 2. the world, in the run's network group as `antbench` (the spec's upstream); nothing public.
#    Legion's launcher gets a venv of its own; AntBench needs only the image's Python.
hf jobs run --detach --name antbench-world --flavor cpu-basic --timeout 2h \
  --network-group antbench-1 --network-alias antbench \
  --secrets ANTBENCH_ENV_SECRET -e ANTBENCH_TASK="${ANTBENCH_TASK:-antbench-ant}" \
  -e ANTBENCH_OUT=/out/antbench-1 "${WORLD[@]}" \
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
LEGION_NETWORK_GROUP=antbench-1 LEGION_WHEEL_URL="$W" uv run legion launch --run "$PWD/runs/antbench-1"
```

The launcher hands the world `ANT_TOKEN_0` ... (one per agent) and keeps `ANTBENCH_ENV_SECRET`
from it. The `/spec` folder is synced to your `jobs-artifacts` bucket first (`hf jobs run -v`).
Calls made before the world is up answer `upstream_unreachable` and agents retry; start the world
job first so it is up by the time the sandboxes are.

**Watch**

- `uv run legion --run "$PWD/runs/antbench-1" status antbench-1`: agents, turns, cost.
- `hf jobs logs <world job id>`: `deadline: readied seats [...]` names the ants that had not
  called `ready` at the deadline (ant `i` is agent `i+1`); `result: {...}` is the game's
  result, also saved as `result.json` (with `deadline_readied_seats` and each ant's
  `commands_applied`).

**Stop**

```sh
LEGION_NETWORK_GROUP=antbench-1 uv run legion --run "$PWD/runs/antbench-1" stop antbench-1 --interrupt --release
hf jobs cancel <world job id>   # if it has not exited itself after the game and its drain
```

`legion stop --release` drains the workers and stops the controller; the world job is separate
(`hf jobs cancel`). A world whose game never started (no agent called `ready`) does not exit
until its `--timeout`.

Another game needs a new world job (a new `ANTBENCH_ENV_SECRET`) and a new run: a fresh run name,
directory and network group, and that name in the world job's `ANTBENCH_OUT`.
