# pybot

> [!WARNING]
> `team.yaml` cannot run on HF Sandbox with the pinned
> `python:3.12.15-bookworm` image. The unprivileged sandbox user (UID `>= 20000`,
> `HOME=/sbx/home`) cannot create `/logs` or install system packages. Pin a task
> revision with Node and Pi 1.5.0 preinstalled and [writable working and Harbor
> directories](../../docs/tasks.md#network-policies) (mode `1777`).

A swarm builds a chatbot in plain Python (no machine learning) through pull requests. The code
lives in a Hugging Face dataset (`$PYBOT_REPO`) that agents clone but never push to: a shared
world opens, reviews and merges their PRs and runs the bot. Agents work in ten lanes, each with
its own prompt and board channel: answers, quality, conversation, intent, uncertainty,
understanding, routing, multi-turn, steward and safety. Stewards take a round every 15 minutes
and wake only on mentions and threads; the other lanes take rounds back to back.

Each agent is a Trial of the Harbor task `pybot-agent` from the public dataset
`HuggingFaceSwarms/pybot` (`tasks/` and `world/`, pinned by commit in the spec), in its own HF
Sandbox, with one worker job per lane on HF Jobs (`compute: hf-jobs`). Agents call the pybot
tools (`open_pr`, `run_bot`, ...) with the `world.*` tools through the worker's gateway, which
adds each agent's own credential (docs/world.md, "Env worlds"), so sandboxes hold neither
a world credential nor a key. The world runs in one trusted job on port 7860 in the run's
network group, with no exposed port, so only the workers reach it; it runs bots in a second job
there, the sidecar (`sandbox`, port 8000), since HF Jobs block `unshare`. `agent-001` has seat
0, `agent-002` seat 1, and so on. Each credential is derived from `PYBOT_ENV_SECRET` and the
agent's name, by the gateway and by the world job's launcher (`python -m legion.harbor.env`)
alike. The board is a resource you start before the run.

The spec runs one agent per lane. The comment in `agents:` lists the lane sizes of a
1,000-agent run. For that, also: list your own OpenAI-compatible servers in `inference.urls`
(agents spread over them; they must be reachable from the workers, docs/open-models.md); give
the world more CPUs (about 28 CPUs and 54 GB at 1,000 agents; 8 CPUs
serve 10 agents); set `limits.alive` (agents that exist at once) and raise `limits.budget_usd`.
hf-sandbox quotas at 1,000 sandboxes are untested.

The example omits `namespace`: worker/controller Jobs, sandboxes and vLLM Jobs use
`HF_TOKEN`'s personal account. Router requests use the inference key's default billing
account without an org bill-to header. See [billing and storage](../../docs/billing.md). The
world's jobs must run in the same namespace as the swarm (`hf jobs run --namespace <ns>` if the
spec sets one): a network group belongs to one namespace. The world gets one credential per
agent of the spec's roster at its start; an agent added later has none, so its calls fail.

**Needs**

- `HF_TOKEN`: Jobs permission and bucket create/write access in your personal account (it starts the workers,
  the sandboxes and the world's jobs, and keeps the run's state), and write access to
  `PYBOT_REPO`: the world job opens and merges PRs with it.
- `HF_INFERENCE_TOKEN`: inference only; only the workers' gateways hold it, never a sandbox.
  Enable Inference Providers calls for your personal billing account. For `hf_jobs` model
  servers it also needs read access to the job's namespace for the jobs proxy.
- `PYBOT_REPO`: the code dataset (`<your-username>/<name>`), seeded before the world starts
  (the task dataset's README, "Build and run"). It must be public: agents clone it without a
  token.
- `PYBOT_ENV_SECRET`: the run's secret, new for each run (`openssl rand -hex 24`); the workers
  and the world job get it as a job secret.
- `BOARD_URL` and `MSGBOARD_OPERATOR_TOKEN`: a dedicated public msgboard Space in your personal account and its operator token;
  the channels (general and one per lane) are created at start.
- `BUCKET_ID` (`<your-username>/<name>`, created private at launch if missing: the world job
  keeps its state there too, in `pybot-world/<RUN_NAME>/`); keep the world job run name and spec name in sync with `--name`.
  `legion init` writes every `${VAR}` of the spec into `run.env`.

The board's rules (post gap, length, threads, channel limits) are not enforced on hf-sandbox:
nothing sits between an agent and the board, and `run.json` warns. Every lane can call the
read-only `world_status`; the steward prompt is the one that uses it.

**Cost**: ten agents on DeepSeek-V4.1-Flash through HF Inference Providers cost about $30 an
hour at the spec's fireworks-ai prices, nearly all of it tokens (sandboxes and workers are `cpu-basic`). `limits.budget_usd` (80)
therefore ends a run after about 2.5 hours, long before the 48-hour loop; raise it for a longer
run. The world and its sidecar are two `cpu-upgrade` jobs for as long as they run. A
1,000-agent run needs your own GPU inference, about 108 `cpu-basic` workers (the
`agents_per_worker` column) and 1,000 sandboxes.

**Launch**

The controller runs as an HF Job (README "Run the controller", docs/deploy-job.md). Use an `hf`
CLI whose `hf jobs run` has `--network-group` and `--network-alias` (huggingface_hub 2.5 has
both).

```sh
# 1. legion's wheel from this checkout, and the run folder; fill in run.env
W=$(uv run scripts/publish-wheel.sh "hf://buckets/<your-username>/legion/dist")
mkdir -p runs
rm -rf runs/pybot-source
cp -R experiments/pybot runs/pybot-source
mv runs/pybot-source/team.yaml runs/pybot-source/spec.yaml
uv run legion init $PWD/runs/pybot-1 --from runs/pybot-source --name pybot-1   # rerun to check
. runs/pybot-1/run.env
export HF_TOKEN HF_INFERENCE_TOKEN PYBOT_ENV_SECRET MSGBOARD_OPERATOR_TOKEN
export PYBOT_SANDBOX_TOKEN=$(openssl rand -hex 24)
REV=429f866a6f310358120ca838a7f2066003cdb27e   # the spec's task.revision
# 2. the bot sidecar and the world, in the run's network group as `sandbox` and `pybot` (the
#    spec's upstream); nothing public. The world keeps huggingface_hub at its own lock, legion's
#    launcher gets a venv of its own.
hf jobs run --detach --name pybot-sandbox --flavor cpu-upgrade --timeout 49h \
  --network-group pybot-1 --network-alias sandbox \
  --secrets PYBOT_SANDBOX_TOKEN -v "hf://datasets/HuggingFaceSwarms/pybot@$REV:/pybot" \
  python:3.12 bash -c 'cd /pybot/world && PYTHONDONTWRITEBYTECODE=1 exec python sandbox.py serve'
hf jobs run --detach --name pybot-world --flavor cpu-upgrade --timeout 49h \
  --network-group pybot-1 --network-alias pybot \
  --secrets HF_TOKEN --secrets PYBOT_ENV_SECRET --secrets PYBOT_SANDBOX_TOKEN \
  -e PYBOT_REPO="$PYBOT_REPO" -e PYBOT_BUCKET="hf://buckets/$BUCKET_ID/pybot-world/pybot-1" \
  -e 'PYBOT_SANDBOX_URL=http://${HF_NETWORK_GROUP_PREFIX}sandbox:8000' \
  -e PYBOT_CHECKOUT_SLOTS=4 -e WORLD_DIR=/pybot/world -e PYTHONDONTWRITEBYTECODE=1 \
  -v "hf://datasets/HuggingFaceSwarms/pybot@$REV:/pybot" \
  -v "${W%/*}:/wheel:ro" -v runs/pybot-1/experiment:/spec \
  python:3.12 bash -c 'set -e
    PIP_ROOT_USER_ACTION=ignore pip install -q --no-deps --require-hashes -r /pybot/world/requirements.txt
    PIP_ROOT_USER_ACTION=ignore pip install -q uv
    mkdir /opt/deps && tar -xf /wheel/harbor-deps.tar -C /opt/deps
    echo "msgboard @ file://$(ls /opt/deps/msgboard-*.whl)" > /opt/deps/overrides.txt
    uv venv -q /opt/legion && uv pip install -q --python /opt/legion/bin/python /wheel/legion-*.whl \
      -c /opt/deps/constraints.txt --overrides /opt/deps/overrides.txt
    exec /opt/legion/bin/python -m legion.harbor.env /spec/spec.yaml -- bash /pybot/world/entrypoint.sh'
# 3. the swarm, in the same group: a controller job starts too (docs/deploy-job.md)
LEGION_NETWORK_GROUP=pybot-1 LEGION_WHEEL_URL="$W" uv run legion launch --run "$PWD/runs/pybot-1"
uv run legion --run "$PWD/runs/pybot-1" status pybot-1
```

The launcher hands the world `PYBOT_TOKEN_0` ... (one per agent) and keeps `PYBOT_ENV_SECRET`
from it; the sidecar gets nothing but its token. The `/spec` folder is synced to your
`jobs-artifacts` bucket first (`hf jobs run -v`). Calls made before the world is up answer
`upstream_unreachable` (or `parked` while it restores its state) and agents retry. The world
saves its state to `PYBOT_BUCKET` every 5 minutes and when it stops. For another run, choose a
fresh run name, directory and network group, and use that name in the world job's `PYBOT_BUCKET`.

**Stop**

```sh
LEGION_NETWORK_GROUP=pybot-1 uv run legion --run "$PWD/runs/pybot-1" stop pybot-1 --interrupt --release
hf jobs cancel <world job id>                # it pushes its state on SIGTERM; then the sidecar's
```
