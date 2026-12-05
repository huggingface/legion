# Adding Harbor tasks

Legion runs tasks from Hugging Face dataset repositories through Harbor. Each agent
gets its own task environment. A shared board or world is configured separately in
the Legion spec.

When configuring an agent to run the task, follow the
[model sampling guidance](open-models.md#sampling-defaults).

## Format references

Use the upstream documentation for the format and Hub conventions:

- [Harbor task format](https://docs.harborframework.com/tasks/overview): task files,
  environment configuration, reference solutions, and verifier rewards.
- [Hub RL environment dataset metadata](https://huggingface.co/docs/hub/datasets-cards#declare-an-rl-environment-dataset):
  the `rl-environment` and `harbor` tags for discoverability and framework compatibility.
- [TRL's Harbor dataset layout](https://huggingface.co/docs/trl/harbor#the-dataset):
  the `tasks/<task_id>/` layout in a Hugging Face dataset repository.

These are shared conventions; the sections below cover selecting and running a
task with Legion. Check compatibility with Legion's pinned Harbor version when using
features from newer upstream documentation.

## Publish a task

Put each self-contained task under `tasks/<task-name>/` in your dataset:

```text
tasks/my-task/
  instruction.md
  task.toml
  environment/
    Dockerfile
  tests/
    test.sh
  solution/           # optional reference solution
```

`instruction.md` explains the task to the agent. `task.toml` defines Harbor's
agent, environment, and verifier settings. The environment contains the task's
runtime; the verifier checks the submission and writes Harbor's reward output.
Use the Harbor task format supported by the version pinned in `pyproject.toml`.

Add a dataset card (`README.md` at the repository root) with this YAML metadata:

```yaml
---
tags:
  - rl-environment
  - harbor
---
```

The tags describe compatibility and help users find the dataset; they do not run
or validate its tasks. Document the task's requirements and license in the card.

Keep required files in the task or its declared image. A task must not depend on
paths from the publishing machine. Build and verify it with Harbor before
publishing, including a known successful submission and an incorrect submission.
Commit the task to the dataset and record the full commit SHA.

### Use a private Hub container image

Set the task's `[environment].docker_image` to `cr.hf.co/<owner>/<image>:<tag>`, or use
that reference in a `FROM` instruction in `environment/Dockerfile`. The same options
apply to a separate verifier through `[verifier.environment].docker_image` or its
Dockerfile. Public Hub images can be pulled anonymously.

For a private image, the worker needs an `HF_TOKEN` with read access to the
[container repository](https://huggingface.co/docs/hub/containers). Export `HF_TOKEN`
before a local launch, or set it in the [Slurm cluster secrets file](slurm.md#cluster-profile).
Local runs can also use their engine's existing registry login. Legion supplies the
credentials to the host container client through a private temporary file. The task and
verifier can refer to the image by name and keep their own runtime secrets separate.

## Grade in the verifier

A task grades itself. Its grading lives in `tests/`: Harbor runs `tests/test.sh` after the
agent, and the script writes the reward to `/logs/verifier/reward.txt` (one number) or
`/logs/verifier/reward.json` (named numeric rewards) ([verifier contract][h-verifier]). That
includes LLM judges: the judge call belongs in `tests/`, not in a script that rescores a run
afterwards. Legion keeps the reward Harbor records, and nothing downstream regrades it.

For a judge that needs an API key, set the verifier up like this in `task.toml`:

```toml
artifacts = ["/app/answer.md"]  # what the judge grades; top level, before any section

[verifier]
environment_mode = "separate"
network_mode = "allowlist"
allowed_hosts = ["router.huggingface.co"]  # the judge's host, nothing else
timeout_sec = 240  # the judge's whole run, retries included

[verifier.env]
JUDGE_API_KEY = "${JUDGE_API_KEY}"  # read from the environment Harbor runs in
```

- Pass the key through `[verifier.env]`, never `[environment.env]` or the task files, so it
  reaches only the verifier. Under Legion, name it in the spec's `task.secrets`
  ([Pass values to a task](#pass-values-to-a-task-workersenv)).
- `environment_mode = "separate"` runs the verifier in a fresh container the agent never
  touched. It doesn't see the agent's files, so list what it grades in `artifacts`.
- `network_mode = "allowlist"` lets the verifier reach the judge's host and nothing else.
- Write a judgment artifact next to the reward, such as `/logs/verifier/judgment.json` with the
  judge model, its raw reply and the parsed score, so a grade can be audited without rerunning it.
- Fail loudly. When the judge call fails or its reply doesn't parse, exit non-zero without
  writing a reward file: Harbor then records a verifier error, which
  [`legion.results`](results.md#outcomes) reports as `harness_error`, not a graded 0. Score 0
  only when the judge actually ruled the answer wrong.
- Size `timeout_sec` for the judge's retries. Legion waits as long as Harbor would: once an
  agent is done, its Trial gets the verifier's `timeout_sec`, plus `[environment]
  build_timeout_sec` to start the separate container, plus the `[[verifier.collect]]` hooks'
  timeouts and a minute to move artifacts. `legion launch` reads these from the pinned
  `task.toml`, and drains, stops and worker deadlines leave room for them. A verifier that runs
  past its own `timeout_sec` ends in Harbor's `VerifierTimeoutError`, which
  [`legion.results`](results.md#outcomes) reports as `timeout`, as under `harbor run`.

Upstream judge adapters mostly use shared mode and a public network ([omnimath][h-omnimath]):
the verifier then runs in the agent's container with open egress. We recommend separate and
allowlist instead, so nothing the agent left behind can reach the judge key. Harbor 0.25.0,
Legion's pin, enforces `allowlist` on the `podman`, `docker` and `e2b` backends; `hf-sandbox`
rejects it.

References, pinned to Harbor 0.25.0 (`fdba28f`), the version Legion runs:

- [Verifier contract][h-verifier] (it calls `artifacts` a section; in `task.toml` it is a
  top-level list) and the [verifier config schema][h-config].
- A minimal LLM-judge task: [llm-judge-example][h-llm-judge].
- Judge adapters: [omnimath][h-omnimath], and [hle's verifier][h-hle], which writes
  `judgment.json` and fails loudly when the judge errors.
- Rubric judges, if you want them: [RewardKit judge criteria][h-rewardkit].
- In-house: [IMO-ProofBench](https://huggingface.co/datasets/HuggingFaceSwarms/IMO-ProofBench/tree/706935f0f3421427ede77f9bc47dc2d2b706f7de)
  runs a Kimi judge in a separate, allowlisted verifier and writes `reward.json` and
  `judgment.json`.

A Trial's reward is the score. Across Trials, `harbor run` reports Harbor's job metrics. The
[default metric][h-mean-default] is a [mean][h-mean]: a single reward key is averaged as `mean`,
several keys are each averaged, and a missing key counts as 0. [pass@k][h-pass-at-k] is
reported only when every reward is a single 0 or 1, for k = 2, 4, 5, 8, 10, … up to the fewest
attempts any task has, so it needs `-k 2` or more. In Harbor 0.25.0 a Trial with no reward,
such as a verifier error, counts as 0 in both. For a legion run, [`legion.results`](results.md)
gives each Trial's `rewards` and outcome, with verifier errors kept apart as `harness_error`; it
doesn't aggregate them, so average completed Trials the way Harbor does rather than writing a
scorer per experiment.

[h-verifier]: https://github.com/harbor-framework/harbor/blob/fdba28fc411e47e8765420a1a063b4918fce3def/docs-mintlify/tasks/verifier.mdx
[h-config]: https://github.com/harbor-framework/harbor/blob/fdba28fc411e47e8765420a1a063b4918fce3def/src/harbor/models/task/config.py#L580
[h-llm-judge]: https://github.com/harbor-framework/harbor/tree/fdba28fc411e47e8765420a1a063b4918fce3def/examples/tasks/llm-judge-example
[h-omnimath]: https://github.com/harbor-framework/harbor/blob/fdba28fc411e47e8765420a1a063b4918fce3def/adapters/omnimath/src/omnimath/task-template/task.toml#L37-L43
[h-hle]: https://github.com/harbor-framework/harbor/tree/fdba28fc411e47e8765420a1a063b4918fce3def/adapters/hle/src/hle/task-template/tests
[h-rewardkit]: https://github.com/harbor-framework/harbor/blob/fdba28fc411e47e8765420a1a063b4918fce3def/docs-mintlify/rewardkit/judge-criteria.mdx
[h-mean]: https://github.com/harbor-framework/harbor/blob/fdba28fc411e47e8765420a1a063b4918fce3def/src/harbor/metrics/base.py#L14-L35
[h-mean-default]: https://github.com/harbor-framework/harbor/blob/fdba28fc411e47e8765420a1a063b4918fce3def/src/harbor/job.py#L842-L844
[h-pass-at-k]: https://github.com/harbor-framework/harbor/blob/fdba28fc411e47e8765420a1a063b4918fce3def/src/harbor/utils/pass_at_k.py#L32-L84

## Check it runs without Legion

A dataset is ready for Legion when it doesn't need Legion:

```sh
# a clean environment with only Harbor, at the version in Legion's pyproject.toml
uv venv /tmp/harbor-only && uv pip install -p /tmp/harbor-only 'harbor==0.25.0'
/tmp/harbor-only/bin/harbor run -p tasks/my-task -a oracle  # the reference solution scores full reward
/tmp/harbor-only/bin/harbor run -p tasks/my-task -a nop     # doing nothing scores 0
! grep -rniI legion tasks/                                  # succeeds when nothing matches
```

The `grep` covers `legion`, `LEGION_*` and `.legion/`: a task that names them depends on
Legion, and that part belongs in `experiments/<exp>/`. Run it over any generators, graders or
scripts outside `tasks/` too.

`harbor run` uses Docker by default; add `-e podman` where there is no Docker. For a verifier
with `network_mode = "allowlist"`, plain Harbor 0.25.0 on podman needs a Compose V2 provider
behind `podman compose` (docker-compose over `podman.socket`): it applies the allowlist with
`compose exec --no-TTY`, which podman-compose 1.x, as on the HF cluster, rejects. Legion's
`podman` backend works around this ([envs.py](../src/legion/harbor/envs.py)), so the same task
runs under Legion either way.

## Where things live

- **The dataset** holds plain Harbor tasks: `tasks/<task-name>/`, plus any generators, graders
  and checks that run through Harbor. It has no legion specs, imports, tool modules or drivers,
  and nothing that reads `.legion/`, so it runs under Harbor alone.
- **Legion's `experiments/<exp>/`** holds only the specs (`team.yaml` / `solo.yaml`, variants and any
  `sweep.yaml`), `team.md` or prompts, and a README
  ([experiments/README.md](../experiments/README.md)). The spec pins the dataset with
  `task.revision`; no path in it points into a dataset download.

## Select it in Legion

Add this block to a working experiment spec:

```yaml
task:
  repo: https://huggingface.co/datasets/your-org/your-tasks
  revision: <published-commit-sha>
  selector: my-task
```

Without `dataset`, Harbor discovers tasks in the repository. For a Harbor registry,
set `dataset: name@version`; registry entries may point to their own task commits.
`selector` matches task names, by exact name or glob, and must select exactly one
task: every agent runs it. Pin `revision` to a commit to make the selection reproducible.

To give each agent its own task, make `selector` a list with one entry per agent. Each
entry must match exactly one task, and the first agent (`agent-001`) runs the first
entry's, `agent-002` the second's, and so on, in the list's order. This needs
`naming: consecutive-id`, `agents.count` equal to the list's length, and no roles. Use it
for private information per agent, or to run a few tasks of a multi-task dataset side by
side, one agent each:

```yaml
naming: consecutive-id
agents:
  count: 2
task:
  repo: https://huggingface.co/datasets/your-org/your-tasks
  revision: <published-commit-sha>
  selector: [task-a, task-b]  # agent-001 runs task-a, agent-002 task-b
```

The team stays one type on one worker and board, and can't be resized in a run. Each
agent's Trial gets only its own task (instruction, files and tests).

Workers download a Hub dataset's task with `huggingface_hub` (a snapshot of just the task's
folder at the pinned revision), so Git LFS files arrive as files and need no `git-lfs`. Task
selection still reads the repository with Git. A snapshot keeps no Git file modes: Harbor makes
`tests/test.sh` and `solution/solve.sh` executable, but any other script a task runs directly
needs a `chmod +x` (in its Dockerfile, say) or an explicit interpreter (`bash script.sh`).

For a private dataset, the process resolving the task needs Git credentials with read
access, and both it (`legion launch` reads the task's `task.toml`) and the worker downloading
the task need `HF_TOKEN` (or a saved `hf auth login`).
Configure your existing HF login for Git, for example with
`hf auth login --add-to-git-credential`. Do not put tokens in the URL or commit them in
the spec.

## Pass values to a task (`workers.env`)

A task's `task.toml` can read values from the worker under `[environment.env]`, as
`NAME = "${NAME}"`: Harbor fills them from the worker process's environment. `workers.env`
in the spec (or a role's `workers.env`) sets those values on every worker of the type:

```yaml
workers:
  env:
    PYBOT_REPO: '${PYBOT_REPO}'  # filled from the launching shell or run.env when the spec loads
```

`workers.env` is stored in the spec and reaches the worker job as plain environment, so names
Harbor treats as sensitive are refused: those containing `KEY`, `TOKEN` (but not `TOKENS`),
`SECRET`, `PASSWORD`, `CREDENTIAL` or `AUTH`. An `[environment.env]` secret goes in the worker
host's environment instead: on Slurm add `NAME=value` to `run.env`, which every worker job
sources ([Slurm](slurm.md)). The [pybot spec](../experiments/pybot/team.yaml) is a working
example. `[verifier.env]` works differently: see below.

`[verifier.env]` is resolved once, when the verifier runs, and only through the names the spec
lists in `task.secrets`:

- `${NAME}` or `${NAME:-default}` with `NAME` in `task.secrets` reads the worker's value (its
  secrets file on Slurm, its environment elsewhere), and Legion handles that value as a secret.
- Any other `${NAME}` is treated as unset, whatever the worker holds: `${NAME:-default}` gives
  its default, as written (a default that looks like `${OTHER}` is not expanded again), and a
  bare `${NAME}` fails as below. So a task never reads the worker's own tokens (`LEGION_TOKEN`,
  `HF_TOKEN`, a sandbox key) or the inference key unless the spec lists them.
- List only secrets (keys, tokens). Legion treats every listed value as a secret and replaces
  it with `[redacted]` in all of the Trial's output, so a listed `JUDGE_MODEL` would hide the
  model name in `judgment.json`, and a value shorter than 8 characters (`gpt`, `1`) is refused
  before `tests/test.sh` runs (`harness_error`). Set a verifier setting such as `JUDGE_MODEL`
  through the task's own `${JUDGE_MODEL:-default}`, or publish a dataset revision with a new
  default and pin it.

Name a verifier-only secret, such as a judge's `JUDGE_API_KEY`, in `task.secrets`:

```yaml
task:
  repo: https://huggingface.co/datasets/your-org/your-tasks
  revision: <published-commit-sha>
  selector: my-task
  secrets: [JUDGE_API_KEY]  # read by the task's [verifier.env]
```

- Legion passes each name to the workers as it passes the inference key: from the launching
  shell (`compute: local`), `run.env` (`compute: slurm`: `legion init --secrets` copies it
  there) or the controller's secrets (`compute: hf-jobs`).
- On Slurm the worker keeps it out of its environment, like its other secrets. Legion's verifier
  resolves `${JUDGE_API_KEY}` for the verifier's command only, so the agent phase and the
  worker's other Trials never see it.
- The value goes on the container engine's command line by name only, and Legion replaces it
  with `[redacted]` in the Trial's files (`verifier/`, `trial.log`, `exception.txt`,
  `result.json`) and in the errors it reports, in every escaped form, through the same scrubber
  as the worker's kept Trials (`legion.redact`). A file too large to scrub is deleted.
- A verifier that should use a secret the spec already names, such as the inference key
  (`${HF_INFERENCE_TOKEN}`), needs it listed too.
- `task.secrets` refuses Legion's own names (`LEGION_*`), and `HF_TOKEN` (and `E2B_API_KEY` with
  `backend: e2b`) where it is the workers' own token: with `compute: slurm` or `hf-jobs`, or a
  sandbox backend.
- A `${NAME}` without a default that resolves to nothing (not listed, or listed but not held
  by the worker) raises `ValueError` before `tests/test.sh` runs (`harness_error`).
  `${NAME:-}` resolves to empty.

## Choose a compatible environment

- `environment.backend: podman` (the default) runs task containers in rootless podman on the
  worker's machine; it is the one engine on Slurm and the HF cluster. `docker` does the same for
  `compute: local` on a machine that already runs dockerd ([Local runs](local.md#local-runs)).
- `environment.backend: hf-sandbox` needs a prebuilt public `docker_image` in the
  task configuration. Local mounts and multi-container Compose tasks are not
  supported. Use a Space or existing HTTP board rather than a local socket board.
- `environment.backend: e2b` runs each Trial in an [E2B](https://e2b.dev/) sandbox.
  Export `E2B_API_KEY` where the workers run. As on hf-sandbox, there are no mounts
  or local networks: use a Space or existing HTTP board.
- HF Jobs workers use HF Sandboxes or E2B. Slurm workers use Podman or HF Sandboxes.
  `compute` chooses where workers run; `environment.backend` chooses where their
  task environments run.
- Roles can use different backends: set `environment` in every role instead of at
  the top level ([backends per role](harnesses.md#backends-per-role)).

Start with one agent and the smallest useful task before scaling up. Check task
startup, a model turn, tool access, and the task's verifier output. Legion keeps a
Trial alive across prompts; task completion and grading follow the task and Trial
lifecycle, while a spec's loop controls when agents receive more prompts.

See [local usage](local.md) for launching and inspecting a run, and
[escape-room](../experiments/escape-room/) for an existing task integration.

## s3-aggregation

The [s3-aggregation dataset](https://huggingface.co/datasets/HuggingFaceSwarms/s3-aggregation)
adapts the information-aggregation task of [s³](https://arxiv.org/abs/2611.08615): each of N
agents holds a private number, and the team must list them all in ascending order. A team has
one task per slot, `agg-pPP-nNN-sKK`, whose instruction states that slot's number, and the
[example](../experiments/s3-aggregation/team.yaml) gives each agent its own: its selector
lists the team's N slots, `<team>-s01` to `<team>-sNN` (see above). It runs one team on HF
Sandboxes, with the board on a public Space chosen for that run. `HF_TOKEN` needs dataset read
access, Jobs permission, and create/write access to the board's Space and storage bucket.
`HF_INFERENCE_TOKEN` is the agents' inference key. `TEAM` picks another team of four (e.g.
`TEAM=agg-p07-n04`); for another size, set both `--agents.count` and `--workers.agents_per_worker` and list that many slots with `--task.selector`. The dataset README
documents the task and its Harbor verifier. See [Slurm](slurm.md) for cluster runs.

The example omits `namespace`: sandboxes use `HF_TOKEN`'s personal account and router calls
use the inference key's default billing account with no bill-to header. `BOARD_SPACE` is
required: choose a fresh bare name for each independent run; it resolves under `HF_TOKEN`'s
account. Dataset read access to `HuggingFaceSwarms/s3-aggregation` is separate from personal
Jobs, Space and bucket permissions. See [billing and storage](billing.md).
The default local workers do not need a run bucket. For HF Jobs or Slurm workers, set
`bucket_id: legion-runs`: launch qualifies it as `<your-username>/legion-runs` and creates
the bucket private if missing. A qualified ID selects storage explicitly. Use
`[namespace/]name`, without a bucket URL or path prefix.

```sh
export BOARD_SPACE="s3-aggregation-$(uv run python -c 'import uuid; print(uuid.uuid4().hex[:12])')"
uv run legion launch experiments/s3-aggregation/team.yaml
```

Retain that value when resuming the same run. After all its workers have stopped, you may
delete a board newly created for this run; leave pre-existing and shared boards in place.

## s3-maze

The [s3-maze dataset](https://huggingface.co/datasets/HuggingFaceSwarms/s3-maze) adapts
the parallel-exploration task of [s³](https://arxiv.org/abs/2611.08615): each of N agents
searches its own copy of one tree of rooms for the exit with `maze look` and `maze move ROOM`,
on a budget of 210 moves that one agent rarely finds it in, and the board lets the team split
the search. Each agent's Trial is a compose stack, its container and a `maze` service that alone
holds the tree, so it runs on podman, not HF Sandboxes. The
[example](../experiments/s3-maze/team.yaml) runs one team on the HF cluster: one Slurm worker
on hopper-cpu in rootless podman, with a local
board, and `stop_on_success` with the service's `success_check`, so the first agent out ends
the run. Use `--task.selector` to choose a tree (default `maze-t01`); set `N` to change both
the team size and agents per worker together (default 4), for example `export N=8`. The example includes a protocol hint in its team text (`team.md`, the spec's
`team_file`), so each agent reads the board and claims a door before it goes through one; remove
`team_file` for the neutral condition of the earlier sweep. Harbor fetches the task revision
from the spec. The workers pull Docker Hub images through `mirror.gcr.io` with
`scripts/slurm/registries.conf`. Set `HF_TOKEN` with bucket create/write access in your
personal account and a separate `HF_INFERENCE_TOKEN` with personal Inference Providers
permission for the agents.

The example omits `namespace`, so router calls use the inference key's default personal
billing account with no org bill-to header. Set `BUCKET_ID` to a bare name such as
`legion-runs` (resolved under `HF_TOKEN`'s account) or a qualified `<your-username>/<name>`.
Launch creates a missing bucket private and retains an existing bucket's visibility.
See [billing and storage](billing.md) for personal permissions and optional org billing.

```sh
printf 'SLURM_PARTITION=hopper-cpu\nSLURM_MAX_MEM_PER_CPU_MB=2000\nVENV=%s\n' "$PWD/.venv" > cluster.env
# secrets.env (mode 600): HF_TOKEN, HF_INFERENCE_TOKEN, BUCKET_ID
mkdir -p runs
rm -rf runs/s3-maze-source
cp -R experiments/s3-maze runs/s3-maze-source
mv runs/s3-maze-source/team.yaml runs/s3-maze-source/spec.yaml
uv run legion init $PWD/runs/maze-t01-n04 --from runs/s3-maze-source --profile cluster.env --secrets secrets.env --name maze-t01-n04
export LEGION_RUN_DIR=$PWD/runs/maze-t01-n04
uv run legion launch $LEGION_RUN_DIR/experiment
uv run legion status maze-t01-n04            # STOPPED ON SUCCESS once an agent is out
uv run legion stop maze-t01-n04 --release    # ends the controller, or a run nobody won
```

The worker copies each agent's Harbor verifier result and move log, along with the board
export, to `<run dir>/results/`. The dataset README covers the move budget, grader and
standalone Harbor checks.
