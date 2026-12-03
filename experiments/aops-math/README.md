# aops-math

Four agents solve one AoPS competition problem as a team sharing a message board (one `#general` channel). Each agent
works in its own container and writes its final answer to `/app/answer.txt`: one number, or a set, tuple, interval or
expression. The task's verifier grades it in a separate container: an exact grader, plus an LLM judge for structured
answers the exact grader rejects. The tasks are in
`HuggingFaceSwarms/aops-math-bench` (private): 200 problems with a numeric answer and 200 with a structured one.

- `spec.yaml`: the team of 4, the board rules (posts up to 4000 characters, at least 5 s apart, 40 per agent) and the
  loop. Each agent is prompted once and woken by its teammates' posts (at most one wake every 20 s). The loop stops
  once every agent has been idle for 45 s (`while.quiet`) or at `until: 30m`, and every agent then gets a final
  prompt to leave just its answer in `/app/answer.txt`. The run then ends by itself. Each agent may write at most
  32,768 output tokens in the loop and 2,048 in the final round, reasoning included
  (`loop.while.agent_output_tokens` and `loop.final.agent_output_tokens`).
- `team.md`: how to work as a team and use the message-board bash commands (`legion-tool message_board.post`, `read`, `wait`). Agents write
  a post to `/tmp/msg.txt` with a quoted here-document and post it with `path`, so math, quotes and `$` never pass
  through the shell, and they call `read` and `wait` with `unread` and `compact` to get only unseen posts, one line
  each.
- `sweep.yaml`: one agent alone (4 seeds per problem) and the team of 4 over the 200 numeric problems on Slurm
  ("Sweep" below).

The task revision pinned in the spec blocks the agents' network, except the model server. The numeric tasks'
verifier is the exact grader alone, offline, so they need no key. A structured task's verifier calls its judge with
`JUDGE_API_KEY`: to run those, add `secrets: [JUDGE_API_KEY]` under `task:` in the spec and set the key on the workers
([docs/tasks.md](../../docs/tasks.md#pass-values-to-a-task-workersenv)).

**Needs**

- podman or docker (`environment.backend` in the spec). On the HF cluster: a CPU node with
  `scripts/slurm/podman-node.sh` (see docs/open-models.md, "On the HF cluster").
- A vLLM-compatible server for the configured model with tool calling on. Sampling is set on the server. The spec disables
  thinking by default. Pass `--inference.reasoning_effort on` with a serving configuration that supports thinking. For
  Qwen3.5-9B, thinking off, on a GPU node (`VLLM_PARSER_ARGS` keeps the tool-call flags and leaves out the script's
  default `--reasoning-parser`; keep presence penalty at 0: higher values break tool calls):

  ```sh
  GPU_PARTITION=hopper-b300   # any GPU partition
  VLLM_PARSER_ARGS="--enable-auto-tool-choice --tool-call-parser qwen3_coder" \
    sbatch -p "$GPU_PARTITION" --time=8:00:00 scripts/slurm/serve-vllm.sbatch Qwen/Qwen3.5-9B --language-model-only \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --override-generation-config '{"temperature": 1.0, "top_p": 1.0, "top_k": 40, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}'
  ```

- `HF_TOKEN` with read access to the dataset. Git must be able to clone it, e.g. `hf auth login --add-to-git-credential`.

**Cost**: nothing beyond your own model server. One task takes at most about 30 min (the loop's `until`).

**Launch**

One team on one problem, from the repository root:

```sh
uv run legion launch experiments/aops-math/spec.yaml \
  --model Qwen/Qwen3.5-9B --inference.urls http://host:8000/v1 \
  --task.selector math-1e0f5b785c687e40
```

`uv run legion status` shows progress. The run bundle, with each agent's answer and grade, is written under
`.legion/` when the run ends. `uv run legion results --vote run --k 4 .legion/<run>` gives the team's majority
vote.

One agent alone (spec.yaml with 1 agent, no board, no `team.md` and no tools) runs as the
`solo-s*` arms of `sweep.yaml`.

**Sweep**

`sweep.yaml` runs [`legion sweep`](../../docs/sweeps.md) over 5 arms × the 200 numeric problems of
`subsets/numeric_tasks.jsonl` (1000 runs): `solo-s1` to `solo-s4` (one agent, 4 seeds) and `team4` (spec.yaml as
is). Every cell is spec.yaml plus the Slurm overrides and `until_from: first_turn`, so a run queued on Slurm keeps its
30 minutes. Serve the model as above, then run the sweep driver on a CPU node with a [YAML cluster profile](../../README.md#cluster-profiles) and the secrets of a [single Slurm run](../../docs/slurm.md). `HF_TOKEN` must be able to read the
dataset. The YAML profile provides spec settings; if your jobs need machine variables such as `VENV`,
use `--profile cluster.env` instead. To resume an existing sweep, keep its original profile and inputs.
Running the same command again resumes the sweep:

```sh
uv run legion sweep experiments/aops-math/sweep.yaml --profile hfc-slurm --plan \
  --compute.partition hopper-cpu --bucket_id namespace/private-bucket \
  --inference.urls http://vllm-host:8000/v1
uv run legion sweep experiments/aops-math/sweep.yaml --profile hfc-slurm --secrets secrets.env \
  --root runs/aops-math --compute.partition hopper-cpu --bucket_id namespace/private-bucket \
  --inference.urls http://vllm-host:8000/v1
```

Score it with `legion results --vote --k 4` ([majority vote](../../docs/results.md#majority-vote)) from each agent's
latest Trial:

- `--vote task --k 4` pools the 4 solo seeds of each problem. Its `accuracy` is one agent's accuracy, and its
  `maj_at_k` is the majority vote of 4 independent agents (maj@4).
- `--vote run --k 4` scores each team: its `maj_at_k` is the team's majority vote.
- With `--k 4`, a vote with fewer or more than 4 voters (a failed seed, a lost agent) is unscored, not scored as
  maj@3. It counts in the summary's `unscored`, and the vote's `reason` says why. The summary's `k` is then 4, and
  `k_counts` counts the scored votes per k. Without `--k`, `k_counts` shows a mix such as `{"4": 190, "3": 2}` and
  `k` is `null`.

The numeric tasks are graded by the exact grader alone, so these scores need no judge.

```sh
root=runs/aops-math
attempts() { jq -r --arg arm "$1" 'select(.status == "completed" and (.axes.arm | startswith($arm)))
  | .selected_attempt' "$root/rows.jsonl" | sed "s|^|$root/|"; }
uv run legion results --vote task --k 4 $(attempts solo-)
uv run legion results --vote run --k 4 $(attempts team4)
```

## Token-matched comparison

`sweep-ladder.yaml` runs `team4` and 16 independent one-shot solo arms on the same 200 numeric
problems (3,400 runs). Set separate model names and endpoints for the team and solo. Each solo has
one agent, no board or tools, a 32,768-token loop cap and a 2,048-token final allowance. Seeds are
independent runs, not fixed RNG seeds. `sweep-solo-forced.yaml` runs `solo-forced`, one agent
re-prompted on each turn to check its work until the output cap or 90-minute deadline. It has a
separate 2,048-token final allowance. All three arms default to thinking off. Token matching depends
on provider-reported usage; deadlines, early failures and unused final allowance can prevent an
exact match. Check realized usage and completion before comparing results.

### Phase 1: smoke test

On GPU nodes, serve the base and swarm checkpoint separately with the same sampling settings. Download
`v01.08/step-285` from its accessible bucket to an absolute path on shared storage visible to GPU
nodes. Set `SWARM_CHECKPOINT` to that directory; the team job mounts it read-only inside Pyxis and
uses the same path as its served model name. The bucket location and credentials depend on the
deployment. Use a path without commas or colons, which delimit Pyxis mounts. Submit from the
repository root (the distinct ports also work if Slurm places both jobs on the same node):

```sh
GPU_PARTITION=hopper-b300
SWARM_CHECKPOINT=/shared/path/to/v01.08/step-285
SWARM_CHECKPOINT="$SWARM_CHECKPOINT" PORT=8000 sbatch -p "$GPU_PARTITION" experiments/aops-math/serve-team.sbatch
PORT=8001 VLLM_PARSER_ARGS="--enable-auto-tool-choice --tool-call-parser qwen3_coder" \
  sbatch -p "$GPU_PARTITION" --time=8:00:00 scripts/slurm/serve-vllm.sbatch Qwen/Qwen3.5-9B \
  --language-model-only --default-chat-template-kwargs '{"enable_thinking": false}' \
  --override-generation-config '{"temperature": 1.0, "top_p": 1.0, "top_k": 40, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}'
```

Wait for each server to be ready and use its allocated node's address. Set the two reachable
endpoints and bucket for your cluster. Create a 10-problem, five-arm smoke configuration outside
the experiment directory and keep it for resuming that sweep. Use a separate output root from the
full run. The profile and secrets are as in the Sweep section above. Team and solo models and endpoints differ,
so these matrix-specific values are passed through the environment rather than one shared CLI override.

```sh
TEAM_MODEL="$SWARM_CHECKPOINT"
SOLO_MODEL=Qwen/Qwen3.5-9B
TEAM_SERVER_URL=http://team-host:8000/v1
SOLO_SERVER_URL=http://solo-host:8001/v1
BUCKET_ID=namespace/private-bucket
mkdir -p runs
uv run python - <<'PYSMOKE'
from pathlib import Path
import yaml
from legion.models import load_spec_yaml
p = Path('experiments/aops-math')
s = load_spec_yaml((p / 'sweep-ladder.yaml').read_text())
s['spec'] = str((p / 'spec.yaml').resolve())
s['matrix']['arm'] = {k: v for k, v in s['matrix']['arm'].items()
                      if k in {'team4', 'solo-s1', 'solo-s2', 'solo-s3', 'solo-s4'}}
s['matrix']['problem'] = dict(list(s['matrix']['problem'].items())[:10])
Path('runs/sweep-smoke.yaml').write_text(yaml.safe_dump(s, sort_keys=False))
PYSMOKE
TEAM_MODEL="$TEAM_MODEL" SOLO_MODEL="$SOLO_MODEL" TEAM_SERVER_URL="$TEAM_SERVER_URL" \
  SOLO_SERVER_URL="$SOLO_SERVER_URL" uv run legion sweep runs/sweep-smoke.yaml --profile hfc-slurm --compute.partition hopper-cpu --bucket_id "$BUCKET_ID" --plan
TEAM_MODEL="$TEAM_MODEL" SOLO_MODEL="$SOLO_MODEL" TEAM_SERVER_URL="$TEAM_SERVER_URL" \
  SOLO_SERVER_URL="$SOLO_SERVER_URL" uv run legion sweep runs/sweep-smoke.yaml --profile hfc-slurm --compute.partition hopper-cpu --bucket_id "$BUCKET_ID" --secrets secrets.env --root runs/aops-smoke
```

### Phase 2: full numeric sweep

Using the same shell variables and servers, plan and launch the full sweep. Re-run the same command to
resume; don't change the inputs of an existing sweep root.

```sh
TEAM_MODEL="$TEAM_MODEL" SOLO_MODEL="$SOLO_MODEL" TEAM_SERVER_URL="$TEAM_SERVER_URL" \
  SOLO_SERVER_URL="$SOLO_SERVER_URL" uv run legion sweep experiments/aops-math/sweep-ladder.yaml --profile hfc-slurm --compute.partition hopper-cpu --bucket_id "$BUCKET_ID" --plan
TEAM_MODEL="$TEAM_MODEL" SOLO_MODEL="$SOLO_MODEL" TEAM_SERVER_URL="$TEAM_SERVER_URL" \
  SOLO_SERVER_URL="$SOLO_SERVER_URL" uv run legion sweep experiments/aops-math/sweep-ladder.yaml --profile hfc-slurm --compute.partition hopper-cpu --bucket_id "$BUCKET_ID" --secrets secrets.env --root runs/aops-ladder
```

### Phase 3: budget-forced solo

Export the full sweep after it completes. The run total repeats on every trial row, so take one
selected completed `team4` run total per problem. The following checks for all 200 known totals and
sets the main-loop cap to the rounded team mean less the maximum 2,048-token final allowance. The
final allowance is a cap, not guaranteed usage; compare realized total output afterwards. For a
per-problem match, copy `sweep-solo-forced.yaml` and add each problem's own `loop.while.agent_output_tokens`
override from its selected team run total (again accounting for the separate final allowance).

```sh
uv run legion export runs/aops-ladder --bucket "hf://buckets/$BUCKET_ID" --out runs/aops-export &&
SOLO_FORCED_OUTPUT_BUDGET=$(uv run python - <<'PY'
import json
from pathlib import Path
values = {}
for line in Path('runs/aops-export/index.jsonl').read_text().splitlines():
    row = json.loads(line)
    axes = row.get('axes') or {}
    if axes.get('arm') == 'team4' and row.get('selected') and row.get('status') == 'completed':
        tokens = (row.get('tokens') or {}).get('output')
        if tokens is not None:
            values[axes['problem']] = tokens
if len(values) != 200:
    raise SystemExit('Expected 200 completed team4 problems with known output totals')
print(max(1, round(sum(values.values()) / len(values)) - 2048))
PY
) &&
echo "Main-loop token budget: $SOLO_FORCED_OUTPUT_BUDGET" &&
uv run legion sweep experiments/aops-math/sweep-solo-forced.yaml --profile hfc-slurm \
  --compute.partition hopper-cpu --bucket_id "$BUCKET_ID" --model "$SOLO_MODEL" \
  --inference.urls "$SOLO_SERVER_URL" --loop.while.agent_output_tokens "$SOLO_FORCED_OUTPUT_BUDGET" --plan &&
uv run legion sweep experiments/aops-math/sweep-solo-forced.yaml --profile hfc-slurm \
  --compute.partition hopper-cpu --bucket_id "$BUCKET_ID" --model "$SOLO_MODEL" \
  --inference.urls "$SOLO_SERVER_URL" --loop.while.agent_output_tokens "$SOLO_FORCED_OUTPUT_BUDGET" \
  --secrets secrets.env --root runs/aops-forced
```

Without the override the main-loop cap is 65,536. `limits.run_timeout_seconds: 6000` leaves time
beyond the 90-minute loop for the final turn. The sweep timeout also allows for Slurm queueing.
