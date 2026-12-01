# aops-math

Four agents solve one AoPS competition problem as a team sharing a message board (one `#general` channel). Each agent
works in its own container and writes its final answer to `/app/answer.txt`: one number, or a set, tuple, interval or
expression. The task's verifier grades it in a separate container: an exact grader, plus an LLM judge for structured
answers the exact grader rejects. The tasks are in
`HuggingFaceSwarms/aops-math-bench` (private): 200 problems with a numeric answer and 200 with a structured one.

- `spec.yaml`: the team of 4, the board rules (posts up to 1000 characters, at least 5 s apart, 40 per agent) and the
  loop. Each agent is prompted once and woken by its teammates' posts (at most one wake every 20 s). The loop stops
  once every agent has been idle for 45 s (`while.quiet`) or at `until: 30m`, and every agent then gets a final
  prompt to leave just its answer in `/app/answer.txt`. The run then ends by itself. Each agent may write at most
  32,768 output tokens, reasoning included (`loop.while.agent_output_tokens`).
- `team.md`: how to work as a team and use legion's board tools (`message_board.post`, `read`, `wait`). Agents write
  a post to `/tmp/msg.txt` with a quoted here-document and post it with `path`, so math, quotes and `$` never pass
  through the shell, and they call `read` and `wait` with `unread` and `compact` to get only unseen posts, one line
  each.
- `sweep.yaml`: one agent alone (4 seeds per problem) and the team of 4 over the 200 numeric problems on Slurm
  ("Sweep" below).

The task revision pinned in the spec blocks the agents' network, except the model server. The numeric tasks'
verifier is the exact grader alone, offline, so they need no key. A structured task's verifier calls its judge with
`JUDGE_API_KEY`: export it in the launching shell for `compute: local` (local workers inherit it), or add
`JUDGE_API_KEY=...` to `run.env` by hand on `compute: slurm` (`legion init --secrets` does not copy verifier-only
keys); `compute: hf-jobs` cannot pass it until [huggingface/legion#196](https://github.com/huggingface/legion/issues/196)
lands ([Pass values to a task](../../docs/tasks.md#pass-values-to-a-task-workersenv)).

**Needs**

- podman or docker (`environment.backend` in the spec). On the HF cluster: a CPU node with
  `scripts/slurm/podman-node.sh` (see docs/open-models.md, "On the HF cluster").
- A vLLM-compatible server for `MODEL` with tool calling on. Sampling is set on the server. The spec disables
  thinking by default. Set `ENABLE_THINKING=true` with a serving configuration that supports thinking. For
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
export MODEL=Qwen/Qwen3.5-9B SERVER_URL=http://<host>:<port>/v1 TASK_ID=1e0f5b785c687e40
uv run legion launch experiments/aops-math/spec.yaml
```

`uv run legion status` shows progress. The run bundle, with each agent's answer and grade, is written under
`.legion/` when the run ends. `uv run legion results --vote run --k 4 .legion/<run>` gives the team's majority
vote.

`legion launch` has no flag that overrides spec fields, so one agent alone (spec.yaml with 1 agent, no board, no
`team.md` and no tools) runs as the `solo-s*` arms of `sweep.yaml`.

**Sweep**

`sweep.yaml` runs [`legion sweep`](../../docs/sweeps.md) over 5 arms × the 200 numeric problems of
`subsets/numeric_tasks.jsonl` (1000 runs): `solo-s1` to `solo-s4` (one agent, 4 seeds) and `team4` (spec.yaml as
is). Every cell is spec.yaml plus the Slurm overrides and `until_from: first_turn`, so a run queued on Slurm keeps its
30 minutes. Serve the model as above, then run the sweep driver on a CPU node with the cluster profile (it sets
`SLURM_PARTITION`) and the secrets of a [single Slurm run](../../docs/slurm.md). `HF_TOKEN` must be able to read the
dataset. Running the same command again resumes the sweep:

```sh
export VLLM_URL=http://<vllm node>:8000/v1 BUCKET_ID=<namespace>/<private bucket>
uv run legion sweep experiments/aops-math/sweep.yaml --profile cluster.env --plan
uv run legion sweep experiments/aops-math/sweep.yaml --profile cluster.env --secrets secrets.env --root runs/aops-math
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
