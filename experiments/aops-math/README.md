# aops-math

Four agents solve one AoPS competition problem as a team sharing a message board (one `#general` channel). Each agent
works in its own container and writes its final answer to `/app/answer.txt`: one number, or a set, tuple, interval or
expression. A hidden grader in the container checks it exactly. The tasks are in
`HuggingFaceSwarms/aops-math-bench` (private): 200 problems with a numeric answer and 200 with a structured one.

The folder has the spec and the prompt; the board tools are legion's own:

- `spec.yaml`: the team, the board rules (posts up to 2000 characters, at least 5 s apart, 40 per agent) and the loop.
  Each agent is prompted once and woken by its teammates' posts. At `until: 30m` the loop stops, and every agent gets
  a final prompt to leave just its answer in `/app/answer.txt`. The run then ends by itself.
- `team.md`: how to work as a team and use legion's board tools (`message_board.post`, `read`, `wait`). Agents
  write a post to a file and post it with `path`, so math, quotes and `$` never pass through the shell; `read` and
  `wait` with `unread` and `compact` return only unseen posts, one line each.
- `sweep.yaml`: team size 1 to 8 over 12 problems on the HF cluster ("Team-size sweep" below).

Each agent may write at most 32,768 output tokens, reasoning included (`loop.while.agent_output_tokens`). The task
revision pinned in the spec blocks the agents' network, except the model server.

**Needs**

- podman or docker (`environment.backend` in the spec). On the HF cluster: a CPU node with
  `scripts/slurm/podman-node.sh` (see docs/open-models.md, "On the HF cluster").
- An OpenAI-compatible server for `MODEL` with tool calling on; sampling is set in the server deployment. The dataset
  card has the vLLM command we used (Qwen3.5: presence penalty 0, higher values break tool calls).
- `HF_TOKEN` with read access to the dataset. Git must be able to clone it, e.g. `hf auth login --add-to-git-credential`.

**Cost**: nothing beyond your own model server. One task takes about 30 min (the loop's `until`).

**Launch**

From the repository root:

```sh
export MODEL=<served model> SERVER_URL=http://<host>:<port>/v1 TASK_ID=1e0f5b785c687e40
uv run legion launch experiments/aops-math/spec.yaml
```

`uv run legion status` shows progress. The run bundle, with each agent's answer and grade, is written under
`.legion/` when the run ends. To score the team (majority vote over the agents' answers, plus an optional LLM judge
for structured answers the exact grader rejects), pass the agents' Harbor trials (or a folder above them) to the
dataset's `grading/score.py`. Its command line is in the card's
[Grading](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench#grading) section.

**Team-size sweep**

`sweep.yaml` runs [`legion sweep`](../../docs/sweeps.md) on the HF cluster over team size N ∈ {1, 2, 4, 8} and 12
numeric problems (48 runs) with Qwen3.5-9B. Every agent gets the same 32,768 output tokens and 25 minutes from the
team's first turn. A team stops early once its board has been quiet for 90 s. N = 1 is one agent with no board,
like the card's independent agents, and is re-prompted until its budget or time runs out. Serve the model as in the
card, on a GPU node:

```sh
sbatch -p "$GPU_PARTITION" --time=8:00:00 scripts/slurm/serve-vllm.sbatch Qwen/Qwen3.5-9B --language-model-only \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --override-generation-config '{"temperature": 1.0, "top_p": 1.0, "top_k": 40, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}'
```

Then run the sweep driver on a CPU node, with the cluster profile and secrets of a
[single Slurm run](../../docs/slurm.md) (`HF_TOKEN` must read the dataset). Running the same command again resumes it:

```sh
export VLLM_URL=http://<vllm node>:8000/v1 BUCKET_ID=<namespace>/<private bucket> SLURM_PARTITION=hopper-cpu
uv run legion sweep experiments/aops-math/sweep.yaml --profile cluster.env --plan
uv run legion sweep experiments/aops-math/sweep.yaml --profile cluster.env --secrets secrets.env --root runs/aops-sweep
```

To score it, download the dataset's grader at the sweep's revision. Then run it on each completed cell's Trials
(`artifacts` in `rows.jsonl`). The last line is the cell's majority vote as JSON. These are integer answers, so the
exact grader is the official score and no judge is needed:

```sh
hf download HuggingFaceSwarms/aops-math-bench --repo-type dataset --include 'grading/*' --local-dir aops-math-bench \
  --revision 46ab5e618aff64fd5e148297a785e1a3bb1bfc84
jq -r 'select(.status == "completed") | [.axes.team, .axes.problem, .artifacts] | @tsv' runs/aops-sweep/rows.jsonl |
  while IFS=$'\t' read -r team problem trials; do
    printf '%s\t%s\t' "$team" "$problem"
    python aops-math-bench/grading/score.py "runs/aops-sweep/$trials" | tail -n 1
  done
```
