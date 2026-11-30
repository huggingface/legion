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
- `parity-solo.yaml`, `parity-team-4.yaml`, `parity-team.md`, `parity-sweep.yaml`: the dataset card's runs as closely
  as legion allows ("Parity with the card" below).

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
numeric problems (48 runs) with Qwen3.5-9B. Every cell runs the same loop: one prompt, wake-ups on board posts, a stop
once every agent has been idle for 90 s or 25 minutes after the team's first turn, then the final prompt. Every agent
may write 32,768 output tokens. N = 1 is one agent with no board and no `team.md`, like the card's independent agents:
nothing wakes it, so it gets its first round and the final one. Serve the model as in the card, on a GPU node:

```sh
GPU_PARTITION=hopper-b300   # any GPU partition
sbatch -p "$GPU_PARTITION" --time=8:00:00 scripts/slurm/serve-vllm.sbatch Qwen/Qwen3.5-9B --language-model-only \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --override-generation-config '{"temperature": 1.0, "top_p": 1.0, "top_k": 40, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}'
```

Then run the sweep driver on a CPU node, with the cluster profile (it sets `SLURM_PARTITION`) and secrets of a
[single Slurm run](../../docs/slurm.md). `HF_TOKEN` must be able to read the dataset. Running the same command again
resumes the sweep:

```sh
export VLLM_URL=http://<vllm node>:8000/v1 BUCKET_ID=<namespace>/<private bucket>
uv run legion sweep experiments/aops-math/sweep.yaml --profile cluster.env --plan
uv run legion sweep experiments/aops-math/sweep.yaml --profile cluster.env --secrets secrets.env --root runs/aops-sweep
```

To use the HF router instead of vLLM, skip the `sbatch` step, export `VLLM_URL=https://router.huggingface.co/v1`,
and put these two lines in the `--secrets` file:

```sh
INFERENCE_KEY_ENV=HF_INFERENCE_TOKEN
HF_INFERENCE_TOKEN=<an inference-only token>
```

Both must be in the secrets file, not just exported. The sweep copies only non-secret exports into each run's
`run.env`, and `INFERENCE_KEY_ENV` looks like a secret name. Never use `HF_TOKEN` as the key: it would reach every
agent's container. The router reports no context window, so the sweep falls back to `CONTEXT_WINDOW` (default
262144). The vLLM flags above (thinking off, sampling) don't apply there: the router's provider serves with its own
defaults.

To score it, download the dataset's grader at the sweep's revision and give it each agent's latest Trial, read with
[`legion results`](../../docs/results.md). That is one vote per agent. The output has one line per completed cell: its
majority vote as JSON, or `not scored` when the run had an infrastructure outcome. These are integer answers, so the
exact grader is the official score and no judge is needed:

```sh
hf download HuggingFaceSwarms/aops-math-bench --repo-type dataset --include 'grading/*' --local-dir aops-math-bench \
  --revision 46ab5e618aff64fd5e148297a785e1a3bb1bfc84
root=runs/aops-sweep
jq -r 'select(.status == "completed") | [.axes.team, .axes.problem, .selected_attempt] | @tsv' "$root/rows.jsonl" |
  while IFS=$'\t' read -r team problem run; do
    out=$(uv run legion results "$root/$run" < /dev/null |
      jq -r 'select(.outcome == "completed") | .root as $r | .agents[] | "\($r)/\(.trials[-1].result_path)"' |
      xargs -d '\n' -r uv run python aops-math-bench/grading/score.py | tail -n 1)
    printf '%s\t%s\t%s\n' "$team" "$problem" "${out:-not scored}"
  done
```

**Parity with the card**

The dataset card's [Results](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench#results) (Qwen3.5-9B,
numeric, thinking off: one agent 51.9, 4 independent agents maj@4 57.8, team of 4 71.0) came from Flock `9a82a24` with
the specs in the card's
[`setups/flock_9a82a24/`](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench/tree/3f6f3d5f1f03ea2fc92b303c91036085a957aadb/setups/flock_9a82a24).
These files rerun its two arms on today's legion:

- `parity-solo.yaml`: one agent, no board and no tools (the card's `solo.yaml`). Run it 4 times per problem: the mean
  reward is the "one agent" row and the majority vote of the 4 runs is the "4 independent agents" row.
- `parity-team-4.yaml` with `parity-team.md`: 4 agents on one `#general` board (the card's `team_4.yaml` and
  `team.md`): the majority vote of its 4 agents is the "team of 4" row.
- `parity-sweep.yaml`: both arms over the 200 numeric tasks, 4 solo seeds (`solo-s1` to `solo-s4`) and one team per
  task, 1000 runs. Each arm is the matching spec plus the Slurm overrides and `until_from: first_turn` (the card
  counted its 30 minutes from the loop's start, so its container startup ate a little of them).

What they keep from the card: the model and its serving (the vLLM command above: thinking off, temperature 1.0, top_p
1.0, top_k 40, presence penalty 0), the loop and final prompts, `until: 30m`, a cap of 32,768 output tokens per agent,
`turn_timeout: 6m`, `agent_max_turns: 60`, `run_timeout_seconds: 2400`, the board rules of the card's runs
(`max_len: 1000`, 5 s between posts, 40 posts per agent, wake on mention, thread and channel posts, wake gap 20 s), and
the end of the card's pacer (`--rounds 1`, quiet 45 s): no re-prompts, and the loop stops with the final round once
every agent has been idle for 45 s (`while.quiet: 45s`). `parity-team.md` is the card's `team.md` with the tool lines
rewritten for legion's built-in board tools, and it tells the agents to read and wait with `unread` and `compact`, as
the card's board tool always did.

What differs, and can move scores:

- The tasks are pinned at `46ab5e6`, which blocks the agents' network except the model server and adds a line to
  each `instruction.md` ("Do not look anything up online ..."). The card's agents had open internet, so they could
  `pip install` sympy or numpy; these can't.
- Sampling must come from the server. Flock `9a82a24` also sent it in every request (`inference.extra_body`), which
  legion doesn't have, so a server started without the `--override-generation-config` above samples differently.
  Thinking off came from the server in both (`--default-chat-template-kwargs`); the specs set no `reasoning_effort`.
- The board tools are legion's built-in ones. `post` takes `text` or `path` and has no `/tmp/msg.txt` default, does
  not retry a `min_post_gap` refusal, and returns the full message; `wait` waits at most 25 s (the card's tool: 30 s
  by default, up to 60) and returns the agent's own new posts; called with `{}`, `read` and `wait` return the whole
  board as JSON.
- The pacer could stop the loop while a wake was still held back by the 20 s gap; `while.quiet` waits for that wake,
  so a team can get a few more late turns.
- A solo agent's instructions no longer have the line "This run's ID is ... Shared resources such as the message
  board may hold messages from earlier runs." (legion now adds it only to runs with `resources:`).
- The card's maj@4 for independents averages every 4-subset of 8 solo runs per problem; 4 seeds give one subset, so
  expect the same mean with more noise. The card's numeric results use 198 of the 200 tasks.

Run it like `sweep.yaml` (same vLLM server, profile and secrets; `--root runs/aops-parity`). To score it, take
each agent's latest Trial with `legion results` and pass one arm's Trials of one problem to the dataset's
`grading/score.py` (downloaded as in "Team-size sweep"): the solo arm's 4 seeds vote together. Each output line is the
vote as JSON; the per-agent rewards are in each Trial's verifier result.

```sh
root=runs/aops-parity
jq -r 'select(.status == "completed") | [.axes.arm, .axes.problem, .selected_attempt] | @tsv' "$root/rows.jsonl" |
  while IFS=$'\t' read -r arm problem run; do
    uv run legion results "$root/$run" < /dev/null | jq -r --arg arm "${arm%%-s*}" --arg problem "$problem" \
      'select(.outcome == "completed") | .root as $r | .agents[] | [$arm, $problem, "\($r)/\(.trials[-1].result_path)"] | @tsv'
  done > trials.tsv
cut -f1,2 trials.tsv | sort -u | while IFS=$'\t' read -r arm problem; do
  out=$(awk -F '\t' -v a="$arm" -v p="$problem" '$1 == a && $2 == p { print $3 }' trials.tsv |
    xargs -d '\n' -r uv run python aops-math-bench/grading/score.py | tail -n 1)
  printf '%s\t%s\t%s\n' "$arm" "$problem" "$out"
done
```
