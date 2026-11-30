# aops-math

Four agents solve one AoPS competition problem as a team sharing a message board (one `#general` channel). Each agent
works in its own container and writes its final answer to `/app/answer.txt`: one number, or a set, tuple, interval or
expression. A hidden grader in the container checks it exactly. The tasks are in
`HuggingFaceSwarms/aops-math-bench` (private): 200 problems with a numeric answer and 200 with a structured one.

The setup follows the dataset card's runs as closely as legion allows ("Parity with the card" below):

- `spec.yaml`: the team of 4, the board rules (posts up to 1000 characters, at least 5 s apart, 40 per agent) and the
  loop. Each agent is prompted once and woken by its teammates' posts. The loop stops once every agent has been idle
  for 45 s (`while.quiet`) or at `until: 30m`, and every agent then gets a final prompt to leave just its answer in
  `/app/answer.txt`. The run then ends by itself. Each agent may write at most 32,768 output tokens, reasoning
  included (`loop.while.agent_output_tokens`).
- `team.md`: how to work as a team and use legion's board tools (`message_board.post`, `read`, `wait`). Agents write
  a post to `/tmp/msg.txt` and post it with `path`, so math, quotes and `$` never pass through the shell, and they
  call `read` and `wait` with `unread` and `compact` to get only unseen posts, one line each.
- `sweep.yaml`: the card's two arms over the 200 numeric problems on Slurm: one agent alone, 4 seeds per problem, and
  the team of 4 ("Sweep" below).

The task revision pinned in the spec blocks the agents' network, except the model server.

**Needs**

- podman or docker (`environment.backend` in the spec). On the HF cluster: a CPU node with
  `scripts/slurm/podman-node.sh` (see docs/open-models.md, "On the HF cluster").
- An OpenAI-compatible server for `MODEL` with tool calling on. Sampling and thinking are set on the server, as the
  card did. For Qwen3.5-9B, on a GPU node, with the card's flags (`VLLM_PARSER_ARGS` drops the script's default
  `--reasoning-parser qwen3`, which the card did not pass; keep presence penalty at 0: higher values break tool
  calls):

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

`legion launch` has no flag that overrides spec fields, so the one-agent arm (spec.yaml with 1 agent, no board, no
`team.md` and no tools) exists only as the `solo-s*` arms of `sweep.yaml`.

**Sweep**

`sweep.yaml` runs [`legion sweep`](../../docs/sweeps.md) over 5 arms × the 200 numeric problems (1000 runs):
`solo-s1` to `solo-s4` (one agent, 4 seeds) and `team4` (spec.yaml as is). Every cell is spec.yaml plus the Slurm
overrides and `until_from: first_turn`, so a run queued on Slurm keeps its 30 minutes. Serve the model as above, then
run the sweep driver on a CPU node with the cluster profile (it sets `SLURM_PARTITION`) and the secrets of a
[single Slurm run](../../docs/slurm.md). `HF_TOKEN` must be able to read the dataset. Running the same command again
resumes the sweep:

```sh
export VLLM_URL=http://<vllm node>:8000/v1 BUCKET_ID=<namespace>/<private bucket>
uv run legion sweep experiments/aops-math/sweep.yaml --profile cluster.env --plan
uv run legion sweep experiments/aops-math/sweep.yaml --profile cluster.env --secrets secrets.env --root runs/aops-math
```

Score it with `legion results --vote` from each agent's latest Trial. This needs
[huggingface/legion#197](https://github.com/huggingface/legion/pull/197) to land with its `--k` flag (both open).
`--vote task --k 4` pools the 4 solo seeds of each problem: its `accuracy` is the card's "one agent" row and its
`maj_at_k` the "4 independent agents (maj@4)" row. `--vote run --k 4` scores each team: its `maj_at_k` is the "team
of 4" row. With `--k 4`, a vote with fewer or more than 4 voters (a failed seed, a lost agent) is unscored rather
than scored as maj@3: it counts in the summary's `unscored`, and the vote's `reason` says why. The summary's `k` is
then 4 and `k_counts` counts the scored votes per k (`{"4": <scored>}`). Without `--k`, `k_counts` shows a mix such
as `{"4": 190, "3": 2}` and `k` is `null`. These are integer and exact answers, so the exact grader is the official
score.

```sh
root=runs/aops-math
attempts() { jq -r --arg arm "$1" 'select(.status == "completed" and (.axes.arm | startswith($arm)))
  | .selected_attempt' "$root/rows.jsonl" | sed "s|^|$root/|"; }
uv run legion results --vote task --k 4 $(attempts solo-)
uv run legion results --vote run --k 4 $(attempts team4)
```

**Parity with the card**

The card's [Results](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench#results) (Qwen3.5-9B,
numeric, thinking off: one agent 51.9, 4 independent agents maj@4 57.8, team of 4 71.0) came from Flock `9a82a24`
with the specs in
[`setups/flock_9a82a24/`](https://huggingface.co/datasets/HuggingFaceSwarms/aops-math-bench/tree/3f6f3d5f1f03ea2fc92b303c91036085a957aadb/setups/flock_9a82a24)
and a `pacer.py` run with `--rounds 1` (no re-prompts) and its default 45 s quiet stop.

These settings are the same as the card's:
- the model and its serving (the vLLM command above);
- the loop and final prompts, `until: 30m`, and wakes (mention, thread and channel posts, at least 20 s apart, no cap);
- `turn_timeout: 6m`, `agent_max_turns: 60` and `run_timeout_seconds: 2400`;
- the board rules of the card's runs (`max_len: 1000`, 5 s between posts, 40 posts per agent; the card's `setups/`
  moved to 2000 after them);
- the 32,768-token cap. The card set it as `agent_usd` at a fake $1 per 1M output tokens, which counts the same
  tokens;
- the pacer's end of run, as `while.quiet: 45s` plus the final round.

`team.md` is the card's, with the tool lines rewritten for legion's board tools.

What differs, and can move scores:

- The tasks are pinned at `46ab5e6`, which blocks the agents' network except the model server and adds a line to
  each `instruction.md` ("Do not look anything up online ..."). The card's agents had open internet, so they could
  `pip install` sympy or numpy; these can't.
- Sampling must come from the server. Flock `9a82a24` also sent it in every request (`inference.extra_body`), which
  legion doesn't have, so a server started without `--override-generation-config` samples differently. Thinking off
  came from the server in both.
- The board tools are legion's built-in ones, not the card's `tools/board.py`:
  - `post` needs exactly one of `text` or `path` and refuses any other key: no `/tmp/msg.txt` default and no
    `file`/`content`/`message`/`body` aliases. A path given as `text` is posted as that text. It doesn't refuse posts
    under 15 characters or placeholders like "test", and it doesn't retry a `min_post_gap` refusal. It returns the
    full message, not `#N`. Its example in the agents' Tools section is `{"text": "..."}`.
  - `read` and `wait` called with `{}`: `read` returns up to 50 messages from the start as JSON, and `wait` returns
    recent activity at once without waiting. `team.md` asks for `unread` and `compact`, which give the card's
    compact unseen-only lines (pages of 50 rather than 100), but the examples agents see show `{}`.
  - `wait` with `unread` waits at most 25 s (the card's tool: 30 s by default, up to 60). It returns as soon as
    anything new arrives, the agent's own posts included, where the card's tool waited again when only its own
    posts had arrived.
- The pacer counted a stuck agent (its turn cut at `turn_timeout`) and a dead one as idle, so it could stop the loop
  45 s after a turn timed out. `while.quiet` waits until every agent is idle: a stuck agent first gets legion's
  resume prompt (60 s after it got stuck) and another turn, and a dead agent keeps the loop going until `until`.
  Wakes in their 2 s debounce and board notices not yet sent also hold `while.quiet` off.
- A solo agent's instructions no longer have the line "This run's ID is ... Shared resources such as the message
  board may hold messages from earlier runs." (legion now adds it only to runs with `resources:`).
- The card counted its 30 minutes from the loop's start, so its container startup ate a little of them.
- The card's maj@4 for independents averages every 4-subset of 8 solo runs per problem. 4 seeds give one subset:
  expect the same mean with more noise.
- The card's numeric results use 198 tasks: the numeric set as it was then, minus 2 tasks it did not score
  (`3d63b5af1b39c038`, an estimation problem with a rounded-decimal reference, and `1ccb7cbb374338fe`, whose team-of-8
  runs never completed). The dataset then replaced those 2 with `3bbd14f98b8fcfcf` and `80f14807b799272a`, which the
  card never ran. For the card's 198-task set, leave these 2 out of the votes (marked in `sweep.yaml`).
