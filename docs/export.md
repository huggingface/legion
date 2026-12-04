# Export runs for viewing

`legion export` writes finished runs as a Harbor jobs folder, which Harbor's own viewer
(`harbor view`) shows: each run's agents with their prompt, full trajectory (messages, thinking,
tool calls and results), verifier output and artifacts. `--push` uploads the folder to a private
dataset, and the [run viewer Space](#the-run-viewer-space) shows such datasets.

```sh
legion export "hf://buckets/my-org/my-run-bucket/sweep-c62e2fdf-*" --out runs-view
harbor view runs-view --jobs                  # http://127.0.0.1:8080
legion export "hf://buckets/my-org/my-run-bucket/sweep-c62e2fdf-*" --out runs-view \
  --push HuggingFaceSwarms/legion-runs-my-sweep
```

A run is one of:

- its bucket folder, `hf://buckets/<ns>/<name>/<swarm>`. A glob in `<swarm>` selects several
  runs (a sweep's attempts are `sweep-<id>-<cell>-rN`), and no `<swarm>` selects every run in the
  bucket. Agents' workdirs are not downloaded;
- a local copy of a run's bucket folder;
- a Slurm run directory or sweep attempt ([run results](results.md)), with `--bucket
  hf://buckets/<ns>/<name>` to add each run's bucket side;
- a sweep root: its `rows.jsonl` names every attempt (inside the root), and each attempt's job is
  named after its cell's axes, `arm` and `problem` first, then the others by name
  (`team4__0449505ca1df8892__sweep-...-r0`; a character other than letters, digits, `.`, `_`
  and `-` becomes `-`). Two runs that make the same job name stop the export.

For large sweeps, runs are fetched and exported concurrently (16 workers by default).
Set `--workers 1` for serial processing, or choose another positive worker count.

`--out` must be a new or empty folder. An attempt the sweep had not settled (`preparing`,
`running`) shows its cancelled Trials as running, not errors; one with no Trials is an empty
job.

Workers keep each Trial in the bucket as Harbor wrote it ([in the bucket](results.md#in-the-bucket)),
so a run reads from its bucket alone. For a Trial kept before that, the export builds Harbor's
`TrialResult` from the kept summary and converts the agent's Pi sessions to the ATIF
`agent/trajectory.json` with Harbor's own Pi converter (the agent's latest Trial). Its verifier
files and the board export are then only in the Slurm run directory: export the run directory with
`--bucket`.

## What it writes

```
<out>/<job>/config.json, result.json         Harbor's JobConfig and JobResult (one job per run)
<out>/<job>/<trial>/result.json, config.json  Harbor's TrialResult and TrialConfig
<out>/<job>/<trial>/agent/trajectory.json     ATIF; agent/pi/sessions/ holds the raw sessions
<out>/<job>/<trial>/verifier/, artifacts/     the verifier's files and the collected artifacts
<out>/<job>/<trial>/artifacts/legion/
  run.json      the run's and the agent's outcome (legion.results), the sweep axes
  prompts.md    the team text, the loop, final and resume prompts (the run's compiled spec)
  events.jsonl  Legion's own log of the agent: loop prompts, turns, tokens
  board.md      the message board as one timeline; board.jsonl, channels.json as exported
<out>/<job>/spec.yaml                        the run's spec: compiled (from the controller's
                                              checkpoint or a local run's run.json), else the
                                              experiment/spec.yaml it ran
<out>/<job>/latency.json                     the run's derived latency (below)
<out>/<job>/latency.jsonl                    every agent's latency summary (below), one after
                                              another, also a spawned agent's without a Trial
<out>/index.jsonl                             one row per Trial: job, run, status (the sweep's),
                                              run_id, run_outcome, reasons, axes, selected, agent,
                                              agent_outcome, trial, task, reward, answer,
                                              exception_type, steps, tokens, agent_tokens, trial_tokens,
                                              latency_s, agent_latency_s
                                              (null without sessions; seconds at the rates);
                                              an empty job's row has trial: null
```

The compiled spec comes from the controller's checkpoint in the bucket
(`controller/<swarm>/state.db`). Only its `swarms` table is read, from a private temporary folder,
because the file also holds the agents' tokens.

## Track evals

`--track` also uploads the exported runs to an eval bucket laid out for comparing models,
benchmarks and modes:

```sh
legion export runs/aops-sweep --out runs-view --track
legion export "hf://buckets/my-org/my-run-bucket/team-*" --out runs-view \
  --track-to hf://buckets/my-org/my-evals
```

The bucket is `--track-to`'s, else the run spec's `track: hf://buckets/NS/NAME[/prefix]` (a
YAML profile can set it), else `hf://buckets/HuggingFaceSwarms/swarm-evals`. It must exist and
be private (checked before and after the upload). Each run goes to one leaf:

```
<model org>/<model name>/main/<benchmark>/<mode>/<timestamp>/
  <job>/...        the exported job, as above
  index.jsonl      the leaf's rows of index.jsonl
  manifest.json    the compiled spec, its spec_digest, and the runs (job, attempt, status)
  summary.json     metadata, primary_metric and metrics (one sample per run); written last
```

- **Path parts** come from the run's compiled spec: the controller's checkpoint for a bucket run
  (HF Jobs), `run.json` for a local run, and a Slurm run's `experiment/spec.yaml` compiled
  offline. The model is the types' (`mixed/<hash>` when they differ), the revision is `main`
  and the benchmark is the task repo's name.
- **Mode**: `team@N` for N agents, `team@dynamic` when agents are spawned or ramped, and for one
  agent `solo-forced` when its loop prompts it again after every turn (`every: turn_end`), else
  `solo`.
- **One leaf per config.** Runs share a leaf when their compiled specs match without the run
  name, the task selector and the endpoint URLs: a sweep's problems and seeds share one, an arm
  with other settings gets its own. `summary.json`'s metadata names the arms, the `spec_digest`
  and the settings that tell configs apart (agents, output budget, reasoning effort, loop
  limits, tools, board, endpoint).
- **Timestamp**: the start of the leaf's newest run (a sweep attempt's start, else its job's),
  UTC to the millisecond. The same runs always make the same leaf, so tracking again skips a
  leaf whose `summary.json` is there ("already tracked") and uploads again one without it (an
  upload that stopped). A leaf another set of runs already holds is refused, never overwritten.
  A retried cell or a new run starts later and makes a new leaf beside the old one.
- **Score**: a run's agents vote on their latest Trials, comparing answers as the
  [ladder](ladder.md) does (`maj@N`; a solo run's score is its reward, 1 counting as correct),
  and `primary_metric` is the mean over the runs that completed. A run whose correct agent has
  no answer is not scored. When no agent in the leaf has an answer, the score is the agents'
  mean reward (`reducer: mean`).
- Only a sweep's selected attempts are tracked. A sweep with a cell not settled yet (`pending`,
  `preparing`, `running`, ...), a sweep attempt folder in such a phase, or a local run that has
  not ended is refused before anything is exported. A Slurm or bucket run has no end marker:
  track it after `legion stop`. A run without a spec or a known start time is skipped
  ("not tracked: NAME").

## Derived latency

A run's wall-clock time depends on serving load (queueing, batching, a slow lane), so the export
also gives a derived latency: each agent's raw harness sessions (`harness/sessions`) replayed under
the five rules of Appendix C.2 of the Avalon-M1 report (https://www.gr.inc/avalonm1.pdf), which
follows the Claude Opus 5.5 system card. It is time at reference serving speeds, not wall clock:
it can exceed the run's real duration (a fast endpoint) or fall short of it (a slow one).

`latency.json` holds `latency_s` (the run's), each agent's clock under `agents`, the
`critical_agent`, the rates, and what the value lacks: `missing_sessions` (agents that kept no
sessions, and Antigravity agents: their sessions are SQLite files, not replayed yet), `board` (false: the board export is missing, so no message counted) and `skipped`
(per agent, and `board.jsonl`, the lines or fields that could not be read). With missing
sessions or no board, `latency_s` is a lower bound. If the computation fails, `latency.json`
holds `latency_s: null` and the `error`, and the export goes on. Each index row has the run's
`latency_s` and its agent's clock, `agent_latency_s`.

1. **Model calls.** Each agent has its own clock. A call adds `n_in / prefill_rate + n_out /
   decode_rate`: `n_out` is its output tokens, reasoning included; `n_in` the prompt tokens new
   to the context, its prompt (cached tokens included) minus the previous call's in the same
   session file. The whole prompt is charged on a session file's first call, after a
   compaction, or when the prompt shrank. A Pi compaction is a call: its prompt in full and its
   output.
2. **Tools.** A tool adds its measured execution time; tools that overlap (a harness running
   read-only tools concurrently) add the union of their intervals, not the sum.
3. **Waiting is free.** Only calls and tools add time: idle time between turns adds nothing,
   nor does a `message_board.wait` call (a blocked wait for messages).
4. **Messages.** A spawned agent starts at its parent's clock at the spawn. An agent moves its
   clock to the sender's clock at the send, if that is later than its own, when it is shown a
   board message (the board export gives its sender and `created_at`) or gets a `spawn.prompt`
   (a child's report to its parent, or a parent's prompt to a child).
5. **Latency.** The run's is the largest clock over its agents.

The rates are the report's 15,000 (prefill) and 50 (decode) tokens per second. Each agent's
summary in `<job>/latency.jsonl` counts tokens, so `legion.latency.derive` re-rates a run.

What each harness records, and what is approximated:

| | Pi | Codex | Claude Code |
|---|---|---|---|
| calls | each assistant message's `usage` | each `token_count` (`last_token_usage`) | each assistant `message.id`'s `usage` |
| compaction | `compaction` records with their `usage`: charged | a `compacted` marker: the next prompt is charged in full; the summary call has no usage, so it is not charged | a `compact_boundary` marker: as Codex |
| tool time | `durationMs`: exact | call item to output item (record times) | `tool_use` entry to `tool_result` entry (record times) |

- The previous call's output counts as new prompt tokens of the next call (at the prefill rate,
  about 0.3 % of its decode time).
- Rule 2 uses the measured intervals, so read-only tools that a harness ran one after another
  count in full.
- Rule 3: a wait the agent writes itself (`sleep`, a polling loop) counts as tool time.
- Rule 4: a board message counts as shown when its id is in a tool result (msgboard's JSON or a
  compact `#id sender` line), or when a loop or wake prompt's notices name it. A notice names
  senders and threads, not messages, so it counts each named sender's newest message in the
  thread created before the prompt. A `spawn.prompt` arrives as the target's next prompt after
  the call returned. The sender's clock is read at the send, by wall time, so clock skew
  between the board and the workers shifts it slightly. A spawn happens when the parent's
  `spawn.spawn` result names the child, or just before the child's first event when that is
  earlier (or no result names it); the parent
  comes from the child's `session_started` event. `legion prompt --children` is the operator's,
  not an agent's, so it moves no clock.
- A Claude Code Task subagent's calls (its sidechain) are charged as calls of their own context
  on the agent's clock, one after another even when several ran at once, and its tools count as
  the agent's tools (in the union); the Task tool's own wall time is not counted, as it holds
  the subagent's calls at real speed.
- A tool call is classified by the first `legion-tool NAME` its command runs: words in its
  arguments (a report that mentions `message_board.wait`) do not change it.

**How it is computed.** Pass 1 turns each agent's session files into a summary that keeps no
text. The worker records it at the end of every burst, reading only the lines the burst added, as
`harness/latency.jsonl` next to the sessions it syncs. The export uses that record when it still
matches the sessions (its header's `sources` gives the bytes read of each file), and otherwise
reads the session files line by line itself (a process pool for many agents, at most as many as
its CPU quota allows and 16): older runs, or sessions that changed after the agent's last burst.
Both give the same summary. The export writes every agent's summary one after another to
`<job>/latency.jsonl` (each starts with its header line), scrubbed as it comes. Pass 2 indexes
the board once, reduces each summary to flat arrays as it comes (no summary is kept in memory),
and replays them in wall-clock order at the given rates. The summary format, `legion-latency/1`, one JSON
object per line, times in epoch seconds and tokens (not seconds); pass 2 refuses another
format:

| line | fields |
|---|---|
| header (first) | `format`, `agent`, `harness`, `parent` (null in the worker's record; the export sets it from legion's event log), `skipped`, `sources` (bytes read of each session file) |
| `call` | `ts` (the call ended), `new` (new prompt tokens), `out` (output tokens) |
| `tool` | `start`, `ts`: tools ran then (disjoint; waits left out) |
| `prompt` | `ts`, `notice` (the notice line, if any) |
| `seen` | `ts`, `ids` (board messages in msgboard's serialization), `refs` (`[id, sender]` from compact lines) |
| `spawned` | `ts`, `child`: a `spawn.spawn` result named it |
| `sent` | `ts`, `to`: a `spawn.prompt` to that agent returned |

## Secrets

Every file goes through one writer, which replaces these with `[redacted]`:

- every value of each `--secrets FILE`, whatever its name (a missing file stops the export);
- the exporting shell's secrets (secret-looking names: `KEY`, `SECRET`, `TOKEN`, `PASSWORD`,
  `CREDENTIAL`, `AUTH`);
- per run, the values in its run directory's `run.env`, `cluster.env` and `board.env` under
  secret-looking names, names with `INVITE`, or names its spec gives secrets (`api_key_env`,
  `token_env`, `secrets:`);
- Harbor's masks of a secret (`abcd****xyz`), anywhere;
- anything shaped like a Hub, OpenAI, Anthropic, GitHub or Slack token, also right after a JSON
  escape or with a Markdown-escaped `_`.

Each value is replaced as written, JSON-escaped (twice too), as `repr()` and a URL write it, and
as Harbor masks it. Nothing is read through a symlink or from outside the run. Each run's job is
built in a staging folder, checked for anything the writer would replace, and only then moved
into `--out`. `--push` takes `ORG/NAME`, creates the dataset private, refuses one that is public
(before and after the upload), and replaces the jobs the dataset held.

## The run viewer Space

`scripts/viewer-space/` is a Docker Space that runs Harbor's viewer (`harbor==0.25.0`, the version
legion pins) over one or more exported datasets. It allows GET and HEAD only, and it refuses
Harbor's run, upload, stream, login, LLM-summary and API-docs routes with 403. A selector on the
page switches datasets (a cookie the Space's iframe may keep).

- `LEGION_VIEWER_DATASETS` (variable): the dataset repos, comma-separated. When it is empty or
  unset, the Space serves a "No runs to show yet." page (HTTP 200) that says how to add one; this
  is checked before `HF_TOKEN`.
- `HF_TOKEN` (secret): a fine-grained read-only token that can read them. Without it the Space
  serves only a page that says how to set it.
- `LEGION_VIEWER_REFRESH_S` (variable, default 600; 0 or less: never): how often a dataset that
  changed is downloaded again, into a new folder whose app then replaces the old one.

```sh
hf repos create HuggingFaceSwarms/legion-run-viewer --repo-type space --space-sdk docker --private
hf upload HuggingFaceSwarms/legion-run-viewer scripts/viewer-space . --repo-type space
```

## Token accounting

Each index row carries `tokens` (run total), `agent_tokens` (all of that agent's
Trials), and `trial_tokens` (that Trial), or null when unavailable. Run and agent
totals repeat on each Trial row and must not be summed across rows. The same
summaries appear in `legion results` JSON; vote rows include `output_tokens`.

Legion's cumulative per-agent `run.json` tokens take precedence over worker
events, followed by the sum of Harbor Trial results. Events include final turns
and span Trial rollovers: duplicate event IDs are ignored, per-turn deltas are
summed, and cumulative snapshots establish a baseline or fill gaps. A counter
reset is accounted for when it is observed; snapshot-only logs without a worker
incarnation marker cannot always distinguish a reset from an out-of-order event.
For older events without snapshots, deduplicated per-turn deltas are used. Harbor's `n_input_tokens` includes cache reads and writes, so its
`total_input` is known but `input`, `cache_write`, and `reasoning` are unknown. Any total
with a missing contributor or field is null. Removed agents contribute to the run
total but do not become result agents or voters. `input` is uncached input, `cache_read`
and `cache_write` are separate input categories, and `total_input` is their
sum. `output` includes `reasoning`; never add reasoning to output. These are
provider-reported usage totals, not unique context tokens. Latency's incremental
prefill instead estimates changes in full prompt length across calls and is not
interchangeable with uncached input.
