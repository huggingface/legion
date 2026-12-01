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
- a sweep root: its `rows.jsonl` names every attempt, and each attempt's job is named after its
  cell's axes (`team4__0449505ca1df8892__sweep-...-r0`).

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
<out>/index.jsonl                             one row per Trial: run, axes, agent, task, outcome,
                                              reward, answer, steps
```

The compiled spec comes from the controller's checkpoint in the bucket
(`controller/<swarm>/state.db`). Only its `swarms` table is read, and the file is deleted at once
because it also holds the agents' tokens.

## Secrets

Every file goes through one writer, which replaces these with `[redacted]`:

- the values of secret-looking names (`KEY`, `SECRET`, `TOKEN`, `PASSWORD`, `CREDENTIAL`,
  `AUTH`) in each run directory's `run.env`, in every `--secrets FILE` and in the exporting
  shell's environment;
- anything shaped like a Hub, OpenAI, Anthropic, GitHub or Slack token.

The export then reads every written file again and fails if one still holds a secret. `--push`
creates the dataset private and refuses one that exists public.

## The run viewer Space

`scripts/viewer-space/` is a Docker Space that runs Harbor's viewer (`harbor==0.25.0`, the version
legion pins) over one or more exported datasets. It allows GET and HEAD only, and it refuses
Harbor's run, upload, login and LLM-summary routes. A selector on the page switches datasets.

- `LEGION_VIEWER_DATASETS` (variable): the dataset repos, comma-separated.
- `HF_TOKEN` (secret): a fine-grained read-only token that can read them. Without it the Space
  serves only a page that says how to set it.
- `LEGION_VIEWER_REFRESH_S` (variable, default 600): how often a dataset that changed is
  downloaded again.

```sh
hf repo create HuggingFaceSwarms/legion-run-viewer --repo-type space --space-sdk docker --private
hf upload HuggingFaceSwarms/legion-run-viewer scripts/viewer-space . --repo-type space
```
