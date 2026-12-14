# Migrations

Spec changes that need you to edit a spec or a stored swarm, newest first.

## 2026-12-14 · HF Sandbox images and users

`huggingface_hub>=2.7.0` brings [sbx-server 0.9.0](https://github.com/huggingface/sandbox-server/releases/tag/v0.9.0).
Even public HF Sandboxes run setup, commands and file transfers under an unprivileged
UID (`>= 20000`, `HOME=/sbx/home`). The following HF Sandbox recipes need new image pins.

- [mini-swarm](../experiments/mini-swarm/) (`team.yaml` and `mixed.yaml`),
  [s3-aggregation](../experiments/s3-aggregation/) and [antbench](../experiments/antbench/)
  use `python:3.12-slim`. The AntBench team tasks do not request a user switch.
  Mini-swarm's mixed roles also need the Codex and Claude Code installer prerequisites.
- [pybot](../experiments/pybot/) pins `python:3.12.15-bookworm` by digest. Like the slim
  image, it lacks writable Harbor directories.

Pin a task revision with Node 22.19.0 or newer and `@earendil-works/pi-coding-agent@1.5.0`
on `PATH`. Create the workdir, `/logs`, `/installed-agent` and `/tests` with mode `1777`
so the runtime UID can write to them. Avoid assigning ownership to a fixed UID.
Omit task user overrides. `"root"` and `0` select the same unprivileged sandbox user.
Legion rejects other accounts before startup.

For restricted access, bake the harness into the image and set the policy on
`[environment]`. See [Network policies](tasks.md#network-policies).

## 2026-12-07 · `legion export` options

`legion export` now takes five options ([export](export.md)):

```sh
legion export RUN... --output_dir PATH [--push_to_hub] [--hub_bucket_id NS/NAME] \
  [--secrets FILE] [--num_proc N]
```

- `--out` is now `--output_dir` (or `--output-dir`), and `--workers` is now `--num_proc` (or
  `--num-proc`). The old names are refused.
- `--bucket` and `--profile` are removed. A Slurm run directory, sweep attempt or sweep root
  reads each run's bucket side from the `bucket_id` of its staged `experiment/spec.yaml`
  (`${VAR}`s filled from its `cluster.env`, then `run.env`), else from the `BUCKET_ID` those
  files set. Drop `--bucket "hf://buckets/$BUCKET_ID"` from export commands; a run with
  neither is exported offline.
- `--prefill-rate` and `--decode-rate` are removed from `legion export`: latency is always
  derived at 15,000 / 50 tokens per second. Re-rate with `legion results --prefill-rate
  --decode-rate`, which is unchanged.
- `--push ORG/NAME` (dataset upload), `legion.export.push` and the run viewer Space
  (`scripts/viewer-space/`, `LEGION_VIEWER_DATASETS`) are removed. Track runs with
  `--push_to_hub`, or view an export locally with `harbor view`.

## 2026-12-07 · `selector.enabled` and team selection

A Harbor spec's `selector:` block now requires `enabled`. Replace `selector: {}` with

```yaml
selector:
  enabled: true
```

and add `enabled: true` to a block that sets `model`, `inference` or `artifact`; `selector: {}`
is refused with an error naming `selector.enabled`. `enabled: false` turns the block off,
whatever else it sets (`legion launch SPEC --selector.enabled false`). This holds for compiled
specs too: a stored swarm or a run dir's `experiment/spec.yaml` with `selector: {}` no longer
validates, so edit it before reloading it. Every `experiments/` spec with a selector now says
`enabled: true`.

`selector:` is now accepted on `mode: team` specs with fixed roles
([team selection](results.md#team-selection)). The SmallMath, AoPS, IMO-AnswerBench,
IMO-ProofBench and ProgramBench team specs enable one; the IMO specs (`team.yaml`,
`hf-jobs-nothink.yaml`, `hf-jobs-thinking.yaml`) and ProgramBench's now also declare
`mode: team`, so `legion results` reports their runs as Team@k and Select(Team@k).
ProofBench's selector reads `/app/proof.md`. A remote launch of any of them needs `bucket_id`,
as the SmallMath and AoPS sweeps already set, or `--selector.enabled false` to run without
selection. `legion.selector_config.for_parallel_run` is renamed `for_run`. `legion results
--selector-spec` now resolves a spec's `selector:` block as the controller does, including its
default output budget and its `selector.artifact` files: a cache written earlier from such a
spec reports a configuration mismatch, so start a new cache or replay it offline with
`--selector-cache` and the same `--selector-artifact` files.

The selector no longer sends `temperature: 0`: the server's or provider's default sampling
applies, as for the workers. Selector caches written before this change are refused ("made
with temperature 0 by an earlier legion"); start a new one. A selector without `max_tokens`
(its own `inference`, or an offline replay) now asks for up to 32,768 output tokens, at most
half a known context window, instead of 2,048 or 4,096.

## 2026-12-06 · Task dataset IDs

`task.repo` now requires a bare Hugging Face dataset ID (`owner/repo`). Replace full
`https://huggingface.co/datasets/owner/repo` URLs in specs with `owner/repo`, including
sweep configurations, profiles and `--task.repo` overrides as well as specs.
`legion results` and `legion export` can reload `<run_dir>/experiment/spec.yaml`
for Slurm run directories; update pre-migration specs there to avoid a validation
error and an unknown result. Finish in-flight sweeps on their original checkout:
changing the experiment folder or its spec changes the resume fingerprint.

## 2026-12-05 · Single-mode experiment specs

The AoPS team spec moves from `experiments/aops-math/spec.yaml` to
`experiments/aops-math/team.yaml`. AoPS and s3-maze each provide
`parallel.yaml`, `serial.yaml`, `team.yaml`, and one sweep per mode. The s3-maze
specs default to local compute and Qwen/Qwen3.5-9B. The s3-maze team uses vLLM
`urls` from `SERVER_URL` in place of `hf_router` with `HF_INFERENCE_TOKEN`.
For an authenticated endpoint, set `INFERENCE_API_KEY_ENV` to the variable name
that holds the key. On Slurm, use the sweep files or initialize a run with a Slurm
profile and `--compute.kind slurm`.

## 2026-12-04 · Derived-latency comparisons

`legion ladder` is removed. Export each run or sweep with `legion export`, then compare
exports with `legion results`, choosing a baseline with `--baseline`. Use repeatable
`--vote K` or `--select K` for solo pools. Selector sweeps now calculate selection by
explicit size and no longer compute equal-budget ladder levels. The `legion.ladder` Python module
is removed; `legion.selector.select` accepts evidence-loaded solo runs and `sizes=[K]`.

## 2026-12-04 · Experiment overrides and cluster profiles

[huggingface/legion#245](https://github.com/huggingface/legion/pull/245)

The repository's example specs no longer read these per-run placeholders where they
previously appeared: `RUN_NAME`, `MODEL`, `REASONING_EFFORT`, `TURN_TIMEOUT`,
`MAX_TOKENS`, `AGENT_OUTPUT_TOKENS`, `ENV_BACKEND`, `FLAVOR`, `MAX_MODEL_LEN`,
`CASE`, `TREE`, `N` (s3-aggregation), `PI_BACKEND`, `CODEX_BACKEND`,
`CLAUDE_BACKEND`, `OPENAI_MODEL`, and `ANTHROPIC_MODEL`. Replace shell exports with
the corresponding dotted spec flags, such as `--name`, `--model`,
`--inference.reasoning_effort`, `--workers.turn_timeout`, `--task.selector`, or
`--agents.count`. `N` remains supported by s3-maze to keep its team and worker size coupled.
Other specs that still contain placeholders and existing `.env` profiles continue to work.

The imo-answerbench, imo-proofbench and smallmath solo and team specs now default to
`reasoning_effort: 'off'`; use `--inference.reasoning_effort on` or `xhigh` to enable
thinking. Sweep roots hash their experiment folders; finish in-flight sweeps on their
original checkout because a changed experiment folder cannot resume the same root.

## 2026-12-01 · Thinking on vLLM Chat Completions

[huggingface/legion#215](https://github.com/huggingface/legion/pull/215)

- For Pi with Chat Completions on `hf_jobs`, `reasoning_effort: off` now sends
  `chat_template_kwargs.enable_thinking: false`. Omit the field or set it to `null` in YAML
  to keep inheriting the server's thinking policy.
- The same rules apply when moving an existing `urls` block to
  `api_format: vllm_chat_completions`. `reasoning_effort: on` enables thinking at the
  model's default effort.
- For Qwen3.8-27B and its FP8 variant, replace an unsupported named effort such as `high`
  with `low`, `medium`, or `xhigh`. A named effort enables thinking and passes the effort
  to the model's chat template.

See [Reasoning](open-models.md#reasoning).

## 2026-12-01: `[verifier.env]` reads only `task.secrets`

[huggingface/legion#199](https://github.com/huggingface/legion/pull/199)

- A task's `[verifier.env]` `${NAME}` now reads the worker's value only when the spec lists
  `NAME` in the new `task.secrets`. Before, Harbor read any name from the worker's environment
  (its own tokens included) on `compute: local` and `hf-jobs`, and Slurm workers had none of
  their secrets there. Any other `${NAME:-default}` now gets its default and a bare `${NAME}`
  fails the verifier (`harness_error`).
- A spec whose task's verifier reads a key from the worker, such as a judge's
  `${HF_INFERENCE_TOKEN}` or `${JUDGE_API_KEY}`, must list it: `task.secrets: [JUDGE_API_KEY]`.
  `experiments/imo-proofbench` does.
- `task.secrets` refuses `LEGION_*` names, and `HF_TOKEN` (`E2B_API_KEY` on `backend: e2b`)
  where it is the workers' own token.
- Every listed value is treated as a secret: redacted as `[redacted]` in all of the Trial's
  output, and refused when shorter than 8 characters. Don't list settings such as
  `JUDGE_MODEL`: change them through the task's `${NAME:-default}` or a new dataset revision.

See [tasks.md](tasks.md#pass-values-to-a-task-workersenv).

## 2026-11-27: `inference.api_format` is back, with `inference.preflight`

[huggingface/legion#156](https://github.com/huggingface/legion/pull/156)

- `inference.api_format` picks Pi's wire API again: `openai_chat_completions` (the default, and
  the only behaviour since 2026-11-17), `openai_responses` or `anthropic_messages`. The Trial,
  the upstream launcher's connection check, the model check and preflight all use it. Specs
  without it run as before.
- `inference.preflight: false` keeps the controller's model check and preflight off endpoints
  that only the Trial reaches, such as a task's own model gateway.
- Harness registry entries (`registry.HarnessEntry`) no longer carry an `api`: the block's
  `api_format` is the API. `PreflightResult.api` is now `chat_completions`, `responses` or
  `messages`.

See [open-models.md](open-models.md) "API format" and "Endpoints inside the Trial".

## 2026-11-24: Flock is now Legion

[huggingface/legion#135](https://github.com/huggingface/legion/pull/135) (803873b) renamed
everything, with no aliases for the old names:

- Python package and distribution: `flock` → `legion` (`import flock...` → `import legion...`,
  `python -m flock.controller.localrun` → `python -m legion.controller.localrun`).
- Commands: `flock`, `flock-agent`, `flock-controller`, `flock-worker` → `legion`,
  `legion-agent`, `legion-controller`, `legion-worker`. Inside a Trial, `flock-tool` →
  `legion-tool`.
- Environment variables `FLOCK_*` → `LEGION_*`, HTTP headers `X-Flock-*` → `X-Legion-*`, and run
  directories `.flock/` → `.legion/`.

Prompts, `team.md` files and scripts that still say `flock-tool` or `FLOCK_*` fail at run time.

## 2026-11-20: a list selector for one task per agent

[huggingface/legion#134](https://github.com/huggingface/legion/pull/134) (8740fa1). A string
`task.selector` (exact name or glob) must now match exactly one task, which every agent runs; a
glob that matches several tasks is refused. To give each agent its own task, list one entry per
agent (`agent-001` runs the first entry's task):

```yaml
naming: consecutive-id
agents:
  count: 4
task:
  selector: [team-s01, team-s02, team-s03, team-s04]  # was: team-s*
```

See [tasks.md](tasks.md) "Select it in Legion".

## 2026-11-20: `bucket:` is now `bucket_id:`

[huggingface/legion#131](https://github.com/huggingface/legion/pull/131) (93f5ae3) removed
`bucket:`. Write `bucket_id:` with a bare name (`legion-runs`, under the spec's `namespace` if
set, otherwise `HF_TOKEN`'s account) or `<namespace>/<name>`; `hf://buckets/...` URLs are
refused there.

- `bucket: hf://buckets/ns/name` → `bucket_id: ns/name`.
- An experiment spec that still says `bucket:` no longer loads: `legion launch` and `legion init`
  report `bucket: Extra inputs are not permitted`, on every `compute`.

See [billing.md](billing.md).

## 2026-11-17: one `inference` block

[huggingface/legion#112](https://github.com/huggingface/legion/pull/112) (ece6ba7) replaced
`providers:`, `models:`, the `huggingface/` prefix, the `:provider` suffix, `base_url(s)`,
`self_hosted` and `api_format` with one `inference` block (`hf_router`, `urls` or `hf_jobs`).
Specs and stored swarms in the old shape no longer load.

- `base_url: X` → `urls: [X]`; `model` is the raw id the server takes (no `openai/` prefix).
- `api_format` was removed and every Trial spoke Chat Completions. Experiments that needed
  another API patched `legion.harbor.launch.build_trial_config` (CIB did); use
  `inference.api_format` (2026-11-27) instead.
