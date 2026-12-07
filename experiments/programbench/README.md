# ProgramBench with repository collaboration

Two agents implement their own copies of the csview task from
[ProgramBench](https://huggingface.co/datasets/HuggingFaceSwarms/ProgramBench)
and exchange original source through a private HF dataset. Each agent still
builds and submits its own solution. A merged collaboration PR is not a
successful benchmark submission.

## Setup

- Install Legion (`uv sync`) and Docker with Compose: the spec runs `compute: local` with `backend: docker` ([Local runs](../README.md#local-runs)).
- Create a private HF dataset in your personal account with an initial README commit on `main`.
- Set `HF_REPO_ID` to its `<your-username>/<name>`, `HF_REPO_TOKEN` to a credential with
  write access to it, and `HF_INFERENCE_TOKEN` to a model credential with Inference Providers
  permission for your personal billing account. Keep those credentials separate.
- Git must be installed in the task image. Configure HF Git authentication if
  your task dataset requires it.

```sh
uv run legion launch experiments/programbench/team.yaml
uv run legion status programbench-repo
uv run legion stop programbench-repo --delete --yes
```

The example starts a local board and one worker with two agents. Both receive one
start prompt and at most 60 model turns; the loop ends after that round. Inference
uses the inference key's default billing account through the HF router, with no org bill-to
header. No pricing is supplied, so displayed
zero cost does not mean free inference. For multiple workers, use an existing shared board URL or a
Space setup supported by the board resource; the configured repository is already
shared across all workers.

See [repository tools](../../docs/hf-repo.md) for the clone, commit, PR, review,
merge, and sync workflow. Keep the task's reference executable and hidden tests out
of the collaboration repository. Reuse a dataset only when you intend to retain
its previous source and PRs.

## Results

The spec is `mode: team` with `selector.enabled: true`: once the round ends and the worker has synced,
the controller asks the workers' model to choose one agent's Trial, read from its trajectory
and final answer. `legion results` reports Team@2 (mean Trial accuracy over the two agents'
own submissions) and Select(Team@2) (the chosen Trial's grade). Select(Team@2) latency adds the
selector call to the team's critical path, and its tokens add the selector's. A team export
without a controller selection can be scored offline
([results guide](../../docs/results.md#team-selection)); the spec's `${HF_REPO_ID}` must be set,
as for a launch:

```sh
HF_REPO_ID=<your-username>/<name> uv run legion results exports/team --select 2 \
  --selector-spec experiments/programbench/team.yaml --selector-cache exports/team-selector.jsonl
```
