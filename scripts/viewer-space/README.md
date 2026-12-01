---
title: Legion run viewer
emoji: 🔭
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Legion run viewer

Harbor's own trajectory viewer (`harbor view`, Harbor 0.25.0), read-only, over private datasets
written by `legion export --push` (see `docs/export.md` in
[huggingface/legion](https://github.com/huggingface/legion)). Each run is a Harbor job, each agent
Trial a trial with its prompt, full trajectory, verifier output and artifacts; Legion's prompts,
events and message board are under the trial's `artifacts/legion/`.

Settings:

- `LEGION_VIEWER_DATASETS` (variable): the dataset repos, comma-separated; the page's selector
  switches between them. With none set, the Space serves a
  "No runs to show yet." page (HTTP 200), checked before `HF_TOKEN`.
- `HF_TOKEN` (secret): a fine-grained read-only token that can read those datasets. Without it the
  Space shows how to set it and nothing else.
- `LEGION_VIEWER_REFRESH_S` (variable, default 600): how often a changed dataset is downloaded
  again.

Deploy (from the Legion repository root):

```sh
hf repos create HuggingFaceSwarms/legion-run-viewer --repo-type space --space-sdk docker --private
hf upload HuggingFaceSwarms/legion-run-viewer scripts/viewer-space . --repo-type space
```
