---
name: swarm-perf-plot
description: Plot a Legion comparison on equal-budget and derived-latency axes.
---

# Swarm performance plot

Use `legion results EXPORTS... --baseline S1 --plot figure.png --plot-title 'TAKEAWAY' --plot-subtitle 'CONTEXT'` after installing `legion[plot]`. The command reads the same comparison as `--json`; use `--plot-solo` and `--plot-team` to select arms when necessary. See `docs/results.md` for input and CLI details.

Compare the exact same weights and checkpoint by default. Label cross-weights ablations explicitly. Verify the underlying model, benchmark, task set, decoding settings, token budget and latency rates before plotting: comparison JSON does not contain all of this metadata. Write a truthful takeaway title and a single-line subtitle containing those settings, sample counts and the confidence interval definition. Do not claim a win or matched budget without evidence.

Panel A shows output tokens, the solo-equivalent `n_B` axis, vote and pass series where available, and score intervals. Panel B shows derived critical-path latency rays from S1 only to the team, parallel selector and serial solo. Do not show a vote point on Panel B. Use S1, Team of N, Select@k, Serial solo S4 only when its budget justifies S4, Vote@n and Pass@n consistently. Inspect the image for legibility, overlap and clipping. Keep provenance, run IDs, paths and methods in surrounding text, never in a bottom-of-image footer.
