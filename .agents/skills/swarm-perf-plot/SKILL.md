---
name: swarm-perf-plot
description: Use when plotting swarm versus solo performance against output tokens and derived latency.
---

# Swarm performance plot

Use this skill for a multi-agent comparison with a solo baseline. Create the comparison with Legion and render the saved JSON (or pipe it to the script with `-`):

```sh
legion results exports/parallel exports/serial exports/team --baseline S1 --json > comparison.json
MPLBACKEND=Agg uv run .agents/skills/swarm-perf-plot/scripts/plot.py comparison.json \
  --out comparison.png --title 'A specific, supported takeaway' \
  --subtitle 'Model · benchmark (N tasks) · key mode'
```

The script reads `legion-summary/1` output, including `--metric reward` comparisons. It takes score intervals and mean output tokens and derived latency from the summary; it does not infer missing latency. `--solo` selects a solo arm or a serial pool with derived Vote/Pass/Select arms (otherwise use the eligible baseline, or the only eligible solo); `--team` selects the team when several exist. `--select` selects a parallel selector with the same condition prefix as the solo; otherwise it uses a unique match to the team's k or a sole candidate; ambiguous choices require the flag. `--serial` selects a serial arm; otherwise it uses the closest budget within the solo condition; ambiguous choices require the flag. Use `--serial-label 'Serial solo S4'` only when the budget supports that label. Vote, pass and parallel selector arms are restricted to the solo's condition prefix; duplicate sizes within a series are rejected. For multiple Vote/Pass measurements, pool parallel cohorts at several sizes in one export; for accuracy comparisons of independent serial runs, pass repeated `--vote K` options to `legion results` and choose the serial pool with `--solo`. Nonmonotonic token budgets are displayed as measured, and incomplete points are skipped with a warning. Use `--help` for all options.

Compare the **exact same weights and checkpoint** by default, including selector/serial baselines. Verify model, checkpoint, task set, decoding settings, budgets and latency rates from the underlying runs: the comparison JSON does not establish them. Explicitly label cross-weights ablations. Use a truthful takeaway title and a concise, one-line subtitle with the most important context: model, benchmark and N, and a key mode such as reasoning off. Put checkpoint revision, sampling and other details in surrounding prose; mention optional arms there when pending. Never claim an unsupported win or budget match.

Panel A shows accuracy (%) or reward against mean output tokens, a top axis labeled `Compute budget (× Solo)` showing multiples of the solo budget, and each available S1, Vote@k, Pass@k, selector, serial and team measurement as a scatter point with a 95% confidence bar when available. Nearly identical budgets receive a strictly capped display-only horizontal offset; the team marker and budget guide stay at the exact value. S1 represents k=1, so Vote@1 and Pass@1 are omitted. Use the bottom legend to identify methods; do not add point annotations to either panel. There are no connecting lines or ribbons in Panel A; omit interval boilerplate from the subtitle. Panel B shows only derived critical-path latency rays from S1 to the team, parallel selector and serial solo, on a log axis. Do not plot Vote@n in Panel B. Use consistent labels and colors: Solo black, Team@k crimson, Select@k blue, serial solo ochre, Vote@k teal triangles and Pass@k hollow slate squares; emphasize the team. Plots can include different values of k. For Vote and Pass, use the concrete value (for example Vote@4 or Pass@4) when a single k is plotted, and Vote@k or Pass@k when multiple values are plotted. Inspect the output for readable typography, clear markers and intervals, and no clipping. Keep source paths, run IDs, method notes and other provenance in surrounding text, **never as a bottom-of-image footer**. Do not upload private results to a public host.
