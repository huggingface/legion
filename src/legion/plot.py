"""Plot a task-aligned ``legion results --json`` comparison.

Scores and latency are taken from the comparison; no latency is estimated here.
"""
from __future__ import annotations

import math
import re
from pathlib import Path


def _point(name: str, arm: dict, metric: str) -> dict:
    score = arm.get(metric) or {}
    value = score.get('mean')
    tokens = (arm.get('tokens') or {}).get('output_mean')
    latency = (arm.get('latency_s') or {}).get('mean')
    for label, number in [('score', value), ('output tokens', tokens), ('latency', latency)]:
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
            raise ValueError(f'{name}: missing or non-finite {label}')
    if tokens <= 0 or latency <= 0:
        raise ValueError(f'{name}: output tokens and latency must be positive')
    ci = score.get('ci95')
    if ci is not None and (len(ci) != 2 or any(not isinstance(x, (float, int)) or not math.isfinite(x) for x in ci)
                           or not ci[0] <= value <= ci[1]):
        raise ValueError(f'{name}: invalid score confidence interval')
    return {'name': name, 'kind': arm.get('kind'), 'score': value, 'ci': ci, 'tokens': tokens, 'latency': latency}


def plot_comparison(data: dict, output: str | Path, *, title: str, subtitle: str,
                    solo: str = 'S1', team: str | None = None) -> None:
    """Save the canonical budget/critical-path figure from a comparison summary.

    Caller supplies the takeaway and experimental context: comparisons do not retain
    model revision or decoding metadata, so these cannot be inferred safely.
    """
    # The plotting extra is optional; normal results commands must not need it.
    try:
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    except ImportError as exc:
        raise ImportError('Plotting requires matplotlib; install legion[plot]') from exc

    if not title.strip() or not subtitle.strip() or '\n' in title or '\n' in subtitle:
        raise ValueError('plot title and subtitle must each be a non-empty single line')
    if data.get('format') != 'legion-summary/1' or not isinstance(data.get('arms'), dict):
        raise ValueError('plot requires a legion-summary/1 comparison')
    metric = data.get('metric', 'accuracy')
    if metric not in ('accuracy', 'reward'):
        raise ValueError(f'unsupported metric: {metric}')
    arms = data['arms']
    if solo not in arms or arms[solo].get('kind') != 'solo':
        raise ValueError(f'solo baseline {solo!r} must name a solo arm')
    teams = [name for name, arm in arms.items() if arm.get('kind') == 'team']
    if team is None:
        if len(teams) != 1:
            raise ValueError('select one team arm with --plot-team')
        team = teams[0]
    if team not in teams:
        raise ValueError(f'team {team!r} must name a team arm')
    origin, focal = _point(solo, arms[solo], metric), _point(team, arms[team], metric)
    # A team selector is a distinct method, not the parallel Select@k baseline.
    optional = [_point(name, arm, metric) for name, arm in arms.items()
                if arm.get('kind') == 'serial' or (arm.get('kind') == 'select' and 'Team@' not in name)]
    if len([p for p in optional if p['kind'] == 'serial']) > 1 or len([p for p in optional if p['kind'] == 'select']) > 1:
        raise ValueError('plot requires at most one serial and one parallel selector arm')
    curves = {kind: sorted([_point(name, arm, metric) for name, arm in arms.items() if arm.get('kind') == kind],
                           key=lambda p: p['tokens']) for kind in ('vote', 'pass')}
    colors = {'solo': '#1C1817', 'team': '#963022', 'select': '#3366AD', 'serial': '#CB9232',
              'vote': '#2A7B6F', 'pass': '#5B6B70'}
    markers = {'solo': 'o', 'team': 'o', 'select': 's', 'serial': 'D'}
    def label(point):
        if point['kind'] == 'team':
            match = re.search(r'Team@(\d+)', point['name'])
            return f'Team of {match[1]}' if match else point['name']
        if point['kind'] == 'serial':
            return 'Serial solo'  # S4 is meaningful only when the budget was matched.
        return point['name']
    points = [origin, focal, *optional]
    scale = 100 if metric == 'accuracy' else 1
    with plt.rc_context({'font.family': 'sans-serif', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.spines.left': False, 'axes.axisbelow': True,
                         'grid.color': '#E6EFEF', 'figure.facecolor': 'white', 'savefig.dpi': 220}):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 7), sharey=True, gridspec_kw={'width_ratios': [1.2, 1]})
        fig.subplots_adjust(left=.065, right=.97, top=.70, bottom=.22, wspace=.12)
        fig.text(.065, .96, title, fontsize=14, weight='bold', va='top')
        fig.text(.065, .91, subtitle, fontsize=9, color='#3A4848', va='top')
        fig.text(.065, .81, 'A  Equal-budget compute', fontsize=11, weight='bold')
        fig.text(.57, .81, 'B  Derived critical-path latency', fontsize=11, weight='bold')
        for a in (ax, bx):
            a.grid(axis='y')
            a.tick_params(axis='y', length=0)
        ax.set_ylabel('Accuracy (%)' if metric == 'accuracy' else 'Reward')
        ax.set_xlabel('Output tokens per problem')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x / 1000:g}k' if x else '0'))
        max_tokens = max(p['tokens'] for p in points + curves['vote'] + curves['pass'])
        ax.set_xlim(0, max_tokens * 1.35)
        top = ax.secondary_xaxis('top', functions=(lambda x: x / origin['tokens'], lambda x: x * origin['tokens']))
        top.set_xlabel(r'Solo-equivalent budget  $n_B = k / c_1$', fontsize=9)
        for kind, entries in curves.items():
            if not entries:
                continue
            entries = [origin, *[p for p in entries if p['tokens'] > origin['tokens']]]
            xs = [p['tokens'] for p in entries]
            ys = [p['score'] * scale for p in entries]
            ax.plot(xs, ys, color=colors[kind], linestyle='--' if kind == 'pass' else '-', lw=2)
            if all(p['ci'] for p in entries):
                ax.fill_between(xs, [p['ci'][0] * scale for p in entries],
                                [p['ci'][1] * scale for p in entries], color=colors[kind], alpha=.1)
            ax.annotate(entries[-1]['name'], (xs[-1], ys[-1]), xytext=(7, 8 if kind == 'pass' else -12),
                        textcoords='offset points', color=colors[kind], fontsize=9, weight='bold')
        ax.axvline(focal['tokens'], color='#A8B6B7', linestyle='--', lw=1)
        bx.set_xscale('log')
        bx.xaxis.set_minor_locator(NullLocator())
        bx.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g} min'))
        bx.set_xlabel('Derived critical-path latency per problem')
        bx.tick_params(axis='y', labelleft=False)
        bx.text(.02, .98, '← Faster, higher score ↑', transform=bx.transAxes, va='top', fontsize=9, color='#5C737B')
        lats = [p['latency'] / 60 for p in points]
        bx.set_xlim(min(lats) * .7, max(lats) * 1.6)
        ticks = [x for x in (0.1, 0.2, 0.5, 1, 2, 4, 6, 10, 15, 20, 30, 60, 120, 300, 600)
                 if min(lats) * .7 <= x <= max(lats) * 1.6]
        if ticks:
            bx.xaxis.set_major_locator(FixedLocator(ticks))
        label_order = sorted(points, key=lambda p: p['latency'])
        # Method labels occupy fixed, separate lanes; leaders connect each to its data point.
        for idx, p in enumerate(points):
            c, m, y = colors[p['kind']], markers[p['kind']], p['score'] * scale
            ci = p['ci']
            err = [[(p['score'] - ci[0]) * scale], [(ci[1] - p['score']) * scale]] if ci else None
            ax.errorbar(p['tokens'], y, yerr=err, fmt=m, color=c, markeredgecolor='white', capsize=3, zorder=5)
            if p is not origin:
                bx.plot([origin['latency'] / 60, p['latency'] / 60], [origin['score'] * scale, y], color=c, lw=2)
            bx.scatter([p['latency'] / 60], [y], color=c, marker=m, edgecolor='white', s=70, zorder=5)
            # Separate label lanes avoid collisions even when methods have close scores.
            bx.annotate(label(p), xy=(p['latency'] / 60, y), xytext=(.05 + label_order.index(p) * .235, .10 + (label_order.index(p) % 2) * .09),
                        textcoords='axes fraction', fontsize=8, color=c, weight='bold',
                        arrowprops={'arrowstyle': '-', 'color': c, 'alpha': .5, 'lw': .7})
        handles = [Line2D([], [], marker=markers[p['kind']], color=colors[p['kind']], label=label(p),
                          linestyle='-' if p is not origin else '', markeredgecolor='white') for p in points]
        handles += [Line2D([], [], color=colors[k], linestyle='--' if k == 'pass' else '-',
                           label='Best of n (Pass@n)' if k == 'pass' else 'Majority vote (Vote@n)')
                    for k in ('vote', 'pass') if curves[k]]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .045), ncol=len(handles), fontsize=9, frameon=False)
        fig.savefig(output, bbox_inches='tight', pad_inches=.25)
        plt.close(fig)
