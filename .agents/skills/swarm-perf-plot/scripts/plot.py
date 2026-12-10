# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib"]
# ///
"""Plot a saved legion results comparison without importing Legion."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

COLORS = {'solo': '#1C1817', 'team': '#963022', 'select': '#3366AD',
          'serial': '#CB9232', 'vote': '#2A7B6F', 'pass': '#5B6B70'}
MARKERS = {'solo': 'o', 'team': 'o', 'select': 's', 'serial': 'D'}
SERIES = re.compile(r'^(?:(.*) )?(Vote|Pass|Select)@(\d+)$')
SOLO = re.compile(r'^(?:(.*) )?S1$')
TEAM = re.compile(r'(?:^| )Team@(\d+)$')


def _number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (float, int)) and math.isfinite(value)


def _point(name: str, arm: dict, metric: str, *, latency: bool = True) -> dict:
    score = arm.get(metric) or {}
    value = score.get('mean')
    tokens = (arm.get('tokens') or {}).get('output_mean')
    seconds = (arm.get('latency_s') or {}).get('mean')
    for label, number in [('score', value), ('output tokens', tokens), *([('latency', seconds)] if latency else [])]:
        if not _number(number):
            raise ValueError(f'{name}: missing or non-finite {label}')
    if tokens <= 0 or (latency and seconds <= 0):
        raise ValueError(f'{name}: output tokens and latency must be positive')
    ci = score.get('ci95')
    if ci is not None and (not isinstance(ci, (tuple, list)) or len(ci) != 2
                           or not all(_number(x) for x in ci) or ci[0] > ci[1]):
        raise ValueError(f'{name}: invalid score confidence interval')
    return {'name': name, 'kind': arm.get('kind'), 'score': value, 'ci': ci, 'tokens': tokens, 'latency': seconds}


def select_data(data: dict, *, solo: str | None = None, team: str | None = None,
                select: str | None = None, serial: str | None = None) -> tuple:
    """Select compatible arms from a legion-summary/1 document."""
    if not isinstance(data, dict) or data.get('format') != 'legion-summary/1' or not isinstance(data.get('arms'), dict):
        raise ValueError('input must be a legion-summary/1 comparison')
    metric = data.get('metric', 'accuracy')
    if metric not in ('accuracy', 'reward'):
        raise ValueError(f'unsupported metric: {metric}')
    arms = data['arms']
    if any(not isinstance(name, str) or not isinstance(arm, dict) for name, arm in arms.items()):
        raise ValueError('each arm must have a string name and an object value')
    def pooled(name):
        return any((m := SERIES.fullmatch(other)) and m.group(1) == name for other in arms)
    solos = [name for name, arm in arms.items()
             if arm.get('kind') == 'solo' or (arm.get('kind') == 'serial' and pooled(name))]
    if solo is None:
        baseline = data.get('baseline')
        solo = baseline if baseline in solos else solos[0] if len(solos) == 1 else None
    if solo not in solos:
        raise ValueError(f"choose a solo baseline with --solo; candidates: {', '.join(solos) or '(none)'}")
    match = SOLO.fullmatch(solo)
    prefix = (match.group(1) or '') if match else solo
    teams = [name for name, arm in arms.items() if arm.get('kind') == 'team']
    if team is None:
        team = teams[0] if len(teams) == 1 else None
    if team not in teams:
        raise ValueError(f"choose a team arm with --team; candidates: {', '.join(teams) or '(none)'}")
    origin = _point(solo, arms[solo], metric) | {'kind': 'solo'}
    focal = _point(team, arms[team], metric)
    groups = {'vote': [], 'pass': [], 'select': []}
    for name, arm in arms.items():
        parsed = SERIES.fullmatch(name)
        if not parsed or (parsed.group(1) or '') != prefix:
            continue
        kind = parsed.group(2).lower()
        if arm.get('kind') != kind:
            continue
        groups[kind].append((int(parsed.group(3)), name))
    curves = {}
    for kind in ('vote', 'pass'):
        # S1 is the origin even when pooled k=1 token means differ slightly.
        candidates = [(k, name) for k, name in groups[kind] if k != 1]
        sizes = [k for k, _ in candidates]
        if len(sizes) != len(set(sizes)):
            raise ValueError(f'duplicate {kind} k in condition {prefix!r}')
        entries = []
        for k, name in sorted(candidates):
            score = arms[name].get(metric) or {}
            if score.get('mean') is None or score.get('tasks') == 0:
                print(f'warning: skipping incomplete curve arm {name}', file=sys.stderr)
                continue
            entries.append(_point(name, arms[name], metric, latency=False) | {'k': k})
        tokens = [p['tokens'] for p in entries]
        if len(tokens) != len(set(tokens)):
            raise ValueError(f'duplicate {kind} output tokens in condition {prefix!r}')
        previous = origin
        for point in entries:
            if point['tokens'] <= previous['tokens']:
                raise ValueError(f"{kind} output tokens must increase with k: {point['name']} "
                                 f"does not exceed {previous['name']}")
            previous = point
        curves[kind] = entries
    candidates = groups['select']
    if select is not None and select not in [name for _, name in candidates]:
        raise ValueError(f'{select!r} is not a selector for solo condition {prefix!r}')
    if select is None and candidates:
        team_size = TEAM.search(team)
        matching = [item for item in candidates if team_size and item[0] == int(team_size.group(1))]
        choices = matching or candidates
        if len(choices) != 1:
            raise ValueError(f"choose a selector with --select; candidates: {', '.join(name for _, name in choices)}")
        select = choices[0][1]
    serials = [name for name, arm in arms.items() if arm.get('kind') == 'serial' and name != solo]
    if serial is not None and serial not in serials:
        raise ValueError(f'{serial!r} is not a serial arm distinct from the solo')
    if serial is None and serials:
        matching = [name for name in serials if (name == prefix or name.startswith(prefix + ' '))] if prefix else [
            name for name in serials if name == 'serial']
        choices = matching or serials
        if not matching and (len(choices) > 1 or (prefix and any(' ' in name for name in choices))):
            raise ValueError(f"choose a serial arm with --serial; candidates: {', '.join(choices)}")
        budgets = [(name, (arms[name].get('tokens') or {}).get('output_mean')) for name in choices]
        budgets = [(name, n) for name, n in budgets if _number(n) and n > 0]
        if not budgets:
            raise ValueError('no serial arm has a positive finite output budget; select one with --serial')
        distances = [(abs(n - focal['tokens']), name) for name, n in budgets]
        nearest = min(d for d, _ in distances)
        choices = [name for distance, name in distances if distance == nearest]
        if len(choices) != 1:
            raise ValueError(f"choose a serial arm with --serial; candidates: {', '.join(choices)}")
        serial = choices[0]
    optional = [_point(name, arms[name], metric) for name in (select, serial) if name is not None]
    print(f"arms: solo={solo}; team={team}; select={select or '(none)'}; serial={serial or '(none)'}",
          file=sys.stderr)
    return metric, origin, focal, optional, curves


def _pchip(x, y):
    """Shape-preserving cubic interpolation; two points form a straight segment."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) == 2:
        return x, y
    h = np.diff(x)
    d = np.diff(y) / h
    slopes = np.zeros(len(x))
    for i in range(1, len(x) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            slopes[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    for index, first, second, a, b in [(0, d[0], d[1], h[0], h[1]),
                                       (-1, d[-1], d[-2], h[-1], h[-2])]:
        slope = ((2 * a + b) * first - a * second) / (a + b)
        if np.sign(slope) != np.sign(first):
            slope = 0
        elif np.sign(first) != np.sign(second) and abs(slope) > abs(3 * first):
            slope = 3 * first
        slopes[index] = slope
    xx = np.linspace(x[0], x[-1], 240)
    idx = np.clip(np.searchsorted(x, xx) - 1, 0, len(x) - 2)
    t = (xx - x[idx]) / h[idx]
    yy = ((2*t**3 - 3*t**2 + 1)*y[idx] + (t**3 - 2*t**2 + t)*h[idx]*slopes[idx]
          + (-2*t**3 + 3*t**2)*y[idx + 1] + (t**3 - t**2)*h[idx]*slopes[idx + 1])
    return xx, yy


def make_figure(data: dict, *, title: str, subtitle: str, solo: str | None = None, team: str | None = None,
                select: str | None = None, serial: str | None = None, serial_label: str = 'Serial solo'):
    """Build the two-panel figure; callers own the returned matplotlib figure."""
    if not title.strip() or not subtitle.strip() or '\n' in title or '\n' in subtitle:
        raise ValueError('title and subtitle must each be a non-empty single line')
    if not serial_label.strip() or '\n' in serial_label:
        raise ValueError('serial label must be a non-empty single line')
    metric, origin, focal, optional, curves = select_data(data, solo=solo, team=team, select=select, serial=serial)
    def label(p):
        if p['kind'] == 'team':
            match = TEAM.search(p['name'])
            return f'Team of {match[1]}' if match else p['name']
        if p['kind'] == 'serial':
            return serial_label
        if p['kind'] == 'solo':
            return 'S1'
        return p['name'].rsplit(' ', 1)[-1]
    points = [origin, *optional, focal]  # Draw the focal arm last, above its peers.
    scale = 100 if metric == 'accuracy' else 1
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 7), sharey=True, gridspec_kw={'width_ratios': [1.2, 1]})
    fig.subplots_adjust(left=.065, right=.97, top=.70, bottom=.22, wspace=.12)
    fig.text(.065, .96, title, fontsize=14, weight='bold', va='top')
    fig.text(.065, .91, subtitle, fontsize=9, color='#3A4848', va='top')
    fig.text(.065, .81, 'A  Equal-budget compute', fontsize=11, weight='bold')
    fig.text(.57, .81, 'B  Derived critical-path latency', fontsize=11, weight='bold')
    for a in (ax, bx):
        a.grid(axis='y', color='#E6EFEF')
        a.set_axisbelow(True)
        a.tick_params(axis='y', length=0)
        for side in ('top', 'right', 'left'):
            a.spines[side].set_visible(False)
    ax.set_ylabel('Accuracy (%)' if metric == 'accuracy' else 'Reward')
    ax.set_xlabel('Output tokens per problem')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x / 1000:g}k' if x else '0'))
    max_tokens = max(p['tokens'] for p in points + curves['vote'] + curves['pass'])
    ax.set_xlim(0, max_tokens * 1.35)
    top = ax.secondary_xaxis('top', functions=(lambda x: x / origin['tokens'], lambda x: x * origin['tokens']))
    top.set_xlabel('Compute budget (× S1)', fontsize=9)
    budget_max = max_tokens * 1.35 / origin['tokens']
    raw_step = max(1, math.ceil(budget_max / 8))
    magnitude = 10 ** math.floor(math.log10(raw_step))
    step = next(n * magnitude for n in (1, 2, 5, 10) if n * magnitude >= raw_step)
    top.set_xticks([1, *range(max(2, step), math.floor(budget_max) + 1, step)])
    top.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}×'))
    endpoints = []
    for kind, entries in curves.items():
        if not entries:
            continue
        series = [origin, *entries]
        xs = [p['tokens'] for p in series]
        xx, yy = _pchip(xs, [p['score'] * scale for p in series])
        ax.plot(xx, yy, color=COLORS[kind], linestyle='--' if kind == 'pass' else '-', lw=2)
        if all(p['ci'] is not None for p in series):
            _, lo = _pchip(xs, [p['ci'][0] * scale for p in series])
            _, hi = _pchip(xs, [p['ci'][1] * scale for p in series])
            ax.fill_between(xx, np.minimum(lo, hi), np.maximum(lo, hi), color=COLORS[kind], alpha=.1)
        endpoints.append((kind, entries[-1]))
    ax.axvline(focal['tokens'], color='#A8B6B7', linestyle='--', lw=1)
    bx.set_xscale('log')
    bx.xaxis.set_minor_locator(NullLocator())
    bx.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g} min'))
    bx.set_xlabel('Derived critical-path latency per problem')
    bx.tick_params(axis='y', labelleft=False)
    bx.text(.02, .98, f'← Faster, higher {metric} ↑', transform=bx.transAxes, va='top',
            fontsize=9, color='#5C737B', style='italic')
    lats = [p['latency'] / 60 for p in points]
    bx.set_xlim(min(lats) * .7, max(lats) * 1.6)
    ticks = [x for x in (0.1, 0.2, 0.5, 1, 2, 4, 6, 10, 15, 20, 30, 60, 120, 300, 600)
             if min(lats) * .7 <= x <= max(lats) * 1.6]
    if ticks:
        bx.xaxis.set_major_locator(FixedLocator(ticks))
    label_order = sorted(points, key=lambda p: p['latency'])
    for p in points:
        c, m, y = COLORS[p['kind']], MARKERS[p['kind']], p['score'] * scale
        hero = p is focal
        z = 10 if hero else 5
        if p['ci'] is not None:
            low, high = (v * scale for v in p['ci'])
            ax.vlines(p['tokens'], low, high, color=c, lw=1.8 if hero else 1.1, zorder=z)
            ax.plot([p['tokens']], [low], marker='_', color=c, zorder=z)
            ax.plot([p['tokens']], [high], marker='_', color=c, zorder=z)
        ax.scatter([p['tokens']], [y], marker=m, color=c, edgecolor='white', s=100 if hero else 60, zorder=z+1)
        if p is not origin:
            bx.plot([origin['latency'] / 60, p['latency'] / 60], [origin['score'] * scale, y],
                    color=c, lw=2.8 if hero else 2, zorder=z)
        bx.scatter([p['latency'] / 60], [y], color=c, marker=m, edgecolor='white', s=115 if hero else 70,
                   zorder=10.5 if p is origin else z+1)
    # Choose the label band with more clearance from the plotted points.
    ax.autoscale_view(scalex=False, scaley=True)
    fig.canvas.draw()
    bounds_b = bx.get_window_extent()
    point_heights = [(bx.transData.transform((p['latency'] / 60, p['score'] * scale))[1] - bounds_b.y0)
                     / bounds_b.height for p in points]
    use_top = 1 - max(point_heights) >= min(point_heights)
    for p in points:
        lane = label_order.index(p)
        y_text = (.74 + (lane % 2) * .10) if use_top else (.10 + (lane % 2) * .09)
        bx.annotate(label(p), xy=(p['latency'] / 60, p['score'] * scale), xytext=(.05 + lane * .235, y_text),
                    textcoords='axes fraction', fontsize=8, color=COLORS[p['kind']], weight='bold',
                    arrowprops={'arrowstyle': '-', 'color': COLORS[p['kind']], 'alpha': .5, 'lw': .7})
    # Place endpoint labels together in display coordinates, bounded inside the axes.
    ax.autoscale_view(scalex=False, scaley=True)
    fig.canvas.draw()
    bounds = ax.get_window_extent()
    margin = 8 * fig.dpi / 72
    gap = 13 * fig.dpi / 72
    locations = []
    for kind, point in endpoints:
        y = point['score'] * scale
        pixel_y = ax.transData.transform((point['tokens'], y))[1]
        locations.append([pixel_y, kind, point, pixel_y])
    locations.sort(key=lambda item: item[0])
    for i, item in enumerate(locations):
        item[0] = max(bounds.y0 + margin, min(bounds.y1 - margin, item[0]))
        if i:
            item[0] = max(item[0], locations[i-1][0] + gap)
    if locations and locations[-1][0] > bounds.y1 - margin:
        locations[-1][0] = bounds.y1 - margin
        for i in range(len(locations)-2, -1, -1):
            locations[i][0] = min(locations[i][0], locations[i+1][0] - gap)
    for pixel_y, kind, point, actual_y in locations:
        offset = (pixel_y - actual_y) * 72 / fig.dpi
        ax.annotate(label(point), (point['tokens'], point['score'] * scale), xytext=(7, offset),
                    textcoords='offset points', va='center', color=COLORS[kind], fontsize=9,
                    weight='bold', annotation_clip=True)
    handles = [Line2D([], [], marker=MARKERS[p['kind']], color=COLORS[p['kind']], label=label(p),
                      linestyle='-' if p is not origin else '', markeredgecolor='white')
               for p in [origin, focal, *optional]]
    handles += [Line2D([], [], color=COLORS[k], linestyle='--' if k == 'pass' else '-',
                       label='Best of n (Pass@n)' if k == 'pass' else 'Majority vote (Vote@n)')
                for k in ('vote', 'pass') if curves[k]]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .045), ncol=len(handles), fontsize=9, frameon=False)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', help='Saved legion results --json comparison, or - for stdin')
    parser.add_argument('--out', type=Path, required=True, help='Output image path')
    parser.add_argument('--title', required=True, help='One-line takeaway')
    parser.add_argument('--subtitle', required=True, help='One-line model and experiment context')
    parser.add_argument('--solo', help='Solo arm (default: solo baseline, else unique solo)')
    parser.add_argument('--team', help='Team arm (default: unique team)')
    parser.add_argument('--select', help='Parallel selector arm (default: unique match to team size)')
    parser.add_argument('--serial', help='Serial arm (default: closest budget within the solo condition)')
    parser.add_argument('--serial-label', default='Serial solo', help='Display label, e.g. Serial solo S4')
    args = parser.parse_args(argv)
    try:
        data = json.load(sys.stdin) if args.input == '-' else json.loads(Path(args.input).read_text())
        fig = make_figure(data, title=args.title, subtitle=args.subtitle, solo=args.solo, team=args.team,
                          select=args.select, serial=args.serial, serial_label=args.serial_label)
        try:
            fig.savefig(args.out, dpi=220, bbox_inches='tight', pad_inches=.25, facecolor='white')
        finally:
            plt.close(fig)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f'error: {exc}\n')


if __name__ == '__main__':
    main()
