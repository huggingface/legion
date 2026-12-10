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
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib.transforms import Bbox, ScaledTranslation

COLORS = {'solo': '#1C1817', 'team': '#963022', 'select': '#3366AD',
          'serial': '#CB9232', 'vote': '#2A7B6F', 'pass': '#5B6B70'}
MARKERS = {'solo': 'o', 'team': 'o', 'select': 's', 'serial': 'D', 'vote': '^', 'pass': 's'}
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



def _dodge(points, width, axis_width_points, *, focal=None):
    """Offset only locally coincident budgets, with a strict cap and fixed team."""
    ordered = sorted(points, key=lambda p: (p['tokens'], p['name']))
    groups = []
    for p in ordered:
        # Compare with the first member to prevent chains across distinct budgets.
        if not groups or p['tokens'] - groups[-1][0]['tokens'] > width * .005:
            groups.append([p])
        else:
            groups[-1].append(p)
    cap = axis_width_points * .012
    offsets = {p['name']: 0.0 for p in points}
    for index, group in enumerate(groups):
        if len(group) == 1:
            continue
        if focal in group:
            team_index = group.index(focal)
            span = max(team_index, len(group) - team_index - 1)
            step = min(6, cap / span)
            for i, p in enumerate(group):
                offsets[p['name']] = (i - team_index) * step
        else:
            step = min(6, 2 * cap / (len(group) - 1))
            half = step * (len(group) - 1) / 2
            center = 0.0
            left = group[0]['tokens'] - groups[index - 1][-1]['tokens'] if index else math.inf
            right = groups[index + 1][0]['tokens'] - group[-1]['tokens'] if index + 1 < len(groups) else math.inf
            # Keep the next distinct budget clear without merging it into this group.
            if min(left, right) < width * .02:
                center = (cap - half) * (1 if left < right else -1)
            for i, p in enumerate(group):
                offsets[p['name']] = center + (i - (len(group) - 1) / 2) * step
    return offsets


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
    measured = [origin, *curves['vote'], *curves['pass'], *optional, focal]
    axis_width_points = ax.get_position().width * fig.get_figwidth() * 72
    offsets = _dodge(measured, ax.get_xlim()[1] - ax.get_xlim()[0], axis_width_points, focal=focal)
    # Offsets are display-only; every artist retains the measured token coordinate.
    transforms = {p['name']: ax.transData + ScaledTranslation(offsets[p['name']] / 72, 0, fig.dpi_scale_trans)
                  for p in measured}
    for p in measured:
        kind, y, ci = p['kind'], p['score'] * scale, p['ci']
        color, marker = COLORS[kind], MARKERS[kind]
        # Display-offset transforms do not update data limits automatically.
        bounds = (ci[0] * scale, ci[1] * scale) if ci is not None else (y, y)
        ax.update_datalim([(p['tokens'], y), (p['tokens'], bounds[0]), (p['tokens'], bounds[1])])
        hero = p is focal
        style = {'fmt': marker, 'color': color, 'markerfacecolor': 'white' if kind == 'pass' else color,
                 'markeredgecolor': color if kind == 'pass' else 'white', 'markersize': 9 if hero else 7,
                 'elinewidth': 1.8 if hero else 1.2, 'capsize': 3, 'zorder': 10 if hero else 5,
                 'transform': transforms[p['name']]}
        if ci is None:
            ax.errorbar(p['tokens'], y, **style)
        else:
            lo, hi = ci[0] * scale, ci[1] * scale
            if lo <= y <= hi:
                ax.errorbar(p['tokens'], y, yerr=[[y - lo], [hi - y]], **style)
            else:
                # A percentile interval may exclude the point estimate.
                ax.errorbar(p['tokens'], (lo + hi) / 2, yerr=(hi - lo) / 2, fmt='none',
                            color=color, capsize=3, zorder=style['zorder'], transform=transforms[p['name']])
                ax.errorbar(p['tokens'], y, **style)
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
        if p is not origin:
            bx.plot([origin['latency'] / 60, p['latency'] / 60], [origin['score'] * scale, y],
                    color=c, lw=2.8 if hero else 2, zorder=z)
        bx.scatter([p['latency'] / 60], [y], color=c, marker=m, edgecolor='white', s=115 if hero else 70,
                   zorder=10.5 if p is origin else z+1)
    # Reserve room for essential labels when dense confidence bars fill the panel.
    ax.autoscale_view(scalex=False, scaley=True)
    if len(measured) > 14:
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax + (ymax - ymin) * .65)
    # Choose the label band with more clearance from the plotted points.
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
    # Place measurement labels clear of the markers, confidence bars and other labels.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent()
    obstacles = []
    for p in measured:
        transform = transforms[p['name']]
        x, y = transform.transform((p['tokens'], p['score'] * scale))
        lo, hi = p['ci'] if p['ci'] is not None else (p['score'], p['score'])
        ylo = transform.transform((p['tokens'], lo * scale))[1]
        yhi = transform.transform((p['tokens'], hi * scale))[1]
        obstacles.append(Bbox.from_extents(x - 6, min(y, ylo) - 6, x + 6, max(y, yhi) + 6))
    labels = []
    # Dense ladders retain the baseline, focal arms and each series endpoint.
    essential = [origin, focal, *optional, *(max(entries, key=lambda p: p['k'])
                 for entries in curves.values() if entries)]
    def label_rail():
        # An aligned rail keeps essential labels above crowded bars.
        essential.sort(key=lambda p: (p['tokens'], p['name']))
        for i, p in enumerate(essential):
            ax.annotate(label(p), (p['tokens'], p['score'] * scale), xycoords=transforms[p['name']],
                        xytext=((i + .5) / len(essential), .94), textcoords='axes fraction',
                        ha='center', va='center', color=COLORS[p['kind']], fontsize=9, weight='bold',
                        arrowprops={'arrowstyle': '-', 'color': COLORS[p['kind']], 'alpha': .5, 'lw': .7})

    if len(measured) > 14:
        label_rail()
    else:
        to_label = [*essential, *(p for p in measured if p not in essential)]
        candidates = sorted(((dx, dy) for dx in (12, -12, 20, -20, 32, -32, 48, -48, 72, -72, 100, -100)
                             for dy in (0, 12, -12, 20, -20, 32, -32, 48, -48, 64, -64)),
                            key=lambda offset: math.hypot(*offset))
        for p in to_label:
            text = ax.annotate(label(p), (p['tokens'], p['score'] * scale), xycoords=transforms[p['name']],
                               xytext=(12, 0), textcoords='offset points', va='center', color=COLORS[p['kind']],
                               fontsize=9, weight='bold', annotation_clip=True)
            for dx, dy in candidates:
                text.set_position((dx, dy))
                text.set_horizontalalignment('left' if dx > 0 else 'right')
                box = text.get_window_extent(renderer=renderer).expanded(1.05, 1.12)
                if (bounds.contains(box.x0, box.y0) and bounds.contains(box.x1, box.y1)
                        and not any(box.overlaps(other) for other in obstacles + labels)):
                    if math.hypot(dx, dy) > 24:
                        text.remove()
                        ax.annotate(label(p), (p['tokens'], p['score'] * scale),
                                    xycoords=transforms[p['name']], xytext=(dx, dy), textcoords='offset points',
                                    ha='left' if dx > 0 else 'right', va='center', color=COLORS[p['kind']],
                                    fontsize=9, weight='bold', annotation_clip=True,
                                    arrowprops={'arrowstyle': '-', 'color': COLORS[p['kind']], 'alpha': .5, 'lw': .7})
                    labels.append(box)
                    break
            else:
                text.remove()
                if p in essential:
                    # A crowded small plot gets the same safe fallback as a dense ladder.
                    for annotation in list(ax.texts):
                        annotation.remove()
                    ymin, ymax = ax.get_ylim()
                    ax.set_ylim(ymin, ymax + (ymax - ymin) * .65)
                    label_rail()
                    break
                print(f"warning: omitted label for {p['name']} (no clear space)", file=sys.stderr)
    handles = [Line2D([], [], marker=MARKERS[p['kind']], color=COLORS[p['kind']], label=label(p),
                      linestyle='-' if p is not origin else '', markeredgecolor='white')
               for p in [origin, focal, *optional]]
    handles += [Line2D([], [], color=COLORS[k], marker=MARKERS[k], linestyle='',
                       markerfacecolor='white' if k == 'pass' else COLORS[k],
                       label='Best of n (Pass@k)' if k == 'pass' else 'Majority vote (Vote@k)')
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
