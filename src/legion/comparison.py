"""Task-aligned comparisons of exported run evidence."""
from __future__ import annotations

import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from legion import evidence, latency, stats, voting


def compare(paths: list[Path], *, named: dict[str, Path] | None = None, baseline: str | None = None,
            group_by: str = 'arm', prefill_rate: float | None = None,
            decode_rate: float | None = None, vote: list[int] | None = None,
            select: list[int] | None = None, selector_cache: Path | None = None,
            selector_spec: Path | None = None, selector_draws: int = 4) -> dict:
    """Compare export summaries, recomputing from replay evidence when rates change."""
    group_by = group_by.removeprefix('axes.')
    if (selector_cache is not None or selector_spec is not None) and not select:
        raise ValueError('selector options require --select')
    if type(selector_draws) is not int or selector_draws < 1:
        raise ValueError('selector draws must be a positive integer')
    sources = [(None, p) for p in paths] + list((named or {}).items())
    if not sources:
        raise ValueError('at least one export is required')
    all_arms, tasks, rates = {}, {}, None
    for label, path in sources:
        path = Path(path)
        summary_path = path / 'summary.json' if path.is_dir() else path if path.name == 'summary.json' else path.parent / 'summary.json'
        doc = json.loads(summary_path.read_text()) if summary_path.is_file() else None
        if doc and doc.get('format') != 'legion-summary/1':
            raise ValueError(f'{summary_path}: unknown summary format')
        if doc and group_by == 'arm' and prefill_rate is None and decode_rate is None:
            data = doc
        else:
            rows = evidence.load_paths([path])
            if group_by != 'arm' and not any(group_by in (row.get('axes') or {}) for row in rows):
                raise ValueError(f'{path}: no {group_by!r} axis in export')
            if group_by != 'arm':
                rows = [{**r, 'axes': {**(r.get('axes') or {}), 'arm': (r.get('axes') or {}).get(group_by, 'default')}} for r in rows]
            existing = (doc or {}).get('rates') or {}
            pr = prefill_rate if prefill_rate is not None else existing.get('prefill_rate', latency.PREFILL_RATE)
            dr = decode_rate if decode_rate is not None else existing.get('decode_rate', latency.DECODE_RATE)
            if prefill_rate is not None or decode_rate is not None:
                rows = evidence.rerate(rows, prefill_rate=pr, decode_rate=dr)
            data = evidence.summarize(rows, prefill_rate=pr, decode_rate=dr)
        if rates is not None and rates != data['rates']:
            raise ValueError('exports have different rates; provide --prefill-rate and --decode-rate')
        rates = data['rates']
        original_arms = list(data['arms'])
        if label is not None and len(original_arms) != 1:
            raise ValueError(f'{path}: a named arm must contain exactly one arm')
        if vote or select:
            records = evidence.load_paths([path], selector_artifacts=[] if select else None)
            if prefill_rate is not None or decode_rate is not None:
                records = evidence.rerate(records, prefill_rate=data['rates']['prefill_rate'], decode_rate=data['rates']['decode_rate'])
            if group_by != 'arm':
                records = [{**r, 'axes': {**(r.get('axes') or {}), 'arm': (r.get('axes') or {}).get(group_by, 'default')}} for r in records]
            _derived(data, evidence.runs(records, 1.0, selection=bool(select)), vote or [], select or [],
                     selector_cache, selector_spec, selector_draws)
        def arm_name(arm, original_arms=original_arms, label=label, path=path):
            original = next((a for a in sorted(original_arms, key=len, reverse=True) if arm == a or arm.startswith(a + ' ')), arm)
            prefix = label or ((path.parent.name if path.is_file() else path.name) if original == 'default' else original)
            return prefix + arm[len(original):]
        names = {arm: arm_name(arm) for arm in data['arms']}
        for old, new in names.items():
            if new in all_arms:
                raise ValueError(f'duplicate arm {new!r}; use --arm to name exports')
            all_arms[new] = data['arms'][old]
        for task in data['per_task']:
            target = tasks.setdefault(task['task'], {})
            for old, row in task['arms'].items():
                target[names[old]] = row
    if not all_arms:
        raise ValueError('no scored task evidence in exports')
    baseline = baseline or next(iter(all_arms))
    if baseline not in all_arms:
        raise ValueError(f'unknown baseline {baseline!r}')
    pairs = []
    for left, right in itertools.combinations(all_arms, 2):
        paired_rows = [(value[left], value[right]) for value in tasks.values() if left in value and right in value]
        accuracy = [b['accuracy'] - a['accuracy'] for a, b in paired_rows if a.get('accuracy') is not None and b.get('accuracy') is not None]
        latency_rows = [(a['latency_s'], b['latency_s']) for a, b in paired_rows if a.get('latency_s') is not None and b.get('latency_s') is not None]
        speedups = [a / b for a, b in latency_rows if b > 0 and math.isfinite(a / b)]
        pairs.append({'baseline': left, 'arm': right, 'accuracy': stats.paired(accuracy) if accuracy else None,
                      'latency': stats.paired([a - b for a, b in latency_rows]) if latency_rows else None,
                      'speedup': stats.summary(speedups)})
    return {'format': 'legion-summary/1', 'rates': rates, 'baseline': baseline, 'arms': all_arms,
            'pairwise': pairs, 'per_task': [{'task': task, 'arms': value} for task, value in sorted(tasks.items())]}


def _derived(data: dict, runs: list[dict], vote_sizes: list[int], select_sizes: list[int],
             cache: Path | None, spec: Path | None, draws: int) -> None:
    if any(type(k) is not int or k < 1 for k in vote_sizes + select_sizes):
        raise ValueError('vote and selection sizes must be positive integers')
    if select_sizes and cache is None and spec is None:
        raise ValueError('--select requires --selector-cache or --selector-spec')
    groups = defaultdict(list)
    for run in runs:
        groups[str(run.get('axes', {}).get('arm') or 'default')].append(run)
    aligned = {item['task']: item['arms'] for item in data['per_task']}
    for arm, pool in groups.items():
        if any(len(run['votes']) != 1 for run in pool):
            continue  # Team arms are not pools of independent solo runs.
        tasks = defaultdict(list)
        for run in pool:
            tasks[run['task']].append(run)
        if select_sizes:
            from legion.selector import select  # Selection is optional and may call a model.
            options = {'cache': cache, 'offline': spec is None, 'draws': draws}
            if spec is not None:
                from legion.selector_config import from_spec
                options['model'], options['inference'] = from_spec(spec)
            chosen = select(pool, sizes=select_sizes, prefill_rate=data['rates']['prefill_rate'],
                            decode_rate=data['rates']['decode_rate'], **options)
            for size in select_sizes:
                name = f'{arm} Select@{size}'
                values = []
                for item in chosen['per_task']:
                    result = item['sizes'][size]
                    if result is not None:
                        row = {'accuracy': result['accuracy'], 'latency_s': result['latency'],
                               'output_tokens': result['output_tokens'], 'total_tokens': None}
                        aligned.setdefault(item['task'], {})[name] = row
                        values.append(row)
                _add_arm(data, name, 'select', values)
        for size in vote_sizes:
            name, values = f'{arm} Vote@{size}', []
            for task, candidates in tasks.items():
                if len(candidates) < size:
                    continue
                votes = [run['votes'][0] for run in candidates]
                if any(correct and not voting.canonical(answer) for answer, correct in votes):
                    raise ValueError(f'{task}: voting requires extracted answers for correct runs')
                latencies = [run['latency'] for run in candidates]
                outputs = [run['output'] for run in candidates]
                row = {'accuracy': voting.vote_at(votes, size),
                       'latency_s': latency.straggler(latencies, size) if all(v is not None for v in latencies) else None,
                       'output_tokens': size * statistics.fmean(outputs) if all(v is not None for v in outputs) else None,
                       'total_tokens': None}
                aligned.setdefault(task, {})[name] = row
                values.append(row)
            _add_arm(data, name, 'vote', values)
    data['per_task'] = [{'task': task, 'arms': rows} for task, rows in sorted(aligned.items())]


def _add_arm(data: dict, name: str, kind: str, rows: list[dict]) -> None:
    def vals(field):
        return [row[field] for row in rows if row[field] is not None]
    accuracy = stats.summary(vals('accuracy'))
    outputs = vals('output_tokens')
    data['arms'][name] = {'kind': kind, 'tasks': len(rows),
                          'accuracy': {'mean': accuracy['mean'], 'ci95': accuracy['ci95']},
                          'latency_s': stats.summary(vals('latency_s')),
                          'tokens': {'output_mean': statistics.fmean(outputs) if outputs else None,
                                     'total_mean': None}}
