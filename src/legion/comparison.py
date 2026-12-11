"""Task-aligned comparisons of exported run evidence."""
from __future__ import annotations

import hashlib
import itertools
import json
import statistics
import warnings
from collections import defaultdict
from pathlib import Path

from legion import evidence, latency, stats, voting


def compare(paths: list[Path], *, named: dict[str, Path] | None = None, baseline: str | None = None,
            group_by: str = 'arm', metric: str = 'accuracy', prefill_rate: float | None = None,
            decode_rate: float | None = None, vote: list[int] | None = None,
            select: list[int] | None = None, selector_cache: Path | None = None,
            selector_spec: Path | None = None, selector_draws: int | None = None,
            selector_artifacts: list[str] | None = None, seed: int | None = None) -> dict:
    """Compare task scores, replaying evidence when the summary does not match."""
    evidence.validate_metric(metric)
    selector_options = any(option is not None for option in
                           (selector_cache, selector_spec, selector_draws, selector_artifacts, seed))
    if metric == 'reward' and vote:
        raise ValueError('--metric reward is incompatible with --vote')  # voting needs pass/fail answers
    group_by = group_by.removeprefix('axes.')
    if selector_options and not select:
        raise ValueError('selector options require --select')
    if select and any(type(k) is not int or k < 1 for k in select):
        raise ValueError('vote and selection sizes must be positive integers')
    if select and selector_cache is None and selector_spec is None:
        raise ValueError('--select requires --selector-cache or --selector-spec')
    team_options = _team_selector(selector_cache, selector_spec) if select else {}
    if select and selector_artifacts is None and selector_spec is not None:
        # The spec's `selector.artifact`, as the controller reads candidates; the flag overrides it.
        from legion.selector_config import artifacts_from_spec
        selector_artifacts = artifacts_from_spec(selector_spec)
    if selector_draws is not None and (type(selector_draws) is not int or selector_draws < 1):
        raise ValueError('selector draws must be a positive integer')
    if vote and len(set(vote)) != len(vote):
        raise ValueError('vote sizes must be unique')
    if selector_artifacts is not None and any(not artifact.strip() for artifact in selector_artifacts):
        raise ValueError('selector artifacts must be non-empty')
    if baseline is not None and not baseline.strip():
        raise ValueError('baseline must be non-empty')
    sources = [(None, p) for p in paths] + list((named or {}).items())
    if not sources:
        raise ValueError('at least one export is required')
    all_arms, tasks, rates = {}, {}, None
    derived_kinds = set()
    for label, path in sources:
        path = Path(path).resolve()
        summary_path = path / 'summary.json' if path.is_dir() else path if path.name == 'summary.json' else path.parent / 'summary.json'
        has_summary = summary_path.is_file()
        doc = json.loads(summary_path.read_text()) if has_summary else None
        if evidence.tracked_summary(doc) and (summary_path.parent / 'index.jsonl').is_file():
            has_summary, doc = False, None
        if has_summary and (not isinstance(doc, dict) or doc.get('format') != 'legion-summary/1'):
            raise ValueError(f'{summary_path}: unknown summary format')
        if doc:
            if not isinstance(doc.get('rates'), dict):
                raise ValueError(f'{summary_path}: latency rates must be an object')
            doc['rates'] = latency.recorded_rates(doc['rates'])
        if doc and any(arm.get('kind') == 'select' and
                       any(key not in arm for key in ('unscored', 'fallback', 'selector_missing'))
                       for arm in doc.get('arms', {}).values()):
            if (summary_path.parent / 'index.jsonl').is_file():
                has_summary = False
            else:
                warnings.warn(f'{summary_path}: legacy Select summary lacks selector accounting; '
                              'index.jsonl is absent, so its denominator cannot be recomputed',
                              UserWarning, stacklevel=2)
        matches_metric = doc is not None and doc.get('metric', 'accuracy') == metric
        if has_summary and not matches_metric and not (summary_path.parent / 'index.jsonl').is_file():
            raise ValueError(f'{summary_path}: --metric {metric} requires the accompanying index.jsonl')
        # Rows with candidate evidence. `--select` replays a selection for each team without one.
        candidates = evidence.load_paths([path], selector_artifacts=selector_artifacts or []) if select else None
        teams = candidates if candidates and any(r.get('mode') == 'team' for r in candidates) else None
        if has_summary and teams is None and matches_metric and group_by == 'arm' and prefill_rate is None and decode_rate is None:
            data = doc
        else:
            rows = teams if teams is not None else evidence.load_paths([path])
            if group_by != 'arm' and not any(group_by in (row.get('axes') or {}) for row in rows):
                raise ValueError(f'{path}: no {group_by!r} axis in export')
            if group_by != 'arm':
                rows = [{**r, 'axes': {**(r.get('axes') or {}), 'arm': (r.get('axes') or {}).get(group_by, 'default')}} for r in rows]
            existing = (doc or {}).get('rates') or evidence.replay_rates(rows, rerating=(
                prefill_rate is not None and decode_rate is not None))
            pr = prefill_rate if prefill_rate is not None else existing['prefill_rate']
            dr = decode_rate if decode_rate is not None else existing['decode_rate']
            if prefill_rate is not None or decode_rate is not None:
                rows = evidence.rerate(rows, prefill_rate=pr, decode_rate=dr)
            if teams is not None:
                rows, selected = evidence.select_teams(rows, select, prefill_rate=pr, decode_rate=dr, **team_options)
                if selected:
                    derived_kinds.add('select')
            data = evidence.summarize(rows, metric=metric, prefill_rate=pr, decode_rate=dr)
        if rates is not None and rates != data['rates']:
            raise ValueError('exports have different rates; provide --prefill-rate and --decode-rate')
        rates = data['rates']
        original_arms = list(data['arms'])
        groups = {value.get('group', arm) for arm, value in data['arms'].items()}
        if label is not None and len(groups) != 1:
            raise ValueError(f'{path}: a named arm must contain exactly one arm')
        if vote or select:
            records = candidates if candidates is not None else evidence.load_paths([path])
            # Parallel cohorts and teams are scored above; the pools here are solo runs.
            records = [r for r in records if r.get('mode') not in ('parallel', 'team')]
            if group_by != 'arm':
                records = [{**r, 'axes': {**(r.get('axes') or {}), 'arm': (r.get('axes') or {}).get(group_by, 'default')}} for r in records]
            records = _poolable(records, min((k for k in (vote or []) + (select or []) if type(k) is int), default=1))
            if prefill_rate is not None or decode_rate is not None:
                records = evidence.rerate(records, prefill_rate=data['rates']['prefill_rate'], decode_rate=data['rates']['decode_rate'])
            derived_kinds |= _derived(data, evidence.runs(records, 1.0, selection=bool(select)), vote or [], select or [],
                                      selector_cache, selector_spec, selector_draws or 4, seed or 0, metric=metric)
        def arm_name(arm, original_arms=original_arms, label=label, path=path, arms=data['arms']):
            original = next((a for a in sorted(original_arms, key=len, reverse=True) if arm == a or arm.startswith(a + ' ')), arm)
            prefix = label or (((path.parent.name if path.is_file() else path.name) or 'default') if original == 'default' else original)
            if label is not None and original in arms and arms[original].get('group'):
                group = arms[original]['group']
                suffix = original.removeprefix(group + ' ') if original != group else ''
                return ' '.join(filter(None, (label, suffix + arm[len(original):])))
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
    if (vote and 'vote' not in derived_kinds) or (select and 'select' not in derived_kinds):
        raise ValueError('no eligible solo runs or teams for the requested vote or selection sizes')
    if not all_arms:
        raise ValueError('no scored task evidence in exports')
    if baseline is None:
        baseline = next((arm for arm, value in all_arms.items() if value.get('kind') == 'solo'),
                        next(iter(all_arms)))
    if baseline not in all_arms:
        raise ValueError(f'unknown baseline {baseline!r}')
    pairs = []
    for left, right in itertools.combinations(all_arms, 2):
        if right == baseline:
            left, right = right, left
        left_tasks = {task for task, values in tasks.items() if left in values}
        right_tasks = {task for task, values in tasks.items() if right in values}
        paired_rows = [(value[left], value[right]) for value in tasks.values() if left in value and right in value]
        differences = [b[metric] - a[metric] for a, b in paired_rows
                       if a.get(metric) is not None and b.get(metric) is not None]
        latency_rows = [(a['latency_s'], b['latency_s']) for a, b in paired_rows if a.get('latency_s') is not None and b.get('latency_s') is not None]
        pairs.append({'baseline': left, 'arm': right, 'paired_tasks': len(left_tasks & right_tasks),
                      'baseline_only_tasks': len(left_tasks - right_tasks), 'arm_only_tasks': len(right_tasks - left_tasks),
                      metric: stats.paired(differences) if differences else None,
                      'latency': stats.paired([a - b for a, b in latency_rows]) if latency_rows else None,
                      'speedup': stats.speedup(latency_rows)})
    return {'format': 'legion-summary/1', 'rates': rates, 'baseline': baseline, 'arms': all_arms,
            'pairwise': pairs, 'per_task': [{'task': task, 'arms': value} for task, value in sorted(tasks.items())],
            **({'metric': metric} if metric == 'reward' else {})}


def _team_selector(cache: Path | None, spec: Path | None) -> dict:
    """Options for `legion.selector.select_cohorts`: the cache's settings offline, else the
    spec's, resolved as the controller resolves its `selector:` block."""
    options = {'cache': cache, 'offline': spec is None}
    if spec is not None:
        from legion.selector_config import request_from_spec  # Only live selection reads a spec.
        options['model'], options['inference'], options['timeout'] = request_from_spec(spec)
    return options


def _pool(row: dict) -> tuple[str, object]:
    """The (arm, task) pool `_derived` puts a solo run's row in."""
    return str((row.get('axes') or {}).get('arm') or row.get('mode') or 'default'), row.get('task')


def _poolable(records: list[dict], size: int) -> list[dict]:
    """The rows of the jobs in a pool with at least `size` runs: a smaller pool yields no Vote@k
    or Select@k, so a job only in such pools (a serial baseline's single run of its task, say)
    is neither checked nor selected. A job is kept or dropped whole, so `evidence.runs` still
    sees every row of a job it validates."""
    job = lambda row: (row.get('_source'), row.get('job'))
    jobs = defaultdict(set)
    for row in records:
        if row.get('selected') is not False:
            jobs[_pool(row)].add(job(row))
    kept = {job(row) for row in records if len(jobs[_pool(row)]) >= size}
    return [row for row in records if job(row) in kept]


def _derived(data: dict, runs: list[dict], vote_sizes: list[int], select_sizes: list[int],
             cache: Path | None, spec: Path | None, draws: int, seed: int, *,
             metric: str = 'accuracy') -> set[str]:
    if any(type(k) is not int or k < 1 for k in vote_sizes + select_sizes):
        raise ValueError('vote and selection sizes must be positive integers')
    if select_sizes and cache is None and spec is None:
        raise ValueError('--select requires --selector-cache or --selector-spec')
    made = set()
    groups = defaultdict(list)
    for run in runs:
        groups[str(run.get('axes', {}).get('arm') or run.get('mode') or 'default')].append(run)
    aligned = {item['task']: item['arms'] for item in data['per_task']}
    for arm, pool in groups.items():
        if any(len(run['votes']) != 1 for run in pool):
            continue  # Team arms are not pools of independent solo runs.
        tasks = defaultdict(list)
        for run in pool:
            tasks[run['task']].append(run)
        # A pool too small for every size (kept for a vote) has nothing to select.
        selectable = [run for run in pool if select_sizes and len(tasks[run['task']]) >= min(select_sizes)]
        if selectable:
            from legion.selector import select  # Selection is optional and may call a model.
            options = {'cache': cache, 'offline': spec is None, 'draws': draws}
            if spec is not None:
                # The spec loader is needed only for live selection.
                from legion.selector_config import request_from_spec
                options['model'], options['inference'], options['timeout'] = request_from_spec(spec)
            chosen = select(selectable, sizes=select_sizes, seed=seed, prefill_rate=data['rates']['prefill_rate'],
                            decode_rate=data['rates']['decode_rate'], metric=metric, **options)
            for size in select_sizes:
                name = f'{arm} Select@{size}'
                values = []
                for item in chosen['per_task']:
                    result = item['sizes'][size]
                    if result is not None:
                        row = {metric: result[metric], 'latency_s': result['latency'],
                               'output_tokens': result['output_tokens'], 'total_tokens': None}
                        aligned.setdefault(item['task'], {})[name] = row
                        values.append(row)
                if values:
                    _add_arm(data, name, 'select', values, metric=metric)
                    eligible = [item['sizes'][size] for item in chosen['per_task']
                                if item['sizes'][size] is not None]
                    data['arms'][name].update({
                        'unscored': sum(bool(item['unscored']) for item in eligible),
                        'fallback': sum(bool(item['fallback']) for item in eligible),
                        'fallback_draws': sum(item['fallback'] for item in eligible),
                        'selector_missing': 0})
                    made.add('select')
        for size in vote_sizes:
            name, values = f'{arm} Vote@{size}', []
            for task, candidates in tasks.items():
                if len(candidates) < size:
                    continue
                candidates = sorted(candidates, key=lambda run: run['identity'])
                votes = [run['votes'][0] for run in candidates]
                if any(correct and not voting.canonical(answer) for answer, correct in votes):
                    raise ValueError(f'{task}: voting requires extracted answers for correct runs')
                latencies = [run['latency'] for run in candidates]
                outputs = [run['output'] for run in candidates]
                row = {'accuracy': voting.vote_at(votes, size, seed=int.from_bytes(
                           hashlib.sha256(f'0:{task}:{size}'.encode()).digest()[:8], 'big')),
                       'latency_s': latency.straggler(latencies, size) if all(v is not None for v in latencies) else None,
                       'output_tokens': size * statistics.fmean(outputs) if all(v is not None for v in outputs) else None,
                       'total_tokens': None}
                aligned.setdefault(task, {})[name] = row
                values.append(row)
            if values:
                _add_arm(data, name, 'vote', values)
                made.add('vote')
    data['per_task'] = [{'task': task, 'arms': rows} for task, rows in sorted(aligned.items())]
    return made


def _add_arm(data: dict, name: str, kind: str, rows: list[dict], *, metric: str = 'accuracy') -> None:
    def vals(field):
        return [row[field] for row in rows if row[field] is not None]
    score = stats.summary(vals(metric))
    outputs = vals('output_tokens')
    data['arms'][name] = {'kind': kind, 'tasks': len(rows),
                          metric: {'mean': score['mean'], 'ci95': score['ci95'], 'tasks': score['tasks']},
                          'latency_s': stats.summary(vals('latency_s')),
                          'tokens': {'output_mean': statistics.fmean(outputs) if outputs else None,
                                     'total_mean': None}}
