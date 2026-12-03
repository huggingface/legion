"""Equal-budget, paired task-level comparisons over Legion export evidence."""
from __future__ import annotations

import itertools
import json
import math
import random
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from legion import export, results
from legion import latency as latency_module


def pass_at(m: int, k: int, n: int) -> float:
    if not 0 <= k <= m or not 1 <= n <= m:
        raise ValueError('pass_at requires 0 <= k <= m and 1 <= n <= m')
    return 1 - math.comb(m - k, n) / math.comb(m, n) if n <= m - k else 1.0


def interpolate(n: float, m: int, fn) -> float:
    n = max(1.0, min(float(m), n))
    lo, hi = math.floor(n), math.ceil(n)
    return fn(lo) * (hi - n) + fn(hi) * (n - lo) if lo != hi else fn(lo)


def canonical(answer: str | None) -> str:
    return ''.join((answer or '').split())


def vote_score(votes: list[tuple[str | None, bool]]) -> float:
    counts = Counter(canonical(a) for a, _ in votes if canonical(a))
    if not counts:
        return 0.0
    # Correctness is a property of an answer, not a vote bucket. Conflicts indicate bad evidence.
    correct: dict[str, bool] = {}
    for answer, is_correct in votes:
        key = canonical(answer)
        if key:
            if key in correct and correct[key] != is_correct:
                raise ValueError(f'inconsistent rewards for identical answer {key!r}')
            correct[key] = is_correct
    top = max(counts.values())
    winners = [key for key, count in counts.items() if count == top]
    return sum(correct[key] for key in winners) / len(winners)


def vote_at(votes: list[tuple[str | None, bool]], n: int, seed: int = 0,
            draws: int = 2000) -> float:
    m = len(votes)
    if not 1 <= n <= m or draws < 2000:
        raise ValueError('vote_at requires 1 <= n <= m and at least 2000 draws')
    if math.comb(m, n) <= 2000:
        samples = itertools.combinations(votes, n)
    else:
        rng = random.Random(seed)
        samples = (rng.sample(votes, n) for _ in range(draws))
    values = [vote_score(list(sample)) for sample in samples]
    return statistics.fmean(values)


def straggler(latencies: list[float], n: int) -> float:
    m = len(latencies)
    if not 1 <= n <= m:
        raise ValueError('straggler requires 1 <= n <= m')
    return sum(value * math.comb(i - 1, n - 1) / math.comb(m, n)
               for i, value in enumerate(sorted(latencies), 1) if i >= n)


def paired(differences: list[float], seed: int = 0, draws: int = 10000) -> dict:
    n = len(differences)
    mean = statistics.fmean(differences)
    se = statistics.stdev(differences) / math.sqrt(n) if n > 1 else None
    # A zero estimated variance carries no evidence for a normal approximation.
    p = (0.5 * math.erfc(mean / se / math.sqrt(2)) if se else
         (0.0 if n > 1 and mean > 0 else 1.0))
    rng = random.Random(seed)
    samples = sorted(statistics.fmean(rng.choices(differences, k=n)) for _ in range(draws))
    return {'delta': mean, 'se': se, 'p_one_sided': p,
            'ci95': [samples[int(.025 * (draws - 1))], samples[int(.975 * (draws - 1))]]}


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_paths(paths: list[Path]) -> list[dict]:
    """Read indexes or run exports; raw local and Slurm runs are exported in a temporary directory."""
    rows = []
    for path in paths:
        path = path.resolve()
        index = path if path.name == 'index.jsonl' else path / 'index.jsonl'
        if index.is_file():
            rows.extend(_read_index(index))
        elif path.is_dir() and (path.parent / 'index.jsonl').is_file():
            rows.extend(_read_index(path.parent / 'index.jsonl', path.name))
        elif (path / 'run.json').is_file() or (path / '.legion').is_dir():
            rows.extend(_local_rows(path))
        else:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / 'export'
                export.export(export.local_sources(path), out, export.Secrets(set()))
                rows.extend(_read_index(out / 'index.jsonl'))
    return rows


def _local_rows(path: Path) -> list[dict]:
    run = results.load(path)
    summary = results.majority_vote([run], by="run")
    latency_path = run.root / "latency.json"
    latency = json.loads(latency_path.read_text()).get("latency_s") if latency_path.is_file() else None
    new = None
    record = run.root / "latency.jsonl"
    if record.is_file():
        records = _rows(record)
        summaries = []
        for item in records:
            if item.get("format") == latency_module.FORMAT:
                summaries.append([item])
            elif summaries:
                summaries[-1].append(item)
        if summaries and {a.name for a in run.agents} <= {s[0].get("agent") for s in summaries}:
            calls = [item for group in summaries for item in group[1:] if item.get("type") == "call"]
            if calls and all(isinstance(item.get("new"), (int, float)) for item in calls):
                new = sum(item["new"] for item in calls)
            if latency is None:
                latency = latency_module.derive(summaries)["latency_s"]
    rows = []
    for group in summary.votes:
        for vote in group.votes:
            agent = run.agent(vote.agent)
            rows.append({"_source": str(run.root), "job": run.attempt_id,
                         "task": group.task, "trial": vote.trial, "agent": vote.agent,
                         "answer": vote.answer, "reward": vote.reward,
                         "tokens": run.tokens.model_dump() if run.tokens else None,
                         "agent_tokens": agent.tokens.model_dump() if agent.tokens else None,
                         "latency_s": latency, "_new_prefill": new})
    return rows


def _read_index(index: Path, job: str | None = None) -> list[dict]:
    rows = _rows(index)
    rows = [r for r in rows if job is None or r.get('job') == job]
    if job is not None and not rows:
        raise ValueError(f'{index}: no rows for job {job}')
    cache = {}
    for row in rows:
        name = row.get('job')
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError(f'{index}: invalid job name')
        if name not in cache:
            latency = index.parent / name / 'latency.jsonl'
            new = None
            if latency.is_file():
                lines = _rows(latency)
                headers = [line for line in lines if line.get('format') == 'legion-latency/1']
                agents = {r.get('agent') for r in rows if r.get('job') == name and r.get('agent')}
                complete = agents <= {h.get('agent') for h in headers} and all(not h.get('skipped') for h in headers)
                if complete and headers and all('new' in line and isinstance(line['new'], (int, float))
                                                for line in lines if line.get('type') == 'call'):
                    calls = [line for line in lines if line.get('type') == 'call']
                    if calls:
                        new = sum(line['new'] for line in calls)
            cache[name] = new
        row['_new_prefill'] = cache[name]
        row['_source'] = str(index.resolve())
    return rows


def _runs(rows: list[dict], threshold: float) -> list[dict]:
    jobs = defaultdict(list)
    for row in rows:
        if not row.get('task') or not row.get('agent') or not row.get('trial'):
            raise ValueError(f"{row.get('job')}: a rollout lacks task, agent or trial evidence; "
                             "cannot safely include its cost or match it to a task")
        jobs[(row['_source'], row['job'])].append(row)
    runs = []
    for key, entries in jobs.items():
        latest = {}
        for row in entries:
            agent = row['agent']
            if agent not in latest or export.trial_order(row['trial']) > export.trial_order(latest[agent]['trial']):
                latest[agent] = row
        selected = list(latest.values())
        tasks = {r['task'] for r in selected}
        if len(tasks) != 1:
            raise ValueError(f'{key}: run contains multiple tasks; cannot allocate run tokens')
        votes = []
        for row in selected:
            answer, reward = row.get('answer'), row.get('reward')
            if canonical(answer) and (not isinstance(reward, (int, float)) or not math.isfinite(reward)):
                raise ValueError(f'{key}: answer has no finite reward')
            votes.append((answer, bool(canonical(answer) and reward >= threshold)))
        token = selected[0].get('tokens') or {}
        output, inp = token.get('output'), token.get('total_input')
        new = selected[0].get('_new_prefill')
        runs.append({'task': next(iter(tasks)), 'votes': votes,
                     'output': output, 'total': inp + output if inp is not None and output is not None else None,
                     'unique': new + output if new is not None and output is not None else None,
                     'latency': selected[0].get('latency_s')})
    return runs


def score(team_rows: list[dict], solo_rows: list[dict], serial_rows: list[dict] | None = None,
          *, size: int = 4, seed: int = 0, threshold: float = 1.0) -> dict:
    if size < 1:
        raise ValueError('team size must be positive')
    team, solo, serial = (_runs(rows or [], threshold) for rows in (team_rows, solo_rows, serial_rows))
    if any(len(r['votes']) != 1 for r in solo + serial):
        raise ValueError('solo and serial runs must each contain one agent')
    groups = []
    for runs in (team, solo, serial):
        grouped = defaultdict(list)
        for run in runs:
            grouped[run['task']].append(run)
        groups.append(grouped)
    teams, solos, serials = groups
    tasks = sorted(teams.keys() & solos.keys())
    if not tasks:
        raise ValueError('no matched team and solo tasks')
    # A missing cost in any solo rollout invalidates c1 for that axis.
    axes = {}
    for axis in ('output', 'total', 'unique'):
        pool = [r for task in tasks for r in solos[task]]
        answered = sum(bool(canonical(r['votes'][0][0])) for r in pool)
        complete = all(r[axis] is not None for r in pool)
        c1 = sum(r[axis] for r in pool) / answered if answered and complete else None
        eligible = [task for task in tasks if all(r[axis] is not None for r in teams[task])]
        nb = (statistics.fmean(statistics.fmean(r[axis] for r in teams[t]) / c1 for t in eligible)
              if c1 and eligible else None)
        axes[axis] = {'c1': c1, 'n_B': nb, 'tasks': len(eligible) if c1 else 0,
                      'missing_team_tasks': sorted(set(tasks) - set(eligible)),
                      'missing_solo_rollouts': sum(r[axis] is None for r in pool)}
    nb = axes['output']['n_B']
    if nb is None:
        raise ValueError('cannot compute output budget: no answers, zero cost, or missing token telemetry')
    tasks = [t for t in tasks if all(r['output'] is not None for r in teams[t])]
    details = []
    for task in tasks:
        pool = [r['votes'][0] for r in solos[task]]
        m = len(pool)
        y = statistics.fmean(vote_score(r['votes']) for r in teams[task])
        v1 = statistics.fmean(float(v[1]) for v in pool)
        vote = lambda n, pool=pool: vote_at(pool, n, seed=seed)
        latencies = [r['latency'] for r in solos[task]]
        team_latencies = [r['latency'] for r in teams[task]]
        details.append({'task': task, 'm': m, 'n_B': statistics.fmean(r['output'] for r in teams[task]) / axes['output']['c1'],
                        'team': y, 'v1': v1, 'vote_N': vote(min(size, m)),
                        'vote_n_B': interpolate(nb, m, vote),
                        'pass_n_B': interpolate(nb, m, lambda n, m=m, pool=pool: pass_at(m, sum(v[1] for v in pool), n)),
                        'capped': nb > m, 'team_latency': statistics.fmean(team_latencies) if all(x is not None for x in team_latencies) else None,
                        'solo_latency': statistics.fmean(latencies) if all(x is not None for x in latencies) else None,
                        'straggler_latency': interpolate(nb, m, lambda n, latencies=latencies: straggler(latencies, n)) if all(x is not None for x in latencies) else None})
    tests = {name: paired([d['team'] - d[name] for d in details], seed) for name in ('v1', 'vote_n_B', 'pass_n_B')}
    level = 0
    for i, name in enumerate(('v1', 'vote_n_B', 'pass_n_B'), 1):
        if i == 3 and any(d['capped'] for d in details):
            break
        if tests[name]['delta'] > 0 and tests[name]['p_one_sided'] < .025:
            level = i
        else:
            break
    def mean(key):
        return statistics.fmean(d[key] for d in details)
    def latency_summary(key):
        values = ([r['latency'] for d in details for r in (teams if key == 'team_latency' else solos)[d['task']] if r['latency'] is not None]
                  if key != 'straggler_latency' else [d[key] for d in details if d[key] is not None])
        return {'mean': statistics.fmean(values), 'median': statistics.median(values), 'tasks': len(values)} if values else None
    result = {'tasks': len(details), 'axes': axes, 'team': mean('team'), 'v1': mean('v1'),
              'vote_N': mean('vote_N'), 'vote_n_B': mean('vote_n_B'), 'pass_n_B': mean('pass_n_B'),
              'level': level, 'level_3_gradable': not any(d['capped'] for d in details),
              'tests': tests, 'latency': {k: latency_summary(k) for k in ('team_latency', 'solo_latency', 'straggler_latency')},
              'per_task': details, 'unmatched_team_tasks': sorted(teams.keys() - solos.keys()),
              'unmatched_solo_tasks': sorted(solos.keys() - teams.keys())}
    paired_serial = [d for d in details if d['task'] in serials]
    if paired_serial:
        s = [statistics.fmean(vote_score(r['votes']) for r in serials[d['task']]) for d in paired_serial]
        sl = [statistics.fmean(r['latency'] for r in serials[d['task']]) for d in paired_serial if all(r['latency'] is not None for r in serials[d['task']]) and d['team_latency'] is not None]
        tl = [d['team_latency'] for d in paired_serial if all(r['latency'] is not None for r in serials[d['task']]) and d['team_latency'] is not None]
        costs = [r['output'] for d in paired_serial for r in serials[d['task']]]
        result['serial'] = {'tasks': len(s), 'accuracy': statistics.fmean(s), 'output_tokens_mean': statistics.fmean(costs) if all(x is not None for x in costs) else None,
                            'accuracy_delta_vs_team': paired([x - d['team'] for x, d in zip(s, paired_serial, strict=True)], seed),
                            'latency_mean': statistics.fmean(sl) if sl else None, 'latency_median': statistics.median(sl) if sl else None,
                            'latency_speedup': statistics.fmean(sl) / statistics.fmean(tl) if sl and statistics.fmean(tl) else None}
    return result
