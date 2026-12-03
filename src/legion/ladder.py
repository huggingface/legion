"""Equal-budget, paired task-level comparisons over Legion export evidence."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import re
import statistics
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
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
    text = (answer or '').strip()
    # Unwrap only a balanced wrapper around the entire expression, repeatedly.
    while True:
        old = text
        text = text.rstrip('.').strip()
        if text.startswith('$') and text.endswith('$') and len(text) > 1:
            # An escaped dollar is content, not a math delimiter.
            inner = text[1:-1]
            if not re.search(r'(?<!\\)\$', inner):
                text = inner.strip()
        wrapper = re.match(r'^\\(?:boxed|text)\s*\{', text)
        if wrapper:
            depth = 0
            for i in range(wrapper.end() - 1, len(text)):
                if text[i] == '{' and (i == 0 or text[i - 1] != '\\'):
                    depth += 1
                elif text[i] == '}' and (i == 0 or text[i - 1] != '\\'):
                    depth -= 1
                    if depth == 0:
                        if i == len(text) - 1:
                            text = text[wrapper.end():i].strip()
                        break
        if text == old:
            break
    text = text.replace('\\left', '').replace('\\right', '')
    text = re.sub(r'\\(?:dfrac|tfrac)', r'\\frac', text)
    text = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', text)
    frac = re.fullmatch(r'([+-]?)\s*\\frac\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?\d+)\s*\}', text)
    if frac:
        numerator = int(frac.group(2)) * (-1 if frac.group(1) == '-' else 1)
        text = f'{numerator}/{frac.group(3)}'
    text = re.sub(r'(?<=\d)\s*/\s*(?=[+-]?\d)', '/', text)
    try:
        if re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+|\d+/[+-]?\d+)', text):
            return str(Fraction(text))
    except (ValueError, ZeroDivisionError):
        pass
    return re.sub(r'\s+', ' ', text)


def _validate_votes(votes: list[tuple[str | None, bool]]) -> None:
    correct = {}
    for answer, value in votes:
        key = canonical(answer)
        if key and key in correct and correct[key] != value:
            raise ValueError(f'inconsistent rewards for identical answer {key!r}')
        if key:
            correct[key] = value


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
    _validate_votes(votes)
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


def _beta_fraction(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta, via the continued fraction."""
    def cf(a, b, x):
        qab, qap, qam = a + b, a + 1, a - 1
        c, d = 1.0, 1.0 - qab * x / qap
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        h = d
        for m in range(1, 501):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1 + aa * d
            c = 1 + aa / c
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d
            c = 1 + aa / c
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = c if abs(c) > 1e-300 else 1e-300
            delta = d * c
            h *= delta
            if abs(delta - 1) < 1e-14:
                break
        return h
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    factor = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                      + a * math.log(x) + b * math.log1p(-x))
    return (factor * cf(a, b, x) / a if x < (a + 1) / (a + b + 2)
            else 1 - factor * cf(b, a, 1 - x) / b)


def paired(differences: list[float], seed: int = 0, draws: int = 10000) -> dict:
    n = len(differences)
    if not n:
        raise ValueError('paired test needs at least one task')
    if any(type(d) not in (int, float) or not math.isfinite(d) for d in differences):
        raise ValueError('paired differences must be finite numbers')
    if type(draws) is not int or draws < 1:
        raise ValueError('paired draws must be a positive integer')
    mean = statistics.fmean(differences)
    se = statistics.stdev(differences) / math.sqrt(n) if n > 1 else None
    scale = max(abs(d) for d in differences)
    if se is not None and se > 1e-12 * scale:
        t = mean / se
        x = (n - 1) / (n - 1 + t * t)
        tail = .5 * _beta_fraction((n - 1) / 2, .5, x) if x < 1 else .5
        p = tail if t >= 0 else 1 - tail
    else:
        se = 0.0 if n > 1 else None
        p = .5 ** n if n > 1 and mean > 0 else 1.0
    ci = None
    if n > 1:
        rng = random.Random(seed)
        samples = sorted(statistics.fmean(rng.choices(differences, k=n)) for _ in range(draws))
        ci = [samples[int(.025 * (draws - 1))], samples[int(.975 * (draws - 1))]]
    return {'delta': mean, 'se': se, 'p_one_sided': p, 'ci95': ci}


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sweep_sources(root: Path) -> list[export.Source]:
    """Fail closed on incomplete or malformed sweep cells before reading any attempts."""
    index = root / 'rows.jsonl'
    if index.is_symlink():
        raise ValueError(f'{index}: symlink is not allowed')
    sources = []
    for number, line in enumerate(index.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f'{index}:{number}: invalid JSON') from exc
        if not isinstance(row, dict) or not isinstance(row.get('attempts'), list) or not all(
                isinstance(a, dict) for a in row['attempts']):
            raise ValueError(f'{index}:{number}: malformed sweep row')
        selected = row.get('selected_attempt')
        if not isinstance(row.get('status'), str) or not row.get('status'):
            raise ValueError(f'{index}:{number}: missing sweep status')
        if row.get('status') in export.UNSETTLED or not isinstance(selected, str) or not selected:
            raise ValueError(f'{index}:{number}: unsettled or unselected sweep cell')
        matches = [a for a in row['attempts'] if a.get('run') == selected]
        if len(matches) != 1:
            raise ValueError(f'{index}:{number}: selected attempt missing or duplicated')
        attempt = matches[0]
        if not isinstance(attempt.get('status'), str) or not attempt.get('status'):
            raise ValueError(f'{index}:{number}: missing attempt status')
        if attempt.get('status') in export.UNSETTLED:
            raise ValueError(f'{index}:{number}: unsettled selected attempt')
        directory = export.safe_dir(root, selected)
        if directory is None:
            raise ValueError(f'{index}:{number}: selected attempt path is missing or unsafe')
        name = attempt.get('attempt_id')
        if not isinstance(name, str) or not name:
            raise ValueError(f'{index}:{number}: missing attempt ID')
        sources.append(export.Source(export.check_name(name), run_dir=directory,
                                     selected=True, status=attempt.get('status')))
    if not sources:
        raise ValueError(f'{index}: no selected sweep cells')
    return sources


def load_paths(paths: list[Path], *, threshold: float = 1.0, selector_artifacts: list[str] | None = None) -> list[dict]:
    """Load exports and raw runs, rejecting overlapping inputs."""
    rows = []
    seen = set()
    for path in paths:
        path = path.resolve()
        index = path if path.name == 'index.jsonl' else path / 'index.jsonl'
        if index.is_file():
            batch = _read_index(index, selector_artifacts=selector_artifacts)
        elif path.is_dir() and (path.parent / 'index.jsonl').is_file():
            batch = _read_index(path.parent / 'index.jsonl', path.name, selector_artifacts=selector_artifacts)
        elif not (path / 'rows.jsonl').is_file() and (results._bundle(path) or
                len([p for p in path.glob('.legion/*/run.json') if results._bundle(p.parent)]) == 1):
            batch = _local_rows(path, threshold=threshold, selector_artifacts=selector_artifacts)
        else:
            sources = _sweep_sources(path) if (path / 'rows.jsonl').is_file() else export.local_sources(path)
            batch = []
            for source in sources:
                if source.selected is False:
                    continue
                if source.status in export.UNSETTLED:
                    raise ValueError(f'{source.name}: unsettled attempt')
                if source.run_dir is not None:
                    batch.extend(_local_rows(source.run_dir, threshold=threshold, selector_artifacts=selector_artifacts))
                else:
                    with tempfile.TemporaryDirectory() as tmp:
                        out = Path(tmp) / 'export'
                        export.export([source], out, export.Secrets(shell=False))
                        part = _read_index(out / 'index.jsonl', selector_artifacts=selector_artifacts)
                        for row in part:
                            row['_source'] = str(path)
                        batch.extend(part)
        keys = {(r['_source'], r['job']) for r in batch}
        if keys & seen:
            raise ValueError(f'{path}: duplicate or overlapping runs')
        seen.update(keys)
        rows.extend(batch)
    return rows


def _number(value, name):
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
        raise ValueError(f'{name}: expected a finite non-negative number')
    return value


def _local_rows(path: Path, *, threshold: float = 1.0, selector_artifacts: list[str] | None = None) -> list[dict]:
    run = results.load(path)
    if not run.outcome.completed or run.run_reasons or not run.agents:
        raise ValueError(f'{path}: incomplete or failed run: {run.reasons}')
    summary = results.majority_vote([run], by='run', threshold=threshold)
    if selector_artifacts is not None:
        # Selection can use a proof or trajectory even when voting has no extracted answer.
        from legion.selector import extract
        from legion.selector_config import from_run
    if any(group.reason for group in summary.votes) and not (selector_artifacts is not None and all(
            not group.reason or re.fullmatch(r'\d+ of \d+ voters are correct but have no answer: check the answer sources \(--answer\)', group.reason)
            for group in summary.votes)):
        raise ValueError(f'{path}: unscored run: ' + '; '.join(g.reason for g in summary.votes if g.reason))
    derived, new = None, None
    has_removed = False
    if run.compute == 'local':
        doc = json.loads((run.root / 'run.json').read_text())
        has_removed = bool(doc.get('removed_agents'))
        types = (doc.get('spec') or {}).get('types') or {}
        agent_types = {a.get('name'): a.get('type') for a in doc.get('agents', [])}
        summaries = []
        for agent in run.agents:
            home = run.root / 'agents' / '_harbor' / agent.name / 'pi'
            sessions = home / 'sessions'
            if not sessions.is_dir():
                break
            config = ((types.get(agent_types.get(agent.name)) or {}).get('harbor') or {}).get('config') or {}
            harness = config.get('harness') or 'pi'
            patterns = {'pi': '*.jsonl', 'codex': '**/rollout-*.jsonl', 'claude-code': 'projects/**/*.jsonl'}
            if harness not in patterns:
                break
            item = latency_module.summarize(agent.name, harness, sessions, patterns[harness])
            event = run.root / 'events' / f'{agent.name}.jsonl'
            item[0]['parent'] = latency_module.parent_of(event) if event.is_file() else None
            summaries.append(item)
        boards = [run.root / e.path for e in run.exports if e.path.name == 'board.jsonl']
        if (not has_removed and len(summaries) == len(run.agents) and not any(x[0].get('skipped') or not x[0].get('sources') for x in summaries)
                and (len(run.agents) == 1 or len(boards) == 1)):
            calls = [r for group in summaries for r in group[1:] if r.get('type') == 'call']
            if calls and all(_number(r.get('new'), 'prefill') is not None for r in calls):
                new = sum(r['new'] for r in calls)
            if len(run.agents) == 1 or len(boards) == 1:
                board = latency_module.Board(boards[0] if boards else None)
                if not board.skipped:
                    derived = latency_module.derive(summaries, board)['latency_s']
    # A run may also carry the same complete derived files as an export job.
    meta_path, record = run.root / 'latency.json', run.root / 'latency.jsonl'
    if not has_removed and meta_path.is_file() and record.is_file():
        meta, lines = json.loads(meta_path.read_text()), _rows(record)
        if not isinstance(meta, dict):
            raise ValueError(f'{meta_path}: latency metadata must be an object')
        headers = [line for line in lines if line.get('format') == latency_module.FORMAT]
        complete = (headers and {a.name for a in run.agents} == {h.get('agent') for h in headers}
                    and all(h.get('sources') and not h.get('skipped') for h in headers)
                    and not any(meta.get(k) for k in ('missing_sessions', 'skipped', 'error'))
                    and (len(run.agents) == 1 or meta.get('board') is True))
        if complete:
            calls = [r for r in lines if r.get('type') == 'call']
            if calls and all(_number(r.get('new'), 'prefill') is not None for r in calls):
                new = sum(r['new'] for r in calls)
            derived = _number(meta.get('latency_s'), 'latency')
    rows = []
    for group in summary.votes:
        for vote in group.votes:
            agent = run.agent(vote.agent)
            candidate = None
            if selector_artifacts is not None:
                config = from_run(run, agent.name)
                trial = export.safe_dir(run.root, agent.trials[-1].result_path.parent)
                sessions = (export.safe_dir(run.root, Path('agents') / '_harbor' / agent.name / 'pi' / 'sessions')
                            if run.compute == 'local' else None)
                if trial:
                    candidate = extract(trial, vote.answer, selector_artifacts, sessions=sessions)
                else:
                    candidate = (vote.answer.strip() or None, None) if vote.answer else (None, None)
            rows.append({'_source': str(run.root), 'job': run.attempt_id,
                         'task': group.task, 'trial': vote.trial, 'agent': vote.agent,
                         'answer': vote.answer, 'reward': vote.reward,
                         'run_outcome': run.outcome.value, 'agent_outcome': vote.outcome.value,
                         'exception_type': None, 'tokens': run.tokens.model_dump() if run.tokens else None,
                         'agent_tokens': agent.tokens.model_dump() if agent.tokens else None,
                         'latency_s': derived, '_new_prefill': new, **({'_candidate': candidate, '_selector_config': config} if selector_artifacts is not None else {})})
    return rows


def _read_index(index: Path, job: str | None = None, *, selector_artifacts: list[str] | None = None) -> list[dict]:
    rows = [r for r in _rows(index) if (job is None or r.get('job') == job)
            and r.get('selected') is not False]
    if job is not None and not rows:
        raise ValueError(f'{index}: no selected rows for job {job}')
    cache = {}
    if selector_artifacts is not None:
        from legion.selector import extract  # Only selection needs candidate evidence.
    for row in rows:
        name = row.get('job')
        if not isinstance(name, str) or not export.NAME.fullmatch(name) or name in ('.', '..'):
            raise ValueError(f'{index}: invalid job name')
        if row.get('status') in export.UNSETTLED:
            raise ValueError(f'{name}: unsettled attempt')
        if name not in cache:
            folder = index.parent / name
            meta_path, summary_path = folder / 'latency.json', folder / 'latency.jsonl'
            meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
            if not isinstance(meta, dict):
                raise ValueError(f'{meta_path}: latency metadata must be an object')
            lines = _rows(summary_path) if summary_path.is_file() else []
            headers = [line for line in lines if line.get('format') == latency_module.FORMAT]
            agents = {r.get('agent') for r in rows if r.get('job') == name and r.get('agent')}
            header_agents = {h.get('agent') for h in headers}
            complete = bool(meta and headers and (len(header_agents) == 1 or meta.get('board') is True)
                            and agents == header_agents
                            and all(h.get('sources') and not h.get('skipped') for h in headers)
                            and not any(meta.get(k) for k in ('missing_sessions', 'skipped', 'error')))
            calls = [line for line in lines if line.get('type') == 'call']
            new = sum(_number(line.get('new'), 'prefill') for line in calls) if complete and calls and all(
                _number(line.get('new'), 'prefill') is not None for line in calls) else None
            valid_latency = complete and bool(meta) and (len(agents) == 1 or meta.get('board') is True)
            cache[name] = (new, valid_latency)
        row['_new_prefill'] = cache[name][0]
        if not cache[name][1]:
            row['latency_s'] = None
        row['_source'] = str(index.resolve())
        if selector_artifacts is not None:
            trial = export.safe_dir(index.parent / name, row.get('trial') or '')
            row['_candidate'] = extract(trial, row.get('answer'), selector_artifacts) if trial else ((row.get('answer') or '').strip() or None, None)
            row['_selector_config'] = row.get('selector_config')
    return rows


def _runs(rows: list[dict], threshold: float, *, selection: bool = False) -> list[dict]:
    jobs = defaultdict(list)
    for row in rows:
        if row.get('selected') is False:
            continue
        if row.get('status') in export.UNSETTLED:
            raise ValueError(f"{row.get('job')}: unsettled attempt")
        if not row.get('agent') or not row.get('trial'):
            raise ValueError(f"{row.get('job')}: rollout lacks agent or trial evidence")
        jobs[(row['_source'], row['job'])].append(row)
    runs = []
    for key, entries in jobs.items():
        latest = {}
        for row in entries:
            agent = row['agent']
            if agent not in latest or export.trial_order(row['trial']) > export.trial_order(latest[agent]['trial']):
                latest[agent] = row
        selected = list(latest.values())
        if any(not r.get('task') for r in selected):
            raise ValueError(f'{key}: missing task evidence')
        tasks = {r['task'] for r in selected}
        if len(tasks) != 1:
            raise ValueError(f'{key}: run contains multiple tasks; cannot allocate run tokens')
        votes = []
        for row in selected:
            if row.get('run_outcome') not in (None, 'completed') or row.get('agent_outcome') not in (None, 'completed') or row.get('exception_type'):
                raise ValueError(f'{key}: infrastructure failure')
            answer, reward = row.get('answer'), row.get('reward')
            if type(reward) not in (int, float) or not math.isfinite(reward):
                raise ValueError(f'{key}: trial has no finite reward')
            if not selection and reward >= threshold and not canonical(answer):
                raise ValueError(f'{key}: correct trial has no answer')
            votes.append((answer, reward >= threshold))
        token = selected[0].get('tokens') or {}
        output, inp = (_number(token.get(k), k) for k in ('output', 'total_input'))
        new = _number(selected[0].get('_new_prefill'), 'prefill')
        latency = _number(selected[0].get('latency_s'), 'latency')
        runs.append({'task': next(iter(tasks)), 'votes': votes,
                     'output': output, 'total': inp + output if inp is not None and output is not None else None,
                     'unique': new + output if new is not None and output is not None else None,
                     'latency': latency, **({'candidate': selected[0].get('_candidate'),
                     'identity': (str(selected[0].get('run') or key[1]), str(selected[0]['trial']), str(selected[0]['agent']), str(key[0]))}
                    if selection else {})})
    return runs


def score(team_rows: list[dict], solo_rows: list[dict], serial_rows: list[dict] | None = None,
          *, size: int = 4, seed: int = 0, threshold: float = 1.0, selector: dict | None = None) -> dict:
    if type(size) is not int or size < 1:
        raise ValueError('team size must be positive')
    if type(threshold) not in (int, float) or not math.isfinite(threshold):
        raise ValueError('threshold must be finite')
    team, solo, serial = (_runs(rows or [], threshold, selection=selector is not None) for rows in (team_rows, solo_rows, serial_rows))
    if any(len(r['votes']) != 1 for r in solo + serial):
        raise ValueError('solo and serial runs must each contain one agent')
    groups = []
    for runs in (team, solo, serial):
        grouped = defaultdict(list)
        for run in runs:
            grouped[run['task']].append(run)
        groups.append(grouped)
    teams, solos, serials = groups
    if selector is not None:
        for task in teams.keys() | solos.keys() | serials.keys():
            runs = teams.get(task, []) + solos.get(task, []) + serials.get(task, [])
            answerless = not any(canonical(answer) for run in runs for answer, _ in run['votes'])
            for run in runs:
                votes = []
                for i, (answer, correct) in enumerate(run['votes']):
                    if not canonical(answer):
                        if answerless:
                            answer = f"__missing_{run['identity']}_{i}"
                        elif correct:
                            raise ValueError(f"{run['identity']}: correct trial has no answer")
                    votes.append((answer, correct))
                run['votes'] = votes
    tasks = sorted(teams.keys() & solos.keys())
    if not tasks:
        raise ValueError('no matched team and solo tasks')
    # A missing cost in any solo rollout invalidates c1 for that axis.
    axes = {}
    for axis in ('output', 'total', 'unique'):
        eligible = [task for task in tasks if all(r[axis] is not None for r in teams[task])]
        pool = [r for task in eligible for r in solos[task]]
        complete = bool(pool) and all(r[axis] is not None for r in pool)
        c1 = statistics.fmean(statistics.fmean(r[axis] for r in solos[t]) for t in eligible) if complete else None
        nb = (statistics.fmean(statistics.fmean(r[axis] for r in teams[t]) / c1 for t in eligible)
              if c1 and eligible else None)
        axes[axis] = {'c1': c1, 'n_B': nb, 'tasks': len(eligible) if c1 else 0,
                      'missing_team_tasks': sorted(set(tasks) - set(eligible)),
                      'missing_solo_rollouts': sum(r[axis] is None for r in pool)}
    nb = axes['output']['n_B']
    if nb is None or nb <= 0:
        raise ValueError('cannot compute output budget: zero cost or missing token telemetry')
    tasks = [t for t in tasks if all(r['output'] is not None for r in teams[t])]
    details = []
    for task in tasks:
        all_votes = [r['votes'][0] for r in solos[task]]
        _validate_votes(all_votes + [v for r in teams[task] for v in r['votes']]
                        + [v for r in serials.get(task, ()) for v in r['votes']])
        pool = all_votes
        m = len(pool)
        y = statistics.fmean(vote_score(r['votes']) for r in teams[task])
        v1 = statistics.fmean(float(v[1]) for v in all_votes)
        task_seed = int.from_bytes(hashlib.sha256(f'{seed}:{task}'.encode()).digest()[:8], 'big')
        vote = lambda n, pool=pool, task_seed=task_seed: vote_at(pool, n, seed=task_seed)
        latencies = [r['latency'] for r in solos[task]]
        team_latencies = [r['latency'] for r in teams[task]]
        parallel = (interpolate(nb, m, lambda n, latencies=latencies: straggler(latencies, n))
                    if m and all(x is not None for x in latencies) else None)
        details.append({'task': task, 'm': m, 'rollouts': len(all_votes),
                        'task_n_B': statistics.fmean(r['output'] for r in teams[task]) / axes['output']['c1'],
                        'team': y, 'v1': v1,
                        'vote_N': vote_at(all_votes, size, seed=task_seed) if size <= len(all_votes) else None,
                        'vote_n_B': interpolate(nb, m, vote) if m else 0.0,
                        'pass_n_B': interpolate(nb, m, lambda n, m=m, pool=pool: pass_at(m, sum(v[1] for v in pool), n)) if m else 0.0,
                        'capped': nb > m, 'team_latency': statistics.fmean(team_latencies) if all(x is not None for x in team_latencies) else None,
                        'solo_latency': statistics.fmean(latencies) if all(x is not None for x in latencies) else None,
                        'straggler_latency': parallel, 'straggler_capped': parallel is not None and nb > m})
    tests = {name: paired([d['team'] - d[name] for d in details], seed) for name in ('v1', 'vote_n_B', 'pass_n_B')}
    capped = any(d['capped'] for d in details)
    level = 0
    for i, name in enumerate(('v1', 'vote_n_B', 'pass_n_B'), 1):
        if i >= 2 and capped:
            break
        if tests[name]['delta'] > 0 and tests[name]['p_one_sided'] < .025:
            level = i
        else:
            break
    def mean(key):
        return statistics.fmean(d[key] for d in details)
    def latency_summary(key):
        values = [d[key] for d in details if d[key] is not None]
        return {'mean': statistics.fmean(values), 'median': statistics.median(values), 'tasks': len(values)} if values else None
    result = {'tasks': len(details), 'axes': axes, 'team': mean('team'), 'v1': mean('v1'),
              'vote_N': mean('vote_N') if all(d['vote_N'] is not None for d in details) else None,
              'vote_n_B': mean('vote_n_B'), 'pass_n_B': mean('pass_n_B'),
              'level': level, 'level_2_gradable': not capped, 'level_3_gradable': not capped,
              'tests': tests, 'latency': {k: latency_summary(k) for k in ('team_latency', 'solo_latency', 'straggler_latency')},
              'per_task': details, 'unmatched_team_tasks': sorted(teams.keys() - solos.keys()),
              'unmatched_solo_tasks': sorted(solos.keys() - teams.keys())}
    if result['latency']['straggler_latency'] is not None:
        result['latency']['straggler_latency']['capped'] = any(d['straggler_capped'] for d in details)
    paired_serial = [d for d in details if d['task'] in serials]
    if paired_serial:
        s = [statistics.fmean(vote_score(r['votes']) for r in serials[d['task']]) for d in paired_serial]
        sl = [statistics.fmean(r['latency'] for r in serials[d['task']]) for d in paired_serial if all(r['latency'] is not None for r in serials[d['task']]) and d['team_latency'] is not None]
        tl = [d['team_latency'] for d in paired_serial if all(r['latency'] is not None for r in serials[d['task']]) and d['team_latency'] is not None]
        costs = [statistics.fmean(r['output'] for r in serials[d['task']]) for d in paired_serial if all(r['output'] is not None for r in serials[d['task']])]
        costs_complete = len(costs) == len(paired_serial)
        result['serial'] = {'tasks': len(s), 'accuracy': statistics.fmean(s), 'output_tokens_mean': statistics.fmean(costs) if costs_complete else None,
                            'accuracy_delta_vs_team': paired([x - d['team'] for x, d in zip(s, paired_serial, strict=True)], seed),
                            'latency_mean': statistics.fmean(sl) if sl else None, 'latency_median': statistics.median(sl) if sl else None,
                            'latency_speedup': statistics.fmean(sl) / statistics.fmean(tl) if sl and statistics.fmean(tl) else None}
    elif serial_rows is not None:
        result['serial'] = {'tasks': 0, 'status': 'no matched serial tasks'}
    if selector is not None:
        from legion.selector import select  # Selection is opt-in and may call a model server.
        result['selector'] = select(solos, details, nb, size=size, seed=seed, **selector)
    return result
