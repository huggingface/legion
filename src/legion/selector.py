"""Opt-in, cached model selection over verified solo trajectories."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import statistics
import time
from pathlib import Path

import httpx

from legion import export

MAX_TEXT = 12000
DRAWS = 16


def extract(trial: Path, answer: str | None, artifacts: list[str], *, sessions: Path | None = None) -> tuple[str | None, str | None]:
    """Read only files inside the trial; paths beginning / refer to container artifacts."""
    candidate = None
    for name in [*artifacts, 'artifacts/app/answer.txt']:
        relative = name.lstrip('/')
        options = [relative, 'artifacts/' + relative] if not relative.startswith('artifacts/') else [relative]
        for option in options:
            file = export.safe_file(trial, option)
            if file and (content := file.read_text(errors='replace').strip()):
                candidate = content
                break
        if candidate:
            break
    candidate = candidate or answer
    problem = None
    trajectories = sorted(trial.glob('steps/*/agent/trajectory.json')) + [trial / 'agent/trajectory.json']
    for path in trajectories:
        safe = export.safe_file(trial, str(path.relative_to(trial)))
        if not safe:
            continue
        try:
            steps = json.loads(safe.read_text()).get('steps', [])
        except (ValueError, AttributeError):
            continue
        for step in steps:
            message = step.get('message')
            if isinstance(message, str) and message.strip() and step.get('source') == 'user' and not problem:
                problem = message
        agent_messages = [s.get('message') for s in steps if s.get('source') == 'agent'
                          and isinstance(s.get('message'), str) and s['message'].strip()]
        if agent_messages and not candidate:
            candidate = agent_messages[-1]
    # Raw local Pi sessions may exist even when Harbor did not write an ATIF trajectory.
    session_candidate = None
    for root in (sessions, trial / 'agent/pi/sessions'):
        if root is None or not root.is_dir() or root.is_symlink():
            continue
        for path in sorted(root.glob('*.jsonl')):
            safe = export.safe_file(root, path.name)
            if not safe:
                continue
            for line in safe.read_text(errors='replace').splitlines():
                try:
                    message = json.loads(line).get('message') or {}
                except (ValueError, AttributeError):
                    continue
                content = message.get('content')
                if isinstance(content, list):
                    content = '\n'.join(part.get('text', '') for part in content
                                        if isinstance(part, dict) and part.get('type') == 'text')
                if isinstance(content, str) and content.strip():
                    if message.get('role') == 'user' and not problem:
                        problem = content
                    if message.get('role') == 'assistant':
                        session_candidate = content
    candidate = candidate or session_candidate
    return (candidate[:MAX_TEXT] if candidate else None, problem[:MAX_TEXT] if problem else None)


def select(solos: dict, details: list[dict], nb: float, *, size: int, seed: int,
           model: str, url: str | None = None, api_key_env: str | None = None,
           cache: Path | None = None, draws: int = DRAWS) -> dict:
    if draws < 1:
        raise ValueError('selector draws must be positive')
    base = (url or os.environ.get('OPENAI_BASE_URL') or 'https://api.openai.com/v1').rstrip('/')
    key = os.environ.get(api_key_env, '') if api_key_env else ''
    if api_key_env and api_key_env not in os.environ:
        raise ValueError(f'selector API key environment variable {api_key_env} is not set')
    saved = {}
    if cache and cache.exists():
        for line in cache.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                saved[record['key']] = record['value']
    for detail in details:
        if any(not r.get('candidate') or not r['candidate'][0] for r in solos[detail['task']]):
            raise ValueError(f"{detail['task']}: missing candidate text; use --selector-artifact or provide answers/trajectories")
    calls = []
    task_results = []
    headers = {'Authorization': f'Bearer {key}'} if key else {}
    with httpx.Client(timeout=120, headers=headers) as client:
        for detail in details:
            task = detail['task']
            pool = solos[task]
            m = len(pool)
            budget = max(1.0, min(float(m), nb))
            sizes = {math.floor(budget), math.ceil(budget)}
            if size <= m:
                sizes.add(size)
            values = {}
            for n in sorted(sizes):
                rng = random.Random(int.from_bytes(hashlib.sha256(f'{seed}:{task}:{n}'.encode()).digest()[:8], 'big'))
                outcomes = []
                for draw in range(draws):
                    candidates = rng.sample(pool, n)
                    rng.shuffle(candidates)
                    problem = next((r['candidate'][1] for r in candidates if r['candidate'][1]), None)
                    prompt = (f'Problem:\n{problem}\n\n' if problem else '') + '\n\n'.join(
                        f'Candidate {i}:\n{r["candidate"][0][:max(1, MAX_TEXT // n)]}' for i, r in enumerate(candidates, 1))
                    messages = [{'role': 'system', 'content': 'Compare the candidates for correctness and quality. Return only the number of the best candidate, with no other text.'},
                                {'role': 'user', 'content': prompt}]
                    identity = {'model': model, 'url': base, 'messages': messages, 'task': task,
                                'size': n, 'draw': draw, 'seed': seed}
                    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                    if digest in saved:
                        result = saved[digest]
                    else:
                        result = {'index': None, 'prompt_tokens': 0, 'completion_tokens': 0, 'latency_s': 0, 'calls': 0, 'usage': []}
                        for _ in range(2):
                            started = time.monotonic()
                            response = client.post(base + '/chat/completions', json={'model': model, 'messages': messages, 'temperature': 0})
                            response.raise_for_status()
                            result['latency_s'] += time.monotonic() - started
                            body = response.json()
                            usage = body.get('usage') or {}
                            result['prompt_tokens'] += usage.get('prompt_tokens', 0)
                            result['completion_tokens'] += usage.get('completion_tokens', 0)
                            result['calls'] += 1
                            result['usage'].append({'prompt_tokens': usage.get('prompt_tokens'),
                                                    'completion_tokens': usage.get('completion_tokens')})
                            text = body['choices'][0]['message'].get('content') or ''
                            if re.fullmatch(r'\s*\d+\s*', text) and 1 <= int(text) <= n:
                                result['index'] = int(text)
                                break
                        if cache:
                            cache.parent.mkdir(parents=True, exist_ok=True)
                            with cache.open('a') as f:
                                f.write(json.dumps({'key': digest, 'value': result}) + '\n')
                    calls.append(result)
                    index = result['index']
                    latency = max(r['latency'] for r in candidates) + result['latency_s'] if all(r['latency'] is not None for r in candidates) else None
                    outcomes.append({'correct': float(candidates[index - 1]['votes'][0][1]) if index is not None else None,
                                     'latency': latency})
                scored = [x['correct'] for x in outcomes if x['correct'] is not None]
                latencies = [x['latency'] for x in outcomes if x['correct'] is not None and x['latency'] is not None]
                values[n] = {'accuracy': statistics.fmean(scored) if scored else None,
                             'scored': len(scored), 'unscored': draws - len(scored),
                             'latency': statistics.fmean(latencies) if latencies else None}
            lo, hi = math.floor(budget), math.ceil(budget)
            def blend(field, values=values, lo=lo, hi=hi, budget=budget):
                a, b = values[lo][field], values[hi][field]
                return a * (hi - budget) + b * (budget - lo) if lo != hi and a is not None and b is not None else (a if lo == hi else None)
            task_results.append({'task': task, 'select_N': values.get(size),
                                 'select_n_B': {'accuracy': blend('accuracy'), 'latency': blend('latency'),
                                                'capped': nb > m}, 'draws_by_size': values})
    def summary(name):
        vals = [x[name]['accuracy'] for x in task_results if x[name] and x[name]['accuracy'] is not None]
        rng = random.Random(seed)
        samples = sorted(statistics.fmean(rng.choices(vals, k=len(vals))) for _ in range(10000)) if len(vals) > 1 else []
        return {'mean': statistics.fmean(vals) if vals else None, 'ci95': [samples[249], samples[9749]] if samples else None, 'tasks': len(vals)}
    def telemetry(field):
        vals = [usage[field] for r in calls for usage in r.get('usage', []) if usage[field] is not None]
        return {'mean': statistics.fmean(vals), 'median': statistics.median(vals)} if vals else None
    def latency_summary(name):
        vals = [x[name]['latency'] for x in task_results if x[name] and x[name]['latency'] is not None]
        return {'mean': statistics.fmean(vals), 'median': statistics.median(vals), 'tasks': len(vals)} if vals else None
    return {'model': model, 'draws': draws, 'select_N': summary('select_N'), 'select_n_B': summary('select_n_B'),
            'latency': {'select_N': latency_summary('select_N'), 'select_n_B': latency_summary('select_n_B')},
            'prompt_tokens_per_call': telemetry('prompt_tokens'), 'completion_tokens_per_call': telemetry('completion_tokens'),
            'per_task': task_results}
