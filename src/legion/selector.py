"""Opt-in, cached model selection over verified solo trajectories."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from legion import export, latency
from legion.harbor.results import safe_error

MAX_TEXT = 12000
DRAWS = 16
TEMPERATURE = 0


def _text(value) -> str | None:
    if isinstance(value, list):
        value = '\n'.join(part['text'] for part in value if isinstance(part, dict)
                          and part.get('type') == 'text' and isinstance(part.get('text'), str))
    return value.strip() or None if isinstance(value, str) else None


def extract(trial: Path, answer: str | None, artifacts: list[str], *, sessions: Path | None = None) -> tuple[str | None, str | None]:
    """Read candidate evidence only from safe paths inside the trial or its safe sessions."""
    answer = _text(answer)
    candidate = None
    steps_root = export.safe_dir(trial, 'steps')
    steps = sorted((p for p in steps_root.iterdir() if export.safe_dir(steps_root, p.name)), reverse=True) if steps_root else []
    prefixes = [Path('.'), *(Path('steps') / p.name for p in steps)]
    for name in [*artifacts, '/app/answer.txt']:
        rel = name.lstrip('/')
        options = [f'artifacts/{rel}'] if name.startswith('/') else (
            [rel] if rel.startswith('artifacts/') else [rel, f'artifacts/{rel}'])
        for prefix in prefixes:
            for option in options:
                file = export.safe_file(trial, prefix / option)
                if file and (candidate := _text(file.read_text(errors='replace'))):
                    break
            if candidate:
                break
        if candidate:
            break
    candidate = candidate or answer
    problem, trajectory_candidate = None, None
    # Root trajectory is followed by steps in order, so the last step wins.
    for prefix in [Path('.'), *(Path('steps') / p.name for p in reversed(steps))]:
        path = export.safe_file(trial, prefix / 'agent/trajectory.json')
        if not path:
            continue
        try:
            doc = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        entries = doc.get('steps') if isinstance(doc, dict) else None
        for step in entries if isinstance(entries, list) else []:
            if not isinstance(step, dict):
                continue
            text = _text(step.get('message'))
            if text and step.get('source') == 'user' and not problem:
                problem = text
            if text and step.get('source') == 'agent':
                trajectory_candidate = text
    candidate = candidate or trajectory_candidate
    session_candidate = None
    for root in (sessions, export.safe_dir(trial, 'agent/pi/sessions')):
        if root is None:
            continue
        for path in sorted(root.glob('*.jsonl')):
            safe = export.safe_file(root, path.name)
            if not safe:
                continue
            for line in safe.read_text(errors='replace').splitlines():
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                message = entry.get('message') if isinstance(entry, dict) else None
                if not isinstance(message, dict):
                    continue
                text = _text(message.get('content'))
                if text and message.get('role') == 'user' and not problem:
                    problem = text
                if text and message.get('role') == 'assistant':
                    session_candidate = text
    candidate = candidate or session_candidate
    return (candidate[:MAX_TEXT] if candidate else None, problem[:MAX_TEXT] if problem else None)


def config(model: str, url: str | None, api_key_env: str | None, artifacts: list[str] = ()) -> tuple[str, str, str]:
    if not isinstance(model, str) or not model.strip():
        raise ValueError('--selector must be non-empty')
    if url is not None and not url.strip():
        raise ValueError('--selector-url must be non-empty')
    if any(not isinstance(path, str) or not path.strip() for path in artifacts):
        raise ValueError('--selector-artifact must be non-empty')
    base = (url if url is not None else os.environ.get('OPENAI_BASE_URL') or 'https://api.openai.com/v1').strip().rstrip('/')
    if base.endswith('/chat/completions'):
        base = base[:-len('/chat/completions')].rstrip('/')
    try:
        parsed = urlsplit(base)
        _ = parsed.port  # Access validates the port even when no request is made.
    except ValueError:
        raise ValueError('selector URL has an invalid host or port') from None
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ValueError('selector URL must be an http(s) base URL without credentials, query or fragment')
    key = ''
    if api_key_env is not None:
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', api_key_env):
            raise ValueError('--selector-api-key-env must be an environment variable name')
        raw = os.environ.get(api_key_env)
        if raw is None or not raw.strip() or '\r' in raw or '\n' in raw:
            raise ValueError(f'selector API key environment variable {api_key_env} is missing or invalid')
        key = raw.strip()
    return model.strip(), base, key


def _usage(value):
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
        raise ValueError('selector usage must contain finite non-negative token counts')
    return value


def _read_cache(cache: Path | None) -> dict:
    saved = {}
    if cache and cache.exists():
        with cache.open() as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            for number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict) or not isinstance(record.get('key'), str):
                        raise ValueError('invalid key')  # noqa: TRY004
                    value = record.get('value')
                    if not isinstance(value, dict) or type(value.get('size')) is not int or value['size'] < 2:
                        raise ValueError('invalid size')
                    if 'index' not in value:
                        raise ValueError('missing index')
                    index = value['index']
                    if index is not None and (type(index) is not int or not 1 <= index <= value['size']):
                        raise ValueError('invalid index')
                    usage = value.get('usage')
                    if not isinstance(usage, list) or not usage or any(not isinstance(u, dict) for u in usage):
                        raise ValueError('invalid usage')
                    for u in usage:
                        _usage(u.get('prompt_tokens'))
                        _usage(u.get('completion_tokens'))
                    saved[record['key']] = value
                except (ValueError, TypeError) as exc:
                    raise ValueError(f'{cache}:{number}: invalid selector cache record: {exc}') from exc
    return saved


def _post(client: httpx.Client, base: str, payload: dict, key: str) -> httpx.Response:
    for attempt in range(3):
        try:
            response = client.post(base + '/chat/completions', json=payload)
        except httpx.TransportError as exc:
            if attempt == 2:
                raise ValueError(safe_error(exc, [key])) from None
            time.sleep(.25 * 2 ** attempt)
            continue
        if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            header = response.headers.get('Retry-After')
            delay = .25 * 2 ** attempt
            if header:
                try:
                    delay = float(header)
                except ValueError:
                    try:
                        when = parsedate_to_datetime(header)
                        delay = (when - datetime.now(UTC)).total_seconds()
                    except (ValueError, TypeError, OverflowError):
                        delay = .25 * 2 ** attempt
                if not math.isfinite(delay):
                    delay = .25 * 2 ** attempt
            delay = max(0, delay)
            if delay > 60:
                raise ValueError(f'selector HTTP {response.status_code}: Retry-After exceeds 60 seconds')
            time.sleep(delay)
            continue
        if not response.is_success:
            raise ValueError(safe_error(ValueError(f'selector HTTP {response.status_code}: {response.text[:300]}'), [key]))
        return response
    raise AssertionError('unreachable')


def _reply(response: httpx.Response, key: str) -> tuple[str, dict]:
    try:
        body = response.json()
    except ValueError:
        raise ValueError(safe_error(ValueError(f'selector HTTP {response.status_code}: invalid JSON: {response.text[:300]}'), [key])) from None
    if not isinstance(body, dict) or body.get('error') is not None:
        raise ValueError(safe_error(ValueError(f'selector HTTP {response.status_code}: invalid response: {response.text[:300]}'), [key]))
    usage = body.get('usage')
    if usage is None:
        usage = {}
    if not isinstance(usage, dict):
        raise ValueError('selector usage must be an object')  # noqa: TRY004
    usage = {field: _usage(usage.get(field)) for field in ('prompt_tokens', 'completion_tokens')}
    choices = body.get('choices')
    message = choices[0].get('message') if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
    content = message.get('content') if isinstance(message, dict) else None
    return content if isinstance(content, str) else '', usage


def _telemetry(records):
    result = {}
    for field in ('prompt_tokens', 'completion_tokens'):
        vals = [u.get(field) for record in records for u in record['usage'] if u.get(field) is not None]
        result[field] = {'mean': statistics.fmean(vals), 'median': statistics.median(vals), 'calls': len(vals)} if vals else None
    return result


def select(solos: dict, details: list[dict], nb: float, *, size: int, seed: int,
           model: str, url: str | None = None, api_key_env: str | None = None,
           cache: Path | None = None, draws: int = DRAWS) -> dict:
    if type(draws) is not int or draws < 1 or type(size) is not int or size < 1:
        raise ValueError('selector draws and size must be positive integers')
    if type(nb) not in (int, float) or not math.isfinite(nb) or nb <= 0:
        raise ValueError('selector budget must be finite and positive')
    model, base, key = config(model, url, api_key_env)
    for detail in details:
        pool = solos.get(detail['task']) or []
        if not pool:
            raise ValueError(f"{detail['task']}: empty solo pool")
        if any(not r.get('candidate') or not _text(r['candidate'][0]) for r in pool):
            raise ValueError(f"{detail['task']}: missing candidate text; use --selector-artifact or provide answers/trajectories")
    saved = _read_cache(cache)
    task_results, calls_by_size = [], {}
    headers = {'Authorization': f'Bearer {key}'} if key else {}
    with httpx.Client(timeout=120, headers=headers) as client:
        for detail in details:
            task = detail['task']
            pool = sorted(solos[task], key=lambda r: r['identity'])
            m = len(pool)
            budget = max(1.0, min(float(m), nb))
            sizes = {math.floor(budget), math.ceil(budget)}
            if size <= m:
                sizes.add(size)
            values = {}
            pool_has_latency = all(r['latency'] is not None for r in pool)
            for n in sorted(sizes):
                if n == 1:
                    values[n] = {'accuracy': statistics.fmean(float(r['votes'][0][1]) for r in pool),
                                 'scored': m, 'unscored': 0,
                                 'latency': statistics.fmean(r['latency'] for r in pool) if pool_has_latency else None}
                    continue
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
                    identity = {'version': 2, 'model': model, 'url': base, 'messages': messages, 'task': task,
                                'size': n, 'draw': draw, 'seed': seed, 'temperature': TEMPERATURE}
                    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                    result = saved.get(digest)
                    if result is not None and result['size'] != n:
                        raise ValueError(f'{cache}: cached selector size does not match draw')
                    if result is None:
                        result = {'index': None, 'size': n, 'usage': []}
                        for attempt in range(2):
                            response = _post(client, base, {'model': model, 'messages': messages, 'temperature': TEMPERATURE}, key)
                            reply, usage = _reply(response, key)
                            result['usage'].append(usage)
                            match = re.fullmatch(r'\s*([0-9]+)\s*', reply)
                            if match and len(match[1]) <= len(str(n)) and 1 <= int(match[1]) <= n:
                                result['index'] = int(match[1])
                                break
                            if attempt == 0:
                                messages = [*messages, {'role': 'assistant', 'content': reply[:1000]},
                                            {'role': 'user', 'content': f'Return only an integer from 1 to {n}.'}]
                        saved[digest] = result
                        if cache:
                            cache.parent.mkdir(parents=True, exist_ok=True)
                            with cache.open('a') as f:
                                fcntl.flock(f, fcntl.LOCK_EX)
                                f.write(json.dumps({'key': digest, 'value': result}) + '\n')
                                f.flush()
                                fcntl.flock(f, fcntl.LOCK_UN)
                    calls_by_size.setdefault(n, []).append(result)
                    index = result['index']
                    usage = result['usage']
                    selector_latency = (sum(u['prompt_tokens'] / latency.PREFILL_RATE + u['completion_tokens'] / latency.DECODE_RATE for u in usage)
                                        if all(u.get('prompt_tokens') is not None and u.get('completion_tokens') is not None for u in usage) else None)
                    critical = max(r['latency'] for r in candidates) + selector_latency if pool_has_latency and selector_latency is not None else None
                    outcomes.append({'correct': float(candidates[index - 1]['votes'][0][1]) if index is not None else None,
                                     'latency': critical})
                scored = [x['correct'] for x in outcomes if x['correct'] is not None]
                latencies = [x['latency'] for x in outcomes if x['correct'] is not None and x['latency'] is not None]
                values[n] = {'accuracy': statistics.fmean(scored) if scored else None,
                             'scored': len(scored), 'unscored': draws - len(scored),
                             'latency': statistics.fmean(latencies) if len(latencies) == len(scored) and latencies else None}
            lo, hi = math.floor(budget), math.ceil(budget)
            def blend(field, values=values, lo=lo, hi=hi, budget=budget):
                a, b = values[lo][field], values[hi][field]
                return a * (hi - budget) + b * (budget - lo) if lo != hi and a is not None and b is not None else (a if lo == hi else None)
            task_results.append({'task': task, 'select_N': values.get(size),
                                 'select_n_B': {'accuracy': blend('accuracy'), 'latency': blend('latency'),
                                                'capped': nb > m}, 'draws_by_size': values})
    def summary(name):
        vals = [x[name]['accuracy'] for x in task_results if x[name] and x[name]['accuracy'] is not None]
        insufficient = sum(x[name] is None for x in task_results)
        unscored = len(task_results) - len(vals) - insufficient
        rng = random.Random(seed)
        samples = sorted(statistics.fmean(rng.choices(vals, k=len(vals))) for _ in range(10000)) if len(vals) > 1 and not insufficient else []
        return {'mean': statistics.fmean(vals) if vals and not insufficient else None,
                'ci95': [samples[249], samples[9749]] if samples else None, 'tasks': len(vals),
                'insufficient_pool_tasks': insufficient, 'unscored_tasks': unscored}
    def latency_summary(name):
        if any(x[name] is None for x in task_results):
            return None
        vals = [x[name]['latency'] for x in task_results if x[name] and x[name]['latency'] is not None]
        return {'mean': statistics.fmean(vals), 'median': statistics.median(vals), 'tasks': len(vals)} if vals else None
    return {'model': model, 'draws': draws, 'select_N': summary('select_N'), 'select_n_B': summary('select_n_B'),
            'latency': {'select_N': latency_summary('select_N'), 'select_n_B': latency_summary('select_n_B')},
            'tokens_by_size': {n: _telemetry(records) for n, records in sorted(calls_by_size.items())},
            'per_task': task_results}
