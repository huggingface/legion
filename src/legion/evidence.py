"""Load run and export evidence for task-level comparisons."""
from __future__ import annotations

import json
import math
import re
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

from legion import export, results, stats, voting
from legion import latency as latency_module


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
                                     selected=True, status=attempt.get('status'),
                                     axes={str(k): str(v) for k, v in (row.get('axes') or {}).items()}))
    if not sources:
        raise ValueError(f'{index}: no selected sweep cells')
    return sources


def load_paths(paths: list[Path], *, threshold: float = 1.0, selector_artifacts: list[str] | None = None) -> list[dict]:
    """Load exports and raw runs, rejecting overlapping inputs."""
    rows = []
    seen = set()
    for path in paths:
        path = path.resolve()
        index = path.parent / 'index.jsonl' if path.name == 'summary.json' else path if path.name == 'index.jsonl' else path / 'index.jsonl'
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
                    part = _local_rows(source.run_dir, threshold=threshold, selector_artifacts=selector_artifacts)
                    for row in part:
                        row['axes'] = source.axes
                        row['status'] = source.status
                    batch.extend(part)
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
    if run.mode is not None:
        return _mode_rows(run, selector_artifacts)
    if not run.outcome.completed or run.run_reasons or not run.agents:
        raise ValueError(f'{path}: incomplete or failed run: {run.reasons}')
    summary = results.majority_vote([run], by='run', threshold=threshold)
    if selector_artifacts is not None:
        # Selection can use a proof or trajectory even when voting has no extracted answer.
        from legion.selector import extract
        from legion.selector_config import from_run
    if any(group.reason for group in summary.votes) and not all(
            not group.reason or re.fullmatch(r'\d+ of \d+ voters are correct but have no answer: check the answer sources \(--answer\)', group.reason)
            for group in summary.votes):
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
            board = latency_module.Board(boards[0] if boards else None)
            if not board.skipped:
                calls = [r for group in summaries for r in group[1:] if r.get('type') == 'call']
                if calls and all(_number(r.get('new'), 'prefill') is not None for r in calls):
                    new = sum(r['new'] for r in calls)
                derived = latency_module.derive(summaries, board)['latency_s']
    # A run may also carry the same complete derived files as an export job.
    meta_path, record = run.root / 'latency.json', run.root / 'latency.jsonl'
    if not has_removed and meta_path.is_file() and record.is_file():
        meta, lines = json.loads(meta_path.read_text()), _rows(record)
        if not isinstance(meta, dict):
            raise ValueError(f'{meta_path}: latency metadata must be an object')
        complete, prefill = latency_module.validate_summary(meta, lines, {a.name for a in run.agents})
        if complete:
            new = prefill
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
                         'latency_s': derived, 'latency_complete': derived is not None,
                         'new_prefill': new, '_new_prefill': new, **({'_candidate': candidate, '_selector_config': config} if selector_artifacts is not None else {})})
    return rows


def _mode_rows(run: results.RunResult, selector_artifacts: list[str] | None) -> list[dict]:
    """Read explicit-mode evidence without copying Trials or fetching a bucket."""
    if selector_artifacts is not None:
        from legion.selector import extract
        from legion.selector_config import from_run

    doc = results._bundle(run.root) if run.compute == "local" else None
    path = export.safe_file(run.root, latency_module.RECORD)
    stored_meta = export.load_json(export.safe_file(run.root, "latency.json"))
    secrets = export.run_secrets(export.Source(run.swarm, run_dir=run.root), export.Secrets())
    configured = run.selector_configured
    if isinstance(stored_meta, dict) and path:
        # Some retained bundles already include the same replay files as an export job.
        meta, streams = stored_meta, latency_module.read_summaries(path)
    else:
        configured = configured or (run.mode == "parallel" and path is not None)
        selection = export.controller_record(path, secrets) if run.mode == "parallel" else []
        streams, meta = [selection] if selection else [], {}
        if doc:
            source = export.Source(run.swarm, run_dir=run.root, spec=doc.get("spec"))
            found = export.agents(source, run)
            kinds = export.kinds(source)
            harnesses = {name: kinds.get(agent.type, ("pi", ""))[0] for name, agent in found.items()}
            board = export.board_files(source, run).get("board.jsonl")
            with tempfile.TemporaryDirectory() as tmp:
                job = Path(tmp)
                meta = export.run_latency(found, harnesses, board, job, secrets,
                                          independent=run.mode == "parallel", selector_record=selection,
                                          local_events=run.root / "events") or {}
                if (record := export.safe_file(job, latency_module.RECORD)) is not None:
                    streams = latency_module.read_summaries(record)
    trial_agents = {agent.name for agent in run.agents if any(t.result_sha256 for t in agent.trials)}
    missing = run.planned_agents is not None and len(trial_agents) < run.planned_agents
    replay = latency_module.replay_evidence(
        meta, streams, trial_agents, selector_configured=configured,
        missing_agents=missing or bool(doc and doc.get("removed_agents")),
    )
    rows = []
    for agent in run.agents:
        if not agent.trials:
            continue
        trial = agent.trials[-1]
        answer = results._answer(run.root, run.root / trial.result_path.parent, list(results.ANSWER))
        row = {"_source": str(run.root), "job": run.attempt_id, "task": trial.task,
               "agent": agent.name, "trial": trial.name, "reward": trial.reward, "answer": answer,
               "run_outcome": run.outcome.value, "agent_outcome": agent.outcome.value,
               "exception_type": trial.exception_type, "mode": run.mode, "stop_on_success": run.stop_on_success,
               "planned_agents": run.planned_agents, "tokens": run.tokens.model_dump() if run.tokens and not missing else None,
               "agent_tokens": agent.tokens.model_dump() if agent.tokens else None, **replay,
               "latency_s": meta.get("latency_s") if replay["latency_complete"] else None,
               "agent_latency_s": (meta.get("agents") or {}).get(agent.name) if replay["worker_latency_complete"] else None,
               "_new_prefill": replay["new_prefill"]}
        if selector_artifacts is not None:
            folder = export.safe_dir(run.root, trial.result_path.parent)
            sessions = (export.safe_dir(run.root, Path("agents/_harbor") / agent.name / "pi/sessions")
                        if doc else None)
            row["_candidate"] = extract(folder, answer, selector_artifacts, sessions=sessions) if folder else (answer, None)
            row["_selector_config"] = from_run(run, agent.name)
        rows.append(row)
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
            if 'latency_complete' in row and 'new_prefill' in row:
                cache[name] = (row['new_prefill'], row['latency_complete'])
            else:
                folder = index.parent / name
                meta_path, summary_path = folder / 'latency.json', folder / 'latency.jsonl'
                meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
                if not isinstance(meta, dict):
                    raise ValueError(f'{meta_path}: latency metadata must be an object')
                lines = _rows(summary_path) if summary_path.is_file() else []
                agents = {r.get('agent') for r in rows if r.get('job') == name and r.get('agent')}
                complete, new = latency_module.validate_summary(meta, lines, agents)
                cache[name] = (new, complete)
        row['new_prefill'], row['latency_complete'] = cache[name]
        row['_new_prefill'] = cache[name][0]
        if not cache[name][1]:
            row['latency_s'] = None
        if not row.get('worker_latency_complete', cache[name][1]):
            row['agent_latency_s'] = None
        row['_source'] = str(index.resolve())
        if selector_artifacts is not None:
            trial = export.safe_dir(index.parent / name, row.get('trial') or '')
            row['_candidate'] = extract(trial, row.get('answer'), selector_artifacts) if trial else ((row.get('answer') or '').strip() or None, None)
            row['_selector_config'] = row.get('selector_config')
    return rows


def runs(rows: list[dict], threshold: float, *, selection: bool = False) -> list[dict]:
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
            votes.append((answer, reward >= threshold))
        token = selected[0].get('tokens') or {}
        output, inp = (_number(token.get(k), k) for k in ('output', 'total_input'))
        new = _number(selected[0].get('_new_prefill'), 'prefill')
        latency = _number(selected[0].get('latency_s'), 'latency')
        runs.append({'task': next(iter(tasks)), 'votes': votes,
                     'output': output, 'total': inp + output if inp is not None and output is not None else None,
                     'unique': new + output if new is not None and output is not None else None,
                     'latency': latency, 'axes': selected[0].get('axes') or {}, 'mode': selected[0].get('mode'),
                     'identity': (str(selected[0].get('run') or key[1]), str(selected[0]['trial']), str(selected[0]['agent']), str(key[0])),
                     **({'candidate': selected[0].get('_candidate')} if selection else {})})
    return runs




def _metric(accuracy, seconds, output, total) -> dict:
    return {'accuracy': accuracy, 'latency_s': seconds, 'output': output, 'total': total}


def _clean_cohort(rows: list[dict], planned: int | None, *, race: bool) -> bool:
    # Results can label expected race cancellations as harness errors.
    cancelled = {r['agent'] for r in rows if race and r.get('exception_type') == 'CancelledError'
                 and r.get('agent_outcome') in (None, 'completed', 'harness_error')}
    outcomes = {None, 'completed'}
    if cancelled:
        outcomes.add('harness_error')
    # A sweep can verify a winner before some peers start. Results labels the missing peers unknown.
    if race and planned is not None and len(rows) < planned and all(r.get('status') == 'completed' for r in rows):
        outcomes.add('unknown')
    return all(r.get('run_outcome') in outcomes and
               (r['agent'] in cancelled or
                (not r.get('exception_type') and r.get('agent_outcome') in (None, 'completed'))) for r in rows)


def _parallel(group: list[dict], first: dict, complete: bool, scored: list[dict], *,
              clean: bool, vote_enabled: bool) -> dict[str, dict]:
    """Each fixed cohort contributes one observation per metric, with its own token cost."""
    k = first.get('planned_agents') or len(group)
    race = first.get('stop_on_success')
    correct = [r for r in scored if r['reward'] >= 1]
    complete = complete and len(scored) == k
    clocks = [r.get('agent_latency_s') for r in group]
    known_latency = first.get('worker_latency_complete') and all(c is not None for c in clocks)
    full_cohort = clean and len(group) == k
    straggler = max(clocks) if full_cohort and known_latency else None
    tokens = (first.get('tokens') or {}) if full_cohort else {}
    output, inp = tokens.get('output'), tokens.get('total_input')
    total = inp + output if inp is not None and output is not None else None
    passed = float(bool(correct)) if complete or (race and clean and correct) else None
    metrics = {f'Pass@{k}': _metric(passed, straggler if passed is not None else None,
                                   output if passed is not None else None, total if passed is not None else None)}
    votes = [(r.get('answer'), r['reward'] >= 1) for r in scored]
    # First-success runs censor the other searches when a winner is found.
    if race:
        return metrics
    metrics['S1'] = _metric(len(correct) / k if complete else None,
                            statistics.fmean(clocks) if complete and known_latency else None,
                            output / k if complete and output is not None else None,
                            total / k if complete and total is not None else None)
    if vote_enabled:
        vote = None
        if complete and all(not ok or voting.canonical(answer) for answer, ok in votes):
            try:
                vote = voting.vote_score(votes)
            except ValueError:
                pass  # Contradictory verifier rewards make the vote unscorable.
        metrics[f'Vote@{k}'] = _metric(vote, straggler if vote is not None else None,
                                      output if vote is not None else None, total if vote is not None else None)
    if first.get('selector_configured') or first.get('selector_called'):
        selection = first.get('selection') or {}
        winner = next((r for r in scored if r['agent'] == selection.get('agent')
                       and r['trial'] == selection.get('trial')), None)
        extra_out, extra_in = first.get('selector_output_tokens'), first.get('selector_input_tokens')
        scored_choice = complete and winner is not None
        metrics[f'Select@{k}'] = _metric(
            float(winner['reward'] >= 1) if scored_choice else None,
            first.get('latency_s') if scored_choice and first.get('latency_complete') else None,
            output + extra_out if scored_choice and output is not None and extra_out is not None else None,
            total + extra_out + extra_in if scored_choice and None not in (total, extra_out, extra_in) else None,
        )
    return metrics


def summarize(rows: list[dict], *, prefill_rate: float = latency_module.PREFILL_RATE,
              decode_rate: float = latency_module.DECODE_RATE, seed: int = 0,
              draws: int = 10000) -> dict:
    """Aggregate task-weighted accuracy, latency and token evidence by sweep arm."""
    latency_module.validate_rates(prefill_rate, decode_rate)
    jobs = defaultdict(list)
    for row in rows:
        if row.get('selected') is not False:
            jobs[(row.get('_source', ''), row.get('job'))].append(row)
    cohorts = []
    for entries in jobs.values():
        latest = {}
        for row in entries:
            if row.get('agent'):
                agent = row['agent']
                if agent not in latest or (row.get('trial') and (not latest[agent].get('trial') or
                        export.trial_order(row['trial']) > export.trial_order(latest[agent]['trial']))):
                    latest[agent] = row
        cohorts.append((list(latest.values()), all(r.get('status') in (None, 'completed') for r in entries)))
    answer_arms = {(row.get('axes') or {}).get('arm')
                   for group, _ in cohorts for row in group
                   if row.get('mode') == 'parallel' and not row.get('stop_on_success')
                   and voting.canonical(row.get('answer'))}
    tasks = defaultdict(list)
    modes = {}
    for latest, valid_status in cohorts:
        task_names = {r.get('task') for r in latest} - {None, ''}
        for task in task_names:
            group = [r for r in latest if r.get('task') == task]
            first = group[0]
            label = (first.get('axes') or {}).get('arm')
            mode = first.get('mode')
            scored = [r for r in group if r.get('trial') and not r.get('exception_type')
                      and r.get('agent_outcome') in (None, 'completed')
                      and type(r.get('reward')) in (int, float) and math.isfinite(r['reward'])]
            planned = first.get('planned_agents')
            race = bool(first.get('stop_on_success'))
            clean = valid_status and _clean_cohort(latest, planned, race=race)
            complete = clean and len(scored) == len(latest) and (planned is None or len(scored) == planned)
            if mode == 'parallel':
                for metric, values in _parallel(group, first, complete, scored, clean=clean,
                                                vote_enabled=label in answer_arms).items():
                    arm = f'{label} {metric}' if label and label != mode else metric
                    tasks[arm, task].append(values)
                    kind = 'solo' if metric == 'S1' else metric.split('@')[0].lower()
                    modes[arm] = (kind, label or mode)
                continue
            arm = str(label or (f'Team@{first.get("planned_agents") or len(group)}' if mode == 'team'
                                else mode or 'default'))
            if mode:
                modes[arm] = (mode, None)
            accuracy = statistics.fmean(float(r['reward'] >= 1) for r in group) if complete else None
            if mode == 'team' and race:
                accuracy = 1.0 if clean and any(r['reward'] >= 1 for r in scored) else 0.0 if complete else None
            tokens = first.get('tokens') or {}
            full_cohort = clean and accuracy is not None and len(task_names) == 1 and (planned is None or len(group) == planned)
            output, inp = (tokens.get('output'), tokens.get('total_input')) if full_cohort else (None, None)
            total = inp + output if type(inp) in (int, float) and type(output) in (int, float) else None
            seconds = first.get('latency_s') if full_cohort and first.get('latency_complete') else None
            tasks[arm, task].append(_metric(accuracy, seconds, output, total))
    aligned, arms = [], {}
    for (arm, task), records in sorted(tasks.items()):
        def mean(field, records=records):
            values = [r[field] for r in records]
            return statistics.fmean(values) if values and all(type(x) in (int, float) and math.isfinite(x) for x in values) else None
        aligned.append({'arm': arm, 'task': task, 'accuracy': mean('accuracy'),
                        'latency_s': mean('latency_s'), 'output_tokens': mean('output'),
                        'total_tokens': mean('total')})
    for arm in sorted({r['arm'] for r in aligned}):
        group = [r for r in aligned if r['arm'] == arm]
        def values(field, group=group):
            return [r[field] for r in group if r[field] is not None]
        accuracy = stats.summary(values('accuracy'), seed, draws)
        latency = stats.summary(values('latency_s'), seed, draws)
        outputs, totals = values('output_tokens'), values('total_tokens')
        kind, label = modes.get(arm, (arm, None))
        arms[arm] = {'kind': kind, 'tasks': len(group),
                     **({'group': label} if label is not None else {}),
                     'accuracy': {'mean': accuracy['mean'], 'ci95': accuracy['ci95'], 'tasks': accuracy['tasks']},
                     'latency_s': latency,
                     'tokens': {'output_mean': statistics.fmean(outputs) if outputs else None,
                                'total_mean': statistics.fmean(totals) if totals else None}}
    task_names = sorted({r['task'] for r in aligned})
    per_task = [{'task': task, 'arms': {r['arm']: {k: v for k, v in r.items() if k not in ('arm', 'task')}
                                       for r in aligned if r['task'] == task}} for task in task_names]
    return {'format': 'legion-summary/1', 'rates': {'prefill_rate': prefill_rate, 'decode_rate': decode_rate},
            'tasks': task_names, 'arms': arms, 'per_task': per_task}


def rerate(rows: list[dict], *, prefill_rate: float, decode_rate: float) -> list[dict]:
    """Replay exported critical paths at new token rates; reject unavailable evidence."""
    latency_module.selector_call_latency([], prefill_rate, decode_rate)
    jobs = defaultdict(list)
    for row in rows:
        jobs[(row.get('_source'), row.get('job'))].append(row)
    output = []
    for (source, name), group in jobs.items():
        if all(not row.get('worker_latency_complete', row.get('latency_complete')) for row in group):
            output.extend({**row, 'latency_s': None, 'agent_latency_s': None} for row in group)
            continue
        if not source or Path(source).name != 'index.jsonl':
            raise ValueError(f'{name}: rate replay requires an exported index and latency records')
        base = export.safe_dir(Path(source).parent, name) if isinstance(name, str) else None
        record = export.safe_file(base, 'latency.jsonl') if base else None
        meta_path = export.safe_file(base, 'latency.json') if base else None
        if record is None or meta_path is None:
            raise ValueError(f'{name}: latency replay evidence is missing')
        meta = json.loads(meta_path.read_text())
        if not isinstance(meta, dict):
            raise ValueError(f'{meta_path}: latency metadata must be an object')  # noqa: TRY004
        summaries = latency_module.read_summaries(record)
        if not group[0].get('latency_complete'):
            summaries = [s for s in summaries if s[0]['agent'] != latency_module.SELECTOR]
        lines = [row for summary in summaries for row in summary]
        agents = {r['agent'] for r in group if r.get('agent') and r.get('trial')}
        complete, _ = latency_module.validate_summary(meta, lines, agents)
        if not complete:
            raise ValueError(f'{name}: latency replay evidence is incomplete')
        board_path = None
        if meta.get('board'):
            for row in group:
                if row.get('trial'):
                    trial = export.safe_dir(base, row['trial'])
                    if trial is not None:
                        candidate = export.safe_file(trial, 'artifacts/legion/board.jsonl')
                        if candidate is not None:
                            board_path = candidate
                            break
            if board_path is None:
                raise ValueError(f'{name}: board evidence is missing')
        board = latency_module.Board(board_path)
        if board.skipped:
            raise ValueError(f'{name}: board evidence is malformed')
        result = latency_module.derive(summaries, board, prefill_rate, decode_rate)
        output.extend({**row, 'latency_s': result['latency_s'] if row.get('latency_complete') else None,
                       'agent_latency_s': result['agents'].get(row.get('agent'))} for row in group)
    return output
