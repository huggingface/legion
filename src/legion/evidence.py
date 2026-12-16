"""Load run and export evidence for task-level comparisons."""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import tempfile
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from legion import export, results, stats, token_accounting, voting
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
        index, job = results.export_index(path)
        if index.is_file():
            batch = _read_index(index, job, selector_artifacts=selector_artifacts)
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
                        if source.status is not None:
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


def _latency_metadata(path: Path | None) -> dict:
    if path is None:
        return {}
    meta = json.loads(path.read_text())
    if not isinstance(meta, dict):
        raise ValueError(f'{path}: latency metadata must be an object')  # noqa: TRY004
    latency_module.recorded_rates(meta)
    return meta


def _clock_scope(mode: str | None, planned: int | None, agents: set[str], meta: dict,
                 streams: list[list[dict]]) -> dict[str, bool]:
    observed = latency_module.worker_names(meta, streams) | agents
    streamed = {s[0]['agent'] for s in streams} - {latency_module.SELECTOR}
    return {'communicating': mode == 'team' and max(planned or 0, len(observed)) > 1,
            'partial_cohort': len(agents) < (planned or 0) or bool(observed - streamed)}


def tracked_summary(doc) -> bool:
    """A `legion export --push-to-hub` leaf's summary.json: its index.jsonl rows are read instead."""
    return isinstance(doc, dict) and 'primary_metric' in doc and 'metadata' in doc


def replay_rates(rows: list[dict], *, rerating: bool = False) -> dict:
    measured = {tuple(latency_module.recorded_rates(r.get('_rates') or {}).values()) for r in rows
                if r.get('latency_s') is not None or r.get('agent_latency_complete')}
    if len(measured) > 1 and not rerating:
        raise ValueError('exports have different rates; provide --prefill-rate and --decode-rate')
    prefill, decode = next(iter(measured)) if len(measured) == 1 else (
        latency_module.PREFILL_RATE, latency_module.DECODE_RATE)
    return {'prefill_rate': prefill, 'decode_rate': decode}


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
    rates = latency_module.recorded_rates({})
    output = run.tokens.output if run.tokens else None
    has_removed = False
    if run.compute == 'local':
        doc = export.load_json(export.safe_file(run.root, 'run.json')) or {}
        has_removed = bool(doc.get('removed_agents'))
        types = (doc.get('spec') or {}).get('types') or {}
        agent_types = {a.get('name'): a.get('type') for a in doc.get('agents', [])}
        summaries = []
        for agent in run.agents:
            home = run.root / 'agents' / '_harbor' / agent.name / 'pi'
            sessions = export.safe_dir(run.root, (home / 'sessions').relative_to(run.root))
            if sessions is None:
                break
            config = ((types.get(agent_types.get(agent.name)) or {}).get('harbor') or {}).get('config') or {}
            harness = config.get('harness') or 'pi'
            patterns = {'pi': '*.jsonl', 'codex': '**/rollout-*.jsonl', 'claude-code': 'projects/**/*.jsonl'}
            if harness not in patterns:
                break
            item = latency_module.summarize(agent.name, harness, sessions, patterns[harness])
            if agent.tokens:
                item[0]['output_tokens'] = agent.tokens.output
            if event := export.safe_file(run.root, f'events/{agent.name}.jsonl'):
                item[0]['parent'] = latency_module.parent_of(event)
                latency_module.annotate_prompts(item, event)
            summaries.append(item)
        boards = [p for e in run.exports if e.path.name == 'board.jsonl'
                  and (p := export.safe_file(run.root, e.path))]
        if (not has_removed and len(summaries) == len(run.agents) and not any(x[0].get('skipped') or not x[0].get('sources') for x in summaries)
                and (len(run.agents) == 1 or len(boards) == 1)):
            board = latency_module.Board(boards[0] if boards else None)
            if not board.skipped:
                meta = latency_module.derive(summaries, board) | {'board': bool(boards)}
                complete, new = latency_module.validate_summary(
                    meta, [r for group in summaries for r in group], {a.name for a in run.agents}, output_tokens=output)
                if complete:
                    derived = meta['latency_s']
    # A run may also carry the same complete derived files as an export job.
    meta_path, record = (export.safe_file(run.root, name) for name in ('latency.json', latency_module.RECORD))
    meta = _latency_metadata(meta_path)
    if not has_removed and meta_path and record:
        complete, prefill = latency_module.validate_summary(meta, _rows(record), {a.name for a in run.agents},
                                                            output_tokens=output)
        if complete:
            new, rates = prefill, latency_module.recorded_rates(meta)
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
                         'latency_s': derived, 'latency_complete': derived is not None, '_rates': rates,
                         'new_prefill': new, '_new_prefill': new, **({'_candidate': candidate, '_selector_config': config} if selector_artifacts is not None else {})})
    return rows


def _mode_rows(run: results.RunResult, selector_artifacts: list[str] | None) -> list[dict]:
    """Read explicit-mode evidence without copying Trials or fetching a bucket."""
    if selector_artifacts is not None:
        from legion.selector import extract
        from legion.selector_config import from_run

    doc = results._bundle(run.root) if run.compute == "local" else None
    path = export.safe_file(run.root, latency_module.RECORD)
    meta_path = export.safe_file(run.root, "latency.json")
    stored_meta = _latency_metadata(meta_path)
    output = {a.name: a.tokens.output for a in run.agents if a.tokens}
    secrets = export.run_secrets(export.Source(run.swarm, run_dir=run.root), export.Secrets())
    configured = run.selector_configured
    if meta_path and path:
        # Some retained bundles already include the same replay files as an export job.
        meta, streams = stored_meta, latency_module.read_summaries(path)
    else:
        configured = configured or (run.mode == "parallel" and path is not None)
        # A team's selection follows its final round, after the same drain as a parallel run's.
        selects = run.mode == "parallel" or run.mode == "team" and configured
        selection = export.controller_record(path, secrets) if selects else []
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
                                          local_events=run.root / "events", output_tokens=output) or {}
                if (record := export.safe_file(job, latency_module.RECORD)) is not None:
                    streams = latency_module.read_summaries(record)
    trial_agents = {agent.name for agent in run.agents if any(t.result_sha256 for t in agent.trials)}
    missing = run.planned_agents is not None and len(trial_agents) < run.planned_agents
    replay = latency_module.replay_evidence(
        meta, streams, trial_agents, selector_configured=configured,
        missing_agents=missing or bool(doc and doc.get("removed_agents")), output=output,
        output_tokens=run.tokens.output if run.tokens else None,
    )
    complete_clocks = latency_module.complete_agent_clocks(
        meta, streams, output, **_clock_scope(run.mode, run.planned_agents, trial_agents, meta, streams))
    tokens = run.tokens
    if missing and run.stop_on_success:
        usage = {a.name: a.tokens for a in run.agents if a.tokens}
        active = trial_agents | usage.keys()
        active |= {s[0]['agent'] for s in streams if s[0].get('sources') and s[0]['agent'] != latency_module.SELECTOR}
        tokens = token_accounting.add([usage.get(name) for name in sorted(active)]
                                      + (results.local_removed_tokens(run.root, doc, active) if doc else []))
    rows = []
    for agent in run.agents:
        if not agent.trials or run.stop_on_success and not agent.trials[-1].result_sha256:
            continue
        trial = agent.trials[-1]
        answer = results._answer(run.root, run.root / trial.result_path.parent, list(results.ANSWER))
        row = {"_source": str(run.root), "job": run.attempt_id, "task": trial.task,
               "agent": agent.name, "trial": trial.name, "reward": trial.reward, "answer": answer,
               "run_outcome": run.outcome.value, "agent_outcome": agent.outcome.value,
               "exception_type": trial.exception_type, "mode": run.mode, "stop_on_success": run.stop_on_success,
               "planned_agents": run.planned_agents, "tokens": tokens.model_dump() if tokens else None,
               "agent_tokens": agent.tokens.model_dump() if agent.tokens else None, **replay,
               "latency_s": meta.get("latency_s") if replay["latency_complete"] else None,
               "agent_latency_s": (meta.get("agents") or {}).get(agent.name) if agent.name in complete_clocks else None,
               "agent_latency_complete": agent.name in complete_clocks, "_rates": latency_module.recorded_rates(meta),
               "_new_prefill": replay["new_prefill"]}
        if run.stop_on_success and doc and doc.get("stop_reason") == "success":
            row["status"] = "completed"
        if selector_artifacts is not None:
            folder = export.safe_dir(run.root, trial.result_path.parent)
            sessions = (export.safe_dir(run.root, Path("agents/_harbor") / agent.name / "pi/sessions")
                        if doc else None)
            row["_candidate"] = extract(folder, answer, selector_artifacts, sessions=sessions) if folder else (answer, None)
            row["_selector_config"] = from_run(run, agent.name)
        rows.append(row)
    return rows



def job_dir(root: Path, name: str) -> Path | None:
    """An export's job folder: under runs/ in a tracked leaf, else beside its index.jsonl. A
    runs/ with a result.json file is a job named `runs` in an export, not a leaf's runs/."""
    runs = export.safe_dir(root, 'runs')
    leaf = runs is not None and export.safe_file(runs, 'result.json') is None
    return export.safe_dir(runs if leaf else root, name)


def _selected_rows(index: Path, job: str | None) -> list[dict]:
    return [r for r in _rows(index) if (job is None or r.get('job') == job)
            and r.get('selected') is not False]


def export_trajectories(paths: Iterable[Path]) -> list[dict]:
    """Read once per selected job, even when the comparison used a cached summary."""
    found = {}
    for path in paths:
        index, job = results.export_index(path.resolve())
        if not export.safe_file(index.parent, index.name):
            continue
        for row in _selected_rows(index, job):
            name = row.get('job')
            if isinstance(name, str) and (index.parent, name) not in found:
                folder = job_dir(index.parent, name)
                found[index.parent, name] = results.load_trajectory(folder) if folder else None
    return [{"job": job, "export": str(root), "trajectory": data}
            for (root, job), data in found.items() if data is not None]


def _read_index(index: Path, job: str | None = None, *, selector_artifacts: list[str] | None = None) -> list[dict]:
    rows = _selected_rows(index, job)
    if job is not None and not rows:
        raise ValueError(f'{index}: no selected rows for job {job}')
    jobs = defaultdict(list)
    for row in rows:
        jobs[row.get('job')].append(row)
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
            folder = job_dir(index.parent, name)
            meta = _latency_metadata(export.safe_file(folder, 'latency.json') if folder else None)
            record = export.safe_file(folder, latency_module.RECORD) if folder else None
            cohort = jobs[name]
            agents = {r['agent'] for r in cohort if r.get('agent') and r.get('trial')}
            output = {r['agent']: (r.get('agent_tokens') or {}).get('output') for r in cohort if r.get('agent')}
            total_output = (row.get('tokens') or {}).get('output')
            streams = latency_module.read_summaries(record) if record else []
            replay_ok, replay_new = latency_module.validate_summary(
                meta, [r for stream in streams for r in stream], agents, output_tokens=total_output)
            if 'latency_complete' in row and 'new_prefill' in row:
                new, complete = row['new_prefill'], row['latency_complete']
                if record:
                    complete = complete and replay_ok
            else:
                new, complete = replay_new, replay_ok
            zero_run = not record and (total_output or 0) > 0 and row.get('latency_s') == 0
            zero_agents = {r.get('agent') for r in cohort if not record and r.get('agent_latency_s') == 0
                           and ((r.get('agent_tokens') or {}).get('output') or 0) > 0}
            clocks = latency_module.complete_agent_clocks(
                meta, streams, output, **_clock_scope(row.get('mode'), row.get('planned_agents'), agents, meta, streams))
            have_clocks = record is not None and meta.get('agents') is not None
            all_clocks = agents <= clocks
            complete = complete and not (zero_run or zero_agents) and (not have_clocks or all_clocks)
            cache[name] = (new if complete else None, complete, meta, clocks, have_clocks, all_clocks,
                           zero_run, zero_agents)
        new, complete, meta, clocks, has_record, all_clocks, zero_run, zero_agents = cache[name]
        row['new_prefill'] = row['_new_prefill'] = new
        row['latency_complete'] = complete
        row['_rates'] = latency_module.recorded_rates(meta)
        if not complete:
            row['latency_s'] = None
        if has_record:
            row['agent_latency_complete'] = row.get('agent') in clocks
            row['agent_latency_s'] = meta['agents'].get(row.get('agent')) if row['agent_latency_complete'] else None
            if not all_clocks:
                row['worker_latency_complete'] = False
        else:
            if zero_run or zero_agents:
                row['worker_latency_complete'] = False
            if zero_run or row.get('agent') in zero_agents:
                row['agent_latency_complete'] = False
            if not row.get('agent_latency_complete', row.get('worker_latency_complete', complete)):
                row['agent_latency_s'] = None
        row['_source'] = str(index.resolve())
        if selector_artifacts is not None:
            folder = job_dir(index.parent, name)
            trial = export.safe_dir(folder, row.get('trial') or '') if folder else None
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
        votes, rewards = [], []
        for row in selected:
            if row.get('run_outcome') not in (None, 'completed') or row.get('agent_outcome') not in (None, 'completed') or row.get('exception_type'):
                raise ValueError(f'{key}: infrastructure failure')
            answer, reward = row.get('answer'), row.get('reward')
            if type(reward) not in (int, float) or not math.isfinite(reward):
                raise ValueError(f'{key}: trial has no finite reward')
            votes.append((answer, reward >= threshold))
            rewards.append(reward)
        token = selected[0].get('tokens') or {}
        output, inp = (_number(token.get(k), k) for k in ('output', 'total_input'))
        new = _number(selected[0].get('_new_prefill'), 'prefill')
        latency = _number(selected[0].get('latency_s'), 'latency')
        runs.append({'task': next(iter(tasks)), 'votes': votes, 'rewards': rewards,
                     'output': output, 'total': inp + output if inp is not None and output is not None else None,
                     'unique': new + output if new is not None and output is not None else None,
                     'latency': latency, 'axes': selected[0].get('axes') or {}, 'mode': selected[0].get('mode'),
                     'identity': (str(selected[0].get('run') or key[1]), str(selected[0]['trial']), str(selected[0]['agent']), str(key[0])),
                     **({'candidate': selected[0].get('_candidate')} if selection else {})})
    return runs




def _metric(score, seconds, output, total, *, metric: str = 'accuracy') -> dict:
    return {metric: score, 'latency_s': seconds, 'output': output, 'total': total}


def _winning_clock(winners: list[dict]) -> float | None:
    clocks = []
    for row in winners:
        clock = row.get('agent_latency_s')
        if not row.get('agent_latency_complete', row.get('worker_latency_complete', row.get('latency_complete'))) or clock is None:
            return None
        clocks.append(clock)
    return min(clocks) if clocks else None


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


def _straggler_clock(rows: list[dict]) -> float | None:
    clocks = [r.get('agent_latency_s') for r in rows]
    if rows[0].get('worker_latency_complete') and all(clock is not None for clock in clocks):
        return max(clocks)
    return None


def _parallel(group: list[dict], first: dict, complete: bool, scored: list[dict], *,
              clean: bool, single_task: bool, vote_enabled: bool) -> dict[str, dict]:
    """Each fixed cohort contributes one observation per metric, with its own token cost."""
    k = first.get('planned_agents') or len(group)
    race = first.get('stop_on_success')
    correct = [r for r in scored if r['reward'] >= 1]
    complete = complete and len(scored) == k
    clocks = [r.get('agent_latency_s') for r in group]
    full_cohort = clean and single_task and len(group) == k
    straggler = _straggler_clock(group) if full_cohort else None
    won_race = race and clean and bool(correct)
    tokens = (first.get('tokens') or {}) if full_cohort or (single_task and won_race) else {}
    output, inp = tokens.get('output'), tokens.get('total_input')
    total = inp + output if inp is not None and output is not None else None
    passed = float(bool(correct)) if complete or won_race else None
    pass_latency = _winning_clock(correct) if won_race else straggler
    metrics = {f'Pass@{k}': _metric(passed, pass_latency if passed is not None else None,
                                   output if passed is not None else None, total if passed is not None else None)}
    votes = [(r.get('answer'), r['reward'] >= 1) for r in scored]
    # First-success runs censor the other searches when a winner is found.
    if race:
        return metrics
    metrics['S1'] = _metric(len(correct) / k if complete else None,
                            statistics.fmean(clocks) if complete and straggler is not None else None,
                            output / k if complete and output is not None else None,
                            total / k if complete and total is not None else None)
    if vote_enabled:
        vote = None
        if complete and all(not ok or voting.canonical(answer) for answer, ok in votes):
            try:
                vote = voting.vote_score(votes)
            except ValueError:
                pass  # Contradictory verifier rewards make the vote unscorable.
        metrics[f'Vote@{k}'] = _metric(vote, straggler if complete else None,
                                      output if complete else None, total if complete else None)
    if _selects(first):
        metrics[f'Select@{k}'] = _selected(first, scored, complete=complete, full_cohort=full_cohort,
                                           output=output, total=total)
    return metrics


def _parallel_reward(group: list[dict], first: dict, complete: bool, scored: list[dict], *,
                     clean: bool, single_task: bool) -> dict[str, dict]:
    """A fixed, non-race cohort's continuous-reward arms besides `Parallel@k`: `S1` (the mean
    Trial reward at a single Trial's cost) and, with a selector, `Select@k` (the chosen Trial's
    reward)."""
    k = first.get('planned_agents') or len(group)
    complete = complete and len(scored) == k
    full_cohort = clean and single_task and len(group) == k
    straggler = _straggler_clock(group) if full_cohort else None
    tokens = (first.get('tokens') or {}) if full_cohort else {}
    output, inp = tokens.get('output'), tokens.get('total_input')
    total = inp + output if inp is not None and output is not None else None
    clocks = [r.get('agent_latency_s') for r in group]
    metrics = {'S1': _metric(statistics.fmean(r['reward'] for r in scored) if complete else None,
                             statistics.fmean(clocks) if complete and straggler is not None else None,
                             output / k if complete and output is not None else None,
                             total / k if complete and total is not None else None, metric='reward')}
    if _selects(first):
        metrics[f'Select@{k}'] = _selected(first, scored, complete=complete, full_cohort=full_cohort,
                                           output=output, total=total, metric='reward')
    return metrics


def _selects(first: dict) -> bool:
    return bool(first.get('selector_configured') or first.get('selector_called'))


def _selected(first: dict, scored: list[dict], *, complete: bool, full_cohort: bool,
              output, total, metric: str = 'accuracy') -> dict:
    """The controller's chosen Trial: its grade (whether it passes, or its reward under
    `metric='reward'`), the cohort's clock plus the selector's calls (`latency_s` replays them
    after the workers' join), and the cohort's tokens plus the selector's. A cohort without a
    recorded choice counts as a failure only after a recorded selector call. A selector that
    never ran is missing; its score is unknown."""
    selection = first.get('selection') or {}
    winner = next((r for r in scored if r['agent'] == selection.get('agent')
                   and r['trial'] == selection.get('trial')), None)
    extra_out, extra_in = first.get('selector_output_tokens'), first.get('selector_input_tokens')
    grade = None
    if complete and winner is not None:
        grade = float(winner['reward']) if metric == 'reward' else float(winner['reward'] >= 1)
    considered = complete and full_cohort
    unscored = considered and not selection and bool(first.get('selector_called'))
    missing = considered and not selection and not first.get('selector_called')
    if unscored and metric == 'accuracy':
        grade = 0.0
    result = _metric(
        grade,
        first.get('latency_s') if complete and full_cohort and first.get('latency_complete') else None,
        output + extra_out if complete and output is not None and extra_out is not None else None,
        total + extra_out + extra_in if complete and None not in (total, extra_out, extra_in) else None,
        metric=metric,
    )
    return {**result, '_selection_complete': considered, 'unscored': int(unscored),
            'selector_missing': int(missing),
            'fallback': int(considered and winner is not None and bool(selection.get('fallback')))}


def _latest(entries: list[dict]) -> list[dict]:
    """Each agent's latest Trial row."""
    latest = {}
    for row in entries:
        if row.get('agent'):
            agent = row['agent']
            if agent not in latest or (row.get('trial') and (not latest[agent].get('trial') or
                    export.trial_order(row['trial']) > export.trial_order(latest[agent]['trial']))):
                latest[agent] = row
    return list(latest.values())


def _graded(row: dict) -> bool:
    return bool(row.get('task') and row.get('trial') and not row.get('exception_type')
                and row.get('agent_outcome') in (None, 'completed')
                and type(row.get('reward')) in (int, float) and math.isfinite(row['reward']))


def select_teams(rows: list[dict], sizes: list[int], *, prefill_rate: float = latency_module.PREFILL_RATE,
                 decode_rate: float = latency_module.DECODE_RATE, **options) -> tuple[list[dict], int]:
    """Replay the controller's team selection on team runs that ran without one: for each
    complete k-agent team with k in `sizes`, one choice among its agents' latest Trials (their
    `_candidate` evidence, rotated by the run's name as the controller orders them), made by
    `legion.selector.select_cohorts` with `options`. The rows gain the fields a controller record
    gives them, so `summarize` scores Select(Team@k) the same way for both: `selection`, the
    selector's tokens, and `latency_s`, the team's critical path (its latest agent clock) plus the
    replayed selector calls. Completed teams whose selector never ran are eligible for replay;
    without a replay they are excluded from scores under `selector_missing`. Recorded legacy
    null attempts are preserved and counted as `unscored` (zero accuracy, unknown reward).
    Incomplete teams remain excluded and increment neither counter. Returns the new rows and
    the number of eligible-size teams processed, including preserved attempts and incomplete
    teams, whether or not a choice was recorded."""
    from legion.selector import select_cohorts  # Selection is optional and may call a model.

    latency_module.validate_rates(prefill_rate, decode_rate)
    jobs = defaultdict(list)
    for row in rows:
        if row.get('selected') is not False:
            jobs[(row.get('_source', ''), row.get('job'))].append(row)
    cohorts, targets, recorded = [], [], 0
    for (source, job), entries in jobs.items():
        latest = _latest(entries)
        if not latest:
            continue
        first = latest[0]
        planned = first.get('planned_agents')
        k = planned or len(latest)
        if first.get('mode') != 'team' or first.get('stop_on_success') or k not in sizes:
            continue
        if first.get('selector_called') or first.get('selection'):  # a recorded attempt
            recorded += 1
            continue
        tasks = {r.get('task') for r in latest} - {None, ''}
        clean = (all(r.get('status') in (None, 'completed') for r in entries)
                 and _clean_cohort(latest, planned, race=False))
        if not (clean and len(tasks) == 1 and len(latest) == k and all(_graded(r) for r in latest)):
            targets.append(((source, job), None))
            continue
        names = sorted(r['agent'] for r in latest)
        run_name = str(first.get('run') or job)
        offset = int.from_bytes(hashlib.sha256(run_name.encode()).digest()[:8], 'big') % len(names)
        by_name = {r['agent']: r for r in latest}
        ordered = [by_name[n] for n in names[offset:] + names[:offset]]
        candidates = []
        for row in ordered:
            text, problem = row.get('_candidate') or (None, None)
            candidates.append((text or '[no output]', problem))
        cohorts.append({'task': next(iter(tasks)), 'name': run_name, 'candidates': candidates})
        targets.append(((source, job), ordered))
    choices = iter(select_cohorts(cohorts, **options) if cohorts else [])
    updates = {}
    for key, ordered in targets:
        update = {'selector_configured': True, 'selector_called': False, 'selection': None,
                  'selector_input_tokens': None, 'selector_output_tokens': None,
                  'latency_s': None, 'latency_complete': False}
        if ordered is not None:
            choice = next(choices)
            usage = choice['usage']
            winner = ordered[choice['index']]

            def tokens(field, usage=usage):
                values = [u.get(field) for u in usage]
                return sum(values) if values and all(type(v) is int and v >= 0 for v in values) else None

            selected = {'agent': winner['agent'], 'trial': winner['trial']}
            if usage and usage[-1].get('fallback'):
                selected['fallback'] = usage[-1]['fallback']
            team = _straggler_clock(ordered)
            calls = latency_module.selector_call_latency(usage, prefill_rate, decode_rate)
            seconds = team + calls if team is not None and calls is not None else None
            update |= {'selector_called': bool(usage),
                       'selection': selected,
                       'selector_input_tokens': tokens('prompt_tokens'),
                       'selector_output_tokens': tokens('completion_tokens'),
                       'latency_s': seconds, 'latency_complete': seconds is not None}
        updates[key] = update
    out = [{**row, **updates[key]} if (key := (row.get('_source', ''), row.get('job'))) in updates
           and row.get('selected') is not False else row for row in rows]
    return out, recorded + len(targets)


def validate_metric(metric: str) -> None:
    if metric not in ('accuracy', 'reward'):
        raise ValueError(f"unknown metric {metric!r}; expected 'accuracy' or 'reward'")


def summarize(rows: list[dict], *, metric: str = 'accuracy', prefill_rate: float = latency_module.PREFILL_RATE,
              decode_rate: float = latency_module.DECODE_RATE, seed: int = 0,
              draws: int = 10000) -> dict:
    """Aggregate task-weighted scores, latency and token evidence by sweep arm."""
    validate_metric(metric)
    latency_module.validate_rates(prefill_rate, decode_rate)
    jobs = defaultdict(list)
    for row in rows:
        if row.get('selected') is not False:
            jobs[(row.get('_source', ''), row.get('job'))].append(row)
    cohorts = []
    for entries in jobs.values():
        cohorts.append((_latest(entries), all(r.get('status') in (None, 'completed') for r in entries)))
    answer_arms = {(row.get('axes') or {}).get('arm')
                   for group, _ in cohorts for row in group
                   if row.get('mode') == 'parallel' and not row.get('stop_on_success')
                   and voting.canonical(row.get('answer'))}
    tasks = defaultdict(list)
    modes = {}
    for latest, valid_status in cohorts:
        task_names = {r.get('task') for r in latest} - {None, ''}
        single_task = len(task_names) == 1
        graded = [r for r in latest if _graded(r)]
        for task in task_names:
            group = [r for r in latest if r.get('task') == task]
            first = group[0]
            label = (first.get('axes') or {}).get('arm')
            mode = first.get('mode')
            planned = first.get('planned_agents')
            race = bool(first.get('stop_on_success'))
            clean = valid_status and _clean_cohort(latest, planned, race=race)
            scored = [r for r in graded if r['task'] == task]
            complete = clean and len(graded) == len(latest) and (planned is None or len(graded) == planned)
            if mode == 'parallel' and metric == 'accuracy':
                for name, values in _parallel(group, first, complete, scored, clean=clean,
                                              single_task=single_task, vote_enabled=label in answer_arms).items():
                    arm = f'{label} {name}' if label and label != mode else name
                    tasks[arm, task].append(values)
                    kind = 'solo' if name == 'S1' else name.split('@')[0].lower()
                    modes[arm] = (kind, label or mode)
                continue
            k = planned or len(group)
            arm = str(label or ({'team': f'Team@{k}', 'parallel': f'Parallel@{k}'}.get(mode) or mode or 'default'))
            if mode:
                # A parallel arm's metrics share its group, as `compare` names them together; a race
                # cohort joins the same group, so mixed exports name it whatever the row order.
                modes[arm] = (mode, label or mode if mode == 'parallel' and metric == 'reward' else None)
            if mode == 'parallel' and metric == 'reward' and not race:
                for name, values in _parallel_reward(group, first, complete, scored, clean=clean,
                                                     single_task=single_task).items():
                    extra = f'{label} {name}' if label and label != mode else name
                    tasks[extra, task].append(values)
                    modes[extra] = ('solo' if name == 'S1' else name.split('@')[0].lower(), label or mode)
            use_winner = metric == 'accuracy' and mode == 'team' and race and clean
            winners = [r for r in scored if r['reward'] >= 1] if use_winner else []
            score = None
            if metric == 'reward':
                if complete:
                    score = statistics.fmean(r['reward'] for r in scored)
            elif mode == 'team' and race:
                score = 1.0 if winners else 0.0 if complete else None
            elif complete:
                score = statistics.fmean(r['reward'] >= 1 for r in scored)
            tokens = first.get('tokens') or {}
            full_cohort = clean and score is not None and single_task and (planned is None or len(group) == planned)
            have_usage = full_cohort or bool(winners and single_task)
            output, inp = (tokens.get('output'), tokens.get('total_input')) if have_usage else (None, None)
            total = inp + output if type(inp) in (int, float) and type(output) in (int, float) else None
            # A team with a selector: `latency_s` ends with the selector's calls, so the team's
            # own critical path is its latest agent clock (each includes its message dependencies).
            selected_team = mode == 'team' and not race and _selects(first)
            seconds = None
            if winners:
                seconds = _winning_clock(winners)
            elif full_cohort:
                if mode == 'parallel' or selected_team:
                    seconds = _straggler_clock(group)
                elif first.get('latency_complete'):
                    seconds = first.get('latency_s')
            tasks[arm, task].append(_metric(score, seconds, output, total, metric=metric))
            if selected_team:
                name = f'{label} Select(Team@{k})' if label and label != mode else f'Select(Team@{k})'
                tasks[name, task].append(_selected(first, scored, complete=complete, full_cohort=full_cohort,
                                                   output=output, total=total, metric=metric))
                modes[name] = ('select', arm)
    aligned, arms = [], {}
    for (arm, task), records in sorted(tasks.items()):
        def mean(field, records=records):
            values = [r[field] for r in records]
            return statistics.fmean(values) if values and all(type(x) in (int, float) and math.isfinite(x) for x in values) else None
        selection_complete = all(r.get('_selection_complete') for r in records)
        scoreable = selection_complete and all(r[metric] is not None or
                                               (metric == 'reward' and r.get('unscored'))
                                               for r in records)
        counts = {'unscored': int(scoreable and any(r.get('unscored') for r in records)),
                  'fallback': int(scoreable and mean(metric) is not None and
                                  any(r.get('fallback') for r in records)),
                  'selector_missing': int(selection_complete and
                                          any(r.get('selector_missing') for r in records))}
        aligned.append({'arm': arm, 'task': task, metric: mean(metric),
                        'latency_s': mean('latency_s'), 'output_tokens': mean('output'),
                        'total_tokens': mean('total'),
                        '_selection_counts': counts})
    for arm in sorted({r['arm'] for r in aligned}):
        group = [r for r in aligned if r['arm'] == arm]
        def values(field, group=group):
            return [r[field] for r in group if r[field] is not None]
        score = stats.summary(values(metric), seed, draws)
        latency = stats.summary(values('latency_s'), seed, draws)
        outputs, totals = values('output_tokens'), values('total_tokens')
        kind, label = modes.get(arm, (arm, None))
        selection_counts = {key: sum(r['_selection_counts'].get(key, 0) for r in group)
                            for key in ('unscored', 'fallback', 'selector_missing')} if kind == 'select' else {}
        arms[arm] = {'kind': kind, 'tasks': len(group), **selection_counts,
                     **({'group': label} if label is not None else {}),
                     metric: {'mean': score['mean'], 'ci95': score['ci95'], 'tasks': score['tasks']},
                     'latency_s': latency,
                     'tokens': {'output_mean': statistics.fmean(outputs) if outputs else None,
                                'total_mean': statistics.fmean(totals) if totals else None}}
    task_names = sorted({r['task'] for r in aligned})
    per_task = [{'task': task, 'arms': {r['arm']: {k: v for k, v in r.items() if k not in ('arm', 'task', '_selection_counts')}
                                       for r in aligned if r['task'] == task}} for task in task_names]
    return {'format': 'legion-summary/1', 'rates': {'prefill_rate': prefill_rate, 'decode_rate': decode_rate},
            'tasks': task_names, 'arms': arms, 'per_task': per_task,
            **({'metric': metric} if metric == 'reward' else {})}


def rerate(rows: list[dict], *, prefill_rate: float, decode_rate: float) -> list[dict]:
    """Replay exported critical paths at new token rates; reject unavailable evidence."""
    latency_module.selector_call_latency([], prefill_rate, decode_rate)
    jobs = defaultdict(list)
    for row in rows:
        jobs[(row.get('_source'), row.get('job'))].append(row)
    output = []
    for (source, name), group in jobs.items():
        worker_complete = any(row.get('worker_latency_complete', row.get('latency_complete')) for row in group)
        race = any(row.get('stop_on_success') and row.get('agent_latency_complete') for row in group)
        if not worker_complete and not race:
            output.extend({**row, 'latency_s': None, 'agent_latency_s': None} for row in group)
            continue
        if not source or Path(source).name != 'index.jsonl':
            raise ValueError(f'{name}: rate replay requires an exported index and latency records')
        base = job_dir(Path(source).parent, name) if isinstance(name, str) else None
        record = export.safe_file(base, 'latency.jsonl') if base else None
        meta_path = export.safe_file(base, 'latency.json') if base else None
        if record is None or meta_path is None:
            raise ValueError(f'{name}: latency replay evidence is missing')
        meta = _latency_metadata(meta_path)
        summaries = latency_module.read_summaries(record)
        if not group[0].get('latency_complete'):
            summaries = [s for s in summaries if s[0]['agent'] != latency_module.SELECTOR]
        lines = [row for summary in summaries for row in summary]
        agents = {r['agent'] for r in group if r.get('agent') and r.get('trial')}
        complete, _ = latency_module.validate_summary(meta, lines, agents)
        if worker_complete and not complete:
            raise ValueError(f'{name}: latency replay evidence is incomplete')
        board_path = None
        if meta.get('board'):
            board_path = export.safe_file(base, 'board.jsonl')
            for row in group:
                if board_path is not None:
                    break
                if trial := row.get('trial'):
                    board_path = export.safe_file(base, Path(trial) / 'artifacts/legion/board.jsonl')
            if board_path is None:
                raise ValueError(f'{name}: board evidence is missing')
        board = latency_module.Board(board_path)
        if board.skipped:
            raise ValueError(f'{name}: board evidence is malformed')
        result = latency_module.derive(summaries, board, prefill_rate, decode_rate,
                                       independent=meta.get('independent') is True)
        reported = {r.get('agent'): (r.get('agent_tokens') or {}).get('output') for r in group}
        first = group[0]
        scope = _clock_scope(first.get('mode'), first.get('planned_agents'), agents, meta, summaries)
        clocks = latency_module.complete_agent_clocks({**meta, **result}, summaries, reported, **scope)
        if scope['communicating'] and 'incomplete_agents' not in meta:
            clocks &= latency_module.complete_agent_clocks(meta, summaries, reported, **scope)
        worker_complete = worker_complete and agents <= clocks and not result['incomplete_agents']
        rates = {'prefill_rate': prefill_rate, 'decode_rate': decode_rate}
        output.extend({**row, 'latency_s': result['latency_s'] if worker_complete and row.get('latency_complete') else None,
                       'latency_complete': bool(worker_complete and row.get('latency_complete')),
                       'worker_latency_complete': worker_complete,
                       'agent_latency_s': result['agents'].get(row.get('agent')) if row.get('agent') in clocks else None,
                       'agent_latency_complete': row.get('agent') in clocks, '_rates': rates} for row in group)
    return output
