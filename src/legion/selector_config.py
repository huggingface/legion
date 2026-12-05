"""Resolve a selector's model and inference from Legion run evidence."""
from __future__ import annotations

import json
import os

import yaml

from legion.models import DEFAULT_PI_MAX_TOKENS, Inference, SwarmSpec, TypeSpec, parse_duration

DEFAULT_SELECTOR_TIMEOUT = 120.0


def selector_timeout(turn_timeout: str | None) -> float:
    """Selector request timeout in seconds, with a floor for short worker turns."""
    if turn_timeout is None:
        turn_timeout = TypeSpec.model_fields["turn_timeout"].default
    return max(DEFAULT_SELECTOR_TIMEOUT, parse_duration(turn_timeout).total_seconds())


def from_types(spec: dict, agent_type: str | None = None) -> tuple[str, Inference] | None:
    if not isinstance(spec, dict):
        return None
    types = spec.get('types') or {}
    if not isinstance(types, dict):
        return None
    if agent_type is None:
        values = [from_types(spec, name) for name in types]
        return values[0] if values and values[0] is not None and all(value == values[0] for value in values) else None
    item = types.get(agent_type) or {}
    if not isinstance(item, dict):
        return None
    resolved = item.get('resolved_model') or {}
    if not isinstance(resolved, dict):
        return None
    model = resolved.get('model_id') or item.get('model')
    inference = resolved.get('inference') or item.get('inference') or spec.get('inference')
    if not isinstance(model, str) or not model.strip() or not isinstance(inference, dict):
        return None
    try:
        block = Inference.model_validate(inference)
        if resolved.get('context_window') is not None:
            block = Inference.model_validate({**block.model_dump(), 'context_window': resolved['context_window']})
    except ValueError:
        return None
    return model, block


def for_parallel_run(spec: SwarmSpec) -> tuple[str, Inference, float]:
    """Resolve the selector's model, generation budget and timeout for a parallel run."""
    cfg = spec.selector
    if cfg is None:
        raise ValueError('run has no selector')
    ts = next(iter(spec.types.values()))
    worker = ts.resolved_model
    inference = cfg.inference or worker.inference
    if cfg.inference is None:
        if cfg.model in (None, worker.model_id) and worker.context_window is not None:
            inference = inference.model_copy(update={'context_window': worker.context_window})
        if inference.max_tokens is None:
            budget = ts.loop.while_.agent_output_tokens if ts.loop else None
            cap = budget or DEFAULT_PI_MAX_TOKENS
            if inference.context_window is not None:
                cap = min(cap, max(1, inference.context_window // 2))
            inference = inference.model_copy(update={'max_tokens': cap})
    return cfg.model or worker.model_id, inference, selector_timeout(ts.turn_timeout)


def from_run(run, agent: str) -> tuple[str, Inference] | None:
    # Deferred to avoid the export/selector metadata import cycle.
    from legion.export import parse_env, safe_file

    if run.compute == 'local':
        path = safe_file(run.root, 'run.json')
        if path is None:
            return None
        data = json.loads(path.read_text())
        record = next((a for a in data.get('agents', []) if a.get('name') == agent), {})
        return from_types(data.get('spec') or {}, record.get('type'))
    if path := safe_file(run.root, 'selector-inference.json'):
        try:
            saved = json.loads(path.read_text())
            model = saved['model']
            if not isinstance(model, str) or not model.strip():
                return None
            return model, Inference.model_validate(saved['inference'])
        except (OSError, ValueError, KeyError, TypeError):
            return None
    spec_file = safe_file(run.root, 'experiment/spec.yaml')
    if spec_file is None:
        return None
    # Read settings without fetching a task or following spec-referenced prompt paths.
    from legion.harbor.spec import Spec, substitute
    from legion.models import load_spec_yaml
    env = dict(os.environ)
    try:
        for name in ('cluster.env', 'run.env'):
            if path := safe_file(run.root, name):
                env.update(parse_env(path, strict=False))
        spec = Spec.model_validate(substitute(load_spec_yaml(spec_file.read_text()), env))
    except (OSError, ValueError, yaml.YAMLError):
        return None
    roles = list(spec.roles().values())
    if len(roles) != 1:
        return None
    role = roles[0]
    return role.model or spec.model, role.inference or spec.inference


def from_spec(path) -> tuple[str, Inference]:
    model, inference, _ = request_from_spec(path)
    return model, inference


def request_from_spec(path) -> tuple[str, Inference, float]:
    """Read spec settings with Legion substitution without pinning or fetching tasks."""
    from legion.harbor.spec import Spec
    from legion.specrender import render

    try:
        data = render(path)
    except yaml.YAMLError:
        raise ValueError(f'{path}: invalid YAML') from None
    if isinstance(data, dict) and 'task' in data:
        spec = Spec.model_validate(data)
        roles = spec.roles().values()
        values = [(r.model or spec.model, r.inference or spec.inference) for r in roles]
        if not values or any(value != values[0] for value in values[1:]):
            raise ValueError('selector spec must resolve one model and inference block')
        timeout = max(selector_timeout((r.workers and r.workers.turn_timeout) or spec.workers.turn_timeout)
                      for r in roles)
        return *values[0], timeout
    spec = SwarmSpec.model_validate(data)
    value = from_types(spec.model_dump(mode='json'))
    if value is None:
        raise ValueError('selector spec must resolve one model and inference block')
    return *value, max(selector_timeout(ts.turn_timeout) for ts in spec.types.values())
