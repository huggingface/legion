"""Resolve a selector's model and inference from Legion run evidence."""
from __future__ import annotations

import json
import os

import yaml

from legion.models import Inference, SwarmSpec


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


def infer(rows: list[dict]) -> tuple[str, Inference]:
    found = []
    for row in rows:
        if row.get('selected') is False:
            continue
        value = row.get('_selector_config')
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError('solo runs lack selector model/inference; use --selector-spec')
        model, block = value
        if not isinstance(model, str) or not model.strip():
            raise ValueError('solo runs have invalid selector model; use --selector-spec')
        try:
            found.append((model, Inference.model_validate(block)))
        except ValueError:
            raise ValueError('solo runs have invalid selector inference; use --selector-spec') from None
    if not found or any(value != found[0] for value in found[1:]):
        raise ValueError('solo runs disagree on selector model/inference; use --selector-spec')
    return found[0]


def from_spec(path) -> tuple[str, Inference]:
    """Read spec settings with Legion substitution without pinning or fetching tasks."""
    from legion.harbor.spec import Spec
    from legion.specrender import render

    try:
        data = render(path)
    except yaml.YAMLError:
        raise ValueError(f'{path}: invalid YAML') from None
    if isinstance(data, dict) and 'task' in data:
        spec = Spec.model_validate(data)
        values = [(r.model or spec.model, r.inference or spec.inference)
                  for r in spec.roles().values()]
        if not values or any(value != values[0] for value in values[1:]):
            raise ValueError('selector spec must resolve one model and inference block')
        return values[0]
    spec = SwarmSpec.model_validate(data)
    value = from_types(spec.model_dump(mode='json'))
    if value is None:
        raise ValueError('selector spec must resolve one model and inference block')
    return value
