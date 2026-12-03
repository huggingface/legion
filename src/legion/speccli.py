"""Schema-aware CLI overrides for experiment specs."""
from __future__ import annotations

import difflib
import re
import types
from typing import Annotated, Any, Union, get_args, get_origin

import yaml
from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from legion.harbor.spec import Spec


def _members(annotation):
    origin = get_origin(annotation)
    if origin is Annotated:
        return _members(get_args(annotation)[0])
    if origin in (types.UnionType, Union):
        return [x for a in get_args(annotation) for x in _members(a)]
    return [annotation]


def _model(annotation):
    return next((a for a in _members(annotation) if isinstance(a, type)
                 and issubclass(a, BaseModel)), None)


def fields(model=Spec, prefix="", seen=()):
    if model in seen:
        return []
    rows = []
    for name, field in model.model_fields.items():
        key = field.alias if isinstance(field.alias, str) else name
        path = f"{prefix}.{key}" if prefix else key
        rows.append((path, field))
        child = _model(field.annotation)
        if child:
            rows.extend(fields(child, path, (*seen, model)))
        for member in _members(field.annotation):
            if get_origin(member) is dict:
                value_type = get_args(member)[1]
                child = _model(value_type)
                if child:
                    rows.extend(fields(child, f"{path}.<key>", (*seen, model)))
    return rows


def parse(args: list[str]) -> dict:
    available = dict(fields())
    normalized = {p.replace('-', '_'): p for p in available}
    result: dict[str, Any] = {}
    i = 0
    while i < len(args):
        token = args[i]
        if not token.startswith('--') or token == '--':
            raise ValueError(f"expected a spec flag, got {token!r}")
        name, eq, raw = token[2:].partition('=')
        negated = name.startswith('no-')
        lookup = name[3:] if negated else name
        normalized_lookup = lookup.replace('-', '_')
        path = normalized.get(normalized_lookup)
        field = available.get(path) if path else None
        if path is None:
            for pattern, candidate in available.items():
                if '<key>' not in pattern:
                    continue
                regex = re.escape(pattern.replace('-', '_')).replace(re.escape('<key>'), r'([^.]+)')
                match = re.fullmatch(regex, normalized_lookup)
                if match:
                    path = pattern
                    for key in match.groups():
                        path = path.replace('<key>', key, 1)
                    field = candidate
                    break
        if path is None:
            # Untyped mappings (for example resources) accept arbitrary nested keys.
            for parent, candidate in available.items():
                if normalized_lookup.startswith(parent.replace('-', '_') + '.') and any(
                    get_origin(member) is dict and not _model(get_args(member)[1])
                    for member in _members(candidate.annotation)
                ):
                    path = parent + lookup[len(parent):]
                    field = FieldInfo(annotation=Any)
                    break
        if path is None:
            suggestion = difflib.get_close_matches(lookup.replace('-', '_'), normalized, n=1, cutoff=.6)
            hint = f" Did you mean --{normalized[suggestion[0]]}?" if suggestion else ""
            raise ValueError(f"--{name}: unknown spec field.{hint}")
        members = _members(field.annotation)
        boolean = bool in members
        list_type = next((m for m in members if get_origin(m) is list), None)
        if negated:
            if not boolean or eq:
                raise ValueError(f"--{name}: --no- is only valid for boolean fields")
            value = False
        elif eq:
            value = raw
        elif i + 1 < len(args) and not args[i + 1].startswith('--'):
            i += 1
            value = args[i]
        elif boolean:
            value = True
        else:
            raise ValueError(f"--{name}: expected a value")
        if isinstance(value, str):
            if value.lower() in ('null', '~'):
                value = None
            elif str in members and not (list_type and value.startswith('[')):
                pass
            elif list_type and str in _members(get_args(list_type)[0]) and not value.startswith('['):
                value = [value]
            else:
                try:
                    value = yaml.safe_load(value)
                except yaml.YAMLError as e:
                    raise ValueError(f"--{name}: {e}") from None
        if list_type and str not in members and value is not None and not isinstance(value, list):
            value = [value]
        node = result
        parts = path.split('.')
        for part in parts[:-1]:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise ValueError(f"--{name}: conflicts with another override")  # noqa: TRY004
            node = child
        if list_type and parts[-1] in node and isinstance(node[parts[-1]], list) and isinstance(value, list):
            node[parts[-1]].extend(value)
        else:
            node[parts[-1]] = value
        i += 1
    return result


def describe(prefix: str = "") -> list[dict]:
    rows = []
    for path, field in fields():
        if prefix and not path.startswith(prefix.removeprefix('--')):
            continue
        default = field.default
        if default is PydanticUndefined:
            default = '<factory>' if field.default_factory else '<required>'
        rows.append({'flag': f'--{path}', 'type': str(field.annotation), 'default': default,
                     'description': field.description or ''})
    return rows


def validation_lines(error) -> list[str]:
    """Report validation locations in CLI notation, with suggestions for extra keys."""
    known = [name for name, _ in fields()]
    lines = []
    for item in error.errors():
        path = ".".join(str(part) for part in item["loc"])
        message = f"--{path}: {item['msg']}" if path else item['msg']
        if item['type'] == 'extra_forbidden':
            close = difflib.get_close_matches(path, known, n=1, cutoff=.6)
            if close:
                message += f" Did you mean --{close[0]}?"
        lines.append(message)
    return lines
