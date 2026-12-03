"""Schema-aware CLI overrides for experiment specs."""
from __future__ import annotations

import difflib
import types
from pathlib import Path
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import yaml
from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from legion.harbor.spec import Spec
from legion.models import load_spec_yaml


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


def _string(annotation):
    return any(a in (str, Path) or (get_origin(a) is Literal and
               all(isinstance(v, str) for v in get_args(a))) for a in _members(annotation))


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
                child = _model(get_args(member)[1])
                if child:
                    rows.append((f"{path}.<key>", FieldInfo(annotation=child)))
                    rows.extend(fields(child, f"{path}.<key>", (*seen, model)))
    return rows


def _match(pattern, parts, prefix=False):
    keys = pattern.split('.')
    if len(parts) < len(keys) or (not prefix and len(parts) != len(keys)):
        return None
    actual = []
    for key, part in zip(keys, parts, strict=False):
        if key == '<key>':
            actual.append(part)
        elif key.replace('-', '_') == part.replace('-', '_'):
            actual.append(key)
        else:
            return None
    return actual


def resolve(name: str, model=Spec):
    parts = name.split('.')
    if not all(parts):
        return None
    available = fields(model)
    for pattern, field in available:
        matched = _match(pattern, parts)
        if matched is not None:
            return matched, field
    # Match the longest mapping prefix, including dynamic model keys.
    for pattern, field in sorted(available, key=lambda pair: len(pair[0]), reverse=True):
        matched = _match(pattern, parts, prefix=True)
        if matched is None or len(matched) == len(parts):
            continue
        for member in _members(field.annotation):
            if get_origin(member) is dict:
                value_type = get_args(member)[1]
                if _model(value_type):
                    continue
                suffix = parts[len(matched):]
                # Typed scalar dictionaries may have dots in their keys.
                if not any(get_origin(m) is dict or m in (dict, Any) for m in _members(value_type)):
                    suffix = ['.'.join(suffix)]
                return [*matched, *suffix], FieldInfo(annotation=value_type)
    return None


def parse(args: list[str], model=Spec) -> dict:
    available = dict(fields(model))
    result: dict[str, Any] = {}
    assigned: set[tuple[str, ...]] = set()
    i = 0
    while i < len(args):
        token = args[i]
        if not token.startswith('--') or token == '--':
            raise ValueError(f"expected a spec flag, got {token!r}")
        name, eq, raw = token[2:].partition('=')
        negated = name.startswith('no-')
        lookup = name[3:] if negated else name
        found = resolve(lookup, model)
        if found is None:
            choices = {p.replace('-', '_'): p for p in available}
            close = difflib.get_close_matches(lookup.replace('-', '_'), choices, n=1, cutoff=.6)
            hint = f" Did you mean --{choices[close[0]]}?" if close else ""
            raise ValueError(f"--{name}: unknown spec field.{hint}")
        parts, field = found
        members = _members(field.annotation)
        boolean = bool in members
        list_type = next((m for m in members if get_origin(m) is list), None)
        mapping = any(get_origin(m) is dict or m is dict for m in members)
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
            elif list_type and value.startswith('['):
                try:
                    item_type = get_args(list_type)[0]
                    if _string(item_type):
                        node = yaml.compose(value)
                        if not isinstance(node, yaml.SequenceNode) or any(
                            not isinstance(item, yaml.ScalarNode) for item in node.value
                        ):
                            raise ValueError('expected a list of strings')
                        value = [item.value for item in node.value]
                    else:
                        value = load_spec_yaml(value)
                except (yaml.YAMLError, ValueError) as e:
                    raise ValueError(f"--{name}: {e}") from None
            elif mapping and value.startswith('{'):
                try:
                    value = load_spec_yaml(value)
                except yaml.YAMLError as e:
                    raise ValueError(f"--{name}: {e}") from None
            elif _string(field.annotation):
                pass
            elif list_type and _string(get_args(list_type)[0]):
                value = value if _string(field.annotation) else [value]
            else:
                try:
                    value = load_spec_yaml(value)
                except yaml.YAMLError as e:
                    raise ValueError(f"--{name}: {e}") from None
        if list_type and value is not None and not isinstance(value, (list, dict)):
            scalar_allowed = any(member in (str, Path) or (get_origin(member) is Literal and
                                 value in get_args(member)) for member in members)
            if not scalar_allowed:
                value = [value]
        key = tuple(parts)
        if any(key != old and (key[:len(old)] == old or old[:len(key)] == key) for old in assigned):
            raise ValueError(f"--{name}: conflicts with another override")
        node = result
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        if list_type and key in assigned and node[parts[-1]] is not None and value is not None:
            previous = node[parts[-1]]
            if isinstance(previous, dict) or isinstance(value, dict):
                if not isinstance(previous, dict) or not isinstance(value, dict):
                    raise ValueError(f"--{name}: cannot mix mapping and list values")  # noqa: TRY004
                node[parts[-1]] = {**previous, **value}
            else:
                node[parts[-1]] = (previous if isinstance(previous, list) else [previous]) + (
                    value if isinstance(value, list) else [value])
        else:
            node[parts[-1]] = value
        assigned.add(key)
        i += 1
    return result


def describe(prefix: str = '', model=Spec) -> list[dict]:
    rows = []
    for path, field in fields(model):
        if prefix and not path.replace('-', '_').startswith(prefix.removeprefix('--').replace('-', '_')):
            continue
        default = field.default
        if default is PydanticUndefined:
            default = '<factory>' if field.default_factory else '<required>'
        rows.append({'flag': f'--{path}', 'type': str(field.annotation), 'default': default,
                     'description': field.description or ''})
    return rows


def validation_lines(error, model=Spec, spec_file=None) -> list[str]:
    known = [name for name, _ in fields(model)]
    lines = []
    for item in error.errors():
        path = '.'.join(str(part) for part in item['loc'])
        message = f"--{path}: {item['msg']}" if path else item['msg']
        if item['type'] == 'extra_forbidden':
            parts = path.split('.')
            candidates = []
            for template in known:
                segments = template.split('.')
                if len(segments) == len(parts):
                    candidates.append('.'.join(part if segment == '<key>' else segment
                                               for segment, part in zip(segments, parts, strict=True)))
            close = difflib.get_close_matches(path, candidates, n=1, cutoff=.6)
            if close:
                message += f" Did you mean --{close[0]}?"
        lines.append(f"{spec_file}: {message}" if spec_file else message)
    return lines
