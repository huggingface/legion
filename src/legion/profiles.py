"""Resolve cluster profiles and combine their partial spec overlays."""
from __future__ import annotations

import difflib
import os
import re
from pathlib import Path

import yaml
from harbor.utils.env import is_sensitive_env_key as is_sensitive_profile_key

from legion.models import load_spec_yaml
from legion.speccli import fields, resolve
from legion.specmerge import _overlay

_SENSITIVE_KEY = re.compile(r"(?:^|[^A-Z0-9])(?:TOKEN|KEY|SECRET|PASSWORD|PASS|AUTH|CREDENTIAL)(?:$|[^A-Z0-9])", re.IGNORECASE)


def is_sensitive_env_key(key: str) -> bool:
    return bool(_SENSITIVE_KEY.search(key))


def profile_path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    raw = str(value)
    path = Path(raw).expanduser()
    if path.is_file() or path.suffix.lower() in ('.yaml', '.yml', '.env') or '/' in raw or '\\' in raw:
        if not path.is_file():
            raise ValueError(f'--profile {raw}: no such file')
        return path
    config = Path(os.environ.get('LEGION_CONFIG_DIR') or
                  Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config') / 'legion').expanduser()
    for suffix in ('.yaml', '.yml'):
        candidate = config / 'profiles' / (raw + suffix)
        if candidate.is_file():
            return candidate
    raise ValueError(f'--profile {raw}: not found in {config / "profiles"}; provide a profile name or file path')


def is_yaml(path: Path | None) -> bool:
    return bool(path and path.suffix.lower() in ('.yaml', '.yml'))


def overlay(base: dict, patch: dict, *, delete_none: bool = False) -> dict:
    # `compute: local` and `compute: {kind: local}` are equivalent forms.
    if isinstance(base.get('compute'), str) and isinstance(patch.get('compute'), dict):
        base = {**base, 'compute': {'kind': base['compute']}}
    return _overlay(base, patch, delete_none=delete_none)


def yaml_profile(path: Path, model) -> dict:
    try:
        data = load_spec_yaml(path.read_text(encoding='utf-8'))
    except yaml.YAMLError:
        raise ValueError(f'--profile {path}: invalid YAML') from None
    if not isinstance(data, dict):
        raise ValueError(f'--profile {path}: YAML profile must be a mapping')  # noqa: TRY004
    known = [name for name, _ in fields(model)]

    def check(node, prefix=''):
        for key, value in node.items():
            if not isinstance(key, str):
                raise ValueError(f'--profile {path}: keys must be strings')  # noqa: TRY004
            name = f'{prefix}.{key}' if prefix else key
            found = resolve(name, model)
            if found is None or '.'.join(found[0]) != name:
                candidates = [p for p in known if '<key>' not in p and len(p.split('.')) == len(name.split('.'))]
                close = difflib.get_close_matches(name, candidates, n=1, cutoff=.6)
                hint = f' Did you mean {close[0]}?' if close else ''
                raise ValueError(f'--profile {path}: unknown field {name}.{hint}')
            if ((prefix == 'workers.env' or re.fullmatch(r'agents\.roles\.[^.]+\.workers\.env', prefix)
                 or re.fullmatch(r'types\.[^.]+\.env', prefix))
                    and (is_sensitive_env_key(key) or is_sensitive_profile_key(key))
                    and value is not None and (not isinstance(value, str) or
                                               not re.fullmatch(r'\$\{[A-Z_][A-Z0-9_]*\}', value))):
                raise ValueError(f'--profile {path}: credentials belong in --secrets, not {name}')
            if isinstance(value, dict):
                check(value, name)
    check(data)
    if isinstance(data.get('compute'), str):
        data['compute'] = {'kind': data['compute']}
    return data
