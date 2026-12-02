"""Read token evidence without adding cumulative snapshots or overlapping token categories."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from legion.models import TokenUsage


class TokenSummary(BaseModel):
    input: int | None = None
    output: int | None = None
    cache_read: int | None = None
    cache_write: int | None = None
    reasoning: int | None = None
    total_input: int | None = None


def add(usages: list[TokenSummary | None]) -> TokenSummary | None:
    """A total is unknown if any contributing usage or field is unknown."""
    if not usages or any(u is None for u in usages):
        return None
    fields = {}
    for field in TokenSummary.model_fields:
        values = [getattr(u, field) for u in usages]
        fields[field] = sum(values) if all(v is not None for v in values) else None
    return TokenSummary(**fields) if any(v is not None for v in fields.values()) else None


def _models(value: Any) -> dict[str, TokenUsage] | None:
    if not isinstance(value, dict) or not value:
        return None
    fields = TokenUsage.model_fields
    if not all(isinstance(m, str) and isinstance(u, dict)
               and all(type(u.get(k)) is int and u[k] >= 0 for k in fields)
               for m, u in value.items()):
        return None
    return {m: TokenUsage(**u) for m, u in value.items()}


def models(value: Any) -> TokenSummary | None:
    parsed = _models(value)
    if parsed is None:
        return None
    total = sum(parsed.values(), TokenUsage())
    return TokenSummary(**total.model_dump(), total_input=total.input + total.cache_read
                        + total.cache_write)


def harbor(doc: Any) -> TokenSummary | None:
    if not isinstance(doc, dict):
        return None

    def context(value: Any) -> TokenSummary | None:
        if not isinstance(value, dict):
            return None
        def count(key: str) -> int | None:
            v = value.get(key)
            return v if type(v) is int and v >= 0 else None
        total_input, output, cache = (count(k) for k in
                                      ('n_input_tokens', 'n_output_tokens', 'n_cache_tokens'))
        if not any((total_input, output, cache)):  # Harbor initializes absent usage to zero
            return None
        return TokenSummary(total_input=total_input, output=output, cache_read=cache)

    if doc.get('agent_result'):
        return context(doc['agent_result'])
    steps = doc.get('step_results') or []
    return add([context(s.get('agent_result')) for s in steps if isinstance(s, dict)
                and (s.get('agent_execution') is not None or s.get('agent_result') is not None)])


def events(path: Path) -> TokenSummary | None:
    """Read unique turn events; use deltas when present and reset-safe snapshots otherwise.

    An initial snapshot supplies a baseline if the log starts mid-run. Subsequent turn deltas
    are additive across state resets; old logs without snapshots also provide those deltas.
    """
    entries = []
    seen = set()
    try:
        with path.open(encoding='utf-8', errors='replace') as f:
            for line in f:
                try:
                    e = json.loads(line)
                    if not isinstance(e, dict):
                        continue
                    entry = e.get('data') if isinstance(e.get('data'), dict) and 'customType' in e['data'] else e
                    if entry.get('customType') not in ('turn_ended', 'turn_interrupted'):
                        continue
                    eid = entry.get('id')
                    if isinstance(eid, str):
                        if eid in seen:
                            continue
                        seen.add(eid)
                    data = entry.get('data')
                    if isinstance(data, dict):
                        entries.append((entry.get('timestamp'), data))
                except (ValueError, TypeError):
                    continue
    except OSError:
        return None
    if entries and all(isinstance(ts, str) for ts, _ in entries):
        entries.sort(key=lambda item: item[0])  # replayed batches can be out of order
    total: dict[str, TokenUsage] = {}
    last: dict[str, TokenUsage] = {}
    for _, data in entries:
        snapshot = _models(data.get('total_tokens'))
        delta = _models(data.get('tokens'))
        if not total:
            total = dict(snapshot or delta or {})
        elif delta is not None:
            for model, usage in delta.items():
                total[model] = total.get(model, TokenUsage()) + usage
        elif snapshot is not None:
            for model, usage in snapshot.items():
                old = last.get(model, TokenUsage())
                if any(getattr(usage, field) < getattr(old, field) for field in TokenUsage.model_fields):
                    increment = usage  # a reset, not another copy of the old snapshot
                else:
                    increment = TokenUsage(**{field: getattr(usage, field) - getattr(old, field)
                                              for field in TokenUsage.model_fields})
                total[model] = total.get(model, TokenUsage()) + increment
        if snapshot is not None:
            last = snapshot
    return models({m: u.model_dump() for m, u in total.items()})
