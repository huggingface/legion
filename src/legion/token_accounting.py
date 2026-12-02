"""Read token evidence without adding cumulative snapshots or overlapping token categories."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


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
    return TokenSummary(**{field: sum(values) if all(v is not None for v in values) else None
                           for field in TokenSummary.model_fields
                           if (values := [getattr(u, field) for u in usages])})


def models(value: Any) -> TokenSummary | None:
    if not isinstance(value, dict) or not value:
        return None
    try:
        entries = list(value.values())
        if not all(isinstance(u, dict) and all(type(u.get(k)) is int and u[k] >= 0
                   for k in ('input', 'output', 'cache_read', 'cache_write', 'reasoning'))
                   for u in entries):
            return None
        totals = {k: sum(u[k] for u in entries) for k in
                  ('input', 'output', 'cache_read', 'cache_write', 'reasoning')}
        return TokenSummary(**totals, total_input=totals['input'] + totals['cache_read']
                            + totals['cache_write'])
    except (TypeError, ValueError):
        return None


def harbor(doc: Any) -> TokenSummary | None:
    if not isinstance(doc, dict):
        return None
    contexts = [doc['agent_result']] if isinstance(doc.get('agent_result'), dict) else [
        s['agent_result'] for s in doc.get('step_results') or []
        if isinstance(s, dict) and isinstance(s.get('agent_result'), dict)]
    if not contexts:
        return None
    def count(key: str) -> int | None:
        values = [c.get(key) for c in contexts]
        return sum(values) if all(type(v) is int and v >= 0 for v in values) else None
    total_input, output, cache = (count(k) for k in
                                  ('n_input_tokens', 'n_output_tokens', 'n_cache_tokens'))
    if not any((total_input, output, cache)):  # Harbor initializes absent usage to zero
        return None
    # Harbor's input includes reads and writes; it does not separate uncached input and writes.
    return TokenSummary(total_input=total_input, output=output, cache_read=cache)


def events(path: Path) -> TokenSummary | None:
    """Last valid cumulative snapshot in either worker or controller event format."""
    last = None
    try:
        with path.open() as f:
            for line in f:
                try:
                    e = json.loads(line)
                    if not isinstance(e, dict):
                        continue
                    entry = e.get('data') if isinstance(e.get('data'), dict) and 'customType' in e['data'] else e
                    if entry.get('customType') not in ('turn_ended', 'turn_interrupted'):
                        continue
                    data = entry.get('data') or {}
                    if isinstance(data, dict) and (usage := models(data.get('total_tokens'))) is not None:
                        last = usage
                except (ValueError, TypeError):
                    continue
    except OSError:
        pass
    return last
