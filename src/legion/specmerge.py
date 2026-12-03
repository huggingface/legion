"""Shared spec overlay operations."""

def _overlay(base: dict, patch: dict, *, delete_none: bool = True) -> dict:
    """Merge mappings, replace scalars/lists, and let null remove inherited keys."""
    merged = dict(base)
    for key, value in patch.items():
        if value is None and delete_none:
            merged.pop(key, None)
        elif isinstance(value, dict):
            old = merged.get(key)
            merged[key] = _overlay(old if isinstance(old, dict) else {}, value, delete_none=delete_none)
        else:
            merged[key] = value
    return merged

