"""Validate recorded force observations without inferring solver convergence."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, TypeGuard


def finite(value: object) -> TypeGuard[float | int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def magnitude(value: object) -> float | int | None:
    return value if finite(value) and value >= 0 else None


def mask_warning(point: Mapping[str, Any]) -> str | None:
    warning = point.get("force_mask_warning")
    if warning not in (None, ""):
        return warning[:256] if isinstance(warning, str) else "invalid_force_mask"
    for key in ("active_degrees_of_freedom", "active_atom_count"):
        count = point.get(key)
        if count is not None and (type(count) is not int or count <= 0):
            return "no_active_directions" if type(count) is int and count == 0 else "invalid_force_mask"
    if point.get("active_force_available", True) is not True:
        return "active_force_unavailable"
    return None


def active_magnitude(point: Mapping[str, Any], raw: float | int | None) -> float | int | None:
    """Projection on the allowed subspace cannot increase the maximum atom norm."""
    active = magnitude(point.get("active_max_force_ev_per_ang"))
    if raw is None or active is None or mask_warning(point):
        return None
    if active > raw and not math.isclose(active, raw, rel_tol=1e-12, abs_tol=1e-14):
        return None
    return active


def same_outcar(summary: Mapping[str, Any], identity: Mapping[str, Any]) -> bool:
    """Older summaries have no embedded digest. Reject explicit contradictions."""
    digest = summary.get("source_sha256")
    size = summary.get("source_bytes")
    return (
        summary.get("source_unchanged", True) is True
        and (digest is None or (isinstance(digest, str) and identity.get("sha256") == digest.lower()))
        and (size is None or (type(size) is int and size >= 0
                             and (identity.get("bytes") is None or size == identity["bytes"])))
    )
