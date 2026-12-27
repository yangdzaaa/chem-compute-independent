"""Read one unambiguous JSON object from a label file or model process."""

from __future__ import annotations

import json
import math
from typing import Any


def _finite_float(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("nonfinite_record_number")
    return number


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate_record_key")
    return row


def parse_json_record(text: str) -> dict[str, Any]:
    row = json.loads(
        text, parse_constant=_finite_float, parse_float=_finite_float,
        object_pairs_hook=_unique_keys,
    )
    if not isinstance(row, dict):
        raise ValueError("expected_record_object")
    return row
