"""Explicit checks of printed table components and derived numbers in a draft.

Component names describe typography, never a statistical interpretation. The caller
specifies compatible operands and rounding. This code cannot validate those choices.
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_EVEN, Decimal, localcontext

from .library_fields import field_view

COMPONENTS = (
    "whole",
    "before_parenthesis",
    "in_parentheses",
    "after_slash",
    "after_slash_parentheses",
)
OPERATIONS = ("difference", "signed_percent")
MAX_READINGS = 12
_LITERAL = r"[+\-\u2212\u2013]?(?:[0-9]{1,30}(?:\.[0-9]{0,30})?|\.[0-9]{1,30})"
_NUMBER = re.compile(_LITERAL)
_PAIR = rf"({_LITERAL})\s*\(\s*({_LITERAL})\s*\)"
_COMPOSITE = re.compile(rf"{_PAIR}(?:\s*/\s*{_PAIR})?")


def _number(text):
    if not isinstance(text, str) or not _NUMBER.fullmatch(text):
        raise ValueError("expected a decimal string without units")
    return Decimal(text.replace("\u2212", "-").replace("\u2013", "-"))


def component(text, name):
    """Return a complete numeric token and its raw offsets. Never split an arbitrary ratio."""
    if not isinstance(text, str) or len(text) > 300:
        return None
    if name == "whole":
        match, group = _NUMBER.fullmatch(text.strip()), 0
    else:
        match, group = _COMPOSITE.fullmatch(text.strip()), COMPONENTS.index(name)
    if not match or match[group] is None:
        return None
    start = len(text) - len(text.lstrip()) + match.start(group)
    return dict(token=match[group], start=start, end=start + len(match[group]))


def validate_readings(req):
    values = req.get("readings")
    if not isinstance(values, list) or not 1 <= len(values) <= MAX_READINGS:
        raise ValueError("expected 1 to 12 table readings")
    for item in values:
        if not isinstance(item, dict) or set(item) != {
            "location_id",
            "row_key",
            "header",
            "component",
            "reported",
        }:
            raise ValueError("expected location_id, row_key, header, component and reported")
        if item["location_id"] not in req["location_ids"] or item["component"] not in COMPONENTS:
            raise ValueError("unknown reading location or component")
        key, header = item["row_key"], item["header"]
        if (
            not isinstance(key, str)
            or not key.strip()
            or len(key) > 512
            or not isinstance(header, list)
            or not 1 <= len(header) <= 32
            or not all(isinstance(h, str) and len(h) <= 512 for h in header)
            or not any(h.strip() for h in header)
        ):
            raise ValueError("expected row key and complete header")
        _number(item["reported"])
    if "calculation" in req:
        calc = req["calculation"]
        if (
            not isinstance(calc, dict)
            or set(calc) != {"operation", "left", "right", "places", "reported"}
            or calc["operation"] not in OPERATIONS
            or type(calc["places"]) is not int
            or not 0 <= calc["places"] <= 15
            or calc["left"] == calc["right"]
            or any(
                type(calc[k]) is not int or not 1 <= calc[k] <= len(values)
                for k in ("left", "right")
            )
        ):
            raise ValueError(
                "expected operation, distinct one-based reading indices, places and reported"
            )
        _number(calc["reported"])


def _reading(view, hit, item):
    if hit["type"] != "table_row" or hit.get("excluded_by"):
        return dict(status="ineligible_row")
    if hit["table"].get("merged_body"):
        return dict(status="merged_body_requires_inspection")
    if not hit["cells"] or hit["cells"][0] != item["row_key"]:
        return dict(status="row_mismatch")
    fields = field_view(
        dict(
            snapshot=view["snapshot"],
            base=view["base"],
            action="tables",
            id=hit["id"],
            fingerprint=hit["fingerprint"],
            table=hit["table"],
            hits=[hit],
        )
    )
    matches = [f for f in fields["fields"] if f.get("header") == item["header"]]
    if fields["fields_truncated"] or len(matches) != 1:
        return dict(status="header_not_unique" if matches else "header_missing")
    field = matches[0]
    part = component(field["value"], item["component"])
    if part is None:
        return dict(status="unsupported_cell", field=field)
    same = _number(part["token"]) == _number(item["reported"])
    return dict(
        status="matches" if same else "different", field=field, component=item["component"], **part
    )


def calculate(calc, readings):
    """Use source tokens even if the draft transcribed one of the operands incorrectly."""
    left, right = (readings[calc[k] - 1] for k in ("left", "right"))
    if "token" not in left or "token" not in right:
        return dict(status="missing_operand")
    if (left["field"]["field_id"], left["start"]) == (right["field"]["field_id"], right["start"]):
        return dict(status="same_operand")
    a, b = _number(left["token"]), _number(right["token"])
    with localcontext() as ctx:
        ctx.prec = 160
        value = a - b
        if calc["operation"] == "signed_percent":
            if b.is_zero():
                return dict(status="zero_reference")
            value = value * 100 / b
        rounded = value.quantize(Decimal(1).scaleb(-calc["places"]), rounding=ROUND_HALF_EVEN)
    return dict(
        status="matches" if rounded == _number(calc["reported"]) else "different",
        derived_value=format(rounded, "f"),
        operation=calc["operation"],
        left=calc["left"],
        right=calc["right"],
        places=calc["places"],
        rounding="half_even",
        unit_compatibility_verified=False,
    )


def check_readings(view, req, locations):
    readings = [
        dict(location_id=r["location_id"], **_reading(view, locations[r["location_id"]], r))
        for r in req["readings"]
    ]
    result = dict(readings=readings)
    if "calculation" in req:
        result["calculation"] = calculate(req["calculation"], readings)
    return result
