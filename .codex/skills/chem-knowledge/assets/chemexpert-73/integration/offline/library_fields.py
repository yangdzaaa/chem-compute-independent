"""Read-only field locators for answers that quote scientific records."""

from __future__ import annotations

import re

from .library_store import digest, normalized, packed

# Keep the literal coefficient and exponent together after JATS superscript flattening.
POWER = r"\s*[\u00d7xX]\s*10(?:\s*\^\s*(?=[+\u2212-]?\d)|(?=[+\u2212-]\d))"
NUMBER = rf"(?:\d+(?:\.\d+)?|\.\d+)(?:(?:[eE]|{POWER})[+\u2212-]?\d+)?"
# Text matches are literal spans. A number in prose need not describe a measurement.
SPAN = re.compile(
    # Some JATS texts print the exponent in mol^-1 with an en dash or nonbreaking hyphen.
    r"(?<![^\W\d_][\u2010\u2011\u2013])"
    rf"(?<![\w.+\u2212-])[+\u2212-]?{NUMBER}(?!\w)"
)
MAX_FIELDS = 160


def detached_power(text: str, start: int) -> bool:
    # With an unsigned superscript, NFKC can collapse 10 and its power to e.g. 102.
    if not text.startswith("10", start):
        return False
    prefix = text[:start].rstrip()
    return prefix.endswith("\u00d7") or bool(re.search(r"\d\s*[xX]$", prefix))


def _table(result):
    table = result.get("table")
    if not table:
        raise ValueError("give a one-based table number in part")
    fp = result["fingerprint"]
    source = result["id"]
    index = table["ordinal"]
    yield source, fp, f"table/{index}/ordinal", index, {"role": "locator"}
    for row in result["hits"]:
        for j, value in enumerate(row["cells"]):
            path = f"table/{index}/row/{row['line']}/column/{j + 1}"
            header = [line[j] for line in table["headers"] if j < len(line)]
            extra = {
                "header": header,
                "row_key": row["cells"][0],
                "anchor": row["anchor"],
                "role": "printed_cell",
            }
            if table.get("correction_required"):
                extra["correction_required"] = True
            if row.get("excluded_by"):
                extra.update(excluded_by=row["excluded_by"], eligible_for_ranking=False)
            yield source, fp, path, value, extra


def _record(item):
    for key, metric in item.get("metrics", {}).items():
        yield (
            "json/" + key,
            metric["value"],
            dict(
                role="source_metric",
                basis=metric["basis"],
                unit=metric["unit"],
                source_sha256=item["sha256"],
            ),
        )
    if item["kind"] == "reaction":
        for name in ("reaction_eV", "activation_eV", "recalculated_eV"):
            if item.get(name) is not None:
                yield (
                    name,
                    item[name],
                    {
                        "basis": item.get("basis")
                        if name != "activation_eV"
                        else "reported barrier",
                        "unit": "eV",
                    },
                )
        return
    audit = item.get("science", {}).get("source_audit", {}).get("checks", {})
    if item["kind"] == "curve":
        for i, label in enumerate(audit.get("labels", [])):
            prefix = f"labels/{i}"
            if label.get("points") is not None:
                yield prefix + "/points", label["points"], {"role": "point_count"}
            for j, axis in enumerate(label.get("axes", [])):
                extra = {k: axis[k] for k in ("name", "unit", "reference") if k in axis}
                for name in ("minimum", "maximum", "missing"):
                    if axis.get(name) is not None:
                        info = (
                            extra
                            if name != "missing"
                            else {"role": "missing_count", "name": axis.get("name")}
                        )
                        yield f"{prefix}/axes/{j}/{name}", axis[name], info
        return
    if item["kind"] in ("case", "diagnostic"):
        signals = audit.get("signals", audit)
        if "line" in signals:
            yield "line/count", int(signals["line"] is not None), {"role": "reported_line_count"}
        for key, value in sorted(signals.items()):
            if type(value) in (int, float, bool) or key in ("signal", "outcome", "triage"):
                yield key, value, {"role": "file_marker"}
            elif isinstance(value, list):
                yield key + "/count", len(value), {"role": "derived_count"}
                for i, number in enumerate(value):
                    if type(number) in (int, float):
                        yield f"{key}/{i}", number, {"role": "file_marker"}
        return
    text = item["excerpt"]
    for m in SPAN.finditer(text):
        start, end = m.span()
        if detached_power(text, start):
            continue
        yield (
            f"part/{item['part']}/chars/{start}:{end}",
            m.group(),
            {
                "role": "text_span",
                "context": text[max(0, start - 50) : end + 50],
            },
        )


def _iter_fields(result):
    if result["action"] == "tables":
        yield from _table(result)
    elif result["action"] == "citations":
        for ref in result["hits"]:
            prefix = f"citation/{ref['n']}"
            yield result["id"], result["fingerprint"], prefix, ref["n"], {"role": "locator"}
            for i, notice in enumerate(ref.get("jats_notices", [])):
                yield (
                    result["id"],
                    result["fingerprint"],
                    f"{prefix}/notice/{i}",
                    notice.get("pmcid"),
                    {"scope": notice["scope"], "relation": notice["relation"], "role": "locator"},
                )
    else:
        for item in result["hits"]:
            for path, value, extra in _record(item):
                yield item["id"], item["fingerprint"], path, value, extra


def bind_field(result, uid, fp, path, value, extra):
    """Use identical field IDs in the table reader and the correction comparison."""
    binding = dict(id=uid, fingerprint=fp, path=path, value=value, **extra)
    key = digest(packed([result["base"], result["snapshot"], binding]))
    return {"field_id": key, **binding}


def field_view(result):
    """Preserve original rows, limitations, corrections and evidence boundaries in full."""
    fields = []
    truncated = False
    for uid, fp, path, value, extra in _iter_fields(result):
        if len(fields) == MAX_FIELDS:
            truncated = True
            break
        fields.append(bind_field(result, uid, fp, path, value, extra))
    return {
        **result,
        "action": "fields",
        "source_action": result["action"],
        "fields": fields,
        "fields_truncated": truncated,
        "interpretation_required": True,
    }


def resolve_fields(result, selectors, *, expected=None):
    """Resolve a model's ordered selection against this response, never its generated values."""
    if not isinstance(selectors, list) or not selectors or len(selectors) > MAX_FIELDS:
        raise ValueError("supply an ordered list of field IDs")
    if result.get("action") != "fields" or result.get("evidence_ceiling") != "background_only":
        raise ValueError("expected a background field view")
    # Recompute the projection from the returned records instead of trusting a copied field list.
    original = {**result, "action": result["source_action"]}
    view = field_view(original)
    entries = {row["field_id"]: row for row in view["fields"]}
    if not all(isinstance(key, str) and key in entries for key in selectors):
        raise ValueError("unknown or stale field ID")
    selected = [entries[key] for key in selectors]
    if expected is not None:
        if not isinstance(expected, list) or len(expected) != len(selected):
            raise ValueError("missing selection requirements")
        for item, requirement in zip(selected, expected, strict=True):
            _check_selection(item, requirement, result)
    return selected


# Selection is scoped to the fetched record, text part, table or directed reaction.
# A literal unit next to a number is not a unit conversion.
TEXT_KEYS = (
    "id",
    "field_id",
    "path",
    "unit",
    "name",
    "reference",
    "basis",
    "role",
    "row_key",
    "unit_after",
    "text_before",
    "text_after",
    "scope",
    "relation",
)
MAX_REQUIREMENTS = 32
# Avoid treating a prefix of a product, quotient or power as a complete unit.
UNIT_EXTENSION = re.compile(
    r"[\w/^\u00b7\u22c5\u00d7*\u2212\u2010\u2011\u2013-]|\s*(?:[/^\u00b7\u22c5\u00d7*]"
    r"|\w+\^?[\u2212\u2010\u2011\u2013-]\d|\w+[\u207b\u207a\u00b2\u00b3\u2070-\u2079])"
)


def _validate_requirement(req):
    if not isinstance(req, dict) or not req:
        raise ValueError("invalid selection requirement")
    for key, val in req.items():
        if key == "row":
            if type(val) is int and val >= 1:
                continue
        elif key == "header":
            if (
                isinstance(val, list)
                and len(val) <= 32
                and all(isinstance(s, str) and len(s) <= 512 for s in val)
                and any(s.strip() for s in val)
            ):
                continue
        elif key in TEXT_KEYS and isinstance(val, str) and val.strip() and len(val) <= 512:
            continue
        raise ValueError(f"invalid selection requirement: {key}")


def _mismatch(item, req, result):
    for key, expected in req.items():
        if key in ("unit_after", "text_before", "text_after"):
            if item.get("role") != "text_span":
                return "expected a numeric text span"
            # The passages table applies NFKC on ingestion, including to unit powers.
            expected = normalized(expected)
            start, end = map(int, item["path"].rsplit("/", 1)[1].split(":"))
            text = next(h["excerpt"] for h in result["hits"] if h["id"] == item["id"])
            prefix = text[:start].rstrip()
            suffix = text[end:].lstrip()
            if key == "text_before":
                if not prefix.endswith(expected):
                    return "literal text before number does not match"
            elif key == "text_after":
                if not suffix.startswith(expected):
                    return "literal text after number does not match"
            elif not suffix.startswith(expected) or UNIT_EXTENSION.match(suffix[len(expected) :]):
                return "unit after numeric span does not match"
        elif key == "row":
            if item.get("role") != "printed_cell" or f"/row/{expected}/" not in item["path"]:
                return "table row does not match"
        elif item.get(key) != expected:
            return "column header does not match" if key == "header" else f"unexpected field {key}"
    return None


def _check_selection(item, requirement, result):
    """Keep caller-defined headings and units separate from a model's proposed IDs."""
    _validate_requirement(requirement)
    if item.get("excluded_by"):
        raise ValueError("publisher excluded this row")
    error = _mismatch(item, requirement, result)
    if error:
        raise ValueError(error)


def _partial(view, req, offset):
    if "field_id" in req:
        return False
    if view["fields_truncated"]:
        return True
    if not offset and view.get("next_offset") is None:
        return False
    operation = view["source_action"]
    if operation == "tables":
        if "row" in req:
            return not any(hit["line"] == req["row"] for hit in view["hits"])
        if "path" in req:
            return not any(f["path"] == req["path"] for f in view["fields"])
        return True
    if operation == "search":
        return not any(hit["id"] == req.get("id") for hit in view["hits"])
    # A citation request already identifies a single numbered reference.
    return False


def select_fields(view, requirements, *, offset):
    """Return a value only for a unique, eligible match in the requested scope."""
    if not isinstance(requirements, list) or not 1 <= len(requirements) <= MAX_REQUIREMENTS:
        raise ValueError("supply 1 to 32 field requirements")
    answers = []
    for req in requirements:
        _validate_requirement(req)
        candidates = view["fields"]
        if "field_id" in req:
            candidates = [f for f in candidates if f["field_id"] == req["field_id"]]
        matching = [f for f in candidates if _mismatch(f, req, view) is None]
        entry = {"requirement": req, "matches_in_view": len(matching)}
        if not candidates and "field_id" in req:
            entry["status"] = "unknown_field_id"
        elif len(matching) > 1:
            entry["status"] = "ambiguous"
        elif _partial(view, req, offset):
            entry["status"] = "incomplete"
        elif not matching:
            entry["status"] = "mismatch" if "field_id" in req else "missing"
        elif matching[0].get("excluded_by"):
            entry["status"] = "excluded"
        else:
            entry.update(status="unique", field=matching[0])
        answers.append(entry)
    return answers
