"""Compare published table versions by exact row and column labels, never by position."""

from __future__ import annotations

from collections import Counter, defaultdict

from . import library_documents as documents
from .library_fields import MAX_REQUIREMENTS, _table, _validate_requirement, bind_field
from .library_quality import notice_alerts, quality_alerts
from .library_store import digest, packed


def _version(db, root, record, part):
    data = documents.read(db, record, "tables", part, "", 1, 0)
    data.pop("hits")
    data.pop("returned")
    data.pop("next_offset")
    data["doi"] = record["doi"]
    data["quality_alerts"] = quality_alerts(db, record["id"], record["fp"])
    data["notice_alerts"] = notice_alerts(root, record["doi"], record["fp"])
    return data


def _index(db, version):
    """Keep all matches, including duplicates across page boundaries."""
    table = version["table"]
    excluded = {a["anchor"]: a["notice_id"] for a in table.get("excluded_table_rows", [])}
    index = defaultdict(list)
    key = (version["fingerprint"], table["ordinal"])
    descriptor = db.execute(
        "SELECT descriptor FROM paper_tables WHERE fp=? AND ordinal=?", key
    ).fetchone()[0]
    prefix = digest(packed([version["fingerprint"], descriptor]))
    count = 0
    for line, cells, anchor in db.execute(
        "SELECT line,cells,anchor FROM table_rows WHERE fp=? AND ordinal=? ORDER BY line",
        key,
    ):
        count += 1
        if line != count:
            raise ValueError("missing table rows")
        row = {"line": line, "cells": documents._checked_cells(prefix, line, cells, anchor), "anchor": anchor}
        if anchor in excluded:
            row["excluded_by"] = excluded[anchor]
        for uid, fp, path, value, extra in _table({**version, "hits": [row]}):
            if extra["role"] != "printed_cell" or path.endswith("/column/1"):
                continue
            key = (extra["row_key"], tuple(extra["header"]))
            index[key].append((uid, fp, path, value, extra))
    if count != table["row_count"]:
        raise ValueError("missing table rows")
    return index


def _row_heading(table):
    return [line[0] if line else "" for line in table["headers"]]


def _compare(result, key, left, right, layout, new_header=None):
    label, header = key
    target = (label, tuple(new_header)) if new_header is not None else key
    a, b = left.get(key, ()), right.get(target, ())
    pair = dict(row_key=label, header=list(header), original_count=len(a), replacement_count=len(b))
    if target != key:
        pair.update(
            replacement_header=list(target[1]),
            header_match="caller_supplied",
            unit_equivalence_verified=False,
        )
    if len(a) == 1:
        pair["original"] = bind_field(result, *a[0])
    if len(b) == 1:
        pair["replacement"] = bind_field(result, *b[0])
    if not a and not b:
        status = "not_found"
    elif not label.strip() or not any(s.strip() for s in header):
        status = "missing_label"
    elif len(a) > 1 or len(b) > 1:
        status = "ambiguous"
    elif any(x[-1].get("excluded_by") for x in (*a, *b)):
        status = "excluded"
    elif layout:
        status = "check_layout"
    elif not a:
        status = "only_replacement"
    elif not b:
        status = "only_original"
    elif not a[0][3].strip() or not b[0][3].strip():
        status = "empty_cell"
    else:
        status = "same_printed_value" if a[0][3] == b[0][3] else "changed"
    return {**pair, "status": status}


def compare_tables(db, root, result, record, part, other, limit, offset, requirements):
    """Only follow a current, publisher-linked table mapping to a visible version."""
    if not part or record["visibility"] != "available":
        raise ValueError("specify an available original and its one-based table number")
    if requirements is not None:
        if (
            offset
            or not isinstance(requirements, list)
            or not 1 <= len(requirements) <= MAX_REQUIREMENTS
        ):
            raise ValueError("supply 1 to 32 correction selectors without offset")
        for req in requirements:
            if isinstance(req, dict) and "replacement_header" in req:
                _validate_requirement({"header": req["replacement_header"]})
                req = {k: v for k, v in req.items() if k != "replacement_header"}
            _validate_requirement(req)
            if set(req) != {"row_key", "header"}:
                raise ValueError("use an exact row_key and complete header")
    original = _version(db, root, record, part)
    choices = original["table"].get("replacement_tables", [])
    candidates = [c for c in choices if not other or c["id"] == other]
    view = {
        **result,
        "original": original,
        "replacements": choices,
        "hits": [],
        "returned": 0,
        "next_offset": None,
        "interpretation_required": True,
        "authorizes_execution": False,
        "answer_verified": False,
        "comparison_basis": "printed_strings_by_exact_labels",
    }
    if len(candidates) != 1:
        return {
            **view,
            "comparison_status": "ambiguous_mapping" if candidates else "no_current_mapping",
        }
    spec = candidates[0]
    replacement = db.execute(
        """SELECT v.* FROM current v JOIN links l ON l.rid=v.rid
        WHERE v.id=? AND v.fp=? AND v.visibility='available'
        AND l.relation='corrects' AND l.target=? AND json_extract(v.meta,'$.corrected_fingerprint')=?""",
        (spec["id"], spec["fingerprint"], record["id"], record["fp"]),
    ).fetchone()
    if not replacement:
        return {**view, "comparison_status": "no_current_mapping"}
    updated = _version(db, root, replacement, spec["part"])
    a, b = original["table"], updated["table"]
    layout = []
    if _row_heading(a) != _row_heading(b):
        layout.append("row_heading_changed")
    if a.get("merged_body") or b.get("merged_body"):
        layout.append("merged_body")
    left, right = _index(db, original), _index(db, updated)
    keys = list(dict.fromkeys([*left, *right]))

    def pair(key, new_header=None):
        return _compare(result, key, left, right, layout, new_header)

    counts = Counter(pair(key)["status"] for key in keys)
    view["counts_basis"] = "all_exact_labels_before_caller_mapping"
    if requirements is None:
        entries = [pair(k) for k in keys[offset : offset + limit]]
        if offset + limit < len(keys):
            view["next_offset"] = offset + limit
    else:
        entries = [
            pair((req["row_key"], tuple(req["header"])), req.get("replacement_header"))
            for req in requirements
        ]
        view["selection"] = entries
        view["selection_counts"] = dict(Counter(p["status"] for p in entries))
    return {
        **view,
        "comparison_status": "mapped",
        "replacement": updated,
        "layout_alerts": layout,
        "all_labels": len(keys),
        "all_counts": dict(counts),
        "hits": entries,
        "returned": len(entries),
        "offset": offset,
    }
