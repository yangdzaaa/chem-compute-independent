"""Read the indexed sources behind a review, without treating notes as quotations."""

from __future__ import annotations

import json
import re
import unicodedata

from . import library_documents as documents
from .library_evidence import WARNING_KEYS, passage_id, review_context
from .library_screening import location_id, screen_drafts, validate_drafts
from .library_store import digest, first_passage, index_only, local, packed, sha

LOCATIONS = "review-locations.json"


def _normal(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _manual_parts(db, root, meta, locator, parts):
    """Only locate a line range if the registered transcript disambiguates the match."""
    m = re.search(r"第\s*(\d+)(?:[\u2013-](\d+))?\s*行", locator)
    if not m or not meta.get("reader"):
        return []
    name = meta["reader"]
    asset = db.execute("SELECT sha256 FROM assets WHERE file=?", (name,)).fetchone()
    if not asset:
        return []
    try:
        text = local(root, name).read_bytes().decode("utf8")
    except (OSError, UnicodeError):
        return []
    if digest(text) != asset[0]:
        return []
    lines = text.splitlines()
    start, end = int(m[1]) - 1, int(m[2] or m[1])
    if not 0 <= start < end <= len(lines):
        return []
    phrase = _normal(" ".join(lines[start:end]))
    bodies = [_normal(body) for _, _, body in parts]
    full = " ".join(bodies)
    if not phrase or full != _normal(text):
        return []
    prefix = _normal(" ".join(lines[:start]))
    pos = len(prefix) + int(bool(prefix))
    if not full.startswith(phrase, pos):
        return []
    selected = []
    cursor = 0
    for part, body in zip(parts, bodies, strict=True):
        if cursor < pos + len(phrase) and cursor + len(body) > pos:
            selected.append(part)
        cursor += len(body) + 1
    return selected


def _legacy_parts(db, root, row, note):
    meta = json.loads(row["meta"])
    loc = note.get("locator", "")
    if not isinstance(loc, str) or not loc.strip():
        return []
    if not all(meta.get(k) and meta[k] == note.get(k) for k in ("file", "sha256")):
        return []
    parts = list(
        db.execute(
            """SELECT s.part,p.locator,p.body FROM spans s JOIN passages p ON p.rowid=s.seq
        WHERE s.rid=? ORDER BY s.part""",
            (row["rid"],),
        )
    )
    if row["kind"] == "manual":
        return _manual_parts(db, root, meta, loc, parts)
    if (
        row["kind"] == "reaction"
        and len(parts) == 1
        and row["id"] == "reaction:" + loc
        and parts[0][1] == loc
    ):
        return parts
    if (
        row["kind"] == "method"
        and len(parts) == 1
        and parts[0][1].split(" / ")[0] == row["id"].split(".")[-1]
        and parts[0][1].endswith(" / " + loc)
    ):
        return parts
    if row["kind"] != "paper":
        return []
    page = loc.split()[0]
    if meta["file"].endswith(".pdf") and re.fullmatch(r"p\.\d+", page):
        return [p for p in parts if p[1] == page]
    m = re.search(r"\bpassages (\d+)(?:[\u2013-](\d+))?$", loc)
    if meta["file"].endswith(".xml") and m:
        start, end = int(m[1]), int(m[2] or m[1])
        if not 0 <= end - start < len(parts):
            return []
        selected = []
        for n in range(start, end + 1):
            found = [p for p in parts if re.search(rf"\bpassages {n}$", p[1])]
            if not found:
                return []
            selected.extend(found)
        return selected
    return []


def export_locations(db, root, status):
    """Make detached and full readers use the same lookup, without copying source text."""
    entries = {}
    for note in db.execute("""SELECT id,rid,fp,meta FROM current WHERE kind='review'
            AND visibility='available' AND json_extract(meta,'$.source_fp') IS NULL ORDER BY id"""):
        rows = db.execute(
            """SELECT r.* FROM links l JOIN current r ON r.id=l.target
            WHERE l.rid=? AND l.relation='reviews' AND r.visibility='available'""",
            (note["rid"],),
        ).fetchall()
        if len(rows) != 1:
            continue
        row = rows[0]
        parts = _legacy_parts(db, root, row, json.loads(note["meta"]))
        if parts:
            entries[note["id"]] = {
                "review_fp": note["fp"],
                "id": row["id"],
                "fingerprint": row["fp"],
                "anchors": [
                    dict(part=n, locator=loc, text_sha256=digest(body)) for n, loc, body in parts
                ],
            }
    data = dict(base=status["base"], snapshot=status["snapshot"], entries=entries)
    (root / "integration" / LOCATIONS).write_text(packed(data) + "\n", "utf8", newline="\n")
    return LOCATIONS


def _legacy(root, result, review, row):
    """An archive match remains link_only. Do not guess a passage on cache failure."""
    try:
        manifest = "database.json" if index_only(root) else "integration/snapshot.json"
        info = json.loads(local(root, manifest).read_text("utf8"))
        path = local(root, "integration/" + LOCATIONS)
        if sha(path) != info["exports"][LOCATIONS]:
            return []
        data = json.loads(path.read_text("utf8"))
        if any(data[k] != result[k] for k in ("base", "snapshot")):
            return []
        entry = data["entries"][review["id"]]
        if (
            entry["review_fp"] == review["fingerprint"]
            and entry["id"] == row["id"]
            and entry["fingerprint"] == row["fp"]
        ):
            return entry["anchors"]
    except (KeyError, TypeError, ValueError, OSError):
        pass
    return []


def _passage(db, result, row, a):
    if type(a["part"]) is not int or not 0 <= a["part"] < 2**63 - 1:
        raise ValueError("invalid passage index")
    loc, body = first_passage(db, row["rid"], a["part"])
    if not body.strip() or a["locator"] != loc or a["text_sha256"] != digest(body):
        raise ValueError("passage changed")
    return {
        **a,
        "type": "indexed_passage",
        "excerpt": body,
        "passage_id": passage_id(result, row["id"], row["fp"], a["part"], body),
        "query_args": dict(action="evidence", query=row["id"], part=a["part"]),
    }


def _table(db, row, a):
    ordinal, line = a["ordinal"], a["line"]
    if type(ordinal) is not int or not 1 <= ordinal < 2**63 - 1:
        raise ValueError("invalid table number")
    if type(line) is not int or not 1 <= line <= 2**63 - 1 - 20:
        raise ValueError("invalid table line")
    data = documents.read(db, row, "tables", ordinal, "", 1, line - 1)
    cells = data["hits"][0]
    raw = db.execute(
        "SELECT descriptor FROM paper_tables WHERE fp=? AND ordinal=?", (row["fp"], ordinal)
    ).fetchone()[0]
    prefix = digest(packed([row["fp"], raw]))
    if (
        cells["line"] != line
        or cells["anchor"] != a["anchor"]
        or digest(packed([prefix, line, cells["cells"]])) != a["anchor"]
    ):
        raise ValueError("table row changed")
    return {
        **cells,
        "type": "table_row",
        "table": data["table"],
        "query_args": dict(
            action="fields", query=row["id"], other="tables", part=ordinal, offset=line - 1, limit=1
        ),
    }


def trace_view(db, root, result, record, review, other, limit, offset, requirements=None):
    """Page over locations, not arbitrary related records. Keep all warnings when filtering."""
    if requirements is not None:
        validate_drafts(requirements)
    review_context(db, root, record["rid"], review)
    meta = json.loads(record["meta"])
    support = {s["id"]: s for s in meta.get("support", [])}
    refs = [("primary", s) for s in review["review_sources"]] + [
        ("support", s) for s in review["support_sources"]
    ]
    if other and all(s.get("id") != other for _, s in refs):
        raise ValueError("expected a linked review source")
    issues = []
    hits = []
    for role, s in refs:
        uid = s.get("id")
        if other and uid != other:
            continue
        if s["binding"] in ("changed", "unavailable"):
            issues.append(dict(id=uid, reason=s["binding"]))
            continue
        row = db.execute(
            "SELECT * FROM current WHERE id=? AND fp=? AND visibility='available'",
            (uid, s["fingerprint"]),
        ).fetchone()
        if not row or row["kind"] == "review":
            issues.append(dict(id=uid, reason="invalid_source"))
            continue
        src = json.loads(row["meta"])
        s.update(
            kind=row["kind"],
            title=row["title"],
            doi=row["doi"],
            url=src.get("url", ""),
            query_args=dict(action="get", query=uid),
        )
        if role == "primary" and len(review["review_sources"]) != 1:
            issues.append(dict(id=uid, reason="ambiguous_primary"))
            continue
        if s["binding"] == "link_only":
            text = _legacy(root, result, review, row) if role == "primary" else []
            tables = []
        else:
            pins = meta if role == "primary" else support[uid]
            text = pins.get("anchors", [])
            tables = pins.get("table_anchors", [])
        if not isinstance(text, list) or not isinstance(tables, list):
            issues.append(dict(id=uid, reason="invalid_locations"))
            continue
        s["location_count"] = len(text) + len(tables)
        if not text and not tables:
            if role == "primary":
                issues.append(dict(id=uid, reason="no_verified_location"))
            continue
        for kind, anchors in (("passage", text), ("table", tables)):
            for a in anchors:
                try:
                    item = _passage(db, result, row, a) if kind == "passage" else _table(db, row, a)
                except (IndexError, KeyError, TypeError, ValueError):
                    issues.append(dict(id=uid, reason=kind + "_mismatch", anchor=a))
                    continue
                hits.append(
                    dict(
                        item,
                        id=uid,
                        fingerprint=row["fp"],
                        role=role,
                        kind=row["kind"],
                        binding=s["binding"],
                    )
                )
    for hit in hits:
        hit["location_id"] = location_id(result, record, hit)
    page = hits[offset : offset + limit]
    keys = (
        "id",
        "title",
        "fingerprint",
        "human_reviewed",
        "level_label",
        "review_sources",
        "support_sources",
        "review_flags",
        *WARNING_KEYS,
    )
    info = {k: review[k] for k in keys if k in review}
    if meta.get("locator"):
        info["note_locator"] = meta["locator"]
    view = {
        **result,
        "review": info,
        "hits": page,
        "issues": issues,
        "total": len(hits),
        "location_counts": {
            "passages": sum(h["type"] == "indexed_passage" for h in hits),
            "primary_rows": sum(h["type"] == "table_row" and h["role"] == "primary" for h in hits),
            "support_rows": sum(h["type"] == "table_row" and h["role"] == "support" for h in hits),
        },
        "returned": len(page),
        "has_more": offset + len(page) < len(hits),
        "next_offset": offset + len(page) if offset + len(page) < len(hits) else None,
        "offset": offset,
        "source_filter": other,
        "interpretation_required": True,
        "answer_verified": False,
        "authorizes_execution": False,
    }
    if requirements is not None:
        view["selection_scope"] = "all_locations_in_filtered_trace"
        view["selection"] = screen_drafts(db, result, requirements, hits, info, issues)
    return view
