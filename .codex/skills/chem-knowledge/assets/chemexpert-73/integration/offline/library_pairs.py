"""Separate content identity from discovery scores, source editions and scientific scope."""

from __future__ import annotations

import json
import re
from urllib.parse import urlsplit

from .library_reactions import equation_key

_DOCUMENTS = {"manual", "paper"}


def _asset(row):
    # An archive digest alone must never group two members or two functions.
    if row["kind"] not in _DOCUMENTS:
        return None
    meta = json.loads(row["meta"])
    key = "member_sha256" if meta.get("member") else "sha256"
    value = meta.get(key)
    if value and value == row["asset"] and re.fullmatch(r"[0-9a-f]{64}", value):
        return value
    return None


def _source(row):
    meta = json.loads(row["meta"])
    result = dict(
        id=row["id"],
        fingerprint=row["fp"],
        title=row["title"],
        source_id=row["source"],
        level=row["grade"],
    )
    for key in ("version", "locator", "member", "doi", "license"):
        if meta.get(key):
            result[key] = meta[key]
    if url := meta.get("url"):
        try:
            parsed = urlsplit(url)
            if parsed.hostname:
                result["location"] = parsed.hostname + parsed.path
        except ValueError:
            pass
    return result


def group_manuals(rows, order):
    """One ranked slot per manual payload. Preserve the individual catalogue entries."""
    first = {}
    groups = {}
    ranked = []
    for rid in order:
        row = rows[rid]
        key = _asset(row) if row["kind"] == "manual" else None
        if key and key in first:
            winner = first[key]
            group = groups.setdefault(
                winner,
                dict(
                    sha256=key,
                    other_records=[],
                    scope="Identical indexed payload. Check editions and licences separately.",
                ),
            )
            group["other_records"].append(_source(row))
            continue
        if key:
            first[key] = rid
        ranked.append(rid)
    return ranked, groups


def _primary(db, row):
    targets = db.execute(
        """SELECT t.id,t.kind,t.fp,t.meta,t.doi FROM links l LEFT JOIN current t
           ON t.id=l.target AND t.visibility='available'
           WHERE l.rid=? AND l.relation='reviews' LIMIT 2""",
        (row["rid"],),
    ).fetchall()
    if len(targets) != 1 or not targets[0]["id"]:
        return None
    t = targets[0]
    if t["fp"] != json.loads(row["meta"]).get("source_fp"):
        return None
    ref = dict(id=t["id"], fingerprint=t["fp"], kind=t["kind"])
    if t["doi"]:
        ref["doi"] = t["doi"]
    if t["kind"] == "reaction":
        meta = json.loads(t["meta"])
        ref.update(
            {
                k: meta.get(k)
                for k in ("composition", "facet", "equation", "basis", "engine", "functional")
            }
        )
    return ref


def _reviews(db, a, b, result):
    if a["visibility"] != "available" or b["visibility"] != "available":
        return "unverified_primary"
    left, right = _primary(db, a), _primary(db, b)
    if not left or not right:
        return "unverified_primary"
    result["primary"] = [left, right]
    if left["kind"] == right["kind"] == "paper":
        x, y = (json.loads(r["meta"]).get("conditions") for r in (a, b))
        keys = ("primary_doi", "primary_result", "system", "observable")
        if (
            isinstance(x, dict)
            and isinstance(y, dict)
            and all(isinstance(x.get(k), str) and x[k].strip() and x[k] == y.get(k) for k in keys)
            and x["primary_doi"].lower() in (left.get("doi"), right.get("doi"))
        ):
            result["reported_result"] = {
                **{k: x[k] for k in keys},
                "independent_confirmations": False,
                "different_fields": sorted(k for k in x.keys() | y.keys() if x.get(k) != y.get(k)),
            }
            return "shared_reported_result"
    if left["kind"] == right["kind"] == "reaction":
        if not left["equation"] or not right["equation"]:
            return "incomplete_reaction"
        try:
            if equation_key(left["equation"]) != equation_key(right["equation"]):
                return "different_reaction_equations"
        except ValueError:
            return "unparsed_reaction"
        if any(left[k] and right[k] and left[k] != right[k] for k in ("facet", "composition")):
            return "different_surfaces"
        if any(
            left[k] and right[k] and left[k] != right[k] for k in ("basis", "engine", "functional")
        ):
            return "different_calculation_conditions"
    return "same_primary_check_claims" if left["id"] == right["id"] else "different_primary_records"


def shared_results(db, uid):
    """Only connect live review notes that identify the same particular published result."""
    first = db.execute(
        "SELECT * FROM current WHERE id=? AND kind='review' AND visibility='available'", (uid,)
    ).fetchone()
    if not first or not isinstance(json.loads(first["meta"]).get("conditions"), dict):
        return []
    others = db.execute(
        """SELECT r.* FROM comparisons a JOIN comparisons b ON a.family=b.family
           JOIN current r ON r.fp=b.fp WHERE a.fp=? AND r.kind='review'
           AND r.visibility='available' AND a.fp!=b.fp""",
        (first["fp"],),
    )
    return [r["id"] for r in others if _reviews(db, first, r, {}) == "shared_reported_result"]


def _document_channel(location):
    """Recognise paths, without inferring which release a moving URL serves."""
    if not location:
        return None
    if m := re.fullmatch(r"docs\.lammps\.org/(?:(stable|latest)/)?([^/]+\.html)", location):
        return "docs.lammps.org/" + m[2], m[1] or "unversioned_path"
    if m := re.fullmatch(r"botorch\.org/docs/(?:(v\d+\.\d+\.\d+)/)?(.+)", location):
        return "botorch.org/docs/" + m[2], m[1] or "unversioned_path"
    return None


def _passage_comparison(db, a, b):
    """Compare only the indexed extracts, preserving part boundaries."""
    from .library_store import digest, packed

    def read(row):
        return [
            dict(part=part, locator=locator, text_sha256=digest(text))
            for part, locator, text in db.execute(
                """SELECT s.part,p.locator,p.body FROM spans s JOIN passages p ON p.rowid=s.seq
                       WHERE s.rid=? ORDER BY s.part""",
                (row["rid"],),
            )
        ]

    left, right = read(a), read(b)

    def hashes(rows):
        return [r["text_sha256"] for r in rows]

    x, y = hashes(left), hashes(right)
    out = dict(
        scope="indexed_passages_only",
        left_parts=len(x),
        right_parts=len(y),
        left_sha256=digest(packed(x)),
        right_sha256=digest(packed(y)),
        equal=x == y if x and y else None,
    )
    if x != y:
        i = next(
            (i for i, (j, k) in enumerate(zip(x, y, strict=False)) if j != k), min(len(x), len(y))
        )
        out["first_difference"] = [rows[i] if i < len(rows) else None for rows in (left, right)]
    return out


def identity(db, a, b):
    """Report inspectable distinctions. Never issue a merge or infer independence."""
    left, right = _source(a), _source(b)
    result = dict(left=left, right=right, review_required=True, merge_authorized=False)
    kind = a["kind"]
    if a["fp"] == b["fp"]:
        code = "same_record_version"
    elif kind != b["kind"]:
        code = "different_record_types"
    elif kind == "review":
        code = _reviews(db, a, b, result)
    elif kind == "method" and a["title"] != b["title"]:
        code = "different_method_identifiers"
    elif kind == "case":
        code = (
            "shared_container_check_cases"
            if a["asset"] == b["asset"]
            else "different_case_payloads"
        )
    elif (value := _asset(a)) and value == _asset(b):
        code = "same_content"
        result["sha256"] = value
        if left.get("version") and right.get("version") and left["version"] != right["version"]:
            result["edition_check"] = True
    elif kind == "paper":
        code = "check_publication_versions"
        if a["doi"] and b["doi"] and a["doi"] != b["doi"]:
            code = "different_publication_ids"
        elif not a["doi"] and not b["doi"]:
            ids = [
                re.fullmatch(
                    r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?",
                    side.get("location", ""),
                )
                for side in (left, right)
            ]
            if all(ids) and ids[0][1] != ids[1][1]:
                code = "different_preprint_ids"
    elif kind in {"manual", "method"}:
        loc1, loc2 = left.get("location"), right.get("location")
        route1, route2 = _document_channel(loc1), _document_channel(loc2)
        marker = "/CP2K_INPUT/"
        if (
            loc1
            and loc2
            and marker in loc1
            and marker in loc2
            and loc1.split(marker, 1)[1] != loc2.split(marker, 1)[1]
        ):
            code = "different_input_sections"
        elif route1 and route2 and route1[0] == route2[0] and route1[1] != route2[1]:
            code = "different_document_channels"
            result["document_path"] = route1[0]
            result["channels"] = [route1[1], route2[1]]
            result["passage_comparison"] = _passage_comparison(db, a, b)
        elif left.get("version") and right.get("version") and left["version"] != right["version"]:
            code = "different_version_labels"
        elif loc1 and loc2 and loc1 != loc2:
            code = "different_document_locations"
        elif left.get("member") and right.get("member") and left["member"] != right["member"]:
            code = "different_archive_members"
        else:
            code = "check_section_or_edition"
    else:
        code = "check_source_scope"
    result["verdict"] = code
    return result


SAME_PAYLOAD = """x.kind IN ('manual','paper') AND y.kind=x.kind AND x.asset=y.asset AND length(x.asset)=64
            AND x.asset NOT GLOB '*[^0-9a-f]*'
            AND x.asset=CASE WHEN json_extract(x.meta,'$.member') IS NOT NULL
                THEN json_extract(x.meta,'$.member_sha256') ELSE json_extract(x.meta,'$.sha256') END
            AND y.asset=CASE WHEN json_extract(y.meta,'$.member') IS NOT NULL
                THEN json_extract(y.meta,'$.member_sha256') ELSE json_extract(y.meta,'$.sha256') END"""


def _edges(action, focused):
    if action == "duplicates":
        # Add exact cross-source matches even if the embedding shortlist omitted them.
        # Avoid a Cartesian expansion of methods extracted from a single HTML file.
        match = "WHERE fp=?1 OR target=?1" if focused else ""
        scope = "x.fp=?1 AND x.fp!=y.fp" if focused else "x.fp<y.fp"
        return f"""SELECT fp,target,verdict,cosine,overlap FROM similar {match}
            UNION ALL
            SELECT min(x.fp,y.fp),max(x.fp,y.fp),NULL,NULL,NULL FROM records x
            CROSS JOIN records y INDEXED BY digests ON x.asset=y.asset
            WHERE {scope}
            AND x.active=1 AND y.active=1 AND {SAME_PAYLOAD}
            AND NOT EXISTS (SELECT 1 FROM similar s
                WHERE s.fp=min(x.fp,y.fp) AND s.target=max(x.fp,y.fp))"""
    match = "WHERE a.fp=?1 OR c.fp=?1" if focused else ""
    return f"""SELECT a.fp,c.fp AS target,NULL AS verdict,
                     (a.conditions=c.conditions) AS cosine,
                     CASE WHEN a.unit=c.unit THEN abs(a.amount-c.amount) END AS overlap
              FROM comparisons a JOIN comparisons c ON a.family=c.family AND a.fp<c.fp {match}"""


def candidates(db, action, query, where, args, limit, offset):
    """Filter the requested endpoint before pagination, whichever way the pair was stored."""
    if action not in ("duplicates", "conflicts"):
        raise ValueError("expected a pair query")
    focus = []
    if query:
        row = db.execute("SELECT fp FROM current WHERE id=?", (query,)).fetchone()
        if not row:
            return
        focus = [row["fp"]]
        where += " AND r.id=?"
        args = [*args, query]
    other_where = where.replace("r.", "b.")
    # The predicates above are internal filters. Values, including identifiers, are bound.
    sql = f"""WITH edges AS ({_edges(action, bool(query))}), selected AS (
        SELECT r.rid AS a,b.rid AS b,r.id AS aid,b.id AS bid,
               ({where}) AS left_ok,({other_where}) AS right_ok,
               r.kind IN ('manual','paper') AND r.asset=b.asset AS same,
               s.verdict,s.cosine,s.overlap
          FROM edges s CROSS JOIN current r ON r.fp=s.fp
          CROSS JOIN current b ON b.fp=s.target WHERE b.visibility=r.visibility
        )
        SELECT * FROM selected WHERE left_ok OR right_ok
        ORDER BY {"same DESC," if action == "duplicates" else ""} cosine DESC,overlap DESC,aid,bid
        LIMIT ? OFFSET ?"""
    for item in db.execute(sql, (*focus, *args, *args, limit, offset)):
        ids = (item["a"], item["b"]) if item["left_ok"] else (item["b"], item["a"])
        left, right = (
            db.execute("SELECT * FROM current WHERE rid=?", (rid,)).fetchone() for rid in ids
        )
        yield item, left, right


def describe(db, action, edge, left, right):
    result = dict(
        id=left["id"],
        title=left["title"],
        kind=left["kind"],
        subject=left["subject"],
        level=left["grade"],
        state=left["visibility"],
        fingerprint=left["fp"],
        other=right["id"],
        other_title=right["title"],
        other_fingerprint=right["fp"],
        review_required=True,
    )
    if action == "duplicates":
        proof = identity(db, left, right)
        result.update(
            cosine=edge["cosine"],
            overlap=edge["overlap"],
            candidate_verdict=edge["verdict"],
            identity=proof,
            verdict=proof["verdict"],
        )
    elif left["kind"] == right["kind"] == "review":
        result["identity"] = identity(db, left, right)
    return result
