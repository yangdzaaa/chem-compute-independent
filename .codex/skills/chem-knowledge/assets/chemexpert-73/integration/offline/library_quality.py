"""Quality reports are append-only operator observations. They cannot approve sources."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

from .library_store import digest, local, packed


def normalize_doi(value):
    return re.sub(
        r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", unquote(value.strip()).casefold()
    )


def notice_scope(db):
    dois = {
        normalize_doi(row[0])
        for row in db.execute(
            """SELECT DISTINCT doi FROM current WHERE kind IN ('paper','reference','reaction','dataset')
           AND doi!=''"""
        )
    }
    dois.discard("")
    return dois, digest(packed(sorted(dois)))


def _notice_screen(root):
    name = "integration/notice-screen.json"
    if not (root / name).exists():
        return {}
    return json.loads(local(root, name).read_text("utf8"))


def _publisher_screen(root):
    name = "integration/crossref-updates.json"
    if not (root / name).exists():
        return {}
    return json.loads(local(root, name).read_text("utf8"))


def _publisher_alerts(root, key, fingerprint):
    """Only trace directed publication links, never citations to corrected work."""
    report = _publisher_screen(root)
    edges = [
        (entry, previous)
        for previous, group in ((False, "matches"), (True, "prior_matches"))
        for entry in report.get(group, [])
    ]
    alerts = []
    direct = {m["update_doi"] for m, _ in edges if m["doi"] == key}
    for row, previous in edges:
        if row["doi"] == key:
            role = "original"
        elif row["update_doi"] == key:
            role = "update"
        elif row["doi"] in direct:
            role = "update_of_update"
        else:
            continue
        alerts.append(
            dict(
                **row,
                role=role,
                provider="Crossref",
                previous=previous,
                review_required=True,
                checked_at=report["checked_at"],
            )
        )
    name = "integration/publisher-notes.json"
    if alerts and (root / name).is_file():
        notes = json.loads(local(root, name).read_text("utf8"))["notes"]
        for item in alerts:
            for note in notes:
                if (item["doi"], item["update_doi"]) != (note["doi"], note["update_doi"]):
                    continue
                if item["role"] == "original" and note["fingerprint"] == fingerprint:
                    item["scope_note"] = note
                elif item["role"] == "original":
                    item["scope_version_mismatch"] = True
    return alerts


def formula_notices(rows, alerts):
    """Join by source element and content, not the display position of a formula."""
    for row in rows:
        for alert in alerts:
            for formula in alert.get("scope_note", {}).get("formulas", []):
                if formula["anchor"] == row["anchor"] and formula["element_id"] == row[
                    "location"
                ].get("element_id"):
                    row.setdefault("publisher_updates", []).append(
                        dict(
                            printed_label=formula["label"],
                            update_doi=alert["update_doi"],
                            previous=alert["previous"],
                            review_required=True,
                            automatic_replacement=False,
                        )
                    )


def notice_alerts(root, doi, fingerprint=None):
    if not doi:
        return []
    report = _notice_screen(root)
    key = normalize_doi(doi)
    return _publisher_alerts(root, key, fingerprint) + [
        dict(item, previous=group == "prior_matches", review_required=True)
        for group in ("matches", "prior_matches")
        for item in report.get(group, [])
        if item["doi"] == key
    ]


def events(db: sqlite3.Connection) -> dict:
    log = {}
    for seq, created, payload in db.execute(
        "SELECT seq,created,payload FROM history WHERE action='feedback' ORDER BY seq"
    ):
        for event in json.loads(payload)["feedback"]:
            key = event["event_id"]
            log[key] = {**event, "seq": seq, "created": created}
    return log


def validate(db: sqlite3.Connection, items) -> tuple[dict, list]:
    log = events(db)
    pending = []
    skipped = []
    kinds = {
        "miss",
        "irrelevant",
        "wrong_unit",
        "conflict",
        "stale_source",
        "diagnosis_failed",
        "diagnosis_verified",
        "useful",
        "resolved",
        "reopened",
        "investigated",
    }
    allowed = {
        "event_id",
        "outcome",
        "task",
        "query",
        "id",
        "fingerprint",
        "evidence",
        "evidence_id",
        "evidence_fp",
        "ref",
        "note",
    }
    for item in items:
        if set(item) - allowed or not all(
            isinstance(v, str) and v.strip() and len(v) <= 1500 for v in item.values()
        ):
            raise ValueError("invalid feedback fields")
        outcome = item.get("outcome")
        if not {"task", "outcome", "note"}.issubset(item) or outcome not in kinds:
            raise ValueError("expected task, outcome and note")
        key = item.setdefault("event_id", digest(packed(item)))
        if key in log:
            if any(v != log[key].get(k) for k, v in item.items()) or set(log[key]) - {
                "seq",
                "created",
            } != set(item):
                raise ValueError("conflicting feedback id")
            skipped.append(key)
            continue
        must_bind = outcome in ("resolved", "investigated", "diagnosis_verified") or any(
            k in item for k in ("evidence_id", "evidence_fp")
        )
        if must_bind and not _live(db, item.get("evidence_id"), item.get("evidence_fp")):
            raise ValueError("supply available evidence_id and evidence_fp")
        if item.get("id") and not _live(db, item["id"], item.get("fingerprint"), available=False):
            raise ValueError("feedback needs a current record fingerprint")
        if outcome in ("resolved", "reopened", "investigated"):
            ref = log.get(item.get("ref"))
            if (
                not ref
                or ref["outcome"]
                in ("resolved", "reopened", "useful", "diagnosis_verified", "investigated")
                or item["task"] != ref["task"]
                or not item.get("evidence")
            ):
                raise ValueError("resolution needs a prior issue and verification evidence")
        elif outcome == "miss":
            if not item.get("query"):
                raise ValueError("a miss needs its query")
        else:
            r = db.execute("SELECT fp FROM current WHERE id=?", (item.get("id"),)).fetchone()
            if not r or r[0] != item.get("fingerprint"):
                raise ValueError("feedback needs a current record fingerprint")
            if outcome == "diagnosis_verified" and not item.get("evidence"):
                raise ValueError("missing verification evidence")
        log[key] = item
        pending.append(item)
    return {"feedback": pending, "changes": {}}, skipped


def _live(db, uid, fp, *, available=True):
    row = db.execute("SELECT fp,visibility FROM current WHERE id=?", (uid,)).fetchone()
    return bool(row and row[0] == fp and (not available or row[1] == "available"))


def _open(db, log):
    active = {}
    for key, item in log.items():
        kind = item["outcome"]
        if kind in ("resolved", "investigated", "reopened"):
            ref = item["ref"]
            original = log[ref]
            live = _live(db, item.get("evidence_id"), item.get("evidence_fp"))
            changed = bool(
                original.get("id") and not _live(db, original["id"], original.get("fingerprint"))
            )
            if kind == "resolved" and live and not changed:
                active.pop(ref, None)
            else:
                active[ref] = {
                    **original,
                    "followup": item,
                    "evidence_stale": not live
                    if item.get("evidence_id") or kind == "resolved"
                    else None,
                }
        elif kind not in ("useful", "diagnosis_verified"):
            active[key] = item
    # A later investigation supersedes the summary, not the link from an
    # earlier source revision to a still-open discrepancy.
    for entry in log.values():
        key = (
            entry["ref"]
            if entry["outcome"] in ("resolved", "investigated", "reopened")
            else entry["event_id"]
        )
        if key not in active or not entry.get("evidence_id"):
            continue
        issue = active[key]
        if "followup" not in issue:
            continue
        issue.setdefault("evidence_chain", []).append(
            {
                "event_id": entry["event_id"],
                "outcome": entry["outcome"],
                "id": entry["evidence_id"],
                "fingerprint": entry["evidence_fp"],
                "stale": not _live(db, entry["evidence_id"], entry["evidence_fp"]),
            }
        )
    return active


def open_issues(db):
    """Call once per result page, inside the reader's snapshot transaction."""
    return _open(db, events(db))


def quality_alerts(db, uid, fp, *, issues=None):
    result = []
    if issues is None:
        issues = open_issues(db)
    for issue in issues.values():
        source_match = issue.get("id") == uid and issue.get("fingerprint") == fp
        proof = issue.get("followup", issue)
        bound = proof.get("evidence_id") == uid and proof.get("evidence_fp") == fp
        linked = [
            step["event_id"]
            for step in issue.get("evidence_chain", ())
            if step["id"] == uid and step["fingerprint"] == fp and not step["stale"]
        ]
        if source_match or bound or linked:
            alert = dict(
                event_id=issue["event_id"],
                outcome=issue["outcome"],
                note=issue["note"],
                evidence_id=proof.get("evidence_id"),
                review_required=True,
            )
            if linked:
                alert["linked_events"] = linked
            if "followup" in issue:
                alert["evidence_stale"] = issue["evidence_stale"]
                if issue.get("id") and not _live(db, issue["id"], issue.get("fingerprint")):
                    alert["source_stale"] = True
                elif proof["outcome"] == "investigated" and issue["evidence_stale"] is False:
                    alert["investigation"] = {
                        key: proof[key] for key in ("event_id", "note", "evidence", "evidence_fp")
                    }
            result.append(alert)
    return result


def publication_targets(db: sqlite3.Connection) -> list[dict]:
    """One request per DOI covering each source used by an assessment."""
    grouped = {}
    for row in db.execute("""WITH cited AS (
            SELECT l.target FROM current r JOIN links l ON l.rid=r.rid
            WHERE r.kind='review' AND l.relation IN ('reviews','depends_on')
        ), sources AS (
            SELECT target FROM cited UNION
            SELECT v.id FROM current v JOIN links l ON v.rid=l.rid
            JOIN cited c ON c.target=l.target
            WHERE v.kind='reference' AND l.relation IN ('publication_version','corrects','metadata_for')
        )
        SELECT t.id,t.doi,t.fp FROM current t JOIN sources s ON t.id=s.target
        WHERE t.kind='paper' OR (t.kind IN ('reference','reaction','dataset') AND t.doi!='')
        ORDER BY t.id"""):
        key = row["doi"].casefold() or row["id"]
        if key in grouped:
            grouped[key]["additional_sources"].append({"id": row["id"], "fp": row["fp"]})
        else:
            grouped[key] = {**dict(row), "additional_sources": []}
    return list(grouped.values())


FEED_REVIEWS = {
    "manual_review",
    "publication_alert",
    "topic_review",
    "quarantined",
    "rights_or_identifier_review",
}


def merge_feed_reviews(*groups):
    """Keep independent observations even when an identifier is missing or reused."""
    queue = {}
    for events in groups:
        for event in events:
            status = event["status"]
            uid = event["id"]
            doi = (event.get("doi") or "").strip().casefold()
            fallback = ""
            if not doi and not re.fullmatch(r"paper:PMC\d+", uid):
                fallback = event.get("source_id") or event.get("title") or event.get("observation")
            identity = uid, doi, fallback
            if status in {"existing", "imported", "manual_review"}:
                queue.pop((*identity, "quarantined"), None)
            if status not in FEED_REVIEWS:
                continue
            if status == "quarantined" and (*identity, "manual_review") in queue:
                continue
            key = *identity, status
            # A bare event from a legacy status file must not replace verified details.
            if (
                key not in queue
                or event.get("response_sha256")
                or not queue[key].get("response_sha256")
            ):
                queue[key] = event
    return list(queue.values())


def feed_reviews(record):
    """Older collectors omitted rights checks even in a non-empty review queue."""
    queue = record.get("review_queue", [])
    seen = {v.get("observation") for v in queue}
    response = record.get("response_sha256")
    return merge_feed_reviews(
        queue,
        (
            event
            for pos, event in enumerate(record.get("events", []))
            if not response or f"{response}:{pos}" not in seen
        ),
    )


def _feed_review(db, event):
    """Resolve an observation to current evidence. Keep all original alerts open."""
    result = {key: event.get(key) for key in ("id", "title", "status", "doi", "reason")}
    result.update(
        {
            k: event[k]
            for k in (
                "license",
                "isOpenAccess",
                "receipt_directory",
                "response_sha256",
                "retrieved_at",
                "observation",
                "source_id",
            )
            if k in event
        }
    )
    result["tracking"] = "unlinked"
    uid, doi = event["id"], event.get("doi")
    if event.get("reason") == "identifier_conflict":
        return dict(result, tracking="identity_conflict")
    if (
        event["status"] == "rights_or_identifier_review"
        and event.get("reason") == "missing_license"
        and doi
        and isinstance(event.get("observation"), str)
        and re.fullmatch(r"[0-9a-f]{64}:\d+", event["observation"])
        and event.get("isOpenAccess") == "Y"
    ):
        row = db.execute(
            "SELECT fp,asset,meta FROM current WHERE kind='paper' AND id=? AND doi=? AND visibility='available'",
            (uid, doi.lower()),
        ).fetchone()
        if row:
            metadata = json.loads(row["meta"])
            proof = metadata.get("feed_license")
            if (
                isinstance(proof, dict)
                and isinstance(metadata.get("license"), str)
                and metadata["license"].strip()
                and isinstance(metadata.get("version"), str)
                and metadata["version"].strip()
                and proof.get("observation") == event["observation"]
                and proof.get("doi") == doi.lower()
                and proof.get("version") == metadata.get("version")
                and proof.get("xml_sha256") == row["asset"] == metadata.get("sha256")
                and event["observation"].split(":")[0] == event.get("response_sha256")
            ):
                return dict(
                    result,
                    tracking="verified_license",
                    record=uid,
                    fingerprint=row["fp"],
                    verified_license=metadata["license"],
                    evidence=proof,
                )
    if not doi or event["status"] in ("quarantined", "topic_review", "rights_or_identifier_review"):
        return result
    candidates = db.execute(
        """SELECT id,fp,doi,visibility FROM current WHERE id IN (?,?)""",
        (uid, uid.replace("paper:", "reference:", 1)),
    ).fetchall()
    if not candidates:
        return result
    if len(candidates) != 1 or candidates[0]["doi"].casefold() != doi.casefold():
        return dict(result, tracking="identity_conflict")
    row = candidates[0]
    result.update(record=row["id"], fingerprint=row["fp"])
    if row["visibility"] != "available":
        return dict(result, tracking="held")
    notes = []
    for note in db.execute(
        """SELECT c.id,c.meta,c.fp,l.relation FROM current c JOIN links l ON c.rid=l.rid
        WHERE c.kind='review' AND c.visibility='available' AND l.target=?
        AND l.relation IN ('reviews','depends_on') ORDER BY c.id""",
        (row["id"],),
    ):
        meta = json.loads(note["meta"])
        bound = (
            meta.get("source_fp")
            if note["relation"] == "reviews"
            else next(
                (v.get("fingerprint") for v in meta.get("support", []) if v["id"] == row["id"]),
                None,
            )
        )
        notes.append(
            dict(
                id=note["id"],
                fingerprint=note["fp"],
                binding=("current" if bound == row["fp"] else "changed" if bound else "link_only"),
            )
        )
    return dict(result, tracking="linked" if notes else "indexed", reviews=notes)


def _related_publications(db, targets):
    links = []
    for relation, uid, doi, target, bound, fp, state, parent_state in db.execute(
        """SELECT l.relation,v.id,v.doi,t.id,json_extract(v.meta,'$.corrected_fingerprint'),
        t.fp,v.visibility,t.visibility FROM current v JOIN links l ON v.rid=l.rid
        JOIN current t ON t.id=l.target WHERE v.kind='reference'
        AND l.relation IN ('corrects','publication_version','metadata_for')
        ORDER BY t.id,v.id"""
    ):
        if target in targets and uid in targets:
            links.append(
                dict(
                    source=uid,
                    doi=doi,
                    relation=relation,
                    target=target,
                    available=state == parent_state == "available",
                    target_binding=(
                        "current" if bound == fp else "changed" if bound else "link_only"
                    ),
                )
            )
    return links


def report(db: sqlite3.Connection, root: Path, query: str, limit: int, offset: int) -> dict:
    log = events(db)
    active = _open(db, log)
    hits = []
    for item in active.values():
        if query and query.casefold() not in packed(item).casefold():
            continue
        row = db.execute("SELECT fp FROM current WHERE id=?", (item.get("id"),)).fetchone()
        hits.append(
            {
                **item,
                "evidence_stale": item.get(
                    "evidence_stale",
                    bool(
                        item.get("evidence_id")
                        and not _live(db, item["evidence_id"], item.get("evidence_fp"))
                    ),
                ),
                "revision_changed": bool(
                    item.get("id") and (not row or row[0] != item["fingerprint"])
                ),
            }
        )
    feeds = []
    archived = []
    # A first interrupted page may predate feed-status.json. Keep the published
    # page and its review queue visible until collection has committed the next one.
    folder = root / "integration/feed-recovery"
    if folder.resolve() != folder:
        raise ValueError("invalid feed recovery folder")
    pending_pages = sorted(p.stem for p in folder.glob("*.json"))

    path = root / "integration/feed-status.json"
    if path.is_file() and path.resolve().is_relative_to(root):
        config = root / "integration/feeds.json"
        configured = (
            {digest(packed(item)): item for item in json.loads(config.read_text("utf-8-sig"))}
            if config.is_file() and config.resolve().is_relative_to(root)
            else {}
        )
        previous = json.loads(path.read_text("utf8"))
        for key, rec in previous.items():
            items = [_feed_review(db, event) for event in feed_reviews(rec)]
            resolved = [r for r in items if r["tracking"] == "verified_license"]
            reviews = [r for r in items if r["tracking"] != "verified_license"]
            resolved_info = {"resolved_licenses": resolved} if resolved else {}
            if config.is_file() and key not in configured:
                if reviews or resolved:
                    archived.append(
                        {
                            "feed": rec["feed"],
                            "configuration": key,
                            "review": reviews,
                            **resolved_info,
                        }
                    )
                continue
            feeds.append(
                {
                    "feed": rec["feed"],
                    "last_check": rec["run_at"],
                    "subject": configured.get(key, {}).get("subject", rec.get("subject")),
                    "scope": rec.get("scope", "full"),
                    "pending": len(rec.get("pending", [])),
                    "through": rec.get("through", rec["run_at"][:10]),
                    "error": rec.get("reason"),
                    "remaining_pages": rec.get("cursor", "*") != "*",
                    "review": reviews,
                    **resolved_info,
                    "next_check": rec["next_check"],
                    "counts": dict(Counter(e["status"] for e in rec["events"])),
                }
            )
        for key, definition in configured.items():
            if key not in previous:
                feeds.append(
                    dict(
                        feed=definition["id"],
                        subject=definition["subject"],
                        last_check=None,
                        next_check=None,
                        counts={},
                        pending=0,
                        scope="not_checked",
                    )
                )
    check = root / "integration/publication-status.json"
    publication = {}
    if check.is_file() and check.resolve().is_relative_to(root):
        data = json.loads(check.read_text("utf8"))
        records = []
        targets = {r["id"]: r for r in publication_targets(db)}
        linked = _related_publications(
            db,
            set(targets)
            | {item["id"] for group in targets.values() for item in group["additional_sources"]},
        )
        for entry in data["records"]:
            expected = targets.pop(entry["id"], None)
            if not expected or any(
                entry.get(k, [] if k == "additional_sources" else None) != expected[k]
                for k in expected
            ):
                entry["status"] = "stale"
            records.append(entry)
        records.extend(dict(row, status="not_checked") for row in targets.values())
        publication = {
            "date": data["checked_at"],
            "linked_sources": linked,
            "source_count": sum(1 + len(r.get("additional_sources", [])) for r in records),
            "secondary": {
                e["id"]: e["secondary"]["status"]
                for e in records
                if e["status"] != "stale" and "secondary" in e
            },
            "errors": data.get("errors", []),
            "last_alerts": {e["id"]: e["last_alert"] for e in records if "last_alert" in e},
            "counts": dict(Counter(e["status"] for e in records)),
            "unresolved": [e["id"] for e in records if e["status"] != "no_alert_in_response"],
        }
    screen = _notice_screen(root)
    updates = _publisher_screen(root)
    if screen or updates:
        stamp = notice_scope(db)[1]
        for check in (screen, updates):
            if check:
                check["scope_changed"] = check["scope_sha256"] != stamp
    page = hits[offset : offset + limit]
    return {
        "notice_screen": screen,
        "publisher_updates": updates,
        "publication_checks": publication,
        "open_issues": len(active),
        "outcomes": dict(Counter(e["outcome"] for e in log.values())),
        "hits": page,
        "offset": offset,
        "returned": len(page),
        "next_offset": offset + limit if offset + limit < len(hits) else None,
        "matched": len(hits),
        "feeds": feeds,
        "archived_feed_reviews": archived,
        **({"unfinished_feed_pages": pending_pages} if pending_pages else {}),
        "stale": db.execute(
            "SELECT count(*) FROM current WHERE json_extract(decision,'$.verdict')='stale'"
        ).fetchone()[0],
        "human_decisions": dict(
            db.execute(
                "SELECT json_extract(decision,'$.verdict'),count(*) FROM current WHERE json_extract(decision,'$.reviewer') IS NOT NULL GROUP BY 1"
            )
        ),
    }
