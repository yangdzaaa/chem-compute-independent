"""Resolve citations against the current query page and the canonical indexed text.

A literal citation does not prove entailment. Scientific screens report possible
conflicts for inspection and never confer scientific or publication approval.
"""

# ruff: noqa: RUF001
from __future__ import annotations

import re

from .library_documents import corrected_sources, source_notices
from .library_fields import MAX_REQUIREMENTS, SPAN
from .library_quality import notice_alerts, quality_alerts
from .library_science import VALUE
from .library_store import digest, first_passage, normalized, packed

MAX_QUOTE = 512
MAX_SEGMENTS = 48
SEGMENT = re.compile(r".+?(?:[。！？；，,;!?](?!\d)|(?<!\d)\.(?=\s|$)|\n|$)", re.S)
STATISTICS = {
    "standard_deviation": re.compile(r"标准差|标准偏差|\bstandard deviations?\b", re.I),
    "variance": re.compile(r"(?<!协)(?<!均)方差|\bvariances?\b", re.I),
    "standard_error": re.compile(r"标准误|\bstandard errors?\b", re.I),
    "confidence_interval": re.compile(r"置信区间|\bconfidence intervals?\b", re.I),
}
SIGNED = re.compile(
    r"有符号|带符号|保留[正负]*符号|\bsigned (?:percent(?:age)? |relative )?(?:deviation|difference|error)",
    re.I,
)
ABSOLUTE = re.compile(r"绝对值|绝对误差|\babsolute (?:value|deviation|difference|error)", re.I)
SD_AS_VARIANCE = re.compile(
    r"(?:标准差|标准偏差)(?:就是|是|即为?|等于|代表|为|指)(?:(?!不|非|的平方|平方根|开方)[^,.;。!?？]){0,18}?(?<!协)方差(?!\s*的?\s*(?:正?平方根|开方))"
    r"|\bstandard deviation (?:is|equals|means) (?:the )?variance\b(?! (?:raised|to))",
    re.I,
)
TAKE_ABSOLUTE = re.compile(
    r"(?<![不无未勿非禁])(?<!不可)(?:可(?:以)?|应(?:该)?|需要|建议|须|必须|允许)(?:直接|先|明确)?(?:取|使用|采用|改用|转换为)绝对值"
    r"|\b(?:can|should|must) (?:use|take) (?:the )?absolute value\b",
    re.I,
)


def _screens(req, quote, context):
    """Separate the requested quantity from generated text. Never infer the author's intent."""
    flags = []
    if statistic := req.get("statistic"):
        markers = [name for name, pattern in STATISTICS.items() if pattern.search(quote)]
        if len(markers) != 1:
            flags.append("statistic_unclear")
        elif markers != [statistic]:
            flags.append("statistic_mismatch")
    answer = normalized(req.get("answer", ""))
    if SD_AS_VARIANCE.search(answer):
        flags.append("standard_deviation_as_variance")
    if SIGNED.search(context) and (
        req.get("transform") == "absolute" or TAKE_ABSOLUTE.search(answer)
    ):
        flags.append("signed_quantity_as_absolute")
    elif req.get("transform") == "signed" and not SIGNED.search(quote):
        flags.append("signed_basis_unclear")
    elif req.get("transform") == "absolute" and not ABSOLUTE.search(quote):
        flags.append("absolute_basis_unclear")
    return flags


def _validate(req):
    if not isinstance(req, dict):
        raise ValueError("expected an evidence requirement")
    keys = set(req)
    if keys - {
        "span_id",
        "passage_id",
        "quote",
        "start",
        "min_chars",
        "max_chars",
        "answer",
        "statistic",
        "transform",
    }:
        raise ValueError("unknown evidence requirement")
    if "span_id" in req:
        if keys & {"passage_id", "quote", "start"}:
            raise ValueError("choose a span ID or a literal quote, not both")
    elif not {"passage_id", "quote"} <= keys:
        raise ValueError("supply span_id or passage_id and quote")
    for key in keys & {"passage_id", "span_id"}:
        if not isinstance(req[key], str) or not re.fullmatch("[0-9a-f]{64}", req[key]):
            raise ValueError("invalid evidence ID")
    for key, size in (("quote", MAX_QUOTE), ("answer", 2048)):
        if key in req and (
            not isinstance(req[key], str) or not req[key].strip() or len(req[key]) > size
        ):
            raise ValueError(f"invalid evidence {key}")
    low = req.get("min_chars", 1)
    high = req.get("max_chars", MAX_QUOTE)
    if type(low) is not int or type(high) is not int or not 1 <= low <= high <= MAX_QUOTE:
        raise ValueError("invalid quotation length bounds")
    if "start" in req and (type(req["start"]) is not int or req["start"] < 0):
        raise ValueError("expected a zero-based character offset")
    if "statistic" in req and req["statistic"] not in tuple(STATISTICS):
        raise ValueError("unsupported statistic")
    if "transform" in req and req["transform"] not in ("signed", "absolute"):
        raise ValueError("expected signed or absolute")


def _span(pid, start, text):
    return dict(
        span_id=digest(packed([pid, start, text])), start=start, end=start + len(text), text=text
    )


def _segments(text, pid):
    spans = []
    partial = False
    for m in SEGMENT.finditer(text):
        clause = m[0].strip()
        if not clause:
            continue
        if len(spans) >= MAX_SEGMENTS:
            return spans, True
        if len(clause) > MAX_QUOTE:
            partial = True
            continue
        spans.append(_span(pid, m.start() + len(m[0]) - len(m[0].lstrip()), clause))
    return spans, partial


def _resolve(req, passages, spans, query):
    if "span_id" in req:
        if req["span_id"] not in spans:
            return {"status": "unknown_span"}
        pid, span = spans[req["span_id"]]
        record = passages[pid]
    else:
        pid = req["passage_id"]
        if pid not in passages:
            return {"status": "unknown_passage"}
        record = passages[pid]
        quote = req["quote"]
        text = record["excerpt"]
        start = req.get("start", text.find(quote))
        if start < 0 or not text.startswith(quote, start):
            return {"status": "quote_mismatch"}
        if "start" not in req and text.find(quote, start + 1) >= 0:
            return {"status": "ambiguous_quote"}
        span = _span(pid, start, quote)
        if span["span_id"] not in spans:
            # Only advertise reusable IDs for the spans proposed on this page.
            del span["span_id"]
    flags = _screens(req, span["text"], query + "\n" + record["excerpt"])
    # A literal suffix such as "5 eV" can come from an exponent, not a measurement.
    start, end = span["start"], span["end"]
    if any(
        m.start() < start < m.end() or m.start() < end < m.end()
        for m in SPAN.finditer(record["excerpt"])
    ):
        flags.append("partial_numeric_span")
    if any(m.start(3) < end < m.end(3) for m in VALUE.finditer(record["excerpt"])):
        flags.append("partial_unit")
    flags.extend(record["review_flags"])
    if not req.get("min_chars", 1) <= len(span["text"]) <= req.get("max_chars", MAX_QUOTE):
        flags.append("length_out_of_range")
    return {
        "status": "needs_review" if flags else "located",
        "flags": flags,
        "citation": {
            **span,
            "kind": record["kind"],
            **{k: record[k] for k in ("trace_query", "quote_origin") if k in record},
            "human_reviewed": record["human_reviewed"],
            "review_sources": record["review_sources"],
            "support_sources": record["support_sources"],
            "review_flags": record["review_flags"],
            **{k: record[k] for k in WARNING_KEYS if record.get(k)},
            **{k: record[k] for k in ("id", "fingerprint", "part", "locator", "passage_id")},
        },
    }


def _origins(db, rid, item):
    """A legacy link without a pinned version is not a verified source binding."""
    if item["kind"] != "review":
        return []
    sources = []
    for target, fp in db.execute(
        """SELECT l.target,r.fp FROM links l LEFT JOIN current r
            ON r.id=l.target AND r.visibility='available'
            WHERE l.rid=? AND l.relation='reviews' ORDER BY l.target""",
        (rid,),
    ):
        expected = item.get("source_fp")
        if not fp:
            binding = "unavailable"
        elif not expected:
            binding = "link_only"
        else:
            binding = "same_version" if expected == fp else "changed"
        sources.append(dict(id=target, fingerprint=fp, binding=binding))
    if not sources:
        sources.append({"binding": "unavailable"})
    return sources


WARNING_KEYS = (
    "publication_notices",
    "quality_alerts",
    "jats_notices",
    "notice_alerts",
    "comparison_alerts",
    "corrected_sources",
)


def _support(db, rid, item):
    """Retain every versioned dependency, even if its link has disappeared."""
    if item["kind"] != "review":
        return []
    pinned = {s["id"]: s["fingerprint"] for s in item.get("support", [])}
    links = dict(
        db.execute(
            """SELECT l.target, v.fp FROM links l LEFT JOIN current v
        ON v.id=l.target AND v.visibility='available'
        WHERE l.rid=? AND l.relation='depends_on'""",
            (rid,),
        )
    )
    sources = []
    for uid in sorted(links.keys() | pinned.keys()):
        fp = links.get(uid)
        if not fp:
            status = "unavailable"
        elif uid not in pinned:
            status = "link_only"
        else:
            status = "same_version" if fp == pinned[uid] else "changed"
        sources.append(
            dict(id=uid, fingerprint=fp, expected_fingerprint=pinned.get(uid), binding=status)
        )
    return sources


def _warnings(db, root, hit):
    """Keep publication scope distinct from quality reports and unknown source versions."""
    flags = []
    refs = hit["review_sources"] + hit["support_sources"]
    if any(p["binding"] in ("changed", "unavailable") for p in refs):
        flags.append("review_source_requires_check")
    if any(p["binding"] == "link_only" for p in refs):
        flags.append("review_source_unpinned")
    for source in refs:
        if source["binding"] not in ("same_version", "link_only"):
            continue
        uid, fp = source["id"], source["fingerprint"]
        row = db.execute(
            "SELECT doi,kind FROM current WHERE id=? AND fp=? AND visibility='available'", (uid, fp)
        ).fetchone()
        if not row:
            continue
        upstream = {
            "quality_alerts": quality_alerts(db, uid, fp),
            "notice_alerts": notice_alerts(root, row["doi"], fp),
        }
        if row["kind"] in ("paper", "reference"):
            upstream["jats_notices"] = source_notices(db, fp)
            upstream["corrected_sources"] = corrected_sources(db, uid)
        source.update({k: v for k, v in upstream.items() if v})
    for alert in hit.get("publication_notices", []):
        if alert["relation"] == "corrects":
            scope = alert.get("scope", "check_original")
            flags.append("correction_" + scope)
    for entry in [hit, *refs]:
        if entry.get("corrected_sources"):
            flags.append("correction_record")
        if entry.get("quality_alerts") or any(
            s["quality_alerts"] for s in entry.get("corrected_sources", [])
        ):
            flags.append("open_quality_issue")
        if entry.get("notice_alerts"):
            flags.append("publication_notice_requires_check")
        for note in entry.get("jats_notices", []):
            if note.get("review_required"):
                flags.append(
                    "cited_reference_notice"
                    if note.get("scope") == "cited_reference"
                    else "article_notice"
                )
    if hit.get("comparison_alerts"):
        flags.append("comparison_requires_check")
    return list(dict.fromkeys(flags))


def passage_id(result, uid, fp, part, text):
    return digest(packed([result["base"], result["snapshot"], uid, fp, part, digest(text)]))


def review_context(db, root, rid, hit):
    hit["review_sources"] = _origins(db, rid, hit)
    hit["support_sources"] = _support(db, rid, hit)
    hit["review_flags"] = _warnings(db, root, hit)


def evidence_view(db, root, result, requirements):
    """Re-read raw passages in the same transaction. FTS snippets may contain markup."""
    if requirements is not None:
        if not isinstance(requirements, list) or not 1 <= len(requirements) <= MAX_REQUIREMENTS:
            raise ValueError("supply 1 to 32 evidence requirements")
        for req in requirements:
            _validate(req)
    hits = []
    passages = {}
    spans = {}
    for item in result["hits"]:
        row = db.execute(
            "SELECT rid FROM current WHERE id=? AND fp=? AND visibility='available'",
            (item["id"], item["fingerprint"]),
        ).fetchone()
        if not row:
            raise ValueError("source unavailable for citation")
        loc, text = first_passage(db, row[0], item["part"])
        pid = passage_id(result, item["id"], item["fingerprint"], item["part"], text)
        parts, truncated = _segments(text, pid)
        hit = {
            **item,
            "passage_id": pid,
            "excerpt": text,
            "locator": loc or item["locator"],
            "spans": parts,
            "spans_truncated": truncated,
        }
        review_context(db, root, row[0], hit)
        passages[pid] = hit
        spans.update({p["span_id"]: (pid, p) for p in hit["spans"]})
        hits.append(hit)
    view = {
        **result,
        "action": "evidence",
        "source_action": result["action"],
        "hits": hits,
        "scope": "current_page_of_indexed_passages",
        "interpretation_required": True,
        "answer_verified": False,
        "authorizes_execution": False,
    }
    if requirements is not None:
        view["selection"] = [
            _resolve(req, passages, spans, result["query"]) for req in requirements
        ]
    return view
