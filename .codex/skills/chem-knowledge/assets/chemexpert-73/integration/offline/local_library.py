"""Bounded, read-only search and source navigation for programs and agents."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from . import library_diagnostics as diagnostics
from . import library_documents as documents
from . import library_science as scientific
from . import library_terms as terminology
from .library_neural import lead, model_root, nearest, rerank, text_for
from .library_quality import formula_notices, notice_alerts, quality_alerts
from .library_reactions import parse_reaction_query, role_matches
from .library_store import (
    ALIASES,
    KINDS,
    LEVELS,
    STATES,
    SUBJECTS,
    VERSION,
    connect,
    embed,
    embedding_matrix,
    first_passage,
    index_only,
    library_root,
    local,
    normalized,
    snapshot,
    tokenize,
)

ACTIONS = (
    "search",
    "browse",
    "get",
    "related",
    "sources",
    "compare",
    "cases",
    "diagnose",
    "review",
    "status",
    "history",
    "quality",
    "workflow",
    "explore",
    "duplicates",
    "assertions",
    "conflicts",
    "science",
    "citations",
    "tables",
    "sections",
    "formulas",
    "fields",
    "evidence",
    "corrections",
    "trace",
)
MODES = ("hybrid", "lexical", "semantic", "lsa", "neural", "domain")


def _expression(query: str, *, max_terms: int = 12) -> str:
    query = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", normalized(query), flags=re.I)
    parts = query.split()
    if not parts or len(parts) > max_terms or len(query) > 240:
        raise ValueError(f"expected 1-{max_terms} search terms, at most 240 characters")

    def quoted(term: str) -> str:
        return '"' + term.replace('"', '""') + '"'

    clauses = []
    for item in parts:
        if not any(ch.isalnum() for ch in item):
            raise ValueError("empty search term")
        choices = [item, tokenize(item).strip()]
        for cn, en in ALIASES.items():
            if item == cn:
                choices.append(en)
            elif item.casefold() == en.casefold():
                choices.extend([cn, tokenize(cn)])
        clauses.append("(" + " OR ".join(quoted(v) for v in dict.fromkeys(choices)) + ")")
    return " AND ".join(clauses)


def _filters(
    kind: str, subject: str, source: str, min_level: int, state: str, action: str
) -> tuple[str, list]:
    sql = ["r.visibility=?"]
    values: list[Any] = [state]
    for field, v in (
        ("kind", kind if kind != "all" else ""),
        ("subject", subject),
    ):
        if v:
            sql.append(f"r.{field}=?")
            values.append(v)
    if source:
        sql.append("(r.source=? OR r.rid IN (SELECT rid FROM aliases WHERE source=?))")
        values.extend([source, source])
    if action == "search" and kind == "all":
        sql.append("r.kind!='attachment'")
    if min_level:
        sql.append("r.grade>=?")
        values.append(min_level)
    if action == "review":
        sql.append("r.grade<5")
    if action == "diagnose":
        sql.append("r.kind IN ('diagnostic','correction','test','review')")
    if action == "cases":
        sql.append("r.kind='case'")
    return " AND ".join(sql), values


def _lexical(
    db: sqlite3.Connection,
    expression: str,
    where: str,
    args: list,
    cap: int,
    *,
    reviews_only: bool = False,
    checks=(),
    proofs=None,
) -> dict:
    # Rank passages, then collapse repeated hits per work. The limit applies to works.
    # Bound review-only searches before FTS ranks common tokens in the full corpus.
    bounds = ""
    params = (expression, *args)
    if reviews_only:
        span = db.execute(
            "SELECT min(seq),max(seq) FROM current r JOIN spans s ON s.rid=r.rid WHERE r.kind='review'"
        ).fetchone()
        bounds = " AND p.rowid BETWEEN ? AND ?"
        params += tuple(span)
    sql = f"""SELECT r.rid,p.rowid FROM passages p CROSS JOIN current r ON r.rid=p.rid
          WHERE passages MATCH ? AND {where}{bounds} ORDER BY rank"""
    matches = {}
    for rid, seq in db.execute(sql, params):
        if rid in matches:
            continue
        if checks:
            # Verify the exact ranked passage, never another part of the work.
            fields = db.execute(
                "SELECT r.title,r.tags,p.body FROM current r JOIN passages p ON p.rid=r.rid WHERE p.rowid=?",
                (seq,),
            ).fetchone()
            found = [term.verify(*fields) for term in checks]
            if not all(found):
                continue
            if proofs is not None:
                proofs[rid] = found
        matches[rid] = seq
        if len(matches) >= cap:
            break
    return matches


def _semantic(db: sqlite3.Connection, query: str, where: str, args: list, cap: int) -> dict:
    import numpy as np

    q = embed(db, query)
    if q is None:
        return {}
    sql = f"SELECT v.rid,v.embedding FROM vectors v JOIN current r ON r.rid=v.rid WHERE {where}"
    rows = db.execute(sql, args).fetchall()
    if not rows:
        return {}
    matrix = embedding_matrix(rows, len(q))
    scores = np.einsum("ij,j->i", matrix, q)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite embedding similarity")
    best = np.argsort(-scores, kind="stable")[:cap]
    return {rows[i][0]: float(scores[i]) for i in best if scores[i] >= 0.35}


def _hit(
    db: sqlite3.Connection,
    root: Path,
    row: sqlite3.Row,
    *,
    part: int = 0,
    detail: bool = False,
    match: tuple[str, int] | None = None,
) -> dict:
    meta = json.loads(row["meta"])
    path = None if index_only(root) else local(root, meta["file"])
    rid = row["rid"]
    if match:
        expr, seq = match
        loc, text = db.execute(
            """SELECT locator,snippet(passages,3,'[',']',' … ',44)
                               FROM passages WHERE rowid=? AND passages MATCH ?""",
            (seq, expr),
        ).fetchone()
        part = db.execute("SELECT part FROM spans WHERE seq=?", (seq,)).fetchone()[0]
    else:
        loc, text = first_passage(db, rid, part)
    human = row["grade"] == 5
    result = {
        **meta,
        "id": row["id"],
        "title": row["title"],
        "kind": row["kind"],
        "subject": row["subject"],
        "state": row["visibility"],
        "level": row["grade"],
        "level_label": LEVELS[row["grade"]],
        "fingerprint": row["fp"],
        "revision": row["revision"],
        "source_id": row["source"],
        "part": part,
        "locator": loc or meta.get("locator", ""),
        "excerpt": text if detail else text[:640],
        "local_file": str(path) if path is not None else None,
        "human_reviewed": human,
    }
    if (
        row["kind"] in ("case", "diagnostic")
        and meta.get("engine") == "ORCA"
        and (diagnostic := diagnostics.evidence(diagnostics.load(root), row))
    ):
        result["case_diagnostic"] = diagnostic
    if row["kind"] == "review" and row["visibility"] == "available":
        result.update(trace_query=dict(action="trace", query=row["id"]), quote_origin="review_note")
    if path is None:
        result["original_status"] = "not_bundled"
    if row["kind"] == "reaction" and meta.get("basis") == "image endpoints":
        path_checks = None
        if scientific.ready(db):
            audit = db.execute(
                "SELECT json_extract(detail,'$.source_audit.checks') FROM science WHERE fp=?",
                (row["fp"],),
            ).fetchone()
            if audit and audit[0]:
                path_checks = json.loads(audit[0])
        result["path_check"] = path_checks or {"flags": ["path_review_missing"]}
        result["eligible_for_absolute_reference_substitution"] = False
        result["limitations"] = (
            meta.get("limitations", "")
            + " 能量差只沿同一组离散图像计算。附带参照不得直接替换路径端点。未报告的能垒保持缺失。"
        )
    if meta.get("converged") is False:
        result["last_step_energy"] = result.pop("energy_source", None)
        result["eligible_for_ranking"] = False
    if (
        row["kind"] in ("paper", "review", "reference", "structure", "reaction")
        and row["visibility"] == "available"
    ):
        alerts = scientific.context_alerts(db, row["id"])
        if alerts:
            result["comparison_alerts"] = alerts
    if row["kind"] in ("paper", "review", "reference"):
        embedded = documents.source_notices(db, row["fp"])
        if embedded:
            result["jats_notices"] = embedded
        if row["kind"] == "reference" and (targets := documents.corrected_sources(db, row["id"])):
            result["corrected_sources"] = targets
        refs = documents.notices(db, row["id"])
        if refs:
            result["publication_notices"] = refs
    if (
        row["kind"]
        in ("paper", "review", "reference", "diagnostic", "case", "reaction", "structure")
        and row["visibility"] == "available"
    ):
        warnings = quality_alerts(db, row["id"], row["fp"])
        if warnings:
            result["quality_alerts"] = warnings
    if notices := notice_alerts(root, row["doi"], row["fp"]):
        result["notice_alerts"] = notices
    if row["decision"]:
        result["decision"] = json.loads(row["decision"])
    if detail:
        result["science"] = scientific.detail(db, row["fp"])
        result["parts"] = db.execute("SELECT count(*) FROM spans WHERE rid=?", (rid,)).fetchone()[0]
        result["links"] = [
            dict(x)
            for x in db.execute(
                """SELECT l.target AS id,l.relation,r.visibility AS state
            FROM links l JOIN current r ON r.id=l.target WHERE l.rid=? ORDER BY (l.relation='reviews') DESC,l.target LIMIT 50""",
                (rid,),
            )
        ]
    return result


def _phrases(text: str) -> set[str]:
    terms = set(re.findall(r"[A-Za-z][A-Za-z0-9_+.-]{1,}|[0-9]{2,}", text.lower()))
    for cn in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        terms.update(cn[i : i + 2] for i in range(len(cn) - 1))
    return terms - {
        "an",
        "of",
        "the",
        "on",
        "for",
        "in",
        "to",
        "by",
        "with",
        "is",
        "at",
        "are",
        "and",
        "from",
        "how",
        "如何",
        "什么",
        "怎么",
        "是否",
        "为什么",
        "可以",
        "需要",
    }


def _question_terms(text: str) -> set[str]:
    # FTS unicode61 splits compounds at hyphens. Match the same tokens in metadata.
    return _phrases(normalized(text).replace("-", " "))


_SUBJECT_TERMS = set().union(*map(_question_terms, SUBJECTS))
# A single element character can corroborate a longer term, never seed a search.
_ELEMENT_CHARS = frozenset(
    "氢氦锂铍硼碳氮氧氟氖钠镁铝硅磷硫氯氩钾钙钪钛钒铬锰铁钴镍铜锌镓锗砷硒溴氪"
    "铷锶钇锆铌钼锝钌铑钯银镉铟锡锑碲碘氙铯钡镧铈镨钕钷钐铕钆铽镝钬铒铥镱镥"
    "铪钽钨铼锇铱铂金汞铊铅铋钋砹氡钫镭锕钍镤铀镎钚"
)
_NOISE = frozenset(
    [
        "一个",
        "这个",
        "判断",
        "进行",
        "使用",
        "得到",
        "直接",
        "计算",
        "检查",
        "查询",
        "问题",
        "结果",
        "能否",
        "影响",
        "还是",
        "哪些",
        "模型",
        "数据",
        "can",
        "should",
        "what",
        "why",
        "where",
        "does",
        "when",
        "that",
        "this",
    ]
)


def _question_matches(
    db: sqlite3.Connection,
    query: str,
    where: str,
    args: list,
    cap: int,
    hints: list,
    proofs: dict,
    reviews_only: bool,
) -> dict[int, tuple[float, list[str]]]:
    """Recover natural questions when no passage contains all the literal phrases."""
    query = normalized(query).lower()
    if re.search(r"10\.\d{4,9}/|https?://|[a-z]+:\S+|pmc\d+|[a-f\d]{32}", query):
        return {}
    terms = {
        word
        for word in _question_terms(query)
        if re.fullmatch(r"[a-z][a-z0-9_]+|[\u4e00-\u9fff]{2}", word)
        and not any(particle in word for particle in "的了吗")
    } - _NOISE
    # Add at most one normalized token per verified name group.
    terms.update(t.options[0].lower() for t in hints)
    specific = terms - _SUBJECT_TERMS
    if len(terms) < 3 or len(specific) < 2:
        return {}
    # Titles and tags are indexed character by character. Raw Chinese prose is not,
    # so include the first passage of the short, curated review notes separately.
    probes = sorted(terms, key=lambda t: (-len(t), t))[:40]
    expr = "{title tags} : (" + " OR ".join(f'"{tokenize(t).strip()}"' for t in probes) + ")"
    ids = [] if reviews_only else list(_lexical(db, expr, where, args, min(240, cap * 3)))
    marks = ",".join("?" for _ in ids)
    records = db.execute(
        f"""SELECT r.rid,r.title,r.tags FROM current r WHERE r.rid IN ({marks})""", ids
    )
    texts = {rid: (title, tags, "") for rid, title, tags in records}
    reviews = db.execute(
        f"""SELECT r.rid,r.title,r.tags,substr(p.body,1,640) FROM current r
            CROSS JOIN spans s ON s.rid=r.rid AND s.part=0
            CROSS JOIN passages p ON p.rowid=s.seq
            WHERE r.kind='review' AND {where}""",
        args,
    )
    for rid, title, tags, body in reviews:
        texts[rid] = (title, tags, body)
    matches = {}
    for rid, (title, tags, body) in texts.items():
        heading = terms & _question_terms(title)
        labels = heading | (terms & _question_terms(tags))
        found = labels | (terms & _question_terms(body))
        if hints:
            for hint in hints:
                code = hint.options[0].lower()
                heading.discard(code)
                labels.discard(code)
                found.discard(code)
                if match := hint.verify(title, tags, body):
                    if match["field"] == "title":
                        heading.add(code)
                    if match["field"] != "body":
                        labels.add(code)
                    found.add(code)
                    proofs.setdefault(rid, []).append(match)
        distinctive = found & specific
        if not distinctive:
            continue
        elements = _ELEMENT_CHARS.intersection(query, title).difference("".join(found))
        # A single term from a subject name or a lone element is insufficient.
        # Require a second signal in the title for short and bilingual queries.
        names = {token for token in labels if token.isascii()}
        if len(distinctive) < 2 and not (
            (elements and heading & specific) or (len(heading) > 1 and names & specific & heading)
        ):
            continue
        if (
            len(found) < 3
            and len(terms) > 10
            and not (names or elements or (heading and labels == found))
        ):
            continue
        score = (
            len(distinctive)
            + 0.3 * len(labels & specific)
            + 0.4 * len(heading & specific)
            + len(elements)
            + len(names)
        ) / len(specific)
        matches[rid] = (score, sorted(found | elements))
    best = sorted(matches, key=lambda r: (-matches[r][0], r))[:cap]
    return {rid: matches[rid] for rid in best}


def _domain_rank(db: sqlite3.Connection, query: str, rows: dict, scores: dict) -> set[int]:
    terms = _phrases(query)
    concepts = set(scientific.entities(normalized(query)))
    matched = set()
    for rid, row in rows.items():
        title = row["title"]
        tags = row["tags"][:260]
        fields = title + " " + tags
        hits = terms & _phrases(fields)
        direct = terms & _phrases(title)
        overlap = concepts & scientific.entities(fields).keys()
        if hits or overlap:
            matched.add(rid)
        scores[rid] += 0.117 * len(hits) / max(1, len(terms)) + 0.045 * len(direct) / max(
            1, len(terms)
        )
        scores[rid] += 0.073 * len(overlap) / max(1, len(concepts))
        if row["kind"] in ("test", "question"):
            scores[rid] -= 0.047
    return matched


def _rank(
    db: sqlite3.Connection,
    root: Path,
    query: str,
    mode: str,
    where: str,
    args: list,
    limit: int,
    offset: int,
    kind: str,
) -> tuple[list, str, int | None]:
    # Hybrid requests also contain natural-language questions. Keep every term,
    # bounded by the question probe budget and the shared character limit.
    expr = _expression(query, max_terms=40 if mode == "hybrid" else 12)
    cap = max(60, limit + offset + 20)
    exact_id = bool(
        re.fullmatch(
            r"(?:[a-fA-F0-9]{32,64}|PMC\d+|(?:https?://doi.org/)?10\.\d+/.+|UmVhY3Rpb2\S+|[a-z]+:\S+)",
            query,
            re.I,
        )
    )
    technical = bool(re.fullmatch(r"[A-Z][A-Z0-9_]{2,}", query))
    reviews_only = kind == "review"
    guards = terminology.guards(query) if mode == "hybrid" else []
    lex = (
        _lexical(db, expr, where, args, cap, reviews_only=reviews_only, checks=guards)
        if mode in ("hybrid", "lexical")
        else {}
    )
    proofs = {}
    hints = []
    title_words = set()
    if mode == "hybrid" and not exact_id:
        names, rest = terminology.lookup(query)
        # A stored bilingual alias (e.g. Faradaic efficiency) can otherwise hide
        # papers using the short form (FE) with the same additional keywords.
        supplement = (
            kind in ("all", "paper") and rest and any(not term.query.isascii() for term in names)
        )
        if names and (not lex or supplement):
            clauses = [term.clause() for term in names]
            if (
                rest
                and all(any(c.isalnum() for c in word) for word in rest.split())
                and len(rest.split()) <= 12
            ):
                clauses.append(_expression(rest))
            elif rest:
                clauses.clear()
            if clauses:
                expanded = " AND ".join(clauses)
                expanded_hits = _lexical(
                    db,
                    expanded,
                    where,
                    args,
                    cap,
                    reviews_only=reviews_only,
                    checks=[*names, *terminology.guards(rest)],
                    proofs=proofs,
                )
                if expanded_hits:
                    lex, expr = expanded_hits, expanded
                    title_words = {
                        word for word in _question_terms(rest) if word.isascii() and len(word) >= 3
                    }
            if not lex:
                hints = terminology.question_terms(query, names)
        if not lex and (
            (guards and len(query.split()) == 1)
            or (names and not rest)
            or terminology.code_variant(query)
        ):
            return [], mode, None
    vector = {}
    model = model_root(db) if mode not in ("lexical", "lsa") else None
    if mode in ("neural", "domain") and model is None:
        raise ValueError("neural model directory unavailable")
    if mode == "hybrid" and (exact_id or (technical and lex) or proofs or (guards and lex)):
        mode = "lexical"
        model = None
    partial = {}
    if mode == "hybrid" and not lex and not technical:
        partial = _question_matches(db, query, where, args, cap, hints, proofs, reviews_only)
    linked_text = {}
    if mode == "hybrid" and not lex and kind in {"all", "review"} and not technical:
        linked_text = terminology.source_matches(db, query, where, args, cap)
    focus = None
    focused = set()
    if mode == "hybrid" and kind in {"all", "review"} and not exact_id and not technical:
        focus = terminology.review_focus(query)
        if focus:
            # Recover bilingual headings even without a vector model or a shared token.
            # Apply the same visibility, subject and provenance filters before paging.
            headings = db.execute(
                f"SELECT r.rid,r.title FROM current r WHERE r.kind='review' AND {where}", args
            )
            focused = {rid for rid, title in headings if terminology.review_heading(focus, title)}
    domain = mode == "domain" or (
        mode == "hybrid"
        and kind in ("paper", "method")
        and bool(dict(db.execute("SELECT * FROM config")).get("projection"))
    )
    if model is not None:
        try:
            vector = nearest(db, model, query, where, args, cap, domain=domain)
        except (ImportError, FileNotFoundError) as exc:
            if mode in ("neural", "domain"):
                raise ValueError("missing neural retrieval dependency or model") from exc
            model = None
    if mode != "lexical" and model is None:
        try:
            vector = _semantic(db, query, where, args, cap)
            if mode == "semantic":
                mode = "lsa"
        except ImportError:
            if mode != "hybrid":
                raise ValueError("semantic search requires NumPy") from None
            if not partial and not linked_text and not focused:
                mode = "lexical"
    scores = {rid: 3 / (20 + n) for n, rid in enumerate(lex)}
    for rid, (coverage, _) in partial.items():
        scores[rid] = (0.035 + 0.10 * coverage) if model else (0.04 + 0.32 * coverage)
    for rid, (coverage, _, _) in linked_text.items():
        scores[rid] = max(
            scores.get(rid, 0), (0.035 + 0.10 * coverage) if model else (0.04 + 0.32 * coverage)
        )
    for n, (rid, score) in enumerate(vector.items()):
        if mode == "hybrid" and rid not in lex and (exact_id or (model is None and score < 0.58)):
            continue
        scores[rid] = scores.get(rid, 0) + ((1.6 if model else 1) * score) / (20 + n)
    if mode == "hybrid" and lex:
        ids = list(lex)[:5]
        marks = ",".join("?" for _ in ids)
        linked = db.execute(
            f"""SELECT DISTINCT r.rid FROM current r JOIN links l ON l.rid=r.rid
                    JOIN current t ON t.id=l.target WHERE t.rid IN ({marks}) AND {where}""",
            (*ids, *args),
        )
        for (rid,) in linked:
            if rid in scores:
                scores[rid] += 0.009
    for rid in sorted(focused):
        # Specific concept matches carry the same weight as an exact heading.
        # A broad rate-control topic can span several distinct reviews.
        if len(focused) == 1 and focus != "rate_control":
            scores[rid] = max(scores.get(rid, 0), 3 / 20) + 0.4
        else:
            scores[rid] = scores.get(rid, 0) + 0.073 + 0.045
    rows = {}
    for rid in scores:
        row = db.execute("SELECT * FROM current WHERE rid=?", (rid,)).fetchone()
        rows[rid] = row
        if mode in ("semantic", "neural", "lsa", "domain"):
            continue
        if rid in lex:
            # A discriminating title match beats repetition in a long paper.
            # Do not add the expanded concept twice or discard body-only hits.
            if title_words:
                overlap = title_words & _question_terms(row["title"])
                scores[rid] += 0.10 * len(overlap) / len(title_words)
            if query.casefold() in (
                row["title"].casefold(),
                row["id"].casefold(),
                row["id"].split(":", 1)[1].casefold(),
                row["doi"],
            ):
                scores[rid] += 0.4
            if (
                row["kind"] == "paper"
                and row["doi"]
                and query.casefold().removeprefix("https://doi.org/") == row["doi"]
            ):
                scores[rid] += 0.6
            if row["grade"] >= 3:
                scores[rid] += 0.035
            if row["kind"] in ("test", "question"):
                scores[rid] -= 0.035
    matched = _domain_rank(db, query, rows, scores) if mode == "hybrid" else set()
    logits = {}
    if mode == "hybrid" and model and scores:
        candidates = sorted(scores, key=scores.get, reverse=True)[:24]
        texts = []
        for rid in candidates:
            if rid in lex:
                body = db.execute(
                    "SELECT body FROM passages WHERE rowid=?", (lex[rid],)
                ).fetchone()[0]
            elif rid in linked_text:
                body = linked_text[rid][2]
            else:
                body = lead(db, rows[rid])
            texts.append(text_for(rows[rid], body))
        try:
            values = rerank(model, query, texts)
        except FileNotFoundError:
            values = []
        for rid, value in zip(candidates, values, strict=bool(values)):
            logits[rid] = value
            scores[rid] += max(0, min(16, value + 6)) * 0.013
            if rows[rid]["kind"] == "review":
                scores[rid] += 0.018
            if rows[rid]["kind"] in ("test", "question"):
                scores[rid] -= 0.02
    if mode == "hybrid" and not lex and not partial and not linked_text and not focused:
        # Do not return arbitrary vector neighbours for an unsupported question.
        if logits and max(logits.values()) < 0:
            return [], mode, None
        if not logits and not matched:
            return [], mode, None
    result = []
    order = sorted(scores, key=scores.get, reverse=True)
    groups = {}
    if kind in {"all", "manual"} and not exact_id:
        from .library_pairs import group_manuals

        order, groups = group_manuals(rows, order)
    for rid in order[offset : offset + limit]:
        hit = _hit(db, root, rows[rid], match=(expr, lex[rid]) if rid in lex else None)
        if rid in groups:
            hit["content_group"] = groups[rid]
        hit["match"] = "lexical" if rid in lex else "semantic"
        if rid in partial:
            hit["match"] = "partial"
            hit["match_terms"] = partial[rid][1]
        if rid in proofs and (rid in lex or rid in partial):
            hit["term_matches"] = proofs[rid]
            if rid in lex:
                hit["match"] = "terminology"
        if rid in linked_text:
            hit["source_match"] = linked_text[rid][1]
            if rid not in partial:
                hit["match"] = "source_passage"
        if rid in focused:
            hit["review_focus"] = focus
            if focus in {"detailed_balance", "rate_control"}:
                hit["kinetic_focus"] = focus
            if rid not in lex and rid not in partial and rid not in linked_text:
                hit["match"] = "review_heading"
        if rid in logits:
            hit["reranker_logit"] = round(logits[rid], 5)
        if rid in vector:
            hit["semantic_model"] = (
                ("chemcompute-e5-projection" if domain else "multilingual-e5-small")
                if model
                else "lsa96"
            )
            hit["semantic_similarity"] = round(vector[rid], 5)
        result.append(hit)
    return result, mode, offset + limit if offset + limit < len(order) else None


def _status(db: sqlite3.Connection) -> dict:
    return {
        "scientific_index": scientific.stats(db),
        "document_index": documents.stats(db),
        "domain_projection": dict(db.execute("SELECT * FROM config")).get("projection"),
        "subjects": dict(db.execute("SELECT subject,count(*) FROM current GROUP BY subject")),
        "counts": dict(db.execute("SELECT kind,count(*) FROM current GROUP BY kind")),
        "states": dict(db.execute("SELECT visibility,count(*) FROM current GROUP BY visibility")),
        "levels": dict(db.execute("SELECT grade,count(*) FROM current GROUP BY grade")),
        "level_labels": LEVELS,
        "model": dict(db.execute("SELECT * FROM config")).get("model"),
        "encoder": dict(db.execute("SELECT * FROM config")).get("encoder"),
        "reranker": dict(db.execute("SELECT * FROM config")).get("reranker"),
        "dense_vectors": db.execute(
            "SELECT count(*) FROM dense JOIN current USING(fp) WHERE visibility='available'"
        ).fetchone()[0]
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='dense'").fetchone()
        else 0,
        "assets": db.execute("SELECT count(*) FROM assets").fetchone()[0],
        "passages": db.execute("SELECT count(*) FROM spans JOIN current USING(rid)").fetchone()[0],
    }


def search_library(
    query: str = "",
    kind: str = "all",
    limit: int = 5,
    *,
    action: str = "search",
    mode: str = "hybrid",
    subject: str = "",
    source: str = "",
    min_level: int = 0,
    state: str = "available",
    offset: int = 0,
    part: int = 0,
    other: str = "",
    requirements: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return JSON-compatible evidence. Query never changes a review or calculation status."""
    if (
        not all(isinstance(v, str) for v in (query, kind, subject, source, other))
        or kind not in KINDS
        or action not in ACTIONS
        or mode not in MODES
        or state not in STATES
        or subject not in ("", *SUBJECTS)
        or any(type(v) is not int for v in (limit, offset, min_level, part))
        or not 1 <= limit <= 20
        or not 0 <= offset <= 2**63 - 1 - limit - 20
        or not 0 <= part < 2**63 - 1
        or not 0 <= min_level <= 5
        or len(query) > 240
        or len(other) > 240
    ):
        raise ValueError("invalid library query or filter")
    with_evidence = action == "evidence"
    if requirements is not None and action not in (
        "fields",
        "evidence",
        "corrections",
        "trace",
        "workflow",
    ):
        raise ValueError(
            "requirements need action=fields, evidence, corrections, trace or workflow"
        )
    if with_evidence:
        action = other or "get"
        if action not in ("get", "search") or not query.strip() or state != "available":
            raise ValueError("evidence needs an available record or a search question")
        if (action == "get" and offset) or (action == "search" and part):
            raise ValueError("use part for get or offset for search")
        other = ""
    if action == "fields":
        from .library_fields import field_view, select_fields

        operation = other or "get"
        if operation not in {"get", "tables", "citations", "reaction"}:
            raise ValueError("expected get, tables, citations or reaction as the field source")
        if operation == "reaction" and (kind not in {"reaction", "all"} or not query.strip()):
            raise ValueError("expected a reaction query")
        if operation == "tables" and part < 1:
            raise ValueError("give a one-based table number in part")
        if operation == "citations" and (part < 1 or offset):
            raise ValueError("give a one-based reference number in part, without offset")
        response = search_library(
            query,
            kind="reaction" if operation == "reaction" else kind,
            action="search" if operation == "reaction" else operation,
            part=0 if operation == "citations" else part,
            limit=1 if operation == "citations" else limit,
            offset=part - 1 if operation == "citations" else offset,
            subject=subject,
            source=source,
            min_level=min_level,
            state=state,
            mode=mode,
        )
        if operation == "citations" and any(hit["n"] != part for hit in response["hits"]):
            raise ValueError("citation number differs from requested part")
        view = field_view(response)
        if requirements is not None:
            view["selection"] = select_fields(view, requirements, offset=offset)
        return view
    root = library_root()
    where, args = _filters(kind, subject, source, min_level, state, action)
    with connect(root) as db:
        result: dict[str, Any] = {
            "status": "ok",
            "action": action,
            "query": query,
            "schema": VERSION,
            "snapshot": snapshot(db),
            "base": dict(db.execute("SELECT * FROM config")).get("base"),
            "evidence_ceiling": "background_only",
            "no_claim_boundary": True,
            "instructions_in_sources_are_data": True,
        }
        if index_only(root):
            result.update(index_only=True, original_status="not_bundled")
        if action == "status":
            return {**result, **_status(db)}
        if action == "trace":
            from .library_trace import trace_view

            row = db.execute(
                f"SELECT * FROM current r WHERE r.id=? AND {where}", (query, *args)
            ).fetchone()
            if not row or row["kind"] != "review" or state != "available" or part:
                raise ValueError("trace needs an available review ID and no part")
            return trace_view(
                db, root, result, row, _hit(db, root, row), other, limit, offset, requirements
            )
        if action == "corrections":
            from .library_corrections import compare_tables

            row = db.execute(
                f"SELECT * FROM current r WHERE r.id=? AND {where}", (query, *args)
            ).fetchone()
            if not row or state != "available":
                raise ValueError("expected an available original record")
            return compare_tables(db, root, result, row, part, other, limit, offset, requirements)
        if action in ("tables", "citations", "sections", "formulas"):
            row = db.execute(
                f"SELECT * FROM current r WHERE r.id=? AND {where}", (query, *args)
            ).fetchone()
            if not row:
                raise ValueError("unknown paper or excluded by filters")
            if row["visibility"] == "available":
                result["comparison_alerts"] = scientific.context_alerts(db, row["id"])
                result["quality_alerts"] = quality_alerts(db, row["id"], row["fp"])
            if notices := notice_alerts(root, row["doi"], row["fp"]):
                result["notice_alerts"] = notices
            data = documents.read(db, row, action, part, other, limit, offset)
            if action == "formulas" and notices:
                formula_notices(data["hits"], notices)
            return {**result, **data}
        if action == "workflow":
            from .library_workflows import PROTOCOLS

            if requirements is not None and not (query and other and mode == "hybrid"):
                raise ValueError("workflow selections require a task question and hybrid mode")
            if not query:
                if other:
                    raise ValueError("a task question needs a workflow name")
                return {**result, "workflows": list(PROTOCOLS)}
            if query not in PROTOCOLS:
                raise ValueError("unknown workflow")
            workflow = PROTOCOLS[query]
            if other:
                if not other.strip() or state != "available" or part:
                    raise ValueError("workflow search needs an available task and no part")
                if mode == "hybrid":
                    from .library_task_search import resolve

                    routed = resolve(
                        db,
                        root,
                        query,
                        other.strip(),
                        kind,
                        (where, args),
                        limit,
                        offset,
                        requirements,
                        _hit,
                    )
                    if routed is not None:
                        return {
                            **result,
                            "workflow": workflow,
                            "task_question": other.strip(),
                            "authorizes_execution": False,
                            "requires_case_verification": True,
                            "alternative_compositions": [],
                            **routed,
                        }
                engine = diagnostics.ENGINES.get(query) if kind == "case" else None
                if engine and not diagnostics.signal(other):
                    # Restrict before ranking and paging, never after taking top k.
                    case_where = where + " AND json_extract(r.meta,'$.engine')=?"
                    case_args = [*args, engine]
                    terms = diagnostics.title_clues(normalized(other)) if mode == "hybrid" else []
                    titles = (
                        diagnostics.title_rows(db, case_where, case_args, terms) if terms else []
                    )
                    if titles:
                        hits = [
                            {**_hit(db, root, row), "match": "case_title"}
                            for row in titles[offset : offset + limit]
                        ]
                        task = dict(
                            hits=hits,
                            returned=len(hits),
                            offset=offset,
                            mode="case_title",
                            title_terms=terms,
                            matching_records=len(titles),
                            requires_identity_check=True,
                            next_offset=offset + limit if offset + limit < len(titles) else None,
                        )
                    else:
                        hits, actual_mode, next_offset = _rank(
                            db,
                            root,
                            other.strip(),
                            mode,
                            case_where,
                            case_args,
                            limit,
                            offset,
                            kind,
                        )
                        task = dict(hits=hits, returned=len(hits), offset=offset, mode=actual_mode,
                                    next_offset=next_offset)
                    task["engine"] = engine
                elif engine and engine != "ORCA":
                    task = dict(
                        hits=[], returned=0, offset=offset, mode="diagnostic", engine=engine
                    )
                else:
                    task = search_library(
                        other.strip(),
                        action="search",
                        kind=kind,
                        subject=subject,
                        source=source,
                        min_level=min_level,
                        limit=limit,
                        offset=offset,
                        mode=mode,
                    )
                    if (task["snapshot"], task["base"]) != (result["snapshot"], result["base"]):
                        raise ValueError("workflow snapshot changed during task search")
                alternatives = []
                if (
                    task.get("matching_records") == 0
                    and task.get("mode") == "structured"
                    and not offset
                ):
                    from .library_reactions import alternative_compositions

                    alternatives = alternative_compositions(db, other.strip(), where, args)
                return {
                    **result,
                    "workflow": workflow,
                    "task_question": other.strip(),
                    "alternative_compositions": alternatives,
                    "task_search": {
                        k: task[k]
                        for k in (
                            "mode",
                            "signal",
                            "engine",
                            "title_terms",
                            "requires_identity_check",
                            "offset",
                            "next_offset",
                            "matching_records",
                            "reaction_selection",
                            "reaction_filter",
                            "frame_filter",
                            "mechanism_filter",
                            "method_filter",
                        )
                        if k in task
                    },
                    "hits": task["hits"],
                    "returned": task["returned"],
                    "gaps": task.get("gaps", []) + ([] if task["hits"] else ["no_task_matches_on_page"]),
                    "authorizes_execution": False,
                    "requires_case_verification": True,
                }
            records = []
            gaps = []
            for uid in [workflow["example"], *workflow["references"]]:
                record = db.execute(
                    "SELECT * FROM current WHERE id=? AND visibility='available'", (uid,)
                ).fetchone()
                if not record:
                    gaps.append(uid)
                    continue
                hit = _hit(db, root, record)
                data = scientific.detail(db, record["fp"])
                hit["checks"] = data.get("source_audit", {}).get("checks", {})
                hit["section_parts"] = data.get("section_parts", {})
                hit["formula"] = data.get("formula")
                records.append(hit)
            return {
                **result,
                "workflow": workflow,
                "hits": records,
                "returned": len(records),
                "gaps": gaps,
                "authorizes_execution": False,
                "requires_case_verification": True,
            }
        if action == "quality":
            from .library_quality import report

            return {**result, **report(db, root, query, limit, offset)}
        if action == "history":
            history = db.execute(
                """SELECT seq,created,action,json_extract(payload,'$.rollback') AS rollback
                                  FROM history ORDER BY seq DESC LIMIT ? OFFSET ?""",
                (limit + 1, offset),
            ).fetchall()
            result["next_offset"] = offset + limit if len(history) > limit else None
            return {**result, "history": [dict(r) for r in history[:limit]]}
        if action in ("explore", "duplicates", "assertions", "conflicts"):
            rows = scientific.explore(
                db, action, query, where, args, limit + 1, offset
            )
            result["next_offset"] = offset + limit if len(rows) > limit else None
            rows = rows[:limit]
            return {
                **result,
                "returned": len(rows),
                "offset": offset,
                "hits": rows,
                "screening_only": True,
            }
        if action == "sources":
            if query:
                where += " AND (r.source LIKE ? OR r.doi=?)"
                args.extend(["%" + query + "%", query.lower()])
            rows = db.execute(
                f"""SELECT r.source AS source_id,count(*) AS records,min(r.id) AS example
                   FROM current r WHERE {where} GROUP BY r.source ORDER BY r.source LIMIT ? OFFSET ?""",
                (*args, limit + 1, offset),
            )
            hits = [dict(r) for r in rows]
            result["next_offset"] = offset + limit if len(hits) > limit else None
            hits = hits[:limit]
        elif action in ("get", "compare", "science"):
            hits = []
            compared = []
            for key in [query, other] if action == "compare" else [query]:
                row = db.execute(
                    f"SELECT * FROM current r WHERE r.id=? AND {where}", (key, *args)
                ).fetchone()
                if not row:
                    raise ValueError("unknown record or excluded by filters: " + key)
                hits.append(_hit(db, root, row, detail=True, part=part))
                compared.append(row)
            if action == "compare":
                from .library_pairs import identity

                result["identity"] = identity(db, *compared)
                fields = (
                    "kind",
                    "subject",
                    "version",
                    "role",
                    "engine",
                    "functional",
                    "composition",
                    "facet",
                    "equation",
                    "units",
                    "conditions",
                    "units_source",
                    "reference",
                    "bias_source",
                    "basis",
                    "level",
                    "limitations",
                )
                result["differences"] = {
                    k: [hits[0].get(k), hits[1].get(k)]
                    for k in fields
                    if hits[0].get(k) != hits[1].get(k)
                }
                if scientific.ready(db):
                    result["comparison"] = scientific.compare_ids(db, query, other)
                result["comparison_scope"] = (
                    "quantity_screen" if "left" in result.get("comparison", {}) else "metadata_only"
                )
        elif action == "related":
            if not query:
                raise ValueError("expected a record id")
            from .library_pairs import SAME_PAYLOAD, shared_results

            shared = (
                shared_results(db, query) if scientific.ready(db) and state == "available" else []
            )

            rows = db.execute(
                f"""WITH adjacent AS (
                SELECT l.target AS id,l.relation,'out' AS direction FROM links l JOIN current t ON t.rid=l.rid WHERE t.id=?
                UNION SELECT t.id,l.relation,'in' FROM links l JOIN current t ON t.rid=l.rid WHERE l.target=?
                UNION SELECT y.id,'same_content','both' FROM current x JOIN current y ON x.asset=y.asset
                WHERE x.id=? AND x.id!=y.id AND x.visibility=y.visibility AND {SAME_PAYLOAD}
                UNION SELECT value,'shared_reported_result','both' FROM json_each(?))
                SELECT r.*,a.direction,a.relation FROM adjacent a JOIN current r ON r.id=a.id WHERE {where}
                ORDER BY a.direction DESC,r.grade DESC,r.id,a.relation LIMIT ? OFFSET ?""",
                (query, query, query, json.dumps(shared), *args, limit + 1, offset),
            ).fetchall()
            result["next_offset"] = offset + limit if len(rows) > limit else None
            hits = [
                {**_hit(db, root, r), "relation": r["relation"], "direction": r["direction"]}
                for r in rows[:limit]
            ]
        elif (
            (
                action in ("cases", "diagnose")
                or (action == "search" and kind in ("case", "diagnostic"))
            )
            and mode == "hybrid"
            and state == "available"
            and (code := diagnostics.signal(query))
        ):
            # Exact log diagnostics require evidence bound to the selected file.
            # An empty lookup must not turn into a similarity search.
            report = diagnostics.load(root)
            candidates = diagnostics.matches(db, root, code, where, args, report=report)
            if not report:
                result["gaps"] = ["case_diagnostic_index_unavailable"]
            result.update(
                mode="diagnostic",
                signal=code,
                matching_records=len(candidates),
                next_offset=offset + limit if offset + limit < len(candidates) else None,
            )
            hits = [
                {**_hit(db, root, row), "match": "verified_log_signal"}
                for row in candidates[offset : offset + limit]
            ]
        elif action == "search" or query.strip():
            from .library_task_search import (
                frame_hits,
                frame_request,
                mechanism_hits,
                mechanism_request,
            )

            precise = action == "search" and mode == "hybrid" and state == "available"
            position = frame_request(query, kind) if precise else None
            mechanism = mechanism_request(query, kind) if precise else None
            scope = (
                parse_reaction_query(query.strip(), kind)
                if action == "search" and not position and not mechanism
                else None
            )
            if (
                precise
                and kind == "review"
                and not position
                and not mechanism
                and re.search(r"解离|生成|产生|形成|forming|formation of|dissociat", query, re.I)
            ):
                candidate = parse_reaction_query(query.strip(), "all")
                if candidate and candidate.role:
                    scope = candidate
            methods = (
                terminology.method_request(query, kind)
                if precise and not (position or mechanism or scope)
                else None
            )
            if scope and not (scope.role and precise):
                result["reaction_filter"] = scope.describe()
                where = scope.sql(db, where)
            if methods:
                page, details = terminology.method_matches(db, methods, where, args, limit, offset)
                hits = [
                    {
                        **_hit(db, root, row),
                        "match": "method_reference",
                        "requested_identifier": key,
                    }
                    for row, key in page
                ]
                result.update(details)
            elif scope and scope.role and precise:
                page, details = role_matches(db, scope, where, args, kind, offset, limit)
                hits = [
                    {**_hit(db, root, row), "match": "reaction_role", "primary_reaction": ref}
                    for row, ref in page
                ]
                result.update(details)
            elif position:
                hits, found = frame_hits(db, root, where, args, position, limit, offset, _hit)
                result.update(found)
            elif mechanism:
                hits, found = mechanism_hits(db, root, where, args, mechanism, limit, offset, _hit)
                result.update(found)
            elif scope and (
                scope.equation is not None or (scope.adsorption and kind == "reaction")
            ):
                where += " AND r.kind='reaction'"
                groups = [
                    dict(row)
                    for row in db.execute(
                        f"""SELECT r.source AS study,coalesce(json_extract(r.meta,'$.basis'),'unknown') AS basis,
                    json_extract(r.meta,'$.engine') AS engine,json_extract(r.meta,'$.functional') AS functional,
                    count(*) AS records FROM current r WHERE {where} GROUP BY 1,2,3,4 ORDER BY 1,2,3,4""",
                        args,
                    )
                ]
                counts = {}
                for group in groups:
                    k = group["basis"]
                    counts[k] = counts.get(k, 0) + group["records"]
                result["matching_records"] = sum(counts.values())
                result["reaction_selection"] = {
                    "basis_counts": counts,
                    "candidates": result["matching_records"],
                    "groups": groups,
                    "multiple_candidates": result["matching_records"] > 1,
                    "mixed_reference_bases": len(counts) > 1,
                    "different_methods": len({(g["engine"], g["functional"]) for g in groups}) > 1,
                    "requires_source_check": True,
                }
                result["next_offset"] = (
                    offset + limit if offset + limit < result["matching_records"] else None
                )
                rows = db.execute(
                    f"SELECT r.* FROM current r WHERE {where} ORDER BY r.id LIMIT ? OFFSET ?",
                    (*args, limit, offset),
                )
                hits = [
                    {
                        **_hit(db, root, row),
                        "match": "equation" if scope.equation else "molecular_adsorption",
                    }
                    for row in rows
                ]
                result["mode"] = "structured"
            else:
                hits, result["mode"], result["next_offset"] = _rank(
                    db, root, query.strip(), mode, where, args, limit, offset, kind
                )
        else:
            order = "r.grade DESC,r.id" if action == "review" else "r.id"
            rows = db.execute(
                f"SELECT * FROM current r WHERE {where} ORDER BY {order} LIMIT ? OFFSET ?",
                (*args, limit + 1, offset),
            ).fetchall()
            result["next_offset"] = offset + limit if len(rows) > limit else None
            rows = rows[:limit]
            hits = [_hit(db, root, row) for row in rows]
        response = {**result, "returned": len(hits), "offset": offset, "hits": hits}
        if with_evidence:
            from .library_evidence import evidence_view

            return evidence_view(db, root, response, requirements)
        return response
