"""Version-bound JATS tables, citation edges and section locators. No inference of values."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from xml.etree import ElementTree as ET

from .library_store import digest, local, packed, sha

_NOTICE_SCHEMA = "CREATE TABLE IF NOT EXISTS jats_notices(fp TEXT PRIMARY KEY, items TEXT NOT NULL)"
_SCHEMA = (
    _NOTICE_SCHEMA,
    "CREATE TABLE IF NOT EXISTS math_sources(fp TEXT PRIMARY KEY, total INTEGER)",
    "CREATE TABLE IF NOT EXISTS math_expressions(fp TEXT, n INTEGER, tab INTEGER, item TEXT, PRIMARY KEY(fp,n)) WITHOUT ROWID",
    "CREATE INDEX IF NOT EXISTS expression_table ON math_expressions(fp,tab,n)",
    "CREATE TABLE IF NOT EXISTS documents(fp TEXT PRIMARY KEY, status TEXT,sections TEXT)",
    """CREATE TABLE IF NOT EXISTS paper_tables(fp TEXT, ordinal INTEGER, descriptor TEXT,
       PRIMARY KEY(fp,ordinal)) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS table_rows(fp TEXT, ordinal INTEGER, line INTEGER,
       cells TEXT,anchor TEXT, PRIMARY KEY(fp,ordinal,line)) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS citations(fp TEXT, n INTEGER,ref TEXT,doi TEXT,title TEXT,
       PRIMARY KEY(fp,n)) WITHOUT ROWID""",
    "CREATE INDEX IF NOT EXISTS cites_doi ON citations(doi) WHERE doi<>''",
    "CREATE INDEX IF NOT EXISTS current_paper_doi ON records(doi) WHERE kind='paper' AND active=1",
)


def ready(db):
    return bool(db.execute("SELECT 1 FROM sqlite_master WHERE name='documents'").fetchone())


def _text(node):
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def _doi(ref):
    for node in ref.iter():
        if node.tag == "pub-id" and node.get("pub-id-type", "").lower() == "doi":
            s = _text(node)
        elif node.tag in ("ext-link", "uri"):
            s = node.get("{http://www.w3.org/1999/xlink}href", _text(node))
            if "doi.org/" not in s.lower():
                continue
        else:
            continue
        value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", s.lower())
        if re.fullmatch(r"10\.\d{4,9}/\S+", value):
            return value
    return ""


def _without_bibliography(node):
    yield node.text or ""
    for child in node:
        if child.tag != "xref" or child.get("ref-type") != "bibr":
            yield from _without_bibliography(child)
        yield child.tail or ""


def _sections(node, path=()):
    if node.tag in ("sec", "abstract", "body"):
        name = _text(node.find("title")) or ("Abstract" if node.tag == "abstract" else "")
        if name:
            path = (*path, name)
    if node.tag == "p" and path:
        yield re.sub(r"\s+", "", _text(node)), path
        if node.find(".//xref[@ref-type='bibr']") is not None:
            yield "".join("".join(_without_bibliography(node)).split()), path
    elif node.tag not in ("ref-list", "table-wrap", "fig"):
        for child in node:
            yield from _sections(child, path)


def _matches(db, rid, tree):
    paths = {}
    for body, path in _sections(tree):
        if len(body) >= 36:
            paths.setdefault(body[:36], set()).add((body, path))
    sections = {}
    for part, text in db.execute(
        """SELECT s.part,p.body FROM spans s JOIN passages p ON s.seq=p.rowid
         WHERE s.rid=? ORDER BY s.part""",
        (rid,),
    ):
        raw = re.sub(r"\s+", "", text)
        candidates = {
            p
            for b, p in paths.get(raw[:36], ())
            if b == raw or (len(raw) > 120 and b.startswith(raw))
        }
        if len(candidates) == 1:
            sections[str(part)] = next(iter(candidates))
    return sections


def _grid(rows):
    grid = {}
    merged = []
    for i, tr in enumerate(rows):
        j = 0
        for td in tr:
            if td.tag not in ("th", "td"):
                continue
            while (i, j) in grid:
                j += 1
            height, width = (int(td.get(k, "1")) for k in ("rowspan", "colspan"))
            if (
                min(height, width) < 1
                or j + width > 512
                or height + i > len(rows)
                or len(grid) + width * height > 150000
            ):
                raise ValueError("unsafe or invalid span")
            if width > 1 or height > 1:
                merged.append([i + 1, j + 1, height, width])
            value = _text(td)
            for v in range(i, i + height):
                for u in range(j, j + width):
                    if (v, u) in grid:
                        raise ValueError("overlapping cells")
                    grid[v, u] = value
            j += width
    count = max((c + 1 for _, c in grid), default=0)
    return [[grid.get((i, j)) for j in range(count)] for i in range(len(rows))], merged


def _table(wrap, refs):
    info = {
        "table_id": wrap.get("id", ""),
        "label": _text(wrap.find("label")),
        "caption": _text(wrap.find("caption")),
        "footnotes": [_text(n) for n in wrap.findall("table-wrap-foot")],
        "citations": {
            ref: refs.get(ref, "")
            for x in wrap.iter("xref")
            if x.get("ref-type") == "bibr"
            for ref in x.get("rid", "").split()
        },
        "flags": [],
        "headers": [],
        "merged_headers": [],
        "merged_body": [],
    }
    tables = wrap.findall(".//table")
    if len(tables) != 1:
        info["flags"].append("no_single_xml_table")
        return info, []
    table = tables[0]
    info["footnotes"].extend(_text(e) for e in table.findall("tfoot"))
    rows = table.findall("./tbody/tr") or table.findall("./tr")
    headers = table.findall("./thead/tr")
    if not headers:
        while rows and rows[0].find("th") is not None and rows[0].find("td") is None:
            headers.append(rows.pop(0))
    try:
        info["headers"], info["merged_headers"] = _grid(headers)
        body, info["merged_body"] = _grid(rows)
    except (ValueError, OverflowError):
        info["flags"].append("invalid_span")
        return info, []
    if not body or not body[0]:
        info["flags"].append("no_data_rows")
    if not headers:
        info["flags"].append("header_unmarked")
    if any(None in row for row in body + info["headers"]) or (
        headers and body and len(info["headers"][0]) != len(body[0])
    ):
        info["flags"].append("irregular_shape")
    if info["merged_body"]:
        info["flags"].append("spanning_body_cells")
    return info, body


def _math_display(node):
    """Return a non-executable reading aid, never an input for symbolic evaluation."""
    tag = node.tag.rsplit("}", 1)[-1]
    if tag in {"mi", "mn", "mo", "mtext", "ms"}:
        return _text(node)
    if tag in {"mspace", "none", "mprescripts"}:
        return " "
    if tag == "semantics":
        if not len(node):
            raise ValueError(tag)
        return _math_display(node[0])
    args = [_math_display(v) for v in node]
    if tag in {"math", "mrow", "mstyle", "mpadded", "mphantom"}:
        if tag == "mphantom":
            raise ValueError(tag)
        return "".join(args)
    if tag == "mfrac" and len(args) == 2:
        if node.get("linethickness") in ("0", "0px", "0pt"):
            raise ValueError(tag)
        return f"({args[0]}) / ({args[1]})"
    if tag == "msqrt":
        return f"sqrt({''.join(args)})"
    if tag == "mroot" and len(args) == 2:
        return f"root({args[1]}, {args[0]})"
    if tag == "mfenced":
        if len(args) > 1:
            raise ValueError(tag)
        return node.get("open", "(") + "".join(args) + node.get("close", ")")
    if tag in {"msub", "msup"} and len(args) == 2:
        op = "_" if tag == "msub" else "^"
        return f"({args[0]}){op}{{{args[1]}}}"
    if tag == "msubsup" and len(args) == 3:
        return f"({args[0]})_{{{args[1]}}}^{{{args[2]}}}"
    raise ValueError(tag)


def _formula_tables(db):
    return bool(db.execute("SELECT 1 FROM sqlite_master WHERE name='math_expressions'").fetchone())


def _location(element, parents, tables, rows):
    where = {}
    table = 0
    sections = []
    cursor = element
    while cursor in parents:
        parent = parents[cursor]
        if cursor.tag in ("th", "td") and parent.tag == "tr":
            where["cell_in_xml"] = list(parent).index(cursor) + 1
        if cursor in rows:
            where.update(xml_row=rows[cursor], region=parent.tag)
        if cursor in tables:
            table = tables[cursor]
        if cursor.tag in ("inline-formula", "disp-formula") and cursor.get("id"):
            where["element_id"] = cursor.get("id")
        if cursor.tag == "sec" and cursor.find("title") is not None:
            sections.append(_text(cursor.find("title"))[:200])
        cursor = parent
    if sections:
        where["sections"] = sections[::-1]
    return where, table


_JATS_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS jats_formula_sources(fp TEXT PRIMARY KEY, total INTEGER NOT NULL)",
    """CREATE TABLE IF NOT EXISTS jats_expressions(
        fp TEXT, n INTEGER, tab INTEGER, item TEXT, PRIMARY KEY(fp,n)) WITHOUT ROWID""",
)
_FORMULA_TAGS = {"disp-formula", "inline-formula"}


def _has_jats_formulas(db):
    return bool(db.execute("SELECT 1 FROM sqlite_master WHERE name='jats_expressions'").fetchone())


def expression_query(db):
    """Keep old MathML ordinals and anchors stable across in-place upgrades."""
    base = "SELECT fp,n,tab,item,'MathML' AS source FROM math_expressions"
    if _has_jats_formulas(db):
        base += " UNION ALL SELECT fp,n,tab,item,'JATS' FROM jats_expressions"
    return base


def _checked_expression(fp, n, tab, raw, source):
    item = json.loads(raw)
    if not isinstance(item, dict) or item.get("index") != n or item.get("table") != tab:
        raise ValueError(f"changed {source} expression")
    anchor = item.pop("anchor", None)
    if source == "MathML":
        # The original MathML digest predates the explicit display status.
        text = item.get("expression")
        status = "linearized" if text else "read_source"
        if item.get("status") != status or set(item) != {
            "index", "table", "location", "expression", "status"
        }:
            raise ValueError("changed MathML expression")
        payload = [fp, "math", n, tab, item["location"], text]
    else:
        payload = [fp, "jats", item]
    if anchor != digest(packed(payload)):
        raise ValueError(f"changed {source} expression")
    item["anchor"] = anchor
    return item


def _script_text(node):
    # Never parse TeX, infer missing markup or load an external graphic.
    tokens = [node.text or ""]
    for child in node:
        tag = child.tag
        if tag in {"sup", "sub"}:
            sign = "^" if tag == "sup" else "_"
            tokens.append(sign + "{" + _script_text(child) + "}")
        elif tag in {"italic", "bold", "monospace", "named-content", "inline-formula"}:
            tokens.append(_script_text(child))
        elif tag != "label":
            raise ValueError("unsupported child")
        tokens.append(child.tail or "")
    return "".join(tokens)


def _other_expression(node, paragraph):
    if paragraph:
        # Only numbered reaction candidates in the body of a correction.
        # Never infer a link or substitution by matching the number alone.
        if not any(s.tag in {"sup", "sub"} for s in node):
            return None
        label = re.search(r"\(([0-9]{1,4}[a-z]?)\)\s*$", _text(node))
        if not label or not re.search("[→⇌⇄]", _text(node)):
            return None
        printed = label[1]
    else:
        printed = _text(node.find("label"))
    out = dict(expression=None, status="read_source", format="jats", node_type=node.tag)
    if printed:
        out["printed_label"] = printed
    if paragraph:
        out["candidate_only"] = True
    tags = {child.tag for child in node.iter()}
    if tags.intersection({"graphic", "inline-graphic"}):
        out["format"] = "graphic"
    elif "tex-math" in tags:
        out["format"] = "tex"
    else:
        try:
            value = " ".join(_script_text(node).split())
            if paragraph:
                value = value.removesuffix("(" + printed + ")").strip()
            if value and len(value) <= 3500:
                out.update(expression=value, status="scripted_text")
            elif paragraph:
                return None
        except (ValueError, RecursionError):
            if paragraph:
                return None
    return out


def _jats_index(db, fp, tree):
    parents = {child: node for node in tree.iter() for child in node}
    tables = {t: n for n, t in enumerate(tree.iter("table-wrap"), 1)}
    rows = {
        tr: i
        for part in tree.iter()
        if part.tag in {"thead", "tbody", "table", "tfoot"}
        for i, tr in enumerate(part.findall("tr"), 1)
    }
    paragraphs = {}
    if tree.get("article-type") in {"correction", "erratum"}:
        paragraphs = {p: k for k, p in enumerate(tree.findall("body//p"), 1)}
    start = db.execute("SELECT total FROM math_sources WHERE fp=?", (fp,)).fetchone()[0]
    total = 0
    for node in tree.iter():
        paragraph = node in paragraphs
        if not paragraph and node.tag not in _FORMULA_TAGS:
            continue
        parent = parents.get(node)
        while parent is not None and parent.tag not in _FORMULA_TAGS:
            parent = parents.get(parent)
        if parent is not None:
            continue
        if any(
            x.tag.rsplit("}", 1)[-1] == "math" or (paragraph and x.tag in _FORMULA_TAGS)
            for x in node.iter()
        ):
            continue
        item = _other_expression(node, paragraph)
        if not item:
            continue
        where, table = _location(node, parents, tables, rows)
        if paragraph:
            where["body_paragraph"] = paragraphs[node]
        total += 1
        ordinal = start + total
        item.update(index=ordinal, table=table, location=where)
        item["anchor"] = digest(packed([fp, "jats", item]))
        db.execute(
            "INSERT INTO jats_expressions VALUES(?,?,?,?)", (fp, ordinal, table, packed(item))
        )
    db.execute("INSERT INTO jats_formula_sources VALUES(?,?)", (fp, total))


def _math_index(db, fp, tree):
    parents = {child: node for node in tree.iter() for child in node}
    tables = {t: n for n, t in enumerate(tree.iter("table-wrap"), 1)}
    rows = {
        tr: i
        for part in tree.iter()
        if part.tag in {"thead", "tbody", "table", "tfoot"}
        for i, tr in enumerate(part.findall("tr"), 1)
    }
    count = 0
    for element in tree.iter():
        if element.tag.rsplit("}", 1)[-1] != "math":
            continue
        count += 1
        where, table = _location(element, parents, tables, rows)
        try:
            text = _math_display(element).strip()
            if not text or len(text) > 3500:
                raise ValueError("complex expression")
            state = "linearized"
        except (ValueError, RecursionError):
            text = None
            state = "read_source"
        item = {
            "index": count,
            "table": table,
            "location": where,
            "expression": text,
            "status": state,
            "anchor": digest(packed([fp, "math", count, table, where, text])),
        }
        db.execute("INSERT INTO math_expressions VALUES(?,?,?,?)", (fp, count, table, packed(item)))
    db.execute("INSERT INTO math_sources VALUES(?,?)", (fp, count))


def _parse_tree(raw):
    if b"\x00" in raw or b"<!ENTITY" in raw or len(raw) > 64 * 1024**2:
        raise ValueError("unsupported XML")
    tree = ET.fromstring(raw)
    for node in tree.iter():
        if node.tag.startswith("{") and "MathML" not in node.tag:
            node.tag = node.tag.split("}", 1)[1]
    if tree.tag != "article":
        raise ValueError("expected JATS")
    return tree


def _xml_notices(tree):
    """A warning attached to a cited article must stay on that reference."""
    by_node = {}
    for n, ref in enumerate(tree.findall(".//ref-list/ref"), 1):
        for link in ref.iter("related-article"):
            by_node[link] = {"ordinal": n, "id": ref.get("id", ""), "doi": _doi(ref)}
    direct = set(tree.findall("front/article-meta/related-article"))
    items = []
    for link in tree.iter("related-article"):
        relation = link.get("related-article-type", "").strip().lower()
        if not re.search(r"concern|correct|retract|withdraw|erratum", relation):
            continue
        target = link.get("{http://www.w3.org/1999/xlink}href", "")
        if not target:
            target = next(
                (
                    n.get("{http://www.w3.org/1999/xlink}href", "")
                    for n in link.iter("ext-link")
                    if n.get("ext-link-type") == "pmcid"
                ),
                "",
            )
        item = {
            "relation": relation,
            "scope": "article" if link in direct else "unclassified",
            "review_required": True,
        }
        if re.fullmatch(r"PMC[0-9]+", target):
            item["pmcid"] = target
        if link in by_node:
            item.update(scope="cited_reference", reference=by_node[link])
        items.append(item)
    return items


def source_notices(db, fp):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='jats_notices'").fetchone():
        return []
    row = db.execute("SELECT items FROM jats_notices WHERE fp=?", (fp,)).fetchone()
    return json.loads(row[0]) if row else []


def index_paper(db, root, row):
    if row["kind"] not in ("paper", "reference"):
        return
    fp = row["fp"]
    meta = json.loads(row["meta"])
    filename = meta.get("original_name") or meta.get("file", "")
    if not filename.lower().endswith(".xml"):
        return
    present = db.execute("SELECT status FROM documents WHERE fp=?", (fp,)).fetchone()
    db.execute(_NOTICE_SCHEMA)
    for sql in _JATS_SCHEMA:
        db.execute(sql)
    if present and (
        present[0] != "indexed"
        or (
            db.execute("SELECT 1 FROM math_sources WHERE fp=?", (fp,)).fetchone()
            and db.execute("SELECT 1 FROM jats_notices WHERE fp=?", (fp,)).fetchone()
            and db.execute("SELECT 1 FROM jats_formula_sources WHERE fp=?", (fp,)).fetchone()
        )
    ):
        return
    file = local(root, meta["file"])
    if sha(file) != meta["sha256"]:
        raise ValueError("JATS hash mismatch")
    try:
        tree = _parse_tree(file.read_bytes())
        if not present:
            sections = _matches(db, row["rid"], tree)
    except (ET.ParseError, ValueError, LookupError, RecursionError):
        if present:
            raise
        db.execute("INSERT INTO documents VALUES(?, 'check_xml', '{}')", (fp,))
        return
    db.execute("INSERT OR REPLACE INTO jats_notices VALUES(?,?)", (fp, packed(_xml_notices(tree))))
    if not db.execute("SELECT 1 FROM math_sources WHERE fp=?", (fp,)).fetchone():
        _math_index(db, fp, tree)
    if not db.execute("SELECT 1 FROM jats_formula_sources WHERE fp=?", (fp,)).fetchone():
        _jats_index(db, fp, tree)
    if present:
        return
    refs = {}
    for n, ref in enumerate(tree.findall(".//ref-list/ref"), 1):
        link = _doi(ref)
        key = ref.get("id", "")
        if key:
            refs[key] = link
        title = _text(ref.find(".//article-title")) or _text(ref.find(".//source"))
        db.execute("INSERT INTO citations VALUES(?,?,?,?,?)", (fp, n, key, link, title[:1000]))
    for n, wrap in enumerate(tree.iter("table-wrap"), 1):
        info, rows = _table(wrap, refs)
        info.update(ordinal=n, row_count=len(rows))
        descriptor = packed(info)
        db.execute("INSERT INTO paper_tables VALUES(?,?,?)", (fp, n, descriptor))
        prefix = digest(packed([fp, descriptor]))
        db.executemany(
            "INSERT INTO table_rows VALUES(?,?,?,?,?)",
            (
                (fp, n, i, packed(cells), digest(packed([prefix, i, cells])))
                for i, cells in enumerate(rows, 1)
            ),
        )
    db.execute("INSERT INTO documents VALUES(?,'indexed',?)", (fp, packed(sections)))


def sync(db: sqlite3.Connection, root: Path):
    for cmd in (*_SCHEMA, *_JATS_SCHEMA):
        db.execute(cmd)
    for row in db.execute("SELECT * FROM records WHERE kind IN ('paper','reference') ORDER BY rid"):
        index_paper(db, root, row)
    return stats(db)


def stats(db):
    if not ready(db):
        return {}
    counts = {
        name: db.execute(
            f"SELECT count(*) FROM {name} x JOIN current r USING(fp) WHERE r.visibility='available'"
        ).fetchone()[0]
        for name in ("documents", "paper_tables", "table_rows", "citations")
    }
    counts["check_xml"] = db.execute(
        "SELECT count(*) FROM documents JOIN current USING(fp) WHERE status!='indexed' AND visibility='available'"
    ).fetchone()[0]
    counts["local_citations"] = db.execute(
        """SELECT count(*) FROM citations c JOIN current r ON c.fp=r.fp
           WHERE r.visibility='available' AND c.doi<>'' AND EXISTS (
             SELECT 1 FROM current b WHERE b.kind='paper' AND b.visibility='available' AND b.doi=c.doi
           )"""
    ).fetchone()[0]
    if _formula_tables(db):
        counts["mathml"] = db.execute(
            "SELECT coalesce(sum(total),0) FROM math_sources JOIN current USING(fp) WHERE visibility='available'"
        ).fetchone()[0]
    if _has_jats_formulas(db):
        counts["jats_expressions"] = db.execute(
            "SELECT coalesce(sum(total),0) FROM jats_formula_sources JOIN current USING(fp) WHERE visibility='available'"
        ).fetchone()[0]
    return counts


def _checked_cells(prefix, line, raw, anchor):
    cells = json.loads(raw)
    if anchor != digest(packed([prefix, line, cells])):
        raise ValueError("changed table row or descriptor")
    return cells


def validate_anchors(db, fp, items):
    if not isinstance(items, list):
        raise ValueError("invalid table anchors")
    validated = []
    for a in items:
        if (
            not isinstance(a, dict)
            or set(a) != {"ordinal", "line", "anchor"}
            or any(type(a[k]) is not int for k in ("ordinal", "line"))
        ):
            raise ValueError("expected table, line and row digest")
        r = db.execute(
            """SELECT anchor,cells,descriptor FROM table_rows JOIN paper_tables USING(fp,ordinal)
               WHERE fp=? AND ordinal=? AND line=?""",
            (fp, a["ordinal"], a["line"]),
        ).fetchone()
        if not r or r[0] != a["anchor"]:
            raise ValueError("wrong table row fingerprint")
        _checked_cells(digest(packed([fp, r[2]])), a["line"], r[1], r[0])
        validated.append(a)
    return validated


def corrected_sources(db, uid):
    """Follow only version-pinned, available originals. Do not reverse a table mapping."""
    from .library_quality import quality_alerts

    rows = db.execute(
        """SELECT t.id,t.fp,t.doi,v.meta FROM current v JOIN links l ON v.rid=l.rid
           JOIN current t ON t.id=l.target
           WHERE v.id=? AND v.visibility='available' AND t.visibility='available'
           AND l.relation='corrects' AND json_extract(v.meta,'$.corrected_fingerprint')=t.fp
           ORDER BY t.id""",
        (uid,),
    )
    return [
        dict(
            id=target,
            fingerprint=fp,
            doi=doi,
            quality_alerts=quality_alerts(db, target, fp),
            queries=[
                dict(action="corrections", query=target, part=m["original"], other=uid)
                for m in json.loads(meta).get("corrected_tables", [])
            ],
        )
        for target, fp, doi, meta in rows
    ]


def notices(db, uid):
    rows = db.execute(
        """SELECT DISTINCT r.id,r.title,r.doi,l.relation,r.fp,r.meta
        FROM links l JOIN current r ON r.rid=l.rid
        WHERE l.target IN (SELECT ? UNION SELECT l2.target FROM links l2 JOIN current a
           ON a.rid=l2.rid WHERE a.id=? AND l2.relation IN ('reviews','depends_on'))
        AND l.relation IN ('corrects','publication_version','metadata_for')
        AND r.visibility='available' ORDER BY r.id""",
        (uid, uid),
    )
    result = []
    for key, title, doi, relation, fp, raw in rows:
        receipt = dict(id=key, title=title, doi=doi, relation=relation, fingerprint=fp)
        meta = json.loads(raw)
        if relation == "corrects":
            receipt["scope"] = meta.get("notice_scope", "check_original")
            if meta.get("excluded_table_rows"):
                receipt["excluded_table_rows"] = meta["excluded_table_rows"]
            receipt["corrected_tables"] = meta.get("corrected_tables", [])
            receipt["summary"] = meta.get("summary_zh", "")
            if receipt["corrected_tables"]:
                receipt["comparison_queries"] = [
                    q for src in corrected_sources(db, key) for q in src["queries"]
                ]
            if (
                meta.get("corrected_fingerprint")
                and not db.execute(
                    """SELECT 1 FROM current r JOIN links l ON r.rid=l.rid JOIN current t ON t.id=l.target
                  WHERE r.id=? AND t.fp=? AND t.visibility='available' AND l.relation='corrects'""",
                    (key, meta["corrected_fingerprint"]),
                ).fetchone()
            ):
                receipt["scope"] = "source_version_changed"
                receipt["corrected_tables"] = []
                receipt.pop("excluded_table_rows", None)
        result.append(receipt)
    return result


def _corrected(info, refs):
    replacements = [
        {"id": ref["id"], "fingerprint": ref["fingerprint"], "part": pair["replacement"]}
        for ref in refs
        for pair in ref.get("corrected_tables", [])
        if pair["original"] == info["ordinal"]
    ]
    exclusions = [
        {**entry, "notice_id": ref["id"]}
        for ref in refs
        for entry in ref.get("excluded_table_rows", [])
        if entry["ordinal"] == info["ordinal"]
    ]
    if exclusions:
        info.update(correction_required=True, excluded_table_rows=exclusions)
    if replacements:
        info.update(correction_required=True, replacement_tables=replacements)
    return info


def verify_mappings(db, uid):
    row = db.execute("SELECT fp,meta FROM current WHERE id=?", (uid,)).fetchone()
    meta = json.loads(row["meta"])
    targets = db.execute(
        """SELECT t.fp,t.kind,t.doi FROM current a JOIN links l ON a.rid=l.rid JOIN current t
           ON t.id=l.target WHERE a.id=? AND l.relation='corrects'""",
        (uid,),
    ).fetchall()
    if len(targets) != 1:
        raise ValueError("one corrected paper required")
    _, kind, doi = targets[0]
    if kind != "paper" and not (
        kind == "reference"
        and doi
        and meta.get("notice_scope") == "text"
        and not meta.get("corrected_tables")
    ):
        raise ValueError("expected a paper or a bibliographic text correction")
    if targets[0][0] != meta.get("corrected_fingerprint"):
        raise ValueError("wrong corrected paper version")
    if "excluded_table_rows" in meta:
        if kind != "paper" or not meta["excluded_table_rows"]:
            raise ValueError("expected an affected paper and table rows")
        validate_anchors(db, targets[0][0], meta["excluded_table_rows"])
    pairs = meta.get("corrected_tables", [])
    if not isinstance(pairs, list):
        raise ValueError("expected a table mapping list")
    for item in pairs:
        if not isinstance(item, dict) or set(item) != {"original", "replacement"}:
            raise ValueError("expected original and replacement table numbers")
        for fp, key in [(targets[0][0], "original"), (row["fp"], "replacement")]:
            if (
                type(item[key]) is not int
                or item[key] < 1
                or not db.execute(
                    "SELECT 1 FROM paper_tables WHERE fp=? AND ordinal=?", (fp, item[key])
                ).fetchone()
            ):
                raise ValueError("unknown correction table")


def _formula_candidates(db, record, rows):
    """Use only exact, unique labels on version-pinned correction links.

    A label identifies a candidate for inspection, not an automatic replacement.
    Check both full documents even if the user selected only one item.
    """
    if not any(r.get("printed_label") for r in rows):
        return
    edges = db.execute(
        """SELECT DISTINCT a.id,a.fp,c.id,c.fp FROM current c
           JOIN links l ON l.rid=c.rid JOIN current a ON a.id=l.target
           WHERE (a.id=? OR c.id=?) AND l.relation='corrects'
           AND a.visibility='available' AND c.visibility='available'
           AND json_extract(c.meta,'$.corrected_fingerprint')=a.fp ORDER BY a.id,c.id""",
        (record["id"], record["id"]),
    ).fetchall()
    if not edges:
        return

    def labels(fp):
        out = {}
        for n, tab, raw in db.execute(
            "SELECT n,tab,item FROM jats_expressions WHERE fp=? ORDER BY n", (fp,)
        ):
            item = _checked_expression(fp, n, tab, raw, "JATS")
            label = item.get("printed_label")
            if label:
                out.setdefault(label, []).append(item)
        return out

    source = labels(record["fp"])
    for a, af, c, cf in edges:
        forward = record["id"] == a
        uid, fp = (c, cf) if forward else (a, af)
        target = labels(fp)
        for row in rows:
            label = row.get("printed_label")
            if not label or len(source.get(label, [])) != 1 or len(target.get(label, [])) != 1:
                continue
            pair = target[label][0]
            row.setdefault("formula_candidates", []).append(
                dict(
                    id=uid,
                    fingerprint=fp,
                    anchor=pair["anchor"],
                    printed_label=label,
                    role="correction" if forward else "original",
                    basis="same_printed_label",
                    review_required=True,
                    automatic_replacement=False,
                    query_args=dict(
                        action="formulas", query=uid, limit=1, offset=pair["index"] - 1
                    ),
                )
            )


def read(db, record, action, part, other, limit, offset):
    if record["kind"] not in ("paper", "reference") or not ready(db):
        raise ValueError("expected a paper and document index")
    fp = record["fp"]
    doc = db.execute("SELECT status,sections FROM documents WHERE fp=?", (fp,)).fetchone()
    result = {
        "id": record["id"],
        "fingerprint": fp,
        "source_status": doc[0] if doc else "no_jats",
        "screening_only": True,
        "hits": [],
    }

    embedded = source_notices(db, fp)
    if embedded:
        result["jats_notices"] = embedded
    if targets := corrected_sources(db, record["id"]):
        result["corrected_sources"] = targets
    refs = notices(db, record["id"])
    if refs:
        result["publication_notices"] = refs

    def finish(rows):
        result["hits"] = rows[:limit]
        result["returned"] = len(result["hits"])
        result["next_offset"] = offset + limit if len(rows) > limit else None
        return result

    if action == "formulas":
        if not _formula_tables(db):
            raise ValueError("rebuild document index for MathML")
        result["display_only"] = True
        result["jats_indexed"] = _has_jats_formulas(db) and bool(
            db.execute("SELECT 1 FROM jats_formula_sources WHERE fp=?", (fp,)).fetchone()
        )
        page = finish(
            [
                _checked_expression(fp, *r)
                for r in db.execute(
                    f"""SELECT n,tab,item,source FROM ({expression_query(db)})
                   WHERE fp=? AND (?=0 OR tab=?) AND instr(lower(item),lower(?))>0 ORDER BY n LIMIT ? OFFSET ?""",
                    (fp, part, part, other, limit + 1, offset),
                )
            ]
        )
        if result["jats_indexed"]:
            _formula_candidates(db, record, page["hits"])
        return page
    if action == "sections":
        sections = json.loads(doc[1]) if doc else {}
        return finish(
            [
                {"part": n, "path": sections[str(n)]}
                for n in sorted(map(int, sections))
                if other.casefold() in " ".join(sections[str(n)]).casefold()
            ][offset:]
        )
    if action == "citations":
        if other not in ("", "out", "in"):
            raise ValueError("use other=in or out")
        outgoing = other != "in"
        if outgoing:
            # Page numbered references before resolving local copies of the same DOI.
            query = "SELECT n,ref,doi,title FROM citations WHERE fp=? ORDER BY n"
        else:
            query = """SELECT c.n,c.ref,c.doi,r.title,r.id AS local_id FROM citations c JOIN current r
                 ON r.fp=c.fp AND r.visibility='available' WHERE c.doi=? AND c.doi<>'' ORDER BY r.id,c.n"""
        result["direction"] = "out" if outgoing else "in"
        page = []
        for row in db.execute(
            query + " LIMIT ? OFFSET ?", (fp if outgoing else record["doi"], limit + 1, offset)
        ):
            item = dict(row)
            if outgoing:
                linked = [
                    link
                    for link in embedded
                    if link.get("reference", {}).get("ordinal") == row["n"]
                ]
                if linked:
                    item["jats_notices"] = linked
            page.append(item)
        if outgoing:
            matches = {item["doi"]: [] for item in page[:limit] if item["doi"]}
            if matches:
                placeholders = ",".join("?" for _ in matches)
                for doi, uid in db.execute(
                    f"""SELECT doi,id FROM current WHERE kind='paper' AND visibility='available'
                        AND doi IN ({placeholders}) ORDER BY id""", tuple(matches),
                ):
                    matches[doi].append(uid)
            for item in page[:limit]:
                ids = matches.get(item["doi"], [])
                item["local_id"] = ids[0] if len(ids) == 1 else None
                if len(ids) > 1:
                    item["local_ids"] = ids
        return finish(page)
    if not part:
        return finish(
            [
                _corrected(json.loads(x[0]), refs)
                for x in db.execute(
                    """SELECT descriptor FROM paper_tables
            WHERE fp=? AND instr(lower(descriptor),lower(?))>0 ORDER BY ordinal LIMIT ? OFFSET ?""",
                    (fp, other, limit + 1, offset),
                )
            ]
        )
    table = db.execute(
        "SELECT descriptor FROM paper_tables WHERE fp=? AND ordinal=?", (fp, part)
    ).fetchone()
    if not table:
        raise ValueError("unknown table ordinal")
    result["table"] = _corrected(json.loads(table[0]), refs)
    prefix = digest(packed([fp, table[0]]))
    if _formula_tables(db):
        result["mathml_count"] = db.execute(
            "SELECT count(*) FROM math_expressions WHERE fp=? AND tab=?", (fp, part)
        ).fetchone()[0]
        if _has_jats_formulas(db):
            result["jats_count"] = db.execute(
                "SELECT count(*) FROM jats_expressions WHERE fp=? AND tab=?", (fp, part)
            ).fetchone()[0]
        if result["mathml_count"] or result.get("jats_count"):
            result["formulas_action"] = "formulas"
    excluded = {a["anchor"]: a["notice_id"] for a in result["table"].get("excluded_table_rows", [])}
    return finish(
        [
            {
                "ordinal": part,
                "line": x[0],
                "cells": _checked_cells(prefix, x[0], x[1], x[2]),
                "anchor": x[2],
                **(
                    {"excluded_by": excluded[x[2]], "eligible_for_ranking": False}
                    if x[2] in excluded
                    else {}
                ),
            }
            for x in db.execute(
                """SELECT line,cells,anchor FROM table_rows WHERE fp=? AND ordinal=?
        AND instr(lower(cells),lower(?))>0 ORDER BY line LIMIT ? OFFSET ?""",
                (fp, part, other, limit + 1, offset),
            )
        ]
    )


def verify(db):
    if not ready(db):
        return
    if (
        _formula_tables(db)
        and db.execute(
            """SELECT 1 FROM math_sources m WHERE m.total!=(SELECT count(*) FROM math_expressions e WHERE e.fp=m.fp) LIMIT 1"""
        ).fetchone()
    ):
        raise ValueError("missing MathML entries")
    if _formula_tables(db):
        for fp, n, tab, raw in db.execute("SELECT fp,n,tab,item FROM math_expressions"):
            _checked_expression(fp, n, tab, raw, "MathML")
    if _has_jats_formulas(db):
        if db.execute("""SELECT 1 FROM jats_formula_sources j LEFT JOIN math_sources m USING(fp)
          WHERE m.fp IS NULL OR j.total!=(SELECT count(*) FROM jats_expressions e WHERE e.fp=j.fp)
          OR (j.total>0 AND ((SELECT min(n) FROM jats_expressions WHERE fp=j.fp)!=m.total+1
           OR (SELECT max(n) FROM jats_expressions WHERE fp=j.fp)!=m.total+j.total)) LIMIT 1""").fetchone():
            raise ValueError("missing JATS expression")
        for fp, n, tab, raw, total in db.execute("""SELECT e.fp,e.n,e.tab,e.item,j.total
            FROM jats_expressions e LEFT JOIN jats_formula_sources j USING(fp)"""):
            if total is None:
                raise ValueError("changed JATS expression")
            _checked_expression(fp, n, tab, raw, "JATS")
    for fp, n, descriptor in db.execute("SELECT fp,ordinal,descriptor FROM paper_tables"):
        prefix = digest(packed([fp, descriptor]))
        total = 0
        for line, raw, anchor in db.execute(
            "SELECT line,cells,anchor FROM table_rows WHERE fp=? AND ordinal=? ORDER BY line",
            (fp, n),
        ):
            total += 1
            if line != total:
                raise ValueError("changed table row or descriptor")
            _checked_cells(prefix, line, raw, anchor)
        if total != json.loads(descriptor)["row_count"]:
            raise ValueError("missing table rows")
    for (meta,) in db.execute(
        "SELECT meta FROM records WHERE kind='review' AND json_type(meta,'$.table_anchors') IS NOT NULL"
    ):
        m = json.loads(meta)
        validate_anchors(db, m["source_fp"], m["table_anchors"])
    for (meta,) in db.execute(
        "SELECT meta FROM records WHERE kind='review' AND json_type(meta,'$.support') IS NOT NULL"
    ):
        for ref in json.loads(meta)["support"]:
            validate_anchors(db, ref["fingerprint"], ref["table_anchors"])
