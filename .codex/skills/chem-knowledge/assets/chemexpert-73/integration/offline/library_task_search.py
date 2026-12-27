"""Read pinned evidence and find observable examples without inferring sample identity."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter

from . import library_diagnostics as diagnostics
from .library_reactions import equation_key, parse_reaction_query
from .library_store import snapshot
from .library_terms import method_request, review_focus


def _index(root, db):
    path = root / "integration" / "workflow-observations.json"
    if not path.is_file():
        return {}
    doc = json.loads(path.read_text("utf8"))
    if doc.get("schema") != 1 or doc.get("snapshot") != snapshot(db):
        return {}
    return doc["records"]


def _observation(records, row, part):
    obs = records.get(row["id"], {})
    if obs.get("fingerprint") != row["fp"]:
        return None
    if "parts" in obs:
        return next((v for v in obs["parts"] if v["part"] == part), None)
    return obs if part == 0 else None


def _selected(db, filters, requirements, engine):
    if not isinstance(requirements, list) or not 1 <= len(requirements) <= 12:
        raise ValueError("select 1 to 12 record versions")
    where, args = filters
    seen = set()
    for spec in requirements:
        if not isinstance(spec, dict) or spec.keys() - {"record_id", "part", "fingerprint"}:
            raise ValueError("expected record_id, fingerprint and optional part")
        uid = spec.get("record_id")
        fp = spec.get("fingerprint")
        part = spec.get("part", 0)
        if (
            not isinstance(uid, str)
            or not 1 <= len(uid) <= 512
            or not isinstance(fp, str)
            or not re.fullmatch("[0-9a-f]{64}", fp)
            or type(part) is not int
            or not 0 <= part < 2**31
            or (uid, part) in seen
        ):
            raise ValueError("invalid or duplicate workflow selection")
        seen.add((uid, part))
        row = db.execute(
            f"""SELECT r.* FROM current r JOIN spans s ON s.rid=r.rid
            WHERE r.id=? AND r.fp=? AND s.part=? AND r.visibility='available' AND {where}""",
            (uid, fp, part, *args),
        ).fetchone()
        if not row:
            raise ValueError("record version, part or scope changed; select evidence again")
        if (
            engine
            and row["kind"] in {"case", "diagnostic"}
            and json.loads(row["meta"]).get("engine") != engine
        ):
            raise ValueError("selected case does not match workflow engine")
        yield row, part, {}


def _selector(q, kind, engine):
    def has(pattern):
        return re.search(pattern, q, re.I)

    if not has(r"[?]|能否|怎样|如何|是否|为什么|为何|何以|does |can |how |why "):
        return None
    if has(
        r"->|<-|[→←]|10\.\d{4,}/|(?:paper|case|curve|diagnostic|reference|reaction):|PMC\d+|[a-z0-9_-]+\.(?:out|log|json|csv)"
    ):
        return None
    engines = {v.lower() for v in diagnostics.ENGINES.values() if v.lower() in q.lower()}
    if engines and engine and engines != {engine.lower()}:
        return None
    if kind in {"reaction", "all"}:
        match = re.search(
            r"(?<![\d.零一二三四五六七八九十])([1-9]\d?|[一二两三四五六七八九十])\s*个\s*(羟基|甲酸根|氢原子|氧原子|OH\*|HO\*|[A-Z][A-Za-z0-9]*\*)",
            q,
        )
        if match and not has("反应物|脱附|desorp|消耗|负系数"):
            n = match[1].replace("两", "二")
            count = int(n) if n.isdigit() else "零一二三四五六七八九十".index(n)
            states = {
                "羟基": ["HO*", "OH*"],
                "甲酸根": ["HCOO*"],
                "氢原子": ["H*"],
                "氧原子": ["O*"],
            }.get(match[2], [match[2]])
            return "product_coefficient", dict(coefficient=count, products=states)
        if (
            has("附加|附带|参照|额外|auxiliary")
            and has("表面|slab|基底")
            and has("图像|路径|端点|起点|终点|endpoint")
        ):
            return "path_reference", {}
    if kind in {"case", "diagnostic", "all"}:
        if has("能量分解|Ecomp_energy") and has("标签|收敛|训练|final_energy|current_energy"):
            return "energy_fields", dict(
                converged=False if has("未收敛|不收敛") else True if has("已收敛") else None
            )
        if has("正常退出|正常终止|normal termination|normal exit"):
            if (engine == "ORCA" or has("ORCA")) and has("频率|极小|最低点|Hessian|minimum"):
                return "orca_incomplete_hessian", {}
            if (
                engine in {None, "Gaussian"}
                and not has("ORCA|VASP")
                and has("势能面|PES|扫描|scan|优化中止|优化停止|步数上限")
            ):
                return "gaussian_termination", dict(scan=bool(has("扫描|势能面|PES|scan")))
        if (
            engine in {None, "VASP"}
            and has("NEB")
            and has("力|收敛|force")
            and not has("Gaussian|ORCA")
        ):
            return "neb_image", {}
    if kind in {"curve", "all"} and has("电位|电流密度|伏安|potential|density"):
        order = bool(has("排序|采集顺序|连线|回扫|升降|sort|acquisition"))
        if order or has("参照|参比|换算|单位|unit|reference"):
            refs = re.findall(
                r"(?<![A-Za-z])(?:SCE|RHE|SHE|Ag/AgCl(?:-3M)?|Hg/HgO(?:-0.1M-NaOH)?|MSE-sat|Fc/Fc\+|Li/Li\+)(?![A-Za-z])",
                q,
                re.I,
            )
            surface = re.search(r"([A-Z][a-z]?)\s*(?:\((\d{3})\)|多晶|poly)", q)
            return "potential_series", dict(
                order=order,
                references=refs,
                surface=[surface[1], surface[2] or "poly"] if surface else [],
            )
    if (
        kind in {"paper", "all"}
        and has("生产段|生产期|production")
        and has("步长|步数|统计|收敛|时长|step|duration")
    ):
        return "md_production", dict(
            title_terms=re.findall(
                r"(?<![A-Za-z0-9])(?:[A-Z][a-z]?\d*){1,5}(?![A-Za-z0-9])", re.sub(r"\bMD\b", "", q)
            )
        )
    if kind in {"paper", "reference", "all"}:
        concepts = [
            term
            for term in (
                "最大速率",
                "无量纲",
                "活度",
                "更正",
                "标准浓度",
                "准平衡",
                "覆盖度",
                "计量数",
                "速率控制度",
                "交换电流",
                "表观活化能",
                "电荷转移系数",
                "稳态近似",
                "传质极限",
            )
            if term in q.replace("活动度", "活度")
        ]
        if (
            kind == "all"
            and concepts
            and review_focus(q) in {"detailed_balance", "coverage_kinetics"}
        ):
            return None
        if concepts and concepts != ["更正"]:
            return "review_link", dict(concepts=concepts)
    return None


def _examples(db, root, filters, q, signal, criteria, engine, records, report):
    where, args = filters
    if signal == "review_link":
        seen = set()
        for row in db.execute(
            f"""SELECT r.*,v.id note_id,v.fp note_fp,s.part note_part,p.body note_text
             FROM current r JOIN links l ON l.target=r.id JOIN current v ON v.rid=l.rid
             JOIN spans s ON s.rid=v.rid JOIN passages p ON p.rowid=s.seq
             WHERE {where} AND r.kind IN ('paper','reference') AND v.kind='review'
             AND v.visibility='available' AND l.relation='reviews' ORDER BY r.id,v.id,s.part""",
            args,
        ):
            if row["id"] not in seen and all(t in row["note_text"] for t in criteria["concepts"]):
                seen.add(row["id"])
                yield (
                    row,
                    0,
                    dict(
                        quote_origin="review_note",
                        note_id=row["note_id"],
                        note_fingerprint=row["note_fp"],
                        note_part=row["note_part"],
                        trace_query=dict(action="trace", query=row["note_id"], other=row["id"]),
                    ),
                )
        return
    if signal == "orca_incomplete_hessian":
        for row in diagnostics.matches(db, root, signal, where, args, report=report):
            if diagnostics.evidence(report, row)["normal_exit"]:
                yield row, 0, {}
        return
    if signal in {"product_coefficient", "path_reference"}:
        condition = parse_reaction_query(re.sub(r"(?:OH|HO)\*", "", q), "reaction")
        for row in db.execute(
            f"SELECT r.* FROM current r WHERE {where} AND r.kind='reaction' ORDER BY r.id", args
        ):
            meta = json.loads(row["meta"])
            if condition and not condition.matches(meta):
                continue
            if signal == "path_reference":
                if meta.get("basis") != "image endpoints":
                    continue
                checks = _checks(db, row)
                if checks.get("auxiliary_slab"):
                    yield row, 0, {}
            else:
                try:
                    products = equation_key(meta.get("equation", ""))[1]
                except ValueError:
                    continue
                if any(
                    sign == "+" and species in criteria["products"] and n == criteria["coefficient"]
                    for sign, species, n in products
                ):
                    yield row, 0, {}
        return
    if signal == "neb_image":
        for row in db.execute(
            f"""SELECT r.* FROM current r WHERE {where} AND r.kind IN ('case','diagnostic')
              AND json_extract(r.meta,'$.engine')='VASP' AND lower(r.title) LIKE '%neb%' ORDER BY r.id""",
            args,
        ):
            if not re.search(r"/\d+/OUTCAR$", row["title"]):
                continue
            signals = _checks(db, row).get("signals", {})
            tol = signals.get("EDIFFG")
            norm = signals.get("raw_max_norm_eV_A")
            if (
                tol is not None
                and tol < 0
                and norm is not None
                and norm < abs(tol)
                and signals.get("ionic_accuracy_stop")
            ):
                yield row, 0, dict(signals=signals, scope="single_image_raw_force_only")
        return
    for uid, obs in sorted(records.items()):
        if obs["type"] != signal:
            continue
        if signal == "energy_fields":
            if criteria["converged"] is not None and obs["converged"] != criteria["converged"]:
                continue
            if "Ecomp_energy" not in obs:
                continue
        if signal == "potential_series":
            if criteria["order"] and not obs["both_directions"]:
                continue
            if not criteria["order"] and not obs["density_unit"]:
                continue
            if any(ref.lower() != str(obs["reference"]).lower() for ref in criteria["references"]):
                continue
        if signal == "gaussian_termination" and not obs["stopped_before_exit"]:
            continue
        row = db.execute(
            f"SELECT r.* FROM current r WHERE r.id=? AND r.fp=? AND {where}",
            (uid, obs["fingerprint"], *args),
        ).fetchone()
        if not row or (
            engine
            and row["kind"] in {"case", "diagnostic"}
            and json.loads(row["meta"]).get("engine") != engine
        ):
            continue
        title = unicodedata.normalize("NFKC", row["title"])
        if (
            signal == "gaussian_termination"
            and criteria["scan"]
            and not re.search("pes|scan", title, re.I)
        ):
            continue
        if (
            signal == "potential_series"
            and criteria["surface"]
            and title.split()[:2] != criteria["surface"]
        ):
            continue
        if signal == "md_production" and any(
            not re.search(r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])", title)
            for term in criteria["title_terms"]
        ):
            continue
        yield row, obs.get("parts", [{"part": 0}])[0]["part"], {}


def _checks(db, row):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='science'").fetchone():
        return {}
    record = db.execute("SELECT detail FROM science WHERE fp=?", (row["fp"],)).fetchone()
    return json.loads(record[0]).get("source_audit", {}).get("checks", {}) if record else {}


def resolve(db, root, skill, question, kind, filters, limit, offset, requirements, hit):
    """Explicit selection is atomic across pages. Examples are discovery aids only."""
    q = unicodedata.normalize("NFKC", question)
    engine = diagnostics.ENGINES.get(skill)
    selected = requirements is not None
    if selected:
        signal, criteria = "selected_records", {}
    else:
        # An illustrative example must not override an explicit lookup.
        if method_request(q, kind):
            return None
        if kind in {"all", "reaction"} and re.search(
            r"解离|生成|产生|形成|forming|formation of|dissociat", q, re.I
        ):
            scope = parse_reaction_query(q, kind)
            if scope and scope.role:
                return None
        choice = _selector(q, kind, engine)
        if not choice:
            return None
        signal, criteria = choice
    records = _index(root, db)
    report = diagnostics.load(root) if signal == "orca_incomplete_hessian" else None
    if selected:
        rows = list(_selected(db, filters, requirements, engine))
    else:
        rows = _examples(db, root, filters, q, signal, criteria, engine, records, report)
    hits = []
    counts = Counter()
    count = 0
    for count, (row, part, details) in enumerate(rows, 1):
        observation = _observation(records, row, part)
        if observation and signal == "energy_fields":
            counts[str(observation.get("different_values", "missing"))] += 1
        if observation and signal == "potential_series":
            counts[str(observation.get("density_unit"))] += 1
        if offset < count <= offset + limit:
            item = hit(db, root, row, part=part)
            if observation:
                item["observation"] = observation
            if details:
                item["match_details"] = details
            if selected and item["kind"] == "reaction":
                check = parse_reaction_query(q, "reaction")
                if check and not check.matches(item):
                    item["context_warning"] = "reaction_filter_mismatch"
            item["match"] = "selected_record" if selected else "example_only"
            hits.append(item)
    task = dict(
        mode="selection" if selected else "observations",
        signal=signal,
        criteria=criteria,
        requires_identity_check=True,
        requires_applicability_check=True,
        offset=offset,
        matching_records=count,
        next_offset=offset + limit if offset + limit < count else None,
    )
    gaps = [] if hits else ["no_task_matches_on_page"]
    if signal == "orca_incomplete_hessian" and not report:
        gaps.append("case_diagnostic_index_unavailable")
    if not records and signal in {
        "gaussian_termination",
        "energy_fields",
        "potential_series",
        "md_production",
    }:
        gaps.append("current_observation_index_unavailable")
    if counts:
        task["group_by"] = "different_values" if signal == "energy_fields" else "density_unit"
        task["counts"] = dict(counts)
    if not selected:
        task["examples_only"] = True
        task["scope"] = (
            "Only listed observation criteria and explicit filters applied. Confirm the original record and all other conditions."
        )
    return dict(hits=hits, returned=len(hits), task_search=task, gaps=gaps)


def frame_request(query, kind):
    """Recognize explicit archive positions, never use a frame count as an index."""
    if kind not in {"all", "case", "diagnostic"}:
        return None
    text = unicodedata.normalize("NFKC", query)
    if not re.search(
        r"硅.{0,10}(?:压缩|轨迹)|碳势|(?<![A-Za-z])(?:MTP|GAP[\s-]?17)(?![A-Za-z0-9])|silicon\s+compression",
        text,
        re.I,
    ):
        return None
    if re.search(r"[:~]|\d\s*[帧步]?\s*[-\u2013至到]\s*(?:第\s*)?\d", text):
        return None
    tokens = {
        "frame": r"第\s*(\d+)\s*帧|(?<![A-Za-z])frame\s*#?\s*(\d+)(?![\d.])",
        "step": r"第\s*(\d+)\s*步|(?<![A-Za-z])step\s*#?\s*(\d+)(?![\d.])",
    }
    indices = {}
    for key, rx in tokens.items():
        values = [int(x or y) for x, y in re.findall(rx, text, re.I)]
        if len(values) > 1:
            return None
        if values:
            indices[key] = values[0]
    if not indices:
        return None
    terms = []
    for pattern, concept in (
        (r"硅|(?<![A-Za-z])Si(?:licon)?(?![A-Za-z])", "硅"),
        (r"碳势|\bcarbon\b", "碳"),
        (r"(?<![A-Za-z])MTP(?![A-Za-z])", "MTP"),
        (r"GAP[\s-]?17", "GAP-17"),
    ):
        if re.search(pattern, text, re.I):
            terms.append(concept)
    if not terms:
        return None
    return dict(indices=indices, terms=terms)


def frame_hits(db, root, where, args, request, limit, offset, hit):
    """Read explicit frame locators. Preserve all candidates and match on every index."""
    rows = db.execute(
        f"""SELECT r.*,s.part,p.body FROM current r JOIN spans s ON s.rid=r.rid
        JOIN passages p ON p.rowid=s.seq WHERE {where}
        AND r.kind IN ('case','diagnostic') AND r.visibility='available'
        AND (p.locator LIKE 'frames/%' OR p.locator LIKE 'training/head %')
        ORDER BY r.id,s.part""",
        args,
    )
    hits = []
    count = 0
    for row in rows:
        if not all(t in row["title"] + " " + row["tags"] for t in request["terms"]):
            continue
        body = unicodedata.normalize("NFKC", row["body"])
        matches = {
            "frame": re.search(r"第\s*(\d+)\s*帧", body),
            "step": re.search(r"(?<![\d.+-])(\d+)\s*步", body),
        }
        if not all(matches[k] and int(matches[k][1]) == n for k, n in request["indices"].items()):
            continue
        count += 1
        if offset < count <= offset + limit:
            item = hit(db, root, row, part=row["part"])
            hits.append(
                {
                    **item,
                    "match": "frame_location",
                    "matching_indices": {k: int(v[1]) for k, v in matches.items() if v},
                }
            )
    return hits, dict(
        mode="frame_location",
        frame_filter=request,
        matching_records=count,
        requires_identity_check=True,
        next_offset=offset + limit if offset + limit < count else None,
    )


def mechanism_request(query, kind):
    """Explicit lookup syntax only. Keep mechanism labels distinct from review IDs."""
    if kind not in {"diagnostic", "all"}:
        return None
    text = unicodedata.normalize("NFKC", query).strip()
    match = re.fullmatch(
        r"(?i:Zacros)\s+(?:(?P<surface>(?:[A-Z][a-z]?\d*)+\(\d{3,4}\))\s+)?[Rr](?P<step>\d{1,8})",
        text,
    )
    if not match:
        return None
    return dict(engine="Zacros", surface=match["surface"], step="R" + match["step"])


def mechanism_hits(db, root, where, args, request, limit, offset, hit):
    params = [*args, request["engine"], request["engine"] + " " + request["step"]]
    if request["surface"]:
        where += " AND json_extract(r.meta,'$.conditions.surface')=?"
        params.insert(len(args), request["surface"])
    rows = db.execute(
        f"""SELECT r.*,s.part FROM current r JOIN spans s ON s.rid=r.rid
        JOIN passages p ON p.rowid=s.seq WHERE {where}
        AND r.kind='diagnostic' AND r.visibility='available'
        AND json_extract(r.meta,'$.engine')=? AND p.locator=?
        ORDER BY r.id,s.part""",
        params,
    )
    hits = []
    count = 0
    for count, row in enumerate(rows, 1):
        if offset < count <= offset + limit:
            item = hit(db, root, row, part=row["part"])
            hits.append({**item, "match": "mechanism_step", "diagnostic_only": True})
    return hits, dict(
        mode="mechanism_step",
        mechanism_filter=request,
        matching_records=count,
        requires_identity_check=True,
        next_offset=offset + limit if offset + limit < count else None,
    )
