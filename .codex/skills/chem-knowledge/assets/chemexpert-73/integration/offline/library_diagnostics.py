"""Read version-bound diagnostic evidence without an installed engine package."""

# ruff: noqa: RUF001
from __future__ import annotations

import json
import re


def load(root):
    file = root / "integration" / "case-diagnostics.json"
    return json.loads(file.read_text("utf8")) if file.is_file() else {}


def evidence(report, row):
    binding = report.get("bindings", {}).get(row["id"])
    if not binding or row["visibility"] != "available" or binding["fingerprint"] != row["fp"]:
        return None
    meta = json.loads(row["meta"])
    digest = meta.get("member_sha256") or meta.get("sha256")
    if not digest or digest != binding["sha256"]:
        return None
    return dict(
        **report["alerts"][digest],
        output_sha256=digest,
        parser=report["parser"],
        scope=report["scope"],
        diagnostic_only=True,
        interpretation="频率计算有明确错误。保留打印值用于排障，不能据此判定极小值或计算振动光谱和热化学校正。",
    )


def signal(query):
    name = " ".join(query.lower().split()).strip("。?!！？，")
    if re.fullmatch(
        r"(?:orca\s*)?(?:(?:incomplete\s+hessian)|(?:hessian(?:\s+matrix)?\s*(?:isn't complete|is not complete|incomplete|不完整|未完成))|(?:海森矩阵不完整)|orca_incomplete_hessian)",
        name,
    ):
        return "orca_incomplete_hessian"
    if re.fullmatch(
        r"(?:error \()?orca[_ ]numfreq\)?[: ]*\s*(?:failed to read the input file|input read failed|输入读取失败)|orca_numfreq_input_read_failed",
        name,
    ):
        return "orca_numfreq_input_read_failed"
    return None


def matches(db, root, code, where, args, *, report=None):
    if report is None:
        report = load(root)
    found = {}
    for uid in sorted(report.get("bindings", {})):
        row = db.execute(
            f"SELECT * FROM current r WHERE r.id=? AND {where}", (uid, *args)
        ).fetchone()
        item = evidence(report, row) if row else None
        if item and any(failure["code"] == code for failure in item["failures"]):
            found.setdefault(item["output_sha256"], row)
    return list(found.values())


ENGINES = {
    "chem-gaussian-real-compute-runbook": "Gaussian",
    "chem-orca": "ORCA",
    "chem-vasp-real-compute-runbook": "VASP",
    "vasp-calculation-brain": "VASP",
}

# Use names only in a standalone subject position. Do not split substituents.
_MOLECULES = {
    "苯": "benzene",
    "蒽": "anthracene",
    "萘": "naphthalene",
    "芘": "pyrene",
    "甲苯": "toluene",
    "苯酚": "phenol",
    "吡啶": "pyridine",
    "甲烷": "methane",
    "乙烯": "ethylene",
    "乙炔": "acetylene",
    "丙酮": "acetone",
}


def title_clues(text):
    """Recover an explicit specimen name from prose, e.g. subscripted formulae."""
    if not re.search("[一-龥]", text):
        return []
    terms = []
    for molecule, word in _MOLECULES.items():
        if re.search(
            r"(?:^|[ \t]|这份|这个|检查|核对|计算|请问)" + molecule + r"(?=的|分子|结构|[ \t]|$)",
            text,
        ):
            terms.append(word)
    for token in re.findall(r"[A-Za-z0-9._+-]+", text):
        if token in {"Gaussian", "ORCA", "VASP"}:
            continue
        if re.fullmatch(r"(?:[A-Z][a-z]?[0-9]*){2,}", token) and re.search(r"\d", token):
            terms.append(token)
        elif token:
            return []
    return terms


def title_rows(db, where, args, terms):
    patterns = [
        re.compile(r"(?<![A-Za-z0-9+-])" + re.escape(word) + r"(?![A-Za-z0-9+-])") for word in terms
    ]
    return [
        row
        for row in db.execute(f"SELECT r.* FROM current r WHERE {where} ORDER BY r.id", args)
        if all(pattern.search(row["title"]) for pattern in patterns)
    ]
