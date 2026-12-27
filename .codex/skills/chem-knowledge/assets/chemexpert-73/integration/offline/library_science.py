"""Source-bound scientific annotations. Derived candidates never constitute human approval."""

# ruff: noqa: RUF001
# Chinese punctuation and scientific notation are significant here.
from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

from .library_fields import NUMBER, POWER, UNIT_EXTENSION, detached_power
from .library_store import digest, embedding_matrix, first_passage, normalized, packed

VERSION = "science-v1"
# Controlled bilingual terms. Abbreviations are matched as tokens, with long names retained.
VOCAB = {
    "reaction": {
        "HER": r"hydrogen evolution reaction|析氢",
        "OER": r"oxygen evolution reaction|析氧",
        "ORR": r"oxygen reduction reaction|氧还原",
        "CO2RR": r"CO2 (?:electro)?reduction|carbon dioxide reduction|二氧化碳还原",
        "NO3RR": r"nitrate (?:electro)?reduction|硝酸盐还原",
        "NRR": r"nitrogen reduction reaction|氮还原",
        "UOR": r"urea oxidation|尿素氧化",
        "CORR": r"carbon monoxide reduction|一氧化碳还原",
        "PCET": r"proton.coupled electron transfer|质子耦合电子转移",
    },
    "method": {
        "CHE": r"computational hydrogen electrode|计算氢电极",
        "grand canonical": r"grand.canonical|constant.potential|大正则|恒电[势位]",
        "DFT": r"density.functional theory|密度泛函",
        "NEB": r"nudged elastic band|弹性带",
        "MKM": r"micro.?(?:kinetic|kinetics)|微观动力学",
        "kMC": r"kinetic Monte Carlo|动力学蒙特卡洛",
        "TST": r"transition.state theory|过渡态理论",
        "AIMD": r"ab initio molecular dynamics|第一性原理分子动力学",
        "MLIP": r"machine.learn(?:ed|ing) (?:interatomic )?potential|机器学习势",
        "EIS": r"impedance spectroscop\w*|阻抗谱",
        "XPS": r"x.ray photoelectron|光电子能谱",
        "TDDFT": r"time.dependent density functional|含时密度泛函",
        "NMR": r"nuclear magnetic resonance|核磁",
        "Bader": r"basin charge|盆积分",
        "COHP": r"crystal orbital Hamilton population",
        "SHAP": r"Shapley additive|特征归因",
        "CV": r"cyclic voltammetr\w*|循环伏安",
        "cross-validation": r"cross.validation|交叉验证",
        "SCF": r"self.consistent field|自洽场",
    },
    "observable": {
        "FE": r"faradaic efficien\w*|法拉第效率",
        "Tafel": r"塔菲尔",
        "TOF": r"turnover frequenc\w*|周转频率",
        "ECSA": r"electrochemically active surface area|电化学活性面积",
        "MSD": r"mean.square(?:d)? displacement|均方位移",
        "RDF": r"radial distribution function|径向分布函数",
        "adsorption energy": r"adsorption energ\w*|吸附能",
        "overpotential": r"过电位",
        "free energy": r"free energ\w*|自由能",
        "activation barrier": r"activation energ\w*|势垒",
        "DOS": r"density of states|态密度",
        "work function": r"功函数",
        "coverage": r"覆盖度",
        "imaginary frequency": r"imaginary frequenc\w*|虚频",
    },
    "reference": {
        "RHE": r"reversible hydrogen electrode",
        "SHE": r"standard hydrogen electrode",
        "Ag/AgCl": r"silver.chloride electrode",
        "SCE": r"saturated calomel electrode",
    },
    "code": {
        n: ""
        for n in (
            "VASP",
            "Gaussian",
            "ORCA",
            "LAMMPS",
            "GROMACS",
            "CP2K",
            "Quantum ESPRESSO",
            "Psi4",
            "ASE",
            "PyTorch",
            "cclib",
            "Slurm",
            "RDKit",
            "MACE",
            "MDAnalysis",
        )
    },
    "parameter": {
        n: ""
        for n in (
            "EDIFF",
            "EDIFFG",
            "ENCUT",
            "ISMEAR",
            "SIGMA",
            "KPOINTS",
            "NSW",
            "NELM",
            "ISIF",
            "IBRION",
            "LDAU",
            "POTIM",
            "NELECT",
            "ISPIN",
            "MAGMOM",
            "LASPH",
        )
    },
    "functional": {
        n: "" for n in ("PBE", "BEEF-vdW", "PBE0", "SCAN", "r2SCAN", "HSE06", "B3LYP", "RPBE")
    },
}


def _term(k: str, pattern: str) -> str:
    literal = re.escape(k)
    if pattern:
        literal += "|(?i:" + pattern + ")"
    return "(?:" + literal + ")"


ENTITY_NAMES = [(tag, k, p) for tag, words in VOCAB.items() for k, p in words.items()]
ENTITY_RE = re.compile(
    r"(?<![a-zA-Z0-9])(?:"
    + "|".join(f"(?P<g{i}>{_term(k, p)})" for i, (_, k, p) in enumerate(ENTITY_NAMES))
    + r")(?![a-zA-Z0-9])"
)
VALUE = re.compile(
    rf"(?<![\w.+−-])([+−-]?{NUMBER})(?:\s*±\s*({NUMBER}))?\s*"
    r"(mA\s*(?:/|·)?\s*cm[−^-]*2|mV\s*(?:dec(?:ade)?[−^-]*1|/\s*dec(?:ade)?)|"
    r"eV\s*(?:Å\^?[−-][12]|(?:atom|unit|K)\^?[−-]1)|Å\^?[−-][12]|mM\s*s\^?[−-]1|"
    r"eV/Å|kJ/mol|kcal/mol|meV|eV|mV|V|K|°C|Å|nm|fs|ps|ns|bar|atm|mol/L|mM|M|%)(?![\w/])"
)
RECHECK = re.compile(r"[×±−^]|[xX]\s*10|[a-zA-ZÅ\d]-\d|\d[eE]\+?\d")
PH = re.compile(r"\bpH\s*(?:of|=|~|≈|:)?\s*(\d{1,2}(?:\.\d+)?)", re.I)
QUALIFIER = re.compile(
    r"may |might |suggest\w* |could |possibly |propos\w* |likely |hypothe|可能|推测", re.I
)
CAUSAL = re.compile(
    r"\b(?:leads? to|causes?|promotes?|suppresses?|attributed to|results? in|responsible for)\b|导致|促进|抑制|归因于",
    re.I,
)
FORMULA = re.compile(
    r"(?<!\w)(?:Δ[GEHS]|Eads|E_ads|kobs|TOF|FE|η|σ|i0|j0|MSD|[Gkq])[a-zA-Z0-9_()]{0,10}\s*[=≈]\s*[^\n.;]{3,130}"
)
UNCERTAINTY = re.compile(
    r"confidence interval|standard deviation|error bar|replicate|standard error|uncertaint|±|误差|置信区间",
    re.I,
)
SECTION = re.compile(
    r"results?|discussion|conclu|summary|abstract|methods?|experiment|computation|结论|结果", re.I
)
SIGNAL = re.compile(
    r"fatal error|SCF run NOT converged|Error in routine|Error termination|SCF failed|Convergence failure|Maximum CPU time exceeded|convergence NOT achieved|SCF NOT CONVERGED",
    re.I,
)
# The reported coefficients and signs still have to be checked against each source.
FORMULAS = {
    "R01": ("ΔE_ads = E(slab+NO) − E(slab) − E(NO_g)", "eV", "同一计算设置下以一分子 NO 为参照"),
    "R02": ("平均 ΔE = ΔE_cell / n", "eV/adsorbate", "核对晶胞内的实际吸附物数 n"),
    "R03": ("FE = |z| F n_product / |Q|", "1", "产物量用 mol，电荷用 C，时间窗一致"),
    "R06": ("TOF = product_rate / active_sites", "s⁻¹", "产物与位点按同一种数量基准计"),
    "R08": ("maxᵢ ‖Fᵢ‖ < |EDIFFG|", "eV/Å", "负 EDIFFG 的离子优化，另查约束自由度"),
    "R10": ("D = slope(MSD) / (2d)", "length²/time", "d 是选取的扩散维数，拟合区间应呈正常扩散"),
    "R19": ("μ(H⁺) + μ(e⁻) = ½ G(H₂)", "energy", "标准氢电极平衡参照，pH 0，氢气 1 bar，298 K"),
    "R22": ("kᵢⱼ Pᵢ = kⱼᵢ Pⱼ", "s⁻¹", "热力学平衡下的微观状态对"),
    "R29": ("SE² = Σ(Bᵢ − B̄)² / [m(m−1)]", "observable²", "m 个等长且近似独立的块，m > 1"),
    "R34": ("δ = (σ_ref − σ_calc) / (1 − σ_ref)", "1", "σ 使用无量纲值，最后按需换为 ppm"),
}


def init(db: sqlite3.Connection) -> None:
    for statement in (
        "CREATE INDEX IF NOT EXISTS record_fp ON records(fp)",
        "CREATE TABLE IF NOT EXISTS science(fp TEXT PRIMARY KEY,topic TEXT,detail TEXT)",
        "CREATE TABLE IF NOT EXISTS mentions(fp TEXT,entity TEXT,part INTEGER,surface TEXT,PRIMARY KEY(fp,entity))",
        "CREATE INDEX IF NOT EXISTS concepts ON mentions(entity)",
        "CREATE TABLE IF NOT EXISTS assertions(fp TEXT,part INTEGER,subject TEXT,predicate TEXT,object TEXT,qualifier TEXT,context TEXT)",
        "CREATE INDEX IF NOT EXISTS assertions_origin ON assertions(fp)",
        "CREATE TABLE IF NOT EXISTS comparisons(fp TEXT PRIMARY KEY,family TEXT,conditions TEXT,amount REAL,unit TEXT)",
        "CREATE INDEX IF NOT EXISTS comparison_group ON comparisons(family)",
        "CREATE TABLE IF NOT EXISTS similar(fp TEXT,target TEXT,cosine REAL,overlap REAL,verdict TEXT,PRIMARY KEY(fp,target))",
        "CREATE INDEX IF NOT EXISTS similar_reverse ON similar(target)",
    ):
        db.execute(statement)
    db.execute("INSERT OR REPLACE INTO config VALUES('science',?)", (VERSION,))


def ready(db: sqlite3.Connection) -> bool:
    return bool(
        db.execute("SELECT 1 FROM config WHERE key='science' AND value=?", (VERSION,)).fetchone()
    )


def entities(text: str) -> dict[str, str]:
    out = {}
    for match in ENTITY_RE.finditer(text):
        tag, k, _ = ENTITY_NAMES[int(match.lastgroup[1:])]
        out.setdefault(f"{tag}:{k}", match[0])
    return out


def _quantity(number: str) -> float:
    literal = re.sub(POWER, "e", number).replace("−", "-")
    value = float(literal)
    if value == 0 and re.search("[1-9]", literal.lower().partition("e")[0]):
        return math.nan  # Underflow cannot establish a zero measurement.
    return value


def measurements(text: str, part: int) -> list[dict]:
    output = []
    for m in VALUE.finditer(text):
        if detached_power(text, m.start()) or UNIT_EXTENSION.match(text, m.end()):
            continue
        value = _quantity(m[1])
        error = _quantity(m[2]) if m[2] else None
        if not math.isfinite(value) or (error is not None and not math.isfinite(error)):
            continue
        context = text[max(0, m.start() - 65) : m.end() + 70]
        output.append(
            dict(
                value=value,
                error=error,
                unit=m[3],
                context=context,
                part=part,
            )
        )
        if len(output) >= 6:
            break
    for m in PH.finditer(text):
        output.append(
            dict(
                value=float(m[1]),
                unit="pH",
                context=text[max(0, m.start() - 45) : m.end() + 50],
                part=part,
            )
        )
    return output


def _causal(text: str, part: int) -> list[tuple]:
    rows = []
    for sentence in re.split(r"(?<=[.!?。])\s+", text):
        match = CAUSAL.search(sentence)
        if not match:
            continue
        left = sentence[: match.start()].strip()[-120:]
        right = sentence[match.end() :].strip()[:120]
        if len(left) < 4 or len(right) < 4:
            continue
        label = "qualified" if QUALIFIER.search(sentence) else "reported"
        if re.search(
            r"\b(?:not|neither|never|no|cannot|unlikely|inconclusive)\b|不能|未能|并非",
            sentence,
            re.I,
        ):
            label = "negation_present"
        rows.append((part, left, match[0], right, label, sentence[:600]))
    return rows


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def comparison_key(row: sqlite3.Row, m: dict) -> tuple | None:
    if row["kind"] == "reaction" and m.get("reaction_eV") is not None and m.get("equation"):
        if not _finite_number(m["reaction_eV"]):
            return None
        family = [m.get(v) for v in ("composition", "facet", "equation")]
        conditions = {k: m.get(k) for k in ("functional", "engine", "structure_ids", "basis")}
        return digest(packed(family)), packed(conditions), float(m["reaction_eV"]), "eV"
    fields = m.get("conditions")
    if (
        isinstance(fields, dict)
        and fields.get("observable")
        and fields.get("system")
        and _finite_number(fields.get("value"))
        and m.get("units")
    ):
        raw = dict(fields)
        amount = float(raw.pop("value"))
        return (
            digest(packed([fields["observable"], fields["system"]])),
            packed(raw),
            amount,
            m["units"],
        )
    return None


def analyze(db: sqlite3.Connection, row: sqlite3.Row) -> None:
    fp, kind = row["fp"], row["kind"]
    m = json.loads(row["meta"])
    subject = row["subject"]
    topic = (
        m.get("topic")
        or m.get("engine")
        or (row["source"] if kind in ("manual", "method") else kind)
    )
    summary = {
        "subject": subject,
        "topic": topic,
        "record_type": kind,
        "derived_from": fp,
        "screening_only": True,
    }
    observed = {f"subject:{subject}": (-1, subject), f"topic:{topic}": (-1, topic)}

    def mark(text: str, part: int) -> None:
        for entity, surface in entities(text).items():
            observed.setdefault(entity, (part, surface))

    mark(row["title"] + " " + row["tags"][:150], -1)
    if m.get("engine"):
        observed["engine:" + m["engine"]] = (-1, m["engine"])
    if m.get("functional"):
        observed["functional:" + m["functional"]] = (-1, m["functional"])
    if m.get("facet"):
        observed["facet:" + m["facet"]] = (-1, m["facet"])
    if m.get("composition"):
        observed["formula:" + m["composition"]] = (-1, m["composition"])
    if m.get("doi"):
        observed["doi:" + m["doi"].lower()] = (-1, m["doi"])
    if kind == "method":
        observed["parameter:" + row["title"]] = (-1, row["title"])
    if kind == "review" and row["revision"] == 0 and row["id"].split(":", 1)[1] in FORMULAS:
        expr, unit, condition = FORMULAS[row["id"].split(":", 1)[1]]
        summary["formula"] = {
            "expression": expr,
            "unit": unit,
            "condition": condition,
            "origin": "curated_interpretation",
        }
    for key in (
        "formula",
        "conditions",
        "units",
        "limitations",
        "limits",
        "finding",
        "version",
        "reference",
        "check",
        "equation",
        "reaction_eV",
        "activation_eV",
        "source_hash",
    ):
        if m.get(key) is not None:
            summary[key] = m[key]
    if kind in ("paper", "review", "method", "reference") or row["revision"] > 0:
        values = []
        formulas = []
        links = []
        evidence = {}
        cues = {}
        total = 0
        for part, loc, body in db.execute(
            """SELECT part,locator,body FROM spans s JOIN passages p ON p.rowid=s.seq
                     WHERE s.rid=? ORDER BY part""",
            (row["rid"],),
        ):
            total += 1
            text = " ".join(body.split())
            head = loc.split(" · ")[0]
            if kind == "paper":
                if head == "Abstract":
                    evidence.setdefault("abstract", part)
                if re.search(r"conclu|summary", head, re.I):
                    evidence.setdefault("conclusion", part)
                if re.search(r"method|computation|experiment|measurement", head, re.I):
                    evidence.setdefault("methods", part)
                if re.search(r"results?|discussion", head, re.I):
                    evidence.setdefault("results", part)
                if UNCERTAINTY.search(text):
                    cues.setdefault("uncertainty", part)
                if QUALIFIER.search(text):
                    cues.setdefault("qualified_language", part)
                if re.search(
                    r"limitations?|caution|drawback|shortcoming|unclear|remain[s]? unknown",
                    text,
                    re.I,
                ):
                    cues.setdefault("limitations", part)
            if part <= 2 or SECTION.search(head) or kind != "paper" or head.startswith("p."):
                mark(text[:1300], part)
            if len(values) < 24:
                values.extend(measurements(text, part)[: 24 - len(values)])
            if len(formulas) < 5:
                formulas.extend(
                    {"part": part, "candidate": x[0]}
                    for x in list(FORMULA.finditer(text))[: 5 - len(formulas)]
                )
            if kind == "paper" and len(links) < 6 and CAUSAL.search(text):
                links.extend(_causal(text, part)[: 6 - len(links)])
        summary.update(
            passages_screened=total,
            quantities=values,
            formula_candidates=formulas,
            section_parts=evidence,
            cues=cues,
        )
        if kind == "paper":
            summary["review_needs"] = [
                f"locate_{s}" for s in ("methods", "conclusion") if s not in evidence
            ]
            if "uncertainty" not in cues:
                summary["review_needs"].append("check_uncertainty")
            if m.get("document_type") != "research-article":
                summary["review_needs"].append("check_article_type")
            if row["state"] == "held":
                summary["review_needs"].append("resolve_screening_hold")
            summary["summary_zh"] = (
                f"专题为{topic}。文中识别到的术语包括"
                + "、".join(
                    k.split(":", 1)[1]
                    for k in list(observed)[2:]
                    if k.startswith(("method:", "reaction:", "observable:"))
                )[:145]
            )
            summary["summary_zh"] = summary["summary_zh"].removesuffix("文中识别到的术语包括")
        db.executemany(
            "INSERT INTO assertions VALUES(?,?,?,?,?,?,?)", ((fp, *link) for link in links)
        )
    cmp = comparison_key(row, m)
    if cmp is not None:
        db.execute("INSERT INTO comparisons VALUES(?,?,?,?,?)", (fp, *cmp))
    db.executemany(
        "INSERT INTO mentions VALUES(?,?,?,?)",
        ((fp, entity, part, name) for entity, (part, name) in observed.items()),
    )
    db.execute("INSERT INTO science VALUES(?,?,?)", (fp, topic, packed(summary)))


def sync(db: sqlite3.Connection) -> int:
    init(db)
    db.execute("ANALYZE records")
    count = 0
    for row in db.execute("""SELECT r.* FROM records r LEFT JOIN science s ON s.fp=r.fp
        WHERE s.fp IS NULL AND r.kind!='attachment' ORDER BY r.rid"""):
        analyze(db, row)
        count += 1
    return count


def bind_audit(db: sqlite3.Connection, root: Path) -> int:
    path = root / "integration" / "source-audit.jsonl"
    if not path.is_file():
        return 0
    seen = set()
    with path.open(encoding="utf8") as stream:
        for line in stream:
            audit = json.loads(line)
            record = db.execute(
                """SELECT fp,meta FROM records WHERE id=? AND revision=0""", (audit["id"],)
            ).fetchone()
            if not record or record["fp"] in seen:
                raise ValueError("unmapped source audit: " + audit["id"])
            meta = json.loads(record["meta"])
            if (meta.get("member_sha256") or meta["sha256"]) != audit["source_hash"]:
                raise ValueError("stale source audit for " + audit["id"])
            seen.add(record["fp"])
            db.execute(
                """UPDATE science SET detail=json_set(detail,'$.source_audit',json(?)) WHERE fp=?""",
                (packed(audit), record["fp"]),
            )
    return len(seen)


def _tokens(title: str) -> set[str]:
    words = re.findall(r"[\w]+", normalized(title).casefold())
    return set(words) - {
        "the",
        "of",
        "a",
        "on",
        "in",
        "by",
        "and",
        "for",
        "at",
        "to",
        "with",
        "using",
        "an",
        "as",
    }


def semantic_pairs(db: sqlite3.Connection, changed: str | None = None) -> int:
    """Surface candidates without collapsing independent observations or changing IDs."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='dense'").fetchone():
        return 0
    import numpy as np
    from threadpoolctl import threadpool_limits

    if changed is None:
        db.execute("DELETE FROM similar")
    else:
        kind = db.execute("SELECT kind FROM records WHERE fp=?", (changed,)).fetchone()[0]
        if kind not in ("paper", "method", "manual", "review", "case"):
            return 0
    groups = defaultdict(list)
    for row in db.execute(
        """SELECT r.fp,r.kind,r.title,r.source,r.asset,d.embedding FROM records r
          JOIN dense d USING(fp) WHERE r.kind IN ('paper','method','manual','review','case')
          AND r.state='available' AND (? IS NULL OR r.kind=?) ORDER BY r.fp""",
        (changed, kind if changed else None),
    ):
        fp, kind, title, source, asset, data = row
        if kind == "case" and source.endswith("NRR.json"):
            continue
        group = (
            kind,
            source
            if kind in ("method", "manual", "case") and not source.startswith(kind + ":")
            else "",
        )
        groups[group].append((fp, title, asset, data))
    count = 0
    with threadpool_limits(limits=2):
        for group, rows in groups.items():
            if len(rows) < 2:
                continue
            if changed and not any(r[0] == changed for r in rows):
                continue
            matrix = embedding_matrix(rows, 384)
            labels = [_tokens(r[1]) for r in rows]
            positions = (
                [i for i, r in enumerate(rows) if r[0] == changed]
                if changed
                else range(0, len(rows), 256)
            )
            for start in positions:
                cos = matrix[start : start + (1 if changed else 256)] @ matrix.T
                for a, scores in enumerate(cos, start):
                    for b in np.argsort(-scores)[:6]:
                        if a == b or scores[b] < 0.91:
                            continue
                        overlap = len(labels[a] & labels[b]) / max(1, len(labels[a] | labels[b]))
                        if overlap < 0.28 or not labels[a]:
                            continue
                        if group[0] in ("case", "manual") and overlap < 0.75:
                            continue
                        conclusion = (
                            "near_duplicate"
                            if scores[b] >= 0.97 and overlap >= 0.70
                            else "related_candidate"
                        )
                        if group[0] in ("case", "manual", "method"):
                            if rows[a][2] == rows[b][2]:
                                conclusion = "shared_source_check"
                            elif group[0] == "case":
                                conclusion = "similar_setup"
                            elif rows[a][1] == rows[b][1]:
                                conclusion = "version_or_section_check"
                        x, y = sorted([rows[a][0], rows[b][0]])
                        count += db.execute(
                            "INSERT OR IGNORE INTO similar VALUES(?,?,?,?,?)",
                            (x, y, float(scores[b]), overlap, conclusion),
                        ).rowcount
    return count


def comparison(a: dict, b: dict) -> dict:
    left, right = json.loads(a["conditions"]), json.loads(b["conditions"])
    delta = b["amount"] - a["amount"] if a["unit"] == b["unit"] else None
    changes = sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
    if a["family"] != b["family"]:
        verdict = "different_system_or_quantity"
    elif delta is None:
        verdict = "unit_mismatch"
    elif (
        "zero_point_energy" in changes
        and left.get("primary_doi")
        and left.get("primary_doi") == right.get("primary_doi")
        and left.get("primary_result")
        and left.get("primary_result") == right.get("primary_result")
        and {left.get("zero_point_energy"), right.get("zero_point_energy")}
        == {"included", "excluded"}
    ):
        verdict = "correction_convention_conflict"
    elif (
        "basis" in changes
        and left.get("structure_ids")
        and right.get("structure_ids")
        and left.get("basis")
        and right.get("basis")
    ):
        verdict = "different_reference_basis"
    elif changes:
        verdict = "different_conditions"
    elif any(v is None or v == "" or v == {} or v == [] for v in left.values()):
        verdict = "insufficient_context"
    elif "structure_ids" in left:
        verdict = (
            "numeric_conflict_candidate"
            if abs(delta) > 1e-5
            else "same_references_recheck_duplication"
        )
    else:
        tolerance = left.get("absolute_tolerance")
        if not _finite_number(tolerance) or tolerance < 0:
            verdict = "tolerance_unspecified"
        else:
            verdict = (
                "numeric_conflict_candidate"
                if abs(delta) > tolerance
                else "within_reported_tolerance"
            )
    comparable = verdict in (
        "numeric_conflict_candidate",
        "same_references_recheck_duplication",
        "within_reported_tolerance",
    )
    return {
        "verdict": verdict,
        "different_fields": changes,
        "unit": a["unit"] if delta is not None else None,
        "left": a["amount"],
        "right": b["amount"],
        "right_minus_left": delta if comparable else None,
        **(
            {
                "left_basis": left["basis"],
                "right_basis": right["basis"],
                "opposite_signs": a["amount"] * b["amount"] < 0,
            }
            if verdict == "different_reference_basis"
            else {}
        ),
        "review_required": True,
    }


def compare_ids(db: sqlite3.Connection, first: str, second: str) -> dict:
    keys = []
    for uid in (first, second):
        record = db.execute(
            "SELECT c.* FROM current JOIN comparisons c USING(fp) WHERE id=?", (uid,)
        ).fetchone()
        if not record:
            matched = db.execute(
                """SELECT s.verdict,s.cosine,s.overlap FROM similar s
                CROSS JOIN current a ON a.fp=s.fp CROSS JOIN current b ON b.fp=s.target
                WHERE (a.id=? AND b.id=?) OR (a.id=? AND b.id=?)""",
                (first, second, second, first),
            ).fetchone()
            return {
                "verdict": "no_matched_quantitative_contract",
                "similarity": dict(matched) if matched else None,
                "review_required": True,
            }
        keys.append(record)
    return comparison(*keys)


def _recheck_quantities(db: sqlite3.Connection, fp: str, data: dict) -> None:
    """Older snapshots may have indexed an exponent or uncertainty as the value."""
    items = data.get("quantities", [])
    affected = {q["part"] for q in items if RECHECK.search(q["context"])}
    if not affected:
        return
    rid = db.execute("SELECT rid FROM records WHERE fp=?", (fp,)).fetchone()[0]
    checked = []
    seen = set()
    for item in items:
        part = item["part"]
        if part not in affected:
            checked.append(item)
        elif part not in seen:
            _, body = first_passage(db, rid, part)
            checked.extend(measurements(" ".join(body.split()), part))
            seen.add(part)
    data["quantities"] = checked[:24]
    data["rechecked_quantity_parts"] = sorted(seen)


def detail(db: sqlite3.Connection, fp: str) -> dict:
    if not ready(db):
        return {}
    row = db.execute("SELECT detail FROM science WHERE fp=?", (fp,)).fetchone()
    if not row:
        return {}
    data = json.loads(row[0])
    _recheck_quantities(db, fp, data)
    section_context(db, fp, data)
    data["entities"] = [
        dict(r)
        for r in db.execute(
            "SELECT entity,part,surface FROM mentions WHERE fp=? ORDER BY entity", (fp,)
        )
    ]
    data["assertion_candidates"] = [
        dict(r)
        for r in db.execute(
            "SELECT part,subject,predicate,object,qualifier,context FROM assertions WHERE fp=? ORDER BY part",
            (fp,),
        )
    ]
    return data


def stats(db: sqlite3.Connection) -> dict:
    if not ready(db):
        return {}
    return {
        "version": VERSION,
        "records": db.execute("SELECT count(*) FROM science JOIN current USING(fp)").fetchone()[0],
        "topics": db.execute(
            "SELECT count(distinct topic) FROM science JOIN current USING(fp)"
        ).fetchone()[0],
        "entities": db.execute(
            "SELECT count(distinct entity) FROM mentions JOIN current USING(fp)"
        ).fetchone()[0],
        "assertion_candidates": db.execute(
            "SELECT count(*) FROM assertions JOIN current USING(fp)"
        ).fetchone()[0],
        "similar_pairs": db.execute(
            "SELECT count(*) FROM similar s CROSS JOIN records a INDEXED BY record_fp ON a.fp=s.fp CROSS JOIN records b INDEXED BY record_fp ON b.fp=s.target WHERE a.active=1 AND b.active=1"
        ).fetchone()[0],
    }


def explore(
    db: sqlite3.Connection, action: str, query: str, where: str, args: list, limit: int, offset: int
) -> list[dict]:
    if not ready(db):
        raise ValueError("scientific annotations have not been built")
    fields = (
        "r.id,r.title,r.kind,r.subject,r.fp AS fingerprint,r.grade AS level,r.visibility AS state"
    )
    if action == "explore":
        if not query:
            sql = f"""SELECT entity,count(*) AS records FROM mentions m JOIN current r USING(fp)
                  WHERE {where} GROUP BY entity ORDER BY records DESC,entity LIMIT ? OFFSET ?"""
            return [dict(r) for r in db.execute(sql, (*args, limit, offset))]
        literal = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        sql = f"""SELECT {fields},m.entity,m.surface,m.part FROM mentions m JOIN current r USING(fp)
            WHERE {where} AND (m.entity=? OR m.entity LIKE ? ESCAPE '\\' OR m.surface=?)
            ORDER BY r.grade DESC,r.id,m.entity LIMIT ? OFFSET ?"""
        return [
            dict(r) for r in db.execute(sql, (*args, query, "%:" + literal, query, limit, offset))
        ]
    if action == "assertions":
        sql = f"""SELECT {fields},a.part,a.qualifier,a.context FROM assertions a JOIN current r USING(fp)
           WHERE {where} AND (r.id=? OR instr(lower(a.context),lower(?))>0)
           ORDER BY r.id,a.part,a.rowid LIMIT ? OFFSET ?"""
        return [dict(r) for r in db.execute(sql, (*args, query, query, limit, offset))]
    from .library_pairs import candidates, describe

    hits = []
    for edge, left, right in candidates(db, action, query, where, args, limit, offset):
        hit = describe(db, action, edge, left, right)
        if action == "conflicts":
            a, b = (
                db.execute("SELECT * FROM comparisons WHERE fp=?", (row["fp"],)).fetchone()
                for row in (left, right)
            )
            hit.update(comparison(a, b))
            hit["left_conditions"] = json.loads(a["conditions"])
            hit["right_conditions"] = json.loads(b["conditions"])
        hits.append(hit)
    return hits


def context_alerts(db, uid):
    """Find incompatible reported conventions in live, version-bound assessments."""
    if not ready(db):
        return []
    candidates = db.execute(
        """SELECT a.id,a.fp,c.* FROM current a JOIN comparisons c USING(fp)
       WHERE a.visibility='available' AND (a.id=? OR a.rid IN
          (SELECT rid FROM links WHERE target=? AND relation='reviews')
        OR a.id IN (SELECT l.target FROM links l JOIN current t ON l.rid=t.rid WHERE t.id=? AND t.kind='review' AND l.relation IN ('reviews','depends_on'))) ORDER BY a.id""",
        (uid, uid, uid),
    )
    alerts = []
    pairs = set()
    for a in candidates:
        for b in db.execute(
            """SELECT r.id,r.fp,c.* FROM comparisons c JOIN current r USING(fp)
            WHERE c.family=? AND c.fp!=? AND r.visibility='available' ORDER BY r.id""",
            (a["family"], a["fp"]),
        ):
            verdict = comparison(a, b)
            pair = tuple(sorted([a["id"], b["id"]]))
            if pair in pairs:
                continue
            pairs.add(pair)
            if verdict["verdict"] in {
                "different_reference_basis",
                "correction_convention_conflict",
                "numeric_conflict_candidate",
                "unit_mismatch",
            }:
                alerts.append(
                    {
                        "records": sorted([f"{r['id']}@{r['fp']}" for r in [a, b]]),
                        "verdict": verdict["verdict"],
                        "different_fields": verdict["different_fields"],
                        **(
                            {
                                "basis_by_record": {
                                    a["id"]: verdict["left_basis"],
                                    b["id"]: verdict["right_basis"],
                                },
                                "opposite_signs": verdict["opposite_signs"],
                                "right_minus_left": None,
                            }
                            if verdict["verdict"] == "different_reference_basis"
                            else {}
                        ),
                        "review_required": True,
                    }
                )
    return alerts


def section_context(db, fp, data):
    from . import library_documents

    if data.get("record_type") != "paper" or not library_documents.ready(db):
        return
    row = db.execute("SELECT sections FROM documents WHERE fp=?", (fp,)).fetchone()
    if not row:
        return
    sections = json.loads(row[0])
    for part in sorted(sections, key=int):
        heading = " / ".join(sections[part])
        for label, pattern in (
            (
                "methods",
                r"\b(?:materials and methods|methods?|methodology|computational (?:details|settings|approach)|experimental (?:procedures?|section|details)|DFT calculations?|simulation details)\b",
            ),
            ("conclusion", r"\b(?:conclusions?|summary and outlook|concluding remarks)\b"),
            ("results", r"\b(?:results|discussion)\b"),
        ):
            if label not in data["section_parts"] and re.search(pattern, heading, re.I):
                data["section_parts"][label] = int(part)
                data.setdefault("section_path_hints", {})[label] = sections[part]
                need = "locate_" + label
                if need in data["review_needs"]:
                    data["review_needs"].remove(need)
