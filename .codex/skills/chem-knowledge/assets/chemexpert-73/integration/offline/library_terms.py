"""Bounded bilingual lookup hints. No changes to indexed sources or scientific entities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from .library_store import normalized, tokenize

# Each group is for retrieval only. Keep codes case-sensitive, including formulae.
# Do not add lossy aliases like "constant potential" for "grand canonical", or
# infer a particular model version from a family name.
_GROUPS = (
    ("THF", "四氢呋喃", "tetrahydrofuran"),
    ("DMSO-d6", "二甲基亚砜-d6", "六氘代二甲基亚砜", "dimethyl sulfoxide-d6"),
    ("THF-d8", "四氢呋喃-d8", "八氘代四氢呋喃", "tetrahydrofuran-d8"),
    ("2-MeTHF", "2-甲基四氢呋喃", "2-methyltetrahydrofuran"),
    ("DMSO", "二甲基亚砜", "dimethyl sulfoxide", "dimethyl sulphoxide"),
    ("CH3CN", "乙腈", "acetonitrile", "MeCN"),
    ("MeOH", "甲醇", "methanol", "CH3OH"),
    ("EtOH", "乙醇", "ethanol", "C2H5OH"),
    ("KHCO3", "碳酸氢钾", "potassium bicarbonate"),
    ("NaHCO3", "碳酸氢钠", "sodium bicarbonate"),
    ("KOH", "氢氧化钾", "potassium hydroxide"),
    ("NaOH", "氢氧化钠", "sodium hydroxide"),
    ("LiPF6", "六氟磷酸锂", "lithium hexafluorophosphate"),
    ("RHE", "可逆氢电极", "reversible hydrogen electrode"),
    ("SHE", "标准氢电极", "standard hydrogen electrode"),
    ("CHE", "计算氢电极", "computational hydrogen electrode"),
    ("MKM", "微观动力学", "microkinetics", "microkinetic"),
    ("ECSA", "电化学活性表面积", "电化学活性面积", "electrochemically active surface area"),
    ("TOF", "周转频率", "turnover frequency"),
    ("FE", "法拉第效率", "faradaic efficiency"),
    ("NMR", "核磁共振", "nuclear magnetic resonance"),
    ("化学位移", "chemical shift"),
    ("SCF", "自洽场", "self-consistent field", "self consistent field"),
    ("DFT", "密度泛函理论", "density functional theory"),
    ("NEB", "微动弹性带", "nudged elastic band"),
    ("XPS", "X射线光电子能谱", "X-ray photoelectron spectroscopy"),
    ("EIS", "电化学阻抗谱", "electrochemical impedance spectroscopy"),
    ("MSD", "均方位移", "mean squared displacement", "mean square displacement"),
    ("RDF", "径向分布函数", "radial distribution function"),
)
# A stand-alone symbol is easy to confuse with an English word or abbreviation
# when FTS5 folds case. Do not import its case-insensitive neighbours.
_SYMBOLS = {"CO", "Co", "NO", "No", "Fe", "FE", "In", "IN", "AS", "As", "Si", "SI", "Pd", "Cu"}
_METALS = {
    "钯": "Pd",
    "铜": "Cu",
    "镍": "Ni",
    "钴": "Co",
    "铁": "Fe",
    "铂": "Pt",
    "银": "Ag",
    "铑": "Rh",
}
_IDENTIFIER = re.compile(r"10\.\d{4,9}/|https?://|[a-z]+:\S+|pmc\d+|[a-f\d]{32}|->|=>|→", re.I)
_CODE = re.compile(r"[A-Z][A-Za-z0-9]+")
_CODES = {v for group in _GROUPS for v in group if _CODE.fullmatch(v)}


@lru_cache(maxsize=160)
def _pattern(text: str) -> re.Pattern:
    word = re.escape(text)
    if text.isascii():
        if text not in _CODES | _SYMBOLS and text.islower():
            word = f"(?i:{word})"
        # Reject e.g. MeTHF, 2-methyltetrahydrofuran, THF-d8 and CO2.
        return re.compile(
            r"(?<![a-zA-Z0-9_])(?<![a-zA-Z0-9][-\u2010\u2011\u2013\u2212])"
            + word
            + r"(?![a-zA-Z0-9_]|[-\u2010\u2011\u2013\u2212][a-zA-Z0-9])"
        )
    if text in {"四氢呋喃", "甲醇", "乙醇", "乙腈", "二甲基亚砜"}:
        word = (
            r"(?<![基氟氯溴碘苯巯羟氨硫代])"
            + word
            + r"(?![胺酸钠钾锂]|[-\u2010\u2011\u2013\u2212]d\d)"
        )
    if text == "密度泛函理论":
        word = "(?<!含时)" + word
    return re.compile(word)


@dataclass(frozen=True)
class Term:
    query: str
    options: tuple[str, ...]

    def clause(self) -> str:
        words = dict.fromkeys(w for v in self.options for w in (v, tokenize(v).strip()))
        return "(" + " OR ".join(f'"{w}"' for w in words) + ")"

    def verify(self, title: str, tags: str, body: str) -> dict | None:
        for field, text in (("title", title), ("tags", tags), ("body", body)):
            for option in self.options:
                for m in _pattern(option).finditer(text):
                    # Flattened equations can render the initial-state energy
                    # as EIS. It does not identify an impedance measurement.
                    if option == "EIS" and re.search(
                        r"E_?(?:TS|FS)\s*[-\u2212+]\s*$", text[max(0, m.start() - 32) : m.start()]
                    ):
                        continue
                    return {"query": self.query, "matched": m[0], "field": field}
        return None


def lookup(query: str) -> tuple[list[Term], str]:
    """Separate whole names from literal constraints, longest phrase first."""
    query = normalized(query)
    if _IDENTIFIER.search(query):
        return [], query
    terms = []
    remaining = query
    for name, group in _NAMES:
        if match := _pattern(name).search(remaining):
            if not any(t.options == group for t in terms):
                terms.append(Term(match[0], group))
            remaining = _pattern(name).sub(" ", remaining)
    return terms, remaining.strip()


_NAMES = sorted(
    ((name, group) for group in _GROUPS for name in group), key=lambda pair: -len(pair[0])
)


def guards(query: str) -> list[Term]:
    """Honor case and token boundaries on concise keyword searches."""
    parts = normalized(query).split()
    if _IDENTIFIER.search(query) or not all(p.isascii() or len(p) <= 10 for p in parts):
        return []
    guarded = _SYMBOLS | _CODES | {"四氢呋喃", "二甲基亚砜", "甲醇", "乙醇", "乙腈", "密度泛函理论"}
    return [Term(p, (p,)) for p in parts if p in guarded]


def code_variant(query: str) -> bool:
    """Unknown suffixes are not alternatives for the indexed short name."""
    text = normalized(query)
    return bool(re.fullmatch(r"甲基四氢呋喃|MeTHF|methyltetrahydrofuran", text)) or any(
        re.fullmatch(re.escape(code) + r"(?:\d+|[-\u2010\u2011\u2013\u2212]d\d+)", text)
        for code in _CODES
    )


def question_terms(query: str, names: list[Term]) -> list[Term]:
    if not names:
        return []
    # A metal in a catalytic context can corroborate another term. Never infer
    # a metal from a character inside an arbitrary compound or seed on it alone.
    metals = [
        Term(m, (v,))
        for m, v in _METALS.items()
        if re.search(m + r"(?:催化|表面|电极|晶面)", query)
    ]
    return names + metals


# API spellings are case-sensitive. An identifier embedded in a question must
# not degrade into a search for a similar method, e.g. read -> iread.
_API_PATH = re.compile(
    r"(?<![a-zA-Z0-9_.])(?:ase|mdtraj|pymatgen|sklearn|xgboost|lightgbm|shap|psi4|optking|qcdb)"
    r"(?:\.[a-zA-Z_][a-zA-Z0-9_]*)+(?![a-zA-Z0-9_]|\.[a-zA-Z0-9])"
)
_INPUT_PATH = re.compile(
    r"(?<![a-zA-Z0-9_.])(?:[A-Z][A-Z0-9_]*\.)+[A-Z][A-Z0-9_]*(?![a-zA-Z0-9_]|\.[a-zA-Z0-9])"
)
_COMMAND = re.compile(
    r"(?<![a-zA-Z0-9_])(?:fix|compute|dump|pair_style|bond_style|angle_style|dihedral_style|improper_style)\s+[a-z0-9_]+(?:[/-][a-z0-9_]+)*(?![a-zA-Z0-9_/-])"
)
_KEYWORD = re.compile(r"(?<![a-zA-Z0-9_.])[A-Z][A-Z0-9_]{2,}(?![a-zA-Z0-9_]|\.[a-zA-Z0-9])")


def method_request(query, kind):
    """Resolve qualified symbols, not unqualified English verbs or arbitrary capitals."""
    if kind not in {"all", "method"} or _IDENTIFIER.search(query):
        return None
    text = normalized(query)
    paths = list(dict.fromkeys(_API_PATH.findall(text)))
    if paths:
        return "qualified_api", "", paths
    if re.search(r"(?<![a-zA-Z0-9_])LAMMPS(?![a-zA-Z0-9_])", text, re.I):
        cmds = list(dict.fromkeys(" ".join(s.split()) for s in _COMMAND.findall(text)))
        if cmds:
            return "command", "LAMMPS", cmds
    # In an unrestricted search a VASP tag may be contextual, e.g. a convergence question.
    if kind != "method":
        return None
    engines = re.findall(r"(?<![a-zA-Z0-9_])(VASP|CP2K)(?![a-zA-Z0-9_])", text, re.I)
    if len(set(x.upper() for x in engines)) != 1:
        return None
    engine = engines[0].upper()
    if engine == "CP2K" and (params := _INPUT_PATH.findall(text)):
        return (
            "input_path",
            engine,
            list(dict.fromkeys(x.removeprefix("CP2K_INPUT.") for x in params)),
        )
    words = list(
        dict.fromkeys(
            x
            for x in _KEYWORD.findall(text)
            if x
            not in {
                "INCAR",
                "POSCAR",
                "OUTCAR",
                "KPOINTS",
                "VASP",
                "CP2K",
                "DFT",
                "SCF",
                "NEB",
                "DOS",
                "POTCAR",
                "XML",
                "CIF",
            }
        )
    )
    if words:
        return "keyword", engine, words
    return None


def method_matches(db, request, where, args, limit, offset):
    """Keep ambiguous leaves distinct and alternate results for multi-keyword questions."""
    mode, engine, names = request
    if len(names) > 12:
        raise ValueError("expected at most 12 method references")
    if mode == "keyword" and engine == "CP2K":
        match = " OR ".join("substr(r.title,-length(?)-1)='.'||?" for _ in names)
        values = [param for name in names for param in (name, name)]
    else:
        match = "r.title IN (" + ",".join("?" for _ in names) + ")"
        values = list(names)
    if engine:
        where += " AND r.source=?"
        args = [*args, engine]
    found = {v: [] for v in names}
    for row in db.execute(
        f"""SELECT r.* FROM current r WHERE r.kind='method' AND {where}
                          AND ({match}) ORDER BY r.grade DESC,r.title,r.id""",
        (*args, *values),
    ):
        key = row["title"]
        if mode == "keyword" and engine == "CP2K":
            key = key.rsplit(".", 1)[-1]
        found[key].append(row)
    sizes = {key: len(rows) for key, rows in found.items()}
    ordered = [
        (rows[i], key)
        for i in range(max(sizes.values()))
        for key, rows in found.items()
        if i < len(rows)
    ]
    return ordered[offset : offset + limit], dict(
        mode="method_reference",
        matching_records=len(ordered),
        method_filter=dict(
            type=mode,
            source=engine,
            requested=names,
            counts=sizes,
            ambiguous=[k for k, n in sizes.items() if n > 1],
            missing=[k for k, n in sizes.items() if n == 0],
        ),
        next_offset=offset + limit if offset + limit < len(ordered) else None,
        requires_identity_check=True,
    )


_SOURCE_STOP = frozenset(
    [
        "about",
        "after",
        "again",
        "also",
        "analysis",
        "before",
        "between",
        "both",
        "could",
        "data",
        "different",
        "distinguish",
        "does",
        "each",
        "effects",
        "evaluate",
        "first",
        "from",
        "have",
        "into",
        "more",
        "only",
        "other",
        "over",
        "paper",
        "results",
        "should",
        "some",
        "study",
        "than",
        "that",
        "their",
        "then",
        "these",
        "they",
        "this",
        "those",
        "using",
        "used",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "without",
        "would",
    ]
)
_SOURCE_WORD = re.compile(r"(?<![a-zA-Z0-9_])[a-zA-Z]{4,}(?![a-zA-Z0-9_])")


def source_words(text):
    return {m[0].casefold() for m in _SOURCE_WORD.finditer(text)} - _SOURCE_STOP


def source_matches(db, query, where, args, cap):
    """Recall notes from one verified primary passage, including across languages."""
    from .library_store import digest

    if _IDENTIFIER.search(query) or _API_PATH.search(query):
        return {}
    # Keep formulas and case-sensitive symbols in a cross-language lookup.
    codes = set(re.findall(r"(?<![A-Za-z0-9_])[A-Z][A-Za-z0-9_]*(?![a-zA-Z0-9_])", query))
    required = [v for v in codes if v in _SYMBOLS or v in _CODES or any(c.isdigit() for c in v)]
    terms = source_words(query)
    if len(terms) < 3:
        return {}
    # Walk only the pinned locations. Never search all text of the linked paper,
    # its bibliography or an unbound/changed revision to bolster a review note.
    rows = db.execute(
        f"""SELECT r.rid,t.id,t.fp,t.title,s.part,p.locator,p.body,
            json_extract(j.value,'$.text_sha256'),json_extract(j.value,'$.locator')
        FROM current r JOIN links l ON l.rid=r.rid AND l.relation='reviews'
        JOIN current t ON t.id=l.target AND t.fp=json_extract(r.meta,'$.source_fp')
        CROSS JOIN json_each(r.meta,'$.anchors') j
        CROSS JOIN spans s ON s.rid=t.rid AND s.part=json_extract(j.value,'$.part')
        CROSS JOIN passages p ON p.rowid=s.seq
        WHERE r.kind='review' AND r.visibility='available' AND t.visibility='available'
          AND t.kind!='review' AND {where}
          AND (SELECT count(*) FROM links a WHERE a.rid=r.rid AND a.relation='reviews')=1
        ORDER BY r.rid,s.part""",
        args,
    )
    best = {}
    for rid, uid, fp, title, part, locator, body, pin, expected in rows:
        if locator != expected or not pin or digest(body) != pin:
            continue
        title_terms = terms & source_words(title)
        # Use a local window to prevent independent sections seeding a false match.
        hits = [
            (m.start(), m[0].lower()) for m in _SOURCE_WORD.finditer(body) if m[0].lower() in terms
        ]
        for i, (start, _) in enumerate(hits):
            overlap = set()
            for j in range(i, len(hits)):
                pos, word = hits[j]
                if pos > start + 400:
                    break
                overlap.add(word)
            if len(overlap) < 2 or (len(overlap) < 3 and not overlap & title_terms):
                continue
            coverage = len(overlap) / len(terms)
            if coverage < 1 / 3:
                continue
            score = coverage + 0.25 * len(overlap & title_terms) / len(terms)
            if rid in best and best[rid][0] >= score:
                continue
            excerpt = body[max(0, start - 56) : start + 456]
            if any(not _pattern(v).search(excerpt) for v in required):
                continue
            proof = dict(
                id=uid,
                fingerprint=fp,
                part=part,
                locator=locator,
                text_sha256=pin,
                terms=sorted(overlap),
                role="primary",
                requires_interpretation=True,
            )
            best[rid] = (score, proof, excerpt)
    return {rid: best[rid] for rid in sorted(best, key=lambda r: (-best[r][0], r))[:cap]}


_PAIR = re.compile(
    r"正(?:向)?[、/与和及\s]*(?:反|逆)(?:向)?(?:反应|跃迁)?(?:的)?(?:速率|概率流)"
    r"|\bforward(?:\s+rate(?:\s+constants?)?s?)?\W+(?:(?:and|vs)\W+)?(?:reverse|backward)\s+rates?\b",
    re.I,
)
_CONTROL = re.compile(
    r"速率控制度|控制度扰动|固定平衡常数|保持平衡常数|扰动|灵敏度|\b(?:degree of rate control|DRC|perturb\w*|sensitivity)\b",
    re.I,
)
_BALANCE = re.compile(
    r"详细平衡|细致平衡|微观可逆性|\b(?:detailed balance|microscopic reversibility)\b", re.I
)


def kinetic_focus(question: str) -> str | None:
    """Disambiguate rate-consistency checks from sensitivity experiments."""
    if _IDENTIFIER.search(question):
        return None
    explicit = _BALANCE.search(question)
    control = _CONTROL.search(question)
    if control:
        if not explicit and re.search(
            r"速率控制度|控制度扰动|\b(?:degree of rate control|DRC)\b", question, re.I
        ):
            return "rate_control"
        return None
    stationary = re.search(
        r"稳态|定态|(?:覆盖度|占据率).{0,8}(?:不再变|保持不变|不变|恒定|进入平台|不随时间变化)"
        r"|\b(?:stationary|steady[ -]state|(?:constant|unchanged|fixed|time[ -]independent) "
        r"(?:(?:surface|adsorbate) )?(?:coverages?|occupanc(?:y|ies))"
        r"|time[ -]independent adsorbate populations?"
        r"|coverages? (?:do(?:es)? not change|(?:stay|remain)s? (?:constant|unchanged)))\b",
        question,
        re.I,
    )
    equilibrium = re.search(
        r"(?<!位点)(?<!电荷)(?<!物料)(?<!质量)平衡(?!常数)|\bequilibrium(?! constants?)\b"
        r"|正(?:向)?[、和与]?[反逆](?:向)?(?:速率(?!常数)|通量)(?:是否)?(?:相等|相同|平衡)"
        r"|\bforward and (?:backward|reverse) (?:rates|fluxes) (?:balance|(?:are )?equal)\b",
        question,
        re.I,
    )
    compare = re.search(
        r"等价|区分|区别|是否|足以|意味|等同|能否|说明|代表|断言|吗"
        r"|\b(?:impl(?:y|ies)|proves?|guarantees?|sufficient|establish(?:es)?|equivalent|difference|versus)\b",
        question,
        re.I,
    )
    if not explicit and re.search(
        r"(?:位点|电荷|质量|物料)(?:守恒|平衡)|平衡常数|\b(?:site|mass|charge|material) balance\b"
        r"|\bequilibrium constants?\b|非稳态|非定态|\bnon[ -]?(?:stationary|steady[ -]state)\b",
        question,
        re.I,
    ):
        return None
    if explicit or (stationary and equilibrium and compare):
        return "detailed_balance"
    if _PAIR.search(question) and re.search(
        r"约束|一致性|热力学|平衡条件|\b(?:constraints?|consistency|thermodynamic\w*)\b",
        question,
        re.I,
    ):
        return "detailed_balance"
    return None


def kinetic_heading(focus, title):
    """Keep the scientific heading independent from database identifiers."""
    if focus == "detailed_balance":
        return bool(_BALANCE.search(title))
    return focus == "rate_control" and bool(
        re.search(r"速率控制度|\bdegree of rate control\b", title, re.I)
    )


_SOURCE_REQUEST = re.compile(
    r"原文|文献|论文|出处|更正|勘误|表格|参考资料|案例|哪篇|数据集|补充材料|算例|手册"
    r"|\b(?:articles?|papers?|sources?|references?|tables?|corrections?|cases?|datasets?|manuals?)\b",
    re.I,
)
_IONIC = re.compile(
    r"(?:离子|结构|几何)(?:步|优化|弛豫|收敛)"
    r"|\b(?:ionic|structure|structural|geometry) (?:relaxation|optimi[sz]ation|convergence|steps?)\b",
    re.I,
)
_ELECTRONIC = re.compile(
    r"电子(?:步|自洽|收敛)|\b(?:SCF|electronic (?:self[ -]consistency|convergence|steps?))\b", re.I
)
# Require a method or system as well as the observable. The same cue groups
# can match a question in English and a heading in Chinese (and vice versa).
_SUBJECT_CUES = {
    "slab_vacuum": (r"真空|\bvacuum\b", r"吸附|表面模型|\b(?:slabs?|adsor\w+)\b"),
    "preprocessing_leakage": (
        r"(?:数据|信息)泄漏|\b(?:data|information) leakage\b",
        r"归一化|标准化|预处理|\b(?:normali[sz]\w+|standardi[sz]\w+|preprocessing)\b",
    ),
    "diffusion_fit": (
        r"(?<![a-z])GROMACS(?![a-z])",
        r"扩散系数|\bdiffusion coefficient\b",
        r"拟合|均方位移|\b(?:fit\w*|slope|MSD|mean squared? displacement)\b",
    ),
    "hybrid_band_relaxation": (
        r"硅|(?<![a-z0-9])(?:Si|silicon)(?![a-z0-9])",
        r"(?<![a-z])HSE(?:06)?(?![a-z])",
        r"能带|静态|\b(?:bands?|static)\b",
        r"弛豫|离子步|结构优化|\brelax\w*\b",
    ),
}


def _matches_subject(topic: str, text: str) -> bool:
    return all(re.search(pattern, text, re.I) for pattern in _SUBJECT_CUES[topic])


_HEADINGS = {
    "ionic_relaxation": _IONIC,
    "electronic_scf": _ELECTRONIC,
    "coverage_kinetics": re.compile(r"覆盖度.*(?:动力学|Tafel)|coverage.*(?:kinetics|Tafel)", re.I),
    "faradaic_charge": re.compile(r"法拉第效率.*电荷|faradaic efficiency.*charge", re.I),
}


def review_focus(question: str) -> str | None:
    """Recognise a concept question only with corroborating cues. Keep source requests literal."""
    if (
        _IDENTIFIER.search(question)
        or _API_PATH.search(question)
        or _SOURCE_REQUEST.search(question)
    ):
        return None
    topics = [topic for topic in _SUBJECT_CUES if _matches_subject(topic, question)]
    if topics:
        if re.search(
            r"NEB|ORCA|Gaussian|Q-Chem|CP2K|EDIFF|NELM|NSW|IBRION|KPOINTS", question, re.I
        ):
            return None
        return topics[0] if len(topics) == 1 else None
    if re.search(r"(?<![a-z0-9_])(?:VASP|OUTCAR)(?![a-z0-9_])", question, re.I):
        if re.search(
            r"NEB|HSE|ORCA|Gaussian|Q-Chem|CP2K|EDIFF|NELM|NSW|IBRION|KPOINTS", question, re.I
        ):
            return None
        if not re.search(
            r"停止|结束|收敛|判据|判定|检查|\b(?:stop\w*|converg\w*|check\w*|criteria|thresholds?)\b",
            question,
            re.I,
        ):
            return None
        # In a comparison, the second clause is commonly the inference being tested.
        targets = [
            (m.start(), key)
            for key, pattern in (("ionic_relaxation", _IONIC), ("electronic_scf", _ELECTRONIC))
            for m in pattern.finditer(question)
        ]
        if len({key for _, key in targets}) > 1:
            start, end = min(targets)[0], max(targets)[0]
            relation = question[start:end]
            if re.search(
                r"取决于|能否由|\b(?:follow from|depend on|inferred from)\b", relation, re.I
            ):
                return min(targets)[1]
            if re.search(
                r"区分|区别|差异|分别|\b(?:difference|vs|versus|compare|distinguish)\b",
                question,
                re.I,
            ):
                return None
        return max(targets)[1] if targets else None
    if (
        re.search(r"法拉第效率|\bfaradaic efficienc(?:y|ies)\b", question, re.I)
        and re.search(r"电荷|总和|百分之百|\b(?:charge|sum|100\s*%)", question, re.I)
        and not re.search(r"NHPI|GC[- ]?MS|TOF", question, re.I)
    ):
        return "faradaic_charge"
    if (
        re.search(r"覆盖度|\bcoverages?\b", question, re.I)
        and re.search(r"Tafel|表观动力学|apparent kinetics", question, re.I)
        and not _CONTROL.search(question)
    ):
        return "coverage_kinetics"
    return kinetic_focus(question)


def review_heading(focus: str, title: str) -> bool:
    if focus in {"ionic_relaxation", "electronic_scf"} and "vasp" not in title.casefold():
        return False
    if focus in _SUBJECT_CUES:
        return _matches_subject(focus, title)
    if focus in _HEADINGS:
        return bool(_HEADINGS[focus].search(title))
    return kinetic_heading(focus, title)
