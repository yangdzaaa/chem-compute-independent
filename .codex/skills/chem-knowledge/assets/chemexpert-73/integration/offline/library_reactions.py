"""Strict local matching of source reaction equations and explicit surface constraints."""

# ruff: noqa: RUF001
# Preserve chemical notation in the lookup vocabulary.
from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache

from .library_store import normalized

# This grammar describes the database's notation. It does not balance, reverse,
# rescale or expand any stored chemical reaction when estimating energies.
_ARROW = re.compile(r"->|=>|→|⟶|⟹|<-|←|⟵")
_FORMULA = r"(?:[A-Z][a-z]?[0-9]*)+"
_TERM = re.compile(
    rf"(?P<number>[0-9]+/[0-9]+|[0-9]+(?:\.[0-9]+)?|\.[0-9]+)?"
    rf"(?P<species>(?:{_FORMULA}\*)+|{_FORMULA}\((?:g|aq|l|s|ads)\)|\*{_FORMULA}|\*|{_FORMULA})"
)
_FACET = re.compile(
    rf"(?<![a-zA-Z0-9])(?P<surface>{_FORMULA})\s*\(\s*(?P<facet>"
    r"(?:-?[0-9]\s*){3,4}(?:-[0-9a-zA-Z]+)?|step|Bulk|active_site)\)"
)
_MOLECULE = re.compile(
    rf"(?<![a-zA-Z_])(?P<value>(?:{_FORMULA}\*)+|\*?{_FORMULA}(?:\((?:g|l|s|aq|ads)\))?)(?![a-zA-Z0-9_])"
)
_ELEMENTS = frozenset(
    [
        "H",
        "He",
        "Li",
        "Be",
        "B",
        "C",
        "N",
        "O",
        "F",
        "Ne",
        "Na",
        "Mg",
        "Al",
        "Si",
        "P",
        "S",
        "Cl",
        "Ar",
        "K",
        "Ca",
        "Sc",
        "Ti",
        "V",
        "Cr",
        "Mn",
        "Fe",
        "Co",
        "Ni",
        "Cu",
        "Zn",
        "Ga",
        "Ge",
        "As",
        "Se",
        "Br",
        "Kr",
        "Rb",
        "Sr",
        "Y",
        "Zr",
        "Nb",
        "Mo",
        "Tc",
        "Ru",
        "Rh",
        "Pd",
        "Ag",
        "Cd",
        "In",
        "Sn",
        "Sb",
        "Te",
        "I",
        "Xe",
        "Cs",
        "Ba",
        "La",
        "Ce",
        "Pr",
        "Nd",
        "Pm",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "Yb",
        "Lu",
        "Hf",
        "Ta",
        "W",
        "Re",
        "Os",
        "Ir",
        "Pt",
        "Au",
        "Hg",
        "Tl",
        "Pb",
        "Bi",
        "Po",
        "At",
        "Rn",
        "Fr",
        "Ra",
        "Ac",
        "Th",
        "Pa",
        "U",
        "Np",
        "Pu",
        "Am",
        "Cm",
        "Bk",
        "Cf",
        "Es",
        "Fm",
        "Md",
        "No",
        "Lr",
        "Rf",
        "Db",
        "Sg",
        "Bh",
        "Hs",
        "Mt",
        "Ds",
        "Rg",
        "Cn",
        "Nh",
        "Fl",
        "Mc",
        "Lv",
        "Ts",
        "Og",
    ]
)
_METALS_CN = dict(
    zip(
        "铜镍铂钯金银钴铁铑铱钌锌铝钛钨钼锰铬",
        [
            "Cu",
            "Ni",
            "Pt",
            "Pd",
            "Au",
            "Ag",
            "Co",
            "Fe",
            "Rh",
            "Ir",
            "Ru",
            "Zn",
            "Al",
            "Ti",
            "W",
            "Mo",
            "Mn",
            "Cr",
        ],
        strict=True,
    )
)
_NAMES = {
    "二氧化碳": "CO2",
    "一氧化碳": "CO",
    "一氧化氮": "NO",
    "二氧化氮": "NO2",
    "氨气": "NH3",
    "氢气": "H2",
    "氮气": "N2",
    "氧气": "O2",
    "氙气": "Xe",
    "甲烷": "CH4",
    "甲醇": "CH3OH",
    "水分子": "H2O",
}
_TOPICS = {
    "NO3RR": r"nitrate\s+reduction|NO3RR",
    "CO2RR": r"(?:CO2|carbon dioxide)\s+reduction|reduction of (?:CO2|carbon dioxide)|CO2RR",
    "HER": r"hydrogen evolution|HER",
    "ORR": r"oxygen reduction|ORR",
    "OER": r"oxygen evolution|OER",
}
_PHASE = re.compile(r"\((?:g|aq|l|s|ads)\)$")


def chemistry_text(value: str) -> str:
    if re.search(r"\d[½¼¾]", value):
        raise ValueError("use fractions such as 3/2 or 1.5")
    value = normalized(value).translate(str.maketrans("−⁄∗", "-/*"))
    for cn, element in _METALS_CN.items():
        value = re.sub(cn + r"(?=\s*\(\s*-?\d)", element, value)
    for cn, formula in _NAMES.items():
        value = value.replace(cn, formula)
    return value


def _species(term: str) -> str:
    if term.startswith("*") and len(term) > 1:
        return term[1:] + "*"
    return term.removesuffix("(ads)") + "*" if term.endswith("(ads)") else term


def _side(side: str) -> tuple:
    # Explicitly preserve each coefficient's sign, the vacant sites and each side.
    # A coadsorbed state (OH*O*) is distinct from OH* + O* in separate cells.
    if re.search(r"\d\s+\d", side):
        raise ValueError("ambiguous separated digits in coefficient")
    compact = re.sub(r"\s+", "", side)
    # Some published records spell a zero contribution as "- -0.0H2(g)".
    compact = re.sub(r"--(?=0(?:\.0+)?[A-Z*])", "-", compact)
    parts = re.split(r"([+-])", compact)
    parts = parts[1:] if not parts[0] and len(parts) > 1 else ["+", *parts]
    totals = {}
    for sign, token in zip(parts[::2], parts[1::2], strict=True):
        match = _TERM.fullmatch(token)
        if not match:
            raise ValueError("invalid reaction term or unsupported phase notation")
        try:
            count = Fraction(match["number"] or "1")
        except (ValueError, ZeroDivisionError):
            raise ValueError("invalid stoichiometric coefficient") from None
        if not count:
            continue
        k = (sign, _species(match["species"]))
        totals[k] = totals.get(k, 0) + count
    if not totals:
        raise ValueError("reaction side has no nonzero terms")
    return tuple(sorted((sign, species, n) for (sign, species), n in totals.items()))


@lru_cache(maxsize=2048)
def equation_key(text: str) -> tuple:
    arrows = list(_ARROW.finditer(text))
    if len(arrows) != 1 or any(symbol in text for symbol in ("↔", "⇌", "⇄", "<->", "<=>")):
        raise ValueError("supply a single directed reaction")
    arrow = arrows[0]
    left, right = _side(text[: arrow.start()]), _side(text[arrow.end() :])
    return (right, left) if arrow[0] in ("<-", "←", "⟵") else (left, right)


def _neutral(name):
    return _PHASE.sub("", name.removesuffix("*"))


@lru_cache(maxsize=2048)
def _participants(equation):
    try:
        sides = equation_key(equation)
    except ValueError:
        return frozenset()
    result = set()
    for side in sides:
        for _, state, _ in side:
            if state == "*":
                continue
            result.add(state)
            if state.endswith("*"):
                result.update(x + "*" for x in state[:-1].split("*"))
    return frozenset(result | {_neutral(s) for s in result})


def _role(text, species):
    """Only infer a direction for a single explicitly phased participant."""
    if len(species) != 1:
        return ""
    state = next(iter(species))
    if not state.endswith(("*", "(g)", "(aq)", "(l)", "(s)")):
        return ""
    # Do not confuse the product of a dissociation with its initial molecule.
    if re.search(r"解离|dissociat", text, re.I):
        if re.search(
            r"生成|产生|得到|产物|解离为|解离出|product|form(?:s|ing|ation)?\b|yield|into",
            text,
            re.I,
        ):
            return ""
        return "dissociation"
    product = re.search(r"(?:生成|产生|形成|formation of\b|forming\b)\s*", text, re.I)
    if (
        product
        and (token := _MOLECULE.match(text, product.end()))
        and _species(token["value"]) == state
    ):
        return "single_product"
    return ""


def _direction_matches(equation, state, role):
    """Match stoichiometric roles, not the occurrence of a substring on either side."""
    try:
        left, right = equation_key(equation)
    except ValueError:
        return False
    if any(sign == "-" for sign, _, _ in right):
        return False
    products = [(s, n) for _, s, n in right if s != "*"]
    if role == "single_product":
        return (
            len(products) == 1 and products[0][0] == state and all(s != state for _, s, _ in left)
        )
    if role != "dissociation" or any(sign == "-" for sign, _, _ in left):
        return False
    if [(s, n) for _, s, n in left if s != "*"] != [(state, 1)]:
        return False
    if not products or any(
        s == state or not s.endswith("*") or s.count("*") != 1 or n.denominator != 1
        for s, n in products
    ):
        return False
    if sum(n for _, n in products) < 2 or state.count("*") > 1:
        return False

    def atoms(terms):
        counts = {}
        for name, n in terms:
            for atom, number in re.findall(r"([A-Z][a-z]?)(\d*)", _neutral(name)):
                counts[atom] = counts.get(atom, 0) + int(number or 1) * n
        return counts

    return atoms(products) == atoms([(state, 1)])


def role_matches(db, scope, where, args, kind, offset, limit):
    """Return the reaction and reviews explicitly pinned to that primary reaction."""
    # Apply caller filters to returned objects. Primary evidence must itself be available.
    raw_where = scope.sql(db, where)
    refs = []
    if kind != "reaction":
        refs = db.execute(
            f"""SELECT r.*, t.id AS target_id,t.fp AS target_fp,t.meta AS target_meta
          FROM current r JOIN links l ON l.rid=r.rid AND l.relation='reviews'
          JOIN current t ON t.id=l.target AND t.visibility='available' AND t.kind='reaction'
          WHERE r.kind='review' AND json_extract(r.meta,'$.source_fp')=t.fp
          AND reaction_match(t.meta,t.source) AND {where}
          AND (SELECT count(*) FROM links other WHERE other.rid=r.rid AND other.relation='reviews')=1
          ORDER BY r.grade DESC,r.id""",
            args,
        ).fetchall()
    raw = []
    if kind != "review":
        raw = db.execute(
            f"""SELECT r.*,r.id AS target_id,r.fp AS target_fp,r.meta AS target_meta
             FROM current r WHERE r.kind='reaction' AND {raw_where} ORDER BY r.id""",
            args,
        ).fetchall()
    rows = refs + raw
    sources = {r["target_id"]: json.loads(r["target_meta"]) for r in rows}
    bases = {}
    for meta in sources.values():
        key = meta.get("basis", "unknown")
        bases[key] = bases.get(key, 0) + 1
    page = []
    for r in rows[offset : offset + limit]:
        meta = sources[r["target_id"]]
        bound = dict(
            id=r["target_id"],
            fingerprint=r["target_fp"],
            equation=meta["equation"],
            composition=meta["composition"],
            facet=meta["facet"],
            basis=meta.get("basis"),
        )
        page.append((r, bound))
    count = len(rows)
    return page, dict(
        mode="reaction_role",
        reaction_filter=scope.describe(),
        matching_records=count,
        next_offset=offset + limit if offset + limit < count else None,
        requires_identity_check=True,
        reaction_selection=dict(
            reviews=len(refs),
            reaction_rows=len(raw),
            primary_reactions=len(sources),
            basis_counts=bases,
            mixed_reference_bases=len(bases) > 1,
            scope="Indexed reactions and version-bound primary review links only.",
            requires_source_check=True,
        ),
    )


@dataclass(frozen=True)
class ReactionQuery:
    surface: str
    facet: str
    species: frozenset[str]
    equation: tuple | None
    topics: tuple[str, ...]
    adsorption: bool
    role: str = ""

    def matches(self, meta: dict) -> bool:
        composition = meta.get("composition") or ""
        if self.facet and (
            str(meta.get("facet")) != self.facet
            or not (
                self.surface == composition
                or (self.surface in _ELEMENTS and re.fullmatch(self.surface + r"\d*", composition))
            )
        ):
            return False
        equation = meta.get("equation") or ""
        if self.equation is not None:
            try:
                return self.equation == equation_key(equation)
            except ValueError:
                return False
        if self.role:
            return _direction_matches(equation, next(iter(self.species)), self.role)
        if not self.species.issubset(_participants(equation)):
            return False
        if self.adsorption:
            molecule = _neutral(next(iter(self.species)))
            left, right = equation_key(equation)
            return left == (("+", "*", 1), ("+", molecule + "(g)", 1)) and right == (
                ("+", molecule + "*", 1),
            )
        return True

    def sql(self, db, where: str) -> str:
        sources = None
        if self.topics:
            sources = {
                r["source"]
                for r in db.execute(
                    "SELECT source,title FROM current WHERE kind='dataset' AND visibility='available'"
                )
                if all(
                    re.search(_TOPICS[topic], normalized(r["title"]), re.I) for topic in self.topics
                )
            }

        def qualifies(meta, source):
            return (sources is None or source in sources) and self.matches(json.loads(meta))

        db.create_function("reaction_match", 2, qualifies, deterministic=True)
        return where + " AND (r.kind!='reaction' OR reaction_match(r.meta,r.source))"

    def describe(self) -> dict:
        result = dict(
            surface=self.surface,
            facet=self.facet,
            species=sorted(self.species),
            dataset_topics=list(self.topics),
            molecular_adsorption=self.adsorption,
        )
        if self.role:
            result["role"] = self.role
        if self.equation is not None:
            result["stoichiometry"] = [
                [
                    {"species": s, "coefficient": ("-" if sign == "-" else "") + str(n)}
                    for sign, s, n in side
                ]
                for side in self.equation
            ]
        return result


def parse_reaction_query(query: str, kind: str) -> ReactionQuery | None:
    if kind not in ("reaction", "all") or re.match(r"^(?:[a-z]+:|10\.\d+/|UmVhY3Rpb2)", query):
        return None
    text = chemistry_text(query)
    facets = list(_FACET.finditer(text))
    has_arrow = bool(_ARROW.search(text))
    if not facets and kind != "reaction" and not (has_arrow and ("*" in text or "(g)" in text)):
        return None
    if len(facets) > 1:
        if has_arrow or kind == "reaction":
            raise ValueError("supply one surface per reaction")
        return None
    surface = facet = ""
    if facets:
        surface = facets[0]["surface"]
        facet = re.sub(r"\s+", "", facets[0]["facet"])
        text = _FACET.sub(" ", text).strip(" :")
    if has_arrow:
        return ReactionQuery(surface, facet, frozenset(), equation_key(text), (), False)
    topics = tuple(t for t in _TOPICS if re.search(r"(?<![a-zA-Z])" + t + r"(?![a-zA-Z])", text))
    species = set()
    for match in _MOLECULE.finditer(text):
        name = _species(match["value"])
        elements = re.findall(r"[A-Z][a-z]?", name)
        if not elements or not set(elements) <= _ELEMENTS:
            continue
        if (
            not facet
            and name in _ELEMENTS
            and name not in ("H", "C", "N", "O", "S", "F", "Cl", "Xe")
        ):
            continue
        charge = re.match(r"[+-](?:\(aq\))?(?![0-9A-Za-z*])", text[match.end() :])
        if charge:
            name += charge[0]
        species.add(name)
    if not (facet or species or topics):
        return None
    adsorption = (
        len(species) == 1
        and _neutral(next(iter(species)))
        in ("CO", "NO", "CO2", "H2O", "NH3", "N2", "O2", "H2", "CH4", "CH3OH", "Xe")
        and bool(re.search(r"吸附|adsorp|adsorb", text, re.I))
        and not re.search(r"解离|分解|脱附|dissoci|desorp|dissociative", text, re.I)
    )
    role = _role(text, species) if facet else ""
    return ReactionQuery(
        surface, facet, frozenset(species), None, topics, adsorption and not role, role
    )


def alternative_compositions(db, query, where, args):
    """Suggest new searches only. Never treat a different composition as an exact hit."""
    target = parse_reaction_query(query, "reaction")
    if not target or not target.equation or target.surface not in _ELEMENTS or not target.facet:
        return []
    text = chemistry_text(query)
    facet = _FACET.search(text)
    counts = {}
    for row in db.execute(
        f"""SELECT r.meta FROM current r WHERE r.kind='reaction' AND {where}
            AND json_extract(r.meta,'$.facet')=?""",
        (*args, target.facet),
    ):
        meta = json.loads(row["meta"])
        formula = meta.get("composition") or ""
        if (
            not re.fullmatch(_FORMULA, formula)
            or target.surface not in re.findall(r"[A-Z][a-z]?", formula)
            or target.matches(meta)
            or not replace(target, surface=formula).matches(meta)
        ):
            continue
        candidate = text[: facet.start("surface")] + formula + text[facet.end("surface") :]
        if len(candidate) <= 240:
            counts[candidate] = counts.get(candidate, 0) + 1
    return [
        dict(query=q, records=n, exact_match=False, requires_structure_check=True)
        for q, n in sorted(counts.items())[:20]
    ]
