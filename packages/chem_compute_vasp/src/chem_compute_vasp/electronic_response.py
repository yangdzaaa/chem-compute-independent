"""Static electric response recorded in a complete VASP XML calculation."""

import math
import re
from xml.etree import ElementTree as ET

from chem_compute_vasp.electronic_spectra import read_response

_DIELECTRIC = {
    "epsilon": "ion_clamped",
    "dielectric_dft": "ion_clamped_dft",
    "dielectric_ipa": "independent_particle",
    "epsilon_rpa": "excluding_local_fields",
    "epsilon_ion": "ionic_contribution",
}
_RESPONSE_FIELDS = {
    "varray": set(_DIELECTRIC),
    "array": {"born_charges"},
}
_LOGICAL = {"LEPSILON", "LCALCEPS", "LRPA"}


class StaticResponseTarget:
    """Keep only effective settings, atom metadata and one calculation's response."""

    def __init__(self):
        self.stack = []
        self.builder = None
        self.field = None
        self.depth = 0
        self.rows = 0
        self.atoms = None
        self.symbols = None
        self.controls = {}
        self.version = None
        self.frames = 0
        self.tensors = {}

    def start(self, tag, attrs):
        self.stack.append(tag)
        if len(self.stack) > 128:
            raise ValueError("response_xml_depth_limit")
        if self.stack[0] != "modeling":
            raise ValueError("vasp_modeling_xml_required")
        if self.stack == ["modeling", "calculation"]:
            self.frames += 1
            self.tensors.clear()
        if self.builder is None:
            name = attrs.get("name")
            if len(self.stack) == 3 and self.stack[1] == "calculation" and name in _RESPONSE_FIELDS.get(tag, ()):
                if name in self.tensors:
                    raise ValueError("repeated_static_response:" + name)
                self.field = name
            elif self.stack == ["modeling", "atominfo", "atoms"]:
                self.field = "atom_count"
            elif self.stack == ["modeling", "atominfo", "array"] and name == "atoms":
                self.field = "atom_symbols"
            elif self.stack == ["modeling", "generator", "i"] and name == "version":
                self.field = "version"
            elif tag == "i" and self.stack[1] == "parameters" and name in _LOGICAL | {"IBRION"}:
                self.field = name
            else:
                return
            self.builder = ET.TreeBuilder()
            self.rows = 0
        if tag in {"v", "rc"}:
            self.rows += 1
            if self.rows > 30000:
                raise ValueError("static_response_row_limit")
        self.builder.start(tag, attrs)
        self.depth += 1

    def data(self, text):
        if self.builder is not None:
            self.builder.data(text)

    def end(self, tag):
        self.stack.pop()
        if self.builder is None:
            return
        self.builder.end(tag)
        self.depth -= 1
        if self.depth:
            return
        node = self.builder.close()
        self.builder = None
        key = self.field
        if key == "atom_count":
            self.atoms = int(node.text)
        elif key == "atom_symbols":
            self.symbols = [(row.findtext("c") or "").strip() for row in node.findall("set/rc")]
        elif key == "version":
            self.version = (node.text or "").strip() or None
        elif key in _LOGICAL or key == "IBRION":
            raw = re.split(r"[!#]", node.text or "", maxsplit=1)[0].strip()
            if key == "IBRION":
                value = int(raw)
            else:
                flags = {"t": True, "true": True, "f": False, "false": False}
                value = flags.get(raw.casefold().strip("."))
                if value is None:
                    raise ValueError("invalid_static_response_flag:" + key)
            if self.controls.setdefault(key, value) != value:
                raise ValueError("conflicting_static_response_flag:" + key)
        else:
            self.tensors[key] = node


def _matrix(node, name):
    rows = node.findall("v")
    matrix = [[float(v.replace("D", "E").replace("d", "e")) for v in (row.text or "").split()] for row in rows]
    if len(matrix) != 3 or any(len(row) != 3 or not all(map(math.isfinite, row)) for row in matrix):
        raise ValueError("invalid_static_tensor:" + name)
    return matrix


def static_response(path, item):
    target = StaticResponseTarget()
    read_response(path, target)
    flags = target.controls
    lepsilon, lcalceps = flags.get("LEPSILON"), flags.get("LCALCEPS")
    if lepsilon and lcalceps:
        raise ValueError("conflicting_static_response_methods")
    method = "dfpt" if lepsilon else "finite_field" if lcalceps else "unverified"
    dielectric = {}
    issues = {}
    for name, quantity in _DIELECTRIC.items():
        if name in target.tensors:
            try:
                dielectric[quantity] = {
                    "xml_key": name, "tensor": _matrix(target.tensors[name], name), "unit": "1",
                }
            except ValueError:
                issues[quantity] = "invalid_static_tensor:" + name
    if "ion_clamped" not in dielectric and "ion_clamped_dft" not in dielectric:
        issues.setdefault("ion_clamped", "static_ion_clamped_tensor_missing")
    if "ionic_contribution" not in dielectric and flags.get("IBRION") in {5, 6, 7, 8}:
        issues.setdefault("ionic_contribution", "static_ionic_tensor_missing")
    if (
        {"ion_clamped", "ion_clamped_dft"} <= dielectric.keys()
        and dielectric["ion_clamped"]["tensor"] != dielectric["ion_clamped_dft"]["tensor"]
    ):
        issues["ion_clamped"] = "static_dielectric_alias_mismatch"
    if method == "unverified":
        issues["method"] = "effective_lepsilon_or_lcalceps_missing"
    born = None
    if "born_charges" not in target.tensors:
        issues["born"] = "born_effective_charges_missing"
    else:
        node = target.tensors["born_charges"]
        blocks = node.findall("set")
        if len(blocks) == 1 and blocks[0].find("set") is not None:
            blocks = blocks[0].findall("set")
        symbols = target.symbols
        if not symbols or len(symbols) != len(blocks) or (
            target.atoms is not None and target.atoms != len(symbols)
        ) or any(not re.fullmatch(r"[A-Z][a-z]?", symbol) for symbol in symbols):
            issues["born"] = "born_atom_count_or_order_unverified"
        else:
            try:
                matrices = [_matrix(block, "born_charges") for block in blocks]
                residual = [[math.fsum(m[i][j] for m in matrices) for j in range(3)] for i in range(3)]
            except (ValueError, OverflowError):
                issues["born"] = "invalid_born_effective_charge_tensor"
            else:
                born = {
                    "unit": "e",
                    "convention": "VASP XML Cartesian tensor as stored",
                    "atom_count": len(matrices),
                    "atoms": [
                        {"atom_1based": i, "symbol": symbol, "tensor": tensor}
                        for i, (symbol, tensor) in enumerate(zip(symbols, matrices, strict=True), 1)
                    ],
                    "acoustic_sum_residual": residual,
                }
    if not dielectric and born is None:
        raise ValueError("static_response_tensors_missing_or_unreadable")
    result = {
        "response_status": "partial" if issues else "observed",
        "convergence_status": {"electronic": "not_assessed", "ionic": "not_assessed"},
        "scientific_qualification": "not_established",
        "vasp_version": target.version,
        "calculation_1based": target.frames,
        "method_evidence": {"family": method, "effective_flags": flags},
        "dielectric": dielectric,
        "ionic_contribution_status": (
            "observed" if "ionic_contribution" in dielectric
            else "incomplete" if "ionic_contribution" in issues else "not_reported"
        ),
        "born_effective_charges": born,
        "issues": issues,
        "recovery": "inspect the effective flags and recover the complete final response calculation" if issues else None,
    }
    electronic = dielectric.get("ion_clamped") or dielectric.get("ion_clamped_dft")
    ionic = dielectric.get("ionic_contribution")
    if electronic and ionic and method != "unverified" and "ion_clamped" not in issues:
        dielectric["relaxed_ion_sum"] = {
            "tensor": [
                [a + b for a, b in zip(left, right, strict=True)]
                for left, right in zip(electronic["tensor"], ionic["tensor"], strict=True)
            ],
            "unit": "1", "source_keys": [electronic["xml_key"], ionic["xml_key"]],
        }
    return result


def piezoelectric(path, item):
    from chem_compute_vasp.electronic_native import numbers, spectral_lines

    order = ("xx", "yy", "zz", "xy", "yz", "zx")
    tensors = {}
    issues = {}
    active = version = indices = None
    with spectral_lines(path) as lines:
        for fields in lines:
            line = " ".join(fields)
            if match := re.match(r"vasp\.(\d+\.\d+(?:\.\d+)?)\b", line, re.I):
                if version and version != match[1]:
                    raise ValueError("conflicting_piezoelectric_version")
                version = match[1]
            if line.startswith("PIEZOELECTRIC TENSOR") and "FIELD DIRECTION" not in line:
                # VASP can print the same summary in e Å immediately before the SI table.
                if re.search(r"\(e\s+Angst\)", line, re.I):
                    active = None
                    continue
                kind = "ionic" if "IONIC CONTR" in line else "ion_clamped"
                if "excluding" in line.casefold():
                    kind += "_excluding_local_fields"
                if kind in tensors:
                    issues[kind] = "repeated_piezoelectric_tensor"
                tensors[kind] = []
                indices = None
                active = kind if re.search(r"\(C/m\^2\)", line, re.I) else None
                if active is None:
                    issues[kind] = "piezoelectric_unit_unverified"
                continue
            if active is None:
                continue
            columns = tuple(v.casefold().replace("xz", "zx").replace("yx", "xy").replace("zy", "yz") for v in fields)
            if set(columns) == set(order) and len(columns) == 6:
                indices = [columns.index(v) for v in order]
                continue
            if all(c == "-" for c in line):
                continue
            rows = tensors[active]
            if indices is None or fields[0] != "xyz"[len(rows)] or len(fields) != 7:
                issues[active] = "incomplete_piezoelectric_tensor"
                active = None
                continue
            try:
                native = numbers(fields[1:])
                rows.append([native[i] for i in indices])
            except ValueError:
                issues[active] = "invalid_piezoelectric_row_or_axes"
                active = None
            if len(rows) == 3:
                active = None
    if not tensors:
        raise ValueError("piezoelectric_tensor_missing")
    if version is None or tuple(map(int, version.split("."))) <= (5, 4, 4):
        issues["sign"] = "piezoelectric_sign_requires_version_or_patch_evidence"
    for name, rows in tensors.items():
        if len(rows) != 3:
            issues.setdefault(name, "incomplete_piezoelectric_tensor")
    return {
        "response_status": "partial" if issues else "observed",
        "convergence_status": {"electronic": "not_assessed", "ionic": "not_assessed"},
        "scientific_qualification": "not_established",
        "vasp_version": version,
        "piezoelectric": {k: v for k, v in tensors.items() if k not in issues},
        "unit": "C/m^2", "field_axes": ["x", "y", "z"], "stress_axes": list(order),
        "issues": issues,
    }
