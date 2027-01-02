"""Read-only state comparison over native Gaussian and ORCA output readers."""

from __future__ import annotations

import hashlib
import json
import math
import posixpath
import re
import sys
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from itertools import combinations
from pathlib import Path

from chem_compute_core.project_structure_declarations import (
    ANGSTROM_UNITS,
    XYZ_CARTESIAN,
    XYZ_COORDINATE_KEYS,
    XYZ_STATE_FIELDS,
    XYZ_UNIT_KEYS,
    ase_state_info,
)
from chem_compute_gaussian.state_values import explicit_state, state_integer
from chem_mcp_shared import JsonDict, ToolSpec, object_schema

from servers.gaussian_toolkit_runtime import toolkit

_MAX_LOG = 64 << 20
_MAX_TOTAL = 128 << 20
_DIGEST = {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"}
_LABEL = {"type": "string", "minLength": 1, "maxLength": 96, "pattern": r"^\S+$"}


def state_tool() -> ToolSpec:
    checkpoint = {
        "chk_path": {"type": "string", "minLength": 1}, "fchk_path": {"type": "string", "minLength": 1},
        "chk_sha256": _DIGEST, "fchk_sha256": _DIGEST,
        "energy_tolerance_hartree": {"type": "number", "minimum": 0},
    }
    source = object_schema({
        "path": {"type": "string", "minLength": 1},
        "engine": {"enum": ["gaussian", "orca"]},
        "sha256": _DIGEST,
        "segment_index": {"type": "integer", "minimum": 0},
        "role": {"enum": ["single_point", "optimization", "frequency", "scan_endpoint"]},
        "scan_points": {"type": "integer", "minimum": 2},
        "scan_energy_tolerance_hartree": {"type": "number", "minimum": 0},
        "checkpoint_evidence": object_schema(checkpoint, required=list(checkpoint)),
    }, required=["engine", "path", "role"])
    candidate = object_schema({
        "id": _LABEL, "charge": {"type": "integer"},
        "multiplicity": {"type": "integer", "minimum": 1},
        "geometry_path": {"type": "string", "minLength": 1},
        "geometry_sha256": _DIGEST,
        "source": source, "parent": source,
        "local_spins": {"type": "array", "minItems": 1, "maxItems": 128,
                        "items": object_schema({"atom": {"type": "integer", "minimum": 0},
                                                "sign": {"enum": [-1, 0, 1]}}, required=["atom", "sign"])},
    }, required=["id", "charge", "multiplicity"])
    return ToolSpec(
        name="gaussian_compare_electronic_states",
        description=(
            "Screen charges and multiplicities at one ordered nonperiodic XYZ/extxyz geometry (angstrom). "
            "Accepts exported source_index in original zero-based order; masses are metadata, not isotope evidence. "
            "Candidate state declarations must match that candidate. Optionally verify Gaussian or ORCA "
            "logs, parent endpoints, printed spin, local Mulliken signs and pinned Gaussian checkpoint evidence. "
            "Invalid scan fields or incompatible FCHK orbitals exclude the affected state. Only comparable pairs "
            "get an electronic energy difference. No execution, ground-state claim or cross-charge ranking."
        ),
        input_schema=object_schema({
            "project_root": {"type": "string", "minLength": 1},
            "geometry_path": {"type": "string", "minLength": 1},
            "geometry_sha256": _DIGEST,
            "model": object_schema({"method": _LABEL, "basis": _LABEL, "environment": _LABEL, "reference": _LABEL,
                                    "solvation_model": _LABEL}, required=["method", "basis", "environment"]),
            "max_rmsd_angstrom": {"type": "number", "minimum": 0},
            "spin_tolerance": {"type": "number", "minimum": 0},
            "local_spin_threshold": {"type": "number", "exclusiveMinimum": 0},
            "candidates": {"type": "array", "minItems": 2, "maxItems": 24, "items": candidate},
        }, required=["project_root", "geometry_path", "model", "max_rmsd_angstrom", "candidates"]),
        handler=compare_states,
    )


def _resolve(path: Path) -> Path:
    try:
        return path.resolve(strict=True)
    except RuntimeError as exc:  # Python 3.12 symlink loop
        raise OSError("state_source_unreadable") from exc


class _Sources:
    """Cache only within one call. The same log may supply several explicitly selected steps."""

    def __init__(self, root: str):
        self.root = _resolve(Path(root))
        self.files: dict[Path, tuple[bytes, str]] = {}
        self.versions: dict[Path, tuple[int, ...]] = {}
        self.records: dict[tuple[str, str, int], JsonDict] = {}
        self.bounds: dict[tuple[str, str], tuple[list[tuple[int, int]], int]] = {}
        self.outputs: dict[tuple[str, str, int], str | None] = {}
        self.bindings: dict[tuple[object, ...], tuple[JsonDict, list[list[float]] | None]] = {}
        self.geometries: dict[str, tuple[list[int], list[list[float]], JsonDict]] = {}
        self.reference_ids: str | None = None

    def geometry(self, raw: bytes, digest: str) -> tuple[list[int], list[list[float]], JsonDict]:
        if digest not in self.geometries:
            self.geometries[digest] = _geometry(raw)
        return self.geometries[digest]

    def read(self, name: str, expected: str | None, *, geometry: bool = False) -> tuple[bytes, str]:
        from chem_compute_gaussian.checkpoint_binding import _version

        path = _resolve(self.root / name)
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError("state_input_outside_project_or_not_file")
        if path.suffix.lower() not in ({".xyz", ".extxyz"} if geometry else {".log", ".out"}):
            raise ValueError("unsupported_state_input_format")
        before = _version(path)
        if path in self.files:
            if self.versions[path] != before:
                raise ValueError("state_input_changed_during_read")
        else:
            limit = min(1 << 20 if geometry else _MAX_LOG, _MAX_TOTAL - sum(len(b) for b, _ in self.files.values()))
            if before[2] > limit:
                raise ValueError("state_input_size_limit")
            with path.open("rb") as stream:
                raw = stream.read(limit + 1)
            if before != _version(path) or before[2] != len(raw) or len(raw) > limit:
                raise ValueError("state_input_changed_during_read")
            self.versions[path] = before
            self.files[path] = raw, hashlib.sha256(raw).hexdigest()
        raw, digest = self.files[path]
        if expected and digest != expected.lower():
            raise ValueError("state_input_sha256_mismatch")
        return raw, digest

    def record(self, spec: JsonDict) -> JsonDict:
        engine, index = spec["engine"], spec.get("segment_index")
        # bool hashes exactly like job index 0/1. Validate before consulting
        # the per-call segment cache, not just on a cache miss.
        if index is not None and type(index) is not int:
            raise ValueError("invalid_segment_index")
        raw, digest = self.read(spec["path"], spec.get("sha256"))
        bounds = self.bounds.get((engine, digest))
        text = None
        if bounds is None:
            if engine == "gaussian":
                from chem_compute_gaussian.scientific_reader import segment_boundaries
            else:
                from chem_compute_orca.results import segment_boundaries

            text = raw.decode(errors="replace")
            bounds = segment_boundaries(text)
            self.bounds[engine, digest] = bounds
        key = engine, digest, len(bounds[0]) - 1 if index is None else index
        if key not in self.records:
            if text is None:
                text = raw.decode(errors="replace")
            if engine == "gaussian":
                from chem_compute_gaussian.electronic_state import read_state as gaussian_state

                parsed = gaussian_state(text, index, _bounds=bounds)
            else:
                from chem_compute_orca.electronic_state import read_state as orca_state

                parsed = orca_state(text, index, _bounds=bounds)
            self.records[key] = parsed
        row = {**self.records[key], "path": spec["path"], "engine": engine, "sha256": digest}
        if engine == "orca":
            row["segment"] = {**row["segment"], "selection": "last_job_only" if index is None else "explicit"}
        return row

    def check_intervening_outputs(self, parent: JsonDict, child: JsonDict, name: str) -> None:
        """Look for competing writers between linked segments, including failed jobs."""
        engine, digest = child["engine"], child["sha256"]
        if parent["engine"] != engine or parent["sha256"] != digest:
            return
        first = parent["segment"]["segment_index"] + 1
        stop = child["segment"]["segment_index"]
        if first >= stop:
            return
        starts = self.bounds[engine, digest][0]
        text = None
        for index in range(first, stop):
            key = engine, digest, index
            if key not in self.outputs:
                if text is None:
                    raw, _ = self.read(child["path"], digest)
                    text = raw.decode(errors="replace")
                part = text[starts[index][0]:starts[index + 1][0]]
                if engine == "gaussian":
                    from chem_compute_gaussian.irc import checkpoint_links

                    output = checkpoint_links(part).get("checkpoint")
                else:
                    from chem_compute_orca.electronic_state import orbital_links

                    issues: list[str] = []
                    output = orbital_links(part, issues).get("checkpoint")
                    if issues:
                        raise ValueError(issues[0])
                self.outputs[key] = output
            target = self.outputs[key]
            if not target:
                raise ValueError("restart_intervening_output_unknown")
            if posixpath.normpath(target) == posixpath.normpath(name):
                raise ValueError("restart_parent_checkpoint_reused")


# ASE 3.29 key_val_str_to_dict returns a mapping, which loses duplicate
# declarations. Inspect individual top-level values before consuming the frame.
_XYZ_ALIASES = {
    "pbc": "pbc", "periodic": "pbc", "lattice": "lattice", "properties": "properties",
    **dict.fromkeys(XYZ_UNIT_KEYS, "unit"),
    **dict.fromkeys(XYZ_COORDINATE_KEYS, "coordinates"),
    **{k: "multiplicity" if k == "spin_multiplicity" else k for k in XYZ_STATE_FIELDS},
    "native_ensemble_sha256": "native_ensemble_sha256", "native_frame_index": "native_frame_index",
    "spin": "spin",
}
_XYZ_FIELD = re.compile(
    r"""(?P<key>[\w.:-]+|\([\w.-]+\))\s*=\s*(?:"(?P<double>(?:[^"\\]|\\.)*)"|'(?P<single>(?:[^'\\]|\\.)*)'"""
    r"""|\[(?P<square>[^\[\]]*)\]|\{(?P<brace>[^{}]*)\}|(?P<bare>[^\s'"\[\]{}\\=]+))(?=\s|$)"""
)
_XYZ_WORD = re.compile(r"\S+")
_ASSIGNMENT = re.compile(r"\s*=")
_XYZ_NUM = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _xyz_declarations(comment: str) -> dict[str, str]:
    if "=" not in comment:
        # ASE treats a bare key as True. Preserve free-form XYZ titles
        # mentioning PBC, but not a standalone flag or a broken vector.
        if re.fullmatch(r"(?i)\s*(?:pbc|periodic)(?:[\s,]+(?:[ft01]|false|true))*\s*", comment):
            raise ValueError("ambiguous_xyz_header")
        return {}
    fields: dict[str, str] = {}
    pos = 0
    while token := _XYZ_WORD.search(comment, pos):
        if match := _XYZ_FIELD.match(comment, token.start()):
            pos = match.end()
            key = _XYZ_ALIASES.get(match["key"].casefold())
            if key:
                if key in fields:
                    raise ValueError("duplicate_xyz_" + key)
                fields[key] = next(v for v in match.groups()[1:] if v is not None).strip()
        else:
            # Ordinary titles can include free words. Never resume searching
            # inside an unterminated value or accept a second bare pbc flag.
            word = token[0]
            if ("=" in word or word.casefold() in _XYZ_ALIASES or word[0] in "\"'[{" or "\\" in word
                    or ("pbc" in fields and re.fullmatch(r"(?i)[ft01]|false|true", word))
                    or _ASSIGNMENT.match(comment, token.end())):
                raise ValueError("ambiguous_xyz_header")
            pos = token.end()
    return fields


def _xyz_evidence(comment: str) -> JsonDict:
    fields = _xyz_declarations(comment)
    if "pbc" in fields:
        flags = re.split(r"\s*,\s*|\s+", fields["pbc"].casefold())
        if len(flags) not in (1, 3) or any(flag not in {"f", "false", "0"} for flag in flags):
            raise ValueError("nonperiodic_molecule_required")
    if "lattice" in fields:
        if "pbc" not in fields:
            raise ValueError("nonperiodic_molecule_required")
        lattice = fields["lattice"].split()
        if len(lattice) != 9 or not all(_XYZ_NUM.fullmatch(v) and math.isfinite(float(v)) for v in lattice):
            raise ValueError("invalid_xyz_lattice")
    if fields.get("unit", "angstrom").casefold() not in ANGSTROM_UNITS:
        raise ValueError("xyz_length_unit_not_angstrom")
    if fields.get("coordinates", "cartesian").casefold() not in XYZ_CARTESIAN:
        raise ValueError("cartesian_xyz_required")
    result: JsonDict = {
        "unit": "angstrom", "unit_declared": "unit" in fields, "nonperiodic_declared": "pbc" in fields,
        "properties": fields.get("properties"),
    }
    declared: dict[str, int] = {}
    for key in ("charge", "total_charge", "net_charge", "multiplicity"):
        if key in fields:
            integral = re.fullmatch(r"([+-]?[0-9]+)(?:\.0+)?", fields[key])
            if not integral:
                raise ValueError("invalid_xyz_" + key)
            try:
                declared[key] = state_integer(integral[1], "multiplicity" if key == "multiplicity" else "charge")
            except ValueError as exc:
                raise ValueError("invalid_xyz_" + key) from exc
    result.update(ase_state_info(declared))
    if "native_ensemble_sha256" in fields:
        # Older native exports also contain ASE tags such as (conda-forge)=T.
        # Only our indexed native frames define spin as a multiplicity.
        digest = fields["native_ensemble_sha256"].removeprefix("sha256:")
        frame = fields.get("native_frame_index", "")
        if not re.fullmatch(r"[A-Fa-f0-9]{64}", digest) or not re.fullmatch("[0-9]+", frame):
            raise ValueError("invalid_native_frame_identity")
        result["declared_native_frame"] = {"ensemble_sha256": digest.lower(), "frame_index": int(frame)}
        if "spin" in fields:
            if not re.fullmatch(r"[1-9][0-9]*", fields["spin"]):
                raise ValueError("invalid_xyz_multiplicity")
            spin = state_integer(fields["spin"], "multiplicity")
            if result.get("multiplicity", spin) != spin:
                raise ValueError("conflicting_native_multiplicity")
            result["multiplicity"] = spin
    return result


def _geometry(raw: bytes) -> tuple[list[int], list[list[float]], JsonDict]:
    from ase.data import atomic_numbers

    lines = raw.decode().splitlines()
    if not lines or not re.fullmatch(r"[0-9]+", lines[0].strip()) or not 1 <= int(lines[0]) <= 10000:
        raise ValueError("single_xyz_geometry_required")
    evidence = _xyz_evidence(lines[1] if len(lines) > 1 else "")
    count = int(lines[0])
    coords = [line.split() for line in lines[2:count + 2]]
    if len(coords) != count or not all(coords) or any(line.strip() for line in lines[count + 2:]):
        raise ValueError("ordered_xyz_atom_rows_required")
    properties = evidence["properties"]
    if properties is None or properties == "species:S:1:pos:R:3":
        if any(len(row) != 4 or row[0] not in atomic_numbers for row in coords):
            raise ValueError("ordered_xyz_atom_rows_required")
        if not all(_XYZ_NUM.fullmatch(v) for row in coords for v in row[1:]):
            raise ValueError("invalid_xyz_geometry")
        numbers = [atomic_numbers[row[0]] for row in coords]
        xyz = [[float(v) for v in row[1:]] for row in coords]
    else:
        numbers, xyz = _extended_columns(coords, properties, evidence)
    if (not all(numbers) or not all(math.isfinite(x) for row in xyz for x in row)
            or len(set(map(tuple, xyz))) != len(numbers)):
        raise ValueError("invalid_xyz_geometry")
    return numbers, xyz, evidence


def _extended_columns(
    rows: list[list[str]], properties: str, evidence: JsonDict,
) -> tuple[list[int], list[list[float]]]:
    from ase.data import chemical_symbols
    from chem_compute_core.project_structure_io import read_xyz_record

    # Accept only explicit element and Cartesian position axes. The project
    # reader checks exact row widths, dual species/Z agreement and atom IDs.
    supported = {"species:S:1", "Z:I:1", "pos:R:3", "forces:R:3", "vel:R:3", "atom_id:I:1", "atom_id:S:1"}
    columns = properties.split(":")
    if len(columns) % 3 or len(set(columns[::3])) != len(columns[::3]):
        raise ValueError("invalid_extxyz_properties")
    fields = {":".join(columns[i:i + 3]) for i in range(0, len(columns), 3)}
    if "source_index:I:1" in fields:
        supported.update({"source_index:I:1", "masses:R:1"})
    if (not fields <= supported or "pos:R:3" not in fields or not {"species:S:1", "Z:I:1"} & fields):
        raise ValueError("ordered_xyz_atom_rows_required")
    types = [kind for kind, size in zip(columns[1::3], columns[2::3], strict=True) for _ in range(int(size))]
    for row in rows:
        if len(row) != len(types):
            raise ValueError("xyz_column_count_mismatch")
        for kind, value in zip(types, row, strict=True):
            if kind == "R" and not (_XYZ_NUM.fullmatch(value) and math.isfinite(float(value))):
                raise ValueError("invalid_xyz_geometry")
            if kind == "I" and not re.fullmatch(r"[+-]?[0-9]+", value):
                raise ValueError("invalid_xyz_integer")
    # Pass only the validated schema. Never load an embedded secondary
    # structure from the comment or reinterpret other metadata as positions.
    frame = "\n".join([str(len(rows)), "Properties=" + properties, *(" ".join(row) for row in rows)]) + "\n"
    atoms, metadata = read_xyz_record(frame.encode(), None)
    if "source_index:I:1" in fields:
        # A parent row number is not an atom ID. Do not silently reorder a
        # molecule (even symmetry-equivalent hydrogens) for an energy check.
        indices = [item["parent_source_index"] for item in metadata["atom_properties"]]
        if indices != list(range(len(rows))):
            raise ValueError("ordered_parent_indices_required")
        evidence["source_indices"] = indices
        if "masses:R:1" in fields:
            from chem_compute_core.molecular_candidates import _mass_record

            masses = _mass_record(frame.encode(), atoms)
            if not masses:
                raise ValueError("missing_extxyz_masses")
            evidence.update(mass_record=masses, isotope_identity_verified=False)
    if "atom_id" in columns[::3]:
        ids = [item["atom_id"] for item in metadata["atom_properties"]]
        evidence["atom_ids_sha256"] = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    numbers = atoms.numbers.tolist()
    if any(not 0 < number < len(chemical_symbols) for number in numbers):
        raise ValueError("invalid_xyz_geometry")
    return numbers, atoms.positions.tolist()


def _model(record: JsonDict, model: JsonDict) -> tuple[str, ...]:
    from chem_compute_core.molecular_irc import check_model

    route = record["route"]
    validate: Callable[[str, JsonDict], None] = check_model
    validate(route, model)
    if model.get("reference") and record.get("reference") != model["reference"].upper():
        raise ValueError("requested_reference_mismatch")
    if record["engine"] == "gaussian":
        if (record.get("method") != model["method"].upper()
                or (record.get("basis") or "").casefold() != model["basis"].casefold()):
            raise ValueError("method_or_basis_not_confirmed")
    else:
        words = route.casefold().split()
        if any(words.count(model[key].casefold()) != 1 for key in ("method", "basis")):
            raise ValueError("method_or_basis_not_confirmed")
        # UHF/UKS may specify only the reference for a separate functional.
        # Leave ambiguous or custom simple-keyword combinations for review.
        controls = re.compile(
            r"(?:[ru](?:hf|ks)|ro(?:hf|ks)|sp|(?:an|num)?freq|(?:verytight|tight|loose|c)?opt(?:ts)?|"
            r"(?:verytight|tight|normal|loose)?scf|(?:no)?(?:autostart|ri|symm?|usesym|soscf)|moread|"
            r"defgrid[123]|grid\d+|finalgrid\d+|rijcosx|d3(?:bj|zero)?|d4|(?:cpcm|smd)\([^)]+\))"
        )
        for keyword in words:
            if keyword not in (model["method"].casefold(), model["basis"].casefold()) and not controls.fullmatch(keyword):
                raise ValueError("orca_electronic_keywords_require_review")
            if keyword in {"rhf", "uhf", "rohf", "rks", "uks"} and (
                keyword.replace("ks", "hf") != (record.get("reference") or "").lower().replace("ks", "hf")
            ):
                raise ValueError("requested_reference_mismatch")
    if model["environment"] != "gas":
        if not model.get("solvation_model"):
            raise ValueError("explicit_solvation_model_required")
        solvents = re.findall(r"(?i)(?:\bsolvent\s*=\s*|(?:cpcm|smd)\(\s*)([^,)\s]+)", route)
        if len(solvents) != 1 or solvents[0].casefold() != model["environment"].casefold():
            raise ValueError("solvent_not_confirmed")
    # Keep all other keywords in the fingerprint. Do not erase a functional,
    # integration setting, solvent model or dispersion correction by accident.
    skip = re.compile(
        r"(?i)^(?:#[pnt]?|sp|(?:an|num)?freq|(?:tight|loose|verytight)?opt|opt=(?:modredundant|tight|loose)|"
        r"geom=(?:allcheck|check|checkpoint)|guess=(?:read|mix)|moread|pop=\w+|temperature=[\d.]+|pressure=[\d.]+)$"
    )
    return tuple(sorted(token.casefold() for token in route.split() if not skip.fullmatch(token)))


def _population_field(raw: str) -> tuple[float, float]:
    """A printed real and half its least significant decimal unit."""
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[DEde][+-]?[0-9]+)?", raw):
        raise ValueError("invalid_population_field")
    value = Decimal(raw.upper().replace("D", "E"))
    number = float(value)
    if not math.isfinite(number) or (number == 0 and value):
        raise ValueError("invalid_population_field")
    places = value.as_tuple().exponent
    return number, 0.5 * 10.0 ** places if isinstance(places, int) and places < 0 else 0.0


def _populations(table: JsonDict, numbers: list[int], state: list[int]) -> tuple[list[float], float]:
    from ase.data import chemical_symbols

    rows = table.get("rows", [])
    if len(rows) != len(numbers):
        return [], 0
    try:
        for field, expected in (("charge", state[0]), ("spin", state[1] - 1)):
            if field in table:
                printed, precision = _population_field(table[field])
                if abs(printed - expected) > precision:
                    return [], 0
        charges, values = [], []
        charge_rounding = rounding = 0.0
        for j, (symbol, charge, spin) in enumerate(rows):
            if symbol != chemical_symbols[numbers[j]]:
                return [], 0
            q, dq = _population_field(charge)
            s, ds = _population_field(spin)
            charges.append(q)
            values.append(s)
            charge_rounding += dq
            rounding += ds
        if abs(math.fsum(charges) - state[0]) > charge_rounding:
            return [], 0
    except (InvalidOperation, ValueError, OverflowError):
        return [], 0
    return values, rounding


def _spin_review(
    record: JsonDict, targets: dict[int, int], numbers: list[int], options: JsonDict, issues: list[str],
) -> JsonDict:
    from chem_compute_core.molecular_irc import check_spin

    tolerance = options.get("spin_tolerance")
    assess: Callable[[JsonDict, float | None], JsonDict] = check_spin
    spin = assess(record, None)
    spin["tolerance"] = tolerance
    reference = record.get("reference") or ""
    if record["state"][1] > 1 and reference.startswith("R") and not reference.startswith("RO"):
        issues.append("reference_spin_mismatch")
    needs_spin = record["state"][1] > 1 or reference.startswith("U") or bool(targets)
    if needs_spin:
        if tolerance is None or record.get("s2") is None:
            issues.append("spin_evidence_or_tolerance_missing")
        elif any(record[k] < 0 for k in ("s2", "s2_before") if record.get(k) is not None):
            issues.append("spin_squared_invalid")
        else:
            try:
                assess(record, tolerance)
            except ValueError:
                issues.append("spin_contamination_outside_tolerance")
    review: JsonDict = {"spin_check": spin, "local_state": "unknown"}
    values, rounding = _populations(record["local"], numbers, record["state"])
    if values:
        review["mulliken_spin"] = values
        try:
            residual = abs(math.fsum(values) - (record["state"][1] - 1))
        except OverflowError:
            issues.append("local_population_inconsistent")
            return review
        review["mulliken_spin_residual"] = residual
        if residual > rounding:
            issues.append("local_spin_total_mismatch")
            return review
    elif record["local"]:
        # A printed table contradicting the claimed state differs from an
        # optional absent population analysis, even without a site request.
        issues.append("local_population_inconsistent")
        return review
    if not targets:
        return review
    threshold = options.get("local_spin_threshold")
    if threshold is None or "mulliken_spin" not in review:
        issues.append("local_spin_evidence_or_threshold_missing")
        return review
    signs = {i: 1 if values[i] >= threshold else -1 if values[i] <= -threshold else 0 for i in targets}
    review["site_signs"] = sorted(signs.items())
    if issues:
        # Retain printed values for diagnosis but do not assign a pattern to
        # a state with unverified spin, atom order or electronic identity.
        return review
    if signs == targets:
        review["local_state"] = "matches_requested_signs"
    elif (record["state"][1] == 1 and set(targets.values()) >= {-1, 1}
          and all(abs(value) < threshold for value in values)
          and tolerance is not None and record.get("s2") is not None
          and all(abs(record[k]) <= tolerance for k in ("s2", "s2_before") if k in record and record[k] is not None)):
        review["local_state"] = "collapse_suspected"
        issues.append("broken_symmetry_collapse_suspected")
    elif any(abs(value) >= threshold for value in values):
        # Reversing every sign of a broken-symmetry singlet is not evidence
        # for spatial redistribution. Require the requested orientation for reuse.
        reversed_signs = (record["state"][1] == 1 and any(signs.values())
                          and all(signs[i] == -v for i, v in targets.items()))
        if reversed_signs and (not set(targets.values()) >= {-1, 1} or any(
            i not in targets and abs(value) >= threshold for i, value in enumerate(values)
        )):
            issues.append("global_spin_reversal_unverified")
            return review
        review["local_state"] = "reversed_spin_axis" if reversed_signs else "rearrangement_suspected"
        issues.append("local_spin_pattern_changed")
    else:
        issues.append("local_spin_pattern_unconfirmed")
    return review


def _distance(numbers: list[int], left: list[list[float]], right: list[list[float]]) -> float:
    if left is right or left == right:
        return 0.0
    import numpy as np
    from chem_compute_core.molecular_irc import _rmsd

    align: Callable[[list[int], list[list[float]], list[list[float]]], float] = _rmsd
    try:
        distance = align(numbers, left, right)
    except np.linalg.LinAlgError as exc:
        raise ValueError("geometry_alignment_failed") from exc
    if not math.isfinite(distance):
        raise ValueError("geometry_alignment_failed")
    return distance


def _valid_tolerance(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= sys.float_info.max


def _evaluate(
    spec: JsonDict, candidate: JsonDict, targets: dict[int, int], sources: _Sources,
    geometry: tuple[list[int], list[list[float]]], options: JsonDict,
) -> JsonDict:
    import numpy as np

    record = sources.record(spec)
    numbers, positions = geometry
    issues = list(record["blockers"])
    row = {k: v for k, v in record.items() if k not in ("frames", "evaluated_frame", "local", "blockers")}
    row["blockers"] = issues
    if "state" not in record:
        return row
    if record["state"] != [candidate["charge"], candidate["multiplicity"]]:
        issues.append("electronic_state_mismatch")
    if record["electron_count"] is None:
        issues.append("electron_count_missing")
    elif record["electron_count"] != sum(numbers) - record["state"][0]:
        issues.append("electron_count_mismatch")
    if not record["frames"]:
        issues.append("geometry_missing")
    else:
        atoms, coords = record["frames"][-1]
        if atoms != numbers or not np.isfinite(coords).all():
            issues.append("ordered_geometry_mismatch")
        else:
            distance = _distance(numbers, positions, coords)
            row["_frames"] = [coords]
            row["rmsd_angstrom"] = distance
            if distance > options["max_rmsd_angstrom"]:
                issues.append("fixed_geometry_mismatch")
            evaluated, xyz = record["evaluated_frame"]
            if evaluated != numbers or (xyz != coords and (
                _distance(numbers, xyz, coords) > options["max_rmsd_angstrom"]
                or _distance(numbers, xyz, positions) > options["max_rmsd_angstrom"]
            )):
                issues.append("energy_geometry_mismatch")
            elif xyz != coords:
                row["_frames"].append(xyz)
            if record["restart_requested"]:
                start, initial = record["frames"][0]
                if start != numbers or _distance(numbers, positions, initial) > options["max_rmsd_angstrom"]:
                    issues.append("restart_geometry_mismatch")
    if record["role"] != spec["role"]:
        issues.append("job_role_mismatch")
    if spec["role"] == "frequency":
        shape = np.asarray(positions)
        linear = np.linalg.matrix_rank(shape - shape.mean(axis=0), tol=1e-5) == 1
        if (record["frequency_invalid"] or not record["frequency_count"]
                or record["frequency_count"] != 3 * len(numbers) - (5 if linear else 6)):
            issues.append("frequency_evidence_incomplete")
    if spec["role"] == "scan_endpoint":
        endpoint = record.get("scan_endpoint") or {}
        if (type(spec.get("scan_points")) is not int or spec["scan_points"] < 1
                or endpoint.get("point") != spec["scan_points"]):
            issues.append("scan_endpoint_count_unverified")
        elif endpoint.get("energy_hartree") is not None:
            tolerance = spec.get("scan_energy_tolerance_hartree", 0)
            residual = abs(endpoint["energy_hartree"] - record["energy_hartree"])
            row["scan_energy_residual_hartree"] = residual
            if not _valid_tolerance(tolerance) or residual > tolerance:
                issues.append("scan_endpoint_energy_mismatch")
    try:
        row["electronic_keywords"] = _model(record, options["model"])
    except ValueError as exc:
        issues.append(str(exc))
    row.update(_spin_review(record, targets, numbers, options, issues))
    if "checkpoint_evidence" in spec and not issues:
        try:
            row["binding"], checkpoint = _bind_checkpoint(sources, spec, record, options)
            issues.extend(row["binding"]["blockers"])
            if checkpoint is not None and not issues:
                if _distance(numbers, positions, checkpoint) > options["max_rmsd_angstrom"]:
                    issues.append("checkpoint_geometry_mismatch")
                elif checkpoint not in row["_frames"]:
                    row["_frames"].append(checkpoint)
        except (OSError, ValueError, OverflowError) as exc:
            issues.append(_input_issue(exc))
    return row


def _bind_checkpoint(
    sources: _Sources, spec: JsonDict, record: JsonDict, options: JsonDict,
) -> tuple[JsonDict, list[list[float]] | None]:
    from chem_compute_gaussian.checkpoint_binding import _version, inspect_binding

    if spec["engine"] != "gaussian" or not spec.get("sha256"):
        raise ValueError("checkpoint_requires_pinned_gaussian_log")
    proof = spec["checkpoint_evidence"]
    tolerance = proof.get("energy_tolerance_hartree")
    if not _valid_tolerance(tolerance):
        raise ValueError("checkpoint_invalid_tolerance")
    root = sources.root
    paths = root / proof["chk_path"], root / proof["fchk_path"], root / spec["path"]
    if any(not _resolve(p).is_relative_to(root) for p in paths):
        raise ValueError("checkpoint_outside_project")
    expected = dict(
        charge=record["state"][0], multiplicity=record["state"][1], reference=record["reference"],
        basis=record["basis"], log_sha256=spec["sha256"], chk_sha256=proof["chk_sha256"],
        fchk_sha256=proof["fchk_sha256"], energy_tolerance_hartree=proof["energy_tolerance_hartree"],
        max_rmsd_angstrom=options["max_rmsd_angstrom"], spin_tolerance=options.get("spin_tolerance", 0),
    )
    # Check live versions on every use. A changed tolerance, alternate claim
    # or different segment must never inherit a verified receipt.
    if any(p.is_symlink() for p in paths):
        raise ValueError("checkpoint_paths_must_be_distinct_regular_files")
    versions = tuple(_version(p) for p in paths)
    key = paths, versions, record["segment"]["segment_index"], tuple(expected.items())
    if key in sources.bindings:
        return sources.bindings[key]
    binding, snapshot = inspect_binding(
        *paths, segment_index=spec.get("segment_index"), expected=expected, _observed=record,
    )
    if versions != tuple(_version(p) for p in paths):
        raise ValueError("checkpoint_sources_changed")
    receipt = binding, snapshot.get("_positions_angstrom")
    # A reproducible defect in the same pinned bytes need not be parsed
    # again for every alias in this request. Keep its original blockers.
    if binding["digests_matched"]:
        sources.bindings[key] = receipt
    return receipt


def _input_issue(exc: Exception) -> str:
    if isinstance(exc, (OSError, UnicodeError)):
        return "state_source_unreadable"
    code = str(exc)
    return code if re.fullmatch(r"[a-z][a-z0-9_]+", code) else "invalid_state_record"


def _candidate(
    item: JsonDict, sources: _Sources, geometry: tuple[list[int], list[list[float]]], options: JsonDict,
) -> JsonDict:
    numbers = geometry[0]
    try:
        charge, mult = explicit_state(item)
    except ValueError as exc:
        return dict(id=item["id"], charge=None, multiplicity=None, electron_count=None,
                    electron_compatible=False, blockers=[str(exc)], status="incompatible")
    item = dict(item, charge=charge, multiplicity=mult)
    n = sum(numbers) - charge
    count_check = toolkit.audit_charge_multiplicity({**item, "electron_count": n})
    issues = list(count_check["blockers"])
    sites = item.get("local_spins", [])
    targets = {s["atom"]: s["sign"] for s in sites if isinstance(s, dict)
               and type(s.get("atom")) is int and type(s.get("sign")) is int and s["sign"] in (-1, 0, 1)}
    if len(targets) != len(sites) or any(not 0 <= i < len(numbers) for i in targets):
        issues.append("local_spin_indices_invalid")
    row = dict(id=item["id"], charge=item["charge"], multiplicity=item["multiplicity"],
               electron_count=n, electron_compatible=not count_check["blockers"],
               requested_local_spins=sites, blockers=issues, status="incompatible" if issues else "unknown")
    if row["electron_compatible"]:
        beta = (n - item["multiplicity"] + 1) // 2
        row["expected_alpha_beta"] = [n - beta, beta]
    if issues:
        return row
    candidate_positions = None
    if "geometry_path" in item or "geometry_sha256" in item:
        try:
            raw, digest = sources.read(item.get("geometry_path", options["geometry_path"]),
                                       item.get("geometry_sha256"), geometry=True)
            atoms, candidate_positions, evidence = sources.geometry(raw, digest)
            row["geometry_sha256"] = digest
            row["geometry_evidence"] = evidence
            if sources.reference_ids and "atom_ids_sha256" not in evidence:
                issues.append("ordered_atom_id_missing")
            elif sources.reference_ids and evidence["atom_ids_sha256"] != sources.reference_ids:
                issues.append("ordered_atom_id_mismatch")
            for key in ("charge", "multiplicity"):
                if key in evidence and evidence[key] != item[key]:
                    issues.append("candidate_" + key + "_mismatch")
            if atoms != numbers:
                issues.append("ordered_geometry_mismatch")
            else:
                distance = _distance(numbers, geometry[1], candidate_positions)
                row["geometry_rmsd_angstrom"] = distance
                if distance > options["max_rmsd_angstrom"]:
                    issues.append("candidate_geometry_mismatch")
                row["_candidate_positions"] = candidate_positions
        except (OSError, ValueError, OverflowError) as exc:
            issues.append(_input_issue(exc))
        if issues:
            if issues[0].endswith("_mismatch"):
                row["status"] = "incompatible"
            return row
    if "source" not in item:
        issues.append("output_missing")
        return row
    for key in ("source", "parent"):
        spec = item.get(key)
        if spec is None and key == "parent" and "parent_segment_index" in row["source"]:
            spec = {**item["source"], "role": "optimization", "segment_index": row["source"]["parent_segment_index"]}
            # A generated frequency can replace the parent's binary checkpoint.
            spec.pop("checkpoint_evidence", None)
            row["parent_derived_from_internal_link"] = True
        if spec is None:
            continue
        try:
            result = _evaluate(spec, item, targets, sources, geometry, options)
            if candidate_positions is not None and any(
                _distance(numbers, frame, candidate_positions) > options["max_rmsd_angstrom"]
                for frame in result.get("_frames", [])
            ):
                result["blockers"].append("candidate_geometry_mismatch")
        except (OSError, ValueError, IndexError, KeyError, OverflowError) as exc:
            result = {"blockers": [_input_issue(exc)]}
        row[key] = result
        issues.extend(result["blockers"])
    if row["source"].get("restart_requested") and "parent" not in row:
        issues.append("restart_parent_missing")
    if "parent" in row and not issues:
        parent, current = row["parent"], row["source"]
        if "parent_segment_index" in current and (
            parent["sha256"] != current["sha256"]
            or parent["segment"]["segment_index"] != current["parent_segment_index"]
        ):
            issues.append("internal_frequency_parent_mismatch")
        if (parent["sha256"] == current["sha256"]
                and parent["segment"]["segment_index"] >= current["segment"]["segment_index"]):
            issues.append("parent_must_precede_current_job")
        if _signature(parent) != _signature(current):
            issues.append("parent_model_or_reference_mismatch")
        if current.get("restart_file"):
            checkpoint = parent.get("checkpoint")
            if not checkpoint and "parent_segment_index" in current:
                checkpoint = parent.get("optimization_guess_echo")
            if not checkpoint:
                issues.append("restart_parent_filename_unconfirmed")
            elif current["restart_file"] != checkpoint:
                issues.append("restart_parent_filename_mismatch")
            else:
                try:
                    sources.check_intervening_outputs(parent, current, checkpoint)
                except (ValueError, OSError) as exc:
                    issues.append(_input_issue(exc))
                else:
                    row["restart_filename_matches"] = True
                    row["restart_filename_evidence"] = (
                        "printed_filename" if parent.get("checkpoint") else "internal_optimization_echo"
                    )
        if _frame_distance(numbers, parent["_frames"], current["_frames"]) > options["max_rmsd_angstrom"]:
            issues.append("parent_geometry_mismatch")
    if not issues:
        row["status"] = "verified"
    elif any("unconverged" in reason for reason in issues):
        row["status"] = "unconverged"
    elif any(reason.endswith(("_mismatch", "_invalid", "_outside_tolerance")) for reason in issues):
        row["status"] = "incompatible"
    elif (set(issues) <= {"broken_symmetry_collapse_suspected", "local_spin_pattern_changed"}
          and row["source"].get("local_state") in ("collapse_suspected", "rearrangement_suspected")):
        row["status"] = row["source"]["local_state"]
    row["blockers"] = list(dict.fromkeys(issues))
    return row


def _signature(source: JsonDict) -> tuple[str, str, tuple[str, ...]]:
    return source["engine"], source["reference"], source["electronic_keywords"]


def _frame_distance(
    numbers: list[int], first: list[list[list[float]]], second: list[list[list[float]]],
    cache: dict[tuple[int, int], float] | None = None,
) -> float:
    # Being close to one common frame does not imply being close to each
    # other. Check both energy-bearing frames and any linked FCHK directly.
    if cache is None:
        cache = {}
    # The rows hold all coordinates until pair generation finishes. Reuse
    # alignments only for the very same two live arrays in this request.
    maximum = 0.0
    for a in first:
        for b in second:
            key = min(id(a), id(b)), max(id(a), id(b))
            if key not in cache:
                cache[key] = _distance(numbers, a, b)
            maximum = max(maximum, cache[key])
    return maximum


def _pair(
    a: JsonDict, b: JsonDict, numbers: list[int], tolerance: float,
    distances: dict[tuple[int, int], float],
) -> JsonDict:
    pair = {"left": a["id"], "right": b["id"]}
    if a["charge"] is None or b["charge"] is None:
        return {**pair, "reason": "state_not_verified"}
    if a["charge"] != b["charge"]:
        return {**pair, "reason": "different_charge_requires_electron_reservoir"}
    if a["status"] != "verified" or b["status"] != "verified":
        return {**pair, "reason": "state_not_verified"}
    first, second = a["source"], b["source"]
    if _signature(first) != _signature(second):
        return {**pair, "reason": "electronic_model_or_reference_mismatch"}
    if first["segment"]["segment_sha256"] == second["segment"]["segment_sha256"]:
        return {**pair, "reason": "same_result_reused"}
    if a["multiplicity"] == b["multiplicity"]:
        left, right = dict(first.get("site_signs", [])), dict(second.get("site_signs", []))
        if (not left or left.keys() != right.keys() or left == right
                or (a["multiplicity"] == 1 and all(left[i] == -right[i] for i in left))):
            return {**pair, "reason": "distinct_state_character_unverified"}
    distance = _frame_distance(numbers, first["_frames"], second["_frames"], distances)
    if distance > tolerance:
        return {**pair, "reason": "pair_geometry_mismatch", "rmsd_angstrom": distance}
    left_ids = a.get("geometry_evidence", {}).get("atom_ids_sha256")
    right_ids = b.get("geometry_evidence", {}).get("atom_ids_sha256")
    if left_ids and right_ids and left_ids != right_ids:
        return {**pair, "reason": "ordered_atom_id_mismatch"}
    if "_candidate_positions" in a or "_candidate_positions" in b:
        left_set = [*first["_frames"]]
        right_set = [*second["_frames"]]
        if "_candidate_positions" in a:
            left_set.append(a["_candidate_positions"])
        if "_candidate_positions" in b:
            right_set.append(b["_candidate_positions"])
        distance = _frame_distance(numbers, left_set, right_set, distances)
        if distance > tolerance:
            return {**pair, "reason": "candidate_pair_geometry_mismatch", "rmsd_angstrom": distance}
    delta = second["energy_hartree"] - first["energy_hartree"]
    if not math.isfinite(delta):
        return {**pair, "reason": "nonfinite_energy_difference"}
    return {**pair, "delta_e_hartree": delta, "rmsd_angstrom": distance}


def compare_states(arguments: JsonDict) -> JsonDict:
    try:
        sources = _Sources(arguments["project_root"])
        raw, digest = sources.read(arguments["geometry_path"], arguments.get("geometry_sha256"), geometry=True)
        numbers, positions, evidence = sources.geometry(raw, digest)
        sources.reference_ids = evidence.get("atom_ids_sha256")
        geometry = numbers, positions
        items = arguments["candidates"]
        if len({item["id"] for item in items}) != len(items):
            raise ValueError("duplicate_state_id")
        if not all(_valid_tolerance(arguments.get(k, 0)) for k in (
            "spin_tolerance", "local_spin_threshold", "max_rmsd_angstrom",
        )) or arguments.get("local_spin_threshold") == 0:
            raise ValueError("invalid_state_tolerance")
        rows = [_candidate(item, sources, geometry, arguments) for item in items]
        distances: dict[tuple[int, int], float] = {}
        pairs = [_pair(a, b, geometry[0], arguments["max_rmsd_angstrom"], distances) for a, b in combinations(rows, 2)]
        for row in rows:
            row.pop("_candidate_positions", None)
            for key in ("source", "parent"):
                row.get(key, {}).pop("_frames", None)
    except (OSError, UnicodeError, OverflowError):
        return toolkit.boundary_payload({"blockers": ["state_input_unreadable"]}, status="BLOCK",
                                        side_effect_level="P0_readonly")
    except ValueError as exc:
        reason = str(exc)
        if not re.fullmatch(r"[a-z][a-z0-9_]+", reason):
            reason = "invalid_state_input"
        return toolkit.boundary_payload({"blockers": [reason]}, status="BLOCK", side_effect_level="P0_readonly")
    ready = sum("delta_e_hartree" in pair for pair in pairs)
    has_masses = "mass_record" in evidence or any("mass_record" in row.get("geometry_evidence", {}) for row in rows)
    return toolkit.boundary_payload({
        "contract_version": "molecular.electronic_state_review.v1",
        "geometry_sha256": digest, "atom_numbers": geometry[0], "model": arguments["model"],
        "geometry_evidence": evidence,
        "warnings": ["electronic_geometry_only_isotope_identity_unverified"] if has_masses else [],
        "max_rmsd_angstrom": arguments["max_rmsd_angstrom"],
        "spin_tolerance": arguments.get("spin_tolerance"),
        "local_spin_threshold": arguments.get("local_spin_threshold"),
        "candidates": rows, "pairs": pairs, "comparable_pairs": ready,
        "comparison": "fixed_geometry_electronic_energy_right_minus_left",
        "ground_state": None, "distinct_segments_read": len(sources.records),
        "distinct_geometries_read": len(sources.geometries),
        "distinct_logs_indexed": len(sources.bounds),
    }, status="ok" if ready else "review", side_effect_level="P0_readonly",
       evidence_ceiling="printed_fixed_geometry_state_comparison")
