"""Read-only state comparison over native Gaussian and ORCA output readers."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from itertools import combinations
from pathlib import Path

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
            "Screen charges and multiplicities at one ordered XYZ geometry. Optionally verify Gaussian or ORCA "
            "logs, parent endpoints, printed spin, local Mulliken signs and pinned Gaussian checkpoint evidence. "
            "Only comparable pairs get an "
            "electronic energy difference. No execution, ground-state claim or cross-charge ranking."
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


class _Sources:
    """Cache only within one call. The same log may supply several explicitly selected steps."""

    def __init__(self, root: str):
        self.root = Path(root).resolve(strict=True)
        self.files: dict[Path, tuple[bytes, str]] = {}
        self.records: dict[tuple[str, str, int], JsonDict] = {}
        self.last_index: dict[tuple[str, str], int] = {}

    def read(self, name: str, expected: str | None, *, geometry: bool = False) -> tuple[bytes, str]:
        path = (self.root / name).resolve(strict=True)
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError("state_input_outside_project_or_not_file")
        if path.suffix.lower() not in ({".xyz", ".extxyz"} if geometry else {".log", ".out"}):
            raise ValueError("unsupported_state_input_format")
        if path not in self.files:
            limit = min(1 << 20 if geometry else _MAX_LOG, _MAX_TOTAL - sum(len(b) for b, _ in self.files.values()))
            before = path.stat()
            if before.st_size > limit:
                raise ValueError("state_input_size_limit")
            with path.open("rb") as stream:
                raw = stream.read(limit + 1)
            after = path.stat()
            if (before.st_ino != after.st_ino or before.st_mtime_ns != after.st_mtime_ns
                    or before.st_size != len(raw) or len(raw) > limit):
                raise ValueError("state_input_changed_during_read")
            self.files[path] = raw, hashlib.sha256(raw).hexdigest()
        raw, digest = self.files[path]
        if expected and digest != expected.lower():
            raise ValueError("state_input_sha256_mismatch")
        return raw, digest

    def record(self, spec: JsonDict) -> JsonDict:
        engine, index = spec["engine"], spec.get("segment_index")
        raw, digest = self.read(spec["path"], spec.get("sha256"))
        key = engine, digest, self.last_index.get((engine, digest), -1) if index is None else index
        if key not in self.records:
            reader: Callable[[str, int | None], JsonDict]
            if engine == "gaussian":
                from chem_compute_gaussian.electronic_state import read_state as gaussian_state

                reader = gaussian_state
            else:
                from chem_compute_orca.electronic_state import read_state as orca_state

                reader = orca_state
            parsed = reader(raw.decode(errors="replace"), index)
            self.last_index[engine, digest] = parsed["segment"]["segment_count"] - 1
            key = engine, digest, parsed["segment"]["segment_index"]
            self.records[key] = parsed
        row = {**self.records[key], "path": spec["path"], "engine": engine, "sha256": digest}
        if engine == "orca":
            row["segment"] = {**row["segment"], "selection": "last_job_only" if index is None else "explicit"}
        return row


def _geometry(raw: bytes) -> tuple[list[int], list[list[float]]]:
    from ase.data import atomic_numbers

    lines = raw.decode().splitlines()
    if not lines or not lines[0].strip().isdecimal() or not 1 <= int(lines[0]) <= 10000:
        raise ValueError("single_xyz_geometry_required")
    comment = lines[1] if len(lines) > 1 else ""
    if re.search(r"(?i)\b(?:pbc|lattice)\s*=", comment) and not re.search(
        r'(?i)\bpbc\s*=\s*"(?:F|false)\s+(?:F|false)\s+(?:F|false)"', comment,
    ):
        raise ValueError("nonperiodic_molecule_required")
    if re.search(r"(?i)\bproperties\s*=", comment) and not re.search(
        r"(?i)\bproperties=species:S:1:pos:R:3(?:\s|$)", comment,
    ):
        raise ValueError("ordered_xyz_atom_rows_required")
    coords = [line.split() for line in lines[2:] if line.strip()]
    if len(coords) != int(lines[0]) or any(len(row) != 4 or row[0] not in atomic_numbers for row in coords):
        raise ValueError("ordered_xyz_atom_rows_required")
    numbers = [atomic_numbers[row[0]] for row in coords]
    xyz = [[float(v) for v in row[1:]] for row in coords]
    if (not all(numbers) or not all(math.isfinite(x) for row in xyz for x in row)
            or len(set(map(tuple, xyz))) != len(numbers)):
        raise ValueError("invalid_xyz_geometry")
    return numbers, xyz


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


def _populations(table: list[tuple[int, str, str]], numbers: list[int]) -> tuple[list[float], float]:
    """Bound cumulative rounding by half of each printed last decimal place."""
    from ase.data import chemical_symbols

    if len(table) != len(numbers):
        return [], 0
    values, rounding = [], 0.0
    for j, (i, symbol, raw) in enumerate(table):
        if i != j or symbol != chemical_symbols[numbers[j]]:
            return [], 0
        try:
            value = Decimal(raw.upper().replace("D", "E"))
        except InvalidOperation:
            return [], 0
        if not math.isfinite(float(value)):
            return [], 0
        places = value.as_tuple().exponent
        if isinstance(places, int) and places < 0:
            rounding += 0.5 * 10.0 ** places
        values.append(float(value))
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
    values, rounding = _populations(record["local"], numbers)
    if values:
        review["mulliken_spin"] = values
        residual = abs(math.fsum(values) - (record["state"][1] - 1))
        review["mulliken_spin_residual"] = residual
        if residual > rounding:
            issues.append("local_spin_total_mismatch")
            return review
    if not targets:
        return review
    threshold = options.get("local_spin_threshold")
    if threshold is None or "mulliken_spin" not in review:
        issues.append("local_spin_evidence_or_threshold_missing")
        return review
    signs = {i: 1 if values[i] >= threshold else -1 if values[i] <= -threshold else 0 for i in targets}
    review["site_signs"] = sorted(signs.items())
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
        review["local_state"] = "reversed_spin_axis" if reversed_signs else "rearrangement_suspected"
        issues.append("local_spin_pattern_changed")
    else:
        issues.append("local_spin_pattern_unconfirmed")
    return review


def _distance(numbers: list[int], left: list[list[float]], right: list[list[float]]) -> float:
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
            row["_coordinates"] = coords
            row["rmsd_angstrom"] = distance
            if distance > options["max_rmsd_angstrom"]:
                issues.append("fixed_geometry_mismatch")
            evaluated, xyz = record["evaluated_frame"]
            if evaluated != numbers or (xyz != coords and (
                _distance(numbers, xyz, coords) > options["max_rmsd_angstrom"]
                or _distance(numbers, xyz, positions) > options["max_rmsd_angstrom"]
            )):
                issues.append("energy_geometry_mismatch")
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
        if not spec.get("scan_points") or endpoint.get("point") != spec["scan_points"]:
            issues.append("scan_endpoint_count_unverified")
        elif endpoint.get("energy_hartree") is not None:
            tolerance = spec.get("scan_energy_tolerance_hartree", 0)
            residual = abs(endpoint["energy_hartree"] - record["energy_hartree"])
            row["scan_energy_residual_hartree"] = residual
            if not math.isfinite(tolerance) or residual > tolerance:
                issues.append("scan_endpoint_energy_mismatch")
    try:
        row["electronic_keywords"] = _model(record, options["model"])
    except ValueError as exc:
        issues.append(str(exc))
    row.update(_spin_review(record, targets, numbers, options, issues))
    if "checkpoint_evidence" in spec and not issues:
        try:
            row["binding"] = _bind_checkpoint(sources.root, spec, record, options)
            issues.extend(row["binding"]["blockers"])
        except (OSError, ValueError, OverflowError) as exc:
            issues.append(_input_issue(exc))
    return row


def _bind_checkpoint(root: Path, spec: JsonDict, record: JsonDict, options: JsonDict) -> JsonDict:
    from chem_compute_gaussian.checkpoint_binding import inspect_binding

    if spec["engine"] != "gaussian" or not spec.get("sha256"):
        raise ValueError("checkpoint_requires_pinned_gaussian_log")
    proof = spec["checkpoint_evidence"]
    paths = root / proof["chk_path"], root / proof["fchk_path"], root / spec["path"]
    if any(not p.resolve(strict=True).is_relative_to(root) for p in paths):
        raise ValueError("checkpoint_outside_project")
    expected = dict(
        charge=record["state"][0], multiplicity=record["state"][1], reference=record["reference"],
        basis=record["basis"], log_sha256=spec["sha256"], chk_sha256=proof["chk_sha256"],
        fchk_sha256=proof["fchk_sha256"], energy_tolerance_hartree=proof["energy_tolerance_hartree"],
        max_rmsd_angstrom=options["max_rmsd_angstrom"], spin_tolerance=options.get("spin_tolerance", 0),
    )
    binding, _ = inspect_binding(*paths, segment_index=spec.get("segment_index"), expected=expected, _observed=record)
    return binding


def _input_issue(exc: Exception) -> str:
    if isinstance(exc, (OSError, UnicodeError)):
        return "state_source_unreadable"
    code = str(exc)
    return code if re.fullmatch(r"[a-z][a-z0-9_]+", code) else "invalid_state_record"


def _candidate(
    item: JsonDict, sources: _Sources, geometry: tuple[list[int], list[list[float]]], options: JsonDict,
) -> JsonDict:
    numbers = geometry[0]
    n = sum(numbers) - item["charge"]
    count_check = toolkit.audit_charge_multiplicity({**item, "electron_count": n})
    issues = list(count_check["blockers"])
    sites = item.get("local_spins", [])
    targets = {s["atom"]: s["sign"] for s in sites}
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
            atoms, candidate_positions = _geometry(raw)
            row["geometry_sha256"] = digest
            if atoms != numbers:
                issues.append("ordered_geometry_mismatch")
            else:
                distance = _distance(numbers, geometry[1], candidate_positions)
                row["geometry_rmsd_angstrom"] = distance
                if distance > options["max_rmsd_angstrom"]:
                    issues.append("candidate_geometry_mismatch")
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
            if (candidate_positions is not None and "_coordinates" in result
                    and _distance(numbers, result["_coordinates"], candidate_positions) > options["max_rmsd_angstrom"]):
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
            if not parent.get("checkpoint"):
                issues.append("restart_parent_filename_unconfirmed")
            elif current["restart_file"] != parent["checkpoint"]:
                issues.append("restart_parent_filename_mismatch")
            else:
                row["restart_filename_matches"] = True
        if _distance(numbers, parent["_coordinates"], current["_coordinates"]) > options["max_rmsd_angstrom"]:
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


def _pair(a: JsonDict, b: JsonDict, numbers: list[int], tolerance: float) -> JsonDict:
    pair = {"left": a["id"], "right": b["id"]}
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
    distance = _distance(numbers, first["_coordinates"], second["_coordinates"])
    if distance > tolerance:
        return {**pair, "reason": "pair_geometry_mismatch", "rmsd_angstrom": distance}
    delta = second["energy_hartree"] - first["energy_hartree"]
    if not math.isfinite(delta):
        return {**pair, "reason": "nonfinite_energy_difference"}
    return {**pair, "delta_e_hartree": delta, "rmsd_angstrom": distance}


def compare_states(arguments: JsonDict) -> JsonDict:
    try:
        sources = _Sources(arguments["project_root"])
        raw, digest = sources.read(arguments["geometry_path"], arguments.get("geometry_sha256"), geometry=True)
        geometry = _geometry(raw)
        items = arguments["candidates"]
        if len({item["id"] for item in items}) != len(items):
            raise ValueError("duplicate_state_id")
        if not all(math.isfinite(arguments.get(k, 0)) for k in (
            "spin_tolerance", "local_spin_threshold", "max_rmsd_angstrom",
        )):
            raise ValueError("invalid_state_tolerance")
        rows = [_candidate(item, sources, geometry, arguments) for item in items]
        pairs = [_pair(a, b, geometry[0], arguments["max_rmsd_angstrom"]) for a, b in combinations(rows, 2)]
        for row in rows:
            for key in ("source", "parent"):
                row.get(key, {}).pop("_coordinates", None)
    except (OSError, UnicodeError, OverflowError):
        return toolkit.boundary_payload({"blockers": ["state_input_unreadable"]}, status="BLOCK",
                                        side_effect_level="P0_readonly")
    except ValueError as exc:
        reason = str(exc)
        if not re.fullmatch(r"[a-z][a-z0-9_]+", reason):
            reason = "invalid_state_input"
        return toolkit.boundary_payload({"blockers": [reason]}, status="BLOCK", side_effect_level="P0_readonly")
    ready = sum("delta_e_hartree" in pair for pair in pairs)
    return toolkit.boundary_payload({
        "contract_version": "molecular.electronic_state_review.v1",
        "geometry_sha256": digest, "atom_numbers": geometry[0], "model": arguments["model"],
        "max_rmsd_angstrom": arguments["max_rmsd_angstrom"],
        "spin_tolerance": arguments.get("spin_tolerance"),
        "local_spin_threshold": arguments.get("local_spin_threshold"),
        "candidates": rows, "pairs": pairs, "comparable_pairs": ready,
        "comparison": "fixed_geometry_electronic_energy_right_minus_left",
        "ground_state": None, "distinct_segments_read": len(sources.records),
    }, status="ok" if ready else "review", side_effect_level="P0_readonly",
       evidence_ceiling="printed_fixed_geometry_state_comparison")
