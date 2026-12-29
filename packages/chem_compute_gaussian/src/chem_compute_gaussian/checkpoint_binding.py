"""Join a printed Gaussian job to archived checkpoint receipts, without running Gaussian."""

from __future__ import annotations

import hashlib
import math
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .checkpoint import checkpoint_geometry
from .electronic_state import read_state
from .log_metadata import _route_metadata
from .state_values import explicit_state
from .toolkit import optimization_restart_route, route_keywords

_LIMIT = 64 << 20


def _version(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _compare(
    wave: dict[str, Any], fchk: dict[str, Any], record: dict[str, Any],
    expected: dict[str, Any], result: dict[str, Any], issues: list[str],
) -> None:
    import numpy as np
    from ase.units import Bohr
    from chem_compute_core.molecular_irc import _rmsd, check_spin

    charge, mult = record["state"]
    ref = record["reference"].upper()
    basis = (record["basis"] or "").casefold()
    if [wave["charge"], wave["multiplicity"]] != record["state"]:
        issues.append("checkpoint_state_mismatch")
    if wave["method"].upper() != ref or not basis or wave["basis"].casefold() != basis:
        issues.append("checkpoint_model_mismatch")
    if (not record["electron_count"] or fchk["electrons"] != record["electron_count"]
            or sum(wave["numbers"]) - charge != fchk["electrons"]
            or fchk["alpha_electrons"] is None or fchk["beta_electrons"] is None
            or fchk["alpha_electrons"] - fchk["beta_electrons"] != mult - 1):
        issues.append("checkpoint_electron_count_mismatch")
    if wave["invalid"]:
        issues.append("checkpoint_wavefunction_invalid")
    issues.extend(wave["issues"])
    if not fchk["coordinate_count_matches_atoms"]:
        issues.append("checkpoint_geometry_invalid")
    if fchk["orbital_error"] or not wave["mo_coefficients_complete"]:
        issues.append("checkpoint_orbitals_incomplete")
    if not record["frames"] or not record.get("evaluated_frame"):
        issues.append("checkpoint_log_geometry_missing")
    else:
        numbers = wave["numbers"]
        xyz = wave["positions_bohr"]
        if (len(xyz) != 3 * len(numbers) or not numbers or any(
            frame[0] != numbers for frame in (record["frames"][-1], record["evaluated_frame"])
        )):
            issues.append("checkpoint_atoms_mismatch")
        else:
            coords = [[value * Bohr for value in xyz[i:i + 3]] for i in range(0, len(xyz), 3)]
            align: Callable[[list[int], list[list[float]], list[list[float]]], float] = _rmsd
            last, evaluated = record["frames"][-1][1], record["evaluated_frame"][1]
            try:
                with np.errstate(over="raise", invalid="raise"):
                    residuals = [align(numbers, coords, last)]
                    if last != evaluated:
                        residuals.extend((align(numbers, coords, evaluated), align(numbers, last, evaluated)))
            except (np.linalg.LinAlgError, ArithmeticError):
                residuals = []
            if not residuals or not all(map(math.isfinite, residuals)):
                issues.append("checkpoint_geometry_invalid")
            else:
                result["max_observed_rmsd_angstrom"] = max(residuals)
                fchk["_positions_angstrom"] = coords
                if expected and max(residuals) > expected["max_rmsd_angstrom"]:
                    issues.append("checkpoint_geometry_mismatch")
    if wave["scf_energy_hartree"] is None:
        issues.append("checkpoint_scf_energy_missing")
    else:
        residual = abs(wave["scf_energy_hartree"] - record["energy_hartree"])
        if not math.isfinite(residual):
            raise ValueError("checkpoint_scf_energy_invalid")
        result["energy_residual_hartree"] = residual
        if expected and residual > expected["energy_tolerance_hartree"]:
            issues.append("checkpoint_scf_energy_mismatch")
        # Only the plain HF model has this identity here. Post-HF totals,
        # composite methods and additional energy terms have different scope.
        if (expected and wave["total_energy_hartree"] is not None
                and wave["method"].upper() == ref and ref in {"HF", "RHF", "ROHF", "UHF"}
                and not re.search(r"(?i)\b(?:scrf|empiricaldispersion|counterpoise|oniom|td|cis)\b", record["route"])
                and abs(wave["total_energy_hartree"] - wave["scf_energy_hartree"])
                > expected["energy_tolerance_hartree"]):
            issues.append("checkpoint_hf_total_energy_mismatch")
    if not expected:
        return
    try:
        expected_state = explicit_state(expected)
    except ValueError:
        expected_state = None
    if (expected_state != (charge, mult)
            or expected["reference"].upper() != ref or expected["basis"].casefold() != basis):
        issues.append("checkpoint_expected_state_mismatch")
    if mult > 1 and ref.startswith("R") and not ref.startswith("RO"):
        issues.append("checkpoint_reference_spin_mismatch")
    if mult > 1 or ref.startswith("U"):
        check: Callable[[dict[str, Any], float], dict[str, Any]] = check_spin
        try:
            tolerance = expected["spin_tolerance"]
            check(record, tolerance)
            check({"state": record["state"], "s2": wave["s2_after"], "s2_before": wave["s2"]}, tolerance)
            if any(x < 0 for x in (record["s2_before"], record["s2"], wave["s2"], wave["s2_after"])):
                raise ValueError("negative_spin_squared")
        except ValueError:
            issues.append("checkpoint_spin_missing_or_outside_tolerance")


def inspect_binding(
    chk: Path, fchk: Path, log: Path, *, segment_index: int | None, expected: dict[str, Any],
    _observed: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bind independent pins. Only the internal state reader may supply a parsed snapshot."""
    paths = chk, fchk, log
    before = [_version(p) for p in paths]
    if any(p.is_symlink() or not p.is_file() for p in paths) or len({v[:2] for v in before}) != 3:
        raise ValueError("checkpoint_paths_must_be_distinct_regular_files")
    if expected and any(version[2] == 0 for version in before):
        raise ValueError("checkpoint_empty_file")
    if log.stat().st_size > _LIMIT:
        raise ValueError("checkpoint_log_size_limit")
    if expected and any(type(expected.get(k)) not in (int, float)
                        or not 0 <= expected[k] <= sys.float_info.max for k in (
        "max_rmsd_angstrom", "energy_tolerance_hartree", "spin_tolerance",
    )):
        raise ValueError("checkpoint_invalid_tolerance")
    geometry = checkpoint_geometry(fchk, include_state=True)
    wave = geometry.pop("wavefunction")
    with log.open("rb") as stream:
        raw = stream.read(_LIMIT + 1)
    pins = dict(fchk_sha256=geometry["source_sha256"], log_sha256=hashlib.sha256(raw).hexdigest())
    if expected:
        pins["chk_sha256"] = _digest(chk)
    if not geometry["source_unchanged"] or before != [_version(p) for p in paths] or len(raw) > _LIMIT:
        raise ValueError("checkpoint_sources_changed")
    issues = [k + "_mismatch" for k, digest in pins.items() if expected and expected[k].lower() != digest]
    result: dict[str, Any] = {
        **pins, "verified": False, "restart_identity_verified": False, "blockers": issues,
        "scope": "pinned_files_and_printed_state" if expected else "unverified_sidecar_summary",
        "digests_matched": bool(expected) and not issues,
        "binary_decoded": False, "wavefunction_stability": None,
        "formatted_state": {k: v for k, v in wave.items() if k not in ("numbers", "positions_bohr")},
    }
    if expected and len(set(pins.values())) != 3:
        issues.append("checkpoint_identical_sources")
    restart = expected.get("purpose") == "interrupted_optimization"
    if _observed is not None:
        # Rehash the current file even on a cache hit. A previous in-memory
        # snapshot cannot vouch for the path after another writer replaced it.
        if "log_sha256_mismatch" in issues:
            return result, geometry
        scope = _observed["segment"]
        index = scope["segment_count"] - 1 if segment_index is None else segment_index
        if (not expected or restart or _observed["engine"] != "gaussian"
                or _observed["sha256"] != pins["log_sha256"] or scope["segment_index"] != index):
            raise ValueError("checkpoint_log_snapshot_mismatch")
        record = _observed
    else:
        try:
            record = read_state(raw.decode(errors="replace"), segment_index, for_restart=restart)
        except ValueError as exc:
            reason = str(exc)
            issues.append(reason if reason.startswith("checkpoint_") else "checkpoint_log_segment_unreadable")
            return result, geometry
    result.update(segment=record["segment"], normal_termination=record["normal_termination"],
                  wavefunction_stability=record.get("wavefunction_stability"),
                  failure_class=record["failure_class"],
                  scan_progress=record.get("scan_progress"), optimization_converged=record["optimization_converged"])
    if restart and not record["recovery_only"]:
        issues.append("checkpoint_explicit_optimization_stop_required")
    issues.extend(record["blockers"])
    if "state" not in record:
        return result, geometry
    result.update(charge=record["state"][0], multiplicity=record["state"][1], reference=record["reference"],
                  basis=record["basis"], route=record["route"], role=record["role"],
                  energy_hartree=record["energy_hartree"], checkpoint=record.get("checkpoint"))
    if not record.get("checkpoint"):
        issues.append("checkpoint_log_name_missing")
    elif Path(record["checkpoint"]).name != chk.name:
        issues.append("checkpoint_log_name_mismatch")
    scope = record["segment"]
    if scope["segment_index"] + 1 < scope["segment_count"]:
        # The file currently on disk might have been replaced by a later job.
        for start, line in enumerate(re.finditer(rb"[^\n]*\n|[^\n]+$", raw), 1):
            if start < scope["end_line"]:
                continue
            offset = line.end()
            break
        else:
            offset = len(raw)
        names = re.compile(rb"(?im)^[ \t]*%chk\s*=\s*(\S+)").finditer(raw, offset)
        # Generated frequency steps inherit the parent's checkpoint without
        # repeating Link 0. An independent following job has its own header.
        first_header = re.compile(
            rb"(?im)^[ \t]*(?:(Link1:\s+Proceeding to internal job step)\b|[%#]|Entering Link 1\b|--Link1--)"
        ).search(raw, offset)
        if (first_header and first_header[1]) or any(
            Path(m[1].decode(errors="replace")).name == chk.name for m in names
        ):
            issues.append("checkpoint_overwritten_by_later_segment")
    _compare(wave, geometry, record, expected, result, issues)
    if _observed is None:
        geometry.pop("_positions_angstrom", None)
    result["verified"] = bool(expected) and not issues and not restart
    result["restart_identity_verified"] = bool(restart and not issues)
    return result, geometry


def check_continuation(evidence: dict[str, Any], old: str, route: str, args: dict[str, Any]) -> None:
    """Validate same-state reuse only. A deliberate state change requires a new calculation."""
    route = route_keywords(route)
    info = _route_metadata(route)
    if Path(evidence.get("checkpoint") or "").name != old:
        raise ValueError("verified_parent_checkpoint_required")
    try:
        current = explicit_state({**evidence, **args})
        original = explicit_state(evidence)
    except ValueError as exc:
        raise ValueError("continuation_state_mismatch") from exc
    if current != original:
        raise ValueError("continuation_state_mismatch")
    parent = _route_metadata(evidence["route"])
    if any(field in args and args[field].casefold() != (parent[field] or "").casefold()
           for field in ("method", "basis")):
        raise ValueError("continuation_electronic_model_mismatch")
    if evidence.get("restart_identity_verified"):
        if route.casefold().split() != optimization_restart_route(evidence["route"]).casefold().split():
            raise ValueError("interrupted_optimization_restart_only")
        return
    if not evidence.get("verified") or re.search(r"(?i)\brestart\b", route):
        raise ValueError("interrupted_optimization_parent_required")
    parent_method = parent["method"]
    if ((info["method"] or "").casefold() != (parent_method or "").casefold()
            or (info["basis"] or "").casefold() != evidence["basis"].casefold()):
        raise ValueError("continuation_electronic_model_mismatch")
    solvation = re.compile(r"(?i)\bscrf\s*=?\s*(?:\([^()]*\)|\S+)")
    if solvation.findall(route.casefold()) != solvation.findall(evidence["route"].casefold()):
        raise ValueError("continuation_solvation_mismatch")
    # Keep precision, symmetry and model modifiers intact. Do not silently
    # drop a dispersion correction or change the initial orbital source.
    guess = [key.casefold() for key in info["job_keywords"] if key.lower().startswith("guess")]
    if guess not in (["guess=read"], ["guess=(read)"]):
        raise ValueError("continuation_requires_checkpoint_guess")
    controls = re.compile(
        r"(?i)(?:sp|opt(?:=[^\s]+)?|freq(?:=[^\s]+)?|pop=\w+|"
        r"geom=(?:allcheck|check|checkpoint)|guess=(?:read|\(read\)|mix))"
    )

    def modifiers(data: dict[str, Any]) -> list[str]:
        return sorted(key.casefold() for key in data["job_keywords"] if not controls.fullmatch(key))

    if modifiers(parent) != modifiers(info):
        raise ValueError("continuation_model_modifiers_mismatch")
