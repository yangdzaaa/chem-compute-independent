"""Bind a Gaussian Opt/Freq → bidirectional IRC log to two optimized minima."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable
from pathlib import Path

from chem_compute_core import molecular_irc

from .irc import _CONSTRAINT_OPTIONS
from .qst import OPTIMIZATION
from .scientific_reader import read_scientific
from .toolkit import JsonDict, reads_checkpoint_guess, uses_checkpoint_geometry

# Narrow the shared readers to the in-memory Gaussian path and mode contracts.
_SourceReader = Callable[[JsonDict, str], JsonDict]
_assess: Callable[[JsonDict, _SourceReader], JsonDict] = molecular_irc.assess_paths
_check_seed: Callable[[JsonDict, str, JsonDict], JsonDict] = molecular_irc.continuation_seed
_Frame = tuple[list[int], list[list[float]]]
_align: Callable[[JsonDict, float, _Frame, list[int], JsonDict, float], JsonDict] = (
    molecular_irc.check_initial_direction
)
_rmsd: Callable[[list[int], list[list[float]], list[list[float]]], float] = molecular_irc._rmsd


def _record(path: Path, raw: bytes, role: str, segment: int | None = None) -> JsonDict:
    result = read_scientific(str(path), raw, segment_index=segment, irc_role=role)
    if not isinstance(result, dict):
        raise ValueError("gaussian_irc_complete_record_required")
    route = result["route"]
    if _CONSTRAINT_OPTIONS.search(route):
        raise ValueError("gaussian_irc_seed_constraints_require_review")
    if role in ("forward", "reverse"):
        if not re.search(r"\birc\b", route, re.I):
            raise ValueError("gaussian_irc_route_required")
    else:
        opts = OPTIMIZATION.findall(route)
        if len(opts) != 1 or not re.search(r"\bfreq\b", route, re.I):
            raise ValueError("gaussian_irc_opt_freq_route_required")
        saddle = re.findall(r"\b(?:ts|qst[23])\b", "".join(opts[0]), re.I)
        if len(saddle) != (1 if role == "transition_state" else 0):
            raise ValueError("gaussian_irc_stationary_role_mismatch")
    return result


def _snapshot(path: Path) -> tuple[bytes, str]:
    if not path.is_file() or path.suffix.lower() not in {".log", ".out"}:
        raise ValueError("gaussian_irc_log_file_required")
    before = path.stat()
    with path.open("rb") as handle:
        data = handle.read(before.st_size + 1)
    after = path.stat()
    if (not before.st_size or len(data) != before.st_size or not os.path.samestat(before, after)
            or before.st_mtime_ns != after.st_mtime_ns or before.st_ctime_ns != after.st_ctime_ns):
        raise ValueError("gaussian_irc_source_changed")
    return data, hashlib.sha256(data).hexdigest()


def verify_linked_irc(path: Path, parsed: JsonDict, settings: JsonDict) -> JsonDict:
    """Require the immediately preceding saddle and both directions in this log."""
    raw, digest = _snapshot(path)
    if digest != parsed["source_sha256"] or digest != settings.get("expected_sha256", digest):
        raise ValueError("gaussian_irc_source_changed")
    index = parsed["log_scope"]["segment_index"]
    if index < 1:
        raise ValueError("gaussian_irc_preceding_saddle_required")
    ts = _record(path, raw, "transition_state", index - 1)
    seed = _check_seed(ts, "transition_state", settings)
    numbers = seed["atomnos"]
    order = list(range(len(numbers)))
    branch = {"path": str(path), "atom_map": order, "segment_index": index, "expected_sha256": digest}
    sources = {role: settings["minima"][role] for role in ("reactant", "product")}
    locations = {role: Path(spec["path"]).resolve() for role, spec in sources.items()}
    if len({path, *locations.values()}) != 3:
        raise ValueError("independent_sources_required")
    sources.update(forward=branch, reverse=branch)
    checkpoint_links: set[str] = set()

    def read(_spec: JsonDict, role: str) -> JsonDict:
        if role in ("forward", "reverse"):
            data = _record(path, raw, role, index)
            parent = data.get("restart_file")
            if not parent and (uses_checkpoint_geometry(data["route"]) or reads_checkpoint_guess(data["route"])):
                parent = data.get("checkpoint")
                if not parent:
                    raise ValueError("gaussian_irc_parent_checkpoint_unconfirmed")
            if parent:
                if not ts.get("checkpoint"):
                    raise ValueError("gaussian_irc_parent_checkpoint_unconfirmed")
                if parent != ts["checkpoint"]:
                    raise ValueError("gaussian_irc_parent_checkpoint_mismatch")
                checkpoint_links.add(parent)
            return {**data, "path": str(path), "sha256": digest}
        source = locations[role]
        contents, identity = _snapshot(source)
        if identity == digest:
            raise ValueError("independent_sources_required")
        data = _record(source, contents, role)
        return {**data, "path": str(source), "sha256": identity}

    params = {**settings, "sources": sources, "check_initial_direction": True}
    params.update({key: seed[key] for key in ("atomnos", "charge", "multiplicity")})
    if not params.get("expected_assignment"):
        raise ValueError("expected_assignment_requires_opposite_endpoints")
    if ts.get("isotope_masses_amu"):
        params["isotope_masses_amu"] = ts["isotope_masses_amu"]
    result = _assess(params, read)
    if result["status"] != "matched":
        raise ValueError(result["blockers"][0])
    frame = ts["frames"][-1]
    distances = {
        role: _rmsd(numbers, frame[1], result["records"][role]["first_angstrom"])
        for role in ("forward", "reverse")
    }
    if max(distances.values()) > params["max_rmsd_angstrom"]:
        raise ValueError("ts_irc_origin_mismatch")
    try:
        vibration = read_scientific(str(path), raw, segment_index=index - 1)
    except (AssertionError, AttributeError, IndexError, StopIteration, ValueError) as exc:
        # Incomplete optimization tables can make cclib stop before vibdisps.
        raise ValueError("printed_imaginary_displacement_unavailable") from exc
    if not isinstance(vibration, dict):
        raise ValueError("printed_imaginary_displacement_unavailable")
    result["mode_alignment"] = _align(
        vibration["data"], min(ts["frequencies_cm1"]), frame, order, result, settings["irc_min_abs_mode_overlap"],
    )
    result["transition_state"] = {
        "sha256": digest, "segment_index": index - 1, "origin_rmsd_angstrom": distances,
        "route": ts["route"], "min_imaginary_cm1": settings["min_imaginary_cm1"],
    }
    if checkpoint_links:
        result["parent_checkpoint"] = next(iter(checkpoint_links))
    return result
