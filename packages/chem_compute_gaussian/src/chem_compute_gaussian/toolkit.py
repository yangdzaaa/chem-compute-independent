from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chem_compute_core.file_output import write_new_text
from chem_compute_core.log_stream import scan_text_log

from chem_compute_gaussian.electronic_summary import (
    ENERGY_MARKERS,
    ElectronicSummary,
    route_methods,
)
from chem_compute_gaussian.family_evidence import (
    FamilyEvidenceScanner,
    family_blockers,
)
from chem_compute_gaussian.geometry_convergence import GaussianGeometryScanner
from chem_compute_gaussian.log_metadata import (
    CCLIB_MAXMEM,
    NUMBER_PATTERN,
    GaussianMetadataScanner,
    finite_number,
    frequency_observations,
    frequency_values,
)
from chem_compute_gaussian.log_segments import ENTER_LINK, GaussianLogBoundary

JsonDict = dict[str, Any]

DEFAULT_MAIN_PYTHON = r"B:\Chem_Compute\.venv-main\Scripts\python.exe"

RENDER_KIND_OPTIONS: dict[str, dict[str, Any]] = {
    "input": {},
    "link1": {},
    "sp": {"jobs": ["sp"]},
    "opt": {"jobs": ["opt"]},
    "freq": {"jobs": ["freq"]},
    "opt_freq": {"jobs": ["opt", "freq"]},
    "ts": {"jobs": ["opt=(ts,calcfc,noeigentest)", "freq"]},
    "qst2": {"jobs": ["opt=(qst2,calcfc)"], "needs_sections": 2},
    "qst3": {"jobs": ["opt=(qst3,calcfc)"], "needs_sections": 3},
    "irc": {"jobs": ["irc=calcfc"]},
    "scan_modredundant": {"jobs": ["opt=modredundant"]},
    "td_dft": {"jobs": ["td"]},
    "nmr": {"jobs": ["nmr"]},
    "epr": {"jobs": ["prop=epr"]},
    "counterpoise": {"jobs": ["counterpoise=2"]},
    "oniom": {},
    "genecp": {},
    "nbo": {"jobs": ["pop=nbo"]},
    "stability": {"jobs": ["stable=opt"]},
}

GATE_EXPECTATIONS: dict[str, dict[str, Any]] = {
    "single_point": {"require_normal": True, "require_energy": True},
    "minimum": {
        "require_normal": True,
        "require_energy": True,
        "require_optimization": True,
        "require_stationary_point": True,
        "imaginary": 0,
    },
    "transition_state": {"require_normal": True, "require_energy": True, "imaginary": 1},
    "qst": {"require_normal": True, "require_energy": True, "imaginary": 1},
    "irc": {"require_normal": True, "require_energy": True},
    "scan": {"require_normal": True, "require_energy": True},
    "open_shell": {"require_normal": True, "require_energy": True},
    "tddft": {"require_normal": True},
    "nmr": {"require_normal": True},
    "counterpoise": {"require_normal": True, "require_energy": True},
    "oniom": {"require_normal": True, "require_energy": True},
    "thermochemistry": {
        "require_normal": True,
        "require_freq": True,
        "require_optimization": True,
        "require_stationary_point": True,
        "require_thermochemistry": True,
        "require_conditions": True,
    },
}


@dataclass(frozen=True)
class RenderedInput:
    text: str
    route: str
    title: str


def boundary_payload(
    payload: JsonDict,
    *,
    status: str,
    scheduler_completed: bool | None = None,
    gaussian_normal_termination: bool | None = None,
    scientific_gate_status: str = "unknown",
    publication_ready: bool = False,
    side_effect_level: str = "P1_local_file_write",
    evidence_ceiling: str = "developer_tool_gaussian_only",
) -> JsonDict:
    base: JsonDict = {
        "status": status,
        "scheduler_completed": scheduler_completed,
        "gaussian_normal_termination": gaussian_normal_termination,
        "scientific_gate_status": scientific_gate_status,
        "evidence_ceiling": evidence_ceiling,
        "publication_ready": publication_ready,
        "can_promote_to_success": False,
        "can_promote_to_claim_evidence": False,
        "side_effect_level": side_effect_level,
        "warnings": [],
        "blockers": [],
        "input_refs": [],
        "output_refs": [],
        "provenance": {
            "engine": "chem_compute_gaussian.toolkit",
            "boundary": "tool result only; product evidence/gate remains authoritative",
        },
    }
    base.update(payload)
    base.setdefault("warnings", [])
    base.setdefault("blockers", [])
    base.setdefault("input_refs", [])
    base.setdefault("output_refs", [])
    base.setdefault("provenance", {})
    base["can_promote_to_success"] = False
    base["can_promote_to_claim_evidence"] = False
    base.setdefault("evidence_ceiling", evidence_ceiling)
    base["publication_ready"] = publication_ready
    return base


def route_for_kind(kind: str, arguments: JsonDict) -> str:
    explicit = _optional_string(arguments.get("route"))
    if explicit:
        return explicit if explicit.startswith("#") else f"# {explicit}"
    if kind == "oniom":
        raise ValueError("gaussian_oniom_layer_methods_required")
    method = _optional_string(arguments.get("method")) or "B3LYP"
    basis = _optional_string(arguments.get("basis")) or "6-31G(d)"
    options = RENDER_KIND_OPTIONS.get(kind, {})
    jobs = [str(item) for item in arguments.get("job_keywords") or options.get("jobs") or []]
    if kind == "genecp":
        if arguments.get("basis") and basis.lower() != "genecp":
            raise ValueError("gaussian_genecp_conflicting_basis")
        basis = "GenECP"
    if kind == "nbo" and arguments.get("nbo_block") and not arguments.get("job_keywords"):
        jobs = ["pop=nboread"]
    suffix = _optional_string(arguments.get("basis_suffix")) or _optional_string(
        options.get("suffix")
    )
    method_basis = f"{method}/{basis}{' ' + suffix if suffix else ''}"
    route_parts = [*jobs, method_basis]
    extra = _optional_string(arguments.get("extra_route"))
    if extra:
        route_parts.append(extra)
    return "# " + " ".join(route_parts).strip()


def route_length_unit(route: str) -> tuple[str, float]:
    """Return the Cartesian input unit and angstrom per unit."""
    settings = re.findall(r"\bunits\s*(?:=?\s*\(([^)]*)\)|=\s*([a-z]+))", route, re.I)
    if settings:
        setting = " ".join(group or single for group, single in settings).lower()
        bohr = re.search(r"\b(?:au|bohrs?)\b", setting)
        ang = re.search(r"\b(?:ang|angstroms?)\b", setting)
        if bohr and ang:
            raise ValueError("gaussian_conflicting_coordinate_units")
        if bohr:
            from ase.units import Bohr

            return "bohr", Bohr
        if not ang and not re.search(r"\b(?:deg|rad|degrees?|radians?)\b", setting):
            raise ValueError("gaussian_coordinate_units_not_supported")
    return "angstrom", 1.0


def candidate_length_factor(route: str) -> float:
    if (
        not route.strip().lstrip("#").strip()
        or "\n" in route or "\r" in route
        or checkpoint_geometry_mode(route)
        or re.search(r"\bguess\s*=?\s*(?:\([^()]*\bread\b|read\b)", route, re.I)
    ):
        raise ValueError("conformer_single_cartesian_route_required")
    return route_length_unit(route)[1]


def render_gaussian_input(kind: str, arguments: JsonDict) -> RenderedInput:
    if kind in {"checkpoint_restart", "checkpoint_freq", "checkpoint_population"}:
        return render_checkpoint_input(kind, arguments)

    if "raw_text" in arguments and _optional_string(arguments.get("raw_text")):
        text = str(arguments["raw_text"])
        return RenderedInput(text=text if text.endswith("\n") else text + "\n", route="", title="")

    if kind == "link1":
        sections = [section.strip() for section in arguments.get("sections") or []]
        if len(sections) < 2 or any(not s or LINK1_SEPARATOR.search(s) for s in sections):
            raise ValueError("gaussian_link1_requires_separate_complete_steps")
        body = "\n\n--Link1--\n".join(sections) + "\n\n"
        # The sections supply their own methods. Do not invent a default route.
        return RenderedInput(text=body, route="", title="")

    if arguments.get("sections") and kind not in {"qst2", "qst3"}:
        return render_gaussian_input("link1", {"sections": arguments["sections"]})
    route = route_for_kind(kind, arguments)
    title = _optional_string(arguments.get("title")) or f"Chem Compute Gaussian {kind}"
    charge = int(arguments.get("charge") or 0)
    multiplicity = int(arguments.get("multiplicity", 1))
    if multiplicity < 1:
        raise ValueError("invalid_multiplicity")
    coordinates = str(arguments.get("coordinates") or "").strip()
    # molecular_candidates supplies Cartesian angstroms. Direct GJF authors
    # already supply values in the units specified on their route.
    if "candidate_id" in arguments:
        factor = candidate_length_factor(route)
        if factor != 1.0:
            coordinates = "\n".join(
                f"{symbol} {float(x)/factor:.12f} {float(y)/factor:.12f} {float(z)/factor:.12f}"
                for symbol, x, y, z in (line.split() for line in coordinates.splitlines())
            )
    coordinates = _cartesian_decimals(coordinates)
    if kind == "oniom" and (layers := arguments.get("oniom_layers")):
        labels = layers.splitlines() if isinstance(layers, str) else layers
        rows = coordinates.splitlines()
        if len(labels) != len(rows) or any(not isinstance(label, str) for label in labels):
            raise ValueError("gaussian_oniom_one_layer_label_per_atom_required")
        coordinates = "\n".join(
            f"{row.rstrip()} {label.strip()}" for row, label in zip(rows, labels, strict=True)
        )
    if kind == "genecp" and not (
        arguments.get("basis_block") and arguments.get("ecp_block")
        and re.search(r"\bgenecp\b", route, re.I)
        and str(arguments["basis_block"]).rstrip().endswith(("****", "++++"))
    ):
        raise ValueError("gaussian_genecp_requires_basis_and_ecp_blocks")
    if kind == "nbo" and arguments.get("nbo_block") and not re.search(r"\bnbo(?:6|7)?read\b", route, re.I):
        raise ValueError("gaussian_nbo_block_requires_nboread")
    geometry_mode = checkpoint_geometry_mode(route)
    if not coordinates and not geometry_mode:
        raise ValueError("coordinates are required unless raw_text is supplied")

    header: list[str] = []
    if checkpoint := _optional_string(arguments.get("checkpoint")):
        header.append(f"%chk={checkpoint}")
    if memory := _optional_string(arguments.get("memory")):
        header.append(f"%mem={memory}")
    if nproc := arguments.get("nprocshared"):
        header.append(f"%nprocshared={int(nproc)}")

    sections = [str(section).strip() for section in arguments.get("sections") or []]
    lines = [*header, route, ""]
    if kind in {"qst2","qst3"}:
        from .qst import mapped_sections
        blocks = mapped_sections(
            kind, coordinates, [_cartesian_decimals(section) for section in sections], arguments.get("atom_maps"),
            arguments.get("charge", 0), arguments.get("multiplicity", 1), route,
        )
        for name,block in zip([title,"Product","Transition state guess"],blocks,strict=False):
            lines.extend([name,"",f"{charge} {multiplicity}",block,""])
        for key in ("basis_block","ecp_block"):
            if arguments.get(key):
                lines.extend([str(arguments[key]).strip(),""])
        return RenderedInput(text="\n".join(lines)+"\n",route=route,title=title)
    if geometry_mode:
        if coordinates:
            raise ValueError("checkpoint_geometry_conflicts_with_coordinates")
        title = _checkpoint_state(lines, geometry_mode, arguments)
    else:
        state = f"{charge} {multiplicity}"
        if kind == "counterpoise":
            for fragment in arguments.get("fragment_states", []):
                state += f" {fragment['charge']} {fragment['multiplicity']}"
        lines.extend([title, "", state])
        lines.extend(coordinates.splitlines())
        lines.append("")

    extras = []
    for key in ["modredundant", "basis_block", "ecp_block", "oniom_layers", "nbo_block"]:
        if key == "oniom_layers" and kind == "oniom":
            continue
        value = _render_extra_block(arguments.get(key))
        if value:
            extras.append(value)
    for extra in extras:
        lines.extend([extra.strip(), ""])
    return RenderedInput(text="\n".join(lines).rstrip() + "\n\n", route=route, title=title)


def checkpoint_geometry_mode(route: str) -> str | None:
    match = re.search(r"\bgeom\s*=\s*\(?\s*(allcheck|check(?:point)?)\b", route, re.I)
    return match[1].lower().removesuffix("point") if match else None


def checkpoint_basename(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.chk", name, re.I))


def render_checkpoint_input(kind: str, arguments: JsonDict) -> RenderedInput:
    if any(arguments.get(key) for key in (
        "raw_text", "sections", "coordinates", "basis_block", "ecp_block", "extra_route",
        "modredundant", "basis_suffix", "oniom_layers", "nbo_block",
    )):
        raise ValueError("checkpoint_renderer_supports_one_route_and_checkpoint_geometry")
    previous = _optional_string(arguments.get("old_checkpoint"))
    checkpoint = _optional_string(arguments.get("checkpoint"))
    if not (
        previous and checkpoint and checkpoint_basename(previous) and checkpoint_basename(checkpoint)
    ):
        raise ValueError("distinct_task_local_old_checkpoint_and_checkpoint_required")
    if previous.casefold() == checkpoint.casefold():
        raise ValueError("checkpoint_must_differ_from_old_checkpoint")

    route = _optional_string(arguments.get("route"))
    if not route:
        if kind == "checkpoint_restart":
            route = "#p Opt=Restart Geom=AllCheck Guess=Read"
        else:
            method = _optional_string(arguments.get("method"))
            basis = _optional_string(arguments.get("basis"))
            if not method or not basis:
                raise ValueError("explicit_checkpoint_method_and_basis_or_route_required")
            keyword = "Freq" if kind == "checkpoint_freq" else "Pop=Full"
            route = f"#p {method}/{basis} {keyword} Geom=AllCheck Guess=Read"
    mode = checkpoint_geometry_mode(route)
    if not mode or not route.startswith("#") or "\n" in route or "\r" in route:
        raise ValueError("single_gaussian_checkpoint_route_required")

    lines = [f"%oldchk={previous}", f"%chk={checkpoint}"]
    if memory := _optional_string(arguments.get("memory")):
        if not re.fullmatch(r"[1-9]\d*[KMGT]B", memory, re.I):
            raise ValueError("gaussian_memory_requires_byte_unit")
        lines.append(f"%mem={memory}")
    if nproc := arguments.get("nprocshared"):
        lines.append(f"%nprocshared={nproc}")
    lines.extend([route, ""])

    title = _checkpoint_state(lines, mode, arguments)
    return RenderedInput(text="\n".join(lines) + "\n", route=route, title=title)


def _checkpoint_state(lines: list[str], mode: str, arguments: JsonDict) -> str:
    title = ""
    if mode == "check":
        charge, multiplicity = arguments.get("charge"), arguments.get("multiplicity")
        if type(charge) is not int or type(multiplicity) is not int or multiplicity < 1:
            raise ValueError("geom_check_requires_explicit_charge_and_multiplicity")
        title = _optional_string(arguments.get("title")) or "Chem Compute checkpoint continuation"
        if "\n" in title or "\r" in title:
            raise ValueError("single_gaussian_checkpoint_title_required")
        lines.extend([title, "", f"{charge} {multiplicity}", ""])
    elif arguments.get("charge") is not None or arguments.get("multiplicity") is not None:
        raise ValueError("geom_allcheck_inherits_charge_and_multiplicity")
    return title


def write_gaussian_input(kind: str, arguments: JsonDict) -> JsonDict:
    output_path = Path(str(arguments["output_path"])).absolute()
    rendered = render_gaussian_input(kind, arguments)
    if kind in {"link1", "counterpoise", "oniom", "qst2", "qst3"}:
        audit_kind = "qst_atom_order" if kind.startswith("qst") else kind
        audit = audit_input_text({"text": rendered.text}, kind=audit_kind)
        if audit["blockers"]:
            return audit
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_new_text(output_path, rendered.text, encoding="utf-8")
    route_audit = audit_route({"route": rendered.route}) if rendered.route else {}
    return boundary_payload(
        {
            "path": str(output_path),
            "bytes": output_path.stat().st_size,
            "kind": kind,
            "route": rendered.route,
            "title": rendered.title,
            "route_audit": route_audit,
            "output_refs": [str(output_path)],
        },
        status="ok",
        side_effect_level="P1_local_file_write",
    )


def _render_extra_block(value: Any) -> str | None:
    if isinstance(value, list):
        lines: list[str] = []
        for item in value:
            if isinstance(item, dict):
                lines.append(" ".join(f"{key}={val}" for key, val in item.items()))
            else:
                lines.append(str(item))
        text = "\n".join(line.strip() for line in lines if line.strip())
        return text or None
    return _optional_string(value)


def audit_route(arguments: JsonDict) -> JsonDict:
    route = str(arguments.get("route") or "").strip()
    blockers: list[str] = []
    if not route and (arguments.get("text") or arguments.get("path")):
        audit = audit_input_text(arguments)
        if audit["section_count"] != 1 or len(audit["route_lines"]) > 1:
            blockers.append("gaussian_route_requires_single_step")
        elif audit["route_lines"]:
            route = audit["route_lines"][0]
    normalized = route if route.startswith("#") else f"# {route}" if route else ""
    lower = normalized.lower()
    warnings: list[str] = []
    if not normalized and not blockers:
        blockers.append("route_missing")
    if "/" not in normalized and "gen" not in lower and "oniom" not in lower:
        warnings.append("route_lacks_explicit_basis_separator")
    if not any(token in lower for token in ["opt", "freq", "sp", "irc", "td", "nmr", "epr"]):
        warnings.append("route_lacks_obvious_job_type")
    has_checkpoint_geometry = bool(
        re.search(r"\bgeom\s*=\s*(?:\(\s*)?(?:allcheck|check|checkpoint)\b", lower)
    )
    if "guess=read" in lower and not has_checkpoint_geometry:
        warnings.append("guess_read_without_geom_check")
    return boundary_payload(
        {"route": normalized, "warnings": warnings, "blockers": blockers,
         "electronic_model_request": route_methods(normalized)},
        status="PASS" if not blockers else "BLOCK",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


LINK1_SEPARATOR = re.compile(r"^[ \t]*--Link1--[ \t]*\r?(?:\n|$)", re.I | re.M)


def audit_input_text(arguments: JsonDict, *, kind: str = "input") -> JsonDict:
    text = _load_text_from_args(arguments)
    lower = text.lower()
    warnings: list[str] = []
    blockers: list[str] = []
    sections = LINK1_SEPARATOR.split(text)
    details = {}
    if kind == "link1" and len(sections) < 2:
        blockers.append("gaussian_link1_requires_separate_complete_steps")
    if len(sections) > 1:
        steps = []
        previous = None
        for index, section in enumerate(sections):
            step = audit_input_text({"text": section})
            if kind == "link1":
                issues = list(step["blockers"])
                if len(step["route_lines"]) != 1:
                    issues.append("gaussian_link1_requires_one_route_per_step")
                route = " ".join(step["route_lines"])
                names = re.findall(r"(?im)^[ \t]*%chk[ \t]*=[ \t]*(\S+)", section)
                name = names[0] if len(names) == 1 else None
                if names and (not name or not checkpoint_basename(name)):
                    issues.append("gaussian_link1_invalid_checkpoint")
                if re.search(r"(?im)^[ \t]*%oldchk\b", section):
                    issues.append("gaussian_link1_external_checkpoint_requires_specialized_path")
                reads_checkpoint = checkpoint_geometry_mode(route) or re.search(
                    r"\bguess\s*=\s*\(?\s*read\b", route, re.I
                )
                if reads_checkpoint and (not previous or previous != name):
                    issues.append("gaussian_link1_checkpoint_not_produced_by_previous_step")
                previous = name
                steps.append({"index": index, "checkpoint": name, "blockers": issues})
                blockers.extend(issues)
            blockers.extend(step["blockers"])
            warnings.extend(step["warnings"])
            if not re.search(r"\n[ \t]*\r?\n[ \t]*\Z", section):
                blockers.append("gaussian_link1_step_missing_blank_line")
        if kind == "link1":
            details["link1_steps"] = steps
        warnings = list(dict.fromkeys(warnings))
        blockers = list(dict.fromkeys(blockers))
    route_lines = []
    for section in sections:
        lines = iter(section.splitlines())
        for line in lines:
            if line.strip().startswith("#"):
                route = [line.strip()]
                for continuation in lines:
                    if not continuation.strip():
                        break
                    route.append(continuation.strip())
                route_lines.append(" ".join(route))
    checkpoint_geometry = uses_checkpoint_geometry(lower)
    checkpoint_charge_multiplicity = checkpoint_geometry_mode(" ".join(route_lines)) == "allcheck"
    if not route_lines and len(sections) == 1:
        blockers.append("route_missing")
    multi_state = re.search(r"\b(?:counterpoise|oniom)\b", " ".join(route_lines), re.I)
    state_pattern = (r"^[ \t]*[+-]?\d+[ \t,]+\d+(?:[ \t,]+[+-]?\d+[ \t,]+\d+)*[ \t\r]*$"
                     if multi_state else r"^[ \t]*[+-]?\d+[ \t]+\d+[ \t\r]*$")
    if len(sections) == 1 and not checkpoint_charge_multiplicity and not re.search(
        state_pattern, text, flags=re.MULTILINE
    ):
        blockers.append("charge_multiplicity_missing")
    if len(sections) == 1 and not checkpoint_geometry:
        lines = text.splitlines()
        charge_index = cartesian_charge_index(lines)
        if charge_index is not None:
            for row in lines[charge_index + 1:]:
                if not row.strip():
                    break
                fields = row.split()
                if len(fields) == 4 and any(token_is_int(val) for val in fields[2:]):
                    warnings.append("gaussian_cartesian_trailing_coordinate_requires_float")
                    break
    if kind in {"counterpoise", "oniom", "qst_atom_order"}:
        from .specialized_input import audit_specialized

        try:
            details.update(audit_specialized(kind, text, route_lines))
        except ValueError as exc:
            blockers.append(str(exc))
    if "counterpoise" in lower and "fragment" not in lower:
        warnings.append("counterpoise_fragment_labels_not_detected")
    if "oniom" in lower and not re.search(r"\b[HLM]\b", text):
        warnings.append("oniom_layer_markers_not_detected")
    modredundant_findings = audit_modredundant_scan_lines(text)
    if modredundant_findings:
        blockers.append("modredundant_scan_initial_value_missing")
    return boundary_payload(
        {
            "route_lines": route_lines,
            **details,
            "section_count": len(sections),
            "electronic_model_requests": [route_methods(route) for route in route_lines],
            "warnings": warnings,
            "blockers": blockers,
            "modredundant_findings": modredundant_findings,
            "checkpoint_geometry": checkpoint_geometry,
            "checkpoint_charge_multiplicity": checkpoint_charge_multiplicity,
            "input_refs": [str(arguments["path"])] if arguments.get("path") else [],
        },
        status="ok" if not blockers else "BLOCK",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


def audit_charge_multiplicity(arguments: JsonDict) -> JsonDict:
    charge = int(arguments.get("charge") or 0)
    multiplicity = int(arguments.get("multiplicity", 1))
    electron_count = arguments.get("electron_count")
    warnings: list[str] = []
    blockers: list[str] = []
    if multiplicity < 1:
        blockers.append("invalid_multiplicity")
    if electron_count is not None:
        parity = (int(electron_count) - charge) % 2
        if (multiplicity % 2) == parity:
            warnings.append("charge_multiplicity_parity_unusual")
    return boundary_payload(
        {
            "charge": charge,
            "multiplicity": multiplicity,
            "warnings": warnings,
            "blockers": blockers,
        },
        status="PASS" if not blockers else "BLOCK",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


def _parse_gaussian_segment(text: str, *, source: str | None = None) -> JsonDict:
    lower = text.lower()
    scf_records = re.findall(r"^[ \t]*SCF Done:([^\r\n]*)", text, re.M)
    scf_values = []
    for record in scf_records:
        energy = re.match(rf"\s+E\([^)]+\)\s+=\s*({NUMBER_PATTERN})(?=\s|$)", record)
        scf_values.append(finite_number(energy[1]) if energy else None)
    freq_values, invalid_frequency_count = frequency_observations(text)
    errors = _error_markers(text)
    failure_context = gaussian_failure_context(text)
    spin_diagnostics = parse_spin_diagnostics(text)
    normal_termination = bool(re.search(r"(?m)^[ \t]*normal termination of gaussian\b", lower))
    error_termination = bool(re.search(r"(?m)^[ \t]*error termination\b", lower))
    if normal_termination and not error_termination:
        errors = {"failure_class": "none", "markers": []}
    parsed: JsonDict = {
        "source": source,
        "normal_termination": normal_termination,
        "error_termination": error_termination,
        "last_scf_energy_hartree": scf_values[-1] if scf_values else None,
        "scf_energy_count": len(scf_records),
        "frequency_count": len(freq_values),
        "invalid_frequency_count": invalid_frequency_count,
        "frequencies_cm1": freq_values[-12:],
        "imaginary_frequency_count": sum(1 for value in freq_values if value < 0),
        "optimization_completed": "optimization completed" in lower,
        "stationary_point_found": "stationary point found" in lower,
        "error_markers": errors["markers"],
        "failure_class": errors["failure_class"],
        "last_entered_link": None,
        "spin_diagnostics": spin_diagnostics,
        "job_type": infer_gaussian_job_type(lower),
        "wavefunction_stability": parse_wavefunction_stability(lower),
        **failure_context,
    }
    return parsed


class GaussianLogScanner:
    """Current-step observations and bounded history; no inherited scientific values."""

    def __init__(self, *, source: str | None = None, all_frequencies: bool = False) -> None:
        self.source = source
        self.all_frequencies = all_frequencies
        self.boundary = GaussianLogBoundary()
        self.history: list[JsonDict] = []
        self.history_truncated = False
        self.route_history: list[JsonDict] = []
        self.route_history_truncated = False
        self._reset()

    def _reset(self) -> None:
        self.parsed = _parse_gaussian_segment("", source=self.source)
        self.metadata = GaussianMetadataScanner()
        self.family = FamilyEvidenceScanner()
        self.electronic = ElectronicSummary()
        self.geometry = GaussianGeometryScanner(start_line=self.boundary.start_line)

    def _archive(self, *, end_line: int) -> None:
        current = self._current_result()
        self.history.append(
            {
                "segment_index": self.boundary.segment_count - 2,
                "start_line": self._start_line,
                "end_line": end_line,
                "geometry_convergence": {
                    key: current["geometry_convergence"][key] for key in ("latest", "table_count")
                },
                **{
                    key: current[key]
                    for key in (
                        "normal_termination",
                        "error_termination",
                        "last_scf_energy_hartree",
                        "frequency_count",
                        "imaginary_frequency_count",
                        "optimization_completed",
                        "route_metadata",
                    )
                },
            }
        )
        if len(self.history) > 64:
            del self.history[0]
            self.history_truncated = True
        self.route_history += current["route_history"]
        self.route_history_truncated |= current["route_history_truncated"]
        if len(self.route_history) > 64:
            self.route_history = self.route_history[-64:]
            self.route_history_truncated = True
        self._reset()

    def consume(self, text: str) -> None:
        # Shared file reader supplies complete lines, including the last partial line.
        start = offset = 0
        self._start_line = self.boundary.start_line
        for line in text.splitlines(keepends=True):
            if self.boundary.consume_line(line):
                self._consume_part(text[start:offset])
                start = offset
                self._archive(end_line=self.boundary.line_number - 1)
                self._start_line = self.boundary.start_line
            self.electronic.consume(line)
            offset += len(line)
        self._consume_part(text[start:])

    def consume_scoped(self, text: str) -> None:
        """Consume a segment already delimited by the progress reader."""
        lines = text.splitlines(keepends=True)
        self.boundary.line_number += len(lines)
        if self.electronic.section or self.electronic.terminated or any(
            marker in text for marker in (
                "#", "SCF Done:", *ENERGY_MARKERS, "Summary of Natural Population Analysis",
                "Wiberg bond index matrix", "Normal termination of Gaussian",
            )
        ):
            for line in lines:
                self.electronic.consume(line)
        self._consume_part(text)

    def _consume_part(self, text: str) -> None:
        if not text:
            return
        self.metadata.consume(text)
        self.family.consume(text)
        self.geometry.consume(text)
        part = _parse_gaussian_segment(text, source=self.source)
        parsed = self.parsed
        for match in ENTER_LINK.finditer(text):
            parsed["last_entered_link"] = match[1].lower()
        for key in (
            "normal_termination",
            "error_termination",
            "optimization_completed",
            "stationary_point_found",
        ):
            parsed[key] |= part[key]
        for key in (
            "scf_energy_count",
            "frequency_count",
            "imaginary_frequency_count",
            "invalid_frequency_count",
        ):
            parsed[key] += part[key]
        if part["scf_energy_count"]:
            parsed["last_scf_energy_hartree"] = part["last_scf_energy_hartree"]
        frequencies = frequency_values(text) if self.all_frequencies else part["frequencies_cm1"]
        parsed["frequencies_cm1"] += frequencies
        if not self.all_frequencies:
            parsed["frequencies_cm1"] = parsed["frequencies_cm1"][-12:]
        parsed["error_markers"] = sorted(set(parsed["error_markers"] + part["error_markers"]))
        # A generic exit line can occur in a later read buffer than the cause.
        if part["failure_class"] != "none" and (
            part["failure_class"] not in {"link9999", "error_termination"}
            or parsed["failure_class"] in {"none", "error_termination"}
        ):
            parsed["failure_class"] = part["failure_class"]
        priorities = {None: 0, "optimization": 1, "frequency": 2, "stability": 3}
        if priorities[part["job_type"]] > priorities[parsed["job_type"]]:
            parsed["job_type"] = part["job_type"]
        for key in (
            "failure_stage",
            "failure_link",
            "error_link",
            "offending_token",
            "suggested_fix",
        ):
            if part.get(key) is not None:
                parsed[key] = part[key]
        if (
            part["spin_diagnostics"].get("available") or _SPIN_LINE.search(text)
            or 0 < part["scf_energy_count"] < parsed["scf_energy_count"]
        ):
            parsed["spin_diagnostics"] = part["spin_diagnostics"]
        if part["wavefunction_stability"].get("checked"):
            parsed["wavefunction_stability"] = part["wavefunction_stability"]

    def _current_result(self) -> JsonDict:
        current = dict(self.parsed)
        current.update(self.metadata.result())
        current["family_evidence"] = self.family.result()
        current["printed_electronic"] = self.electronic.result()
        if self.electronic.results_after_termination or self.electronic.post_termination_energy:
            current["results_after_termination"] = True
        current["geometry_convergence"] = self.geometry.result()
        if current.get("results_after_termination") and not current["error_termination"]:
            current.update(failure_class="partial_log", error_markers=["results_after_termination"])
        elif current["normal_termination"] and not current["error_termination"]:
            current.update(failure_class="none", error_markers=[])
        elif current["failure_class"] == "none":
            # A live job and a stopped writer can have identical final bytes.
            # Do not infer a failed Link or an SCF failure from missing termination.
            current.update(failure_class="partial_log", error_markers=["termination_missing"])
        return current

    def result(self) -> JsonDict:
        current = self._current_result()
        routes = self.route_history + current["route_history"]
        current["route_history"] = routes[-64:]
        current["route_history_truncated"] |= self.route_history_truncated or len(routes) > 64
        current["log_scope"] = {
            "policy": "current_segment_only",
            "segment_count": self.boundary.segment_count,
            "segment_index": self.boundary.segment_count - 1,
            "start_line": self.boundary.start_line,
            "end_line": self.boundary.line_number,
            "history": list(self.history),
            "history_truncated": self.history_truncated,
        }
        return current


def parse_gaussian_text(text: str, *, source: str | None = None) -> JsonDict:
    scanner = GaussianLogScanner(source=source)
    scanner.consume(text)
    return scanner.result()


def _clean_termination(parsed: JsonDict) -> bool:
    return (
        parsed.get("normal_termination") is True
        and not parsed.get("error_termination")
        and not parsed.get("results_after_termination")
        and not (parsed.get("printed_electronic") or {}).get("correlated_after_termination")
        and not parsed.get("truncated")
        and parsed.get("source_unchanged", True) is True
        and parsed.get("failure_class") != "partial_log"
    )


def parse_gaussian_file(arguments: JsonDict, *, kind: str = "generic") -> JsonDict:
    path = Path(str(arguments["path"])).resolve()
    limit = int(arguments.get("max_bytes", 4_000_000))
    if kind == "fchk":
        return _parse_fchk(path, arguments, limit)
    scanner = GaussianLogScanner(source=str(path))
    readback = scan_text_log(path, scanner.consume, buffer_bytes=limit, contents=arguments.get("_source_bytes"))
    parsed = scanner.result()
    parsed.update(readback)
    cclib_data = (
        parse_with_cclib_bridge(
            path,
            arguments,
            segment_start_line=parsed["log_scope"]["start_line"],
            source_sha256=parsed["source_sha256"],
        )
        if arguments.get("use_cclib", True)
        else {}
    )
    if cclib_data:
        parsed["cclib_status"] = {
            "status": cclib_data.get("status"),
            "version": cclib_data.get("version"),
            "blockers": cclib_data.get("blockers", []),
            "python": cclib_data.get("python"),
            "segment_start_line": parsed["log_scope"]["start_line"],
        }
    if "cclib_source_changed" in cclib_data.get("blockers", []):
        parsed.update(source_unchanged=False, truncated=True)
    if cclib_data.get("status") == "ok":
        parsed["cclib"] = cclib_data.get("data", {})
    from chem_compute_gaussian.spectroscopy import build_infrared_spectrum

    cclib = parsed.get("cclib", {})
    parsed["ir_spectrum"] = build_infrared_spectrum(
        cclib.get("vibrations", cclib),
        source_sha256=parsed["source_sha256"],
        segment_index=parsed["log_scope"]["segment_index"],
    )
    return boundary_payload(
        {"kind": kind, "path": str(path), "parsed": parsed, "input_refs": [str(path)]},
        status="ok",
        gaussian_normal_termination=_clean_termination(parsed),
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


def _parse_fchk(path: Path, arguments: JsonDict, limit: int) -> JsonDict:
    from .checkpoint import checkpoint_frontier, checkpoint_geometry

    geometry = checkpoint_geometry(path, buffer_bytes=limit)
    parsed = {"source_sha256": geometry["source_sha256"], "geometry": geometry}
    blockers = []
    if not geometry["coordinate_count_matches_atoms"]:
        blockers.append("fchk_geometry_missing_or_incomplete")
    elif geometry["orbital_error"]:
        blockers.append(geometry["orbital_error"])
    elif not arguments.get("use_cclib", True):
        blockers.append("fchk_requires_cclib")
    else:
        receipt = parse_with_cclib_bridge(
            path, arguments, segment_start_line=1, source_sha256=geometry["source_sha256"],
            formatted_checkpoint=True,
        )
        parsed["cclib_status"] = {key: receipt.get(key) for key in ("status", "version", "blockers")}
        if receipt.get("status") != "ok":
            blockers.extend(receipt.get("blockers") or ["fchk_cclib_parse_failed"])
        else:
            data = receipt["data"]
            parsed["cclib"] = summarize_cclib_data(data)
            if len(data.get("atomnos", [])) != geometry["atom_count"] or not data.get("geometry_xyz"):
                blockers.append("fchk_atom_geometry_mismatch")
            else:
                try:
                    parsed["frontier"] = checkpoint_frontier(data, geometry)
                    parsed["cclib"]["homos"] = data["homos"]
                except ValueError as exc:
                    blockers.append(str(exc))
    return boundary_payload(
        {"kind": "fchk", "path": str(path), "parsed": parsed, "input_refs": [str(path)],
         "blockers": blockers},
        status="BLOCK" if blockers else "ok",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


def parse_with_cclib_bridge(
    path: Path,
    arguments: JsonDict | None = None,
    *,
    segment_start_line: int | None = None,
    source_sha256: str | None = None,
    formatted_checkpoint: bool = False,
) -> JsonDict:
    if segment_start_line is None:
        boundary = GaussianLogBoundary()

        def observe(text: str) -> None:
            for line in text.splitlines(keepends=True):
                boundary.consume_line(line)

        readback = scan_text_log(path, observe)
        if not readback["source_unchanged"]:
            return {"status": "BLOCK", "blockers": ["cclib_source_changed"]}
        segment_start_line = boundary.start_line
        source_sha256 = readback["source_sha256"]
    python = _optional_string((arguments or {}).get("python")) or (
        DEFAULT_MAIN_PYTHON if Path(DEFAULT_MAIN_PYTHON).is_file() else sys.executable
    )
    if not Path(python).exists():
        return {"status": "BLOCK", "blockers": ["cclib_python_missing"], "python": python}
    code = r"""
import json
import math
import re
import sys

def jsonable(value):
    # cclib may insert NaN for an unavailable first-cycle SCF residual.
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "total_seconds"):
        return {"seconds": value.total_seconds()}
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): jsonable(val) for key, val in value.items()}
    return value

try:
    import cclib
    import hashlib
    import tempfile
    # cclib rewinds file objects; isolate this step with bounded temporary spooling.
    with tempfile.NamedTemporaryFile(mode="w+", suffix=".log", encoding="utf-8") as segment:
        digest = hashlib.sha256()
        maxmem = re.compile(sys.argv[6])
        with (sys.stdin.buffer if sys.argv[4] == "stdin" else open(sys.argv[1], "rb")) as source:
            for number, raw in enumerate(source, 1):
                digest.update(raw)
                if number >= int(sys.argv[2]):
                    line = raw.decode("utf-8", errors="replace")
                    segment.write(maxmem.sub(r"\1 ", line) if "MaxMem=" in line else line)
        if sys.argv[3] and digest.hexdigest() != sys.argv[3]:
            print(json.dumps({"status": "BLOCK", "blockers": ["cclib_source_changed"]}))
            sys.exit(0)
        segment.seek(0)
        fchk = sys.argv[7] == "fchk"
        parser = cclib.parser.FChk if fchk else cclib.parser.Gaussian
        data = parser(segment.file, loglevel=50).parse()
    if data is None:
        print(json.dumps({"status": "BLOCK", "blockers": ["cclib_parse_returned_none"]}))
    else:
        attrs = {}
        # Only explicit full-array requests need MO coefficients, displacements,
        # and every optimization frame in the subprocess JSON transport.
        compact = sys.argv[5] == "compact"
        names = ("charge", "mult", "vibfreqs", "vibirs", "homos", "atomnos", "atomcoords",
                 "scfenergies", "moenergies") if compact else data.getattributes()
        counts = {}
        for name in names:
            if hasattr(data, name):
                value = getattr(data, name)
                if compact and not fchk and name in ("atomnos", "atomcoords", "scfenergies", "moenergies"):
                    counts[name] = len(value)
                    if name == "atomcoords":
                        value = [frame[:20] for frame in value[-1:]]
                    elif name == "moenergies":
                        value = [energies[:20] for energies in value[:2]]
                    elif name == "scfenergies":
                        value = value[-1:]
                    else:
                        value = value[:20]
                try:
                    attrs[name] = jsonable(value)
                except Exception:
                    attrs[name] = str(value)
        try:
            import numpy as np
            if not 0 < len(data.atomnos) <= 10000:
                raise ValueError("geometry_atom_limit")
            frame = data.atomcoords[-1]
            if frame.shape != (len(data.atomnos), 3) or not np.isfinite(frame).all():
                raise ValueError("geometry_incomplete_or_nonfinite")
            xyz = cclib.io.ccwrite(data, outputtype="xyz", indices=[len(data.atomcoords)-1], returnstr=True)
            lines = xyz.splitlines()
            lines[1] = "Last observed Gaussian geometry (angstrom)"
            attrs["geometry_xyz"] = "\n".join(lines) + "\n"
        except (AttributeError, ValueError, IndexError, TypeError):
            attrs["geometry_diagnostic"] = "complete_geometry_unavailable"
        print(json.dumps({"status": "ok", "version": getattr(cclib, "__version__", "unknown"), "data": attrs, "counts": counts}, allow_nan=False))
except Exception as exc:
    print(json.dumps({"status": "BLOCK", "blockers": ["cclib_exception"], "error": type(exc).__name__ + ": " + str(exc)}))
"""
    try:
        source_bytes = (arguments or {}).get("_source_bytes")
        completed = subprocess.run(
            [python, "-c", code, str(path), str(segment_start_line), source_sha256 or "",
             "stdin" if source_bytes is not None else "file",
             "full" if (arguments or {}).get("include_cclib_arrays") else "compact", CCLIB_MAXMEM.pattern,
             "fchk" if formatted_checkpoint else "log"],
            text=source_bytes is None,
            **({"input": source_bytes} if source_bytes is not None else {"stdin": subprocess.DEVNULL}),
            capture_output=True,
            timeout=int((arguments or {}).get("timeout_seconds") or 60),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "status": "BLOCK",
            "blockers": ["cclib_timeout"],
            "error": str(exc),
            "python": python,
        }
    stdout = completed.stdout.decode("utf-8", errors="replace").strip() if isinstance(completed.stdout, bytes) else completed.stdout.strip()
    try:
        payload = json.loads(stdout) if stdout else {}
    except json.JSONDecodeError:
        payload = {"status": "BLOCK", "blockers": ["cclib_invalid_json"], "stdout": stdout}
    payload["exit_code"] = completed.returncode
    stderr = completed.stderr.decode("utf-8", errors="replace") if isinstance(completed.stderr, bytes) else completed.stderr
    payload["stderr"] = stderr[-4000:]
    payload["python"] = python
    counts = payload.pop("counts", {})
    if payload.get("status") == "ok" and not formatted_checkpoint and not (arguments or {}).get("include_cclib_arrays"):
        payload["data"] = summarize_cclib_data(dict(payload.get("data") or {}))
        for field, key in (("atomnos", "atom_count"), ("atomcoords", "geometry_steps"),
                           ("scfenergies", "scfenergies_count"), ("moenergies", "moenergy_sets")):
            if key in payload["data"] and field in counts:
                payload["data"][key] = counts[field]
    return payload


def summarize_cclib_data(data: JsonDict) -> JsonDict:
    summary: JsonDict = {}
    summary["vibrations"] = {
        name: data[name] for name in ("vibfreqs", "vibirs") if name in data
    }
    for name in ("charge", "mult", "geometry_xyz", "geometry_diagnostic"):
        if name in data:
            summary[name] = data[name]
    if data.get("scfenergies"):
        values = data["scfenergies"]
        summary["scfenergies_count"] = len(values)
        summary["last_scfenergy_ev"] = values[-1]
    if data.get("atomnos"):
        summary["atom_count"] = len(data["atomnos"])
        summary["atomnos"] = data["atomnos"][:20]
    if data.get("atomcoords"):
        coords = data["atomcoords"]
        summary["geometry_steps"] = len(coords)
        summary["last_atomcoords"] = coords[-1][:20] if coords else []
    if data.get("vibfreqs"):
        freqs = data["vibfreqs"]
        summary["vibfreq_count"] = len(freqs)
        summary["vibfreqs_preview"] = freqs[:20]
    if data.get("homos"):
        summary["homos"] = data["homos"]
    if data.get("moenergies"):
        energies = data["moenergies"]
        summary["moenergy_sets"] = len(energies)
        summary["moenergies_preview"] = [values[:20] for values in energies[:2]]
    return summary


def _finite_value(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _saddle_evidence(kind: str, arguments: JsonDict, parsed: JsonDict) -> list[str]:
    """Verify the actual Opt/Freq pair, including G16's generated frequency job."""
    from .qst import OPTIMIZATION
    from .scientific_reader import read_scientific

    if parsed.get("source_sha256") and arguments.get("path"):
        raw = arguments.get("_source_bytes")
        if raw is None:
            path = Path(arguments["path"])
            size = parsed.get("source_bytes")
            if not path.is_file() or path.stat().st_size != size:
                return ["gaussian_saddle_source_changed"]
            with path.open("rb") as handle:
                raw = handle.read(size + 1)
        if hashlib.sha256(raw).hexdigest() != parsed["source_sha256"]:
            return ["gaussian_saddle_source_changed"]
    elif arguments.get("log_text") and not parsed.get("source_sha256"):
        raw = arguments["log_text"].encode()
    else:
        return ["gaussian_saddle_source_required"]
    try:
        record = read_scientific("saddle.log", raw, irc_role="transition_state")
    except ValueError as exc:
        if str(exc) == "gaussian_saddle_cartesian_force_review":
            return [str(exc)]
        return ["gaussian_saddle_optimization_or_frequency_unverified"]
    if not isinstance(record, dict):
        return ["gaussian_saddle_optimization_or_frequency_unverified"]
    modes = record["frequencies_cm1"]
    if not record["frames"] or sum(value < 0 for value in modes) != 1:
        return ["gaussian_saddle_geometry_or_modes_unverified"]
    opts = OPTIMIZATION.findall(record["route"])
    options = re.findall(r"[\w-]+", "".join(opts[0]).lower()) if len(opts) == 1 else []
    qst = [opt for opt in options if opt in {"qst2", "qst3"}]
    if kind == "qst" and (len(qst) != 1 or "ts" in options):
        return ["gaussian_qst_optimization_required"]
    if len(opts) != 1 or not re.search(r"\bfreq\b", record["route"], re.I):
        return ["gaussian_saddle_opt_freq_required"]
    return []


def gate_gaussian_result(gate_kind: str, arguments: JsonDict) -> JsonDict:
    linked_irc = gate_kind == "irc" and "irc" in arguments
    if arguments.get("parsed"):
        parsed = dict(arguments["parsed"])
        source = _optional_string(arguments.get("path"))
    elif "log_text" in arguments or not arguments.get("path"):
        parsed = parse_gaussian_text(str(arguments.get("log_text", "")))
        source = None
    else:
        parse_arguments = dict(arguments)
        parse_arguments.setdefault("use_cclib", False)
        parsed_payload = parse_gaussian_file(parse_arguments, kind=gate_kind)
        parsed = dict(parsed_payload["parsed"])
        source = parsed_payload.get("path")
    expectation = GATE_EXPECTATIONS.get(gate_kind, {})
    blockers: list[str] = []
    warnings: list[str] = []
    if gate_kind not in GATE_EXPECTATIONS:
        blockers.append("unknown_gate_kind")
    blockers.extend(family_blockers(gate_kind, parsed, arguments))
    if gate_kind == "irc" and not linked_irc and not blockers:
        blockers.append("irc_endpoint_identity_requires_irc_endpoints")
    if parsed.get("error_termination"):
        blockers.append("gaussian_error_termination")
    if parsed.get("results_after_termination") or (parsed.get("printed_electronic") or {}).get(
        "correlated_after_termination"
    ):
        blockers.append("ambiguous_restart_after_termination")
    if (
        parsed.get("truncated") or parsed.get("source_unchanged", True) is not True
        or parsed.get("failure_class") == "partial_log"
    ):
        blockers.append("incomplete_log_evidence")
    if parsed.get("invalid_frequency_count"):
        blockers.append("frequency_values_invalid_or_nonfinite")
    if expectation.get("require_normal") and parsed.get("normal_termination") is not True:
        blockers.append("gaussian_normal_termination_missing")
    if expectation.get("require_energy") and not _finite_value(parsed.get("last_scf_energy_hartree")):
        blockers.append("scf_energy_missing")
    if expectation.get("require_optimization") and parsed.get("optimization_completed") is not True:
        blockers.append("optimization_completion_missing")
    if expectation.get("require_stationary_point") and parsed.get("stationary_point_found") is not True:
        blockers.append("stationary_point_missing")
    count = parsed.get("frequency_count")
    has_frequencies = type(count) is int and count > 0
    if expectation.get("require_freq") and not has_frequencies:
        blockers.append("frequencies_missing")
    if expectation.get("require_thermochemistry"):
        thermal = parsed.get("thermochemistry") or {}
        if parsed.get("invalid_thermal_fields"):
            blockers.append("gaussian_invalid_thermal_record")
        if parsed.get("thermochemistry_available") is not True:
            blockers.append("thermochemistry_data_missing")
        elif any(not _finite_value(thermal.get(key)) for key in (
            "sum_electronic_thermal_gibbs_hartree", "sum_electronic_thermal_enthalpy_hartree",
        )):
            blockers.append("thermochemistry_data_incomplete")
        if parsed.get("rotational_temperature_overflow"):
            blockers.append("gaussian_rotational_temperature_overflow")
    if expectation.get("require_conditions"):
        conditions = parsed.get("conditions") or {}
        if conditions.get("temperature_kelvin") is None:
            blockers.append("temperature_condition_missing")
        elif not _finite_value(conditions["temperature_kelvin"]) or conditions["temperature_kelvin"] <= 0:
            blockers.append("temperature_condition_invalid")
        if conditions.get("pressure_atm") is None:
            blockers.append("pressure_condition_missing")
        elif not _finite_value(conditions["pressure_atm"]) or conditions["pressure_atm"] <= 0:
            blockers.append("pressure_condition_invalid")
    if "imaginary" in expectation and has_frequencies:
        expected_imag = int(expectation["imaginary"])
        actual_imag = parsed.get("imaginary_frequency_count")
        if type(actual_imag) is not int or not 0 <= actual_imag <= count:
            blockers.append("imaginary_frequency_count_invalid_or_missing")
        elif actual_imag != expected_imag:
            blockers.append(f"imaginary_frequency_count_{actual_imag}_expected_{expected_imag}")
    elif "imaginary" in expectation:
        blockers.append("frequency_data_missing")
    if parsed.get("failure_class") not in {None, "none"}:
        warnings.append(f"failure_marker:{parsed['failure_class']}")
    if gate_kind == "scan" and parsed.get("failure_stage") == "input_parsing":
        blockers.append("scan_input_parse_error")
    if gate_kind in {"transition_state", "qst"} and not blockers:
        blockers.extend(_saddle_evidence(gate_kind, arguments, parsed))
    extra: JsonDict = {}
    if linked_irc and not blockers:
        from .irc_gate import verify_linked_irc

        if not source or arguments.get("parsed") or arguments.get("log_text"):
            blockers.append("gaussian_irc_original_log_required")
        elif set(arguments.get("irc_directions", ["forward", "reverse"])) != {"forward", "reverse"}:
            blockers.append("gaussian_irc_both_directions_required")
        else:
            try:
                settings = dict(arguments["irc"], spin_tolerance=arguments.get("spin_tolerance"))
                extra["irc"] = verify_linked_irc(Path(source).resolve(), parsed, settings)
            except (ValueError, OSError, KeyError, TypeError, IndexError, OverflowError) as exc:
                blockers.append(str(exc) if isinstance(exc, ValueError) else "gaussian_irc_invalid_source_or_settings")
    if gate_kind == "minimum" and parsed.get("rotational_temperature_overflow"):
        warnings.append("gaussian_rotational_temperature_overflow")
    status = "PASS" if not blockers else "BLOCK"
    return boundary_payload(
        {
            "gate_kind": gate_kind,
            "validation_scope": "linked_saddle_mode_and_endpoint_identity" if extra else "required_family_output_evidence_only",
            **extra,
            "parsed": parsed,
            "warnings": warnings,
            "blockers": blockers,
            "input_refs": list(dict.fromkeys(row["path"] for row in extra["irc"]["records"].values()))
            if extra else [source] if source else [],
        },
        status=status,
        gaussian_normal_termination=_clean_termination(parsed),
        scientific_gate_status=status,
        side_effect_level="P0_readonly",
    )



def _error_markers(text: str) -> JsonDict:
    """Explicit markers only. Input may be one chunk of an ongoing Link."""
    lower = text.lower()
    marker_map = {
        "scf_convergence": ["convergence failure", "scf has not converged"],
        "opt_convergence": ["optimization stopped", "maximum number of optimization cycles"],
        "irc_corrector_convergence": [
            "maximum number of corrector steps exceded",  # G16 A.03
            "maximum number of corrector steps exceeded",
        ],
        "input_parse_error": [
            "wanted a floating point number as input",
            "found an integer as input",
        ],
        "basis_error": ["basis set data is not found", "wanted an integer as input"],
        "memory_error": ["galloc", "malloc failed", "out-of-memory"],
        "syntax_error": ["qpeerr", "end of file in zsymb"],
    }
    markers = [
        name for name, needles in marker_map.items() if any(needle in lower for needle in needles)
    ]
    if (
        "error termination" in lower
        and ("l9999" in lower or "link 9999" in lower)
        and "link9999" not in markers
    ):
        markers.append("link9999")
    if "error termination" in lower and not markers:
        markers.append("error_termination")
    return {"failure_class": markers[0] if markers else "none", "markers": markers}


def audit_modredundant_scan_lines(text: str) -> list[JsonDict]:
    atom_count = gaussian_cartesian_atom_count(text)
    findings: list[JsonDict] = []
    for line_number, line in enumerate(text.splitlines()):
        tokens = line.split()
        if len(tokens) < 5 or tokens[0].upper() not in {"B", "A", "D", "L", "O"}:
            continue
        scan_index = next((index for index, token in enumerate(tokens) if token.upper() == "S"), -1)
        if scan_index < 0 or scan_index + 2 >= len(tokens):
            continue
        atom_tokens = tokens[1:scan_index]
        atom_indices = [int(token) for token in atom_tokens if token.isdigit()]
        after_scan = tokens[scan_index + 1 :]
        integer_then_float = (
            len(after_scan) >= 2 and token_is_int(after_scan[0]) and token_is_float(after_scan[1])
        )
        if integer_then_float:
            if scan_line_has_explicit_initial_value(tokens, scan_index):
                continue
            findings.append(
                {
                    "line_number": line_number,
                    "line": line,
                    "offending_token": after_scan[0],
                    "atom_count": atom_count,
                    "atom_indices": atom_indices,
                    "finding": "modredundant_scan_initial_value_missing",
                    "severity": "BLOCK",
                    "suggested_fix": (
                        "Verify ModRedundant scan atom indices and field order; Gaussian l101 "
                        "reports this pattern as a floating-point parse error when the scan "
                        "record is interpreted in the wrong slot."
                    ),
                }
            )
    return findings


def uses_checkpoint_geometry(lower_text: str) -> bool:
    compact = re.sub(r"\s+", "", lower_text)
    return "geom=check" in compact or "geom=allcheck" in compact


def scan_line_has_explicit_initial_value(tokens: list[str], scan_index: int) -> bool:
    atom_index_counts = {"B": 2, "A": 3, "D": 4, "L": 4, "O": 4}
    coordinate = tokens[0].upper()
    expected_atoms = atom_index_counts.get(coordinate)
    if expected_atoms is None:
        return False
    return scan_index == expected_atoms + 2 and token_is_float(tokens[scan_index - 1])


def infer_gaussian_job_type(lower_text: str) -> str | None:
    if "stable=opt" in lower_text or " stable" in lower_text:
        return "stability"
    if "frequencies --" in lower_text:
        return "frequency"
    if "optimization completed" in lower_text:
        return "optimization"
    return None


def parse_wavefunction_stability(lower_text: str) -> JsonDict:
    stable_phrase = "wavefunction is stable under the perturbations considered" in lower_text
    unstable_phrase = (
        "wavefunction has an internal instability" in lower_text
        or "wavefunction has an external instability" in lower_text
        or "wavefunction is unstable" in lower_text
    )
    instability_type = None
    if "internal instability" in lower_text:
        instability_type = "internal"
    elif "external instability" in lower_text:
        instability_type = "external"
    return {
        "checked": stable_phrase or unstable_phrase,
        "stable": True if stable_phrase else False if unstable_phrase else None,
        "instability_type": instability_type,
    }


def _cartesian_decimals(block: str) -> str:
    """Render plain Cartesian fields as G16 reals without rounding the input."""
    rows = [line.split() for line in block.splitlines()]
    if not rows or not all(len(row) == 4 and all(token_is_float(v) for v in row[1:]) for row in rows):
        return block  # Preserve Z matrices, freeze flags and annotated records.
    return "\n".join(
        " ".join([label, *(v + ".0" if token_is_int(v) else v for v in xyz)])
        for label, *xyz in rows
    )


def cartesian_charge_index(lines: list[str]) -> int | None:
    # A title (even a pair of numbers) ends at a blank line. The state
    # record for an explicit Cartesian molecule must be followed by atoms.
    return next(
        (index for index, line in enumerate(lines[:-1]) if
         re.fullmatch(r"\s*[+-]?\d+\s+\d+\s*", line) and lines[index + 1].strip()),
        None,
    )


def gaussian_cartesian_atom_count(text: str) -> int:
    lines = text.splitlines()
    charge_line_index = cartesian_charge_index(lines)
    if charge_line_index is None:
        return 0
    count = 0
    for line in lines[charge_line_index + 1 :]:
        stripped = line.strip()
        if not stripped:
            break
        parts = stripped.split()
        if len(parts) >= 4 and re.fullmatch(r"[A-Za-z]{1,3}|\d{1,3}", parts[0]):
            count += 1
    return count


def token_is_int(value: str) -> bool:
    return bool(re.fullmatch(r"[+-]?\d+", value.strip()))


def token_is_float(value: str) -> bool:
    return bool(re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][+-]?\d+)?", value.strip()))


def gaussian_failure_context(text: str) -> JsonDict:
    context: JsonDict = {
        "failure_stage": None,
        "failure_link": None,
        "error_link": None,
        "offending_token": None,
        "suggested_fix": None,
    }
    lower = text.lower()
    link_match = re.search(
        r"error termination via lnk1e in[ \t]+(?:[^\r\n]*?[/\\])?(l\d+(?:\.exe)?)\b",
        text, re.I,
    )
    if link_match:
        context["failure_link"] = link_match.group(1).lower()
        context["error_link"] = context["failure_link"]
    if "wanted a floating point number as input" in lower and "found an integer as input" in lower:
        context["failure_stage"] = "input_parsing"
        if not context["failure_link"]:
            context["failure_link"] = "l101.exe"
            context["error_link"] = "l101.exe"
        for line in text.splitlines():
            tokens = line.split()
            if "S" in [token.upper() for token in tokens]:
                scan_index = next(
                    (index for index, token in enumerate(tokens) if token.upper() == "S"),
                    -1,
                )
                if scan_index >= 0 and scan_index + 1 < len(tokens):
                    context["offending_token"] = tokens[scan_index + 1]
                    break
        context["suggested_fix"] = (
            "Inspect the ModRedundant scan line around S nsteps stepsize; verify atom "
            "indices, scan field order, and any required starting value for the selected "
            "Gaussian scan mode."
        )
    return context


_SPIN_LINE = re.compile(r"S\*\*2[ \t]+before[ \t]+annihilation\b([^\r\n]*)", re.I)


def parse_spin_diagnostics(text: str) -> JsonDict:
    last = None
    for match in _SPIN_LINE.finditer(text):
        last = match
    if last is None:
        return {"available": False}
    if text.find("SCF Done:", last.end()) != -1 and text.find("SCF Done:", 0, last.start()) != -1:
        return {"available": False}
    pair = re.fullmatch(
        rf"\s*({NUMBER_PATTERN})\s*,\s*after\s+({NUMBER_PATTERN})\s*", last[1], re.I,
    )
    if pair is None:
        return {"available": False}
    try:
        before, after = map(finite_number, pair.groups())
    except ValueError:
        return {"available": False}
    return {
        "available": True,
        "s2_before": before,
        "s2_after": after,
        "spin_contamination": before - after,
    }


def classify_error_text(text: str) -> JsonDict:
    return _failure_summary(parse_gaussian_text(text))


def _failure_summary(parsed: JsonDict) -> JsonDict:
    return {
        "failure_class": parsed["failure_class"],
        "markers": parsed["error_markers"],
        "last_entered_link": parsed["last_entered_link"],
        "failure_link": parsed["failure_link"],
        "failure_stage": parsed["failure_stage"],
        "scf_energy_count": parsed["scf_energy_count"],
        "gaussian_normal_termination": _clean_termination(parsed),
    }


def classify_failure(arguments: JsonDict) -> JsonDict:
    if len({"path", "text", "log_text"}.intersection(arguments)) > 1:
        return {
            "status": "BLOCK", "blockers": ["gaussian_recovery_ambiguous_log"],
            "failure_class": "ambiguous_log", "gaussian_normal_termination": False,
        }
    if arguments.get("path"):
        scanner = GaussianLogScanner()
        readback = scan_text_log(Path(arguments["path"]), scanner.consume)
        summary = _failure_summary(scanner.result())
        if not readback["source_unchanged"]:
            summary.update(failure_class="partial_log", markers=["source_changed"],
                           gaussian_normal_termination=False)
        return {**summary, "source_sha256": readback["source_sha256"]}
    return classify_error_text(_load_text_from_args(arguments))


def diagnose_failure(arguments: JsonDict) -> JsonDict:
    classified = classify_failure(arguments)
    return boundary_payload(
        {**classified, "diagnosis": [] if classified.get("blockers") else recovery_options(classified["failure_class"])},
        status="ok",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


def recovery_plan(arguments: JsonDict) -> JsonDict:
    requested = _optional_string(arguments.get("failure_class"))
    if {"path", "text", "log_text"}.intersection(arguments) or requested in (None, "auto"):
        evidence = classify_failure(arguments)
    else:
        evidence = {"failure_class": requested}
    failure_class = evidence["failure_class"]
    if not evidence.get("blockers") and requested not in (None, "auto", failure_class):
        evidence.update(
            requested_failure_class=requested,
            blockers=["gaussian_recovery_failure_class_conflict"],
        )
    blocked = bool(evidence.get("blockers"))
    return boundary_payload(
        {**evidence, "options": [] if blocked else recovery_options(failure_class)},
        status="BLOCK" if blocked else "ok",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


def recovery_options(failure_class: str) -> list[JsonDict]:
    options: dict[str, list[JsonDict]] = {
        "irc_corrector_convergence": [
            {"rank": 1, "action": "review_irc_step_size_and_force_constants", "route_patch": ""},
        ],
        "scf_convergence": [
            {"rank": 1, "action": "add_scf_xqc", "route_patch": "scf=(xqc,maxcycle=512)"},
            {"rank": 2, "action": "read_guess_if_checkpoint_valid", "route_patch": "guess=read"},
        ],
        "opt_convergence": [
            {
                "rank": 1,
                "action": "continue_opt_from_checkpoint",
                "route_patch": "geom=check guess=read opt=restart",
            },
            {"rank": 2, "action": "increase_opt_cycles", "route_patch": "opt=(maxcycles=200)"},
        ],
        "link9999": [
            {
                "rank": 1,
                "action": "inspect_final_geometry_and_restart",
                "route_patch": "geom=check guess=read",
            },
        ],
        "basis_error": [{"rank": 1, "action": "audit_basis_ecp_block", "route_patch": "genecp"}],
        "memory_error": [
            {"rank": 1, "action": "reduce_parallelism_or_increase_mem", "route_patch": "%mem"}
        ],
        "partial_log": [
            {"rank": 1, "action": "check_scheduler_and_log_completeness", "route_patch": ""},
            {"rank": 2, "action": "check_stderr_and_recollect_if_terminal", "route_patch": ""},
        ],
        "none": [{"rank": 1, "action": "no_failure_detected", "route_patch": ""}],
    }
    return options.get(
        failure_class, [{"rank": 1, "action": "manual_log_review", "route_patch": ""}]
    )


def render_recovery_input(arguments: JsonDict) -> JsonDict:
    plan = recovery_plan(arguments)

    def review(reason: str) -> JsonDict:
        return boundary_payload(
            {"recovery_plan": plan, "blockers": [reason]},
            status="BLOCK", side_effect_level="P0_readonly", scientific_gate_status="not_evaluated",
        )

    if plan["blockers"]:
        return review(plan["blockers"][0])
    # Resource directives, basis/ECP changes and checkpoint restarts are not
    # route suffixes. Those require their own explicit inputs and renderers.
    if plan["failure_class"] != "scf_convergence":
        return review("gaussian_recovery_requires_review")
    if (
        not _optional_string(arguments.get("coordinates"))
        or type(arguments.get("charge")) is not int
        or type(arguments.get("multiplicity")) is not int
        or arguments["multiplicity"] < 1
    ):
        return review("gaussian_recovery_requires_explicit_geometry_and_state")
    if (
        arguments.get("raw_text") or arguments.get("sections") or arguments.get("extra_route")
        or not (arguments.get("route") or (arguments.get("method") and arguments.get("basis")))
    ):
        return review("gaussian_recovery_requires_single_explicit_model")
    route = route_for_kind("input", arguments)
    if checkpoint_geometry_mode(route):
        return review("gaussian_recovery_requires_explicit_geometry_and_state")
    if re.search(r"(?i)\bscf\b|[\r\n]", route):
        return review("gaussian_recovery_review_existing_scf_or_multiline_route")
    patched = route + " " + plan["options"][0]["route_patch"]
    rendered = write_gaussian_input("input", {**arguments, "route": patched})
    rendered["recovery_plan"] = plan
    return rendered


def split_link1_sections(arguments: JsonDict) -> JsonDict:
    text = _load_text_from_args(arguments)
    if LINK1_SEPARATOR.search(text):
        sections = [section.strip() for section in LINK1_SEPARATOR.split(text)]
    else:
        boundary = GaussianLogBoundary()
        lines = text.splitlines(keepends=True)
        starts = [0]
        for number, line in enumerate(lines):
            if boundary.consume_line(line):
                starts.append(number)
        sections = ["".join(lines[start:end]).strip() for start, end in zip(
            starts, [*starts[1:], len(lines)], strict=True,
        )]
    sections = [section for section in sections if section]
    return boundary_payload(
        {"section_count": len(sections), "sections": sections},
        status="ok",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


def _load_text_from_args(arguments: JsonDict) -> str:
    if arguments.get("text"):
        return str(arguments["text"])
    if arguments.get("log_text"):
        return str(arguments["log_text"])
    if arguments.get("path"):
        return Path(str(arguments["path"])).resolve().read_text(encoding="utf-8", errors="replace")
    return ""


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
