from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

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
from chem_compute_gaussian.recovery_geometry import RecoveryGeometry
from chem_compute_gaussian.state_values import explicit_state, state_integer
from chem_compute_gaussian.state_values import multiplicity as declared_multiplicity

JsonDict = dict[str, Any]

_FREQUENCY_PREVIEW_SIZE = 12

_ORCA_MARKERS = re.compile(
    r"(?m)^[ \t]*(?:\**ORCA TERMINATED NORMALLY\b|FINAL SINGLE POINT ENERGY[ \t]+[+*.\d-])"
)


def contains_orca_output(segment: str) -> bool:
    return ("ORCA TERMINATED" in segment or "FINAL SINGLE POINT" in segment) and bool(_ORCA_MARKERS.search(segment))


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


def route_keywords(route: str) -> str:
    """Discard inline comments before joining physical route lines."""
    if "!" not in route and "\n" not in route and "\r" not in route:
        return route
    return " ".join(line.partition("!")[0].strip() for line in route.splitlines()).strip()


def route_length_unit(route: str) -> tuple[str, float]:
    """Return the Cartesian input unit and angstrom per unit."""
    if "units" not in route.lower():
        return "angstrom", 1.0
    route = route_keywords(route)
    settings = re.findall(r"\bunits\b\s*(?:=?\s*\(([^()]*)\)|=\s*([^\s,()]+))", route, re.I)
    # An angular unit does not validate the length option alongside it.
    options = {
        word for group, single in settings
        for word in re.split(r"[\s,]+", (group or single).strip().lower())
    }
    if len(settings) != len(re.findall(r"\bunits\b", route, re.I)) or any(
        not re.fullmatch(r"au|bohrs?|ang|angstroms?|deg|rad|degrees?|radians?", word)
        for word in options
    ):
        raise ValueError("gaussian_coordinate_units_not_supported")
    if options & {"au", "bohr", "bohrs"}:
        if options & {"ang", "angstrom", "angstroms"}:
            raise ValueError("gaussian_conflicting_coordinate_units")
        from ase.units import Bohr

        return "bohr", Bohr
    return "angstrom", 1.0


def candidate_length_factor(route: str) -> float:
    if (
        not route.strip().lstrip("#").strip()
        or "\n" in route or "\r" in route
        or checkpoint_geometry_mode(route)
        or reads_checkpoint_guess(route)
    ):
        raise ValueError("conformer_single_cartesian_route_required")
    return route_length_unit(route)[1]


def render_gaussian_input(kind: str, arguments: JsonDict) -> RenderedInput:
    if kind in {"checkpoint_restart", "checkpoint_freq", "checkpoint_population"}:
        return render_checkpoint_input(kind, arguments)

    # Only the template has defaults. Explicit blank/null fields are not omissions.
    state_args = {"charge": 0, "multiplicity": 1, **arguments}
    try:
        charge, multiplicity = explicit_state(state_args)
        if "electron_count" in state_args:
            _check_parity(state_integer(state_args["electron_count"], "electron_count"), multiplicity)
    except ValueError as exc:
        if kind in {"qst2", "qst3"}:
            raise ValueError("qst_electronic_state_incompatible") from exc
        raise ValueError("gaussian_" + str(exc)) from exc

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
    else:
        route_length_unit(route)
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
        and re.search(r"\bgenecp\b", route_keywords(route), re.I)
        and str(arguments["basis_block"]).rstrip().endswith(("****", "++++"))
    ):
        raise ValueError("gaussian_genecp_requires_basis_and_ecp_blocks")
    if kind == "nbo" and arguments.get("nbo_block") and not re.search(
        r"\bnbo(?:6|7)?read\b", route_keywords(route), re.I,
    ):
        raise ValueError("gaussian_nbo_block_requires_nboread")
    geometry_mode = checkpoint_geometry_mode(route)
    if not coordinates and not geometry_mode:
        raise ValueError("coordinates are required unless raw_text is supplied")
    if (not geometry_mode and "charge" in arguments and "multiplicity" in arguments
            and kind not in {"counterpoise", "oniom", "qst2", "qst3"}):
        nuclear = _plain_nuclear_charge(coordinates.splitlines(), route)
        if nuclear is not None:
            count = nuclear - charge
            if ("electron_count" in arguments
                    and count != state_integer(arguments["electron_count"], "electron_count")):
                raise ValueError("gaussian_electron_count_mismatch")
            try:
                _check_parity(count, multiplicity)
            except ValueError as exc:
                raise ValueError("gaussian_" + str(exc)) from exc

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
            charge, multiplicity, route,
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
                if not isinstance(fragment, dict):
                    raise ValueError("gaussian_counterpoise_fragment_states_required")
                try:
                    q, mult = explicit_state(fragment)
                except ValueError as exc:
                    raise ValueError("gaussian_counterpoise_fragment_states_required") from exc
                state += f" {q} {mult}"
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


_OPT_OPTION = r"[a-z][\w-]*(?:=[+\-.\w]+)?"
_OPT = re.compile(
    rf"(?<!\S)opt\b(?:\s*=?\s*\((?P<group>{_OPT_OPTION}(?:\s*,\s*{_OPT_OPTION})*)\)"
    rf"|\s*=\s*(?P<single>{_OPT_OPTION}))?(?=\s|$)", re.I,
)


def _opt_options(match: re.Match[str]) -> list[str]:
    raw = match["group"] or match["single"]
    return [part.strip() for part in raw.split(",")] if raw else []


def candidate_freeze_block(route: str, freezes: list[dict[str, Any]] | None) -> str:
    """Translate reviewed deck rows to Gaussian's one-based internal coordinates."""
    if not isinstance(route, str):
        raise ValueError("conformer_single_cartesian_route_required")
    visible = re.sub(r"^#[pnt]?\s*", "", route_keywords(route).strip(), flags=re.I)
    if not freezes:
        if re.search(r"(?i)\bmodredundant\b", visible):
            raise ValueError("candidate_modredundant_freezes_required")
        return ""
    opts = list(_OPT.finditer(visible))
    options = [item.casefold() for item in _opt_options(opts[0])] if len(opts) == 1 else []
    if options.count("modredundant") != 1 or re.search(
        r"(?i)\b(?:qst[23]|restart|cartesian|readfreeze|readoptimize|gic|freq|sp|irc)\b", visible
    ):
        raise ValueError("candidate_opt_modredundant_required")
    return "\n".join(
        " ".join([item["kind"], *(str(i + 1) for i in item["deck_atom_indices"]), "F"])
        for item in freezes
    )


def optimization_restart_route(parent_route: str) -> str:
    """G16 Opt / Restart requires the original Opt options and no other keywords."""
    text = route_keywords(parent_route)
    opts = list(_OPT.finditer(text))
    if (len(opts) != 1 or len(re.findall(r"(?i)(?<!\S)opt\b", text)) != 1
            or re.match(r"\s*[=(]", text[opts[0].end():])):
        raise ValueError("original_optimization_options_unconfirmed")
    options = _opt_options(opts[0])
    if any(key.casefold() == "restart" for key in options):
        raise ValueError("original_optimization_options_unconfirmed")
    return "#p Opt=(" + ",".join([*options, "Restart"]) + ")" if options else "#p Opt=Restart"


def _optimization_restart(route: str) -> bool:
    request = re.sub(r"^#[pnt]?\s*", "", route_keywords(route).strip(), flags=re.I)
    opt = _OPT.fullmatch(request)
    return bool(opt and [key.casefold() for key in _opt_options(opt)].count("restart") == 1)


def _mixed_opt_restart(route: str) -> bool:
    return bool(re.search(r"(?i)\bopt\s*=?\s*(?:\([^()]*\b)?restart\b", route_keywords(route))
                and not _optimization_restart(route))


def _checkpoint_modes(route: str) -> set[str]:
    """Read all geometry options in one route, independent of their order."""
    if "restart" in route.casefold() and _optimization_restart(route):
        return {"allcheck"}
    return {
        mode.casefold().removesuffix("point")
        for group, single in re.findall(
            r"\bgeom\s*(?:=?\s*\(([^()]*)\)|=\s*(\w+))", route_keywords(route), re.I,
        )
        for mode in re.findall(r"\b(?:allcheck|check(?:point)?)\b", group or single, re.I)
    }


def checkpoint_geometry_mode(route: str) -> str | None:
    modes = _checkpoint_modes(route)
    if len(modes) > 1:
        raise ValueError("gaussian_conflicting_checkpoint_geometry")
    return next(iter(modes), None)


def reads_checkpoint_guess(route: str) -> bool:
    return bool(re.search(
        r"\bguess\s*(?:=?\s*\([^()]*\bread\b|=\s*read\b)", route_keywords(route), re.I,
    ))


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
            route = "#p Opt=Restart"
        else:
            method = _optional_string(arguments.get("method"))
            basis = _optional_string(arguments.get("basis"))
            if not method or not basis:
                raise ValueError("explicit_checkpoint_method_and_basis_or_route_required")
            keyword = "Freq" if kind == "checkpoint_freq" else "Pop=Full"
            route = f"#p {method}/{basis} {keyword} Geom=AllCheck Guess=Read"
    if _mixed_opt_restart(route) or (kind != "checkpoint_restart" and _optimization_restart(route)):
        raise ValueError("optimization_restart_requires_only_original_opt_options")
    mode = checkpoint_geometry_mode(route)
    if not mode or not route.startswith("#") or "\n" in route or "\r" in route:
        raise ValueError("single_gaussian_checkpoint_route_required")
    route_length_unit(route)
    # An explicit route replaces the default job keywords in their entirety.
    keywords = re.sub(r"^#(?:[pnt](?=\s))?", "", route_keywords(route), flags=re.I)
    if kind == "checkpoint_freq" and not re.search(r"(?<!\S)freq(?:uency|uencies)?(?=[\s=(,]|$)", keywords, re.I):
        raise ValueError("checkpoint_freq_keyword_required")
    if kind == "checkpoint_population" and not re.search(r"(?<!\S)pop(?:ulation)?(?=[\s=(,]|$)", keywords, re.I):
        raise ValueError("checkpoint_population_keyword_required")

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
        try:
            charge, multiplicity = explicit_state(arguments)
        except ValueError as exc:
            raise ValueError("geom_check_requires_explicit_charge_and_multiplicity") from exc
        title = _optional_string(arguments.get("title")) or "Chem Compute checkpoint continuation"
        if "\n" in title or "\r" in title:
            raise ValueError("single_gaussian_checkpoint_title_required")
        lines.extend([title, "", f"{charge} {multiplicity}", ""])
    elif any(key in arguments for key in ("charge", "multiplicity", "spin_multiplicity")):
        raise ValueError("geom_allcheck_inherits_charge_and_multiplicity")
    return title


def write_gaussian_input(kind: str, arguments: JsonDict) -> JsonDict:
    output_path = Path(str(arguments["output_path"])).absolute()
    rendered = render_gaussian_input(kind, arguments)
    if not rendered.route and kind != "link1":
        # Raw input and the generic sections shortcut bypass template formatting.
        audit = audit_input_text({**arguments, "text": rendered.text}, kind=(
            "link1" if LINK1_SEPARATOR.search(rendered.text) else "input"
        ))
        if audit["blockers"]:
            return audit
    return _write_rendered_input(kind, output_path, rendered)


def _write_rendered_input(kind: str, output_path: Path, rendered: RenderedInput) -> JsonDict:
    if kind in {"link1", "counterpoise", "oniom", "qst2", "qst3", "scan_modredundant"}:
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
    route = route_keywords(route)
    normalized = route if route.startswith("#") else f"# {route}" if route else ""
    lower = normalized.lower()
    warnings: list[str] = []
    if not normalized and not blockers:
        blockers.append("route_missing")
    if "/" not in normalized and "gen" not in lower and "oniom" not in lower and not _optimization_restart(normalized):
        warnings.append("route_lacks_explicit_basis_separator")
    if not any(token in lower for token in ["opt", "freq", "sp", "irc", "td", "nmr", "epr"]):
        warnings.append("route_lacks_obvious_job_type")
    modes = _checkpoint_modes(normalized)
    if _mixed_opt_restart(normalized):
        blockers.append("optimization_restart_requires_only_original_opt_options")
    try:
        route_length_unit(normalized)
    except ValueError as exc:
        blockers.append(str(exc))
    if len(modes) > 1:
        blockers.append("gaussian_conflicting_checkpoint_geometry")
    if reads_checkpoint_guess(normalized) and not modes:
        warnings.append("guess_read_without_geom_check")
    return boundary_payload(
        {"route": normalized, "warnings": warnings, "blockers": blockers,
         "electronic_model_request": route_methods(normalized)},
        status="PASS" if not blockers else "BLOCK",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


LINK1_SEPARATOR = re.compile(r"^[ \t]*--Link1--[ \t]*\r?(?:\n|$)", re.I | re.M)


def checkpoint_payload_blockers(mode: str, payload: str) -> list[str]:
    """Project continuations support inherited geometry without trailing blocks."""
    payload = payload.strip()
    if mode == "allcheck":
        return ["geom_allcheck_requires_empty_molecule_section"] if payload else []
    blocks = re.split(r"\n[ \t]*\n", payload)
    if len(blocks) != 2 or not re.fullmatch(r"[ \t]*[+-]?\d+[ \t]+[1-9]\d*", blocks[1]):
        return ["geom_check_requires_title_charge_and_multiplicity"]
    try:
        charge, mult = blocks[1].split()
        state_integer(charge, "charge")
        state_integer(mult, "multiplicity")
    except ValueError as exc:
        return [str(exc)]
    return []


def _linked_nuclear_charge(
    section: str, step: JsonDict, route: str, previous: int | None,
) -> int | None:
    # Geom=Check inherits the nuclei, not the old electron count. AllCheck
    # preserves both through intermediate jobs. Only use validated step text.
    if step["checkpoint_charge_multiplicity"]:
        return previous
    lines = section.splitlines()
    start = _molecule_start(lines)
    if start is None:
        return None
    if not step["checkpoint_geometry"]:
        return _plain_nuclear_charge(lines[start + 1:], route)
    if previous is not None and len(lines[start].split()) == 2:
        charge, multiplicity = map(int, lines[start].split())
        _check_parity(previous - charge, multiplicity)
    return previous


def _audit_state_line(
    lines: list[str], index: int, route: str, checkpoint_geometry: bool, arguments: JsonDict,
) -> None:
    labels = [
        state_integer(token, "multiplicity" if i % 2 else "charge")
        for i, token in enumerate(lines[index].replace(",", " ").split())
    ]
    charge, mult = labels[:2]
    for key, value in (("charge", charge), ("multiplicity", mult), ("spin_multiplicity", mult)):
        field = "multiplicity" if key == "spin_multiplicity" else key
        if key in arguments and state_integer(arguments[key], field) != value:
            raise ValueError("gaussian_raw_state_mismatch")
    if checkpoint_geometry:
        return
    nuclear = _plain_nuclear_charge(lines[index + 1:], route)
    if nuclear is not None:
        if ("electron_count" in arguments
                and state_integer(arguments["electron_count"], "electron_count") != nuclear - charge):
            raise ValueError("gaussian_electron_count_mismatch")
        _check_parity(nuclear - charge, mult)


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
        nuclear_charge: int | None = None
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
                reads_checkpoint = step["checkpoint_geometry"] or reads_checkpoint_guess(route)
                if reads_checkpoint and (not previous or previous != name):
                    issues.append("gaussian_link1_checkpoint_not_produced_by_previous_step")
                if step["checkpoint_geometry"] and not issues:
                    mode = checkpoint_geometry_mode(route)
                    if mode:
                        lines = iter(section.splitlines())
                        for line in lines:
                            if line.strip().startswith("#"):
                                break
                        for line in lines:
                            if not line.strip():
                                break
                        issues.extend(checkpoint_payload_blockers(mode, "\n".join(lines)))
                if not issues:
                    try:
                        nuclear_charge = _linked_nuclear_charge(section, step, route, nuclear_charge)
                    except ValueError as exc:
                        issues.append(str(exc))
                if issues:
                    nuclear_charge = None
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
                route_parts = [line.strip()]
                for continuation in lines:
                    if not continuation.strip():
                        break
                    route_parts.append(continuation.strip())
                route_lines.append(route_keywords("\n".join(route_parts)))
                break  # A title or later payload beginning with # is not a second route.
    modes = [_checkpoint_modes(route) for route in route_lines]
    if any(_mixed_opt_restart(route) for route in route_lines):
        blockers.append("optimization_restart_requires_only_original_opt_options")
    for route in route_lines:
        try:
            route_length_unit(route)
        except ValueError as exc:
            if str(exc) not in blockers:
                blockers.append(str(exc))
    if any(len(options) > 1 for options in modes) and "gaussian_conflicting_checkpoint_geometry" not in blockers:
        blockers.append("gaussian_conflicting_checkpoint_geometry")
    checkpoint_geometry = any(modes)
    checkpoint_charge_multiplicity = {"allcheck"} in modes
    if not route_lines and len(sections) == 1:
        blockers.append("route_missing")
    multi_state = re.search(r"\b(?:counterpoise|oniom)\b", " ".join(route_lines), re.I)
    state_pattern = (r"^[ \t]*[+-]?\d+[ \t,]+\d+(?:[ \t,]+[+-]?\d+[ \t,]+\d+)*[ \t\r]*$"
                     if multi_state else r"^[ \t]*[+-]?\d+[ \t]+\d+[ \t\r]*$")
    if len(sections) == 1 and not checkpoint_charge_multiplicity:
        lines = text.splitlines()
        state_index = _molecule_start(lines)
        if state_index is None or not re.fullmatch(state_pattern, lines[state_index]):
            blockers.append("charge_multiplicity_missing")
        else:
            try:
                _audit_state_line(lines, state_index, " ".join(route_lines), checkpoint_geometry, arguments)
            except ValueError as exc:
                blockers.append(str(exc))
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
    for finding in modredundant_findings:
        if finding["finding"] not in blockers:
            blockers.append(finding["finding"])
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


def _plain_nuclear_charge(coordinates: list[str], route: str) -> int | None:
    """Only plain, complete Cartesian element rows determine a nuclear total here."""
    from ase.data import atomic_numbers

    if re.search(r"(?i)\b(?:oniom|counterpoise|genecp|pseudo|external)\b", route):
        return None
    total = 0
    for line in coordinates:
        row = line.split()
        if not row:
            break
        if len(row) != 4 or not all(token_is_float(token) for token in row[1:]):
            return None
        number = atomic_numbers.get(row[0].capitalize())
        if not number:
            return None
        total += number
    return total or None


def _check_parity(count: int, multiplicity: int) -> None:
    # N is already adjusted for ionic charge.
    if multiplicity > count + 1 or (count + 1 - multiplicity) % 2:
        raise ValueError("charge_multiplicity_electron_parity_mismatch")


def audit_charge_multiplicity(arguments: JsonDict) -> JsonDict:
    warnings: list[str] = []
    blockers: list[str] = []
    charge = multiplicity = electron_count = None
    try:
        charge = state_integer(arguments.get("charge"), "charge")
    except ValueError as exc:
        blockers.append(str(exc) if "charge" in arguments else "charge_missing")
    try:
        multiplicity = declared_multiplicity(arguments)
    except ValueError as exc:
        blockers.append(str(exc) if "multiplicity" in arguments else "multiplicity_missing")
    if "electron_count" not in arguments:
        warnings.append("electron_parity_not_checked")
    else:
        try:
            electron_count = state_integer(arguments["electron_count"], "electron_count")
            if multiplicity is not None:
                _check_parity(electron_count, multiplicity)
        except ValueError as exc:
            blockers.append(str(exc))
    return boundary_payload(
        {
            "charge": charge,
            "multiplicity": multiplicity,
            "electron_count": electron_count,
            "warnings": warnings,
            "blockers": blockers,
        },
        status="PASS" if not blockers else "BLOCK",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


_NORMAL_END = re.compile(r"(?im)^[ \t]*normal termination of gaussian\b")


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
    end = _NORMAL_END.search(text)
    normal_termination = end is not None
    # Keep the full buffer for detecting foreign output and late energies,
    # but never use appended diagnostics to certify the terminated job.
    diagnostics = text[:end.start()] if end else text
    spin_diagnostics = parse_spin_diagnostics(diagnostics)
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
        "frequencies_cm1": freq_values[-_FREQUENCY_PREVIEW_SIZE:],
        "imaginary_frequency_count": sum(1 for value in freq_values if value < 0),
        "optimization_completed": "optimization completed" in lower,
        "stationary_point_found": "stationary point found" in lower,
        "error_markers": errors["markers"],
        "failure_class": errors["failure_class"],
        "last_entered_link": None,
        "spin_diagnostics": spin_diagnostics,
        "job_type": infer_gaussian_job_type(lower),
        "wavefunction_stability": parse_wavefunction_stability(diagnostics.lower() if end else lower),
        **failure_context,
    }
    return parsed


class GaussianLogScanner:
    """Current-step observations and bounded history; no inherited scientific values."""

    def __init__(self, *, source: str | None = None, all_frequencies: bool = False) -> None:
        self.source = source
        self.all_frequencies = all_frequencies
        self.boundary = GaussianLogBoundary()
        self.recovery_geometry: RecoveryGeometry | None = None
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
            boundary = self.boundary.consume_line(line)
            if self.recovery_geometry is not None:
                self.recovery_geometry.consume(line, boundary=boundary)
            if boundary:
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
        already_terminated = parsed["normal_termination"]
        if contains_orca_output(text):
            parsed["foreign_engine_output"] = "orca"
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
            parsed["frequencies_cm1"] = parsed["frequencies_cm1"][-_FREQUENCY_PREVIEW_SIZE:]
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
        if already_terminated:
            return
        if (
            part["spin_diagnostics"].get("available")
            or ((spin_match := _SPIN_LINE.search(text)) and not _NORMAL_END.search(text, 0, spin_match.start()))
            or 0 < part["scf_energy_count"] < parsed["scf_energy_count"]
        ):
            parsed["spin_diagnostics"] = part["spin_diagnostics"]
        if part["scf_energy_count"] or part["wavefunction_stability"].get("checked"):
            parsed["wavefunction_stability"] = part["wavefunction_stability"]

    def _current_result(self) -> JsonDict:
        current = dict(self.parsed)
        current.update(self.metadata.result())
        current["family_evidence"] = self.family.result()
        current["printed_electronic"] = self.electronic.result()
        if self.electronic.results_after_termination or self.electronic.post_termination_energy:
            current["results_after_termination"] = True
        current["geometry_convergence"] = self.geometry.result()
        if current.get("foreign_engine_output"):
            current.update(failure_class="engine_mismatch", error_markers=["gaussian_log_contains_orca_output"])
        elif current.get("results_after_termination") and not current["error_termination"]:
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
        and not parsed.get("foreign_engine_output")
        and not parsed.get("error_termination")
        and not parsed.get("results_after_termination")
        and not (parsed.get("printed_electronic") or {}).get("correlated_after_termination")
        and not parsed.get("truncated")
        and parsed.get("source_unchanged", True) is True
        and parsed.get("failure_class") != "partial_log"
    )


def parse_gaussian_file(
    arguments: JsonDict, *, kind: str = "generic", recovery_geometry: RecoveryGeometry | None = None,
) -> JsonDict:
    path = Path(str(arguments["path"])).resolve()
    limit = int(arguments.get("max_bytes", 4_000_000))
    if kind == "fchk":
        return _parse_fchk(path, arguments, limit)
    scanner = GaussianLogScanner(source=str(path))
    scanner.recovery_geometry = recovery_geometry
    readback = scan_text_log(path, scanner.consume, buffer_bytes=limit, contents=arguments.get("_source_bytes"))
    parsed = scanner.result()
    parsed.update(readback)
    if parsed.get("foreign_engine_output"):
        return boundary_payload(
            {"kind": kind, "path": str(path), "parsed": parsed, "input_refs": [str(path)],
             "blockers": ["gaussian_log_contains_orca_output"]},
            status="BLOCK", gaussian_normal_termination=False, side_effect_level="P0_readonly",
        )
    cclib_data = (
        parse_with_cclib_bridge(
            path,
            arguments,
            segment_start_line=parsed["log_scope"]["start_line"],
            source_sha256=parsed["source_sha256"],
            recovery_table_count=(
                parsed["geometry_convergence"]["table_count"]
                if recovery_geometry is not None and parsed["log_scope"]["segment_count"] == 1
                and not parsed["optimization_completed"] and not parsed["normal_termination"] else 0
            ),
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
    recovery_table_count: int = 0,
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
            # A gradient can append a frame before its optimizer table exists.
            # Only recovery needs that adjacent pair, never the whole trajectory.
            n = int(sys.argv[8])
            if (n > 0 and compact and len(data.atomcoords) == n + 1 and len(getattr(data, "geovalues", ())) == n
                    and np.isfinite(data.atomcoords[n - 1]).all()):
                attrs["optimizer_xyz"] = cclib.io.ccwrite(data, outputtype="xyz", indices=[n-1], returnstr=True)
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
             "fchk" if formatted_checkpoint else "log", str(recovery_table_count)],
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
    for name in ("charge", "mult", "geometry_xyz", "geometry_diagnostic", "optimizer_xyz"):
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


def _finite_value(value: object) -> TypeGuard[int | float]:
    # Parsed JSON can also carry arbitrary-precision integers.
    return (type(value) is int or type(value) is float) and abs(value) <= sys.float_info.max


def frequency_consistency_blocker(data: JsonDict) -> str | None:
    """Accept full modes, the parser's bounded tail, or a compact count-only record."""
    if "frequencies_cm1" not in data:
        return None
    values = data["frequencies_cm1"]
    count = data.get("frequency_count")
    if not isinstance(values, (list, tuple)) or not all(_finite_value(value) for value in values):
        return "frequency_values_invalid_or_nonfinite"
    if type(count) is not int or len(values) not in (count, min(count, _FREQUENCY_PREVIEW_SIZE)):
        return "frequency_count_mismatch"
    if "imaginary_frequency_count" in data:
        total = data["imaginary_frequency_count"]
        seen = sum(value < 0 for value in values)
        if type(total) is not int or not seen <= total <= seen + count - len(values):
            return "imaginary_frequency_count_mismatch"
    return None


def thermal_totals_complete(thermal: object) -> bool:
    return isinstance(thermal, dict) and all(_finite_value(thermal.get(key)) for key in (
        "sum_electronic_thermal_gibbs_hartree", "sum_electronic_thermal_enthalpy_hartree",
    ))


def thermal_reference_issue(parsed: JsonDict) -> str | None:
    """Require a common reference at molecular_reactions' printed precision."""
    thermal = parsed.get("thermochemistry")
    if not isinstance(thermal, dict):
        return None
    electronic = parsed.get("printed_electronic")
    electronic = electronic if isinstance(electronic, dict) else {}
    family = parsed.get("family_evidence")
    if electronic.get("composite_totals") or (
        isinstance(family, dict) and (family.get("counterpoise_detected") or "oniom_gridpoints" in family)
    ):
        return None
    references = [parsed.get("last_scf_energy_hartree")]
    correlated = electronic.get("correlated_total_hartree")
    if isinstance(correlated, dict):
        references.extend(correlated.values())
    energies = [float(e) for e in references if _finite_value(e)]
    if not energies:
        return None
    for name in ("gibbs", "enthalpy"):
        total = thermal.get(f"sum_electronic_thermal_{name}_hartree")
        correction = thermal.get(f"thermal_correction_{name}_hartree")
        if correction is None:
            continue
        if not _finite_value(correction):
            return "gaussian_invalid_thermal_record"
        if _finite_value(total):
            energies = [e for e in energies if abs(float(total) - float(correction) - e) <= 2e-6]
            if not energies:
                return "gaussian_thermal_electronic_reference_mismatch"
    return None


def thermal_condition_blockers(conditions: object) -> list[str]:
    blockers = []
    for field, label in (("temperature_kelvin", "temperature"), ("pressure_atm", "pressure")):
        value = conditions.get(field) if isinstance(conditions, dict) else None
        if value is None:
            blockers.append(f"{label}_condition_missing")
        elif not _finite_value(value) or value <= 0:
            blockers.append(f"{label}_condition_invalid")
    return blockers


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
    if parsed.get("foreign_engine_output"):
        blockers.append("gaussian_log_contains_orca_output")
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
    count = count if type(count) is int and count > 0 else 0
    has_frequencies = count > 0
    if (
        (expectation.get("require_freq") or "imaginary" in expectation)
        and (reason := frequency_consistency_blocker(parsed))
        and reason not in blockers
    ):
        blockers.append(reason)
    if expectation.get("require_freq") and not has_frequencies:
        blockers.append("frequencies_missing")
    if expectation.get("require_thermochemistry"):
        if parsed.get("invalid_thermal_fields"):
            blockers.append("gaussian_invalid_thermal_record")
        elif reason := thermal_reference_issue(parsed):
            blockers.append(reason)
        if parsed.get("thermochemistry_available") is not True:
            blockers.append("thermochemistry_data_missing")
        elif not thermal_totals_complete(parsed.get("thermochemistry")):
            blockers.append("thermochemistry_data_incomplete")
        if parsed.get("rotational_temperature_overflow"):
            blockers.append("gaussian_rotational_temperature_overflow")
    if expectation.get("require_conditions"):
        blockers.extend(thermal_condition_blockers(parsed.get("conditions")))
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
    findings: list[JsonDict] = []
    if LINK1_SEPARATOR.search(text):
        offset = 0
        for section in LINK1_SEPARATOR.split(text):
            for finding in audit_modredundant_scan_lines(section):
                finding["line_number"] += offset
                findings.append(finding)
            offset += section.count("\n") + 1
        return findings

    atom_count = gaussian_cartesian_atom_count(text)
    arity = {"B": 2, "A": 3, "D": 4, "L": 4, "O": 4}
    for line_number, line in enumerate(text.splitlines()):
        tokens = line.partition("!")[0].upper().split()
        if not tokens or tokens[0] not in arity:
            continue
        kind = tokens[0]
        end = arity[kind] + 1
        atom_tokens = tokens[1:end]
        if len(atom_tokens) < end - 1 or not all(token_is_int(token) for token in atom_tokens):
            continue
        indices = [int(token) for token in atom_tokens]
        fields = tokens[end:]
        if not fields or ("S" not in fields and fields != ["F"]):
            continue
        if kind in {"B", "A", "D"} and (
            len(set(indices)) != len(indices) or min(indices) < 1 or (atom_count and max(indices) > atom_count)
        ):
            reason = "modredundant_atom_index_invalid"
            offending = " ".join(atom_tokens)
            fix = "Check the distinct one-based atom indices in this job step."
        elif fields == ["F"]:
            continue
        elif fields[0] == "S":
            reason = "modredundant_scan_initial_value_missing"
            offending = fields[1] if len(fields) > 1 else "S"
            fix = "Verify the initial coordinate and field order against the intended scan."
        else:
            try:
                start, action, steps, increment = fields
                if (action == "S" and token_is_int(steps) and int(steps) > 0
                        and re.fullmatch(NUMBER_PATTERN, start) and re.fullmatch(NUMBER_PATTERN, increment)):
                    finite_number(start)
                    if finite_number(increment) != 0:
                        continue
            except ValueError:
                pass
            reason = "modredundant_scan_grid_invalid"
            offending = " ".join(fields)
            fix = "Use a finite initial value, S, a positive step count and a finite nonzero increment."
        findings.append({
            "line_number": line_number, "line": line, "offending_token": offending,
            "atom_count": atom_count, "atom_indices": indices, "finding": reason,
            "severity": "BLOCK", "suggested_fix": fix,
        })
    return findings


def uses_checkpoint_geometry(route: str) -> bool:
    return bool(_checkpoint_modes(route))


def infer_gaussian_job_type(lower_text: str) -> str | None:
    if "stable=opt" in lower_text or " stable" in lower_text:
        return "stability"
    if "frequencies --" in lower_text:
        return "frequency"
    if "optimization completed" in lower_text:
        return "optimization"
    return None


def parse_wavefunction_stability(lower_text: str) -> JsonDict:
    # Stable=Opt may reoptimize orbitals and repeat the stability test.
    # Only the last assessment after the last SCF describes the final orbitals.
    tail = lower_text.rpartition("scf done:")[2]
    last = None
    if "wavefunction" in tail:
        for match in re.finditer(
            r"(?m)^[ \t]*(?:the )?wavefunction (?:is (stable under the perturbations considered|unstable)"
            r"|has an? (internal|external|[ru](?:hf|ks)\s*->\s*[ug](?:hf|ks)) instability)\b", tail,
        ):
            last = match
    return {
        "checked": last is not None,
        "stable": bool(last[1] and last[1].startswith("stable")) if last else None,
        "instability_type": last[2] if last else None,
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


def _molecule_start(lines: list[str]) -> int | None:
    # Only the record after the route and title can declare the total state.
    # Numeric titles and trailing connectivity are not a fallback.
    index = next((i for i, line in enumerate(lines) if line.lstrip().startswith("#")), len(lines))
    for _ in range(2):
        while index < len(lines) and lines[index].strip():
            index += 1
        while index < len(lines) and not lines[index].strip():
            index += 1
    return index if index < len(lines) else None


def cartesian_charge_index(lines: list[str]) -> int | None:
    index = _molecule_start(lines)
    if (index is not None and index + 1 < len(lines) and lines[index + 1].strip()
            and re.fullmatch(r"\s*[+-]?[0-9]{1,16}\s+[0-9]{1,16}\s*", lines[index])):
        return index
    return None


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


def _spin_pair(payload: str) -> tuple[float, float] | None:
    pair = re.fullmatch(
        rf"\s*({NUMBER_PATTERN})\s*,\s*after\s+({NUMBER_PATTERN})\s*", payload, re.I,
    )
    if pair is None:
        return None
    try:
        return finite_number(pair[1]), finite_number(pair[2])
    except ValueError:
        return None


def parse_spin_diagnostics(text: str, *, single_scf: bool = False) -> JsonDict:
    last = None
    for match in _SPIN_LINE.finditer(text):
        if single_scf and last is not None and _spin_pair(match[1]) != _spin_pair(last[1]):
            return {"available": False, "conflicting": True}
        last = match
    if last is None:
        return {"available": False}
    if text.find("SCF Done:", last.end()) != -1 and text.find("SCF Done:", 0, last.start()) != -1:
        return {"available": False}
    pair = _spin_pair(last[1])
    if pair is None:
        return {"available": False}
    before, after = pair
    return {
        "available": True,
        "s2_before": before,
        "s2_after": after,
        "spin_contamination": before - after,
    }


def classify_error_text(text: str) -> JsonDict:
    return _failure_summary(parse_gaussian_text(text))


def _failure_summary(parsed: JsonDict) -> JsonDict:
    progress = parsed.get("family_evidence", {}).get("scan_progress")
    return {
        **({"scan_progress": progress} if progress else {}),
        **({"invalid_printed_state": True} if parsed.get("invalid_printed_state") else {}),
        **({"charge": parsed["charge"], "multiplicity": parsed["multiplicity"]}
           if parsed.get("charge") is not None else {}),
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
        {**classified, "diagnosis": [] if classified.get("blockers") else _observed_options(classified)},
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
        {**evidence, "options": [] if blocked else _observed_options(evidence)},
        status="BLOCK" if blocked else "ok",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


def _observed_options(evidence: JsonDict) -> list[JsonDict]:
    if evidence.get("scan_progress") and evidence["failure_class"] == "opt_convergence":
        return [{"rank": 1, "action": "verify_scan_point_and_checkpoint_before_restart", "route_patch": ""}]
    return recovery_options(evidence["failure_class"])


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
                "route_patch": "",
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
    if not _optional_string(arguments.get("coordinates")):
        return review("gaussian_recovery_requires_explicit_geometry_and_state")
    try:
        requested_state = explicit_state(arguments)
    except ValueError:
        return review("gaussian_recovery_requires_explicit_geometry_and_state")
    if plan.get("invalid_printed_state") or ("charge" in plan and requested_state != explicit_state(plan)):
        return review("gaussian_recovery_parent_state_mismatch")
    if (
        arguments.get("raw_text") or arguments.get("sections") or arguments.get("extra_route")
        or not (arguments.get("route") or (arguments.get("method") and arguments.get("basis")))
    ):
        return review("gaussian_recovery_requires_single_explicit_model")
    route = route_for_kind("input", arguments)
    if uses_checkpoint_geometry(route) or reads_checkpoint_guess(route):
        return review("gaussian_recovery_requires_explicit_geometry_and_state")
    keywords, marker, comment = route.partition("!")
    if re.search(r"(?i)\bscf\b", keywords) or re.search(r"[\r\n]", route):
        return review("gaussian_recovery_review_existing_scf_or_multiline_route")
    patched = keywords.rstrip() + " " + plan["options"][0]["route_patch"]
    if marker:
        patched += " !" + comment
    try:
        retry = render_gaussian_input("input", {**arguments, "route": patched})
    except ValueError as exc:
        return review(str(exc))
    if LINK1_SEPARATOR.search(retry.text):
        return review("gaussian_recovery_requires_single_explicit_model")
    rendered = _write_rendered_input("input", Path(str(arguments["output_path"])).absolute(), retry)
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
