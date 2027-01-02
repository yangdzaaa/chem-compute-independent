"""Prepare independent fixed-geometry calculations from one reviewed optimization."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

from .molecular_candidates import candidates
from .molecular_irc import check_spin, verify_thermal_source

Row = dict[str, Any]


def optimized_candidate(record: Row, seed: Row, settings: Row) -> Row:
    """Bind the evaluated Cartesian geometry, not the initial input, to the declared graph."""
    for name in ("charge", "multiplicity"):
        if name in settings and (type(settings[name]) is not int or settings[name] != seed[name]):
            raise ValueError("optimization_electronic_state_mismatch")
    if record.get("geometry_constraints"):
        raise ValueError("constrained_optimization_requires_review")
    xyz = f"{len(seed['atomnos'])}\noptimized\n{seed['coordinates']}\n"
    # The map indexes printed optimization atoms in the desired child order.
    # Verify the graph and derive the title from exactly the geometry we write.
    source = settings.get("optimization_source", {})
    order = source.get("atom_map", list(range(len(seed["atomnos"]))))
    if not isinstance(order, list):
        raise ValueError("candidate_atom_mapping_invalid")
    row, = candidates(xyz.encode(), {
        "smiles": settings["smiles"], "charge": seed["charge"], "multiplicity": seed["multiplicity"],
        "atom_maps": [order],
    }, single_frame=True)
    seed.update(atomnos=row["atomnos"], coordinates=row.pop("coordinates"))
    if settings.get("followup_kind") == "nmr":
        row["nmr_coordinates_angstrom"] = [
            [float(x) for x in line.split()[1:]] for line in seed["coordinates"].splitlines()
        ]
    row["spin_check"] = check_spin(record, settings.get("spin_tolerance"))
    return row


def solvent_on_gas_geometry(settings: Row) -> bool:
    """Explicit exception for an electronic SP, never for a solution-phase minimum."""
    if "single_point_approximation" not in settings:
        return False
    low, high = settings["electronic_model"], settings.get("single_point_model")
    if (settings["single_point_approximation"] != "solvent_on_gas_geometry"
            or low.get("environment") != "gas" or low.get("solvation_model") is not None
            or not isinstance(high, dict) or high.get("solvation_model") != "CPCM"
            or not isinstance(high.get("environment"), str) or high["environment"].casefold() == "gas"
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]{0,39}", high["environment"])):
        raise ValueError("explicit_cpcm_single_point_on_gas_geometry_required")
    return True


def solvent_hf_point(settings: Row) -> bool:
    """Same HF level, with only an explicit fixed-geometry medium change."""
    low = settings.get("electronic_model")
    point = settings.get("single_point_model")
    return (settings.get("single_point_approximation") == "solvent_on_gas_geometry"
            and settings.get("followup_kind") == "single_point"
            and isinstance(low, dict) and isinstance(point, dict)
            and low.get("method") in ("HF", "RHF", "UHF")
            and all(point.get(key) == low.get(key) for key in ("method", "basis")))


def point_level(engine: str, settings: Row) -> str:
    if solvent_hf_point(settings):
        return "SCF" if engine == "gaussian" else "FINAL"
    return settings["single_point_model"]["method"]


def followup_model(settings: Row, supported: Iterable[str]) -> Row | None:
    """Require a correlated method except for the explicit same-HF solvent SP."""
    separate = solvent_on_gas_geometry(settings)
    if separate and (settings.get("followup_kind") != "single_point"
                     or not {"charge", "multiplicity", "optimization_source"} <= settings.keys()):
        raise ValueError("explicit_gas_geometry_state_and_single_point_required")
    if "single_point_model" not in settings:
        return None
    low = settings["electronic_model"]
    model: Row = settings["single_point_model"]
    if (
        not isinstance(model, dict)
        or not isinstance(model.get("method"), str) or (model["method"] not in supported and not solvent_hf_point(settings))
        or (not separate and (model.get("environment") != low["environment"]
                              or model.get("solvation_model") != low.get("solvation_model")))
        or not isinstance(model.get("basis"), str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9+*().,_-]{0,79}", model["basis"])
        or model["basis"].casefold() in {"gen", "genecp"}
    ):
        raise ValueError("explicit_correlated_model_same_environment_required")
    return model


def validated_followup_record(
    request: Row, read_source: Callable[[str], tuple[bytes, str]], reader: Callable[..., Row],
) -> Row:
    """Apply the engine's full continuation checks in memory, without project writes."""
    engine, params = request["engine"], request["parameters"]
    pin = params["optimization_source"]
    resources = {"gaussian": {"memory", "nprocshared"}, "orca": {"nprocs", "maxcore_mb"}}[engine]
    allowed = {"optimization_source", "electronic_model", "single_point_model", "smiles", "spin_tolerance",
               "charge", "multiplicity"} | resources
    if params.get("followup_kind") == "single_point":
        point = params.get("single_point_model")
        if not isinstance(point, dict) or point.keys() - {"method", "basis", "environment", "solvation_model"}:
            raise ValueError("explicit_single_point_model_required")
        allowed.update({"followup_kind", "single_point_approximation"})
    elif "followup_kind" in params:
        if params["followup_kind"] != "nmr" or "single_point_model" in params:
            raise ValueError("choose_nmr_or_thermal_followup")
        if not {"charge", "multiplicity"} <= params.keys():
            raise ValueError("expected_optimization_electronic_state_required")
        allowed.add("followup_kind")
    if params.keys() - allowed:
        raise ValueError("unsupported_optimization_followup_option")
    if not isinstance(pin, dict) or not all(pin.get(key) for key in ("path", "expected_sha256", "expected_segment_sha256")):
        raise ValueError("reviewed_optimization_source_required")
    path, selected = pin["path"], pin.get("segment_index")
    if (type(selected) is not int or selected < 0 or request.get("source_path", path) != path
            or request.get("segment_index", selected) != selected):
        raise ValueError("optimization_source_selection_mismatch")
    if resources - params.keys():
        raise ValueError("explicit_followup_resources_required")
    if not isinstance(params.get("smiles"), str) or not params["smiles"].strip():
        raise ValueError("explicit_followup_smiles_required")
    model = params.get("electronic_model")
    if not isinstance(model, dict) or not all(model.get(k) for k in ("method", "basis", "environment")):
        raise ValueError("explicit_electronic_model_required")
    if not isinstance(request.get("output_stem"), str) or not request["output_stem"].strip():
        raise ValueError("followup_output_stem_required")
    raw, digest = read_source(path)
    if pin["expected_sha256"] != digest:
        raise ValueError("optimization_source_revision_mismatch")
    record = reader(path, raw, segment_index=selected, irc_role="optimization", irc_prepare=params)
    record["sha256"] = digest
    verify_thermal_source(pin, record, "optimization")
    return record


def validated_followup(
    request: Row, read_source: Callable[[str], tuple[bytes, str]], reader: Callable[..., Row],
) -> tuple[Row, dict[str, str]]:
    record = validated_followup_record(request, read_source, reader)
    inputs: dict[str, str] = record["inputs"]
    if request["parameters"].get("followup_kind") == "single_point":
        inputs = {"single_point": inputs["single_point"]}
    return record["optimized_candidate"], inputs


def save_followup(
    request: Row, row: Row, inputs: dict[str, str], save: Callable[[str, bytes], Row],
) -> None:
    """Label the child outputs with the new geometry, never the pre-optimization title."""
    engine = request["engine"]
    stem = request["output_stem"] + "-" + row["candidate_id"][:16]
    suffix = {"gaussian": ".gjf", "orca": ".inp"}[engine]
    # Rebuild these decks in memory when pairing the returned logs. A title
    # alone identifies geometry, not the optimization or the requested model.
    row["followup_parameters"] = request["parameters"]
    if "single_point_approximation" in request["parameters"]:
        row.update(single_point_approximation=request["parameters"]["single_point_approximation"],
                   solution_thermochemistry=False)
    row["artifacts"] = {
        role: save(stem + "-" + role + suffix, text.encode()) for role, text in inputs.items()
    }
    if "nmr" in inputs:
        model = request["parameters"]["electronic_model"]
        deck = row["artifacts"]["nmr"]
        row["review_sources"] = {"nmr": {
            "engine": engine, "kind": "nmr",
            **{key: model[key] for key in ("method", "basis", "environment", "solvation_model") if key in model},
            "nmr_followup": {
                "candidate_id": row["candidate_id"], "parameters": request["parameters"],
                "input": deck,
            },
        }}
        return
    row["review_sources"] = child_sources(engine, row["candidate_id"], inputs, request["parameters"])


def child_sources(engine: str, title: str, inputs: Row, settings: Row) -> dict[str, Row]:
    level = "SCF" if engine == "gaussian" else "FINAL"
    return {
        role: {"engine": engine, "candidate_id": title,
               "level": level if role == "frequency" else point_level(engine, settings)}
        for role in inputs
    }


def followup_inputs(
    request: Row, read_source: Callable[[str], tuple[bytes, str]], version: str,
    reader: Callable[..., Row], save: Callable[[str, bytes], Row],
) -> Row:
    row, inputs = validated_followup(request, read_source, reader)
    engine = request["engine"]
    pin = request["parameters"]["optimization_source"]
    path, digest = pin["path"], pin["expected_sha256"]
    save_followup(request, row, inputs, save)
    return {"status": "ok", "result": {
        "status": "complete", "engine": engine, "source_path": path, "source_sha256": digest,
        "optimization_source": pin, "reader": version, "candidates": [row], "scientifically_qualified": False,
    }}


def verify_nmr_followup(
    spec: Row, observed: Row, route: str, read: Callable[[str], tuple[bytes, str]],
    reader: Callable[..., Row],
) -> Row:
    """Regenerate the reviewed deck in memory. A copied output title cannot establish geometry."""
    from .molecular_analysis import finite
    from .molecular_irc import _rmsd

    pin = spec["nmr_followup"]
    if not isinstance(pin, dict) or set(pin) != {"input", "parameters", "candidate_id"} or spec["kind"] != "nmr":
        raise ValueError("generated_nmr_followup_required")
    tolerance = spec.get("max_rmsd_angstrom")
    if tolerance is None or not finite(tolerance) or tolerance <= 0:
        raise ValueError("positive_nmr_followup_rmsd_required")
    settings = pin["parameters"]
    if settings.get("followup_kind") != "nmr" or any(
        spec.get(k) != settings["electronic_model"].get(k)
        for k in ("environment", "solvation_model", "method", "basis")
    ):
        raise ValueError("nmr_followup_model_mismatch")
    engine = spec["engine"]
    request = {"engine": engine, "output_stem": "review", "parameters": settings}
    candidate, inputs = validated_followup(request, read, reader)
    content, digest = read(pin["input"]["path"])
    if digest != pin["input"]["sha256"] or content != inputs["nmr"].encode():
        raise ValueError("nmr_followup_input_revision_mismatch")
    prefix = "#" if engine == "gaussian" else "!"
    expected = next(line for line in inputs["nmr"].splitlines() if line.startswith(prefix))
    if " ".join(expected.casefold().split()) != route.casefold():
        raise ValueError("nmr_followup_route_mismatch")
    if observed["sample_count"] != 1:
        raise ValueError("one_nmr_followup_sample_required")
    path = observed["path"]
    record = reader(
        path, read(path)[0], segment_index=observed["segment"], irc_role="single_point",
        summary_level="SCF" if engine == "gaussian" else "FINAL",
    )
    if candidate["candidate_id"] != pin["candidate_id"] or record.get("echoed_candidate_id") != pin["candidate_id"]:
        raise ValueError("nmr_followup_candidate_mismatch")
    if list(record["state"]) != [candidate["charge"], candidate["multiplicity"]]:
        raise ValueError("nmr_followup_state_mismatch")
    spin = check_spin(record, settings.get("spin_tolerance"))
    if any(list(numbers) != candidate["atomnos"] for numbers, _ in record["frames"]):
        raise ValueError("nmr_followup_atom_order_mismatch")
    distances = [
        _rmsd(candidate["atomnos"], candidate["nmr_coordinates_angstrom"], xyz)
        for _, xyz in record["frames"]
    ]
    if not distances or any(not finite(rmsd) or rmsd > tolerance for rmsd in distances):
        raise ValueError("nmr_followup_geometry_mismatch")
    return {
        "candidate_id": pin["candidate_id"], "atom_map": candidate["atom_map"],
        "charge": candidate["charge"], "multiplicity": candidate["multiplicity"],
        "input_path": pin["input"]["path"], "input_sha256": digest,
        "optimization_source": settings["optimization_source"], "spin_check": spin,
        "atomnos": candidate["atomnos"], "rmsd_angstrom": max(distances), "max_rmsd_angstrom": tolerance,
    }
