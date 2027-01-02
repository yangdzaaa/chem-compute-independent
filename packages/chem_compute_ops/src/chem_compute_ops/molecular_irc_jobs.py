"""Prepare independent molecular jobs from a selected IRC or TS output."""

from __future__ import annotations

import re
from hashlib import sha256
from pathlib import Path
from typing import Any

from chem_compute_core.molecular_analysis import finite, identity
from chem_compute_core.molecular_irc import (
    ROLES,
    PathReader,
    _rmsd,
    assess_paths,
    cartesian_imaginary_mode,
    check_isotopes,
    check_minimum_modes,
    check_model,
    check_spin,
    continuation_seed,
    expected_bonds,
    mapped_frames,
    mode_recovery,
    molecular_bonds,
    verify_thermal_source,
)
from chem_compute_core.molecular_reactions import (
    _bind_frequency,
    _paired_hess,
    project_irc_mode,
)

_OUTPUT_ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError)


def _directions(settings: dict[str, Any]) -> list[str]:
    selected = settings.get("directions", list(ROLES[:2]))
    if (not isinstance(selected, list) or not selected or len(selected) > 2
            or any(direction not in ROLES[:2] for direction in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("distinct_irc_directions_required")
    return selected


def prepare_irc_jobs(service, request):
    settings = request["parameters"]["prepare"]
    engine = request["engine"]
    version, reader = service.readers[engine]
    phase = settings["phase"]
    stem = request["output_stem"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,89}", stem):
        raise ValueError("irc_input_stem_must_be_a_basename")
    if phase in {"next", "mode_seeds"} or (phase in {"frequency", "paths", "endpoint"} and "irc" in settings):
        irc = settings["irc"]
        model = settings["electronic_model"]
        if irc.get("electronic_model", model) != model:
            raise ValueError("irc_preparation_electronic_model_mismatch")
        settings = {**settings, "spin_tolerance": irc.get("spin_tolerance", settings.get("spin_tolerance"))}
    if phase in {"next", "paths", "endpoint"} and "source_path" not in request and request.get("task_id"):
        resolved = _task_log(service, engine, {k: request[k] for k in ("task_id", "segment_index") if k in request})
        if "path" not in resolved:
            raise ValueError("irc_preparation_collected_parent_task_required")
        request = dict(request, source_path=resolved["path"], segment_index=resolved["segment_index"])
        if settings.get("expected_sha256", resolved["expected_sha256"]) != resolved["expected_sha256"]:
            raise ValueError("irc_preparation_source_revision_mismatch")
        settings = dict(settings, expected_sha256=resolved["expected_sha256"])
    if phase == "next":
        return _next_jobs(service, request, settings, stem)
    if phase == "frequency":
        optimization = dict(settings["optimization"])
        if not optimization.get("path") or request.get("source_path", optimization["path"]) != optimization["path"] or (
            request.get("segment_index", optimization.get("segment_index")) != optimization.get("segment_index")
        ):
            raise ValueError("optimization_source_selection_mismatch")
        if "task_id" in request:
            if optimization.get("task_id", request["task_id"]) != request["task_id"]:
                raise ValueError("optimization_task_selection_mismatch")
            optimization["task_id"] = request["task_id"]
        mapping = settings.get("parent_atom_map", list(range(len(settings["irc"]["atomnos"]))))
        job = _frequency_job(service, engine, version, reader, service._source, settings, optimization,
                             mapping, stem, "ts")
        waiting = job["status"] != "freq_ready"
        return {"status": "ok", "result": {
            "status": job["status"] if waiting else "inputs_ready", "engine": engine, "phase": phase,
            "jobs": [] if waiting else [job], "source": job["optimization"], "scientifically_qualified": False,
            **({"existing": job} if waiting else {}),
        }}
    if phase == "paths":
        role = "transition_state"
        directions = _directions(settings)
        if type(settings["max_steps"]) is not int or settings["max_steps"] < 2:
            raise ValueError("irc_max_steps_must_be_at_least_two")
    elif phase == "mode_seeds":
        if not settings.get("expected_sha256") or type(request.get("segment_index")) is not int:
            raise ValueError("pinned_ts_segment_required_for_displacements")
        role, directions = "transition_state", []
    elif phase == "endpoint":
        role = settings["direction"]
        if role not in ("forward", "reverse"):
            raise ValueError("irc_endpoint_direction_required")
        directions = [role]
    else:
        raise ValueError("unknown_irc_preparation_phase")
    names = {
        direction: f"{stem}-{direction}" + ("-minimum" if phase == "endpoint" else "")
        for direction in directions
    }
    spec = _parent_spec(request, settings)
    if role == "transition_state":
        record, source, title = _transition_state(service, engine, version, reader, service._source,
                                                   spec, settings, names or None)
    else:
        record, source, title = _read_output(service, engine, version, reader, service._source,
                                             spec, role, settings, names)
    if phase == "mode_seeds":
        result = _mode_jobs(service, engine, record, source, settings, reader, stem)
        return {"status": "ok", "result": result}
    # Direct paths and endpoints use the printed order. If the user already
    # supplied a state (e.g. copied from next), do not silently ignore it.
    charge, multiplicity = record["state"]
    expected = settings.get("irc", {})
    for key, actual in (("charge", charge), ("multiplicity", multiplicity)):
        for declared in (settings, expected):
            if key in declared and (type(declared[key]) is not int or declared[key] != actual):
                raise ValueError(role + "_state_mismatch")
    if "isotope_masses_amu" in expected:
        raise ValueError("irc_seed_requires_explicit_isotope_input")
    printed = record["frames"][-1][0]
    source.update(charge=charge, multiplicity=multiplicity, printed_atomnos=printed)
    if "atomnos" in expected:
        order = settings.get("parent_atom_map", list(range(len(printed))))
        mapped_frames(record, order, expected["atomnos"], role)
        source["canonical_to_printed"] = order
    held = {}
    if phase == "paths":
        for direction, name in names.items():
            row = {"status": "blocked", "task_id": name}
            if _existing_attempt(service, engine, name, record["inputs"][direction], row, standalone_deck=True):
                held[direction] = row
                continue
            if artifact := _existing_path_artifact(service, engine, name):
                held[direction] = dict(row, reason="review_existing_irc_artifact", path=artifact)
    jobs = [_write_job(service, engine, name, direction, phase, record["inputs"][direction])
            for direction, name in names.items() if direction not in held]
    status = "inputs_ready" if not held else "partial" if jobs else "blocked"
    return {"status": "ok", "result": {
        "status": status, "engine": engine, "phase": phase, "source": source,
        **({"held_directions": held} if held else {}),
        "input_origin_marker": title, "jobs": jobs, "scientifically_qualified": False,
    }}


def _existing_path_artifact(service, engine, name):
    """Untracked output or checkpoint collisions require review, not automatic reuse."""
    from chem_compute_ops.project_file_store import ProjectFileError

    for suffix in (".log", ".out", ".chk" if engine == "gaussian" else ".gbw"):
        try:
            with service.files.open_binary(name + suffix):
                return name + suffix
        except ProjectFileError as exc:
            if exc.status_code != 404:
                raise
    return None


def _parent_spec(request, settings):
    return {
        "path": request["source_path"], "task_id": request.get("task_id"),
        "segment_index": request.get("segment_index"),
        **{key: settings[key] for key in ("candidate_id", "expected_segment_sha256", "expected_sha256") if key in settings},
        **({"expected_trajectory_sha256": settings["expected_trajectory_sha256"]}
           if "expected_trajectory_sha256" in settings else {}),
    }


def _read_output(
    service: Any, engine: str, version: str, reader: Any, snapshot: Any, spec: dict[str, Any], role: str,
    settings: dict[str, Any], names: dict[str, str] | None = None, *, optimization_identity: Any = None,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    path = spec["path"]
    source_bytes, digest = snapshot(path)
    if spec.get("expected_sha256") not in (None, digest):
        raise ValueError("irc_preparation_source_revision_mismatch")
    source: dict[str, Any] = {"path": path, "sha256": digest, "reader": version, "role": role}
    if task_id := spec.get("task_id"):
        source.update(_task_source(service, engine, task_id, path, digest, len(source_bytes),
                                   segment_index=spec.get("segment_index")))
        for key in ("task_analysis_id", "calculation_id"):
            if key in spec and source.get(key) != spec[key]:
                raise ValueError("task_analysis_identity_mismatch")
    selected = spec.get("segment_index")
    if selected is None:
        selected = source.get("task_segment_index")
    origin = [
        engine, role, digest, selected, source.get("task_id"), source.get("calculation_id"),
    ]
    if optimization_identity is not None:
        origin.append(optimization_identity)
    title = "IRC-origin-" + identity(origin)
    if role == "optimization" and settings["phase"] == "frequency":
        title = identity(["irc-frequency.v1", origin, settings["seed_role"], settings["electronic_model"]])
    options = {"irc_prepare": {**settings, "stems": names, "title": title}} if names is not None else {}
    if engine == "orca" and role in {"forward", "reverse"}:
        options["irc_source"] = snapshot
    record = reader(
        path, source_bytes, segment_index=selected, irc_role=role,
        **options,
    )
    source["segment"] = record["segment"]
    if role in ("optimization", "frequency") or "candidate_id" in spec or "expected_segment_sha256" in spec:
        verify_thermal_source(spec, {**record, "sha256": digest}, role)
        source.update({k: spec[k] for k in ("candidate_id", "expected_segment_sha256") if k in spec})
    if "expected_trajectory_sha256" in spec and (
        not record.get("trajectory") or record["trajectory"]["sha256"] != spec["expected_trajectory_sha256"]
    ):
        raise ValueError(role + "_trajectory_revision_mismatch")
    if trajectory := record.get("trajectory"):
        if task_id:
            _task_source(service, engine, task_id, trajectory["path"], trajectory["sha256"], trajectory["bytes"])
        source["trajectory"] = trajectory
    return record, source, title


def _transition_state(service, engine, version, reader, snapshot, spec, settings, names):
    if "optimization" not in settings:
        return _read_output(service, engine, version, reader, snapshot, spec, "transition_state", settings, names)
    return _frequency_pair(service, engine, version, reader, snapshot, spec, settings,
                           settings["optimization"], settings.get("parent_atom_map"), names)


def _frequency_pair(
    service: Any, engine: str, version: str, reader: Any, snapshot: Any, spec: dict[str, Any],
    settings: dict[str, Any], optimization: dict[str, Any], mapping: list[int] | None,
    names: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    refined, refined_source, _ = _read_output(service, engine, version, reader, snapshot, optimization,
                                              "optimization", settings)
    if refined.get("energy_scope", "molecular") != "molecular":
        raise ValueError("molecular_irc_seed_required")
    if refined.get("geometry_constraints"):
        raise ValueError(engine + "_irc_seed_constraints_require_review")
    check_model(refined["route"], settings["electronic_model"])
    check_spin(refined, settings.get("spin_tolerance"))
    link = [refined_source.get("task_id"), refined_source.get("calculation_id"),
            refined_source["sha256"], refined["segment"]["segment_index"], optimization.get("atom_map")]
    frequency, source, title = _read_output(service, engine, version, reader, snapshot, spec,
                                            "frequency", settings, names, optimization_identity=link)
    binding = _bind_frequency(
        _handoff_record(source, frequency), _handoff_record(refined_source, refined), optimization,
    )
    if (masses := settings.get("irc", {}).get("isotope_masses_amu")) is not None:
        if mapping is None:
            mapping = list(range(len(masses)))
        check_isotopes(masses, refined, [binding["atom_map"][i] for i in mapping])
    source.update(optimization={
        **_handoff_source(refined_source, binding["atom_map"]),
        "max_rmsd_angstrom": binding["rmsd_limit_angstrom"],
        **({"task_id": refined_source["task_id"]} if "task_id" in refined_source else {}),
    }, optimization_frequency_rmsd_angstrom=binding["max_rmsd_angstrom"])
    frequency["optimization"] = binding
    return frequency, source, title


def _write_job(service, engine, name, direction, phase, text):
    return {
        "task_id": name, "direction": direction,
        "input": service._binary(_input_name(engine, name), text.encode("utf-8")),
        "task_family": "irc" if phase == "paths" else "opt_freq",
    }


def _reaction_request(
    request: dict[str, Any], settings: dict[str, Any], irc: dict[str, Any], origins: dict[str, Any],
) -> dict[str, Any]:
    """Build a pinned one-complex to one-complex request. No assumed populations or standard state."""
    options = settings["thermal"]
    required = {"label", "temperature_k", "reference", "target", "degeneracies"}
    if (not isinstance(options, dict) or required - options.keys()
            or options.keys() - required - {"irc_min_abs_mode_overlap", "irc_mode_source"}
            or not isinstance(options["label"], str) or not options["label"].strip()):
        raise ValueError("explicit_irc_thermal_conditions_and_label_required")
    if (not finite(options["temperature_k"]) or options["temperature_k"] <= 0
            or any(options[key] not in ("1atm", "1M") for key in ("reference", "target"))):
        raise ValueError("explicit_temperature_and_standard_states_required")
    counts = options["degeneracies"]
    if (not isinstance(counts, dict) or counts.keys() != origins.keys()
            or any(type(n) is not int or n < 1 for n in counts.values())):
        raise ValueError("positive_degeneracy_per_stationary_point_required")
    model = settings["electronic_model"]
    parameters = {k: model[k] for k in ("method", "basis", "environment", "solvation_model") if k in model}
    parameters.update({k: options[k] for k in ("temperature_k", "reference", "target")})
    parameters["ts_min_abs_imaginary_cm1"] = settings["min_imaginary_cm1"]
    if settings.get("spin_tolerance") is not None:
        parameters["spin_tolerance"] = settings["spin_tolerance"]
    if "irc_min_abs_mode_overlap" in options:
        limit = options["irc_min_abs_mode_overlap"]
        if not finite(limit) or not 0 < limit <= 1:
            raise ValueError("invalid_irc_mode_overlap_threshold")
        parameters["irc_min_abs_mode_overlap"] = limit
    common = {key: irc[key] for key in ("atomnos", "charge", "multiplicity", "isotope_masses_amu") if key in irc}
    species = {}
    for role, source in origins.items():
        conformer = {**source, "degeneracy": counts[role]}
        if role == "ts":
            conformer["irc"] = irc
            if "irc_mode_source" in options:
                companion = options["irc_mode_source"]
                if (request["engine"] != "orca" or "irc_min_abs_mode_overlap" not in parameters
                        or not isinstance(companion, dict) or not companion.get("path")
                        or not companion.get("expected_sha256")):
                    raise ValueError("pinned_orca_hess_and_mode_overlap_required")
                conformer["irc_mode_source"] = companion
        species[role] = {**common, "role": "ts" if role == "ts" else "minimum", "conformers": [conformer]}
    parameters.update(species=species, reactions=[{
        "label": options["label"], "reactants": {"reactant": 1}, "products": {"product": 1}, "ts": "ts",
    }])
    return {"operation": "reaction_free_energies", "project_root": request["project_root"],
            "engine": request["engine"], "parameters": parameters}


def _stationary_xyz(
    service: Any, stem: str, origins: dict[str, Any], checked: dict[str, Any], ts_coordinates: Any,
) -> dict[str, Any]:
    """Write the verified minima, not the terminal path points, in the user's common atom order."""
    from io import StringIO

    import numpy as np
    from ase import Atoms
    from ase.io import write

    artifacts = {}
    for role, source in origins.items():
        xyz = ts_coordinates if role == "ts" else checked["records"][role]["last_angstrom"]
        atoms = Atoms(numbers=checked["atomnos"], positions=xyz, masses=checked.get("isotope_masses_amu"), info={
            "charge": checked["charge"], "multiplicity": checked["multiplicity"], "stationary_role": role,
            "source_sha256": "sha256:" + source["expected_sha256"], "source_segment_index": source["segment_index"],
        })
        # XYZ rows use the common IRC order. Keep the printed row of each
        # stationary atom, and the parent row if frequency was a separate job.
        printed = source["atom_map"]
        atoms.arrays["source_index"] = np.asarray(printed, dtype=int)
        if optimization := source.get("optimization"):
            atoms.info.update(
                optimization_sha256="sha256:" + optimization["expected_sha256"],
                optimization_segment_index=optimization["segment_index"],
            )
            atoms.arrays["optimization_index"] = np.asarray(
                [optimization["atom_map"][i] for i in printed], dtype=int
            )
        stream = StringIO()
        write(stream, atoms, format="extxyz")
        raw = stream.getvalue().encode()
        artifacts[role] = service._binary(f"{stem}-{role}-{sha256(raw).hexdigest()[:12]}.extxyz", raw)
    return artifacts


def _task_log(service: Any, engine: str, spec: dict[str, Any]) -> dict[str, Any]:
    """A pending task stays pending. Only an analyzed, uniquely bound segment replaces a missing path."""
    from .molecular_summaries import registered_log, task_segment

    task_id = spec.get("task_id")
    if "path" in spec or not task_id:
        return spec
    record = service.read_task(task_id) if service.read_task else None
    if not record or not (record.get("operation_results") or {}).get("analyze"):
        return spec
    if record.get("local_terminal_confirmed") and record.get("local_process_status") in {"failed", "timeout"}:
        return spec
    request = dict(operation="from_task", task_id=task_id, engine=engine)
    task, record, result, parsed = service._task_source(request)
    path, digest = registered_log(service, request, task, record, result)
    segment = task_segment(parsed)
    if segment is None or spec.get("segment_index", segment) != segment:
        raise ValueError("task_segment_mismatch")
    if spec.get("expected_sha256", digest) != digest:
        raise ValueError("irc_preparation_source_revision_mismatch")
    return {**spec, "path": path, "segment_index": segment, "expected_sha256": digest}


def review_bidirectional(service, request, reader):
    """Expose printed path endpoints without treating them as stationary points."""
    path, params = request.get("source_path"), request["parameters"]
    if (not path or request["engine"] != "gaussian" or params["review_bidirectional"] is not True
            or set(params) - {"review_bidirectional", "expected_sha256"}):
        raise ValueError("separate_gaussian_path_review_required")
    raw, digest = service._source(path)
    result = dict(status="blocked", scientifically_qualified=False, path=path, sha256=digest)
    if "expected_sha256" in params and params["expected_sha256"] != digest:
        return dict(result, reason="irc_source_revision_mismatch")
    index = request.get("segment_index")
    if index is None:
        inventory = reader(path, raw, irc_role="path_inventory")
        if inventory["segment_count"] != 1:
            return dict(result, status="select_segment", **inventory,
                        next_action="review_routes_and_lines_then_set_segment_index_and_parameters_expected_sha256")
        index = 0
    branches, sources = {}, {}
    try:
        for role in ROLES[:2]:
            data = reader(path, raw, segment_index=index, irc_role=role)
            if data.get("path_direction") != role:
                raise ValueError("both_directions_in_same_segment_required")
            numbers = data["frames"][0][0]
            xyz = mapped_frames(data, list(range(len(numbers))), numbers, role)
            branches[role] = dict(points=data["points"], first_angstrom=xyz[0].tolist(),
                                  last_angstrom=xyz[-1].tolist(), atomnos=numbers)
            sources[role] = dict(path=path, segment_index=index, expected_sha256=digest,
                                 expected_segment_sha256=data["segment"]["segment_sha256"])
        if branches["forward"]["atomnos"] != branches["reverse"]["atomnos"]:
            raise ValueError("irc_atom_order_mismatch")
    except ValueError as exc:
        return dict(result, reason=str(exc))
    return dict(result, status="path_only", path_sources=sources, branches=branches,
                segment=data["segment"], state=data["state"], route=data["route"],
                origin_rmsd_angstrom=_rmsd(numbers, *(b["first_angstrom"] for b in branches.values())),
                next_action="verify_atom_maps_and_compare_with_two_independent_optimized_frequency_minima")


def check_irc_request(
    request: dict[str, Any], parameters: dict[str, Any], read: PathReader,
) -> dict[str, Any]:
    """Keep one requested direction in memory until the four-source match is complete."""
    selection = (request.get("parameters") or {}).get("path_scene")
    if selection is None:
        return assess_paths(parameters, read)
    selected: dict[str, Any] = {}

    def collect(spec: dict[str, Any], role: str) -> dict[str, Any]:
        record = read(spec, role)
        if isinstance(selection, dict) and selection.get("direction") == role and role in ROLES[:2]:
            selected["frames"] = record["frames"]
        return record

    checked = assess_paths(parameters, collect)
    try:
        checked["path_scene"] = _branch_scene(request["engine"], selection, checked, selected)
    except ValueError as exc:
        checked["path_scene"] = {"status": "blocked", "reason": str(exc)}
    return checked


def _branch_scene(
    engine: str, selection: dict[str, Any], report: dict[str, Any], selected: dict[str, Any],
) -> dict[str, Any]:
    from chem_compute_core.molecular_scene import MolecularScene

    if report["status"] != "matched" or "electronic_model" not in report:
        raise ValueError("irc_scene_requires_matched_endpoints_and_model")
    if not selected or set(selection) - {"direction", "path_frame_index"}:
        raise ValueError("irc_scene_requires_one_path_direction")
    role = selection["direction"]
    record = report["records"][role]
    size = record["frame_count"]
    index = selection.get("path_frame_index", 0)
    if type(index) is not int or not 0 <= index < size or size > 10000:
        raise ValueError("invalid_irc_scene_frame_or_size")
    if len(record["points"]) != size - 1:
        raise ValueError("irc_scene_point_count_mismatch")
    path_frames = [{"kind": "origin", "path_frame_index": 0}]
    for i, point in enumerate(record["points"], 1):
        row = {"kind": "path_point", "printed_point": point, "path_frame_index": i}
        if "irc_iterations" in record:
            row.update(record["irc_iterations"][i - 1], kind="iteration")
        path_frames.append(row)
    source = {
        "engine": engine, "direction": role, "endpoint": report["assignment"][role],
        "unit": "angstrom", "path_frames": path_frames,
        "scientifically_qualified": False,
        **{k: report[k] for k in ("charge", "multiplicity", "electronic_model", "energy_scope",
                                 "isotope_masses_amu", "layer_model") if k in report},
        **{k: record[k] for k in ("path", "sha256", "segment", "reader", "atom_map", "trajectory",
                                 "checkpoint_origin", "spin_check") if k in record},
        "witnesses": {
            name: {k: rec[k] for k in ("path", "sha256", "segment", "trajectory", "atom_map", "optimization")
                   if k in rec}
            for name, rec in report["records"].items()
        },
    }
    scene = MolecularScene(
        scene_id="irc." + identity(source), atomnos=report["atomnos"], source=source,
        title=f"{engine} IRC: {role} to {source['endpoint']}", frame_index=index,
        frames=mapped_frames(selected, record["atom_map"], report["atomnos"], role).tolist(),
    )
    return {"status": "available", "scene_identity": scene.identity(), "document": scene.model_dump(mode="json")}


def _next_jobs(service, request, settings, stem):
    engine = request["engine"]
    version, reader = service.readers[engine]
    irc = settings["irc"]
    write_xyz = settings.get("write_stationary_xyz", False)
    if type(write_xyz) is not bool:
        raise ValueError("write_stationary_xyz_requires_boolean")
    directions = ROLES[:2]
    selected_directions = _directions(settings)
    assignment = irc["expected_assignment"]
    if set(assignment) != set(directions) or set(assignment.values()) != set(ROLES[2:]):
        raise ValueError("expected_assignment_requires_opposite_endpoints")
    outputs, minima = settings.get("paths", {}), settings.get("minima", {})
    retry = settings.get("retry_directions", [])
    retry_minima = settings.get("retry_minima", [])
    if set(outputs) - set(directions) or set(minima) - set(ROLES[2:]):
        raise ValueError("invalid_irc_preparation_roles")
    if not isinstance(retry, list) or set(retry) - outputs.keys():
        raise ValueError("irc_retry_requires_previous_direction_output")
    if not isinstance(retry_minima, list) or set(retry_minima) - minima.keys():
        raise ValueError("irc_retry_requires_previous_minimum_output")
    if set(retry) - set(selected_directions) or set(retry_minima) - {assignment[d] for d in selected_directions}:
        raise ValueError("irc_retry_outside_selected_directions")
    if type(settings["max_steps"]) is not int or settings["max_steps"] < 2:
        raise ValueError("irc_max_steps_must_be_at_least_two")
    numbers = irc["atomnos"]
    limit = irc["max_rmsd_angstrom"]
    if not finite(limit) or limit <= 0:
        raise ValueError("positive_irc_origin_rmsd_limit_required")
    model = settings["electronic_model"]
    snapshots: dict[str, tuple[bytes, str] | OSError | ValueError] = {}

    def snapshot(path: str) -> tuple[bytes, str]:
        if path not in snapshots:
            try:
                snapshots[path] = service._source(path)
            except (OSError, ValueError) as exc:
                snapshots[path] = exc
        result = snapshots[path]
        if isinstance(result, Exception):
            raise result
        return result

    def read(spec, role, names=None):
        return _read_output(service, engine, version, reader, snapshot, spec, role, settings, names)

    path_names = {direction: f"{stem}-{direction}" for direction in directions}
    parent, source, title = _transition_state(service, engine, version, reader, snapshot,
                                                _parent_spec(request, settings), settings, path_names)
    parent_map = settings.get("parent_atom_map", list(range(len(numbers))))
    origin = mapped_frames(parent, parent_map, numbers, "transition_state")[-1]
    if parent["state"] != [irc["charge"], irc["multiplicity"]]:
        raise ValueError("transition_state_state_mismatch")
    masses = irc.get("isotope_masses_amu")
    if masses is not None:
        check_isotopes(masses, parent, parent_map)

    rows, evidence, sources, plans = {}, {}, {}, {}
    frequency_seeds, path_geometry, minimum_geometry = {}, {}, {}
    for direction in directions:
        spec = outputs.get(direction)
        side = assignment[direction]
        row = rows[direction] = {"expected_endpoint": side, "status": "blocked"}
        if spec is None:
            if direction not in selected_directions:
                row.update(status="not_selected", deferred="irc")
                continue
            plans[direction] = ("paths", path_names[direction], parent["inputs"][direction], parent_map)
            continue
        try:
            spec = _task_log(service, engine, spec)
        except _OUTPUT_ERRORS as exc:
            row["reason"] = str(exc)
            continue
        if "task_id" in spec and "path" not in spec:
            failed = _await_collection(service, engine, spec["task_id"], row)
            if failed and direction in retry and spec["task_id"] != path_names[direction]:
                row["retry_source"] = {"task_id": spec["task_id"], "reason": row["reason"]}
                plans[direction] = ("paths", path_names[direction], parent["inputs"][direction], parent_map)
            continue
        try:
            name = path_names[direction] + "-minimum"
            optimize = direction in selected_directions and (side not in minima or side in retry_minima)
            record, branch, marker = read(spec, direction, {direction: name} if optimize else None)
            # No coordinates are taken from a failed branch when starting
            # over from the TS. Successful branches still require a full map.
            if "atom_map" not in spec:
                raise ValueError(direction + "_atom_map_required")
            mapping = spec["atom_map"]
            path_frames = _checked_frames(record, mapping, numbers, direction, parent["state"], model, masses, settings)
            distance = _rmsd(numbers, origin, path_frames[0])
            if distance > limit:
                raise ValueError(direction + "_origin_mismatch")
            path_geometry[direction] = path_frames
            row.update(path_source=branch, origin_rmsd_angstrom=distance)
            sources[direction] = _handoff_source(branch, mapping)
            evidence[direction] = _handoff_record(branch, record)
        except _OUTPUT_ERRORS as exc:
            reason = str(exc)
            row["reason"] = reason
            if reason.endswith("_orca_trajectory_evidence_required"):
                row["next_action"] = "collect_or_review_orca_direction_trajectory"
            if (
                direction in retry and spec.get("task_id") != path_names[direction]
                and reason in {direction + "_" + tag for tag in (
                    "gaussian_termination_invalid", "orca_termination_or_layer_invalid",
                    "incomplete_or_mixed_path", "point_geometry_missing",
                )}
            ):
                try:
                    prior, _, _ = read(spec, "retry_origin")
                    if prior["direction"] != direction:
                        raise ValueError(direction + "_retry_direction_mismatch")
                    first = _checked_frames(prior, spec.get("atom_map", parent_map), numbers,
                                            "retry_origin", parent["state"], model, masses, settings)[0]
                    distance = _rmsd(numbers, origin, first)
                    if distance > limit:
                        raise ValueError(direction + "_origin_mismatch")
                except _OUTPUT_ERRORS as conflict:
                    row.update(retry_blocker=str(conflict), next_action="verify_original_irc_input_and_ts_before_retry")
                    continue
                row["retry_source"] = {
                    "origin_rmsd_angstrom": distance, "direction": direction, "route": prior["route"],
                    "path": spec["path"], "sha256": snapshot(spec["path"])[1], "reason": reason,
                    **{key: spec[key] for key in ("task_id", "segment_index") if key in spec},
                }
                plans[direction] = ("paths", path_names[direction], parent["inputs"][direction], parent_map)
            continue
        if side not in minima:
            if direction not in selected_directions:
                row.update(status="not_selected", deferred="opt_freq")
                continue
            plans[direction] = ("endpoint", name, record["inputs"][direction], mapping)
            row["input_origin_marker"] = marker
            continue
        minimum = minima[side]
        try:
            minimum = _task_log(service, engine, minimum)
        except _OUTPUT_ERRORS as exc:
            row["reason"] = str(exc)
            continue
        if "task_id" in minimum and "path" not in minimum:
            failed = _await_collection(service, engine, minimum["task_id"], row)
            if failed and side in retry_minima and minimum["task_id"] != name:
                plans[direction] = ("endpoint", name, record["inputs"][direction], mapping)
                row["input_origin_marker"] = marker
            continue
        try:
            minimum_map = minimum["atom_map"]
            if "optimization" in minimum and "path" not in minimum:
                if direction not in selected_directions:
                    row.update(status="not_selected", deferred="freq")
                    continue
                frequency_seeds[direction] = (minimum["optimization"], minimum_map)
                continue
            if "optimization" in minimum:
                target, selected, _ = _frequency_pair(
                    service, engine, version, reader, snapshot, minimum, settings,
                    minimum["optimization"], minimum_map,
                )
            else:
                target, selected, _ = read(minimum, side)
            endpoint_frames = _checked_frames(target, minimum_map, numbers, side, parent["state"], model, masses, settings)
            check_minimum_modes(target, endpoint_frames[-1], side)
            minimum_geometry[side] = endpoint_frames[-1]
            sources[side] = _handoff_source(selected, minimum_map)
            evidence[side] = _handoff_record(selected, target)
            row.update(status="endpoint_collected", endpoint_source=selected)
        except _OUTPUT_ERRORS as exc:
            reason = str(exc)
            row["reason"] = reason
            if (
                "path" in minimum and side in retry_minima and minimum.get("task_id") != name
                and any(tag in reason for tag in ("termination", "stationary_point_missing"))
            ):
                plans[direction] = ("endpoint", name, record["inputs"][direction], mapping)
                row["input_origin_marker"] = marker

    handoff = {**irc, "electronic_model": model, "sources": sources}
    result = {
        "status": "blocked", "engine": engine, "phase": "next", "source": source,
        "input_origin_marker": title, "directions": rows, "irc": handoff,
        "jobs": [], "source_reads": len(snapshots), "scientifically_qualified": False,
    }
    if "directions" in settings:
        result["selected_directions"] = selected_directions
    if "single_point_model" in settings or "single_points" in settings:
        result["single_points"] = {"status": "waiting_for_endpoints"}
    if request.get("plot_path"):
        result["plot"] = {"status": "blocked", "reason": "irc_plot_requires_matched_endpoints"}
    if request["parameters"].get("path_scene") is not None:
        result["path_scene"] = {"status": "blocked", "reason": "irc_scene_requires_matched_endpoints_and_model"}
    if set(sources) == set(ROLES):
        checked = check_irc_request(request, handoff, lambda _, role: dict(evidence[role]))
        if "path_scene" in checked:
            result["path_scene"] = checked["path_scene"]
        result["endpoint_check"] = {
            key: checked[key] for key in ("status", "blockers", "assignment", "failed_source", "recovery")
            if key in checked
        }
        if checked["status"] == "matched":
            result["status"] = "endpoints_matched"
            origins = {"reactant": sources["reactant"], "product": sources["product"],
                       "ts": _handoff_source(source, parent_map)}
            if "thermal" in settings:
                result["reaction_request"] = _reaction_request(request, settings, handoff, origins)
            if "single_points" in result:
                correction = result["single_points"] = {"status": "blocked"}
                try:
                    if len(selected_directions) < 2:
                        raise ValueError("stationary_sp_requires_both_directions_selected")
                    if "reaction_request" not in result:
                        raise ValueError("stationary_sp_requires_explicit_thermal_conditions")
                    base = result["reaction_request"]
                    # Re-open the pinned inputs via the same analysis a user will run.
                    # A revision change since the endpoint read must stop preparation.
                    report = service.execute(base)["result"]
                    if report["status"] != "complete":
                        raise ValueError("complete_thermal_barrier_required_before_single_points")
                    _prepare_stationary_points(service, result, settings, origins, stem, snapshot, reader)
                except _OUTPUT_ERRORS as exc:
                    correction["reason"] = str(exc)
                result["source_reads"] = len(snapshots)
            if request.get("plot_path"):
                from .molecular_plots import save_irc_plot

                result["plot"] = save_irc_plot(service, request, engine, checked)
            if write_xyz:
                result["structures"] = _stationary_xyz(service, stem, origins, checked, origin)
        return {"status": "ok", "result": result}
    # One side may finish before the other. Do not hand off a minimum
    # inconsistent with that path, or infer uniqueness from a single pair.
    for direction in directions:
        side = assignment[direction]
        if side not in sources:
            continue
        row = rows[direction]
        try:
            alignment = _endpoint_alignment(irc, path_geometry[direction][-1], minimum_geometry[side])
            row["endpoint_preview"] = {
                **alignment, "scope": "one_branch_not_an_assignment", "status": "blocked",
                "atomnos": numbers, "minimum_atom_map": sources[side]["atom_map"],
                "path_atom_map": sources[direction]["atom_map"],
                "terminal_angstrom": path_geometry[direction][-1].tolist(),
                "optimized_angstrom": minimum_geometry[side].tolist(),
            }
            if "expected_bonds" in irc:
                wanted = expected_bonds(irc, side)
                row["endpoint_preview"]["expected_bonds"] = wanted
                if wanted != alignment["optimized_bonds"]:
                    raise ValueError(side + "_expected_connectivity_mismatch")
            if not alignment["geometry_consistent"]:
                raise ValueError("optimized_geometry_does_not_match_irc_endpoint")
            row["endpoint_preview"]["status"] = (
                "geometry_and_expected_bonds_consistent" if "expected_bonds" in irc else "geometry_only"
            )
        except _OUTPUT_ERRORS as exc:
            row.update(status="blocked", reason=str(exc), rejected_minimum=sources.pop(side))
    pending = set(frequency_seeds) | {d for d, plan in plans.items() if plan[0] == "endpoint"}
    thermal = settings.get("thermal") or {}
    if pending and ("irc_min_abs_mode_overlap" in thermal or "irc_mode_source" in thermal):
        status = "awaiting_opposite_irc"
        if all(d in evidence for d in directions):
            try:
                result.update(_initial_mode_preview(
                    engine, settings, source, parent, parent_map, origin, evidence, path_geometry, reader, snapshot,
                ))
                status = "confirmed"
            except _OUTPUT_ERRORS as exc:
                status = "blocked"
                result["mode_check"] = dict(status=status, reason=str(exc), recovery=mode_recovery(str(exc)))
        else:
            result["mode_check"] = dict(status=status, missing=[d for d in directions if d not in evidence])
        if status != "confirmed":
            for direction in pending:
                rows[direction].update(status=status, reason=result["mode_check"].get("reason", status))
                plans.pop(direction, None)
            frequency_seeds.clear()
    if "expected_bonds" in irc:
        # A direction label is not an endpoint identity. Use exactly the same
        # mapped terminal connectivity that the final assignment will require.
        observed = {}
        for direction in directions:
            if direction not in frequency_seeds and plans.get(direction, (None,))[0] != "endpoint":
                continue
            side = assignment[direction]
            try:
                scale = irc["bond_scale"]
                if not finite(scale) or scale <= 0:
                    raise ValueError("positive_irc_bond_scale_required")
                bonds = molecular_bonds(numbers, path_geometry[direction][-1], scale)
                wanted = expected_bonds(irc, side)
                observed[direction] = (bonds, wanted)
                rows[direction].update(terminal_bonds=bonds, expected_bonds=wanted)
                if bonds != wanted:
                    raise ValueError("irc_terminal_connectivity_mismatch")
            except _OUTPUT_ERRORS as exc:
                rows[direction].update(status="blocked", reason=str(exc))
                plans.pop(direction, None)
                frequency_seeds.pop(direction, None)
        if len(observed) == 2:
            forward, reverse = observed["forward"], observed["reverse"]
            if forward[0] != reverse[0] and forward == (reverse[1], reverse[0]):
                result["assignment_candidate"] = {"forward": assignment["reverse"], "reverse": assignment["forward"]}
    for direction, (optimization, mapping) in frequency_seeds.items():
        side, row = assignment[direction], rows[direction]
        try:
            job = _frequency_job(service, engine, version, reader, snapshot, settings, optimization,
                                 mapping, stem, side, path_geometry[direction][-1])
            row.update(status=job["status"], task_id=job["task_id"])
            if job["status"] == "freq_ready":
                result["jobs"].append({**job, "direction": direction, "expected_endpoint": side})
            else:
                row.update(existing=job)
        except _OUTPUT_ERRORS as exc:
            row.update(status="blocked", reason=str(exc))
    result["source_reads"] = len(snapshots)
    for direction, (phase, name, text, mapping) in plans.items():
        row = rows[direction]
        try:
            if _existing_attempt(service, engine, name, text, row):
                continue
            if (phase == "paths" and row.get("retry_source", {}).get("path")
                    and (artifact := _existing_path_artifact(service, engine, name))):
                row.update(reason="review_existing_irc_artifact", path=artifact)
                continue
            job = _write_job(service, engine, name, direction, phase, text)
        except _OUTPUT_ERRORS as exc:
            row["reason"] = str(exc)
            continue
        job.update(atom_map=mapping, expected_endpoint=assignment[direction])
        if "retry_source" in row:
            job.update(retry_source=row["retry_source"], restart_from="transition_state")
        result["jobs"].append(job)
        row.update(status="irc_ready" if phase == "paths" else "opt_freq_ready", task_id=name)
    if result["jobs"]:
        waiting = {"blocked", "awaiting_output", "awaiting_opposite_irc"}
        result["status"] = "partial" if any(row["status"] in waiting for row in rows.values()) else "inputs_ready"
    elif any(row["status"] == "awaiting_output" for row in rows.values()):
        result["status"] = "awaiting_output"
    elif any(row["status"] == "endpoint_collected" for row in rows.values()) and any(
        row["status"] == "not_selected" for row in rows.values()
    ):
        result["status"] = "partial"
    return {"status": "ok", "result": result}


def _mode_jobs(
    service: Any, engine: str, parent: dict[str, Any], source: dict[str, Any], settings: dict[str, Any],
    reader: Any, stem: str,
) -> dict[str, Any]:
    """Use the reviewed scene only as a selection; derive both geometries again from the pinned output."""
    from chem_compute_core.molecular_analysis import checked_mode_document, vibration_frames

    review = settings["mode_review"]
    amplitude = review["amplitude_angstrom"]
    if (not finite(amplitude) or amplitude <= 0 or review.get("displacement_convention") != "cartesian"
            or review.get("unit") != "angstrom"):
        raise ValueError("positive_reviewed_cartesian_amplitude_required")
    irc = settings["irc"]
    if parent["state"] != [irc["charge"], irc["multiplicity"]]:
        raise ValueError("transition_state_state_mismatch")
    if "isotope_masses_amu" in irc:
        raise ValueError("irc_seed_requires_explicit_isotope_input")
    mapping = settings.get("parent_atom_map", list(range(len(irc["atomnos"]))))
    xyz = mapped_frames(parent, mapping, irc["atomnos"], "transition_state")[-1]
    frame = (irc["atomnos"], xyz.tolist())
    # Confirm stationarity, mode inventory, threshold and electronic state
    # independently of any values sent back from the visualization host.
    continuation_seed(parent, "transition_state", settings)
    path, segment = source["path"], source["segment"]["segment_index"]
    raw, digest = service._source(path)
    if digest != source["sha256"]:
        raise ValueError("irc_preparation_source_revision_mismatch")
    binding = review.get("mode_binding")
    companion = settings.get("irc_mode_source")
    if binding is not None:
        if (binding["thermal_path"] != path or binding["thermal_segment_index"] != segment
                or binding["atom_map"] != mapping):
            raise ValueError("reviewed_mode_stationary_source_mismatch")
        for file, revision in binding["witnesses"].items():
            if service._source(file)[1] != revision:
                raise ValueError("vibration_witness_revision_mismatch")
        if binding["path"] != path and companion is None:
            companion = dict(path=binding["path"], expected_sha256=binding["sha256"])
    ref, index, expected = path, segment, digest
    if companion is not None:
        ref, index, expected = companion["path"], 0, companion["expected_sha256"]
        if engine != "orca" or not ref.lower().endswith(".hess"):
            raise ValueError("orca_hess_displacements_required")
    # Task-bound imports have a distinct analysis identity even for identical
    # bytes. Revalidate that task, never strip it or choose one by filename.
    mode_import = dict(operation="import", engine=engine, source_path=ref, segment_index=index)
    if "task_id" in review:
        if not review["task_id"] or review["task_id"] != source.get("task_id"):
            raise ValueError("reviewed_mode_task_mismatch")
        mode_import["task_id"] = review["task_id"]
    document = service.execute(mode_import)["document"]
    if document["source"]["sha256"] != expected or document["analysis_id"] != review["analysis_id"]:
        raise ValueError("reviewed_mode_source_revision_mismatch")
    if companion is not None:
        stationary = reader(path, raw, segment_index=segment, irc_role="stationary") if (
            "optimization" not in settings) else parent
        _paired_hess(stationary, document)
    data = document["data"]
    mode, _, _ = cartesian_imaginary_mode(data, min(parent["frequencies_cm1"]), frame, mapping)
    if mode != review["mode_index"] or data["vibfreqs"][mode] != review["frequency_cm1"]:
        raise ValueError("reviewed_mode_selection_mismatch")
    if binding is not None:
        checked_mode_document(document, dict(mode_binding=binding, mode_index=mode))
    elif review.get("frame_index") != len(data["atomcoords"]) - 1:
        raise ValueError("review_final_stationary_frame_required")
    # The same maximum Cartesian displacement normalization as the reviewed scene.
    animation = vibration_frames(document, mode_index=mode, amplitude_angstrom=amplitude, frame_count=4)
    frames = animation["frames"]
    if _rmsd(data["atomnos"], frames[1], frames[3]) < 1e-8:
        raise ValueError("indistinguishable_displaced_geometries")
    names, seeds = {}, {}
    for name, sign in (("plus", 1), ("minus", -1)):
        coordinates = frames[sign]
        molecular_bonds(data["atomnos"], coordinates, 1.0)  # reject coincident atoms
        shifted = {**parent, "frames": [(data["atomnos"], coordinates)]}
        deck = continuation_seed(shifted, "displaced", settings)
        tag = identity(["mode-seed.v1", digest, segment, document["analysis_id"], mode, amplitude, sign, mapping])
        names[name] = f"{stem}-{name}-{tag[:10]}"
        seeds[name] = dict(sign=sign, coordinates=deck["coordinates"], candidate_id=tag)
    prepared = reader(
        path, raw, segment_index=segment, irc_role="frequency" if "optimization" in settings else "transition_state",
        irc_prepare={**settings, "stems": names, "signed_seeds": seeds},
    )
    jobs, waiting = [], []
    for name, seed in seeds.items():
        text = prepared["inputs"][name]
        task_id = names[name]
        job: dict[str, Any] = dict(
            task_id=task_id, task_family="opt_freq", sign=seed["sign"], candidate_id=seed["candidate_id"],
            atom_map=mapping, review_source=dict(engine=engine, level="SCF" if engine == "gaussian" else "FINAL",
                                                 candidate_id=seed["candidate_id"], atom_map=mapping,
                                                 include_evidence=True),
        )
        if _existing_attempt(service, engine, task_id, text, job):
            waiting.append(job)
            continue
        job["input"] = service._binary(_input_name(engine, task_id), text.encode())
        jobs.append(job)
    return dict(
        status="inputs_ready" if not waiting else "partial" if jobs else "awaiting_output",
        engine=engine, phase="mode_seeds", source=source, mode_source=document["source"],
        mode_index=mode, frequency_cm1=review["frequency_cm1"], amplitude_angstrom=amplitude,
        interpretation="displaced_minimum_search_not_irc", scientifically_qualified=False,
        jobs=jobs, awaiting=waiting,
    )


def _initial_mode_preview(
    engine: str, settings: dict[str, Any], source: dict[str, Any], parent: dict[str, Any],
    mapping: list[int], origin: Any, evidence: dict[str, Any], geometry: dict[str, Any],
    reader: Any, snapshot: Any,
) -> dict[str, Any]:
    """Require opposing signed displacements before writing endpoint inputs when requested."""
    thermal = settings["thermal"]
    if "irc_mode_source" in thermal and (
        engine != "orca" or "irc_min_abs_mode_overlap" not in thermal or not isinstance(thermal["irc_mode_source"], dict)
    ):
        raise ValueError("pinned_orca_hess_and_mode_overlap_required")
    index = source["segment"]["segment_index"]
    record = {**parent, "path": source["path"], "frames": [(settings["irc"]["atomnos"], origin.tolist())]}
    if "irc_mode_source" in thermal and "optimization" not in settings:
        # A path-capable TS record need not carry scalar thermochemistry.
        # Validate any non-placeholder HESS scalars against the same stationary segment.
        raw, _ = snapshot(source["path"])
        stationary = reader(source["path"], raw, segment_index=index, irc_role="stationary")
        record.update(temperature=stationary["temperature"], electronic=stationary["electronic"])
    modes = parent["frequencies_cm1"]
    imaginary = [{"mode_index": i, "frequency_cm1": value} for i, value in enumerate(modes) if value < 0]
    if len(imaginary) != 1:
        raise ValueError("irc_seed_requires_one_confirmed_imaginary_frequency")
    row = {
        **source, "segment_index": index, "atom_map": mapping, "imaginary_modes": imaginary,
        **({"optimization": parent["optimization"]} if "optimization" in parent else {}),
        "imaginary_cm1": [imaginary[0]["frequency_cm1"]],
        "irc": {"records": {
            d: {**evidence[d], "first_angstrom": geometry[d][0], "second_angstrom": geometry[d][1]}
            for d in ROLES[:2]
        }},
    }
    project_irc_mode(engine, row, record, thermal, thermal["irc_min_abs_mode_overlap"], reader, snapshot)
    return {"mode_check": dict(status="confirmed", **row["irc_mode_alignment"]),
            "vibration_request": row["vibration_request"]}


def _endpoint_alignment(irc: dict[str, Any], endpoint: Any, minimum: Any) -> dict[str, Any]:
    """Compare mapped geometries, without assigning a chemical identity."""
    scale, numbers, limit = irc["bond_scale"], irc["atomnos"], irc["max_rmsd_angstrom"]
    if not finite(scale) or scale <= 0:
        raise ValueError("positive_irc_bond_scale_required")
    distance = _rmsd(numbers, endpoint, minimum)
    terminal = molecular_bonds(numbers, endpoint, scale)
    optimized = molecular_bonds(numbers, minimum, scale)
    return dict(rmsd_angstrom=distance, max_rmsd_angstrom=limit, bond_scale=scale,
                terminal_bonds=terminal, optimized_bonds=optimized,
                geometry_consistent=distance <= limit and terminal == optimized)


def _frequency_job(
    service: Any, engine: str, version: str, reader: Any, snapshot: Any, settings: dict[str, Any],
    optimization: dict[str, Any], mapping: list[int], stem: str, role: str, endpoint: Any = None,
) -> dict[str, Any]:
    """Make an independent Freq input; the result must still establish the mode inventory."""
    irc = settings["irc"]
    numbers = irc["atomnos"]
    limit = optimization.get("max_rmsd_angstrom")
    if (not optimization.get("expected_sha256") or not optimization.get("expected_segment_sha256")
            or type(optimization.get("segment_index")) is not int or optimization["segment_index"] < 0
            or limit is None or not finite(limit) or limit <= 0):
        raise ValueError("reviewed_optimization_and_frequency_rmsd_required")
    # Generated coordinates stay in optimization order; mapping is canonical-to-printed.
    if optimization.get("atom_map", list(range(len(numbers)))) != list(range(len(numbers))):
        raise ValueError("generated_frequency_requires_optimization_order")
    if "isotope_masses_amu" in irc:
        raise ValueError("irc_seed_requires_explicit_isotope_input")
    seed = {**settings, "phase": "frequency", "seed_role": role,
            "spin_tolerance": irc.get("spin_tolerance", settings.get("spin_tolerance"))}
    seed.pop("single_point_model", None)
    record, source, tag = _read_output(service, engine, version, reader, snapshot, optimization,
                                      "optimization", seed, {})
    if (type(irc["charge"]) is not int or type(irc["multiplicity"]) is not int
            or record["state"] != [irc["charge"], irc["multiplicity"]]):
        raise ValueError("optimization_electronic_state_mismatch")
    frame = mapped_frames(record, mapping, numbers, role)[-1]
    if endpoint is not None and not _endpoint_alignment(irc, endpoint, frame)["geometry_consistent"]:
        raise ValueError("optimized_geometry_does_not_match_irc_endpoint")
    text = record["inputs"]["frequency"]
    name = f"{stem}-{role}-freq-{tag[:10]}"
    job: dict[str, Any] = dict(
        status="blocked", task_id=name, task_family="freq", role=role, atom_map=mapping, candidate_id=tag,
        charge=irc["charge"], multiplicity=irc["multiplicity"], electronic_model=seed["electronic_model"],
        spin_check=check_spin(record, seed["spin_tolerance"]), optimization=optimization, source=source,
        review_source=dict(
            engine=engine, level="SCF" if engine == "gaussian" else "FINAL", candidate_id=tag),
    )
    if not _existing_attempt(service, engine, name, text, job):
        job.update(status="freq_ready", input=service._binary(_input_name(engine, name), text.encode()))
    return job


def _prepare_stationary_points(
    service: Any, result: dict[str, Any], settings: dict[str, Any], origins: dict[str, Any],
    stem: str, snapshot: Any, reader: Any,
) -> None:
    """Never infer a TS graph. Use the three matched, thermally qualified Cartesian frames."""
    from copy import deepcopy

    base = result["reaction_request"]
    engine = base["engine"]
    model = settings.get("single_point_model")
    if (not isinstance(model, dict) or not finite(model.get("max_rmsd_angstrom"))
            or model["max_rmsd_angstrom"] <= 0
            or model.keys() - {"method", "basis", "environment", "solvation_model", "max_rmsd_angstrom",
                                "spin_tolerance"}):
        raise ValueError("explicit_stationary_single_point_model_and_rmsd_required")
    supplied = settings.get("single_points", {})
    if not isinstance(supplied, dict) or supplied.keys() - origins.keys():
        raise ValueError("stationary_single_point_roles_required")
    corrected = deepcopy(base["parameters"])
    corrected["single_point_model"] = model
    plans = []
    for role, origin in origins.items():
        tag = identity(["stationary-sp.v1", engine, role, origin, settings["electronic_model"], model])
        raw, _ = snapshot(origin["path"])
        parsed = reader(
            origin["path"], raw, segment_index=origin["segment_index"],
            irc_role="frequency" if "optimization" in origin else "stationary",
            irc_prepare={**settings, "phase": "stationary_sp", "title": tag},
        )
        if role in supplied:
            ref = supplied[role]
            if (not isinstance(ref, dict) or not ref.get("path") or not ref.get("expected_sha256")
                    or type(ref.get("segment_index")) is not int or ref["segment_index"] < 0
                    or not ref.get("expected_segment_sha256") or ref.get("candidate_id") != tag
                    or ref.get("atom_map", origin["atom_map"]) != origin["atom_map"]):
                raise ValueError("reviewed_stationary_sp_source_required:" + role)
            corrected["species"][role]["conformers"][0]["single_point"] = {**ref, "atom_map": origin["atom_map"]}
        else:
            plans.append((role, tag, parsed["inputs"]["single_point"]))
    correction = result["single_points"]
    if not plans:
        result["comparison_request"] = {
            "operation": "reaction_free_energies", "project_root": base["project_root"],
            "parameters": dict(cases=[
                dict(id="thermal", engine=engine, parameters=base["parameters"]),
                dict(id="corrected", engine=engine, parameters=corrected),
            ], compare_single_point=[["thermal", "corrected"]]),
        }
        correction["status"] = "ready_for_comparison"
        return
    for role, tag, text in plans:
        name = f"{stem}-{role}-sp-{tag[:10]}"
        row: dict[str, Any] = dict(task_id=name, task_family="sp", role=role, atom_map=origins[role]["atom_map"],
                                  candidate_id=tag, review_source=dict(engine=engine, level=model["method"], candidate_id=tag))
        if _existing_attempt(service, engine, name, text, row):
            correction.setdefault("awaiting", []).append(row)
            continue
        row["input"] = service._binary(_input_name(engine, name), text.encode())
        result["jobs"].append(row)
    correction["status"] = "inputs_ready" if result["jobs"] else "awaiting_output"


def _input_name(engine: str, name: str) -> str:
    return name + {"gaussian": ".gjf", "orca": ".inp"}[engine]


def _existing_attempt(
    service: Any, engine: str, name: str, text: str, row: dict[str, Any], *, standalone_deck: bool = False,
) -> bool:
    record = service.read_task(name) if service.read_task else None
    if not record:
        return False
    digest = sha256(text.encode()).hexdigest()
    identity = record.get("input_identity") or {}
    # A locally imported output can share a label without being a run of
    # this deck. It does not authorize reuse; still check actual output paths.
    if (standalone_deck and record.get("output_origin") == "local_import" and not identity
            and not any(record.get(k) for k in ("local_run_id", "job_ids", "submission_uncertain"))):
        return False
    if (
        (record.get("context") or {}).get("engine") != engine
        or identity.get(_input_name(engine, name), {}).get("sha256") != digest
    ):
        raise ValueError("irc_task_id_in_use_choose_new_output_stem")
    if record.get("local_run_id") or record.get("job_ids") or record.get("submission_uncertain") or record.get("output_origin"):
        _await_collection(service, engine, name, row, record=record)
        return True
    return False


def _await_collection(service: Any, engine: str, task_id: str, row: dict[str, Any], *, record: Any = None) -> bool:
    if record is None and service.read_task:
        record = service.read_task(task_id)
    if not record or (record.get("context") or {}).get("engine") != engine:
        row.update(task_id=task_id, reason="irc_task_record_unavailable")
        return False
    if record.get("local_terminal_confirmed") and record.get("local_process_status") in {"failed", "timeout"}:
        row.update(task_id=task_id, project_status=record["local_process_status"],
                   reason="irc_local_task_confirmed_failed")
        return True
    row.update(status="awaiting_output", task_id=task_id, project_status=record.get("status"),
               reason="inspect_task_status_and_supply_collected_output")
    return False


def _checked_frames(record, mapping, numbers, direction, state, model, masses, settings):
    if record["state"] != state:
        raise ValueError(direction + "_state_mismatch")
    if record.get("energy_scope", "molecular") != "molecular":
        raise ValueError(direction + "_molecular_energy_scope_required")
    check_model(record["route"], model)
    check_spin(record, settings.get("spin_tolerance"))
    frames = mapped_frames(record, mapping, numbers, direction)
    if masses is not None:
        check_isotopes(masses, record, mapping)
    return frames


def _handoff_source(source: dict[str, Any], mapping: list[int]) -> dict[str, Any]:
    return {"path": source["path"], "expected_sha256": source["sha256"],
            "segment_index": source["segment"]["segment_index"], "atom_map": mapping,
            **({"expected_trajectory_sha256": source["trajectory"]["sha256"]} if "trajectory" in source else {}),
            **{key: source[key] for key in ("candidate_id", "expected_segment_sha256") if key in source},
            **({"optimization": source["optimization"]} if "optimization" in source else {})}


def _handoff_record(source: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    return {**{k: v for k, v in record.items() if k != "inputs"},
            **{k: source[k] for k in ("path", "sha256", "reader")}}


def _task_source(
    service: Any, engine: str, task_id: str, path: str, digest: str, size: int, *,
    segment_index: int | None = None,
) -> dict[str, Any]:
    record = service.read_task(task_id) if service.read_task else None
    if not record or record.get("output_origin") not in {"collected", "local_import"}:
        raise ValueError("irc_preparation_collected_parent_task_required")
    context = record.get("context") or {}
    workdir = (record.get("preparation_plan") or {}).get("local_bundle_dir") or context.get("workdir")
    outputs = record.get("output_identity") or {}
    analyzed_segment = None
    if (context.get("engine") != engine or not workdir
            or outputs.get(Path(path).name) != {"sha256": digest, "bytes": size}):
        raise ValueError("irc_preparation_parent_output_identity_mismatch")
    if (record["output_origin"] == "local_import" and len(outputs) == 1
            and (record.get("operation_results") or {}).get("analyze")):
        # An analysis task may own a separate workdir from the imported log.
        # Bind both explicit and recovered paths to its registered project file.
        from .molecular_summaries import registered_log, task_segment

        query: dict[str, Any] = dict(operation="from_task", engine=engine, task_id=task_id, source_path=path)
        if segment_index is not None:
            query["segment_index"] = segment_index
        task, current, result, parsed = service._task_source(query)
        analyzed_segment = task_segment(parsed)
        _, original_digest = registered_log(service, query, task, current, result)
        if original_digest != digest or any(
            current.get(key) != record.get(key) for key in ("calculation_id", "analysis_id")
        ):
            raise ValueError("irc_preparation_parent_output_identity_mismatch")
    elif Path(workdir) / Path(path).name != (service.files.root / path).resolve():
        raise ValueError("irc_preparation_parent_output_identity_mismatch")
    return {
        "task_id": task_id, "calculation_id": record.get("calculation_id"),
        "task_analysis_id": record.get("analysis_id"),
        **({"task_segment_index": analyzed_segment} if analyzed_segment is not None else {}),
        "parent_event_id": record.get("event_id"), "output_origin": record["output_origin"],
    }
