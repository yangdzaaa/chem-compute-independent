"""Existing VASP input, kpoint and potential ordering validation."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import re
from pathlib import Path

from chem_compute_vasp.band_path import (
    line_path_problems,
    read_line_path,
    render_line_path,
    validate_kpoints_line_path,
)
from chem_compute_vasp.calculation_analysis import incar_values
from chem_compute_vasp.input_validation import ldau_species_settings, parse_potcar_metadata_bytes
from chem_compute_vasp.input_validation import parse_potcar_metadata as parse_potcar_metadata
from chem_compute_vasp.magnetic_seeds import magmom_blocker, spin_start_review
from chem_compute_vasp.periodic_sampling import (
    boundary_geometry,
    grid_problems,
    kspacing_review,
    periodic_flags,
)
from chem_compute_vasp.text_output import parse_poscar_summary_text
from chem_mcp_shared import JsonDict, normalize_remote_target, optional_string

from servers.vasp_incar_profiles import DEFAULT_BAND_LINE_PATH
from servers.vasp_remote_audit import incomplete_snapshot, snapshot_gap

PARENT_METHOD_TAGS = {
    "ENCUT", "PREC", "EDIFF", "GGA", "METAGGA", "LASPH", "ADDGRID", "IVDW",
    "LDAU", "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ", "LMAXMIX",
    "LHFCALC", "HFSCREEN", "AEXX",
}
PARENT_SEPARATE_CHOICES = {
    "ISPIN", "LSORBIT", "LNONCOLLINEAR", "NUPDOWN", "NELECT", "ISMEAR", "SIGMA",
    "LDIPOL", "IDIPOL", "DIPOL",
}


def parent_method_review(values: dict[str, str], check: JsonDict, *, observed: str) -> JsonDict:
    """The same explicit INCAR choices for a static or fixed-density DOS preview."""
    # Never splice an incomplete array/continued assignment into a child input.
    proposed = {k: v for k, v in values.items() if k in PARENT_METHOD_TAGS}
    if any(not v or len(v) > 1024 or "\\" in v or "\x00" in v for v in proposed.values()):
        proposed = {}
    checked = set(check["checked"])
    echoed = set(check["echo_only"])
    return {
        "method_option": {
            "incar_overrides": proposed,
            f"{observed}_checked": sorted(proposed.keys() & checked),
            "echo_only": sorted(proposed.keys() & echoed),
            "input_only": sorted(proposed.keys() - checked - echoed),
        },
        "separate_choices": {
            k: v for k, v in values.items()
            if k in PARENT_SEPARATE_CHOICES and len(v) <= 128
        },
        "initial_magmom_declared": "MAGMOM" in values,
        "not_in_method_option": sorted(
            k for k in values.keys() - proposed.keys() if re.fullmatch(r"[A-Z][A-Z0-9_]{0,40}", k)
        )[:128],
    }


def _constraint_counts(structure: JsonDict | None) -> JsonDict | None:
    if not structure or not structure.get("parseable"):
        return None
    n = structure["atom_count"]
    if not structure["selective_dynamics"]:
        return {"fixed": 0, "partial": 0, "free": n, "active_dof": 3 * n}
    allowed = [sum(flags) for flags in structure["selective_flags"]]
    return {
        "fixed": allowed.count(0), "partial": sum(x in (1, 2) for x in allowed),
        "free": allowed.count(3), "active_dof": sum(allowed),
    }


def native_spacing_review(raw: dict[str, bytes], workdir: Path, expected: JsonDict | None):
    """Predict the primary mesh from the exact input bytes, not observed OUTCAR data."""
    from chem_compute_vasp.periodic_sampling import native_spacing_prediction

    from servers.vasp_audit_utils import parse_poscar
    from servers.vasp_input_compiler import verify_kpoints_expectation

    poscar = parse_poscar(workdir / "POSCAR", text=raw.get("POSCAR", b"").decode("utf-8", "replace"), inline=True)
    if not poscar.get("parseable"):
        return None, None, ["incar_kspacing_requires_valid_poscar"]
    try:
        review = native_spacing_prediction(raw["INCAR"], poscar["lattice"], poscar["fractional"])
    except ValueError as exc:
        return None, None, [str(exc)]
    grid = {key: review[key] for key in ("mesh", "centering", "shift")}
    if expected is None:
        return review, None, []
    try:
        check = verify_kpoints_expectation(grid, expected, provider="incar_kspacing_prediction")
    except ValueError:
        return review, None, ["expected_kpoints_invalid"]
    return review, check, list(check["blockers"])


def vasp_validate_input_set(arguments: JsonDict) -> JsonDict:
    from servers.vasp_audit_utils import parse_poscar
    from servers.vasp_campaign_paths import snapshot_remote_single_vasp_workdir
    from servers.vasp_input_compiler import observed_kpoints_mesh, verify_kpoints_expectation
    from servers.vasp_input_contracts import (
        build_vasp_input_file_manifest,
        build_vasp_input_identity_manifest,
        validate_vasp_input_identity_manifest,
    )
    from servers.vasp_recovery import replace_snapshot_prefix
    from servers.vasp_values import is_remote_backend

    if is_remote_backend(arguments.get("backend")):
        target = normalize_remote_target(optional_string(arguments.get("target")))
        source_workdir = str(arguments["workdir"])
        snapshot = snapshot_remote_single_vasp_workdir(
            source_workdir=source_workdir,
            target=target,
            fixture_mode=optional_string(arguments.get("remote_fixture_mode")),
            max_file_bytes=int(arguments.get("remote_max_file_bytes") or 2_000_000),
            prefix="chem_compute_vasp_validate_",
            inputs_only=True,
            bound_input_names=tuple(
                name
                for identity in (arguments.get("restart_identity"), arguments.get("expected_input_identity"))
                if isinstance(identity, dict)
                for name in identity
            ),
            remote_root=optional_string(arguments.get("remote_root")),
        )
        if incomplete_snapshot(snapshot):
            return snapshot_gap(snapshot, source_workdir, target)
        local_arguments = dict(arguments)
        local_arguments["backend"] = "local"
        local_arguments["workdir"] = str(snapshot["local_workdir"])
        local_arguments["remote_file_metadata"] = {
            str(item.get("name")): dict(item)
            for item in snapshot.get("files", [])
            if item.get("name")
        }
        result = vasp_validate_input_set(local_arguments)
        result["backend"] = "remote"
        result["target"] = target
        result["source_workdir"] = source_workdir
        result["snapshot_workdir"] = str(snapshot["local_workdir"])
        result["remote"] = {
            "status": snapshot["status"],
            "files": snapshot.get("files", []),
            "execution": snapshot.get("execution", {}),
        }
        for file_info in result.get("files", {}).values():
            if file_info.get("path"):
                file_info["snapshot_path"] = file_info["path"]
                file_info["path"] = replace_snapshot_prefix(
                    str(file_info["path"]), str(snapshot["local_workdir"]), source_workdir
                )
        structure_summary = result.get("structure")
        if isinstance(structure_summary, dict) and structure_summary.get("path"):
            structure_summary["snapshot_path"] = structure_summary["path"]
            structure_summary["path"] = replace_snapshot_prefix(
                str(structure_summary["path"]), str(snapshot["local_workdir"]), source_workdir
            )
        remote_exists = {
            str(item.get("name")): bool(item.get("exists")) for item in snapshot.get("files", [])
        }
        missing_after_metadata = []
        for name, file_info in result.get("files", {}).items():
            if remote_exists.get(str(name)):
                file_info["exists"] = True
            elif not file_info.get("exists"):
                missing_after_metadata.append(str(name))
        result["problems"] = [
            problem for problem in result.get("problems", []) if problem != "missing_required_files"
        ]
        if missing_after_metadata:
            result["problems"].append("missing_required_files")
        result["status"] = "ok" if not result["problems"] else "invalid"
        result["workdir"] = source_workdir
        return result
    workdir = Path(str(arguments["workdir"])).resolve()
    required = ["INCAR", "POSCAR", "KPOINTS", "POTCAR"]
    files = {name: workdir / name for name in required}
    # Parse and hash the same bytes. Never expose the POTCAR body to the client.
    raw = {name: path.read_bytes() for name, path in files.items() if path.is_file()}
    missing = [name for name in files if name not in raw]
    problems: list[str] = []
    warnings: list[str] = []
    incar = None
    spin_start = None
    grid = None
    comparison = None
    if "POTCAR" in raw:
        if not raw["POTCAR"]:
            problems.append("empty_potcar")
        warnings.append("POTCAR is licensed material; verify provenance and do not commit it")
    if "INCAR" in raw:
        text = raw["INCAR"].decode("utf-8", errors="replace")
        conflicts: set[str] = set()
        incar = incar_values(re.sub(r"\\[ \t]*\r?\n", " ", text), conflicts=conflicts)
        spin_start = spin_start_review(incar, conflicts)
        if spin_start and spin_start["status"] != "fresh_start_requested":
            warnings.append(spin_start["status"])
        if "ENCUT" not in incar:
            warnings.append("INCAR missing explicit ENCUT")
        if "EDIFF" not in incar:
            warnings.append("INCAR missing explicit EDIFF")
    kpoints = raw.get("KPOINTS", b"").decode("utf-8", errors="replace")
    if "KPOINTS" in raw:
        if not kpoints.strip():
            problems.append("empty_kpoints")
        elif "expected_kpoints" in arguments:
            try:
                comparison = verify_kpoints_expectation(
                    kpoints, arguments["expected_kpoints"], provider="input_set"
                )
                grid = comparison["actual"]
                problems.extend(comparison["blockers"])
            except ValueError:
                problems.append("expected_kpoints_invalid")
        else:
            try:
                grid = observed_kpoints_mesh(kpoints)
            except (IndexError, TypeError, ValueError):
                problems.append("kpoints_mesh_invalid")
    flags = periodic_flags(arguments.get("periodic_boundary_flags"))
    rows = kpoints.splitlines()
    if len(rows) >= 3 and rows[2].strip().lower().startswith("l"):
        path_info, path_errors = read_line_path(kpoints, flags)
        problems.extend(path_errors)
        if grid is not None:
            grid.update(path_info)
    sampling = None
    if grid is not None and incar is not None:
        sampling = kspacing_review(incar, {**grid, "mode": rows[2].strip() if len(rows) >= 3 else None})
        if sampling:
            warnings.append(sampling["code"])
    remote = arguments.get("remote_file_metadata") is not None
    absent = "KPOINTS" not in raw and not files["KPOINTS"].exists() and not files["KPOINTS"].is_symlink()
    native_spacing = not remote and absent and incar is not None and "KSPACING" in incar
    if arguments.get("require_kspacing") and not native_spacing:
        problems.append("incar_kspacing_requires_absent_kpoints" if not absent else "incar_kspacing_unverified")
    if native_spacing:
        missing.remove("KPOINTS")
        sampling, comparison, errors = native_spacing_review(raw, workdir, arguments.get("expected_kpoints"))
        problems.extend(errors)
        if sampling:
            grid = {key: sampling[key] for key in ("mesh", "centering", "shift")}
    if flags is not None and not all(flags) and not (grid and grid.get("coordinate_system") == "reciprocal"):
        if grid is None or not grid.get("mesh") or not grid.get("shift"):
            problems.append("periodic_boundary_requires_verifiable_mesh")
        else:
            problems.extend(grid_problems(flags, grid["mesh"], grid["shift"]))
    structure_summary = None
    poscar = None
    if "POSCAR" in raw:
        text = raw["POSCAR"].decode("utf-8", errors="replace")
        poscar = parse_poscar_summary_text(text)
        structure_summary = parse_poscar(files["POSCAR"], text=text)
        if flags is not None and structure_summary.get("parseable"):
            structure_summary["vacuum_thickness"] = None
            try:
                geometry = boundary_geometry(
                    structure_summary["lattice"], structure_summary["fractional"], flags,
                )
                structure_summary["boundary"] = geometry
                if sum(flags) == 2:
                    normal = flags.index(False)
                    structure_summary["surface_lattice_index_1based"] = normal + 1
                    structure_summary["vacuum_thickness"] = geometry["largest_gap_angstrom"][normal]
                    if not geometry["unique_largest_gap"][normal]:
                        warnings.append("ambiguous_periodic_gap_review_layer_origin")
                    if incar and incar.get("IDIPOL"):
                        if incar["IDIPOL"] != str(normal + 1):
                            warnings.append("idipol_differs_from_declared_slab_normal")
                        if not geometry["normal_aligned"][normal]:
                            warnings.append("tilted_vacuum_vector_requires_dipole_review")
            except ValueError as exc:
                problems.append(str(exc))
        problems.extend(str(problem) for problem in structure_summary.get("problems") or [])
        selective_policy = arguments.get("selective_dynamics_policy")
        if selective_policy is not None:
            from servers.structure_poscar import _parse_poscar_bytes

            try:
                structure_module = importlib.import_module("servers.structure")
                parsed_structure = _parse_poscar_bytes(raw["POSCAR"])
                policy_audit = structure_module.audit_selective_dynamics_policy(
                    parsed_structure, selective_policy
                )
                if policy_audit.get("status") == "PASS":
                    structure_summary["selective_dynamics_policy"] = policy_audit["summary"]
                problems.extend(policy_audit.get("blockers") or [])
            except (OSError, TypeError, ValueError):
                problems.append("selective_dynamics_policy_poscar_invalid")
    expected_poscar = arguments.get("expected_poscar_sha256")
    poscar_matches = None
    if expected_poscar is not None:
        poscar_matches = "POSCAR" in raw and hashlib.sha256(raw["POSCAR"]).hexdigest() == expected_poscar
        if not poscar_matches:
            problems.append("poscar_hash_mismatch" if "POSCAR" in raw else "poscar_hash_unavailable")
    expected_moments = arguments.get("expected_collinear_moments_mu_b")
    moment_issue = None
    if poscar and incar:
        moment_issue = magmom_blocker(
            incar, poscar["atom_count"], expected_collinear=expected_moments,
        )
    elif expected_moments is not None:
        moment_issue = "expected_magmom_requires_structure_and_incar"
    if moment_issue:
        problems.append(moment_issue)
    species_settings = None
    if poscar and incar:
        try:
            species_settings = ldau_species_settings(incar, poscar)
        except ValueError as exc:
            problems.append(str(exc))
    remote_file_metadata = arguments.get("remote_file_metadata")
    if missing and isinstance(remote_file_metadata, dict):
        missing = [
            name
            for name in missing
            if not bool(
                (remote_file_metadata.get(name) or {}).get("exists")
                or (remote_file_metadata.get(name) or {}).get("fetched")
            )
        ]
        if not missing:
            problems = [problem for problem in problems if problem != "missing_required_files"]
    if missing:
        problems.append("missing_required_files")
    proxy = workdir / "POTCAR.symbols"
    source = "POTCAR" if "POTCAR" in raw else "POTCAR.symbols" if proxy.is_file() else None
    potcar = parse_potcar_metadata_bytes(raw["POTCAR"]) if "POTCAR" in raw else parse_potcar_metadata(proxy)
    conflicts = _conflicting_potential_blocks(raw["POTCAR"], potcar) if "POTCAR" in raw else []
    if conflicts:
        problems.append("potcar_title_element_conflict")
    dataset_count = potcar["dataset_end_count"] if "POTCAR" in raw else None
    if isinstance(remote_file_metadata, dict):
        dataset_count = (remote_file_metadata.get("POTCAR") or {}).get("dataset_end_count")
        if type(dataset_count) is not int or dataset_count < 0:
            dataset_count = None
    current_manifest = build_vasp_input_identity_manifest(
        file_manifest=build_vasp_input_file_manifest(
            workdir, planned_bytes=raw, remote_file_metadata=remote_file_metadata
        ),
        parsed_inputs=(poscar, potcar),
        require_kspacing=native_spacing,
        task_family=optional_string(arguments.get("task_family")) or "unspecified",
        poscar_path=files["POSCAR"],
        potcar_path=files["POTCAR"],
        potential_family=optional_string(arguments.get("potential_family")),
        potential_mapping=arguments.get("potential_mapping"),
    )
    problems.extend(str(item) for item in current_manifest.get("blockers") or [])
    if source and "POSCAR" in raw:
        if not poscar:
            problems.append("poscar_unparseable")
        elif potcar["symbols"] and len(poscar["symbols"]) != potcar["entry_count"]:
            problems.append("potcar_entry_count_mismatch")
        elif dataset_count and dataset_count != len(poscar["symbols"]):
            problems.append("potcar_dataset_terminator_mismatch")
    expected_manifest = arguments.get("expected_manifest")
    identity_check = {"status": "not_requested", "blockers": []}
    if isinstance(expected_manifest, dict):
        identity_check = validate_vasp_input_identity_manifest(
            expected_manifest=expected_manifest,
            actual_manifest=current_manifest,
            workdir=workdir,
            task_family=optional_string(arguments.get("task_family")),
        )
        problems.extend(identity_check["blockers"])
    constraints = _constraint_counts(structure_summary)
    if arguments.get("compact", True) and structure_summary:
        for key in ("cartesian", "fractional", "selective_flags", "atom_symbols"):
            structure_summary.pop(key, None)
    controls = {
        "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ",
        "MAGMOM", "LDIPOL", "IDIPOL", "NFREE", "NEDOS", "LORBIT",
        "ENCUT", "EDIFF", "EDIFFG", "NELM", "NSW", "IBRION", "ISIF", "ISMEAR", "SIGMA",
        "ISPIN", "LNONCOLLINEAR", "LSORBIT", "LDAU", "GGA", "METAGGA", "IVDW", "NELECT",
        "ALGO", "PREC", "POTIM", "KPAR", "NCORE", "ISTART", "ICHARG", "LCHARG", "LWAVE", "KSPACING", "KGAMMA",
    }
    return {
        "status": "ok" if not problems else "invalid",
        "backend": "local",
        "workdir": str(workdir),
        "files": {
            name: {"path": str(path), "exists": path.exists()} for name, path in files.items()
        },
        "structure": structure_summary,
        "input_settings": {
            "periodic_boundary_flags": flags,
            "poscar_matches": poscar_matches,
            **({"spin_start_review": spin_start} if spin_start else {}),
            "collinear_seed_matches": (
                None if expected_moments is None or poscar_matches is False else moment_issue is None
            ),
            "incar": {k: v for k, v in incar.items() if k in controls} if incar is not None else None,
            "kpoints": grid,
            **({"sampling_review": sampling} if sampling else {}),
            "kpoints_check": comparison,
            "constraints": constraints,
            **({"species_settings": species_settings} if species_settings and not moment_issue else {}),
            "potcar": {
                "source": source,
                "symbols": potcar["symbols"] or None,
                "dataset_end_count": dataset_count,
                **({"conflicting_blocks_1based": conflicts} if conflicts else {}),
                "content_redacted": True,
            },
        },
        "problems": problems,
        "warnings": warnings,
        "input_manifest": current_manifest,
        "input_manifest_check": identity_check,
    }


def vasp_kpoints_plan(arguments: JsonDict) -> JsonDict:
    strategy = str(arguments.get("strategy") or "").strip().lower().replace("_", "-")
    mesh_value = arguments.get("mesh", [1, 1, 1])
    shift_value = arguments.get("shift", [0, 0, 0])
    problems = []
    if (
        not isinstance(mesh_value, (list, tuple))
        or len(mesh_value) != 3
        or any(type(value) is not int or value < 1 for value in mesh_value)
    ):
        problems.append("mesh_must_contain_three_positive_integers")
        mesh = []
    else:
        mesh = list(mesh_value)
    if (
        not isinstance(shift_value, (list, tuple))
        or len(shift_value) != 3
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in shift_value
        )
    ):
        problems.append("shift_must_contain_three_finite_numbers")
        shift = []
    else:
        shift = [float(value) for value in shift_value]
    if strategy in {"line", "line-mode", "band"}:
        if "mesh" in arguments or "shift" in arguments:
            problems.append("line_mode_requires_path_without_mesh_or_shift")
        raw_line_path = arguments.get("line_path", DEFAULT_BAND_LINE_PATH)
        points = arguments.get("points_per_segment", 20)
        line_path, path_errors = validate_kpoints_line_path(raw_line_path)
        problems.extend(path_errors)
    elif strategy not in {
        "gamma",
        "gamma-only",
        "monkhorst",
        "monkhorst-pack",
        "mp",
        "wire-1d",
        "slab-2d",
        "slab",
        "2d",
    }:
        problems.append("unsupported_kpoints_strategy")
    if strategy not in {"line", "line-mode", "band"} and (
        "line_path" in arguments or "points_per_segment" in arguments
    ):
        problems.append("band_path_requires_line_mode")
    if strategy == "gamma-only" and (mesh != [1, 1, 1] or any(shift)):
        problems.append("gamma_only_requires_1x1x1_zero_shift_use_gamma_for_mesh")
    flags = periodic_flags(arguments.get("periodic_boundary_flags"))
    if strategy == "wire-1d" and (flags is None or sum(flags) != 1):
        problems.append("wire_requires_one_declared_periodic_axis")
    if flags is not None:
        if strategy in {"slab-2d", "slab", "2d"} and sum(flags) != 2:
            problems.append("slab_requires_two_periodic_axes")
        if strategy not in {"line", "line-mode", "band"} and mesh and shift:
            problems.extend(grid_problems(flags, mesh, shift))
    elif strategy in {"slab-2d", "slab", "2d"} and mesh and shift and (mesh[2] != 1 or shift[2] != 0):
        problems.append("slab_requires_nz_1_and_zero_z_shift")
    if strategy in {"line", "line-mode", "band"}:
        problems.extend(line_path_problems(line_path, points, flags))
        if flags is not None and not all(flags) and "line_path" not in arguments:
            problems.append("low_dimensional_line_path_requires_periodic_axis_review")
    requested = {"requested_mesh": arguments.get("mesh"), "requested_shift": arguments.get("shift")}
    if flags is not None:
        requested["periodic_boundary_flags"] = flags
    if problems:
        return {
            **requested,
            "status": "invalid",
            "strategy": strategy,
            "blockers": ["invalid_kpoints"],
            "problems": sorted(set(problems)),
            "content": None,
            "can_promote_to_success": False,
        }
    if strategy not in {"line", "line-mode", "band"}:
        scheme = "Monkhorst-Pack" if strategy in {"monkhorst", "monkhorst-pack", "mp"} else "Gamma"
        mode = "Slab-2D" if strategy in {"slab-2d", "slab", "2d"} else scheme
        title = "Slab 2D Gamma centered" if mode == "Slab-2D" else scheme
        shifted = " ".join(str(int(v)) if v.is_integer() else repr(v) for v in shift)
        content = f"{title}\n0\n{scheme}\n{mesh[0]} {mesh[1]} {mesh[2]}\n{shifted}\n"
    else:
        content = render_line_path(line_path, points)
        mode = "Line-mode"
    return {
        **requested,
        "status": "ok",
        "strategy": strategy,
        "mode": mode,
        "mesh": None if mode == "Line-mode" else mesh,
        "shift": None if mode == "Line-mode" else shift,
        "points_per_segment": points if mode == "Line-mode" else None,
        "line_path": line_path if mode == "Line-mode" else None,
        "content": content,
        "can_promote_to_success": False,
    }


def vasp_potcar_verify_order(arguments: JsonDict) -> JsonDict:
    from servers.vasp_campaign_paths import snapshot_remote_single_vasp_workdir
    from servers.vasp_values import is_remote_backend, path_name, path_parent

    if is_remote_backend(arguments.get("backend")):
        source_poscar = str(arguments["poscar_path"])
        source_potcar = str(arguments["potcar_path"])
        source_workdir = path_parent(source_poscar)
        # The redacted proxy and integrity metadata describe only the task's
        # own POTCAR. Never attribute them to a different requested source.
        if (
            path_parent(source_potcar) != source_workdir
            or path_name(source_potcar) != "POTCAR"
            or source_potcar.endswith(("/", "\\"))
            or source_poscar.endswith(("/", "\\"))
        ):
            return {
                "status": "invalid", "backend": "remote",
                "problems": ["remote_potcar_path_not_in_snapshot"],
                "poscar_path": source_poscar, "potcar_path": source_potcar,
                "can_promote_to_success": False,
            }
        target = normalize_remote_target(optional_string(arguments.get("target")))
        snapshot = snapshot_remote_single_vasp_workdir(
            source_workdir=source_workdir,
            target=target,
            fixture_mode=optional_string(arguments.get("remote_fixture_mode")),
            max_file_bytes=int(arguments.get("remote_max_file_bytes") or 2_000_000),
            prefix="chem_compute_vasp_potcar_",
            inputs_only=True,
            remote_root=optional_string(arguments.get("remote_root")),
        )
        if incomplete_snapshot(snapshot):
            return snapshot_gap(snapshot, source_workdir, target)
        local_arguments = dict(arguments)
        local_arguments["backend"] = "local"
        local_arguments["poscar_path"] = str(snapshot["local_workdir"] / path_name(source_poscar))
        local_potcar = snapshot["local_workdir"] / path_name(source_potcar)
        if not local_potcar.exists() and (snapshot["local_workdir"] / "POTCAR.symbols").exists():
            local_potcar = snapshot["local_workdir"] / "POTCAR.symbols"
        local_arguments["potcar_path"] = str(local_potcar)
        # The safe proxy contains only VRHFIN/TITEL lines; completeness belongs to
        # the original POTCAR metadata carried by the snapshot protocol.
        local_arguments["require_complete"] = False
        result = vasp_potcar_verify_order(local_arguments)
        remote_potcar_metadata = next(
            (
                item
                for item in snapshot.get("files", [])
                if isinstance(item, dict) and item.get("name") == "POTCAR"
            ),
            {},
        )
        remote_hash = optional_string(remote_potcar_metadata.get("sha256"))
        remote_size = remote_potcar_metadata.get("size")
        remote_dataset_end_count = remote_potcar_metadata.get("dataset_end_count")
        result["potcar_sha256"] = (
            "sha256:" + remote_hash.lower()
            if remote_hash and re.fullmatch(r"[0-9a-fA-F]{64}", remote_hash)
            else None
        )
        result["potcar_byte_size"] = (
            remote_size if type(remote_size) is int and remote_size > 0 else None
        )
        result["potcar_dataset_end_count"] = (
            remote_dataset_end_count
            if type(remote_dataset_end_count) is int and remote_dataset_end_count >= 0
            else None
        )
        if not result["potcar_sha256"] or result["potcar_byte_size"] is None:
            result.setdefault("problems", []).append("potcar_remote_integrity_metadata_unverified")
        if arguments.get("require_complete"):
            if result["potcar_dataset_end_count"] is None:
                result.setdefault("problems", []).append("potcar_dataset_terminator_unverified")
            elif result["potcar_dataset_end_count"] != len(result.get("poscar_symbols") or []):
                result.setdefault("problems", []).append("potcar_dataset_terminator_mismatch")
        result["problems"] = sorted(set(result.get("problems") or []))
        result["status"] = "ok" if not result["problems"] else "invalid"
        result["backend"] = "remote"
        result["target"] = target
        result["source_poscar_path"] = source_poscar
        result["source_potcar_path"] = source_potcar
        result["snapshot_poscar_path"] = local_arguments["poscar_path"]
        result["snapshot_potcar_path"] = local_arguments["potcar_path"]
        result["poscar_path"] = source_poscar
        result["potcar_path"] = source_potcar
        result["remote"] = {
            "status": snapshot["status"],
            "files": snapshot.get("files", []),
            "execution": snapshot.get("execution", {}),
        }
        return result
    poscar_path = Path(str(arguments["poscar_path"])).resolve()
    potcar_path = Path(str(arguments["potcar_path"])).resolve()
    return verify_potcar_order_bytes(
        arguments,
        poscar_path.read_bytes() if poscar_path.is_file() else b"",
        potcar_path.read_bytes() if potcar_path.is_file() else b"",
        poscar_path=poscar_path, potcar_path=potcar_path,
    )


def _conflicting_potential_blocks(raw: bytes, metadata: JsonDict) -> list[int]:
    """Compare explicit PAW labels with VRHFIN, never across dataset boundaries."""
    from ase.data import atomic_numbers

    if metadata["dataset_end_count"]:
        # Missing titles in other blocks must neither shift nor hide a conflict.
        blocks = re.split(rb"(?im)^[ \t]*End of Dataset[ \t\r]*$", raw)
        mappings = (parse_potcar_metadata_bytes(block)["potential_mapping"] for block in blocks[:-1])
    else:
        # Metadata-only snapshots have no terminators; only use aligned pairs.
        mappings = ([item] for item in metadata["potential_mapping"] or [])
    conflicts = []
    for index, mapping in enumerate(mappings, 1):
        if not mapping or len(mapping) != 1:
            continue
        row = mapping[0]
        element = row["element"]
        title = re.match(r"([A-Z][a-z]?)(?=_|[0-9]|$)", row["potential"])
        if title and title[1] != element and atomic_numbers.get(title[1]) and atomic_numbers.get(element):
            conflicts.append(index)
    return conflicts


def _check_potcar_labels(raw, labels, symbols, mapping, problems):
    """Bind each asserted label to one dataset, never by a flattened title list."""
    if not isinstance(labels, list) or len(labels) != len(symbols):
        problems.append("potcar_label_count_mismatch")
        return []
    if mapping and any(mapping.get(s) != label for s, label in zip(symbols, labels, strict=True)):
        problems.append("potcar_labels_mapping_conflict")
    blocks = []
    start = 0
    for end in re.finditer(rb"(?im)^[ \t]*End of Dataset[ \t\r]*$", raw):
        block = raw[start:end.end()].strip()
        start = end.end()
        data = parse_potcar_metadata_bytes(block)
        # Require exactly one complete token; a prefix match such as H in H.5 is not proof.
        titles = re.findall(rb"(?m)^[ \t]*TITEL[ \t]*=[ \t]*PAW(?:_[A-Z0-9]+)*[ \t]+(\S+)", block)
        entries = data["potential_mapping"] or []
        row = entries[0] if len(entries) == 1 and len(titles) == 1 else None
        index = len(blocks)
        actual = row["potential"] if row and titles[0] == row["potential"].encode() else None
        matches = bool(actual and index < len(labels) and actual == labels[index]
                       and row["element"] == symbols[index])
        blocks.append({
            "block_1based": index + 1, "label": actual, "matches": matches,
            "sha256": "sha256:" + hashlib.sha256(block).hexdigest(),
        })
    if len(blocks) != len(labels) or raw[start:].strip() or any(not b["label"] for b in blocks):
        problems.append("potcar_labels_unverified")
    elif not all(b["matches"] for b in blocks):
        problems.append("potcar_labels_mismatch")
    return blocks


def verify_potcar_order_bytes(arguments, poscar_raw, potcar_raw, *, poscar_path=None, potcar_path):
    """Validate and hash the same snapshot, including a POSCAR held only in memory."""
    poscar_summary = parse_poscar_summary_text(poscar_raw.decode("utf-8", errors="replace"))
    if not poscar_summary:
        return {
            "status": "invalid",
            "problems": ["poscar_unparseable"],
            "poscar_path": str(poscar_path) if poscar_path else None,
            "can_promote_to_success": False,
        }
    potcar_metadata = parse_potcar_metadata_bytes(potcar_raw)
    potcar_symbols = {
        "symbols": potcar_metadata["symbols"],
        "entry_count": potcar_metadata["entry_count"],
    }
    expected = poscar_summary["symbols"]
    actual = potcar_symbols["symbols"]
    problems = []
    conflicts = _conflicting_potential_blocks(potcar_raw, potcar_metadata)
    if conflicts:
        problems.append("potcar_title_element_conflict")
    if actual != expected:
        problems.append("potcar_symbol_order_mismatch")
    if len(actual) != len(expected):
        problems.append("potcar_entry_count_mismatch")
    # A metadata-only proxy has no terminators. Once dataset boundaries
    # are present, a missing or extra ending is inconsistent even in preview.
    endings = potcar_metadata["dataset_end_count"]
    if (arguments.get("require_complete") or endings) and endings != len(expected):
        problems.append("potcar_dataset_terminator_mismatch")
    expected_family = optional_string(arguments.get("potential_family"))
    actual_family = optional_string(potcar_metadata.get("potential_family"))
    if expected_family:
        if not actual_family:
            problems.append("potential_family_unverified")
        elif normalize_potential_family(expected_family) != normalize_potential_family(
            actual_family
        ):
            problems.append("potential_family_mismatch")
    expected_mapping = normalize_potential_mapping(arguments.get("potential_mapping"))
    if arguments.get("potential_mapping") is not None:
        if expected_mapping is None or set(expected_mapping) != set(expected):
            problems.append("potential_mapping_species_mismatch")
        elif not potcar_metadata.get("potential_mapping"):
            problems.append("potential_mapping_unverified")
        else:
            # A substitution can split an element into several POSCAR blocks.
            # Check every occurrence, as the final identity manifest does.
            declared = [{"element": symbol, "potential": expected_mapping[symbol]} for symbol in expected]
            if potcar_metadata["potential_mapping"] != declared:
                problems.append("potential_mapping_mismatch")
    review = {}
    if "potcar_labels" in arguments:
        labels = arguments["potcar_labels"]
        review = {
            "expected_potcar_labels": labels,
            "potcar_blocks": _check_potcar_labels(potcar_raw, labels, expected, expected_mapping, problems),
        }
    return {
        "status": "ok" if not problems else "invalid",
        "backend": "local",
        **review,
        "poscar_path": str(poscar_path) if poscar_path else None,
        "potcar_path": str(potcar_path),
        "poscar_symbols": expected,
        **({"conflicting_blocks_1based": conflicts} if conflicts else {}),
        "potcar_symbols": actual,
        "species_order": expected,
        "potential_family": actual_family,
        "potential_mapping": potcar_metadata.get("potential_mapping"),
        "poscar_sha256": "sha256:" + hashlib.sha256(poscar_raw).hexdigest(),
        "poscar_byte_size": len(poscar_raw),
        "potcar_sha256": "sha256:" + hashlib.sha256(potcar_raw).hexdigest(),
        "potcar_byte_size": len(potcar_raw),
        "content_redacted": True,
        "content_preview": None,
        "problems": problems,
        "can_promote_to_success": False,
    }


def render_incar(settings: dict[str, str]) -> str:
    return "".join(f"{key} = {value}\n" for key, value in sorted(settings.items()))


def parse_potcar_symbols(path: Path) -> JsonDict:
    if not path.exists():
        return {"path": str(path), "symbols": [], "entry_count": 0}
    text = path.read_text(encoding="utf-8", errors="replace")
    symbols = [
        match.group(1) for match in re.finditer(r"VRHFIN\s*=\s*([A-Za-z][A-Za-z]?)\s*:", text)
    ]
    if not symbols:
        symbols = [
            match.group(1)
            for match in re.finditer(r"TITEL\s*=\s*PAW(?:_[A-Z]+)?\s+([A-Za-z][A-Za-z]?)\b", text)
        ]
    return {"path": str(path), "symbols": symbols, "entry_count": len(symbols)}


def normalize_potential_family(value: object) -> str | None:
    text = optional_string(value)
    if not text:
        return None
    normalized = text.upper().replace("-", "_")
    return normalized[4:] if normalized.startswith("PAW_") else normalized


def normalize_potential_mapping(value: object) -> dict[str, str] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or any(
        not isinstance(symbol, str)
        or not symbol.strip()
        or not isinstance(potential, str)
        or not potential.strip()
        for symbol, potential in value.items()
    ):
        return None
    return {symbol.strip(): potential.strip() for symbol, potential in value.items()}
