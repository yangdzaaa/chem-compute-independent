"""Existing task family acceptance and input/output checks."""

from __future__ import annotations

import math
import re
from itertools import pairwise
from pathlib import Path
from stat import S_ISREG

from chem_compute_vasp.band_path import advanced_band_source
from chem_compute_vasp.calculation_analysis import (
    OUTCAR_METHOD_ARRAYS,
    OUTCAR_METHOD_SCALARS,
    collect_outcar_method,
    incar_values,
    outcar_harmonic_thermochemistry,
    outcar_method_setting_matches,
    outcar_scalar_setting_matches,
    review_outcar_method,
)
from chem_compute_vasp.input_validation import check_relax as check_relax
from chem_compute_vasp.input_validation import check_static as check_static
from chem_compute_vasp.input_validation import existing_names as existing_names
from chem_compute_vasp.input_validation import int_or_none as int_or_none
from chem_compute_vasp.input_validation import normalize_task_family as normalize_task_family
from chem_compute_vasp.text_output import (
    parse_poscar_summary,
    parse_runbook_summary,
    stream_outcar_summary,
)
from chem_mcp_shared import (
    MAX_REMOTE_SNAPSHOT_FILE_BYTES,
    JsonDict,
    normalize_remote_target,
    optional_string,
)

from servers.vasp_incar_profiles import INCAR_PROFILES


def vasp_acceptance_check(arguments: JsonDict) -> JsonDict:
    from servers.vasp_campaign_paths import snapshot_remote_single_vasp_workdir
    from servers.vasp_convergence import vasp_diagnose_convergence
    from servers.vasp_incar_profiles import normalize_profile, vasp_validate_incar_profile
    from servers.vasp_input_checks import vasp_validate_input_set
    from servers.vasp_values import is_remote_backend, resolve_vasp_backend

    if is_remote_backend(resolve_vasp_backend(arguments)):
        target = normalize_remote_target(optional_string(arguments.get("target")))
        source_workdir = str(arguments["workdir"])
        snapshot = snapshot_remote_single_vasp_workdir(
            source_workdir=source_workdir,
            target=target,
            fixture_mode=optional_string(arguments.get("remote_fixture_mode")),
            max_file_bytes=int(
                arguments.get("remote_max_file_bytes") or MAX_REMOTE_SNAPSHOT_FILE_BYTES
            ),
            prefix="chem_compute_vasp_acceptance_",
            remote_root=optional_string(arguments.get("remote_root")),
        )
        from servers.vasp_remote_audit import incomplete_snapshot

        if incomplete_snapshot(snapshot, outputs=True) or not snapshot.get("local_workdir"):
            return {
                "status": "needs_attention",
                "scientific_qualification_status": "not_evaluated",
                "backend": "remote",
                "target": target,
                "workdir": source_workdir,
                "source_workdir": source_workdir,
                "blockers": ["remote_snapshot_failed"],
                "missing_outputs": [],
                "failure_class": "remote_snapshot_failed",
                "remote": {
                    "status": snapshot.get("status"),
                    "files": snapshot.get("files", []),
                    "execution": snapshot.get("execution", {}),
                },
            }
        local_arguments = dict(arguments)
        local_arguments["backend"] = "local"
        local_arguments["workdir"] = str(snapshot["local_workdir"])
        local_arguments["remote_file_metadata"] = {
            str(item.get("name")): dict(item)
            for item in snapshot.get("files", [])
            if item.get("name")
        }
        result = vasp_acceptance_check(local_arguments)
        result["backend"] = "remote"
        result["target"] = target
        result["source_workdir"] = source_workdir
        result["snapshot_workdir"] = str(snapshot["local_workdir"])
        result["remote"] = {
            "status": snapshot.get("status"),
            "files": snapshot.get("files", []),
            "execution": snapshot.get("execution", {}),
        }
        result["workdir"] = source_workdir
        return result
    task_type = optional_string(arguments.get("task_type"))
    workdir = Path(str(arguments["workdir"])).resolve()
    normalized_task_type = normalize_profile(task_type) if task_type else ""
    input_summary = vasp_validate_input_set(
        {
            "workdir": str(workdir),
            "remote_file_metadata": arguments.get("remote_file_metadata"),
        }
    )
    diagnosis = vasp_diagnose_convergence(
        {
            "workdir": str(workdir),
            "runbook": arguments.get("runbook"),
            "task_type": task_type,
            "expected_frequency_modes": arguments.get("expected_frequency_modes"),
            "allowed_imaginary_mode_count": arguments.get("allowed_imaginary_mode_count"),
            "imaginary_mode_tolerance_cm1": arguments.get("imaginary_mode_tolerance_cm1"),
        }
    )
    profile_summary = (
        vasp_validate_incar_profile(
            {
                "workdir": str(workdir),
                "profile": task_type,
                "runbook": arguments.get("runbook"),
            }
        )
        if task_type and normalize_profile(task_type) in INCAR_PROFILES
        else None
    )
    required_outputs = ["OUTCAR", "OSZICAR"]
    require_contcar = bool(arguments.get("require_contcar", diagnosis.get("frequency_review") is None))
    if require_contcar:
        required_outputs.append("CONTCAR")
    missing_outputs = [name for name in required_outputs if not (workdir / name).exists()]
    checks = {
        "input_set_valid": input_summary["status"] == "ok",
        "required_outputs_present": not missing_outputs,
        "stderr_clean": not (diagnosis.get("stderr_summary") or {}).get("markers"),
        "outcar_completed": bool((diagnosis.get("outcar_summary") or {}).get("completed")),
        "required_accuracy": (diagnosis.get("convergence") or {}).get("status") == "converged",
        "no_outcar_errors": not (diagnosis.get("outcar_summary") or {}).get("error_markers"),
        "no_nelm_reached": not (diagnosis.get("outcar_summary") or {}).get("nelm_reached"),
        "contcar_parseable": bool(diagnosis.get("contcar_summary")) if require_contcar else True,
        "method_profile_valid": profile_summary["status"] == "ok" if profile_summary else True,
    }
    if diagnosis.get("runbook_summary"):
        runbook_text = diagnosis["runbook_summary"]["lower_text"]
        declared_task_names = {
            (task_type or "").lower(),
            normalized_task_type,
        }
        checks["runbook_mentions_task_type"] = not task_type or any(
            name in runbook_text for name in declared_task_names
        )
    blockers = [name for name, passed in checks.items() if not passed]
    frequency_review = diagnosis.get("frequency_review")
    if isinstance(frequency_review, dict):
        blockers.extend(str(item) for item in frequency_review.get("blockers") or [])
    status = (
        "accepted" if not blockers and diagnosis["failure_class"] == "converged" else "rejected"
    )
    return {
        "status": status,
        "workdir": str(workdir),
        "task_type": optional_string(arguments.get("task_type")),
        "checks": checks,
        "blockers": blockers,
        "missing_outputs": missing_outputs,
        "failure_class": diagnosis["failure_class"],
        "input_summary": input_summary,
        "profile_summary": profile_summary,
        "diagnosis": diagnosis,
        "frequency_review": frequency_review,
    }


def _charge_envelope(rows, scan, refs, root: Path):
    import numpy as np

    gap = scan["band_gap_ev"]
    if (not 0 < gap < math.inf or not scan["band_edge_ref"].strip()
            or not 0 <= refs["fermi_level_ev"] <= gap):
        raise ValueError("invalid_band_edges_or_fermi_level")
    bounds = scan["chemical_bounds_ev"]
    mu = refs["chemical_potentials_ev"]
    if set(bounds) != set(mu) or any(not -math.inf < bounds[s][0] <= mu[s] <= bounds[s][1] < math.inf for s in mu):
        raise ValueError("chemical_potential_outside_bounds")
    lines = []
    reference = None
    lattice = None
    for row in rows:
        report = row["details"]["formation"]
        key = (
            report["sources"]["pristine"], report["atom_count_deltas"], report["method_sha256"],
            report.get("thermal_reference"),
        )
        observed_lattice = report["supercell_lattice_angstrom"]
        if lattice is not None and not np.allclose(lattice, observed_lattice, rtol=0, atol=1e-7):
            raise ValueError("charge_state_supercell_mismatch:" + row["label"])
        if reference is not None and reference != key:
            raise ValueError("different_defect_reference_or_composition")
        lattice = observed_lattice
        reference = key
        q = report["reference_inputs"]["charge_state"]
        if any(line["q"] == q for line in lines):
            raise ValueError("duplicate_charge_state")
        intercept = report.get("free_energy_ev", report["formation_energy_ev"]) - q * refs["fermi_level_ev"]
        shifts = [[-n*(x-mu[s]) for x in bounds[s]] for s,n in report["atom_count_deltas"].items()]
        lines.append(dict(q=q, label=row["label"], at_vbm_ev=intercept, at_cbm_ev=intercept+gap*q,
                          chemical_range_at_vbm_ev=[intercept+sum(map(fn,shifts)) for fn in (min,max)]))
    if len(lines) < 2:
        raise ValueError("two_distinct_charge_states_required")
    evidence = scan.get("band_edge_evidence")
    if evidence:
        _check_defect_band_edges(rows, evidence, refs["pristine_directory"], gap, refs["valence_band_max_ev"])
    dielectric = _defect_dielectric_reference(root, scan["dielectric_reference"]) if "dielectric_reference" in scan else None
    finite_size = _finite_size_evidence(rows, scan["finite_size_evidence"], lattice, dielectric, scan) if (
        "finite_size_evidence" in scan
    ) else None
    hull = []
    for line in sorted(lines, key=lambda r: -r["q"]):
        while hull:
            prev, left = hull[-1]
            x = (line["at_vbm_ev"] - prev["at_vbm_ev"]) / (prev["q"] - line["q"])
            if x > left:
                break
            hull.pop()
        hull.append((line, x if hull else -math.inf))
    transitions = [dict(from_q=a["q"], to_q=b["q"], above_vbm_ev=x)
                   for (a,_),(b,x) in pairwise(hull) if 0 < x < gap]
    stable = []
    for i, (line, start) in enumerate(hull):
        stop = min(gap, hull[i+1][1]) if i+1 < len(hull) else gap
        if max(0, start) < stop:
            stable.append(dict(q=line["q"], above_vbm_ev=[max(0,start),stop]))
    phases = scan.get("phase_constraints", [])
    if phases:
        from scipy.optimize import linprog

        inequalities, limits, equalities, targets = [], [], [], []
        for phase in phases:
            c = phase["coefficients"]
            if (not c or not any(c.values()) or not set(c) <= set(mu) or not phase["reference"].strip()
                    or not all(map(math.isfinite, [phase["upper_ev"], *c.values()]))):
                raise ValueError("invalid_phase_constraint")
            coefficients = [c.get(s, 0) for s in mu]
            limit = phase["upper_ev"] - sum(c[s]*mu[s] for s in c)
            equal = phase.get("relation") == "equal"
            if (abs(limit) if equal else -limit) > 1e-9:
                raise ValueError("reference_outside_phase_region:" + phase["reference"])
            if equal:
                equalities.append(coefficients)
                targets.append(limit)
            else:
                inequalities.append(coefficients)
                limits.append(limit)
        shifts = []
        for sign in (1,-1):
            fit = linprog([-sign*reference[1][s] for s in mu], A_ub=inequalities or None, b_ub=limits or None,
                          A_eq=equalities or None, b_eq=targets or None,
                          bounds=[(bounds[s][0]-mu[s],bounds[s][1]-mu[s]) for s in mu])
            if not fit.success:
                raise ValueError("phase_region_optimization_failed")
            shifts.append(sign*float(fit.fun))
        for line in lines:
            line["chemical_range_at_vbm_ev"] = [line["at_vbm_ev"]+shift for shift in shifts]
    return dict(lines=lines, transitions=transitions, band_gap_ev=gap, band_edge_ref=scan["band_edge_ref"],
                stable_intervals=stable, phase_constraints=phases,
                thermal_reference=refs.get("thermal"),
                bounds_scope="declared_phase_region" if phases else "independent_intervals_no_phase_diagram",
                band_edge_evidence_status="matched_pristine_eigenval" if evidence else "declared_reference",
                correction_evidence_status="declared_external_terms",
                **({"dielectric_reference": dielectric} if dielectric is not None else {}),
                **({"finite_size_evidence": finite_size} if finite_size is not None else {}),
                correction_verified=False)


def _finite_size_evidence(rows, spec: JsonDict, lattice, dielectric, scan) -> JsonDict:
    import numpy as np

    tensor = np.asarray(spec["dielectric_tensor"], dtype=float)
    lengths = np.asarray(spec["cell_lengths_angstrom"], dtype=float)
    if (tensor.shape != (3, 3) or not np.isfinite(tensor).all()
            or not np.allclose(tensor, tensor.T, atol=1e-8, rtol=0)
            or np.linalg.eigvalsh(tensor).min() <= 0
            or lengths.shape != (3,) or not np.isfinite(lengths).all() or np.any(lengths <= 0)
            or not spec["correction_model"].strip() or not spec["source_ref"].strip()):
        raise ValueError("finite_size_correction_evidence_invalid")
    for row in rows:
        refs = row["details"]["formation"]["reference_inputs"].get("correction_evidence_refs", ())
        if spec["source_ref"] not in refs:
            raise ValueError("finite_size_correction_reference_missing:" + row["label"])
    if not np.allclose(lengths, np.linalg.norm(lattice, axis=1), rtol=0, atol=1e-6):
        raise ValueError("finite_size_correction_supercell_lengths_mismatch")
    if dielectric and not np.allclose(tensor, dielectric["tensor"], rtol=0,
                                     atol=scan["dielectric_reference"]["absolute_tolerance"]):
        raise ValueError("finite_size_correction_dielectric_reference_mismatch")
    alignment = _defect_alignment_terms(rows, spec["potential_alignment"]) if "potential_alignment" in spec else None
    report = dict(spec, status="declared_and_bound", dielectric_tensor=tensor.tolist(),
                  cell_lengths_angstrom=lengths.tolist(), scope="all_charge_states_in_series")
    if alignment is not None:
        report["potential_alignment"] = alignment
    return report


def _defect_alignment_terms(rows, spec: JsonDict) -> JsonDict:
    """Bind separately listed q*DeltaV terms without reapplying the correction."""
    by_label = {
        row["label"]: row["details"]["formation"]["reference_inputs"]
        for row in rows if row["details"]["formation"]["reference_inputs"]["charge_state"]
    }
    evidence = spec["states"]
    if not spec["reference_ref"].strip() or evidence.keys() != by_label.keys():
        raise ValueError("potential_alignment_requires_all_charged_states")
    if not 0 <= spec["tolerance_ev"] < math.inf:
        raise ValueError("potential_alignment_tolerance_invalid")
    result = {}
    for label, params in by_label.items():
        item = evidence[label]
        term = params["charge_state"] * item["delta_v_ev"]
        index = item["correction_term_index"]
        if (not math.isfinite(term) or not item["source_ref"].strip()
                or not 0 <= index < len(params["correction_terms_ev"])
                or params["correction_evidence_refs"][index] != item["source_ref"]
                or not math.isclose(term, params["correction_terms_ev"][index], rel_tol=0, abs_tol=spec["tolerance_ev"])):
            raise ValueError("potential_alignment_term_mismatch:" + label)
        result[label] = dict(item, alignment_term_ev=term)
    return {**spec, "states": result, "status": "matches_declared_external_terms"}


def _defect_dielectric_reference(root: Path, spec: JsonDict) -> JsonDict:
    import numpy as np

    from servers.vasp_convergence import vasp_parse_vasprun

    relative = Path(spec["path"])
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError("defect_dielectric_xml_required_under_workdir")
    parsed = vasp_parse_vasprun({"path": str(path), "ionic_steps": []})
    report = parsed.get("dfpt_dielectric", {})
    if report.get("source_sha256") != spec["source_sha256"] or report.get("status") != "review":
        raise ValueError("defect_dielectric_response_unverified")
    field = {"ion_clamped": "electronic_tensor", "electronic_plus_ionic": "static_tensor"}[spec["response"]]
    if field not in report:
        raise ValueError("defect_dielectric_response_component_missing")
    tensor = np.asarray(spec["tensor_used"])
    if tensor.shape != (3, 3) or not np.allclose(tensor, report[field], atol=spec["absolute_tolerance"], rtol=0):
        raise ValueError("defect_dielectric_tensor_mismatch")
    return {"path": str(path), "source_sha256": spec["source_sha256"], "response": spec["response"],
            "tensor": report[field], "unit": report["unit"], "status": "matches_declared_tensor"}


def _check_defect_band_edges(rows, evidence, pristine_directory, gap, vbm):
    import hashlib

    from servers.vasp_output_routes import parse_eigenval

    for row in rows:
        formation = row["details"]["formation"]
        pristine = formation["sources"]["pristine"]
        root = Path(row["workdir"])
        directory = (root / pristine_directory).resolve()
        path = directory / "EIGENVAL"
        if (not directory.is_relative_to(root) or path.is_symlink() or not path.is_file()
                or pristine["outcar_sha256"] != evidence["pristine_outcar_sha256"]):
            raise ValueError("defect_pristine_band_source_unverified:" + row["label"])
        # Read and hash the same bytes that enter the band-edge calculation.
        with path.open("rb") as stream:
            data = stream.read(32 * 1024 * 1024 + 1)
        if len(data) > 32 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != evidence["eigenval_sha256"]:
            raise ValueError("defect_pristine_eigenval_mismatch:" + row["label"])
        band = parse_eigenval(path, occupancy_cutoff=evidence["occupancy_cutoff"], contents=data)
        observed_gap = band["fundamental_band_gap"]
        tolerance = evidence["tolerance_ev"]
        if (not band["band_table_complete"] or band["electron_count"] != pristine["nelect"]
                or observed_gap is None or observed_gap <= 0 or not math.isclose(observed_gap, gap, abs_tol=tolerance, rel_tol=0)
                or not math.isclose(band["vbm"], vbm, abs_tol=tolerance, rel_tol=0)):
            raise ValueError("defect_pristine_band_edges_mismatch:" + row["label"])


def _vacancy_comparison(rows, formation):
    """Compare neutral static sites only after replaying each vacancy on one parent."""
    import json

    from servers.vasp_defect_source import bind

    if len(rows) < 2:
        raise ValueError("two_static_runs_required")
    reference = None
    energies, sites = {}, {}
    for row in rows:
        label = row["label"]
        report = row["details"]["formation"]
        inputs = report["reference_inputs"]
        if inputs["charge_state"] or inputs.get("correction_terms_ev") or "thermal" in formation:
            raise ValueError("site_comparison_requires_uncorrected_neutral_static_pairs")
        defect, parent = (report["sources"][k] for k in ("defect", "pristine"))
        key = (parent, report["atom_count_deltas"], report["method_sha256"], defect["effective_settings"])
        if reference is not None and key != reference:
            raise ValueError("different_defect_reference_or_composition")
        reference = key
        if parent["warnings"] or defect["warnings"]:
            raise ValueError("static_readback_incomplete:" + label)
        root = Path(row["workdir"])
        metadata = root / "defect.json"
        if not metadata.is_file() or metadata.is_symlink() or metadata.stat().st_size > 8_000_000:
            raise ValueError("vacancy_builder_receipt_required:" + label)
        data = json.loads(metadata.read_bytes())
        receipt = data.get("builder_receipt") if isinstance(data, dict) else None
        if (not isinstance(receipt, dict) or receipt.get("operation") != "build_defect_candidate"
                or receipt.get("tool_backend") != "chem-structure.local-builder"
                or not isinstance(receipt.get("operation_parameters"), dict)
                or receipt["operation_parameters"].get("defect_type") != "vacancy"):
            raise ValueError("vacancy_builder_receipt_required:" + label)
        source = dict(parent_path=Path(formation["pristine_directory"]) / "POSCAR", builder_receipt=receipt)
        bound = bind(root, source, (root / "POSCAR").read_bytes())
        if (bound["parent_sha256"] != parent["poscar_sha256"]
                or receipt["output_hash"] != "sha256:" + defect["poscar_sha256"]):
            raise ValueError("defect_structure_changed:" + label)
        site = bound["defect"]
        if report["atom_count_deltas"] != {site["target_species"]: -1} or site["site_index"] in sites.values():
            raise ValueError("distinct_single_vacancy_sites_required:" + label)
        sites[label] = site["site_index"]
        energies[label] = defect["toten_ev"]
    minimum = min(energies.values())
    return dict(status="review", energy_kind="TOTEN", site_indices_zero_based=sites,
                scope="neutral vacancy differences only; common parent and reservoir terms cancel",
                relative_mev_per_cell={k: (e-minimum)*1000 for k,e in energies.items()},
                source_run_verified=False, final_spin_identity_verified=False)


def _static_comparison(rows, axes=None):
    import hashlib

    from chem_compute_vasp.magnetic_observation import review_spinor_axis, soc_energy_resolution

    from servers.vasp_output_routes import truthy

    reference = None
    energies = {}
    resolutions = {}
    magnetic_rows = {}
    axis_vectors = []
    for row in rows:
        root = Path(row["workdir"])
        tags = parse_incar(root / "INCAR")
        details = row["details"]
        observed = dict(details.get("effective_settings", {}))
        if int(tags.get("NSW", "0")) != 0 or "EFERMI_REF" in tags:
            raise ValueError("fixed_charge_static_runs_required")
        if "EFIELD" in tags and not truthy(tags.get("LDIPOL")):
            raise ValueError("field_requires_dipole_correction_for_comparison")
        seed = tags.pop("MAGMOM", None)
        tags.pop("SYSTEM", None)
        if axes:
            import numpy as np

            if not truthy(tags.get("LSORBIT")) or not seed:
                raise ValueError("mae_requires_soc_and_explicit_spin_seed")
            vector = np.asarray([float(v) for v in tags.pop("SAXIS", "").split()])
            if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
                raise ValueError("mae_requires_explicit_finite_spin_axis")
            vector /= np.linalg.norm(vector)
            if any(np.dot(vector, prior) > 1 - 1e-8 for prior in axis_vectors):
                raise ValueError("duplicate_mae_spin_axis")
            axis_vectors.append(vector)
            if row["mode"] != "preflight":
                if ((observed.get("NSW") is not None and float(observed["NSW"]) != 0)
                        or ("LNONCOLLINEAR" in observed and not truthy(observed["LNONCOLLINEAR"]))):
                    raise ValueError("mae_executed_static_spinor_required:" + row["label"])
                if "SAXIS" not in observed:
                    raise ValueError("mae_executed_spin_axis_unavailable:" + row["label"])
                executed = np.asarray([float(v) for v in observed.pop("SAXIS").split()])
                length = np.linalg.norm(executed)
                if (executed.shape != (3,) or not 0 < length < math.inf
                        or not np.allclose(executed / length, vector, atol=1e-5, rtol=0)):
                    raise ValueError("mae_executed_spin_axis_mismatch:" + row["label"])
                magnetic_rows[row["label"]] = review_spinor_axis(details["final_magnetization"], vector, axes, row["label"])
        hashes = [hashlib.sha256((root / name).read_bytes()).hexdigest()
                  for name in ("POSCAR", "KPOINTS", "POTCAR")]
        signature = tags, hashes, observed, seed if axes else None
        if reference is not None and signature != reference:
            raise ValueError("static_settings_or_geometry_mismatch:" + row["label"])
        reference = signature
        if row["mode"] == "preflight":
            continue
        if (not math.isfinite(float(observed.get("NELECT", "nan"))) or details.get("energy_ev") is None
                or any(w.startswith("settings_not_echoed:") for w in row["warnings"])):
            raise ValueError("static_readback_incomplete:" + row["label"])
        details["magmom_seed"] = seed
        energies[row["label"]] = details["energy_ev"]
        resolutions[row["label"]] = details.get("toten_print_resolution_ev")
    if len(rows) < 2:
        raise ValueError("two_static_runs_required")
    if not energies:
        return dict(status="preflight")
    if axes:
        norms = [value["moment_magnitude_mu_b"] for value in magnetic_rows.values()]
        if (max(norms) - min(norms)) / max(norms) > axes["maximum_relative_moment_difference"]:
            raise ValueError("mae_moment_magnitudes_incomparable")
    minimum = min(energies.values())
    return dict(status="review", energy_kind="TOTEN", final_spin_identity_verified=False,
                relative_mev_per_cell={k: (e-minimum)*1000 for k,e in energies.items()},
                **({"magnetic_axis_review": magnetic_rows, "scope": "projected moment axis and magnitude only",
                    **soc_energy_resolution(energies, resolutions)} if axes else {}))


def _family_cache(request: JsonDict, *sources: Path) -> tuple[Path, str] | None:
    import hashlib
    import os
    from importlib.metadata import version

    from chem_compute_vasp import (
        aimd_trajectory,
        calculation_analysis,
        magnetic_observation,
        terminal_energy,
        text_output,
    )

    if not request.get("reuse_observations") or not os.getenv("CHEM_COMPUTE_EVIDENCE_ROOT"):
        return None
    if request.get("mode", "acceptance") != "acceptance" or request["task_family"] not in {
        "hse", "dft_u", "explicit_water", "implicit_solvent", "electric_field", "soc_magnetism", "aimd",
        "frequency", "ts_frequency", "phonon", "elastic_eos",
    }:
        return None
    folder = Path(os.environ["CHEM_COMPUTE_EVIDENCE_ROOT"]).resolve() / "vasp-family-v1"
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if folder.is_symlink():
            return None
        digest = hashlib.sha256()
        for source in (*sources, Path(__file__), Path(calculation_analysis.__file__), Path(text_output.__file__),
                       Path(magnetic_observation.__file__), Path(terminal_energy.__file__), Path(aimd_trajectory.__file__),
                       *(Path(__file__).with_name(name) for name in (
                           "vasp_output_routes.py", "vasp_convergence.py", "vasp_input_checks.py",
                           "vasp_incar_profiles.py", "vasp_input_contracts.py"))):
            digest.update(source.read_bytes())
        for package in ("numpy", "scipy", "ase", "pymatgen"):
            digest.update(version(package).encode())
        return folder, digest.hexdigest()
    except (OSError, ImportError):
        return None


def _family_replay(request, directory, cache):
    import hashlib
    import os

    from chem_compute_vasp.modeling.specialized import replay_observation

    stamps, hashes = {}, {}
    files = list(directory.iterdir())
    for file in files:
        if file.is_symlink() or not file.is_file() or file.name in {"WAVECAR", "CHGCAR", "PROCAR"}:
            return vasp_task_family_check(request), False
        with file.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            stamps[file.name] = stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
            hashes[file.name] = hashlib.file_digest(stream,"sha256").hexdigest()
    result = replay_observation(directory, [request, hashes], cache, stamps, lambda: vasp_task_family_check(request))
    if set(directory.iterdir()) != set(files):
        raise ValueError("family_inputs_changed_during_review")
    return result


def vasp_task_family_check(arguments: JsonDict) -> JsonDict:
    from servers.vasp_campaign_paths import snapshot_remote_single_vasp_workdir
    from servers.vasp_values import is_remote_backend

    if arguments.get("modeling_request", {}).get("axis") == "height":
        from chem_compute_vasp.modeling.height_review import review_height_scan

        result = {"task_family": "convergence", "status": "needs_attention", "blockers": [],
                  "can_promote_to_success": False, "scientific_qualification_status": "not_evaluated"}
        if (arguments["task_family"] != "convergence" or is_remote_backend(arguments.get("backend"))
                or arguments.get("mode", "acceptance") != "acceptance"
                or arguments.keys() - {"backend", "workdir", "task_family", "mode",
                                       "modeling_request", "analysis_parameters"}):
            return {**result, "blockers": ["height_scan_requires_separate_local_readback"]}
        try:
            details = review_height_scan(arguments["modeling_request"], arguments.get("analysis_parameters", {}))
        except (OverflowError, FloatingPointError):
            return {**result, "blockers": ["height_scan_numeric_range_exceeded"]}
        except ValueError as exc:
            return {**result, "blockers": [str(exc)]}
        return {**result, "status": "review", "details": details}

    if "elastic_stress_series" in arguments:
        from chem_compute_vasp.modeling import specialized

        mode = arguments.get("mode", "acceptance")
        if (arguments["task_family"] != "elastic_eos" or is_remote_backend(arguments.get("backend"))
                or mode not in {"preflight", "prepare", "acceptance"}
                or arguments.keys() - {"backend", "workdir", "task_family", "mode", "elastic_stress_series",
                                       "workers", "reuse_observations"}):
            raise ValueError("elastic_stress_series_requires_separate_local_elastic_eos_workdir")
        spec = arguments["elastic_stress_series"]
        if ("plan_id" in spec) == ("modeling_request" in spec):
            raise ValueError("elastic_series_requires_one_source")
        if "point_keys" in spec and mode == "acceptance":
            raise ValueError("elastic_point_keys_only_for_preflight")
        if "plan_id" in spec:
            from servers.vasp_elastic_archive import inspect_archived_elastic

            try:
                return inspect_archived_elastic(Path(arguments["workdir"]), spec, preflight=mode != "acceptance")
            except (KeyError, TypeError, ValueError, OSError) as exc:
                reason = str(exc) if str(exc).startswith(("elastic_", "specialized_")) else "elastic_archive_invalid"
                return {"status": "needs_attention", "blockers": [reason], "can_promote_to_success": False}
        return specialized.inspect_elastic_series(
            Path(arguments["workdir"]).resolve(), spec["modeling_request"],
            preflight=mode != "acceptance", cache=_family_cache(arguments, Path(specialized.__file__)),
            point_keys=arguments["elastic_stress_series"].get("point_keys"),
            workers=arguments.get("workers", 1),
        )

    if "surface_phase_diagram" in arguments:
        from chem_compute_vasp.surface_phase import review_surface_phase_diagram

        if (arguments["task_family"] != "slab" or "series_directories" in arguments
                or is_remote_backend(arguments.get("backend"))
                or arguments.get("mode", "acceptance") != "acceptance"):
            raise ValueError("surface_phase_diagram_requires_local_slab_acceptance")
        try:
            return review_surface_phase_diagram(arguments["surface_phase_diagram"])
        except ValueError as exc:
            return {"status": "needs_attention", "blockers": [str(exc)],
                    "scientific_qualification_status": "not_evaluated", "can_promote_to_success": False}

    if "phonon_force_series" in arguments:
        from chem_compute_vasp.modeling.phonon_force_series import inspect_force_series

        if (arguments["task_family"] != "phonon" or "series_directories" in arguments
                or is_remote_backend(arguments.get("backend"))):
            raise ValueError("phonon_force_series_requires_local_phonon_workdir")
        return inspect_force_series(
            Path(arguments["workdir"]).resolve(), arguments["phonon_force_series"],
            preflight=arguments.get("mode") in {"preflight", "prepare"},
            reuse=arguments.get("reuse_observations", False), workers=arguments.get("workers", 1),
        )

    if "series_directories" in arguments:
        if is_remote_backend(arguments.get("backend")):
            raise ValueError("batch_requires_collected_local_directories")
        base = Path(arguments["workdir"]).resolve()
        shared = dict(arguments)
        scan = shared.pop("charge_scan", None)
        compare = shared.pop("compare_static", False)
        axes = shared.get("compare_magnetic_axes")
        if axes and (normalize_task_family(shared["task_family"]) != "soc_magnetism" or compare):
            raise ValueError("magnetic_axes_require_soc_series_without_compare_static")
        if scan and (shared["task_family"] != "defect" or "formation" not in shared
                     or set(scan["states"]) != set(shared["series_directories"])):
            raise ValueError("charge_scan_requires_matching_defect_formation_series")
        rows, ready, retry = [], [], []
        from concurrent.futures import ThreadPoolExecutor

        workers = shared.pop("workers", 1)
        labels = shared.pop("series_directories")
        cache = _family_cache(shared)

        def evaluate(label):
            hit = False
            try:
                directory = (base / label).resolve()
                if not directory.is_relative_to(base) or directory == base or not directory.is_dir():
                    raise ValueError("missing_or_invalid_directory")
                request = dict(shared, workdir=str(directory))
                if scan:
                    formation = dict(shared["formation"])
                    for key in ("correction_terms_ev", "correction_evidence_refs"):
                        formation.pop(key, None)
                    request["formation"] = dict(formation, **scan["states"][label])
                if cache:
                    row, hit = _family_replay(request, directory, cache)
                else:
                    row = vasp_task_family_check(request)
            except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
                row = {"status": "needs_attention", "blockers": [str(exc)]}
            return {"label": label, **row}, hit

        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                evaluated = list(pool.map(evaluate, labels))
        else:
            evaluated = list(map(evaluate, labels))
        rows = [row for row,_ in evaluated]
        for row in rows:
            label = row["label"]
            (ready if row["status"] == "ok" else retry).append(label)
        batch = {"status": "needs_attention" if retry else "ok", "rows": rows, "ready": ready,
                 "retry": retry, "can_promote_to_success": False}
        if shared.get("reuse_observations"):
            batch["reused_labels"] = [row["label"] for row,hit in evaluated if hit]
        if scan and not retry and shared.get("mode", "acceptance") == "acceptance":
            try:
                batch["charge_envelope"] = _charge_envelope(rows, scan, shared["formation"], base)
            except (KeyError, ValueError, TypeError) as exc:
                batch.update(status="needs_attention", blockers=[str(exc)])
        if (compare or axes) and not retry:
            try:
                if compare and "formation" in shared:
                    batch["comparison"] = _vacancy_comparison(rows, shared["formation"])
                else:
                    batch["comparison"] = _static_comparison(rows, axes)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                batch.update(status="needs_attention", blockers=[str(exc)])
        return batch
    if arguments["task_family"] == "convergence":
        from chem_compute_vasp.modeling.specialized import inspect_periodic_workflow

        if is_remote_backend(arguments.get("backend")):
            raise ValueError("convergence_requires_local_collected_point_directories")
        if "method_readback" in arguments:
            raise ValueError("convergence_use_analysis_parameters_expected_settings")
        if "structure_path" in arguments["modeling_request"]:
            from servers.vasp_scan_source import inspect_local_scan

            return inspect_local_scan(arguments)
        return inspect_periodic_workflow(
            Path(arguments["workdir"]).resolve(), arguments["modeling_request"],
            arguments["analysis_parameters"], arguments.get("mode") in {"preflight", "prepare"},
            arguments.get("axis_checks", {}), arguments.get("free_energy"),
            workers=arguments.get("workers", 1), reuse=arguments.get("reuse_observations", False),
            input_sha256_by_point=arguments.get("input_sha256_by_point"),
        )

    if is_remote_backend(arguments.get("backend")):
        target = normalize_remote_target(optional_string(arguments.get("target")))
        source_workdir = str(arguments["workdir"])
        snapshot = snapshot_remote_single_vasp_workdir(
            source_workdir=source_workdir,
            target=target,
            fixture_mode=optional_string(arguments.get("remote_fixture_mode")),
            max_file_bytes=int(
                arguments.get("remote_max_file_bytes") or MAX_REMOTE_SNAPSHOT_FILE_BYTES
            ),
            prefix="chem_compute_vasp_family_",
            remote_root=optional_string(arguments.get("remote_root")),
        )
        from servers.vasp_remote_audit import incomplete_snapshot

        if incomplete_snapshot(snapshot, outputs=arguments.get("mode") not in {"prepare", "preflight"}) or not snapshot.get("local_workdir"):
            family = str(arguments["task_family"]).strip().lower().replace("-", "_")
            mode = optional_string(arguments.get("mode")) or "acceptance"
            return {
                "status": "needs_attention",
                "backend": "remote",
                "target": target,
                "workdir": source_workdir,
                "source_workdir": source_workdir,
                "task_family": normalize_task_family(family),
                "mode": mode,
                "blockers": ["remote_snapshot_failed"],
                "warnings": [],
                "details": {},
                "input_check_status": "blocked",
                "scientific_qualification_status": "not_evaluated",
                "qualification_boundary": "Input and task-family checks do not establish scientific qualification.",
                "remote": {
                    "status": snapshot.get("status"),
                    "files": snapshot.get("files", []),
                    "execution": snapshot.get("execution", {}),
                },
            }
        local_arguments = dict(arguments)
        local_arguments["backend"] = "local"
        local_arguments["workdir"] = str(snapshot["local_workdir"])
        local_arguments["remote_file_metadata"] = {
            str(item.get("name")): dict(item)
            for item in snapshot.get("files", [])
            if item.get("name")
        }
        result = vasp_task_family_check(local_arguments)
        result["backend"] = "remote"
        result["target"] = target
        result["source_workdir"] = source_workdir
        result["snapshot_workdir"] = str(snapshot["local_workdir"])
        result["remote"] = {
            "status": snapshot.get("status"),
            "files": snapshot.get("files", []),
            "execution": snapshot.get("execution", {}),
        }
        result["workdir"] = source_workdir
        return result
    workdir = Path(str(arguments["workdir"])).resolve()
    family = str(arguments["task_family"]).strip().lower().replace("-", "_")
    mode = optional_string(arguments.get("mode")) or "acceptance"
    return vasp_family_result(
        workdir,
        family,
        mode,
        options=arguments,
        remote_file_metadata=arguments.get("remote_file_metadata"),
    )


def vasp_family_result(
    workdir: Path,
    family: str,
    mode: str,
    *,
    profile: str | None = None,
    runbook: object | None = None,
    remote_file_metadata: object | None = None,
    options: JsonDict | None = None,
) -> JsonDict:
    from servers.vasp_convergence import vasp_diagnose_convergence
    from servers.vasp_incar_profiles import normalize_profile, vasp_validate_incar_profile
    from servers.vasp_input_checks import vasp_validate_input_set

    requested = family
    mode = "preflight" if mode == "prepare" else mode
    family = normalize_task_family(family)
    if requested in SPECIAL_METHODS:
        family = requested
    if family not in TASK_FAMILY_CHECKS and family not in SPECIAL_METHODS:
        raise ValueError(f"unsupported VASP task family: {family}")
    input_arguments: JsonDict = {"workdir": str(workdir)}
    if remote_file_metadata is not None:
        input_arguments["remote_file_metadata"] = remote_file_metadata
    input_summary = vasp_validate_input_set(input_arguments)
    review_method = mode != "preflight" and (
        family in SPECIAL_METHODS | {"soc_magnetism", "phonon", "hybrid", "defect"}
        or bool(options and "method_readback" in options)
    )
    effective_settings: dict[str, str] = {}
    consume_moment = finish_moment = None
    site_moments = bool(review_method and family == "soc_magnetism" and options and options.get("include_site_moments"))
    if review_method and family == "soc_magnetism" and options and (site_moments or options.get("compare_magnetic_axes")):
        from chem_compute_vasp.magnetic_observation import magnetization_collector

        consume_moment, finish_moment = magnetization_collector(collinear=site_moments)

    def collect_method(block: str) -> None:
        collect_outcar_method(block.splitlines(), effective_settings)
        if consume_moment is not None:
            consume_moment(block)

    incar = parse_incar(workdir / "INCAR")
    diagnosis = vasp_diagnose_convergence(
        {"workdir": str(workdir), "_capture_site_geometry": site_moments,
         **({"task_type": "static"} if family == "static" else {})},
        observe_outcar=collect_method if review_method else None,
    )
    observed_outcar = diagnosis.get("outcar_summary") or {}
    files = {path.name: path for path in workdir.iterdir()} if workdir.exists() else {}
    if requested in SPECIAL_METHODS:
        result = method_evidence(
            requested, incar, files, mode, options or {}, observed_outcar,
            displacements=(diagnosis.get("frequency_review") or {}).get("displacement_review"),
        )
    elif family == "neb":
        result = check_neb(workdir, incar, files, diagnosis, mode, options=options)
    else:
        result = TASK_FAMILY_CHECKS[family](workdir, incar, files, diagnosis, mode)
    if requested in {"ci_neb", "cineb"} and incar.get("LCLIMB", "").strip(".").upper() not in {"T", "TRUE"}:
        result["blockers"].append("ci_neb_requires_lclimb")
    if options and "saddle_review" in options and family in {"neb", "dimer"}:
        saddle = {"status": "blocked", "blockers": [], "images": [], "can_promote_to_success": False}
        result["details"]["saddle"] = saddle
        try:
            if "neb_internal_ionic_step_mismatch" in result["blockers"]:
                raise ValueError("neb_internal_ionic_step_mismatch")
            _review_saddle(workdir, family, incar, mode, options, saddle,
                           image_observations=result["details"].get("image_observations", {}))
        except (ValueError, OSError, IndexError, KeyError, TypeError, RuntimeError, StopIteration) as exc:
            saddle["blockers"].append(str(exc) or "incomplete_saddle_evidence")
            reason = saddle["blockers"][-1]
            if reason == "both_endpoint_frequencies_and_temperature_required":
                saddle["recovery"] = (
                    "Supply both endpoint frequency tasks and temperature_k, or omit all three "
                    "for an electronic barrier review."
                )
            elif reason in {"expected_frequency_modes_required", "frequency_expected_modes_do_not_match_active_dof"}:
                saddle["recovery"] = "Set expected_frequency_modes from the active degrees of freedom of this path."
            elif "project_tasks" in saddle and reason.startswith((
                "unbound_", "saddle_task_", "saddle_potcar_", "saddle_collection_",
            )):
                saddle["recovery"] = (
                    "Check the original project root and task authority, then match distinct current "
                    "calculation IDs, retained collections and input hashes for the requested roles."
                )
                saddle["next_call"] = {
                    "tool": "chem_compute_project_tasks",
                    "arguments": {
                        "project_root": str(workdir.parent.parent),
                        "task_ids": list(dict.fromkeys(saddle["project_tasks"].values())),
                        "view": "full",
                        "fields": [
                            "calculation_id", "scheduler_terminal_confirmed",
                            "retained_vasp_collection.calculation_id",
                            "retained_vasp_collection.directory_relative",
                        ],
                    },
                }
            else:
                saddle["recovery"] = "Check image mapping, convergence and the matching vibration at the final saddle geometry."
        result["blockers"].extend(saddle["blockers"])
    if mode != "preflight" and family in {
        "hybrid", "soc_magnetism", "defect", "phonon", "aimd", "elastic_eos"
    }:
        summary = observed_outcar
        details = result["details"]
        details["electronic_cycles"] = summary.get("electronic_cycles")
        details["energy_ev"] = summary.get("total_energy_ev")
        if "last_toten_cycle" in summary and (
            details["energy_ev"] is None or summary["last_toten_cycle"] != details["electronic_cycles"]["cycles"]
        ):
            details["energy_ev"] = None
            result["blockers"].append("final_cycle_toten_invalid_or_missing")
        if family in {"phonon", "elastic_eos"} and summary.get("ionic_settings", {}).get(
            "IBRION", int_or_none(incar.get("IBRION"))
        ) in {5, 6, 7, 8}:
            details["diagnostic_last_cycle_toten_ev"] = details["energy_ev"]
            details["energy_ev"] = None
            result["warnings"].append("response_cycle_not_reference_energy")
        if family == "soc_magnetism":
            details["toten_print_resolution_ev"] = summary.get("toten_print_resolution_ev")
            if int_or_none(incar.get("NSW", "0")) == 0 and summary.get("completed"):
                from chem_compute_vasp.terminal_energy import local_comparison_records

                try:
                    review, _ = local_comparison_records(workdir, summary)
                except (OSError, ValueError) as exc:
                    result["blockers"].append(str(exc))
                else:
                    details["terminal_energy_review"] = review
                    result["blockers"].extend(review["blockers"])
        if not summary.get("completed") or summary.get("error_markers") or summary.get("nelm_reached"):
            result["blockers"].append("execution_evidence_incomplete")
        elif not summary["electronic_cycles"]["all_cycles_converged"]:
            result["blockers"].append("electronic_cycles_unverified")
        if family == "aimd":
            from servers.vasp_output_routes import parse_aimd_result

            trajectory = parse_aimd_result(workdir, summary=observed_outcar)
            details["trajectory"] = trajectory
            result["blockers"].extend(trajectory["blockers"])
            result["warnings"].extend(trajectory["warnings"])
            if trajectory["oszicar_steps"] != trajectory["effective_nsw"] or trajectory["temperature_last"] is None:
                result["blockers"].append("aimd_energy_or_temperature_steps_incomplete")
        if family == "phonon" and incar.get("IBRION") in {"5", "6", "7", "8"}:
            details["mode_count"] = summary.get("frequency_mode_count", 0)
            details["zero_mode_count"] = summary.get("frequency_zero_mode_count", 0)
            for issue in summary.get("frequency_mode_blockers", []):
                target = "warnings" if issue == "zero_frequency_requires_explicit_method" else "blockers"
                result[target].append(issue)
            details["imaginary_count"] = summary.get("frequency_imaginary_mode_count", 0)
            if not details["mode_count"]:
                result["blockers"].append("phonon_modes_missing")
            if details["imaginary_count"]:
                result["warnings"].append("phonon_imaginary_modes_require_review")
    if mode != "preflight" and family in {"relax", "cell_relax", "slab", "adsorption"}:
        check = diagnosis.get("convergence", {})
        if check.get("criterion") == "EDIFFG":
            result["details"]["ionic_stop"] = check["evidence"]
            result["blockers"].extend(check["evidence"]["blockers"])
    if mode != "preflight" and diagnosis["convergence"]["mode"] == "output_alignment":
        result["blockers"].extend(diagnosis["convergence"]["evidence"]["blockers"])
    if review_method and observed_outcar.get("source_sha256"):
        method_tags = incar
        if family == "aimd":
            from chem_compute_vasp.aimd_trajectory import aimd_method_tags

            method_tags = aimd_method_tags(incar, result["details"]["trajectory"])
        review_outcar_method(
            effective_settings, method_tags, result, ionic_settings=observed_outcar.get("ionic_settings")
        )
        if options and "interface_readback" in options:
            from chem_compute_vasp.interface_readback import interface_readback

            if family in {"explicit_water", "implicit_solvent", "electric_field", "constant_potential"}:
                try:
                    report = interface_readback(
                        workdir / "OUTCAR", family, incar, result["details"]["effective_settings"],
                        expected_sha256=result["details"]["source_sha256"],
                        potential_tolerance_ev=options["interface_readback"].get("potential_tolerance_ev"),
                    )
                    result["details"]["interface_readback"] = report
                    result["blockers"].extend(report["blockers"])
                except (KeyError, OSError, ValueError) as exc:
                    result["blockers"].append(str(exc) or "interface_readback_unavailable")
        if finish_moment is not None and not site_moments:
            try:
                result["details"]["final_magnetization"] = finish_moment(summary)
            except ValueError as exc:
                result["blockers"].append(str(exc))
            if not summary.get("source_unchanged") or summary.get("run_header_count", 0) > 1:
                result["blockers"].append("soc_output_changed_or_restarted")
        if family == "defect":
            details["outcar_sha256"] = summary["source_sha256"]
            details["correction_verified"] = False
            if "NELECT" in incar and "NELECT" not in details["effective_settings"]:
                result["blockers"].append("defect_nelect_unverified")
            if details["energy_ev"] is None:
                result["blockers"].append("defect_toten_missing")
            if not result["blockers"]:
                details["defect_total_energy_ev"] = details["energy_ev"]
    if options and "method_readback" in options:
        result["blockers"].extend(_review_planned_method(
            options["method_readback"], incar, result["details"], observed_outcar, mode,
            incar_changed=review_method and incar != parse_incar(workdir / "INCAR"),
        ))
    effective_profile = normalize_profile(profile or family)
    if family == "dos_band":
        sampling = input_summary["input_settings"].get("kpoints") or {}
        line = bool(sampling.get("coordinate_system"))
        icharg = int_or_none(incar.get("ICHARG"))
        if requested != "dos" and line:
            effective_profile = normalize_profile(profile or "band")
            if icharg not in {10, 11, 12}:
                result["blockers"].append("line_mode_requires_fixed_density")
            elif icharg != 11:
                result["warnings"].append("fixed_density_not_from_scf_chgcar")
        elif requested == "band":
            source = advanced_band_source(workdir, sampling, incar)
            if not source:
                result["blockers"].append("band_path_requires_line_mode_or_reviewed_points")
            else:
                effective_profile = normalize_profile(profile or "static")
                result["details"]["band_path_candidate"] = source
                result["warnings"].append("advanced_band_path_requires_review")
        if requested == "dos" and line:
            result["blockers"].append("vasp_dos_requires_brillouin_zone_sampling")
        if icharg in {1, 10, 11}:
            # Remote snapshots intentionally carry metadata, not checkpoint bytes.
            checkpoint = "WAVECAR" if icharg == 10 else "CHGCAR"
            if isinstance(remote_file_metadata, dict):
                meta = remote_file_metadata.get(checkpoint) or {}
                size = meta.get("size")
                present = meta.get("exists") is True and type(size) is int and size > 0
            else:
                try:
                    stat = (workdir / checkpoint).lstat()
                    present = S_ISREG(stat.st_mode) and stat.st_size > 0
                except OSError:
                    present = False
            result["details"][f"nonempty_{checkpoint.lower()}_seen"] = present
            if present and mode == "preflight" and icharg == 11:
                from chem_compute_vasp.electronic_restart import fixed_density_geometry

                geometry = (
                    {"status": "unverified", "reason": "fixed_density_remote_metadata_only"}
                    if isinstance(remote_file_metadata, dict) else fixed_density_geometry(workdir)
                )
                result["details"]["fixed_density_geometry"] = geometry
                if geometry["status"] == "mismatch":
                    result["blockers"].append(geometry["reason"])
                elif geometry["status"] == "unverified":
                    result["warnings"].append(geometry["reason"])
            if not present:
                if mode == "preflight":
                    result["blockers"].append(f"nonempty_{checkpoint.lower()}_required_for_icharg")
                else:
                    result["warnings"].append(f"static_{checkpoint.lower()}_prerequisite_not_seen")
    require_runbook_profile = False
    profile_summary = (
        vasp_validate_incar_profile(
            {
                "workdir": str(workdir),
                "profile": effective_profile,
                "runbook": runbook,
                "require_runbook_profile": require_runbook_profile,
            }
        )
        if effective_profile in INCAR_PROFILES
        else None
    )
    common_blockers = []
    convergence = diagnosis.get("convergence") or {}
    if mode == "acceptance" and convergence.get("mode") == "output_alignment":
        common_blockers.extend(convergence["evidence"]["blockers"])
    if (result["details"].get("saddle", {}).get("potcar_identity")
            and not (workdir / "POTCAR").exists()
            and set(input_summary.get("problems", [])) == {"missing_required_files", "potcar_symbol_order_unverified"}):
        result["warnings"].append("potcar_identity_from_verified_project_inputs_only")
    elif input_summary["status"] != "ok":
        common_blockers.append("input_set_invalid")
    if (diagnosis.get("stderr_summary") or {}).get("markers"):
        common_blockers.append("stderr_has_error_markers")
    if mode != "preflight" and profile_summary and profile_summary["status"] != "ok":
        common_blockers.append("method_profile_invalid")
    blockers = [*common_blockers, *result["blockers"]]
    if not blockers and options and "formation" in options:
        if family != "defect" or mode != "acceptance":
            blockers.append("formation_requires_defect_acceptance")
        else:
            try:
                result["details"]["formation"] = _formation_pair(workdir, options["formation"])
            except (OSError, ValueError, TypeError, KeyError, IndexError, ImportError) as exc:
                blockers.append(str(exc))
    status = "ok" if not blockers else "needs_attention"
    extra = {}
    if site_moments:
        from chem_compute_vasp.magnetic_seeds import read_collinear_site_moments

        try:
            observation = finish_moment(observed_outcar) if observed_outcar else None
            extra["site_magnetization"] = {"status": "ok", **read_collinear_site_moments(
                workdir, observation=observation,
            )}
        except (ImportError, OSError, ValueError, KeyError, IndexError) as exc:
            extra["site_magnetization"] = {"status": "unavailable", "reason": str(exc)}
        observed_outcar.pop("final_ionic_step", None)
    return {
        **extra,
        "status": status,
        "workdir": str(workdir),
        "task_family": family,
        "profile": effective_profile,
        "mode": mode,
        "blockers": blockers,
        "warnings": result["warnings"],
        "details": result["details"],
        "input_summary": input_summary,
        "input_check_status": "passed" if input_summary["status"] == "ok" else "blocked",
        "scientific_qualification_status": "not_evaluated",
        "qualification_boundary": (
            "This task-family result reports input and readiness checks only; it does not "
            "establish scientific qualification or change scientific thresholds."
        ),
        "profile_summary": profile_summary,
        "diagnosis_failure_class": diagnosis["failure_class"],
    }


def parse_incar(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return parse_incar_text(path.read_text(encoding="utf-8", errors="replace"))


def parse_incar_text(text: str) -> dict[str, str]:
    return incar_values(text)


def _project_saddle_runs(root, config, family, mode, options, *, report=None):
    """Resolve separate jobs in one read. Bind every used byte to its own run."""
    import hashlib

    from chem_compute_ops.project_task_store import selected_latest_tasks

    names = config.get("project_tasks")
    if not names:
        return {}, {}, None
    if family != "neb" or mode != "acceptance" or "remote_file_metadata" in options:
        raise ValueError("project_tasks_require_local_neb_acceptance")
    project = root.parent.parent
    records = selected_latest_tasks({"project_root": str(project), "task_ids": list(names.values())})
    missing_roles = [role for role, record in zip(names, records, strict=True) if not record]
    if missing_roles:
        if report is not None:
            report["missing_task_roles"] = missing_roles
        raise ValueError("unbound_saddle_task:" + missing_roles[0])
    runs, outputs, potentials = {}, {}, set()
    calculation_ids = set()
    for role, record in zip(names, records, strict=True):
        context = record.get("context") or {}
        collection = record.get("retained_vasp_collection") or {}
        inputs = record.get("input_identity") or {}
        path = project / collection.get("directory_relative", "")
        if (not record.get("calculation_id") or record["calculation_id"] != collection.get("calculation_id")
                or record["calculation_id"] in calculation_ids
                or record.get("submission_uncertain") or record.get("scheduler_terminal_confirmed") is not True
                or collection.get("task_id") != names[role] or context.get("engine") != "vasp"
                or not context.get("remote_workdir") or context["remote_workdir"] != collection.get("remote_workdir")
                or not context.get("target") or context["target"] != collection.get("target")
                or str(path) != context.get("local_bundle_dir") or path.parent != root.parent
                or not path.is_dir() or path.resolve(strict=True) != path or path in runs.values()
                or (role == "path") != (root == path)):
            raise ValueError("unbound_saddle_task:" + role)
        calculation_ids.add(record["calculation_id"])
        potential = (inputs.get("POTCAR") or {}).get("sha256")
        prepared = (record.get("preparation_plan") or {}).get("local_hashes") or {}
        if not re.fullmatch(r"[a-f0-9]{64}", str(potential)) or prepared.get("POTCAR") != potential:
            raise ValueError("saddle_potcar_identity_unverified:" + role)
        potentials.add(potential)
        files = ["POSCAR", "INCAR", "KPOINTS"]
        if (path / "POTCAR").exists() or (path / "POTCAR").is_symlink():
            files.append("POTCAR")
        if role == "path":
            from chem_compute_vasp.neb_image_review import image_sequence

            images, missing, unexpected = image_sequence(path, parse_incar(path / "INCAR").get("IMAGES"))
            if missing or unexpected:
                raise ValueError("missing_or_duplicate_image")
            files.extend(image.name + "/POSCAR" for image in images.values())
        for name in files:
            local = path / name
            expected = (inputs.get(name) or {}).get("sha256")
            if name in prepared and prepared[name] != expected:
                raise ValueError("saddle_task_preparation_mismatch:" + role + ":" + name)
            if (not local.is_file() or local.resolve(strict=True) != local
                    or hashlib.sha256(local.read_bytes()).hexdigest() != expected):
                raise ValueError("saddle_task_input_changed:" + role + ":" + name)
        outputs[role] = {}
        for item in collection.get("artifacts", []):
            name = item["name"]
            if name in outputs[role]:
                raise ValueError("saddle_collection_duplicate_artifact:" + role)
            digest = item.get("sha256")
            outputs[role][name] = digest if digest and digest == item.get("remote_sha256") else None
        runs[role] = path
    if len(potentials) != 1:
        raise ValueError("saddle_potcar_identity_mismatch")
    return runs, outputs, potentials.pop()


def _review_saddle(root, family, tags, mode, options, report, *, image_observations):
    import hashlib
    from io import StringIO

    import numpy as np
    from ase.geometry import find_mic
    from ase.io.vasp import read_vasp
    from chem_compute_vasp.calculation_analysis import _check_relaxation_geometry
    from chem_compute_vasp.force_metrics import check_hessian_subspace, poscar_mask_text
    from chem_compute_vasp.neb_image_review import assert_periodic_atom_mapping, image_sequence

    from servers.vasp_campaign_snapshot import read_campaign_outcar_tail
    from servers.vasp_neb_observation import _frequency_replay, _transition_mode

    config = options["saddle_review"]
    if tasks := config.get("project_tasks"):
        report["project_tasks"] = tasks
        if "expected_frequency_modes" not in options:
            raise ValueError("expected_frequency_modes_required")
        thermal = ("initial_frequency" in tasks, "final_frequency" in tasks, "temperature_k" in options)
        if any(thermal) and not all(thermal):
            raise ValueError("both_endpoint_frequencies_and_temperature_required")
    runs, outputs, potential = _project_saddle_runs(root, config, family, mode, options, report=report)
    references = ["KPOINTS", "POTCAR"]
    if runs:
        references.remove("POTCAR")
    method = SADDLE_FREQUENCY_METHOD_TAGS
    if family == "neb":
        indexed, missing, unexpected = image_sequence(root, tags.get("IMAGES"))
        if missing or unexpected:
            raise ValueError("missing_or_duplicate_image")
        directories = list(indexed.values())
    else:
        directories = [root / "initial", root, root / "final"]
    geometries = []
    energies = []
    path_mask = None
    for i, image in enumerate(directories):
        label = image.name
        internal = 0 < i < len(directories) - 1
        separate = bool(runs) and not internal
        directory = runs["initial" if i == 0 else "final"] if separate else image
        local_tags = parse_incar(directory / "INCAR")
        if separate and (not local_tags or mismatched_saddle_method(tags, local_tags)):
            raise ValueError("path_method_mismatch:" + label)
        if any(not outcar_method_setting_matches(k, tags[k], local_tags[k])
               for k in method.intersection(local_tags, tags)):
            raise ValueError("path_method_mismatch:" + label)
        filename = "CONTCAR" if internal and mode != "preflight" else "POSCAR"
        if not (image / filename).is_file():
            raise ValueError("missing_" + filename.lower() + ":" + label)
        if (image / filename).is_symlink():
            raise ValueError("symlink_path_geometry:" + label)
        geometry = (image / filename).read_bytes()
        geometry_text = geometry.decode("utf-8")
        atoms = read_vasp(StringIO(geometry_text))
        mask = poscar_mask_text(geometry_text, project_lattice=True)
        if geometries and (not np.array_equal(atoms.numbers, geometries[0].numbers)
                           or not np.allclose(atoms.cell, geometries[0].cell, atol=1e-6, rtol=0)):
            raise ValueError("cell_or_index_mapping_mismatch:" + label)
        if path_mask is not None and mask != path_mask:
            raise ValueError("path_fixed_dof_mismatch:" + label)
        path_mask = mask
        geometries.append(atoms)
        row = dict(image=label, geometry=filename)
        report["images"].append(row)
        if mode == "preflight":
            continue
        for key in references:
            local = directory / key
            if (separate or local.exists()) and local.read_bytes() != (root / key).read_bytes():
                raise ValueError("path_reference_mismatch:" + label)
        out = directory / "OUTCAR"
        if not out.is_file():
            raise ValueError("missing_outcar:" + label)
        if internal and label in image_observations:
            observation = image_observations[label]
            if observation["status"] != "ok":
                raise ValueError("image_convergence_unverified:" + label)
            if hashlib.sha256(geometry).hexdigest() != observation["verified_contcar_sha256"]:
                raise ValueError("image_geometry_changed_after_review:" + label)
            if runs and (outputs["path"].get(label + "/OUTCAR") != observation["outcar_sha256"]
                         or outputs["path"].get(label + "/CONTCAR") != observation["verified_contcar_sha256"]):
                raise ValueError("unbound_saddle_image:" + label)
            energies.append(observation["final_toten_ev"])
            row.update(energy_ev=energies[-1], outcar_sha256=observation["outcar_sha256"],
                       max_force_ev_ang=observation["active_max_force_ev_per_ang"])
            continue
        if runs and internal:
            raise ValueError("unbound_saddle_image:" + label)
        summary = stream_outcar_summary(out, capture_relaxation_step=True, project_lattice_forces=True)
        if separate and outputs["initial" if i == 0 else "final"].get("OUTCAR") != summary["source_sha256"]:
            raise ValueError("unbound_saddle_endpoint:" + label)
        tail = read_campaign_outcar_tail(out, 2_000_000)
        cycle = re.split(r"(?im)^\s*vasp\.\d|Iteration\s+\d+\(\s*1\)", tail)[-1]
        if not re.search(r"general timing and accounting informations|voluntary context switches", cycle, re.I):
            raise ValueError("truncated_outcar:" + label)
        if (not summary["source_unchanged"] or summary["truncated"] or summary["run_header_count"] > 1
                or not summary["electronic_cycles"]["all_cycles_converged"] or summary["error_markers"]
                or summary["total_energy_ev"] is None or "TOTEN" not in cycle
                or (internal and "reached required accuracy" not in cycle.lower())):
            raise ValueError("image_convergence_unverified:" + label)
        step = summary["final_ionic_step"]
        if not step["force_table_is_final"] or not step["force_table_complete"]:
            raise ValueError("final_force_geometry_unverified:" + label)
        original = (directory / "POSCAR").read_text() if internal or separate else geometry_text
        if separate and (poscar_mask_text(original, project_lattice=True) != mask
                         or not np.array_equal(read_vasp(StringIO(original)).numbers, atoms.numbers)):
            raise ValueError("endpoint_atom_or_constraint_mismatch:" + label)
        if _check_relaxation_geometry(dict(step), original, geometry_text, allow_cell_change=False):
            reason = "saddle_ionic_geometry_mismatch" if internal else "endpoint_ionic_geometry_mismatch"
            raise ValueError(reason + ":" + label)
        energies.append(summary["total_energy_ev"])
        if separate and (summary["active_max_force_ev_per_ang"] is None
                         or summary["active_max_force_ev_per_ang"] > config["force_limit_ev_ang"]):
            raise ValueError("endpoint_force_unverified_or_excessive:" + label)
        row.update(energy_ev=energies[-1], outcar_sha256=summary["source_sha256"],
                   max_force_ev_ang=summary["active_max_force_ev_per_ang"])
    if path_mask is None:
        raise ValueError("missing_or_duplicate_image")
    fixed = ~np.asarray(path_mask, dtype=bool)
    reference_positions = geometries[0].get_scaled_positions(wrap=False)
    for atoms in geometries[1:]:
        delta = (atoms.get_scaled_positions(wrap=False) - reference_positions)[fixed]
        if np.any(abs(delta - np.rint(delta)) > 2e-6):
            raise ValueError("path_moves_fixed_dof")
    steps = []
    for left, right in pairwise(geometries):
        assert_periodic_atom_mapping(left.positions, right.positions, left.cell, left.numbers)
        steps.append(find_mic(right.positions - left.positions, left.cell)[0])
    report.update(step_norms_ang=[float(np.linalg.norm(s)) for s in steps],
                  mapping="same_species_order_minimum_image", energy_reference="initial_TOTEN_eV")
    if not all(0 < n < math.inf for n in report["step_norms_ang"]):
        raise ValueError("zero_or_invalid_path_step")
    if mode == "preflight":
        report["status"] = "geometry_review"
        return
    peak = int(np.argmax(energies))
    if peak in (0, len(energies)-1) or energies.count(energies[peak]) != 1:
        raise ValueError("unique_internal_saddle_required")
    report.update(transition_image=directories[peak].name, forward_ev=energies[peak]-energies[0],
                  reverse_ev=energies[peak]-energies[-1], reaction_ev=energies[-1]-energies[0])
    force = report["images"][peak]["max_force_ev_ang"]
    if force is None or force > config["force_limit_ev_ang"]:
        raise ValueError("saddle_force_unverified_or_excessive")
    vib = runs.get("transition_frequency", directories[peak] / "vib")
    if not (vib / "OUTCAR").is_file():
        raise ValueError("missing_frequency_outcar")
    vib_tags = parse_incar(vib / "INCAR")
    if vib_tags.get("IBRION") not in {"5", "6", "7", "8"}:
        raise ValueError("saddle_frequency_method_missing")
    if mismatched_saddle_method(tags, vib_tags, allow_tighter_ediff=True):
        raise ValueError("saddle_frequency_method_mismatch")
    if runs and options["expected_frequency_modes"] != sum(1 for flags in path_mask for free in flags if free):
        raise ValueError("frequency_expected_modes_do_not_match_active_dof")
    reuse = options.get("reuse_observations", False)
    freq_path = vib / "OUTCAR"
    freq, reused, size = _frequency_replay(
        freq_path, reuse, "saddle_summary", lambda: stream_outcar_summary(freq_path, history_limit=1),
    )
    if reuse:
        report["frequency_replay"] = {"transition_summary": {"reused": reused, "outcar_bytes_read": size}}
    if runs and outputs["transition_frequency"].get("OUTCAR") != freq["source_sha256"]:
        raise ValueError("unbound_transition_frequency")
    if (not freq["completed"] or not freq["source_unchanged"] or freq["truncated"] or freq["error_markers"]
            or freq["run_header_count"] > 1 or not freq["electronic_cycles"]["all_cycles_converged"]):
        raise ValueError("frequency_output_incomplete")
    if (freq["frequency_imaginary_mode_count"] != 1
            or freq["frequency_mode_count"] != options.get("expected_frequency_modes")):
        raise ValueError("single_imaginary_and_complete_modes_required")
    ts = geometries[peak]
    v = read_vasp(vib / "POSCAR")
    if (not np.array_equal(v.numbers, ts.numbers) or not np.allclose(v.cell, ts.cell, atol=1e-6, rtol=0)
            or np.max(find_mic(v.positions-ts.positions, ts.cell)[1]) > 1e-5
            or poscar_mask_text((vib / "POSCAR").read_text(), project_lattice=True) != path_mask
            or any((vib / name).read_bytes() != (root / name).read_bytes() for name in references)):
        raise ValueError("saddle_frequency_reference_mismatch")
    values, mode_replay = _transition_mode(freq_path, len(ts), freq["source_sha256"], reuse)
    if reuse:
        report["frequency_replay"]["transition_mode"] = mode_replay
    if freq.get("frequency_mode_blockers"):
        raise ValueError(freq["frequency_mode_blockers"][0])
    if (values.shape != (len(ts), 6) or not np.isfinite(values).all()
            or np.max(find_mic(values[:, :3]-ts.positions, ts.cell)[1]) > 1e-4):
        raise ValueError("mode_coordinates_mismatch")
    tangent = steps[peak-1] + steps[peak]
    vector = values[:, 3:]
    if np.any(np.abs(ts.cell.scaled_positions(vector)[fixed]) > 1e-7):
        raise ValueError("imaginary_mode_moves_fixed_dof")
    check_hessian_subspace(path_mask, ts.cell, vib_tags["IBRION"])
    norm = np.linalg.norm(vector) * np.linalg.norm(tangent)
    if not 0 < norm < math.inf:
        raise ValueError("undefined_tangent_or_mode")
    overlap = float(abs(np.sum(vector*tangent))/norm)
    report.update(absolute_overlap=overlap, projection="cartesian_central_secant",
                  frequency_sha256=freq["source_sha256"],
                  thresholds={key: config[key] for key in ("force_limit_ev_ang", "min_overlap")})
    if overlap < config["min_overlap"]:
        raise ValueError("mode_not_aligned")
    projections = [float(np.sum(vector * step) / (np.linalg.norm(vector) * np.linalg.norm(step)))
                   for step in steps[peak-1:peak+1]]
    report["signed_neighbor_projections"] = projections
    if projections[0] * projections[1] <= 0 or min(map(abs, projections)) < config["min_overlap"]:
        raise ValueError("mode_does_not_connect_neighbors")
    if "initial_frequency" in runs:
        from servers.vasp_neb_observation import _evaluate_harmonic_profile

        settings = {
            "temperature_k": options["temperature_k"],
            "expected_mode_count": options["expected_frequency_modes"],
            "transition_outcar": str(vib / "OUTCAR"),
            "reuse_frequency_observations": options.get("reuse_observations", False),
        }
        for role, endpoint in (("initial", geometries[0]), ("final", geometries[-1])):
            folder = runs[role + "_frequency"]
            vib_tags = parse_incar(folder / "INCAR")
            if (vib_tags.get("IBRION") not in {"5", "6", "7", "8"}
                    or mismatched_saddle_method(tags, vib_tags, allow_tighter_ediff=True)):
                raise ValueError("endpoint_frequency_method_mismatch:" + role)
            source = (folder / "POSCAR").read_text()
            atoms = read_vasp(StringIO(source))
            check_hessian_subspace(path_mask, endpoint.cell, vib_tags["IBRION"])
            if (not np.array_equal(atoms.numbers, endpoint.numbers)
                    or not np.allclose(atoms.cell, endpoint.cell, atol=1e-6, rtol=0)
                    or not np.max(find_mic(atoms.positions - endpoint.positions, endpoint.cell)[1]) <= 1e-5
                    or poscar_mask_text(source, project_lattice=True) != path_mask
                    or any((folder / name).read_bytes() != (root / name).read_bytes() for name in references)):
                raise ValueError("endpoint_frequency_reference_mismatch:" + role)
            settings[role + "_outcar"] = str(folder / "OUTCAR")
        correction = _evaluate_harmonic_profile({
            "forward_barrier_ev": report["forward_ev"],
            "reverse_barrier_ev": report["reverse_ev"],
            "transition_image_id": report["transition_image"],
        }, settings)
        if correction["status"] != "review":
            report["harmonic"] = correction
            raise ValueError(correction["reason"])
        if correction["states"]["transition"]["outcar_sha256"] != report["frequency_sha256"]:
            raise ValueError("transition_frequency_changed_after_review")
        for role in ("initial", "final"):
            if correction["states"][role]["outcar_sha256"] != outputs[role + "_frequency"].get("OUTCAR"):
                raise ValueError("unbound_endpoint_frequency:" + role)
        correction["state_frequency_binding"] = "observed_frequency_poscar"
        correction["can_promote_to_success"] = False
        report["harmonic"] = correction
    if runs:
        report["potcar_identity"] = {"sha256": potential, "source": "matched_project_inputs"}
    report["status"] = "review"


def check_neb(
    workdir: Path, incar: dict[str, str], _files: dict[str, Path], _diagnosis: JsonDict, _mode: str,
    *, options: JsonDict | None = None,
) -> JsonDict:
    from concurrent.futures import ThreadPoolExecutor

    from chem_compute_vasp.neb_image_review import image_review_cache, image_sequence, review_image

    options = options or {}
    blockers = []
    warnings = []
    missing, unexpected = [], []
    try:
        indexed, missing, unexpected = image_sequence(workdir, incar.get("IMAGES"))
    except (OSError, ValueError) as exc:
        indexed = {}
        blockers.append(str(exc))
    image_dirs = list(indexed.values())
    if len(image_dirs) < 3:
        blockers.append("neb_requires_endpoint_and_image_directories")
    if "IMAGES" not in incar:
        blockers.append("incar_missing_images")
    elif not image_dirs or missing or unexpected:
        blockers.append("neb_image_count_or_sequence_mismatch")
    converged, observed = [], {}
    internal_limit = int(incar["IMAGES"]) if indexed or missing else 0
    retry = [f"{index:02d}" for index in missing if 0 < index <= internal_limit]
    recovery = {label: [f"{label}/{name}" for name in ("POSCAR", "OUTCAR", "CONTCAR")] for label in retry}
    if _mode != "preflight":
        cache = image_review_cache(options.get("reuse_observations", False))
        internal = [path for index, path in indexed.items() if 0 < index <= internal_limit]
        workers = options.get("workers", 1)
        if workers > 1 and len(internal) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                reviews = list(pool.map(lambda path: review_image(path, cache=cache), internal))
        else:
            reviews = [review_image(path, cache=cache) for path in internal]
        for path, review in zip(internal, reviews, strict=True):
            executed = review.get("effective_settings", {})
            matching = {}
            for key in sorted(executed.keys() & incar.keys()):
                intended, observed_value = incar[key], executed[key]
                try:
                    matching[key] = math.isclose(float(intended), float(observed_value), rel_tol=1e-6, abs_tol=1e-8)
                except ValueError:
                    left, right = (part.strip(".").upper() for part in (intended, observed_value))
                    flags = {"TRUE": "T", "FALSE": "F"}
                    matching[key] = flags.get(left, left) == flags.get(right, right)
            review["not_echoed"] = sorted(
                ({"IMAGES", "ISIF", "IBRION", "SPRING", "LCLIMB", "ENCUT", "NELECT"} & incar.keys()) - executed.keys()
            )
            conflicts = ["executed_setting_mismatch:" + key for key, match in matching.items() if not match]
            if conflicts:
                review = {**review, "status": "needs_attention", "blockers": [*review["blockers"], *conflicts]}
            observed[path.name] = review
            if review["status"] != "ok":
                retry.append(path.name)
                absent = [reason.partition(":")[2] for reason in review["blockers"]
                          if reason.startswith("missing_or_invalid:")]
                recovery[path.name] = [f"{path.name}/{name}" for name in (absent or ["OUTCAR", "CONTCAR"])]
                energy = review.get("terminal_energy_review", {})
                if energy.get("blockers"):
                    for artifact, key in (("OSZICAR", "oszicar_sha256"), ("vasprun.xml", "vasprun_sha256")):
                        if energy.get(key):
                            recovery[path.name].append(f"{path.name}/{artifact}")
                blockers.append(f"neb_image_incomplete_or_unconverged:{path.name}")
            else:
                converged.append(path.name)
    steps = {name: row.get("final_ionic_step") for name, row in observed.items()}
    if len({step for step in steps.values() if step is not None}) > 1:
        blockers.append("neb_internal_ionic_step_mismatch")
    if not any((workdir / name).exists() for name in ["neb.dat", "NEB.dat"]):
        warnings.append("neb_dat_missing")
    missing_poscar = [path.name for path in image_dirs if not (path / "POSCAR").exists()]
    if missing_poscar:
        blockers.append("neb_image_missing_poscar")
    outcar_ready = [path.name for path in image_dirs if (path / "OUTCAR").exists()]
    return {
        "blockers": blockers,
        "warnings": warnings,
        "details": {
            "image_dirs": [path.name for path in image_dirs],
            "outcar_ready_images": outcar_ready,
            "converged_internal_images": converged,
            "retry_internal_images": sorted(retry),
            "review_artifacts_by_image": recovery,
            "missing_image_dirs": [f"{index:02d}" for index in missing],
            "unexpected_image_dirs": unexpected,
            "image_observations": observed,
            "internal_ionic_steps": steps,
            "missing_poscar_images": missing_poscar,
            "ibrion": incar.get("IBRION"),
            "images": incar.get("IMAGES"),
            "lclimb": incar.get("LCLIMB"),
        },
    }


def check_dos_band(
    workdir: Path, incar: dict[str, str], files: dict[str, Path], _diagnosis: JsonDict, mode: str
) -> JsonDict:
    blockers = []
    warnings = []
    declared_points = None
    xml_rows = None
    if "KPOINTS" not in files:
        blockers.append("missing_kpoints")
    if mode != "preflight":
        native = existing_names(files, ["DOSCAR", "EIGENVAL"])
        if native:
            from servers.vasp_output_routes import parse_dos_band_result

            unusable = [name for name in native if files[name].is_symlink() or not files[name].is_file()]
            if unusable:
                blockers.extend("spectral_source_not_regular:" + name for name in unusable)
            else:
                spectrum = parse_dos_band_result(workdir, native_pair_only=True)
                blockers.extend(spectrum["parser_blockers"])
                declared_points = spectrum["declared_dos_point_count"]
                if ("NEDOS" in incar and declared_points is not None
                        and int_or_none(incar["NEDOS"]) != declared_points):
                    blockers.append("doscar_nedos_mismatch")
        elif "vasprun.xml" in files:
            from chem_compute_vasp.text_output import stream_vasprun_summary

            path = files["vasprun.xml"]
            if path.is_symlink() or not path.is_file():
                blockers.append("vasprun_xml_not_regular_file")
            else:
                try:
                    xml = stream_vasprun_summary(path, inspect_spectra=True)
                except (OSError, ValueError):
                    xml = {"status": "unavailable"}
                xml_rows = xml.get("spectral_rows")
                if (xml["status"] != "ok" or not xml["source_unchanged"]
                        or not xml["xml_root_seen"] or not xml["calculation_count"]):
                    blockers.append("vasprun_xml_incomplete_or_changed")
                elif xml["invalid_spectral_row"]:
                    blockers.append("vasprun_xml_spectral_row_invalid")
                elif not xml_rows or not any(xml_rows.values()):
                    blockers.append("vasprun_xml_spectral_rows_missing")
                else:
                    warnings.append("xml_spectrum_not_verified")
        else:
            blockers.append("missing_dos_band_outputs")
    return {
        "blockers": blockers,
        "warnings": warnings,
        "details": {
            "outputs": existing_names(files, ["DOSCAR", "EIGENVAL", "PROCAR", "vasprun.xml"]),
            "icharg": incar.get("ICHARG"),
            "lorbit": incar.get("LORBIT"),
            "nedos": incar.get("NEDOS"),
            "declared_dos_point_count": declared_points,
            "xml_spectral_rows": xml_rows,
        },
    }


def check_phonon(
    workdir: Path, incar: dict[str, str], files: dict[str, Path], _diagnosis: JsonDict, mode: str
) -> JsonDict:
    blockers = []
    warnings = []
    ibrion = incar.get("IBRION")
    if ibrion not in {"5", "6", "7", "8"} and "phonopy_disp.yaml" not in files:
        blockers.append("phonon_requires_dfpt_or_displacement_metadata")
    if mode != "preflight" and not any(
        name in files
        for name in ["FORCE_CONSTANTS", "force_constants.hdf5", "vasprun.xml", "OUTCAR"]
    ):
        blockers.append("missing_phonon_force_artifact")
    if "NFREE" not in incar and ibrion in {"5", "6"}:
        warnings.append("nfree_not_explicit")
    return {
        "blockers": blockers,
        "warnings": warnings,
        "details": {
            "ibrion": ibrion,
            "nfree": incar.get("NFREE"),
            "artifacts": existing_names(
                files,
                ["FORCE_CONSTANTS", "force_constants.hdf5", "phonopy_disp.yaml", "vasprun.xml"],
            ),
        },
    }


def check_aimd(
    _workdir: Path, incar: dict[str, str], files: dict[str, Path], _diagnosis: JsonDict, mode: str
) -> JsonDict:
    blockers = []
    warnings = []
    if not incar.get("NSW", "").isdigit() or int(incar["NSW"]) <= 0:
        blockers.append("aimd_requires_positive_nsw")
    if incar.get("IBRION") != "0":
        blockers.append("aimd_requires_ibrion_zero")
    if "POTIM" not in incar:
        blockers.append("aimd_missing_potim")
    elif not positive_number(incar["POTIM"]):
        blockers.append("aimd_requires_positive_potim")
    if "TEBEG" not in incar:
        warnings.append("tebeg_not_explicit")
    if mode != "preflight" and not any(
        name in files for name in ["XDATCAR", "vasprun.xml", "OSZICAR"]
    ):
        blockers.append("missing_aimd_trajectory_or_energy_output")
    return {
        "blockers": blockers,
        "warnings": warnings,
        "details": {
            "nsw": incar.get("NSW"),
            "potim": incar.get("POTIM"),
            "tebeg": incar.get("TEBEG"),
            "teend": incar.get("TEEND"),
            "smass": incar.get("SMASS"),
            "outputs": existing_names(files, ["XDATCAR", "OSZICAR", "vasprun.xml"]),
        },
    }


def check_soc_magnetism(
    _workdir: Path, incar: dict[str, str], files: dict[str, Path], _diagnosis: JsonDict, mode: str
) -> JsonDict:
    from servers.vasp_output_routes import truthy

    blockers = []
    warnings = []
    if truthy(incar.get("LSORBIT")) and "SAXIS" not in incar:
        warnings.append("soc_saxis_not_explicit")
    if truthy(incar.get("LNONCOLLINEAR")) and "MAGMOM" not in incar:
        blockers.append("noncollinear_missing_magmom")
    if (
        not truthy(incar.get("LSORBIT"))
        and not truthy(incar.get("LNONCOLLINEAR"))
        and "MAGMOM" not in incar
    ):
        blockers.append("magnetism_settings_not_detected")
    if mode != "preflight" and not any(name in files for name in ["OUTCAR", "vasprun.xml"]):
        blockers.append("missing_magnetic_output")
    return {
        "blockers": blockers,
        "warnings": warnings,
        "details": {
            "lsorbit": incar.get("LSORBIT"),
            "lnoncollinear": incar.get("LNONCOLLINEAR"),
            "saxis": incar.get("SAXIS"),
            "magmom_present": "MAGMOM" in incar,
        },
    }


def check_charge_post(
    _workdir: Path, incar: dict[str, str], files: dict[str, Path], _diagnosis: JsonDict, mode: str
) -> JsonDict:
    from servers.vasp_output_routes import truthy

    blockers = []
    warnings = []
    artifacts = existing_names(files, ["CHGCAR", "AECCAR0", "AECCAR2", "ELFCAR", "LOCPOT"])
    if mode != "preflight":
        if not artifacts:
            blockers.append("missing_charge_density_artifact")
        for name in artifacts:
            path = files[name]
            if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                blockers.append("charge_artifact_unusable:" + name)
    if "CHGCAR" in files and not {"AECCAR0", "AECCAR2"}.issubset(files):
        warnings.append("bader_all_electron_pair_missing")
    if not truthy(incar.get("LAECHG")) and not truthy(incar.get("LELF")) and "LVTOT" not in incar:
        warnings.append("charge_post_incar_flags_not_explicit")
    return {
        "blockers": blockers,
        "warnings": warnings,
        "details": {
            "artifacts": artifacts,
            "laechg": incar.get("LAECHG"),
            "lelf": incar.get("LELF"),
            "lvtot": incar.get("LVTOT"),
        },
    }


def _formation_pair(root: Path, params: JsonDict) -> JsonDict:
    import hashlib
    from collections import Counter

    import numpy as np
    from ase.io.vasp import read_vasp
    from chem_compute_vasp.input_validation import potcar_dataset_identities
    from chem_compute_vasp.modeling.formation_energy import (
        DefectFormationEnergyRequest,
        calculate_defect_formation_energy,
    )

    args = dict(params)
    thermal = args.pop("thermal", None)
    pristine = (root / args.pop("pristine_directory")).resolve()
    if not pristine.is_relative_to(root) or pristine == root:
        raise ValueError("distinct_pristine_child_required")
    if not args["chemical_potential_set_ref"].strip():
        raise ValueError("chemical_potential_reference_missing")
    sources, counts, volumes = {}, [], {}
    potential_signatures = {}
    settings = cell = None
    reference_readback = {}
    for role, path, charge in (("defect", root, args["charge_state"]), ("pristine", pristine, 0)):
        tags = parse_incar(path / "INCAR")
        nelect = tags.pop("NELECT", None)
        tags.pop("SYSTEM", None)
        signature = tags, (path / "KPOINTS").read_bytes()
        if not tags or int(tags.get("NSW", "0")) != 0 or (settings is not None and settings != signature):
            raise ValueError("defect_reference_settings_mismatch")
        settings = signature
        with (path / "POSCAR").open() as handle:
            poscar_sha256 = hashlib.sha256(handle.buffer.read()).hexdigest()
            handle.seek(0)
            atoms = read_vasp(handle)
        if cell is not None and not np.allclose(cell, atoms.cell, rtol=0, atol=1e-7):
            raise ValueError("defect_reference_cell_mismatch")
        cell = atoms.cell
        volumes[role] = float(atoms.get_volume())
        composition = Counter(atoms.get_chemical_symbols())
        datasets = potcar_dataset_identities((path / "POTCAR").read_bytes())
        symbols = [dataset["symbol"] for dataset in datasets]
        if list(composition) != symbols:
            raise ValueError("defect_species_order_mismatch")
        potential_signatures[role] = {dataset["symbol"]: dataset for dataset in datasets}
        counts.append(composition)
        expected = sum(dataset["zval"] * composition[dataset["symbol"]] for dataset in datasets) - charge
        out = path / "OUTCAR"
        readback: dict[str, str] = {}

        def collect_method(block: str, observed=readback) -> None:
            collect_outcar_method(block.splitlines(), observed)

        summary = stream_outcar_summary(out, observe=collect_method)
        if (not summary["completed"] or summary["truncated"] or not summary["source_unchanged"]
                or summary["run_header_count"] > 1 or summary["error_markers"]
                or not summary["electronic_cycles"]["all_cycles_converged"]
                or summary["total_energy_ev"] is None):
            raise ValueError(role + "_static_energy_incomplete")
        review = {"details": {}, "blockers": [], "warnings": []}
        review_outcar_method(readback, tags, review)
        if review["blockers"]:
            raise ValueError(role + "_effective_settings_mismatch")
        if ("EFERMI_REF" in tags
                or ("EFERMI_REF" in readback and not outcar_scalar_setting_matches("0", readback["EFERMI_REF"]))):
            raise ValueError("defect_formation_requires_fixed_charge_energy")
        if "NSW" in readback and not outcar_scalar_setting_matches("0", readback["NSW"]):
            raise ValueError(role + "_executed_ionic_relaxation")
        comparable = {"ENCUT", "ISPIN", "LDAU", "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ",
                      "LSORBIT", "SAXIS", "LNONCOLLINEAR", "LHFCALC",
                      "HFSCREEN", "AEXX", "LSOL", "ISOL", "EB_K", "LAMBDA_D_K", "TAU",
                      "EFIELD", "LDIPOL", "IDIPOL", "ISIF", "IBRION"}
        for key in sorted(comparable & reference_readback.keys() & readback.keys()):
            if not outcar_method_setting_matches(key, reference_readback[key], readback[key]):
                raise ValueError("defect_reference_executed_settings_mismatch:" + key)
        reference_readback = readback
        actual = float(readback.get("NELECT", "nan"))
        if (not math.isclose(expected, actual, rel_tol=0, abs_tol=1e-6)
                or (nelect is not None and not math.isclose(float(nelect), actual, abs_tol=1e-6))):
            raise ValueError("charge_state_nelect_mismatch")
        sources[role] = dict(outcar_sha256=summary["source_sha256"], nelect=actual,
                             poscar_sha256=poscar_sha256, composition=dict(composition),
                             toten_ev=summary["total_energy_ev"], warnings=review["warnings"],
                             potential_datasets=datasets, effective_settings=readback)
    defect_potentials, pristine_potentials = (potential_signatures[role] for role in ("defect", "pristine"))
    families = {dataset["potential_family"] for entries in potential_signatures.values()
                for dataset in entries.values()}
    if len(families) != 1 or any(defect_potentials[symbol] != pristine_potentials[symbol]
                                 for symbol in defect_potentials.keys() & pristine_potentials.keys()):
        raise ValueError("defect_reference_potential_dataset_mismatch")
    counts[0].subtract(counts[1])
    deltas = {k: n for k, n in counts[0].items() if n or k in args["chemical_potentials_ev"]}
    request = DefectFormationEnergyRequest(
        request_id="static-defect-pair", defect_candidate_ref=str(root), atom_count_deltas=deltas,
        defect_total_energy_ev=sources["defect"]["toten_ev"],
        pristine_total_energy_ev=sources["pristine"]["toten_ev"], **args,
    )
    report = calculate_defect_formation_energy(request).model_dump(mode="json")
    if thermal:
        shifts = thermal["reservoir_adjustments_ev"]
        if (set(shifts) != set(deltas) or not thermal["reference_ref"].strip()
                or not all(map(math.isfinite, shifts.values()))):
            raise ValueError("incomplete_thermal_reservoir_reference")
        pressure = thermal.get("pressure_gpa")
        reservoir_pressure = thermal.get("reservoir_reference_pressure_gpa")
        if (pressure is not None or reservoir_pressure is not None) and (
            pressure is None or reservoir_pressure is None or not math.isfinite(pressure)
            or not math.isclose(pressure, reservoir_pressure, abs_tol=1e-9, rel_tol=0)
        ):
            raise ValueError("defect_reservoir_reference_pressure_mismatch")
        states = {}
        for role, path in (("defect",root), ("pristine",pristine)):
            vib = path / "vib"
            for name in ("POSCAR","KPOINTS","POTCAR"):
                if (path / name).read_bytes() != (vib / name).read_bytes():
                    raise ValueError(role + "_frequency_reference_mismatch:" + name)
            vib_tags = parse_incar(vib / "INCAR")
            if vib_tags.get("IBRION") not in {"5","6","7","8"}:
                raise ValueError(role + "_frequency_method_missing")
            static_tags = parse_incar(path / "INCAR")
            for tag in (set(static_tags) | set(vib_tags)) - {"SYSTEM","NSW","IBRION","POTIM","NFREE","EDIFF","NWRITE"}:
                if static_tags.get(tag) != vib_tags.get(tag):
                    raise ValueError(role + "_frequency_method_mismatch:" + tag)
            states[role] = outcar_harmonic_thermochemistry(
                vib / "OUTCAR", temperature=thermal["temperature_k"], expected_mode_count=thermal[role+"_modes"])
        delta = states["defect"]["frequency_correction_ev"] - states["pristine"]["frequency_correction_ev"]
        reservoir = -sum(n*shifts[k] for k,n in deltas.items())
        report.update(thermal_states=states, thermal_reference=thermal, vibrational_difference_ev=delta,
                      reservoir_shift_ev=reservoir, free_energy_ev=report["formation_energy_ev"]+delta+reservoir)
        if pressure is not None:
            from scipy.constants import electron_volt

            delta_pv = (volumes["defect"] - volumes["pristine"]) * pressure * 1e-21 / electron_volt
            if not math.isfinite(delta_pv) or not math.isfinite(report["free_energy_ev"] + delta_pv):
                raise ValueError("defect_pressure_term_outside_numeric_range")
            report["pressure_terms"] = {"pressure_gpa": pressure, "delta_pv_ev": delta_pv,
                                        "volumes_angstrom3": volumes, "scope": "matched_fixed_supercell_volumes"}
            report["free_energy_ev"] += delta_pv
    identity = [(role, sorted((s, dataset["sha256"]) for s, dataset in entries.items()))
                for role, entries in sorted(potential_signatures.items())]
    digest = hashlib.sha256(settings[1] + repr((sorted(settings[0].items()), identity)).encode())
    return dict(report, sources=sources, atom_count_deltas=deltas, reference_inputs=args,
                supercell_lattice_angstrom=np.asarray(cell).tolist(),
                method_sha256=digest.hexdigest(),
                correction_verified=False, normalization="per_defect_supercell")


def check_defect(
    workdir: Path, incar: dict[str, str], files: dict[str, Path], _diagnosis: JsonDict, mode: str
) -> JsonDict:
    blockers = []
    warnings = []
    metadata = existing_names(
        files, ["defect.json", "defect.yaml", "correction.json", "vasprun.xml", "LOCPOT"]
    )
    if not metadata:
        blockers.append("missing_defect_metadata_or_alignment_artifacts")
    if "NELECT" not in incar:
        warnings.append("charge_state_nelect_not_explicit")
    if mode != "preflight" and not any(
        path.name.startswith("charge_") for path in workdir.iterdir() if path.is_dir()
    ):
        warnings.append("charge_state_directory_pattern_not_seen")
    return {
        "blockers": blockers,
        "warnings": warnings,
        "details": {"metadata": metadata, "nelect": incar.get("NELECT")},
    }


def check_hybrid(
    _workdir: Path, incar: dict[str, str], files: dict[str, Path], _diagnosis: JsonDict, mode: str
) -> JsonDict:
    from servers.vasp_output_routes import truthy

    blockers = []
    warnings = []
    if not truthy(incar.get("LHFCALC")) and not incar.get("ALGO", "").upper().startswith(("GW", "EVGW", "SCGW", "RPA", "BSE")):
        blockers.append("hybrid_or_many_body_settings_not_detected")
    if mode != "preflight" and "WAVECAR" not in files and "CHGCAR" not in files:
        warnings.append("expensive_run_restart_artifacts_not_seen")
    if "KPOINTS" not in files:
        blockers.append("missing_kpoints")
    return {
        "blockers": blockers,
        "warnings": warnings,
        "details": {
            "lhfcalc": incar.get("LHFCALC"),
            "hfscreen": incar.get("HFSCREEN"),
            "aexx": incar.get("AEXX"),
            "algo": incar.get("ALGO"),
            "restart_artifacts": existing_names(files, ["WAVECAR", "CHGCAR"]),
        },
    }


def check_elastic_eos(
    workdir: Path, incar: dict[str, str], files: dict[str, Path], _diagnosis: JsonDict, mode: str
) -> JsonDict:
    series_dirs = [
        path.name
        for path in workdir.iterdir()
        if path.is_dir() and re.search(r"(strain|vol|eos|scale)", path.name, re.I)
    ]
    blockers = []
    warnings = []
    if mode != "preflight" and len(series_dirs) < 2 and "OUTCAR" not in files:
        blockers.append("elastic_eos_requires_series_or_outcar")
    if "ISIF" not in incar:
        warnings.append("isif_not_explicit")
    if mode != "preflight" and not any(
        name in files for name in ["OUTCAR", "vasprun.xml", "eos.json", "elastic.json"]
    ):
        blockers.append("missing_stress_or_fit_output")
    return {
        "blockers": blockers,
        "warnings": warnings,
        "details": {
            "series_dirs": series_dirs,
            "isif": incar.get("ISIF"),
            "outputs": existing_names(files, ["OUTCAR", "vasprun.xml", "eos.json", "elastic.json"]),
        },
    }


def check_restart(
    _workdir: Path, _incar: dict[str, str], files: dict[str, Path], diagnosis: JsonDict, _mode: str
) -> JsonDict:
    blockers = []
    warnings = []
    if "CONTCAR" not in files:
        blockers.append("restart_missing_contcar")
    elif files["CONTCAR"].is_symlink() or not diagnosis.get("contcar_summary"):
        blockers.extend(diagnosis.get("structure_issues") or ["restart_unusable_contcar"])
    if "WAVECAR" not in files and "CHGCAR" not in files:
        warnings.append("restart_wave_or_charge_artifacts_not_seen")
    if (diagnosis.get("stderr_summary") or {}).get("markers"):
        blockers.append("previous_run_has_stderr_errors")
    return {
        "blockers": blockers,
        "warnings": warnings,
        "details": {
            "artifacts": existing_names(
                files, ["STOPCAR", "WAVECAR", "CHGCAR", "CONTCAR", "OSZICAR", "OUTCAR"]
            )
        },
    }


def check_slab(
    workdir: Path, incar: dict[str, str], files: dict[str, Path], diagnosis: JsonDict, mode: str
) -> JsonDict:
    result = check_relax(workdir, incar, files, diagnosis, mode)
    if "POSCAR" in files:
        summary = parse_poscar_summary(files["POSCAR"])
        if summary and summary.get("coordinate_mode") and len(summary.get("counts", [])) > 0:
            result["details"]["poscar_atom_count"] = summary["atom_count"]
    if "LDIPOL" not in incar:
        result["warnings"].append("slab_ldipol_not_explicit")
    return result


def check_adsorption(
    workdir: Path, incar: dict[str, str], files: dict[str, Path], diagnosis: JsonDict, mode: str
) -> JsonDict:
    result = check_slab(workdir, incar, files, diagnosis, mode)
    runbook = (
        parse_runbook_summary(workdir / "runbook.md") if (workdir / "runbook.md").exists() else {}
    )
    if runbook and not runbook.get("mentions_adsorption"):
        result["warnings"].append("runbook_does_not_mention_adsorption")
    return result


SPECIAL_METHODS = {
    "cell_relax", "dimer", "frequency", "ts_frequency", "dft_u", "hse", "optics",
    "wannier90", "gw", "bse", "implicit_solvent", "electric_field", "constant_potential",
    "explicit_water",
}

SADDLE_FREQUENCY_METHOD_TAGS = {
    "ENCUT", "PREC", "ISMEAR", "SIGMA", "EDIFF", "ISPIN", "GGA", "METAGGA", "LHFCALC", "HFSCREEN",
    "LDAU", "LDAUTYPE", "LDAUL", "LDAUU", "LDAUJ", "IVDW", "LASPH", "LREAL", "AEXX", "LDIPOL",
    "IDIPOL", "EFIELD", "NELECT", "LSORBIT", "LNONCOLLINEAR", "SAXIS", "EB_K", "TAU", "LAMBDA_D_K",
    "DIPOL", "LSOL", "ISOL", "EFERMI_REF", "NUPDOWN",
}


def mismatched_saddle_method(
    parent: dict[str, str], frequency: dict[str, str], *, allow_tighter_ediff: bool = False,
) -> list[str]:
    changed = sorted(
        key for key in SADDLE_FREQUENCY_METHOD_TAGS & (parent.keys() | frequency.keys())
        if key not in parent or key not in frequency
        or not outcar_method_setting_matches(key, parent[key], frequency[key])
    )
    if (allow_tighter_ediff and "EDIFF" in parent and "EDIFF" in frequency and "EDIFF" in changed
            and 0 < float(frequency["EDIFF"]) <= float(parent["EDIFF"])):
        changed.remove("EDIFF")
    return changed


def _review_planned_method(planned, incar, details, summary, mode, *, incar_changed):
    observed = details.get("effective_settings", {})
    evidence = {}
    blockers = []
    for key, value in sorted(planned.items()):
        if key not in OUTCAR_METHOD_SCALARS | OUTCAR_METHOD_ARRAYS:
            blockers.append("unsupported_method_readback_setting:" + key)
            continue
        record = {"planned": value, "incar": incar.get(key), "outcar": observed.get(key)}
        evidence[key] = record
        if key not in incar or not outcar_method_setting_matches(key, value, incar[key]):
            blockers.append("planned_incar_setting_mismatch:" + key)
        if mode != "preflight":
            if key not in observed:
                blockers.append("planned_executed_setting_missing:" + key)
            elif not outcar_method_setting_matches(key, value, observed[key]):
                blockers.append("planned_executed_setting_mismatch:" + key)
    if mode != "preflight" and (
        not summary.get("source_unchanged") or summary.get("run_header_count", 0) > 1
    ):
        blockers.append("planned_method_output_unbound_or_restarted")
    if incar_changed:
        blockers.append("planned_incar_changed_during_readback")
    details["method_readback"] = {
        "status": "blocked" if blockers else "planned" if mode == "preflight" else "matched",
        "settings": evidence, "outcar_sha256": summary.get("source_sha256") if mode != "preflight" else None,
    }
    return blockers


def positive_number(value: str) -> bool:
    try:
        number = float(value)
        return math.isfinite(number) and number > 0
    except ValueError:
        return False


def method_evidence(
    family: str, incar: dict[str, str], files: dict[str, Path], mode: str, options: JsonDict, summary: JsonDict,
    *, displacements: JsonDict | None = None,
) -> JsonDict:
    from servers.vasp_output_routes import truthy

    blockers: list[str] = []
    warnings: list[str] = []
    details: JsonDict = {}
    result = {"blockers": blockers, "warnings": warnings, "details": details}
    algo = incar.get("ALGO", "").upper()
    if family in {"cell_relax", "dimer"}:
        if not incar.get("NSW", "").isdigit() or int(incar["NSW"]) <= 0:
            blockers.append("positive_nsw_required")
        if family == "cell_relax" and (
            incar.get("ISIF") not in {"3", "4", "5", "6", "7", "8"}
            or incar.get("IBRION") not in {"1", "2", "3"}
        ):
            blockers.append("cell_relax_requires_variable_cell_and_optimizer")
        if family == "dimer":
            if incar.get("IBRION") != "44":
                blockers.append("improved_dimer_requires_ibrion_44")
            warnings.append("verify_dimer_direction_and_follow_with_ts_frequency")
    elif family in {"frequency", "ts_frequency"}:
        if incar.get("IBRION") not in {"5", "6", "7", "8"}:
            blockers.append("frequency_requires_vibrational_ibrion")
    elif family == "dft_u":
        if not truthy(incar.get("LDAU")) or not all(incar.get(k) for k in ("LDAUL", "LDAUU", "LDAUJ")):
            blockers.append("explicit_ldau_and_species_parameters_required")
    elif family == "hse":
        if not truthy(incar.get("LHFCALC")) or not positive_number(incar.get("HFSCREEN", "")):
            blockers.append("hse_requires_screened_exact_exchange")
    elif family == "gw" and not re.fullmatch(r"(?:EV|SC|QPSC)?GW0?R?", algo):
        blockers.append("gw_algorithm_required")
    elif family == "bse" and algo != "BSE":
        blockers.append("bse_algorithm_required")
    elif family == "optics" and not truthy(incar.get("LOPTICS")):
        blockers.append("loptics_required")
    elif family == "wannier90" and not any(truthy(incar.get(k)) for k in ("LWANNIER90", "LWANNIER90_RUN")):
        blockers.append("wannier90_interface_required")
    elif family in {"implicit_solvent", "constant_potential"}:
        if not truthy(incar.get("LSOL")):
            blockers.append("lsol_required")
        if family == "constant_potential":
            if not positive_number(incar.get("EFERMI_REF", "").removeprefix("-")) or not incar.get("EFERMI_REF", "").startswith("-"):
                blockers.append("vaspsolpp_negative_efermi_ref_required")
            warnings.append("requires_vaspsolpp_and_independent_potential_reference_review")
    elif family == "electric_field":
        if not positive_number(incar.get("EFIELD", "").removeprefix("-")) or incar.get("IDIPOL") not in {"1", "2", "3"}:
            blockers.append("nonzero_slab_field_and_direction_required")
    elif family == "explicit_water":
        from ase.io.vasp import read_vasp
        from ase.neighborlist import neighbor_list

        def water_bonds(atoms):
            from collections import Counter

            i, j = neighbor_list("ij", atoms, {("O", "H"): 1.2})
            pairs = {(int(a), int(b)) for a, b in zip(i, j, strict=True) if atoms[a].symbol == "O"}
            oxygens = Counter(a for a, _ in pairs)
            hydrogen = Counter(b for _, b in pairs)
            shared = {a for a,b in pairs if hydrogen[b] != 1}
            return {(a,b) for a,b in pairs if oxygens[a] == 2 and a not in shared}

        try:
            atoms = read_vasp(files["POSCAR"])
            pairs = water_bonds(atoms)
            waters = sorted({o for o, _ in pairs})
            details.update(water_candidate_oxygen_indices_1based=[o + 1 for o in waters], oh_cutoff_angstrom=1.2)
            if not waters:
                blockers.append("no_water_geometry_candidates")
            if mode != "preflight" and int(incar.get("NSW", "0")) > 0:
                if "CONTCAR" not in files:
                    blockers.append("water_final_geometry_missing")
                else:
                    final = read_vasp(files["CONTCAR"])
                    bonds = water_bonds(final)
                    details["final_water_oxygen_indices_1based"] = sorted({o+1 for o,_ in bonds})
                    if list(final.symbols) != list(atoms.symbols) or bonds != pairs:
                        blockers.append("water_connectivity_changed")
                        details["next_step"] = "Review proton transfer, dissociation and atom ordering."
        except (KeyError, IndexError, ValueError, RuntimeError, OSError, StopIteration):
            blockers.append("water_geometry_unreadable")
        warnings.append("geometry_candidates_require_species_and_hydrogen_bond_review")
    if mode == "preflight":
        return result
    out = files.get("OUTCAR")
    if not out or not out.is_file():
        blockers.append("method_outcar_missing")
        return result
    details.update(normal_termination=summary.get("completed"), energy_ev=summary.get("total_energy_ev"),
                   source_sha256=summary["source_sha256"])
    if family in {"frequency", "ts_frequency"}:
        details["diagnostic_last_cycle_toten_ev"] = details["energy_ev"]
        details["energy_ev"] = None
        warnings.append("response_cycle_not_reference_energy")
    if (not summary.get("completed") or summary.get("error_markers") or summary.get("nelm_reached")
            or summary["run_header_count"] > 1 or summary["truncated"] or not summary["source_unchanged"]):
        blockers.append("method_outcar_incomplete_or_failed")
        return result
    if family not in {"gw", "bse", "wannier90", "optics"}:
        details["electronic_cycles"] = summary["electronic_cycles"]
        if not summary["electronic_cycles"]["all_cycles_converged"]:
            blockers.append("electronic_cycles_unverified")
    if family in {"cell_relax", "dimer"}:
        if not summary.get("reached_required_accuracy") or "CONTCAR" not in files or not files["CONTCAR"].stat().st_size:
            blockers.append("optimization_accuracy_or_final_structure_missing")
        elif family == "dimer" and "expected_frequency_modes" in options:
            from chem_compute_vasp.neb_observation import parse_neb_structure_fingerprint

            vib = out.parent / "vib"
            if not all((vib / name).is_file() for name in ("OUTCAR", "POSCAR", "INCAR")):
                blockers.append("dimer_ts_frequency_missing")
                details["next_step"] = "Run a frequency check in vib with the optimized CONTCAR."
            else:
                final = parse_neb_structure_fingerprint(files["CONTCAR"].read_text(), source_file="POSCAR")
                initial = parse_neb_structure_fingerprint((vib / "POSCAR").read_text(), source_file="POSCAR")
                if final is None or final != initial:
                    blockers.append("dimer_ts_geometry_mismatch")
                elif any(not (vib / key).is_file() or key not in files or
                         (vib / key).read_bytes() != files[key].read_bytes() for key in ("POTCAR", "KPOINTS")):
                    blockers.append("dimer_ts_reference_inputs_mismatch")
                else:
                    vib_incar = parse_incar(vib / "INCAR")
                    changed = mismatched_saddle_method(incar, vib_incar)
                    if changed:
                        blockers.append("dimer_ts_method_reference_mismatch")
                        details["dimer_ts_method_mismatch"] = changed
                        details["next_step"] = "Recover the frequency files for the same Hamiltonian and geometry."
                    else:
                        thermal_keys = {"expected_frequency_modes", "temperature_k", "harmonic_grid"}
                        followup = vasp_family_result(vib, "ts_frequency", "acceptance",
                                                     options={k: options[k] for k in thermal_keys & options.keys()})
                        details["ts_frequency"] = followup["details"]
                        blockers.extend(followup["blockers"])
    elif family in {"frequency", "ts_frequency"}:
        expected = options.get("expected_frequency_modes")
        details.update(mode_count=summary["frequency_mode_count"], imaginary_count=summary["frequency_imaginary_mode_count"])
        if type(expected) is not int or expected <= 0 or expected != details["mode_count"]:
            blockers.append("frequency_mode_count_missing_or_mismatch")
        if details["imaginary_count"] != int(family == "ts_frequency"):
            blockers.append("unexpected_imaginary_mode_count")
        details["zero_mode_count"] = summary.get("frequency_zero_mode_count", 0)
        blockers.extend(summary.get("frequency_mode_blockers", []))
        if displacements:
            details["displacement_review"] = displacements
            blockers.extend(displacements["blockers"])
        grid = options.get("harmonic_grid")
        if not blockers and ("temperature_k" in options or grid):
            try:
                pressure_volume = None
                if grid:
                    from ase.io.vasp import read_vasp
                    from chem_compute_vasp.force_metrics import (
                        check_hessian_subspace,
                        poscar_free_mask,
                    )
                    from scipy.constants import electron_volt

                    structure = files["POSCAR"]
                    atoms = read_vasp(structure)
                    mask = poscar_free_mask(structure, project_lattice=True)
                    if grid.get("require_active_mode_count"):
                        if expected != sum(sum(flags) for flags in mask):
                            raise ValueError("frequency_expected_modes_do_not_match_active_dof")
                        check_hessian_subspace(mask, atoms.cell, incar.get("IBRION"))
                    if "pressure_gpa" in grid:
                        pressure_volume = grid["pressure_gpa"] * atoms.get_volume() * 1e-21 / electron_volt
                        if not math.isfinite(pressure_volume):
                            raise ValueError("nonfinite_fixed_cell_pressure_volume")
                details["thermochemistry"] = outcar_harmonic_thermochemistry(
                    out, temperature=options.get("temperature_k", grid["temperatures_k"][0] if grid else None),
                    expected_mode_count=expected,
                    transition_state=family == "ts_frequency",
                    temperatures=grid["temperatures_k"] if grid else None,
                    minimum_frequency_cm1=grid.get("minimum_frequency_cm1") if grid else None,
                    pressure_volume_ev=pressure_volume,
                )
            except (KeyError, OSError, ValueError) as exc:
                blockers.append(str(exc))
        if family == "ts_frequency":
            warnings.append("verify_imaginary_eigenvector_against_reaction_path")
    elif family == "wannier90":
        for name in ("wannier90.amn", "wannier90.mmn", "wannier90.eig"):
            if name not in files or not files[name].stat().st_size:
                blockers.append("missing_wannier_artifact:" + name)
    elif family in {"gw", "optics", "bse"}:
        pattern = r"QP-energies|QP shifts" if family == "gw" else r"frequency dependent.*dielectric"
        with out.open(errors="replace") as stream:
            if not any(re.search(pattern, line, re.I) for line in stream):
                blockers.append("missing_spectral_output_marker")
    elif summary.get("total_energy_ev") is None:
        blockers.append("method_energy_missing")
    return result


TASK_FAMILY_CHECKS = {
    "static": check_static,
    "relax": check_relax,
    "slab": check_slab,
    "adsorption": check_adsorption,
    "neb": check_neb,
    "dos_band": check_dos_band,
    "phonon": check_phonon,
    "aimd": check_aimd,
    "soc_magnetism": check_soc_magnetism,
    "charge_post": check_charge_post,
    "defect": check_defect,
    "hybrid": check_hybrid,
    "elastic_eos": check_elastic_eos,
    "restart": check_restart,
}
