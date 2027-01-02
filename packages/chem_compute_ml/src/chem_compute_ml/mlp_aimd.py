"""Consume verified AIMD relabel exports and propose further DFT points."""

from __future__ import annotations

import io
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from decimal import Decimal
from typing import Annotated, Literal

from chem_compute_core.candidate_eligibility import candidate_exclusion
from pydantic import Field, FiniteFloat, TypeAdapter

from chem_compute_ml.candidate_eligibility import candidate_parent, verified_identifier
from chem_compute_ml.force_conventions import raw_prediction
from chem_compute_ml.local_worker import finite_json_number
from chem_compute_ml.mlp_fitting_data import (
    SHA256,
    GroupName,
    MlpElectronicState,
    MlpError,
    MlpGeometry,
    MlpInput,
    MlpLabeledFrame,
    Name,
    Voigt,
    _aimd_digest,
    canonical_labels,
    check_label_binding,
    cyclic_geometry_keys,
    digest,
    frame_groups,
    geometry_key,
    split_geometry_key,
)

AIMD_SCHEMA = "chem.compute.md.aimd-relabel.v1"
DISAGREEMENT_VERSION = 3
FORCE_SCORING_CONVENTION = "raw_cartesian_ev_per_angstrom_in_input_atom_order"
ENERGY_KINDS = {
    "potential_ev": "total_energy",
    "electronic_energy": "total_energy",
    "electronic_free_energy_ev": "free_energy",
}
EVIDENCE_KINDS = {"native_output": "native", "synthetic": "synthetic", "replay": "replay"}
OPTIONAL_HOLDOUT_GROUPS = {"metal": "metal_group", "rotation": "rotation_group"}
_VOIGT_VALUES = TypeAdapter(Voigt)


class AimdStressLabel(MlpInput):
    artifact_sha256: SHA256
    label_frame_index: Annotated[int, Field(strict=True, ge=0, le=2**53 - 1)] | None = None
    stress: Voigt
    stress_unit: Literal["eV/angstrom^3", "GPa", "kbar"]
    stress_sign: Literal["tensile_positive", "pressure_positive"]


class AimdFrameBinding(MlpInput):
    frame_id: SHA256
    parent_id: GroupName
    trajectory_id: GroupName
    metal_group: GroupName | None = None
    rotation_group: GroupName | None = None
    structure_class: Name | None = None
    split: Literal["train", "validation", "test"]
    electronic_state: MlpElectronicState
    label_frame_index: Annotated[int, Field(strict=True, ge=0, le=2**53 - 1)] = 0
    stress: AimdStressLabel | None = None
    sample_weight: Annotated[FiniteFloat, Field(gt=0, le=100)] = 1.0


class RelabelBudget(MlpInput):
    max_candidates: Annotated[int, Field(strict=True, ge=1, le=128)]
    budget: Annotated[FiniteFloat, Field(strict=True, gt=0, le=1e12)]
    cost_per_label: Annotated[FiniteFloat, Field(strict=True, gt=0, le=1e12)]
    cost_unit: GroupName
    minimum_spacing_fs: Annotated[FiniteFloat, Field(strict=True, ge=0)] = 0
    max_scored_candidates: Annotated[int, Field(strict=True, ge=1, le=64)] = 32


class LocalRelabel(MlpInput):
    force_disagreement_ev_per_angstrom: Annotated[FiniteFloat, Field(ge=0)]
    window_steps: Annotated[int, Field(strict=True, ge=0, le=32)] = 1
    include_support_boundary: bool = True
    minimum_geometry_rmsd_angstrom: Annotated[FiniteFloat, Field(ge=0, le=1)] = 0


def _geometry(raw):
    return MlpGeometry(
        species=raw["symbols"],
        pbc=raw["pbc"],
        cell_angstrom=raw["cell_angstrom"],
        positions_angstrom=raw["positions_angstrom"],
    )


def _verify_label(frame, label, mapped):
    import numpy as np
    from ase.geometry import find_mic

    source = _geometry(frame["geometry"])
    labeled = _geometry(label)
    atoms, labeled_atoms = source.aimd_archive_atoms(), labeled.aimd_archive_atoms()
    n = len(atoms)
    order = label["source_to_label_atom_index"]
    if len(labeled_atoms) != n or len(order) != n or any(type(i) is not int for i in order):
        raise MlpError("aimd_label_atom_mapping_invalid")
    if sorted(order) != list(range(n)) or not np.array_equal(
        labeled_atoms.numbers[order], atoms.numbers
    ):
        raise MlpError("aimd_label_atom_mapping_invalid")
    if source.pbc != labeled.pbc or not np.allclose(
        atoms.cell, labeled_atoms.cell, rtol=0, atol=2e-6
    ):
        raise MlpError("aimd_label_cell_or_pbc_changed")
    _, distances = find_mic(labeled_atoms.positions[order] - atoms.positions, atoms.cell, atoms.pbc)
    if np.max(distances) > 2e-5:
        raise MlpError("aimd_label_geometry_changed")
    # A boolean survives both float conversion and equality against 0 or 1.
    for vectors in (label["forces_ev_per_angstrom"], mapped):
        if not isinstance(vectors, (list, tuple)) or any(
            not isinstance(vector, (list, tuple))
            or not all(map(finite_json_number, vector))
            for vector in vectors
        ):
            raise MlpError("aimd_label_invalid_force_component", label["frame_id"])
    forces = np.asarray(label["forces_ev_per_angstrom"], dtype=float)
    if forces.shape != (n, 3) or not np.array_equal(forces[order], np.asarray(mapped)):
        raise MlpError("aimd_label_mapped_forces_mismatch")
    return source, forces[order].tolist()


def feedback_report(manifest, labels, *, method_ref, energy_kind):
    """Bind standalone md_analysis_aimd label results to the pinned MLP plan."""
    plan = {frame["frame_id"]: frame for frame in manifest["frames"]}
    accepted = []
    for label in labels:
        frame_id = label["frame_id"]
        if frame_id not in plan:
            raise MlpError("aimd_feedback_label_outside_plan", frame_id)
        frame = plan[frame_id]
        count = len(frame["geometry"]["symbols"])
        order, forces = label["source_to_label_atom_index"], label["forces_ev_per_angstrom"]
        if (
            len(order) != count or len(forces) != count
            or any(type(index) is not int for index in order)
            or sorted(order) != list(range(count))
        ):
            raise MlpError("aimd_label_atom_mapping_invalid", frame_id)
        accepted.append({
            "frame_id": frame_id, "frame": frame, "label": label,
            "mapped_forces_ev_per_angstrom": [forces[index] for index in order],
        })
    return {
        "schema_version": AIMD_SCHEMA, "status": "ok",
        "method_ref": method_ref, "energy_kind": energy_kind,
        "energy_units": "eV", "force_units": "eV/angstrom",
        "stress_units": "eV/angstrom^3", "stress_sign": "tensile_positive",
        "accepted": accepted, "rejected": [], "missing_frame_ids": [],
    }


def _units_match(
    source: Mapping[str, object], field: str, expected: str, *, required: bool = False,
) -> bool:
    # Reports require the plural field. Standalone label names already encode
    # the units, but any extra metadata must agree with those names.
    return (
        source.get(field + "s", None if required else expected) == expected
        and source.get(field, expected) == expected
    )


def _qe_smearing_contract(label):
    """A standalone label can bypass MD bind. Check its declarations, not just its method name."""
    review = label.get("qe_smearing")
    smeared = label.get("force_source") == "qe_pwscf" and label["energy_kind"] == "electronic_free_energy_ev"
    if review is None and not smeared:
        return None
    if not smeared or not isinstance(review, dict):
        raise MlpError("aimd_qe_smearing_unverified", label["frame_id"])
    width = review.get("input_degauss_ry")
    printed = review.get("stdout")
    if (
        not finite_json_number(width) or width <= 0
        or review.get("input_kind") not in ("gaussian", "gauss")
        or review.get("check") != "compatible_at_printed_precision"
        or not isinstance(printed, dict) or printed.get("multiple")
        or printed.get("kind") != "gaussian"
        or not isinstance(printed.get("width_ry"), str)
        or not re.fullmatch(r"\d{1,12}\.\d{1,15}", printed["width_ry"])
    ):
        raise MlpError("aimd_qe_smearing_unverified", label["frame_id"])
    # Rounded PWscf output only corroborates the input. Never use it to group labels.
    value = Decimal(printed["width_ry"])
    if abs(Decimal(str(width)) - value) > Decimal("0.5").scaleb(value.as_tuple().exponent):
        raise MlpError("aimd_qe_smearing_mismatch", label["frame_id"])
    return {"kind": "gaussian", "degauss_ry": width}


def _surface_contract(label, contract):
    """Reconcile the declared QE surface cohort with each native force label."""
    refs = label.get("artifact_refs", {})
    upfs = {k.removeprefix("qe_upf:"): v.get("sha256") for k, v in refs.items() if k.startswith("qe_upf:")}
    grid = label.get("qe_kpoint_review", {})
    cuts = label.get("qe_input_cutoffs_ry")
    if (
        label.get("force_source") != "qe_pwscf"
        or not re.fullmatch(r"[0-9a-f]{64}", refs.get("input_path", {}).get("sha256", ""))
        or not isinstance(cuts, dict)
        or not all(finite_json_number(cuts.get(k)) and cuts[k] > 0 for k in ("ecutwfc", "ecutrho"))
        or not upfs or any(not re.fullmatch(r"[0-9a-f]{64}", v or "") for v in upfs.values())
        or label.get("qe_upf_review", {}).get("check") != "matched"
        or grid.get("check") != "on_grid" or not grid.get("declared")
        or contract != dict(pbc=label["pbc"], input_cutoffs_ry=cuts,
                            kpoints=grid["declared"], upf_sha256=upfs)
    ):
        raise MlpError("aimd_qe_surface_contract_mismatch", label["frame_id"])


def _check_import_split(report, frame, split):
    """An explicit upstream MD partition follows the source, not a new caller's aliases."""
    source = frame["source"]
    lineage = report.get("mlp_lineage") or {}
    declared = [report.get("feedback_split", split)]
    if "mlp_bindings" in report:
        item = report["mlp_bindings"].get(frame["filename"], {})
        if item.get("frame_id") != frame["frame_id"]:
            raise MlpError("aimd_frame_identity_mismatch", frame["frame_id"])
        declared.append(item.get("split"))
    for field, identity in (
        ("trajectory_splits", source.get("trajectory_id")),
        ("geometry_splits", frame["geometry_sha256"]),
        ("trajectory_task_splits", source.get("task_ref")),
        ("trajectory_artifact_splits", source.get("artifacts", {}).get("path", {}).get("sha256")),
    ):
        if identity and identity in lineage.get(field, {}):
            declared.append(lineage[field][identity])
    if any(value != split for value in declared):
        raise MlpError("aimd_upstream_split_mismatch", frame["frame_id"])


def import_aimd_labels(
    report, bindings, *, energy_reference, expected_manifest=None, previous=None, standalone=False
):
    """Recheck accepted geometry and mapping. Source hashes are declarations from upstream."""
    import numpy as np
    from ase.stress import full_3x3_to_voigt_6_stress

    if report.get("schema_version") != AIMD_SCHEMA or report.get("status") not in {"ok", "partial"}:
        raise MlpError("aimd_relabel_report_required")
    if (
        not _units_match(report, "force_unit", "eV/angstrom", required=True)
        or not _units_match(report, "energy_unit", "eV", required=True)
    ):
        raise MlpError("aimd_label_units_mismatch")
    if report.get("force_basis", "raw") != "raw":
        raise MlpError("aimd_raw_forces_required")
    energy_kind = ENERGY_KINDS.get(report["energy_kind"])
    if energy_kind is None:
        raise MlpError("aimd_label_energy_kind_unsupported")
    accepted = report["accepted"]
    if len(accepted) > 128:
        raise MlpError("aimd_accepted_count_out_of_range")
    by_id = {binding.frame_id: binding for binding in bindings}
    ids = [row["frame_id"] for row in accepted]
    if len(ids) != len(set(ids)) or len(by_id) != len(bindings) or set(ids) != by_id.keys():
        raise MlpError("aimd_bindings_must_match_accepted_frames")
    if expected_manifest is not None:
        planned = {frame["frame_id"]: frame for frame in expected_manifest["frames"]}
        if not set(ids) <= planned.keys():
            raise MlpError("aimd_feedback_label_outside_plan")
    else:
        planned = None
    frames = []
    surface_contract = (report.get("mlp_lineage") or {}).get("qe_surface_contract")
    rejected = list(report["rejected"])
    qualifiers = {k: v for k, v in report.items() if k != "status"}
    for row in accepted:
        frame_id, frame, label = row["frame_id"], row["frame"], row["label"]
        binding = by_id[frame_id]
        source = frame["source"]
        if any(item.get("force_basis", "raw") != "raw" for item in (row, label)):
            raise MlpError("aimd_raw_forces_required", frame_id)
        if (
            not _units_match(row, "force_unit", report["force_units"])
            or not _units_match(label, "force_unit", report["force_units"])
            or not _units_match(label, "energy_unit", report["energy_units"])
        ):
            raise MlpError("aimd_label_units_mismatch", frame_id)
        if (
            frame_id != frame["frame_id"]
            or frame_id != label["frame_id"]
            or frame.get("atom_index_base") != 0
            or _aimd_digest(frame["geometry"]) != frame["geometry_sha256"]
            or _aimd_digest({"geometry": frame["geometry"], "source": source}) != frame_id
        ):
            raise MlpError("aimd_frame_identity_mismatch", frame_id)
        # Standalone label files have not gone through MD's accepted/rejected
        # partition. Keep their bindings for identity checks, never their failed forces.
        failed = standalone and planned is not None and label["scf_status"] in ("failed", "unknown")
        metadata = label
        if failed:
            metadata = label.copy()
            status = metadata.pop("scf_status")
            native = metadata.pop("scf", status)
            if native == "limit_reached":
                native = "failed"
            if native != status or metadata.pop("electronic_converged", False) is not False:
                raise MlpError("aimd_label_method_or_scf_mismatch", frame_id)
        elif (
            label["scf_status"] != "converged"
            or label.get("scf", "converged") != "converged"
            or label.get("electronic_converged", True) is not True
        ):
            raise MlpError("aimd_label_method_or_scf_mismatch", frame_id)
        if label["method_ref"] != report["method_ref"] or label["energy_kind"] != report["energy_kind"]:
            raise MlpError("aimd_label_method_or_scf_mismatch", frame_id)
        _check_import_split(report, frame, binding.split)
        bound = binding.model_dump()
        for record in (qualifiers, row, frame, metadata):
            check_label_binding(record, bound)
        if not finite_json_number(label["energy_ev"]):
            raise MlpError("aimd_label_invalid_energy", frame_id)
        origin = source.get("trajectory_id") or source["task_ref"]
        if planned is not None:
            proposal = planned[frame_id]
            if (
                proposal != frame
                or binding.split != "train"
                or binding.parent_id != proposal["parent_id"]
                or binding.trajectory_id != proposal["trajectory_id"]
                or binding.electronic_state.model_dump(mode="json") != proposal["electronic_state"]
                or any(
                    getattr(binding, key) != proposal[key]
                    for key in OPTIONAL_HOLDOUT_GROUPS.values()
                    if key in proposal
                )
            ):
                raise MlpError("aimd_feedback_identity_or_training_split_mismatch", frame_id)
        evidence_kind = EVIDENCE_KINDS.get(label["source_kind"])
        if evidence_kind is None:
            raise MlpError("aimd_label_source_unknown", frame_id)
        artifact_sha = label["artifact_sha256"]
        artifact_ref = label.get("artifact_refs", {}).get("path")
        if artifact_ref is not None and artifact_ref.get("sha256") != artifact_sha:
            raise MlpError("aimd_label_source_digest_mismatch", frame_id)
        geometry, forces = _verify_label(frame, label, row["mapped_forces_ev_per_angstrom"])
        if failed:
            if not re.fullmatch(r"[0-9a-f]{64}", artifact_sha):
                raise MlpError("aimd_label_source_digest_mismatch", frame_id)
            rejected.append(dict(frame_id=frame_id, task_ref=label["task_ref"], artifact_sha256=artifact_sha,
                                 reason="label SCF convergence required", scf_status=label["scf_status"]))
            continue
        if not all(geometry.pbc) and (evidence_kind == "native" or surface_contract is not None):
            _surface_contract(label, surface_contract)
        elif all(geometry.pbc) and surface_contract is not None:
            raise MlpError("aimd_qe_surface_contract_mismatch", frame_id)
        stress_options = {}
        native_stress = label.get("stress_ev_per_angstrom3")
        if native_stress is not None:
            if (
                not _units_match(report, "stress_unit", "eV/angstrom^3", required=True)
                or report.get("stress_sign") != "tensile_positive"
                or label.get("stress_sign", report["stress_sign"]) != report["stress_sign"]
                or not _units_match(label, "stress_unit", report["stress_units"])
            ):
                raise MlpError("aimd_native_stress_convention_mismatch", frame_id)
            native_stress = _VOIGT_VALUES.validate_python(native_stress)
            stress_options = {
                "stress": native_stress,
                "stress_unit": "eV/angstrom^3",
                "stress_sign": "tensile_positive",
            }
        if binding.stress is not None:
            if binding.stress.artifact_sha256 != artifact_sha:
                raise MlpError("aimd_stress_source_digest_mismatch", frame_id)
            if (
                binding.stress.label_frame_index is not None
                and binding.stress.label_frame_index != binding.label_frame_index
            ):
                raise MlpError("aimd_stress_source_frame_mismatch", frame_id)
            stress_options = binding.stress.model_dump(exclude={"artifact_sha256", "label_frame_index"})
        smearing = _qe_smearing_contract(label)
        resolved = MlpLabeledFrame(
            frame_id=frame_id,
            parent_id=binding.parent_id,
            trajectory_id=binding.trajectory_id,
            metal_group=binding.metal_group,
            rotation_group=binding.rotation_group,
            structure_class=binding.structure_class,
            split=binding.split,
            geometry=geometry,
            source={
                "evidence_kind": evidence_kind,
                "source_ref": label["task_ref"],
                "source_sha256": artifact_sha,
                "source_frame_index": binding.label_frame_index,
                "method_ref": label["method_ref"],
                "source_version": AIMD_SCHEMA,
                "energy_reference": energy_reference,
                "energy_kind": energy_kind,
                "upstream_energy_kind": label["energy_kind"],
                **({"qe_smearing_contract": smearing} if smearing else {}),
                "upstream_source_to_label_atom_index": label["source_to_label_atom_index"],
                "upstream_force_source": label.get("force_source"),
                "electronic_converged": True,
                "electronic_state": binding.electronic_state,
                "origin_trajectory_ref": origin,
            },
            energy=label["energy_ev"],
            energy_unit="eV",
            forces=forces,
            force_unit="eV/angstrom",
            force_basis="raw",
            sample_weight=binding.sample_weight,
            **stress_options,
        )
        _, _, _, canonical_stress = canonical_labels(resolved, aimd_archive=True)
        if (
            native_stress is not None and binding.stress is not None
            and not np.allclose(
                full_3x3_to_voigt_6_stress(canonical_stress), native_stress, rtol=0, atol=1e-10
            )
        ):
            raise MlpError("aimd_native_stress_value_mismatch", frame_id)
        frames.append(resolved.model_dump(mode="json"))
    missing = set(report["missing_frame_ids"])
    rejected_ids = {row["frame_id"] for row in rejected}
    if (
        len(rejected_ids) != len(rejected)
        or {frame["frame_id"] for frame in frames} & (missing | rejected_ids)
        or missing & rejected_ids
    ):
        raise MlpError("conflicting_aimd_label_status")
    plan_sha = digest(expected_manifest) if expected_manifest is not None else None
    if previous is not None:
        if plan_sha is None or previous.get("feedback_manifest_sha256") != plan_sha:
            raise MlpError("aimd_previous_feedback_plan_mismatch")
        accumulated = {row["frame_id"]: row for row in previous["frames"]}
        for row in frames:
            frame_id = row["frame_id"]
            if accumulated.setdefault(frame_id, row) != row:
                raise MlpError("aimd_previous_label_conflict", frame_id)
        for row in accumulated.values():
            prior_source = row["source"]
            if (
                prior_source["method_ref"] != report["method_ref"]
                or prior_source["energy_kind"] != energy_kind
                or prior_source.get("upstream_energy_kind", report["energy_kind"])
                != report["energy_kind"]
                or prior_source["energy_reference"] != energy_reference
            ):
                raise MlpError("aimd_previous_label_reference_mismatch")
        frames = list(accumulated.values())
        prior_rejections = {row["frame_id"]: row for row in previous["rejected"]}
        prior_rejections.update({row["frame_id"]: row for row in rejected})
        rejected = [row for key, row in sorted(prior_rejections.items()) if key not in accumulated]
        missing -= accumulated.keys()
    if planned is not None:
        if not (missing | rejected_ids) <= planned.keys():
            raise MlpError("aimd_feedback_label_outside_plan")
        accepted_ids = {row["frame_id"] for row in frames}
        unresolved_rejections = {row["frame_id"] for row in rejected}
        missing = planned.keys() - accepted_ids - unresolved_rejections
    # Partial returns, old MD reports, and standalone labels all meet here.
    smearing = frames[0]["source"].get("qe_smearing_contract") if frames else None
    for container in (report, report.get("mlp_lineage"), previous):
        if (
            frames and isinstance(container, dict) and "qe_smearing_contract" in container
            and container["qe_smearing_contract"] != smearing
        ):
            raise MlpError("aimd_qe_smearing_mismatch", "manifest")
    # The same trajectory must keep its group even across partial returns.
    groups = {}
    partitions: dict[tuple[str, str], str] = {}
    source_frames = set()
    for row in frames:
        source = row["source"]
        if source.get("qe_smearing_contract") != smearing:
            raise MlpError("aimd_qe_smearing_mismatch", row["frame_id"])
        if (
            source.get("upstream_force_source") == "qe_pwscf"
            and source["energy_kind"] == "free_energy" and not smearing
        ):
            raise MlpError("aimd_qe_smearing_unverified", row["frame_id"])
        origin = source["origin_trajectory_ref"]
        group = (
            row["parent_id"], row["trajectory_id"], row["split"], source["electronic_state"],
            row.get("metal_group"), row.get("rotation_group"),
        )
        if groups.setdefault(origin, group) != group:
            raise MlpError("aimd_source_trajectory_group_mismatch", origin)
        for kind, identity in frame_groups(MlpLabeledFrame.model_validate(row)):
            if partitions.setdefault((kind, identity), row["split"]) != row["split"]:
                raise MlpError(f"cross_split_{kind}_leakage", identity)
        key = source["source_sha256"], source["source_frame_index"]
        if key in source_frames:
            raise MlpError("duplicate_source_frame", row["frame_id"])
        source_frames.add(key)
    # A frame ID includes upstream file hashes. Recreating an identical trajectory
    # can change those hashes, permuting a seeded shuffle before the first update.
    originals = planned if planned is not None else {row["frame_id"]: row["frame"] for row in accepted}

    def order(row):
        frame_id = row["frame_id"]
        if frame_id not in originals:
            raise MlpError("aimd_feedback_label_outside_plan", frame_id)
        time_fs = originals[frame_id].get("time_fs")
        if time_fs is not None and not finite_json_number(time_fs):
            raise MlpError("aimd_invalid_frame_time", frame_id)
        return time_fs is None, time_fs, digest(row["geometry"]), frame_id

    frames.sort(key=order)
    surfaces = sum(not all(row["geometry"]["pbc"]) for row in frames)
    return {
        **({"surface_archive": {
            "frames_count": surfaces, "training_eligible": False,
            "qe_surface_contract": surface_contract,
            "scope": "Inspect original PBC and labels only. Fitting and engine use require full periodicity.",
        }} if surfaces else {}),
        "frame_order": "time_geometry_v1",
        "status": "empty" if not frames else "partial" if missing or rejected else "ok",
        "frames": frames,
        "rejected": rejected,
        "missing_frame_ids": sorted(missing),
        "feedback_manifest_sha256": plan_sha,
        **({"qe_smearing_contract": smearing} if smearing else {}),
    }


def _event_candidates(selections):
    """Keep the upstream identity and bind it to one declared mother trajectory."""
    events = {}
    groups, trajectories = {}, {}
    for binding, selection in selections:
        if (
            selection.get("schema_version") != AIMD_SCHEMA
            or selection.get("status") not in {"ok", "empty"}
            or len(selection["frames"]) > 128
        ):
            raise MlpError("aimd_event_selection_required")
        group = (
            binding.parent_id,
            binding.trajectory_id,
            binding.electronic_state,
            binding.metal_group,
            binding.rotation_group,
        )
        if trajectories.setdefault(binding.trajectory_id, group) != group:
            raise MlpError("aimd_source_trajectory_group_mismatch", binding.trajectory_id)
        for row in selection["frames"]:
            source = row["source"]
            trajectory = source.get("trajectory_id") or selection.get("trajectory_id")
            if trajectory is not None and trajectory != binding.trajectory_id:
                raise MlpError("aimd_event_trajectory_mismatch", row["frame_id"])
            origin = trajectory or source["task_ref"]
            if groups.setdefault(origin, group) != group:
                raise MlpError("aimd_source_trajectory_group_mismatch", origin)
            event = row.get("pair_event") or row.get("interface_event")
            if (
                not isinstance(event, dict)
                or type(row.get("step")) is not int
                or row["step"] < 0
                or not finite_json_number(row.get("time_fs"))
                or not finite_json_number(event.get("time_fs"))
                or not finite_json_number(event.get("relative_time_fs"))
                or not math.isclose(
                    row["time_fs"] - event["time_fs"], event["relative_time_fs"], abs_tol=1e-8
                )
            ):
                raise MlpError("aimd_event_context_required", row["frame_id"])
            if (
                row.get("atom_index_base") != 0
                or _aimd_digest(row["geometry"]) != row["geometry_sha256"]
                or _aimd_digest({"geometry": row["geometry"], "source": source}) != row["frame_id"]
            ):
                raise MlpError("aimd_frame_identity_mismatch", row["frame_id"])
            proposal = {
                **row,
                "parent_id": binding.parent_id,
                "trajectory_id": binding.trajectory_id,
                "electronic_state": binding.electronic_state.model_dump(mode="json"),
                "selection_reason": "aimd_event_window",
                **{
                    key: getattr(binding, key)
                    for key in OPTIONAL_HOLDOUT_GROUPS.values()
                    if getattr(binding, key) is not None
                },
            }
            prior = events.get(row["frame_id"])
            if prior is not None and any(
                prior.get(key) != proposal.get(key)
                for key in (
                    "parent_id",
                    "trajectory_id",
                    "electronic_state",
                    "step",
                    "time_fs",
                    *OPTIONAL_HOLDOUT_GROUPS.values(),
                )
            ):
                raise MlpError("conflicting_aimd_event_candidate", row["frame_id"])
            if prior is None or _event_order(proposal) < _event_order(prior):
                events[row["frame_id"]] = proposal
    return sorted(
        events.values(),
        key=_event_order,
    )


def _event_order(row):
    event = row.get("pair_event") or row["interface_event"]
    return abs(event["relative_time_fs"]), row["time_fs"], row["frame_id"], digest(event)


def _selection_origin(row):
    source = row["source"]
    return source.get("trajectory_id") or source["task_ref"]


def _near_in_time(row, times, spacing):
    time_fs = row.get("time_fs")
    return time_fs is not None and any(abs(time_fs - old) < spacing for old in times)


def _neb_proposals(bands):
    """Resolve image identities on the final accepted band of each pinned receipt."""
    from chem_compute_ml.mlp_neb import VERSION

    for band in bands:
        rows, candidates = band["path"], band["relabel_candidates"]
        if (
            band.get("path_version") != VERSION
            or digest(rows) != band["path_sha256"]
            or digest(candidates) != band["relabel_candidates_sha256"]
        ):
            raise MlpError("neb_relabel_band_identity_mismatch")
        if band["electronic_state"] is None:
            raise MlpError("mlp_feedback_requires_electronic_state")
        for candidate in candidates:
            image = candidate["image"]
            if type(image) is not int or not 0 < image < len(rows) - 1:
                raise MlpError("neb_candidate_image_invalid")
            row = rows[image]
            geometry = dict(row["geometry"])
            geometry["symbols"] = geometry.pop("species")
            if (
                row["image"] != image or candidate["geometry_sha256"] != row["geometry_sha256"]
                or geometry_key(_geometry(geometry).to_ase()) != row["geometry_sha256"]
            ):
                raise MlpError("neb_candidate_geometry_digest_mismatch", image)
            source = {
                "task_ref": band["run_sha256"], "source_kind": "mlp_neb",
                "model_sha256": band["model_sha256"], "band_sha256": band["path_sha256"],
                "candidate_ref": f"{band['path_sha256']}:image-{image}", "image": image,
            }
            frame_id = _aimd_digest({"geometry": geometry, "source": source})
            yield band, candidate, {
                "frame_id": frame_id, "geometry": geometry, "source": source,
                "geometry_sha256": _aimd_digest(geometry), "atom_index_base": 0,
                "step": image, "time_fs": None, "path_distance_angstrom": row["path_distance_angstrom"],
                "path_triggers": candidate["triggers"], "parent_id": band["parent_id"],
                "trajectory_id": band["trajectory_id"], "electronic_state": band["electronic_state"],
                "filename": f"{frame_id}.extxyz", "import_status": "needs_dft_label",
                **{key: band[key] for key in OPTIONAL_HOLDOUT_GROUPS.values() if key in band},
            }


def _candidate_keys(atoms):
    # Keep one persisted identity per frame. Probe alternate bases only on
    # the bounded candidate side, never rebuilding historical dataset shards.
    return (split_geometry_key(atoms), *cyclic_geometry_keys(atoms))


def _already_seen(keys, state_sha, seen):
    return any((key, state_sha) in seen for key in keys)


def _protected_candidate(row, origin, keys, protected_groups, protected_geometries):
    return (
        not protected_geometries.isdisjoint(keys)
        or row["geometry_sha256"] in protected_geometries
        or ("parent", row["parent_id"]) in protected_groups
        or ("trajectory", row["trajectory_id"]) in protected_groups
        or ("origin_trajectory", origin) in protected_groups
        or any(
            (kind, row.get(field)) in protected_groups
            for kind, field in OPTIONAL_HOLDOUT_GROUPS.items()
        )
    )


def _relabel_exclusion(
    row: Mapping[str, object], origin: Mapping[str, object] | None = None
) -> str | None:
    """Check provenance even on older receipts, before applying a quota."""
    family = origin if origin is not None else row
    try:
        parent = candidate_parent(row, family)
        if not parent or parent != family.get("parent_id"):
            raise ValueError("missing parent")
        for field in ("trajectory_id", *OPTIONAL_HOLDOUT_GROUPS.values()):
            if field not in family and field != "trajectory_id" and field not in row:
                continue
            value = family.get(field)
            if not isinstance(value, str) or value.strip() != value or row.get(field, value) != value:
                raise ValueError("invalid family binding")
            verified_identifier(value)
    except ValueError as exc:
        raise MlpError("candidate_segment_identity_mismatch") from exc
    reason = candidate_exclusion(row)
    if origin is None:
        return reason
    # An unconverged band and the last good frame of a stopped trajectory
    # can both be relabeled. Neither is a confirmed DFT result.
    source = {k: v for k, v in origin.items() if k != "converged"}
    if source.get("status") == "stopped":
        source.pop("status")
    upstream = candidate_exclusion(source)
    return "held_out" if "held_out" in (upstream, reason) else upstream or reason


def plan_relabel_candidates(
    segments,
    budget,
    prior_manifests=(),
    known_frames=(),
    protected_models=(),
    comparison_models=(),
    local=None,
    *,
    aimd_events=(),
    max_event_candidates=None,
    previous_scoring=None,
    isolate_model_failures=False,
    retry_frames=(),
    dataset_identities=(),
    neb_bands=(),
):
    """Use chronological spacing and the exact simulation geometry for AIMD label binding."""
    candidates = {}
    boundaries = {}
    for segment in segments:
        if digest(segment["relabel_candidates"]) != segment["relabel_candidates_sha256"]:
            raise MlpError("segment_candidate_digest_mismatch")
        for candidate in segment["relabel_candidates"]:
            if (
                not segment["segment_start_step"] < candidate["step"] <= segment["end_step"]
                or candidate["model_sha256"] != segment["model_sha256"]
                or candidate["parent_id"] != segment["parent_id"]
                or candidate["trajectory_id"] != segment["trajectory_id"]
            ):
                raise MlpError("candidate_segment_identity_mismatch", candidate["candidate_id"])
            key = (segment["run_sha256"], candidate["step"])
            row = (segment, candidate)
            if key in candidates and candidates[key][1] != candidate:
                raise MlpError("conflicting_mlp_candidate", candidate["candidate_id"])
            candidates[key] = row
    if local and local.include_support_boundary:
        for segment in segments:
            if segment.get("boundary") is None:
                continue
            run = segment["run_sha256"]
            for reason, snapshot in (
                ("before_support_exit", segment["last_good"]),
                ("rejected_support_exit", segment["boundary"]),
            ):
                step = snapshot["step"]
                key = (run, step)
                candidate = {
                    **snapshot,
                    "parent_id": segment["parent_id"],
                    "trajectory_id": segment["trajectory_id"],
                    "candidate_ref": f"mlp-md.{run[:20]}.{step}",
                }
                if key in boundaries and boundaries[key] != reason:
                    raise MlpError("conflicting_mlp_boundary", candidate["candidate_ref"])
                if (
                    key in candidates
                    and candidates[key][1]["geometry_sha256"] != candidate["geometry_sha256"]
                ):
                    raise MlpError("conflicting_mlp_boundary", candidate["candidate_ref"])
                boundaries[key] = reason
                candidates[key] = (segment, candidate)
    cost = Decimal(str(budget.cost_per_label))
    available = Decimal(str(budget.budget))
    limit = budget.max_candidates
    if cost * limit > available:
        limit = int(available // cost)
    frames, eligible, seen, previous = [], [], set(), {}
    protected_groups = {group for model in protected_models for group in model.held_out_groups}
    excluded: Counter[str] = Counter()

    def admissible(row: Mapping[str, object], origin: Mapping[str, object] | None = None) -> bool:
        reason = _relabel_exclusion(row, origin)
        if reason == "held_out":
            protected_groups.add(("parent", (origin or row)["parent_id"]))
        elif reason:
            excluded[reason] += 1
            return False
        return True

    # Resolve every family holdout before selecting even the first frame.
    event_rows = _event_candidates(aimd_events)
    neb_rows = list(_neb_proposals(neb_bands))
    pool_count = len(candidates) + len(event_rows) + len(neb_rows)
    candidates = {
        key: (segment, row) for key, (segment, row) in candidates.items() if admissible(row, segment)
    }
    event_rows = [row for row in event_rows if admissible(row)]
    neb_rows = [proposal for band, row, proposal in neb_rows if admissible(row, band)]
    retry_frames = [row for row in retry_frames if admissible(row)]
    protected_geometries = {
        key for model in protected_models for key in model.held_out_geometry_sha256
    }
    for known, groups, geometries in dataset_identities:
        seen.update(known)
        protected_groups.update(groups)
        protected_geometries.update(geometries)
    for row in known_frames:
        frame = MlpLabeledFrame.model_validate(row)
        state = frame.source.electronic_state
        if state is None and frame.split == "train":
            continue
        key = split_geometry_key(frame.geometry.to_ase())
        if state is not None:
            seen.add((key, digest(state.model_dump(mode="json"))))
        if frame.split != "train":
            protected_groups.update(frame_groups(frame))
            protected_geometries.add(key)
    previous_times = {}
    retry_ids = {row["frame_id"] for row in retry_frames}
    for manifest in prior_manifests:
        for frame in manifest["frames"]:
            if frame["frame_id"] in retry_ids:
                continue
            seen.add(
                (
                    split_geometry_key(_geometry(frame["geometry"]).to_ase()),
                    digest(frame["electronic_state"]),
                )
            )
            if frame.get("time_fs") is not None:
                previous_times.setdefault(_selection_origin(frame), []).append(frame["time_fs"])
    excluded_previous = 0
    excluded_holdout = 0
    retried = []
    for row in sorted(retry_frames, key=lambda frame: (frame.get("time_fs") or 0, frame["frame_id"])):
        if comparison_models and any(
            model.get("electronic_state") != row["electronic_state"]
            for model, _ in comparison_models
        ):
            raise MlpError("relabel_comparison_state_mismatch")
        origin = _selection_origin(row)
        keys = _candidate_keys(_geometry(row["geometry"]).to_ase())
        if _protected_candidate(row, origin, keys, protected_groups, protected_geometries):
            excluded_holdout += 1
            continue
        state_sha = digest(row["electronic_state"])
        times = previous_times.setdefault(origin, [])
        if _already_seen(keys, state_sha, seen) or _near_in_time(row, times, budget.minimum_spacing_fs):
            excluded_previous += 1
            continue
        if len(retried) == limit:
            break
        retried.append(row)
        seen.add((keys[0], state_sha))
        if row.get("time_fs") is not None:
            times.append(row["time_fs"])
    limit -= len(retried)
    for row in event_rows:
        keys = _candidate_keys(_geometry(row["geometry"]).to_ase())
        origin = _selection_origin(row)
        if _protected_candidate(row, origin, keys, protected_groups, protected_geometries):
            excluded_holdout += 1
            continue
        state_sha = digest(row["electronic_state"])
        if _already_seen(keys, state_sha, seen) or any(
            abs(row["time_fs"] - time) < budget.minimum_spacing_fs
            for time in previous_times.get(origin, ())
        ):
            excluded_previous += 1
            continue
        eligible.append(row)
    for (run, step), (segment, candidate) in sorted(
        candidates.items(), key=lambda item: (item[0] not in boundaries, item[0][1], item[0][0])
    ):
        if not comparison_models and len(frames) == limit:
            break
        state = segment["electronic_state"]
        if state is None:
            raise MlpError("mlp_feedback_requires_electronic_state")
        geometry = dict(candidate["geometry"])
        geometry["symbols"] = geometry.pop("species")
        atoms = _geometry(geometry).to_ase()
        if geometry_key(atoms) != candidate["geometry_sha256"]:
            raise MlpError("mlp_candidate_geometry_digest_mismatch")
        keys = _candidate_keys(atoms)
        optional_groups = {
            key: segment[key] for key in OPTIONAL_HOLDOUT_GROUPS.values() if key in segment
        }
        if _protected_candidate(
            {**candidate, **optional_groups}, run, keys, protected_groups, protected_geometries
        ):
            excluded_holdout += 1
            continue
        state_sha = digest(state)
        if _already_seen(keys, state_sha, seen) or any(
            abs(candidate["time_fs"] - time) < budget.minimum_spacing_fs
            for time in previous_times.get(run, ())
        ):
            excluded_previous += 1
            continue
        if (
            not comparison_models
            and candidate["time_fs"] - previous.get(run, -float("inf")) < budget.minimum_spacing_fs
        ):
            continue
        source = {
            "task_ref": run,
            "source_kind": "mlp_dynamics",
            "model_sha256": segment["model_sha256"],
            "candidate_ref": candidate["candidate_ref"],
            "step": candidate["step"],
        }
        frame_id = _aimd_digest({"geometry": geometry, "source": source})
        proposal = {
            **optional_groups,
            "frame_id": frame_id,
            "geometry": geometry,
            "source": source,
            "geometry_sha256": _aimd_digest(geometry),
            "atom_index_base": 0,
            "step": candidate["step"],
            "time_fs": candidate["time_fs"],
            "parent_id": candidate["parent_id"],
            "trajectory_id": candidate["trajectory_id"],
            "electronic_state": state,
            "filename": f"{frame_id}.extxyz",
            "import_status": "needs_dft_label",
        }
        if (run, step) in boundaries:
            proposal["selection_reason"] = boundaries[(run, step)]
        if comparison_models:
            eligible.append(proposal)
        else:
            frames.append(proposal)
        seen.add((keys[0], state_sha))
        previous[run] = candidate["time_fs"]
    for row in neb_rows:
        origin = _selection_origin(row)
        keys = _candidate_keys(_geometry(row["geometry"]).to_ase())
        if _protected_candidate(row, origin, keys, protected_groups, protected_geometries):
            excluded_holdout += 1
            continue
        state_sha = digest(row["electronic_state"])
        if _already_seen(keys, state_sha, seen):
            excluded_previous += 1
            continue
        seen.add((keys[0], state_sha))
        if comparison_models:
            eligible.append(row)
        elif len(frames) < limit:
            frames.append(row)
    comparison = None
    scoring = {}
    if comparison_models:
        frames, comparison, scoring = _select_by_disagreement(
            eligible,
            comparison_models,
            budget,
            limit,
            local,
            max_event_candidates,
            previous_scoring,
            isolate_model_failures,
        )
    frames = retried + frames
    return {
        "status": "partial"
        if comparison and comparison.get("failed_models")
        else "ok"
        if frames
        else "empty",
        "schema_version": AIMD_SCHEMA,
        "frames": frames,
        "file_sha256": {},
        "selection_basis": (
            "force_disagreement_and_trajectory_coverage"
            if comparison_models
            else "neb_peaks_and_geometry_deduplication" if neb_rows
            else "geometry_deduplication_and_chronological_spacing"
        ),
        **({"comparison": comparison, "scoring": scoring} if comparison is not None else {}),
        "pool_count": pool_count,
        **({"excluded_ineligible": dict(excluded)} if excluded else {}),
        **({"retried_frames": len(retried)} if retry_ids else {}),
        "excluded_duplicate_or_previously_planned": excluded_previous,
        "excluded_protected_holdout": excluded_holdout,
        "planned_cost": float(cost * len(frames)),
        "cost_unit": budget.cost_unit,
        "budget": budget.budget,
    }


def _coverage_order(rows, *, by_parent=False):
    """Take one candidate per trajectory before taking a second from any trajectory."""
    groups = Counter()
    ranked = []
    for row in rows:
        trajectory = row["parent_id"] if by_parent else (row["parent_id"], row["trajectory_id"])
        ranked.append((groups[trajectory], row))
        groups[trajectory] += 1
    return [row for _, row in sorted(ranked, key=lambda item: item[0])]


def _select_by_disagreement(
    eligible,
    models,
    budget,
    limit,
    local,
    max_event_candidates,
    previous_scoring,
    isolate_model_failures,
):
    shas = [sha for _, sha in models]
    states = [model.get("electronic_state") for model, _ in models]
    if len(set(shas)) != len(shas) or any(state != states[0] for state in states):
        raise MlpError("relabel_comparison_models_must_be_distinct_and_match_state")
    if not states[0] or any(row["electronic_state"] != states[0] for row in eligible):
        raise MlpError("relabel_comparison_state_mismatch")
    events = [row for row in eligible if row.get("selection_reason") == "aimd_event_window"]
    event_limit = len(events) if max_event_candidates is None else max_event_candidates
    boundary = [
        row
        for row in eligible
        if row.get("selection_reason") in {"before_support_exit", "rejected_support_exit"}
    ]
    scoreable = [row for row in eligible if "selection_reason" not in row]
    pool = _coverage_order(scoreable)[: budget.max_scored_candidates] if limit else []
    diagnostics = {
        "model_sha256": shas,
        "scoring_version": DISAGREEMENT_VERSION,
        "force_convention": FORCE_SCORING_CONVENTION,
        "eligible": len(eligible),
        "attempted_candidates": len(pool),
        "model_loads": 0,
        "predictions_attempted": 0,
        "predictions_evaluated": 0,
        "candidates_with_full_comparison": 0,
        "failures": {},
        "support_boundary_frames": len(boundary),
        "eligible_event_frames": len(events),
        "excluded_near_duplicates": 0,
        "uncertainty_calibration": "not_assessed",
    }
    scores, raw_forces = _disagreement_scores(
        pool, models, diagnostics, previous_scoring, isolate_model_failures
    )
    ranked = [
        {**row, "force_disagreement_ev_per_angstrom": scores[row["geometry_sha256"]]}
        for row in pool
        if row["geometry_sha256"] in scores
    ]
    diagnostics["candidates_with_full_comparison"] = len(ranked)
    if local is not None:
        anchors = defaultdict(list)
        for row in ranked:
            if (
                row["force_disagreement_ev_per_angstrom"]
                >= local.force_disagreement_ev_per_angstrom
            ):
                source = row["source"]
                anchors[source.get("band_sha256", source["task_ref"])].append(row["step"])
        diagnostics["disagreement_trigger_steps"] = sum(map(len, anchors.values()))
        selected_ids = {row["frame_id"] for row in boundary}
        ranked = [
            {**row, "selection_reason": "disagreement_window"}
            for row in ranked
            if row["frame_id"] not in selected_ids
            and any(
                abs(row["step"] - step) <= local.window_steps
                for step in anchors[row["source"].get("band_sha256", row["source"]["task_ref"])]
            )
        ]
    ordered = _coverage_order(
        sorted(ranked, key=lambda row: -row["force_disagreement_ev_per_angstrom"])
    )
    selected = []
    times = defaultdict(list)
    selected_geometries = defaultdict(list)
    selected_keys = set()
    event_count = 0
    for row in [*boundary, *_coverage_order(events, by_parent=True), *ordered] if limit else ():
        reason = row.get("selection_reason")
        event = reason == "aimd_event_window"
        if event and event_count >= event_limit:
            continue
        run = _selection_origin(row)
        if reason not in {
            "before_support_exit",
            "rejected_support_exit",
        } and _near_in_time(row, times[run], budget.minimum_spacing_fs):
            continue
        if events or (local and local.minimum_geometry_rmsd_angstrom):
            geometry = _geometry(row["geometry"]).to_ase()
        if events:
            keys = _candidate_keys(geometry)
            state_sha = digest(row["electronic_state"])
            if _already_seen(keys, state_sha, selected_keys):
                diagnostics["excluded_near_duplicates"] += 1
                continue
        if local and local.minimum_geometry_rmsd_angstrom:
            key = row["parent_id"] if events else (row["parent_id"], row["trajectory_id"])
            if any(
                _same_trajectory_geometry(old, geometry, local.minimum_geometry_rmsd_angstrom)
                for old in selected_geometries[key]
            ):
                diagnostics["excluded_near_duplicates"] += 1
                continue
            selected_geometries[key].append(geometry)
        selected.append(row)
        if events:
            selected_keys.add((keys[0], state_sha))
        event_count += int(event)
        if row.get("time_fs") is not None:
            times[run].append(row["time_fs"])
        if len(selected) == limit:
            break
    diagnostics["selected_event_frames"] = event_count
    return selected, diagnostics, raw_forces


def _disagreement_scores(pool, models, diagnostics, previous_scoring, isolate_model_failures=False):
    import numpy as np

    from chem_compute_ml.mlp_fitting import score_mlp_frames

    previous = previous_scoring or {}
    geometries = {row["geometry_sha256"]: _geometry(row["geometry"]) for row in pool}
    batches = {}
    reused = Counter()
    diagnostics.update(
        reused_model_frame_predictions=0,
        invalid_cached_predictions=0,
        load_seconds=0.0,
        inference_seconds=0.0,
    )
    for artifact, sha in models:
        entries = previous.get(sha, {})
        if not isinstance(entries, dict) or len(entries) > 320:
            raise MlpError("mlp_relabel_cached_force_table_invalid", sha)
        current = {}
        pending = []
        for key, geometry in geometries.items():
            if key not in entries:
                pending.append(key)
                continue
            prediction = entries[key]
            if (
                not isinstance(prediction, dict)
                or prediction.get("status", "ok") != "ok"
                or not finite_json_number(prediction.get("energy_ev"))
                or not raw_prediction(prediction, len(geometry.species))
            ):
                diagnostics["invalid_cached_predictions"] += 1
                pending.append(key)
                continue
            current[key] = prediction
            reused[key] += 1
        diagnostics["reused_model_frame_predictions"] += len(current)
        if pending:
            result = score_mlp_frames(artifact, sha, [geometries[key] for key in pending])
            if "records" not in result:
                code = result.get("code", "relabel_model_load_failed")
                if not isolate_model_failures:
                    raise MlpError(code, sha)
                diagnostics.setdefault("failed_models", {})[sha] = code
                batches[sha] = current
                continue
            diagnostics["model_loads"] += result["loads"]
            diagnostics["torch_threads"] = result["torch_threads"]
            diagnostics["load_seconds"] += result["load_seconds"]
            diagnostics["inference_seconds"] += result["score_seconds"]
            diagnostics["predictions_attempted"] += len(pending)
            for key, entry in zip(pending, result["records"], strict=True):
                if entry["status"] == "ok":
                    current[key] = {
                        "forces_ev_per_angstrom": entry["forces_ev_per_angstrom"],
                        "energy_ev": entry["energy_ev"],
                    }
                    diagnostics["predictions_evaluated"] += 1
                else:
                    code = entry["code"]
                    failures = diagnostics["failures"]
                    failures[code] = failures.get(code, 0) + 1
        batches[sha] = current
    diagnostics["reused_scored_candidates"] = sum(count == len(models) for count in reused.values())
    scores = {}
    ordered_batches = [batches[sha] for sha in sorted(batches)]
    for row in pool:
        key = row["geometry_sha256"]
        if all(key in batch for batch in ordered_batches):
            forces = np.asarray([batch[key]["forces_ev_per_angstrom"] for batch in ordered_batches])
            scores[key] = float(np.sqrt(np.mean(np.var(forces, axis=0))))
    return scores, batches


def _same_trajectory_geometry(first, second, threshold):
    """Compare centered, atom-aligned periodic displacements within a fixed cell."""
    import numpy as np
    from ase.geometry import find_mic

    if not np.array_equal(first.numbers, second.numbers) or not np.allclose(
        first.cell, second.cell, rtol=0, atol=1e-8
    ):
        return False
    displacement = second.positions - first.positions
    displacement, _ = find_mic(displacement - displacement[0], first.cell, first.pbc)
    centered = displacement - displacement.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum(centered * centered, axis=1)))) < threshold


def relabel_extxyz(frames):
    """Render only the selected DFT cases, using their exact plan IDs."""
    from ase.io.extxyz import write_extxyz

    stream = io.StringIO()
    for frame in frames:
        atoms = _geometry(frame["geometry"]).to_ase()
        atoms.info.update(aimd_frame_id=frame["frame_id"], label_status="unlabeled")
        # AIMD events retain the source frame ID without a model-generated candidate ref.
        if candidate := frame["source"].get("candidate_ref"):
            atoms.info["candidate_ref"] = candidate
        write_extxyz(stream, atoms, write_results=False)
    return stream.getvalue()
