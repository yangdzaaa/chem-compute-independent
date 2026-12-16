"""Consume verified AIMD relabel exports and propose further DFT points."""

from __future__ import annotations

import hashlib
import io
import json
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat

from chem_compute_ml.mlp_fitting_data import (
    SHA256,
    MlpElectronicState,
    MlpError,
    MlpGeometry,
    MlpInput,
    MlpLabeledFrame,
    Name,
    Voigt,
    canonical_labels,
    digest,
    geometry_key,
    split_geometry_key,
)

AIMD_SCHEMA = "chem.compute.md.aimd-relabel.v1"
ENERGY_KINDS = {
    "potential_ev": "total_energy",
    "electronic_energy": "total_energy",
    "electronic_free_energy_ev": "free_energy",
}
EVIDENCE_KINDS = {"native_output": "native", "synthetic": "synthetic", "replay": "replay"}


def _aimd_digest(value):
    # AIMD v1 uses ensure_ascii=True, including for non-ASCII task references.
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


class AimdStressLabel(MlpInput):
    artifact_sha256: SHA256
    stress: Voigt
    stress_unit: Literal["eV/angstrom^3", "GPa", "kbar"]
    stress_sign: Literal["tensile_positive", "pressure_positive"]


class AimdFrameBinding(MlpInput):
    frame_id: SHA256
    parent_id: Name
    trajectory_id: Name
    split: Literal["train", "validation", "test"]
    electronic_state: MlpElectronicState
    label_frame_index: Annotated[int, Field(strict=True, ge=0, le=2**53 - 1)] = 0
    stress: AimdStressLabel | None = None


class RelabelBudget(MlpInput):
    max_candidates: Annotated[int, Field(strict=True, ge=1, le=128)]
    budget: Annotated[FiniteFloat, Field(gt=0, le=1e12)]
    cost_per_label: Annotated[FiniteFloat, Field(gt=0, le=1e12)]
    cost_unit: Name
    minimum_spacing_fs: Annotated[FiniteFloat, Field(ge=0)] = 0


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
    atoms, labeled_atoms = source.to_ase(), labeled.to_ase()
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
    forces = np.asarray(label["forces_ev_per_angstrom"], dtype=float)
    if forces.shape != (n, 3) or not np.array_equal(forces[order], np.asarray(mapped)):
        raise MlpError("aimd_label_mapped_forces_mismatch")
    return source, forces[order].tolist()


def import_aimd_labels(
    report, bindings, *, energy_reference, expected_manifest=None, previous=None
):
    """Recheck accepted geometry and mapping. Source hashes are declarations from upstream."""
    if report.get("schema_version") != AIMD_SCHEMA or report.get("status") not in {"ok", "partial"}:
        raise MlpError("aimd_relabel_report_required")
    if report.get("force_units") != "eV/angstrom" or report.get("energy_units") != "eV":
        raise MlpError("aimd_label_units_mismatch")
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
    groups = {}
    frames = []
    for row in accepted:
        frame_id, frame, label = row["frame_id"], row["frame"], row["label"]
        binding = by_id[frame_id]
        source = frame["source"]
        if (
            frame_id != frame["frame_id"]
            or frame_id != label["frame_id"]
            or frame.get("atom_index_base") != 0
            or _aimd_digest(frame["geometry"]) != frame["geometry_sha256"]
            or _aimd_digest({"geometry": frame["geometry"], "source": source}) != frame_id
        ):
            raise MlpError("aimd_frame_identity_mismatch", frame_id)
        if (
            label["scf_status"] != "converged"
            or label["method_ref"] != report["method_ref"]
            or label["energy_kind"] != report["energy_kind"]
        ):
            raise MlpError("aimd_label_method_or_scf_mismatch", frame_id)
        group = (binding.parent_id, binding.trajectory_id, binding.split)
        if groups.setdefault(source["task_ref"], group) != group:
            raise MlpError("aimd_source_trajectory_group_mismatch", source["task_ref"])
        if planned is not None:
            proposal = planned[frame_id]
            if (
                proposal != frame
                or binding.split != "train"
                or binding.parent_id != proposal["parent_id"]
                or binding.trajectory_id != proposal["trajectory_id"]
                or binding.electronic_state.model_dump(mode="json") != proposal["electronic_state"]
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
        stress_options = {}
        if binding.stress is not None:
            if binding.stress.artifact_sha256 != artifact_sha:
                raise MlpError("aimd_stress_source_digest_mismatch", frame_id)
            stress_options = binding.stress.model_dump(exclude={"artifact_sha256"})
        resolved = MlpLabeledFrame(
            frame_id=frame_id,
            parent_id=binding.parent_id,
            trajectory_id=binding.trajectory_id,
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
                "electronic_converged": True,
                "electronic_state": binding.electronic_state,
                "origin_trajectory_ref": source["task_ref"],
            },
            energy=label["energy_ev"],
            energy_unit="eV",
            forces=forces,
            force_unit="eV/angstrom",
            force_basis="raw",
            **stress_options,
        )
        canonical_labels(resolved)
        frames.append(resolved.model_dump(mode="json"))
    rejected = report["rejected"]
    missing = set(report["missing_frame_ids"])
    rejected_ids = {row["frame_id"] for row in rejected}
    if (
        len(rejected_ids) != len(rejected)
        or set(ids) & (missing | rejected_ids)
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
    frames.sort(key=lambda row: row["frame_id"])
    return {
        "status": "empty" if not frames else "partial" if missing or rejected else "ok",
        "frames": frames,
        "rejected": rejected,
        "missing_frame_ids": sorted(missing),
        "feedback_manifest_sha256": plan_sha,
    }


def plan_relabel_candidates(
    segments, budget, prior_manifests=(), known_frames=(), protected_models=()
):
    """Use chronological spacing and the exact simulation geometry for AIMD label binding."""
    candidates = {}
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
    cost = Decimal(str(budget.cost_per_label))
    limit = min(budget.max_candidates, int(Decimal(str(budget.budget)) // cost))
    frames, seen, previous = [], set(), {}
    protected_groups = {group for model in protected_models for group in model.held_out_groups}
    protected_geometries = {
        key for model in protected_models for key in model.held_out_geometry_sha256
    }
    for row in known_frames:
        frame = MlpLabeledFrame.model_validate(row)
        state = frame.source.electronic_state
        if state is not None:
            seen.add(
                (split_geometry_key(frame.geometry.to_ase()), digest(state.model_dump(mode="json")))
            )
    previous_times = {}
    for manifest in prior_manifests:
        for frame in manifest["frames"]:
            seen.add(
                (
                    split_geometry_key(_geometry(frame["geometry"]).to_ase()),
                    digest(frame["electronic_state"]),
                )
            )
            previous_times.setdefault(frame["source"]["task_ref"], []).append(frame["time_fs"])
    excluded_previous = 0
    excluded_holdout = 0
    for (run, _), (segment, candidate) in sorted(
        candidates.items(), key=lambda item: (item[0][1], item[0][0])
    ):
        if len(frames) == limit:
            break
        state = segment["electronic_state"]
        if state is None:
            raise MlpError("mlp_feedback_requires_electronic_state")
        geometry = dict(candidate["geometry"])
        geometry["symbols"] = geometry.pop("species")
        atoms = _geometry(geometry).to_ase()
        if geometry_key(atoms) != candidate["geometry_sha256"]:
            raise MlpError("mlp_candidate_geometry_digest_mismatch")
        split_key = split_geometry_key(atoms)
        if (
            split_key in protected_geometries
            or candidate["geometry_sha256"] in protected_geometries
            or ("parent", candidate["parent_id"]) in protected_groups
            or ("trajectory", candidate["trajectory_id"]) in protected_groups
            or ("origin_trajectory", run) in protected_groups
        ):
            excluded_holdout += 1
            continue
        dedup_key = (split_key, digest(state))
        if dedup_key in seen or any(
            abs(candidate["time_fs"] - time) < budget.minimum_spacing_fs
            for time in previous_times.get(run, ())
        ):
            excluded_previous += 1
            continue
        if candidate["time_fs"] - previous.get(run, -float("inf")) < budget.minimum_spacing_fs:
            continue
        source = {
            "task_ref": run,
            "source_kind": "mlp_dynamics",
            "model_sha256": segment["model_sha256"],
            "candidate_ref": candidate["candidate_ref"],
            "step": candidate["step"],
        }
        frame_id = _aimd_digest({"geometry": geometry, "source": source})
        frames.append(
            {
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
        )
        seen.add(dedup_key)
        previous[run] = candidate["time_fs"]
    return {
        "status": "ok" if frames else "empty",
        "schema_version": AIMD_SCHEMA,
        "frames": frames,
        "file_sha256": {},
        "selection_basis": "geometry_deduplication_and_chronological_spacing",
        "pool_count": len(candidates),
        "excluded_duplicate_or_previously_planned": excluded_previous,
        "excluded_protected_holdout": excluded_holdout,
        "planned_cost": float(cost * len(frames)),
        "cost_unit": budget.cost_unit,
        "budget": budget.budget,
    }


def relabel_extxyz(frames):
    """Render only the selected DFT cases, using their exact plan IDs."""
    from ase.io.extxyz import write_extxyz

    stream = io.StringIO()
    for frame in frames:
        atoms = _geometry(frame["geometry"]).to_ase()
        atoms.info.update(
            aimd_frame_id=frame["frame_id"],
            candidate_ref=frame["source"]["candidate_ref"],
            label_status="unlabeled",
        )
        write_extxyz(stream, atoms, write_results=False)
    return stream.getvalue()
