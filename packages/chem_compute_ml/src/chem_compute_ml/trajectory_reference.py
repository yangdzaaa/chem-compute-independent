"""Verify same-frame reference inputs from the MLP label and dynamics contracts."""

from chem_compute_ml.dft_validation import compatible_energy_units
from chem_compute_ml.force_conventions import compatible_force_units, raw_prediction
from chem_compute_ml.mlp_fitting_data import (
    MlpGeometry,
    MlpLabeledFrame,
    canonical_labels,
    geometry_key,
    label_lineage,
)
from chem_compute_ml.mlp_fitting_data import digest as label_digest


def adapt_trajectory_reference(row, digest):
    if "dft" in row or row.get("endpoint"):
        raise ValueError("ambiguous_trajectory_reference")
    reference = row["trajectory_reference"]
    if not isinstance(reference, dict):
        raise ValueError("missing_trajectory_reference")
    bundle = {key: value for key, value in reference.items() if key != "expected_sha256"}
    if digest(bundle) != reference["expected_sha256"]:
        raise ValueError("trajectory_reference_digest_mismatch")
    candidate = bundle["candidate"]
    frame = MlpLabeledFrame.model_validate(bundle["label"])
    state = bundle["state"]
    if not isinstance(state, dict):
        raise ValueError("missing_trajectory_state")
    if state.get("force_basis", "raw") != "raw":
        raise ValueError("trajectory_raw_force_reference_required")
    geometry = MlpGeometry.model_validate(candidate["geometry"])
    signature = geometry_key(geometry.to_ase())
    if (
        row["candidate_id"] != candidate["candidate_id"]
        or row.get("parent_id", frame.parent_id) != frame.parent_id
        or candidate["parent_id"] != frame.parent_id
        or candidate["trajectory_id"] != frame.trajectory_id
        or candidate["label_status"] != "unlabeled"
        or candidate["geometry_sha256"] != signature
        or frame.frame_id != candidate["candidate_id"]
    ):
        raise ValueError("trajectory_candidate_or_label_identity_mismatch")
    fixed = candidate["fixed_indices"]
    count = len(candidate["geometry"]["species"])
    if any(type(index) is not int or not 0 <= index < count for index in fixed) or len(
        set(fixed)
    ) != len(fixed):
        raise ValueError("trajectory_prediction_constraint_mismatch")
    selected_mask = [[i not in fixed] * 3 for i in range(count)]
    ml = row.get("ml")
    if "score" in bundle:
        if ml is not None:
            raise ValueError("ambiguous_trajectory_prediction")
        score = bundle["score"]
        record = score["record"]
        if (
            score["model_sha256"] != candidate["model_sha256"]
            or record["status"] != "ok"
            or record["geometry_sha256"] != signature
        ):
            raise ValueError("trajectory_prediction_score_mismatch")
        if not record.get("ordered_geometry_sha256") or not record.get("model_sha256"):
            raise ValueError("trajectory_score_identity_unverified")
        if record["model_sha256"] != score["model_sha256"]:
            raise ValueError("trajectory_prediction_score_mismatch")
        if record["ordered_geometry_sha256"] != label_digest(geometry.model_dump(mode="json")):
            raise ValueError("trajectory_prediction_atom_order_mismatch")
        if not compatible_energy_units(score, record):
            raise ValueError("energy_unit_conflict")
        if (
            score.get("force_basis", "raw") != "raw"
            or not compatible_force_units(score)
            or not raw_prediction(record, count)
        ):
            raise ValueError("trajectory_raw_prediction_required")
        ml = dict(
            weight_ref=score["model_sha256"],
            weights_sha256=score["model_sha256"],
            geometry=candidate["geometry"],
            active_mask=selected_mask,
            force_basis="raw",
            energy_ev=record["energy_ev"],
            forces_ev_per_angstrom=record["forces_ev_per_angstrom"],
            applicability={
                "limitations": ["magnetic_state_uncontrolled", "periodic_charge_not_conditioned"]
            },
        )
    if not isinstance(ml, dict) or ml.get("weights_sha256") != candidate["model_sha256"]:
        raise ValueError("trajectory_prediction_weight_mismatch")
    if ml.get("geometry") != candidate["geometry"]:
        raise ValueError("trajectory_prediction_geometry_mismatch")
    if ml.get("active_mask") != selected_mask:
        raise ValueError("trajectory_prediction_constraint_mismatch")
    _, energy, forces, _ = canonical_labels(frame)
    source = frame.source
    electronic = source.electronic_state
    unknown = (None, "", "unknown", "uncontrolled")
    spin = state.get("magnetic_state")
    if electronic is not None and (
        (state.get("charge") not in unknown and state["charge"] != electronic.charge)
        or (state.get("multiplicity") not in unknown and state["multiplicity"] != electronic.multiplicity)
        or (spin not in unknown and electronic.magnetic_state != "unknown" and spin != electronic.magnetic_state)
        or (spin == "nonmagnetic" and electronic.multiplicity != 1)
    ):
        raise ValueError("trajectory_label_electronic_state_mismatch")
    return ml, dict(
        geometry=frame.geometry.model_dump(mode="json"),
        force_basis="raw",
        forces_ev_per_angstrom=forces.tolist(),
        energy_ev=float(energy),
        energy_unit="eV",
        energy_kind=source.energy_kind,
        energy_reference=source.energy_reference,
        settings_hash=digest(label_lineage(source)),
        active_mask=state["active_mask"],
        mask_basis=state.get("mask_basis"),
        charge=state.get("charge"),
        magnetic_state=state.get("magnetic_state"),
        converged=True,
        parent_id=frame.parent_id,
        reference_available_at=state.get("reference_available_at"),
        label_scope="test"
        if source.evidence_kind == "native" and frame.split == "test"
        else "observation",
        trajectory_ref=dict(
            source_energy_unit=frame.energy_unit,
            energy_unit="eV",
            energy_kind=source.energy_kind,
            energy_reference=source.energy_reference,
            source_sha256=source.source_sha256,
            source_frame_index=source.source_frame_index,
            evidence_kind=source.evidence_kind,
            split=frame.split,
            label_sha256=digest(bundle["label"]),
        ),
    )
