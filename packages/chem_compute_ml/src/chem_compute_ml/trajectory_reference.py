"""Verify same-frame reference inputs from the MLP label and dynamics contracts."""

from chem_compute_ml.mlp_fitting_data import (
    MlpGeometry,
    MlpLabeledFrame,
    canonical_labels,
    geometry_key,
)


def adapt_trajectory_reference(row, digest):
    if "dft" in row or row.get("endpoint"):
        raise ValueError("ambiguous_trajectory_reference")
    reference = row["trajectory_reference"]
    bundle = {key: value for key, value in reference.items() if key != "expected_sha256"}
    if digest(bundle) != reference["expected_sha256"]:
        raise ValueError("trajectory_reference_digest_mismatch")
    candidate = bundle["candidate"]
    frame = MlpLabeledFrame.model_validate(bundle["label"])
    state = bundle["state"]
    geometry = MlpGeometry.model_validate(candidate["geometry"]).to_ase()
    signature = geometry_key(geometry)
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
            or record["geometry_sha256"] != signature
            or record["status"] != "ok"
        ):
            raise ValueError("trajectory_prediction_score_mismatch")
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
    if not ml or ml.get("weights_sha256") != candidate["model_sha256"]:
        raise ValueError("trajectory_prediction_weight_mismatch")
    if ml.get("geometry") != candidate["geometry"]:
        raise ValueError("trajectory_prediction_geometry_mismatch")
    if ml.get("active_mask") != selected_mask:
        raise ValueError("trajectory_prediction_constraint_mismatch")
    _, energy, forces, _ = canonical_labels(frame)
    source = frame.source
    return ml, dict(
        geometry=frame.geometry.model_dump(mode="json"),
        force_basis="raw",
        forces_ev_per_angstrom=forces.tolist(),
        energy_ev=float(energy),
        settings_hash=digest([source.method_ref, source.energy_reference, source.energy_kind]),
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
            source_sha256=source.source_sha256,
            source_frame_index=source.source_frame_index,
            evidence_kind=source.evidence_kind,
            split=frame.split,
            label_sha256=digest(bundle["label"]),
        ),
    )
