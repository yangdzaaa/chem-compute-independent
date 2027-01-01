"""Map Cartesian MLIP vectors to DFT order before comparing finite candidate pools."""

import hashlib
import json
from collections import defaultdict
from math import isfinite

import numpy as np

from chem_compute_ml.candidate_eligibility import is_identifier
from chem_compute_ml.dft_validation import (
    STATE_FIELDS,
    check_panel_constraints,
    compare_frame,
    compatible_energy_units,
    descriptive_comparison,
    electronic_checks,
    frame_state_issue,
    prediction_element_issue,
    prediction_energy_issue,
    reference_energy_convention,
    same_normal,
    screening,
    withhold_endpoint_scores,
)
from chem_compute_ml.force_conventions import raw_prediction
from chem_compute_ml.grouped_regression import missing_group_label


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _initial_source(row, ml):
    """Bind a local screening observation to its candidate and ordered raw vectors."""
    def pin(value):
        data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(data.encode()).hexdigest()

    source = ml["screening_source"]
    if (
        row.get("endpoint")
        or source["candidate_id"] != row["candidate_id"]
        or ml.get("force_basis") != "raw"
        or source["forces_sha256"] != pin(ml["forces_ev_per_angstrom"])
        or ml["screening_sha256"] != pin({k: v for k, v in ml.items() if k != "screening_sha256"})
    ):
        raise ValueError("initial_screening_prediction_mismatch")
    return dict(source, screening_sha256=ml["screening_sha256"], weights_sha256=ml["weights_sha256"])


def _scan_receipts(item, start, geo, mask, atoms, conflicts):
    from chem_compute_ml.adsorption_scan import scan_positions

    partial = any(len(set(flags)) > 1 for flags in mask)
    names, fingerprints = set(), set()
    for receipt in item["scored_scans"]:
        if receipt.get("status") != "ok":
            yield dict(status="pending" if receipt.get("status") == "partial" else "failed",
                       reason="scan_receipt_incomplete")
            continue
        scan = receipt["height_scan"]
        if not compatible_energy_units(receipt, scan):
            raise ValueError("energy_unit_conflict")
        weight = scan["weight_ref"]
        fingerprint = scan["weights_sha256"]
        if (
            scan.get("status") != "evaluated"
            or scan["origin_sha256"] != start
            or scan["recipe_sha256"] != digest([item["adsorption"], item["height_scan"]])
            or not isinstance(weight, str) or not weight
            or not isinstance(fingerprint, str) or len(fingerprint) != 64
            or any(c not in "0123456789abcdef" for c in fingerprint)
            or weight in names
            or fingerprint in fingerprints
        ):
            raise ValueError("scored_scan_source_mismatch")
        names.add(weight)
        fingerprints.add(fingerprint)
        records = {row["candidate_id"]: row for row in receipt["records"]}
        points = scan["points"] + scan["perturbations"]
        if not all(compatible_energy_units(point) for point in points):
            raise ValueError("energy_unit_conflict")
        reference_energy_convention(records.values(), source="ml")
        if (
            len(records) != len(receipt["records"])
            or len(points) != len(records)
            or {point["candidate_id"] for point in points} != records.keys()
        ):
            raise ValueError("scored_scan_candidate_set_mismatch")
        offsets = [point["offset_A"] for point in scan["points"]]
        specification = item["height_scan"]
        requested = specification["offsets_A"]
        perturbations = [
            {key: point[key] for key in ("z_A", "lateral_A", "angle_deg", "rotation_vector_deg") if key in point}
            for point in scan["perturbations"]
        ]
        initial_perturbations = specification.get("perturbations", [])
        if (
            not set(requested) <= set(offsets)
            or min(offsets) != min(requested)
            or max(offsets) != max(requested)
            or perturbations[:len(initial_perturbations)] != initial_perturbations
            or (
                not specification.get("adaptive")
                and (offsets != requested or perturbations != initial_perturbations)
            )
        ):
            raise ValueError("scored_scan_grid_mismatch")
        expected_positions = scan_positions(
            atoms, item["adsorption"],
            {**specification, "offsets_A": offsets, "perturbations": perturbations, "surface_steps": 0},
        )
        extrema = {scan["points"][row["index"]]["candidate_id"]: row for row in scan["local_minima"]}
        for point, expected in zip(points, expected_positions, strict=True):
            key = point["candidate_id"]
            row = records[key]
            geometry = row["geometry"]
            energy = row["energy_ev"]
            if (
                row["weight_ref"] != weight or row["weights_sha256"] != fingerprint
                or digest(geometry) != row["geometry_sha256"]
                or row["active_mask"] != mask
                or (partial and row.get("mask_basis") != "direct")
                or any(geometry[k] != geo[k] for k in ("species", "cell_angstrom", "pbc"))
                or not np.allclose(geometry["positions_angstrom"], expected, rtol=0, atol=1e-8)
                or type(energy) not in (int, float) or not isfinite(energy)
                or ("energy_eV" in point and point["energy_eV"] != energy)
            ):
                raise ValueError("scored_scan_frame_binding_mismatch")
            minimum = extrema.get(key)
            retain = key in scan["retain_alternatives"] or bool(
                minimum and minimum.get("candidate_for_review")
            )
            if conflicts(geometry["positions_angstrom"]):
                yield dict(status="incompatible", reason="constraint_conflict",
                           candidate_id=key, weight_ref=weight)
                continue
            frame = dict(geometry=geometry, active_mask=mask)
            yield dict(
                **frame, structure_sha256=digest(frame), status="proposal", candidate_id=key,
                weight_ref=weight, weights_sha256=fingerprint,
                screening=dict(
                    energy_ev=energy, point=point, minimum=minimum,
                    **{k: row[k] for k in ("energy_kind", "energy_reference") if k in row},
                    retain_for_review=retain, geometry_sha256=row["geometry_sha256"],
                    **({"origin_force_sha256": digest(row["forces_ev_per_angstrom"])}
                       if np.array_equal(geometry["positions_angstrom"], geo["positions_angstrom"])
                       and row.get("force_basis") == "raw"
                       and raw_prediction(row, len(atoms)) else {}),
                    evidence_scope="model_observation",
                ),
            )


def plan_branches(plan):
    """Retain every proposed structure. Do not fabricate task outcomes."""
    from ase import Atoms

    from chem_compute_ml.adsorption_scan import (
        FIXED_COORDINATE_TOLERANCE,
        frozen_fractional_shift,
        scan_positions,
    )

    origins = []
    structures = []
    shared_endpoints = []
    ids = set()
    partitions = {}
    held = plan["holdout_metals"]
    if not plan["origins"] or not isinstance(held, list):
        raise ValueError("invalid_origins_or_holdouts")
    for item in plan["origins"]:
        origin = {
            k: item[k]
            for k in (
                "pair_id",
                "parent_id",
                "metal",
                "facet",
                "adsorbate",
                "dft_settings_hash",
                "acceptance_rule",
                "environment",
            )
        }
        pid = origin["pair_id"]
        if "rotation_group" in item:
            rotation = item["rotation_group"]
            if not isinstance(rotation, str) or missing_group_label(rotation):
                raise ValueError("invalid_rotation_group")
            origin["rotation_group"] = rotation
        if "source_sha256" in item:
            import re

            if not re.fullmatch("[0-9a-f]{64}", item["source_sha256"]):
                raise ValueError("invalid_origin_source")
            origin["source_sha256"] = item["source_sha256"]
        if pid in ids or not all(origin.values()) or missing_group_label(origin["parent_id"]):
            raise ValueError("invalid_or_duplicate_origin")
        ids.add(pid)
        initial = item["initial"]
        geo = initial["geometry"]
        mask = initial["active_mask"]
        start = digest(dict(geometry=geo, active_mask=mask))
        if item.get("initial_hash", start) != start:
            raise ValueError("origin_hash_mismatch")
        isolation = [("geometry", digest(geo)), ("parent", origin["parent_id"])]
        if "rotation_group" in origin:
            isolation.append(("rotation_group", origin["rotation_group"]))
        for field, key in isolation:
            test = origin["metal"] in held
            if partitions.setdefault((field, key), test) != test:
                raise ValueError("parent_or_geometry_leakage")
        origins.append(dict(origin, initial_hash=start))
        atoms = Atoms(
            geo["species"],
            positions=geo["positions_angstrom"],
            cell=geo["cell_angstrom"],
            pbc=geo["pbc"],
        )
        if not len(atoms) or np.shape(mask) != (len(atoms), 3) or not np.isin(mask, [0, 1]).all():
            raise ValueError("invalid_initial_mask")
        frozen = ~np.asarray(mask, dtype=bool)
        partial = (frozen.any(axis=1) & ~frozen.all(axis=1)).any()
        if partial and initial.get("mask_basis") != "direct":
            raise ValueError("partial_mask_requires_direct_basis")

        def conflicts(positions, atoms=atoms, mask=mask):
            return frozen_fractional_shift(atoms, positions, mask) > FIXED_COORDINATE_TOLERANCE

        base = dict(pair_id=pid, initial_hash=start)
        if partial:
            base["mask_basis"] = "direct"
        structures.append(
            dict(
                base,
                arm="A",
                status="original",
                geometry=geo,
                active_mask=mask,
                structure_sha256=start,
            )
        )
        evidence = []
        structure_begin = len(structures)
        try:
            if "scored_scans" in item:
                evidence = list(_scan_receipts(item, start, geo, mask, atoms, conflicts))
                structures.extend(dict(base, arm="B", index=i, **row) for i, row in enumerate(evidence))
                positions = []
            else:
                positions = scan_positions(atoms, item["adsorption"], item["height_scan"])
            for i, pos in enumerate(positions):
                frame = dict(geometry=dict(geo, positions_angstrom=pos), active_mask=mask)
                if conflicts(pos):
                    structures.append(
                        dict(
                            base,
                            arm="B",
                            index=i,
                            status="incompatible",
                            reason="constraint_conflict",
                        )
                    )
                    continue
                structures.append(
                    dict(
                        base,
                        arm="B",
                        index=i,
                        status="proposal",
                        **frame,
                        structure_sha256=digest(frame),
                    )
                )
        except (KeyError, ValueError, IndexError, TypeError) as exc:
            structures.append(dict(base, arm="B", status="failed", reason=str(exc)))
        if not item.get("relaxed"):
            structures.append(dict(base, arm="C", status="pending"))
        pose_limits = item.get("endpoint_pose_limits", {})
        if not isinstance(pose_limits, dict) or any(
            field not in ("site_migration_A", "orientation_change_deg")
            or type(limit) not in (int, float) or not isfinite(limit) or limit < 0
            for field, limit in pose_limits.items()
        ):
            raise ValueError("invalid_endpoint_pose_limits")
        for i, r in enumerate(item.get("relaxed", [])):
            out = dict(base, arm="C", index=i, weight_ref=r.get("weight_ref"))
            structures.append(out)
            if r.get("status", "ok") != "ok":
                out.update(status="failed", reason=r.get("reason") or r["status"])
                continue
            if r.get("initial_hash") != start:
                out.update(status="unmatched", observed_hash=r.get("initial_hash"))
                continue
            end = r.get("geometry", {})
            if (
                any(end.get(k) != geo[k] for k in ("species", "cell_angstrom", "pbc"))
                or r.get("active_mask") != mask
                or (partial and r.get("mask_basis") != "direct")
                or np.shape(end.get("positions_angstrom")) != (len(atoms), 3)
            ):
                out.update(status="incompatible")
                continue
            if conflicts(end["positions_angstrom"]):
                out.update(status="incompatible", reason="constraint_conflict")
                continue
            frame = dict(geometry=end, active_mask=mask)
            health = r.get("trajectory") or {}
            summary = r.get("adsorption_summary") or {}
            trajectory_summary = summary.get("trajectory", {})
            # Swapping two endpoints of the same parent preserves its initial hash,
            # species and constraints. Never transfer the other frame's site verdict.
            pins = [record["endpoint_pair_sha256"] for record in (health, trajectory_summary)
                    if "endpoint_pair_sha256" in record]
            pair_hash = None
            if pins:
                from chem_compute_ml.adsorption import endpoint_geometry_digest

                endpoint = atoms.copy()
                endpoint.positions[:] = end["positions_angstrom"]
                pair_hash = endpoint_geometry_digest(atoms, endpoint)
            if ("geometry_sha256" in r and r["geometry_sha256"] != digest(end)) or (
                pins and any(pin != pair_hash for pin in pins)
            ):
                out.update(frame, structure_sha256=digest(frame), status="unmatched",
                           reason="relaxed_endpoint_geometry_mismatch")
                continue
            identity = health.get("identity", trajectory_summary.get("identity", "unknown"))
            endpoint_path = {
                field: health.get(field, trajectory_summary.get(field))
                for field in ("endpoint_contact_state", "endpoint_graph_matches_initial",
                              "endpoint_has_more_fragments", "contact_history_complete")
                if field in health or field in trajectory_summary
            }
            if endpoint_path.get("endpoint_has_more_fragments") is True:
                identity = "dissociated"
            elif r.get("dissociated"):
                identity = (
                    "recombined" if endpoint_path.get("endpoint_graph_matches_initial") is True
                    else "dissociated" if endpoint_path.get("endpoint_has_more_fragments") is None
                    else identity
                )
            label_retained = health.get(
                "retain_original_label", trajectory_summary.get("retain_original_label")
            )
            initial_metrics = health.get("initial", summary.get("initial", {}))
            final_metrics = health.get("final", summary.get("final", {}))
            initial_denticity = initial_metrics.get("denticity")
            final_denticity = final_metrics.get("denticity")
            review = health.get("review", trajectory_summary.get("review")) or {}
            # Direct trajectory() users have events, not the compact review.
            changes = set(review.get("changes") or []) | set(trajectory_summary.get("changes") or [])
            for event in health.get("events") or []:
                changes.update(event.get("changes") or [])
            # A legacy receipt may have ASE's vacuous success on a frozen frame.
            active_dof = int(np.count_nonzero(mask))
            convergence = r.get("optimizer_converged") if active_dof else None
            forces = health.get("active_force_endpoints_eV_A", trajectory_summary.get("active_force_endpoints_eV_A"))
            progress = {}
            if forces or "optimizer_converged" in r or "optimizer_steps" in r:
                initial_force, final_force = ((forces or {}).get(k) for k in ("initial", "final"))
                for value in (initial_force, final_force):
                    if value is not None and (type(value) not in (int, float) or not isfinite(value) or value < 0):
                        raise ValueError("invalid_active_force_maximum")
                progress["optimizer"] = dict(
                    active_dof=active_dof,
                    steps=r.get("optimizer_steps"), converged=convergence if type(convergence) is bool else None,
                    initial_active_max_eV_A=initial_force, final_active_max_eV_A=final_force,
                    force_decreased=final_force < initial_force
                    if None not in (initial_force, final_force) else None,
                    scope="Reported optimizer progress only; not identity preservation, stability or DFT accuracy.",
                )
            contact_loss = "contact_loss_check_desorption" in changes
            denticity_changed = (
                initial_denticity is not None and final_denticity is not None
                and initial_denticity != final_denticity
            )
            first = _shared_initial_observation(r, evidence, start)
            pose_changes = {}
            for field, limit in pose_limits.items():
                measured = health.get(field, trajectory_summary.get(field))
                known = type(measured) in (int, float) and isfinite(measured) and measured >= 0
                pose_changes[field] = dict(
                    observed=measured if known else None, limit=limit,
                    exceeds_limit=measured > limit if known else None,
                )
            out.update(
                frame,
                status="proposal",
                structure_sha256=digest(frame),
                weights_sha256=r.get("weights_sha256"),
                identity=identity,
                endpoint_evidence=dict(
                    **endpoint_path,
                    **({"endpoint_pair_sha256": pair_hash} if pins else {}),
                    **progress,
                    events=health.get("events"),
                    review=review,
                    original_label_retained=label_retained,
                    retain_as_alternative=bool(
                        not active_dof or r.get("dissociated") or label_retained is not True or contact_loss
                        or (("optimizer_converged" in r or "optimizer_steps" in r) and convergence is not True)
                        or endpoint_path.get("contact_history_complete") is False
                        or denticity_changed or "anchor_switch" in changes or "site_migration" in changes
                        or first["status"] == "conflict"
                        or any(check["exceeds_limit"] is not False for check in pose_changes.values())
                    ),
                    **({"pose_changes": pose_changes} if pose_changes else {}),
                    initial_comparison=first,
                    contact_loss_observed=contact_loss if changes or health.get("events") is not None else None,
                    denticity_initial=initial_denticity,
                    denticity_final=final_denticity,
                    weights_sha256=r.get("weights_sha256"),
                ),
            )
        endpoints = [row for row in structures[structure_begin:]
                     if row["arm"] == "C" and row["status"] == "proposal"]
        signatures = {
            (row["identity"], row["endpoint_evidence"]["original_label_retained"],
             tuple(sorted(row["endpoint_evidence"]["review"].get("changes") or [])))
            for row in endpoints
        }
        if len(signatures) > 1:
            for row in endpoints:
                row["endpoint_evidence"].update(
                    trajectory_branch_disagreement=True, retain_as_alternative=True,
                )
        by_structure = defaultdict(list)
        for row in endpoints:
            by_structure[row["structure_sha256"]].append(row)
        for structure, branches in by_structure.items():
            if len(branches) > 1:
                shared_endpoints.append(dict(
                    pair_id=pid, structure_sha256=structure,
                    branch_indices=[row["index"] for row in branches],
                    identities=[row["identity"] for row in branches],
                ))
    paired = dict(origins=origins, holdout_metals=held, runs=[])
    from collections import Counter

    attempts = []
    history = defaultdict(list)
    lookup = {o["pair_id"]: o for o in origins}
    systems = {}
    failed_states = {"FAILED", "CANCELLED", "CANCELED", "TIMEOUT", "OUT_OF_MEMORY"}
    for event in plan.get("attempts", []):
        pid, arm = event["pair_id"], event["arm"]
        if (
            pid not in lookup
            or arm not in ("A", "B", "C")
            or type(event["attempt"]) is not int
            or event["attempt"] < 1
        ):
            raise ValueError("invalid_pair_attempt")
        origin = lookup[pid]
        if event.get("initial_hash") != origin["initial_hash"] or any(
            event.get(k, v) != v for k, v in origin.items()
        ):
            raise ValueError("attempt_origin_mismatch")
        system = event["system_id"]
        if not system or systems.setdefault(system, (pid, arm)) != (pid, arm):
            raise ValueError("conflicting_attempt_system")
        state = event["state"].upper()
        if event.get("preview") or any(
            event.get(k) is not None and type(event[k]) is not bool
            for k in ("accepted", "identity_retained", "intact_target")
        ):
            raise ValueError("invalid_attempt_observation")
        if "endpoint_identity" in event and (
            state != "COMPLETED" or not isinstance(event["endpoint_identity"], str)
            or not event["endpoint_identity"].strip()
        ):
            raise ValueError("invalid_attempt_endpoint_identity")
        if (
            event.get("accepted") is not None
            and state != "COMPLETED"
            and state not in failed_states
        ) or (
            event.get("accepted") is True
            and (
                state in failed_states
                or (event.get("identity_retained") is False and event.get("intact_target"))
            )
        ):
            raise ValueError("contradictory_attempt_acceptance")
        history[pid, arm].append(dict(origin, **event))
    pending = []
    observed_outcomes = []
    costs = {arm: dict(observed_core_hours=0.0, known_attempts=0, missing_attempts=0) for arm in "ABC"}
    cost_strata = defaultdict(
        lambda: dict(observed_core_hours=0.0, known_attempts=0, missing_attempts=0,
                     retries=0, final_states=Counter())
    )
    for pid in lookup:
        for arm in "ABC":
            events = sorted(history[pid, arm], key=lambda e: e["attempt"])
            for i, event in enumerate(events, 1):
                if event["attempt"] != i or any(
                    event.get(k) != events[0].get(k) for k in ("system_id", "hardware")
                ):
                    raise ValueError("unmatched_or_incomplete_attempt_history")
                if (
                    i < len(events)
                    and event["state"].upper() not in failed_states
                    and event.get("accepted") is not False
                ):
                    raise ValueError("retry_requires_resolved_failure")
                attempts.append(event)
                cost = event.get("dft_core_hours")
                hardware = event.get("hardware")
                if hardware is not None and (not isinstance(hardware, str) or not hardware.strip()):
                    raise ValueError("invalid_pair_attempt_hardware")
                stratum = cost_strata[lookup[pid]["metal"], arm, hardware]
                stratum["retries"] += i > 1
                if i == len(events):
                    stratum["final_states"][event["state"].upper()] += 1
                if cost is None:
                    costs[arm]["missing_attempts"] += 1
                    stratum["missing_attempts"] += 1
                elif type(cost) in (int, float) and isfinite(cost) and cost >= 0:
                    costs[arm]["known_attempts"] += 1
                    costs[arm]["observed_core_hours"] += cost
                    stratum["known_attempts"] += 1
                    stratum["observed_core_hours"] += cost
                else:
                    raise ValueError("invalid_pair_attempt_cost")
            if not events:
                pending.append(dict(pair_id=pid, arm=arm, reason="missing_attempt"))
                continue
            latest = events[-1]
            state = latest["state"].upper()
            active = state in {"RUNNING", "PENDING", "SUBMITTED", "QUEUED", "CONFIGURING"}
            if state not in failed_states and type(latest.get("accepted")) is not bool:
                reason = "in_progress" if active else "missing_label"
                pending.append(dict(pair_id=pid, arm=arm, reason=reason))
            observed_outcomes.append(dict(
                pair_id=pid, arm=arm, metal=lookup[pid]["metal"], state=state,
                final_attempt=latest["attempt"], right_censored=active,
                endpoint_identity=latest.get("endpoint_identity"),
                identity_retained=latest.get("identity_retained"), accepted=latest.get("accepted"),
                cost_complete=(state == "COMPLETED" or state in failed_states)
                and all(e.get("dft_core_hours") is not None for e in events),
            ))

    return dict(
        paired=paired,
        paired_sha256=digest(paired),
        structures=structures,
        structures_sha256=digest(structures),
        from_tasks=bool(attempts),
        tasks=attempts,
        tasks_sha256=digest(attempts),
        pending=pending,
        observed_costs={
            arm: dict(values, unresolved_pairs=sum(row["arm"] == arm for row in pending))
            for arm, values in costs.items()
        },
        observed_cost_strata=[
            dict(metal=metal, arm=arm, hardware=hardware, **values)
            for (metal, arm, hardware), values in sorted(cost_strata.items(), key=lambda pair: repr(pair[0]))
        ],
        observed_outcomes=observed_outcomes,
        closed=False,
        status_counts={
            arm: dict(Counter(r["status"] for r in structures if r["arm"] == arm)) for arm in "ABC"
        },
        endpoint_counts=dict(Counter(r["identity"] for r in structures if "identity" in r)),
        shared_endpoints=shared_endpoints,
        generalization_verified=False,
    )


def _shared_initial_observation(relaxed, scan_proposals, start):
    observation = relaxed.get("initial_observation")
    if not observation:
        return {"status": "unknown", "reason": "missing_relaxation_first_frame"}
    if observation.get("initial_hash") != start:
        return {"status": "conflict", "reason": "relaxation_first_frame_changed"}
    matches = [
        branch for branch in scan_proposals
        if branch.get("weights_sha256") == relaxed.get("weights_sha256")
        and branch.get("weight_ref") == relaxed.get("weight_ref")
        and branch["screening"].get("origin_force_sha256")
    ]
    if len(matches) != 1:
        return {"status": "unknown", "reason": "missing_or_ambiguous_scan_first_frame"}
    branch = matches[0]
    screening = branch["screening"]
    energy = observation.get("energy_ev")
    forces = observation.get("forces_ev_per_angstrom")
    if energy is None or forces is None:
        return {"status": "unknown", "reason": "missing_relaxation_first_frame_values"}
    try:
        reference_energy_convention([observation, screening], source="ml")
    except ValueError as exc:
        return {"status": "conflict", "reason": str(exc)}
    if not raw_prediction(observation) or type(energy) not in (float, int) or not isfinite(energy):
        return {"status": "conflict", "reason": "invalid_relaxation_first_frame_values"}
    delta = energy - screening["energy_ev"]
    if not isfinite(delta):
        return {"status": "conflict", "reason": "nonfinite_relative_energy"}
    same_force = digest(forces) == screening["origin_force_sha256"]
    return dict(
        status="matched" if same_force and abs(delta) <= 1e-8 else "conflict",
        scan_candidate_id=branch["candidate_id"], delta_energy_ev=delta,
        identical_raw_force_vectors=same_force,
    )


def align(rows, *, allow_pending_references=False):
    reports = []
    grouped = defaultdict(list)
    references = defaultdict(dict)
    failed = set()
    seen = set()
    fingerprints = {}
    conventions: dict[tuple[str, str], tuple[str | None, str | None]] = {}
    aliases = {}
    normalized = list(rows)
    for index, row in enumerate(rows):
        name = row.get("comparison_group")
        key = row.get("candidate_id")
        model = row["ml"].get("weight_ref") if isinstance(row.get("ml"), dict) else None
        report = dict(comparison_group=name, candidate_id=key, weight_ref=model)
        reports.append(report)
        try:
            if not is_identifier(name) or not is_identifier(key):
                raise ValueError("missing_comparison_identity")
            if "dataset_reference" in row:
                from chem_compute_ml.trajectory_reference import adapt_dataset_reference

                ml = row["ml"]
                dft, report["dataset_ref"] = adapt_dataset_reference(row, digest)
                row = {**row, "dft": dft}
                normalized[index] = row
            elif "trajectory_reference" in row:
                from chem_compute_ml.trajectory_reference import adapt_trajectory_reference

                ml, dft = adapt_trajectory_reference(row, digest)
                row = {**row, "ml": ml, "dft": dft}
                normalized[index] = row
                report["trajectory_ref"] = {
                    **dft["trajectory_ref"],
                    "bundle_sha256": row["trajectory_reference"]["expected_sha256"],
                }
            else:
                ml, dft = row["ml"], row.get("dft")
            if not isinstance(ml, dict):
                raise ValueError("missing_ml_prediction")
            if "screening_source" in ml or "screening_sha256" in ml:
                report["screening_source"] = _initial_source(row, ml)
            if issue := prediction_element_issue(ml):
                raise ValueError(issue)
            model = report["weight_ref"] = ml.get("weight_ref")
            if not is_identifier(model):
                raise ValueError("missing_comparison_identity")
            sha = ml.get("weights_sha256")
            if sha is not None:
                if (
                    not isinstance(sha, str)
                    or len(sha) != 64
                    or any(c not in "0123456789abcdef" for c in sha)
                ):
                    raise ValueError("invalid_weights_sha256")
                if aliases.setdefault((name, sha), model) != model:
                    raise ValueError("duplicate_weight_alias")
            identity = (sha, ml.get("head"), ml.get("model_modal"), ml.get("config_sha256"))
            if fingerprints.setdefault((name, model), identity) != identity:
                raise ValueError("weight_fingerprint_drift")
            # Keep the same weight and state receipts for pending and completed
            # references. The ordered panel checks both again before DFT ranking.
            scope = {k: ml[k] for k in (
                "applicability", "state_capabilities", "weights_sha256", "head", "model_modal", "config_sha256",
            ) if k in ml}
            if dft is None and row.get("reference_pending") is True:
                if not allow_pending_references or row.get("endpoint"):
                    raise ValueError("pending_reference_requires_paired_plan")
                if not compatible_energy_units(row):
                    raise ValueError("energy_unit_conflict")
                if issue := prediction_energy_issue(conventions, name, model, ml):
                    raise ValueError(issue)
                if (name, key, model) in seen:
                    raise ValueError("duplicate_mapped_frame")
                if (
                    ml.get("status", "ok") not in ("ok", "executed")
                    or type(ml.get("energy_ev")) not in (int, float)
                    or not isfinite(ml["energy_ev"])
                    or not ml.get("geometry", {}).get("species")
                ):
                    raise ValueError("invalid_prediction_for_pending_reference")
                if ml.get("force_basis", "raw") != "raw" or row.get("force_basis", "raw") != "raw":
                    raise ValueError("ranking_requires_raw_vectors")
                if "forces_ev_per_angstrom" in ml:
                    if not raw_prediction(ml, len(ml["geometry"]["species"])):
                        raise ValueError("invalid_raw_force_vectors")
                    basis = row.get("mask_basis")
                    if ml.get("mask_basis", basis) != basis and any(
                        len(set(flags)) > 1 for flags in ml["active_mask"]
                    ):
                        raise ValueError("constraint_basis_conflict")
                    check_panel_constraints(
                        [dict(ml, mask_basis=basis)],
                        [np.asarray(ml["forces_ev_per_angstrom"], dtype=float)],
                    )
                seen.add((name, key, model))
                grouped[name].append(dict(
                    **scope,
                    **{field: ml[field] for field in STATE_FIELDS if field in ml},
                    comparison_group=name, candidate_id=key, status="ok", model=model,
                    weight_ref=model, energy_ev=ml["energy_ev"], geometry=ml["geometry"],
                ))
                report.update(status="reference_pending", reason="dft_reference_pending",
                              input_sha256=digest(row))
                continue
            if not isinstance(dft, dict):
                raise ValueError("missing_dft_frame")
            for field in ("parent_id", "metal", "facet", "adsorbate"):
                if len({v[field] for v in (row, ml, dft) if field in v}) > 1:
                    raise ValueError("conflicting_" + field)
            report["input_sha256"] = digest(row)
            metrics = compare_frame(row)
            if "dataset_ref" in report:
                # Report separately; an empirical potential need not share a DFT zero.
                value = ml.get("energy_ev")
                if not compatible_energy_units(row, ml):
                    report["model_energy_issue"] = "energy_unit_conflict"
                elif type(value) not in (int, float) or not isfinite(value):
                    report["model_energy_issue"] = "missing_finite_energy"
                else:
                    report["model_energy_ev_per_cell"] = value
            report["geometry_checked"] = not row.get("endpoint")
            report["electronic_checks"] = dict(
                electronic_checks(ml, dft),
                dft_convergence="reported" if dft.get("converged") is True else "unverified",
            )
            reason = frame_state_issue(ml, dft, endpoint=row.get("endpoint") is True)
            if reason:
                if not descriptive_comparison(reason, dft):
                    raise ValueError(reason)
                if row.get("endpoint"):
                    withhold_endpoint_scores(metrics)
                report.update(metrics, status="geometry_only", reason=reason)
                failed.add(name)
                continue
            if row.get("endpoint"):
                # Endpoint rows do not enter force panels. Preserve explicit changes
                # here so compact triage cannot silently omit a shared model miss.
                reasons = [
                    field + "_mismatch" for field in ("site", "dissociated", "coordination", "identity")
                    if metrics[field + "_correct"] is False
                ]
                if ml.get("dissociated") is True or dft.get("dissociated") is True:
                    reasons.append("dissociation_reported")
                if reasons:
                    report["endpoint_review_reasons"] = reasons
                report.update(metrics, status="endpoint_only")
                continue
            issue = prediction_energy_issue(conventions, name, model, ml)
            if issue or not compatible_energy_units(row, dft):
                report.update(metrics, status="force_only", reason=issue or "energy_unit_conflict")
                failed.add(name)
                continue
            if not metrics["raw_forces_available"]:
                report.update(metrics, status="not_evaluated", reason="ranking_requires_raw_vectors")
                failed.add(name)
                continue
            if (name, key, model) in seen:
                raise ValueError("duplicate_mapped_frame")
            seen.add((name, key, model))
            energies = (ml.get("energy_ev"), dft.get("energy_ev"))
            if any(e is not None and (type(e) not in (int, float) or not isfinite(e)) for e in energies):
                raise ValueError("missing_finite_energy")
            if None in energies:
                # A first-step force reference need not include energy. Never
                # substitute the last ionic energy or rank a partial group.
                report.update(metrics, status="force_only", reason="missing_finite_energy")
                failed.add(name)
                continue
            mask = dft["active_mask"]
            constraints = (
                {"active_mask": mask, "mask_basis": row["mask_basis"]}
                if any(len(set(flags)) > 1 for flags in mask) else mask
            )
            common = dict(
                **{field: dft[field] for field in STATE_FIELDS if field in dft},
                comparison_group=name,
                candidate_id=key,
                status="ok",
                geometry=dft["geometry"],
                geometry_sha256=digest(dft["geometry"]),
                constraints_sha256=digest(constraints),
                force_basis="raw",
            )
            metadata = {k: row[k] for k in ("parent_id", "metal", "adsorbate", "facet") if k in row}
            ref = {**dft, **common, **metadata}
            if isinstance(constraints, dict):
                ref["mask_basis"] = constraints["mask_basis"]
            if references[name].setdefault(key, ref) != ref:
                raise ValueError("inconsistent_reference_across_weights")
            grouped[name].append(
                dict(
                    **common,
                    **scope,
                    model=model,
                    weight_ref=model,
                    energy_ev=ml["energy_ev"],
                    forces_ev_per_angstrom=[
                        ml["forces_ev_per_angstrom"][i] for i in row["atom_map"]
                    ],
                )
            )
            report.update(metrics, status="aligned")
        except (KeyError, ValueError, TypeError, IndexError, ArithmeticError, AttributeError,
                np.linalg.LinAlgError) as exc:
            report.update(status="not_evaluated", reason=str(exc))
            failed.add(str(name))
    accepted = []
    refs = []
    for name, items in grouped.items():
        pool = list(references[name].values())
        if any(
            ref.get(field) != pool[0].get(field)
            for ref in pool[1:] for field in (*STATE_FIELDS, "settings_hash")
        ):
            failed.add(name)
        if name not in failed:
            accepted.extend(items)
            refs.extend(pool)
    for report in reports:
        if report["status"] == "geometry_only" and report.get("rigid"):
            report["height_review"] = "state_unverified"
    return (
        dict(
            frames=reports,
            excluded_groups=sorted(map(str, failed)),
            unit="eV/angstrom",
            batch_sha256=digest(rows),
        ),
        accepted,
        refs,
        normalized,
    )


def _qualification(rows, reports, excluded):
    from collections import Counter
    from datetime import datetime

    def before_reference(row):
        try:
            start = datetime.fromisoformat(row["ml"]["predicted_at"])
            end = datetime.fromisoformat(row["dft"]["reference_available_at"])
            return bool(start.tzinfo and end.tzinfo and start < end)
        except (TypeError, KeyError, ValueError):
            return False

    pool = defaultdict(list)
    panels = defaultdict(set)
    compositions = defaultdict(set)
    unidentified = 0
    for row, report in zip(rows, reports, strict=True):
        if row.get("endpoint"):
            continue
        key = report["comparison_group"], report["candidate_id"]
        if all(isinstance(v, str) and v.strip() for v in key):
            pool[key].append((row, report))
            if isinstance(report["weight_ref"], str):
                panels[key[0]].add(report["weight_ref"])
            if report["status"] == "aligned":
                compositions[key[0]].add(tuple(sorted(row["dft"]["geometry"]["species"])))
        else:
            unidentified += 1
    elements = defaultdict(Counter)
    parents = defaultdict(set)
    strata = defaultdict(Counter)
    stratum_parents = defaultdict(set)
    labels, reasons, decisions, labelled = Counter(), Counter(), Counter(), Counter()
    comparable = prospective = geometry = 0
    for (group, _), items in pool.items():
        issues = {r["reason"] for _, r in items if "reason" in r}
        if len(compositions[group]) > 1:
            issues.add("mixed_composition")
        if len(items) != len(panels[group]):
            issues.add("incomplete_weight_panel")
        aligned = (
            not issues and group not in excluded and all(r["status"] == "aligned" for _, r in items)
        )
        checked = all(r.get("geometry_checked") for _, r in items)
        geometry += checked
        comparable += aligned
        if group in excluded:
            issues.add("excluded_group")
        refs = [row["dft"] if isinstance(row.get("dft"), dict) else {} for row, _ in items]
        models = [row["ml"] if isinstance(row.get("ml"), dict) else {} for row, _ in items]
        for field in ("charge", "magnetic_state"):
            if any(v.get(field) in (None, "", "unknown", "uncontrolled") for v in refs + models):
                issues.add("unverified_" + field)
        if not all(m.get("weights_sha256") for m in models):
            issues.add("missing_weight_fingerprint")
        if not all(before_reference(row) for row, _ in items):
            issues.add("prediction_precedence_unproven")
        decision = "unknown"
        if all(row.get("kept") is True for row, _ in items):
            decision = "kept"
        elif all(row.get("kept") is False for row, _ in items):
            decision = "rejected"
        decisions[decision] += 1
        label = "unknown"
        if all(ref.get("valid") is True for ref in refs):
            label = "valid"
        elif all(ref.get("valid") is False for ref in refs):
            label = "invalid"
        labels[label] += 1
        if label == "unknown":
            issues.add("missing_or_conflicting_validity")
        elif aligned:
            labelled[decision] += 1
        if decision == "unknown":
            issues.add("unknown_or_conflicting_selection")
        prospective += aligned and not issues
        reasons.update(issues)
        observed = items[0][0]
        stratum = tuple(observed.get(field) for field in ("metal", "facet", "adsorbate"))
        identity = observed.get("parent_id")
        if all(isinstance(value, str) and value.strip() for value in stratum):
            strata[stratum].update({
                "candidates": 1,
                "geometry_checked": int(checked),
                "comparable": int(aligned),
                "known_validity": int(label != "unknown"),
                "prospective": int(aligned and not issues),
            })
            if aligned and isinstance(identity, str) and not missing_group_label(identity):
                stratum_parents[stratum].add(identity)
        species = set()
        for frame in refs + models:
            geo = frame.get("geometry")
            if isinstance(geo, dict) and isinstance(geo.get("species"), list):
                species.update(s for s in geo["species"] if isinstance(s, str))
        for symbol in species:
            elements[symbol]["candidates"] += 1
            elements[symbol]["comparable"] += aligned
            parent = items[0][0].get("parent_id")
            if aligned and isinstance(parent, str) and not missing_group_label(parent):
                parents[symbol].add(parent)
    return dict(
        candidates=len(pool),
        unidentified_rows=unidentified,
        geometry_checked=geometry,
        comparable=comparable,
        prospective=prospective,
        labels=dict(labels),
        selection=dict(decisions),
        comparable_labels=dict(labelled),
        kept_only_labels=bool(
            labelled["kept"] and not labelled["rejected"] and not labelled["unknown"]
        ),
        reasons=dict(reasons),
        elements={s: dict(elements[s], parents=len(parents[s])) for s in sorted(elements)},
        strata=[
            dict(metal=metal, facet=facet, adsorbate=adsorbate,
                 parents=len(stratum_parents[metal, facet, adsorbate]), **stats)
            for (metal, facet, adsorbate), stats in sorted(strata.items())
        ],
        scope="Supplied non-endpoint candidates only. Declared timestamps do not prove independence or pool completeness.",
    )


def summarize(aligned, rows, compact):
    from collections import Counter

    reports = aligned["frames"]
    heights = defaultdict(list)
    force_panels = defaultdict(list)
    strata = defaultdict(set)
    conflicts = []
    for row, r in zip(rows, reports, strict=True):
        if r.get("groups") and r.get("force_basis") == "raw":
            force_panels[(r["comparison_group"], r["candidate_id"])].append((row, r))
        if r.get("rigid") and r.get("force_basis") == "raw":
            heights[(r["comparison_group"], r["candidate_id"])].append((row, r))
        if (
            r["status"] == "aligned"
            and r["comparison_group"] not in aligned["excluded_groups"]
            and not missing_group_label(row.get("parent_id"))
        ):
            strata[(row.get("metal"), row.get("adsorbate"), r["weight_ref"])].add(row["parent_id"])
        for label, part in r.get("groups", {}).items():
            for basis in (("raw", "active") if r["force_basis"] == "raw" else ("active",)):
                v = part if basis == "raw" else part["active"]
                if v["net_normal_sign_correct"] is False:
                    conflicts.append(
                        dict(
                            candidate_id=r["candidate_id"],
                            comparison_group=r["comparison_group"],
                            weight_ref=r["weight_ref"],
                            group=label,
                            basis=basis,
                            atomic_agreement=v["normal_sign_accuracy"],
                            net_error=v["net_normal_error"],
                        )
                    )
        for fragment, bases in r.get("rigid_groups", {}).items():
            for basis, part in bases.items():
                if part["net_normal_sign_correct"] is False:
                    conflicts.append(dict(
                        candidate_id=r["candidate_id"], comparison_group=r["comparison_group"],
                        weight_ref=r["weight_ref"], fragment=fragment, basis=basis,
                        net_error=part["ml"]["normal_ev_per_angstrom"]
                        - part["dft"]["normal_ev_per_angstrom"],
                    ))
    comparisons = []
    for (group, key), items in heights.items():
        signatures = {
            digest(
                [
                    row["dft"],
                    row["adsorbate_indices"],
                    row.get("surface_indices"),
                    row.get("rigid_groups"),
                    row.get("mask_basis"),
                    row["near_zero_ev_per_angstrom"],
                ]
            )
            for row, _ in items
        }
        if (
            len(signatures) != 1
            or len(items) < 2
            or not same_normal(row["normal"] for row, _ in items)
            or len({r["weight_ref"] for _, r in items}) != len(items)
        ):
            continue
        floor = items[0][0]["near_zero_ev_per_angstrom"]
        for basis in ("raw", "active"):
            parts = [r["groups"]["adsorbate"] for _, r in items]
            if basis == "active":
                parts = [p["active"] for p in parts]
            values = [p["ml_net_normal"] for p in parts]
            reverse = min(values) < -floor and max(values) > floor
            ref = parts[0]["dft_net_normal"]
            eligible = group not in aligned["excluded_groups"] and all(
                r["status"] == "aligned" for _, r in items
            )
            comparisons.append(
                dict(
                    comparison_group=group,
                    candidate_id=key,
                    basis=basis,
                    normal_by_weight={
                        r["weight_ref"]: v for (_, r), v in zip(items, values, strict=True)
                    },
                    reference_normal=ref,
                    normal_span=max(values) - min(values),
                    near_zero_weights=[
                        r["weight_ref"]
                        for (_, r), v in zip(items, values, strict=True)
                        if abs(v) <= floor
                    ],
                    reference_near_zero=abs(ref) <= floor,
                    reference_eligible=eligible,
                    opposite_signs=reverse,
                    near_zero_ev_per_angstrom=floor,
                    action="retain_alternatives"
                    if reverse
                    or not eligible
                    or any(p["net_normal_sign_correct"] is not True for p in parts)
                    else "scan_required",
                )
            )
    partition_comparisons = []
    partition_count = 0
    incompatible_panels = []
    for (group, candidate), items in force_panels.items():
        if len(items) < 2:
            continue
        signatures = {
            digest([row["dft"], row.get("groups"), row.get("adsorbate_indices"),
                    row.get("surface_indices"), row.get("rigid_groups"), row.get("mask_basis"),
                    row["near_zero_ev_per_angstrom"]])
            for row, _ in items
        }
        if (
            len(signatures) != 1 or not same_normal(row["normal"] for row, _ in items)
            or len({report["weight_ref"] for _, report in items}) != len(items)
        ):
            incompatible_panels.append(dict(comparison_group=group, candidate_id=candidate,
                                            reason="reference_partition_or_weight_mismatch"))
            continue
        partition_count += 1
        if compact:
            continue
        panels = {}
        for name in items[0][1]["groups"]:
            panels[name] = {}
            for basis in ("raw", "active"):
                parts = {report["weight_ref"]: report["groups"][name] for _, report in items}
                if basis == "active":
                    parts = {ref: part["active"] for ref, part in parts.items()}
                panels[name][basis] = {
                    ref: {"net_normal_ev_per_angstrom": value["ml_net_normal"],
                          "vector_rmse_ev_per_angstrom": value["vector_rmse"]}
                    for ref, value in parts.items()
                }
        partition_comparisons.append(dict(
            comparison_group=group, candidate_id=candidate, partitions=panels,
            reference_eligible=group not in aligned["excluded_groups"]
            and all(report["status"] == "aligned" for _, report in items),
        ))
    aligned["summary"] = dict(
        active_force_outlier_candidates=[
            dict(comparison_group=g, candidate_id=k)
            for g, k in sorted({
                (r["comparison_group"], r["candidate_id"]) for r in reports
                if r.get("force_outliers", {}).get("active_dft_indices")
            })
        ],
        retain_candidates=[
            dict(comparison_group=g, candidate_id=k)
            for g, k in sorted(
                {
                    (c["comparison_group"], c["candidate_id"])
                    for c in comparisons
                    if c["action"] == "retain_alternatives"
                }
                | {(p["comparison_group"], p["candidate_id"]) for p in incompatible_panels}
                | {
                    (r["comparison_group"], r["candidate_id"])
                    for r in reports
                    # Opposing residuals can cancel in the net normal force.
                    # This is a post-reference review, never a pre-DFT selection rule.
                    if r.get("force_outliers", {}).get("dft_indices")
                    or r.get("force_outliers", {}).get("active_dft_indices")
                    or r.get("endpoint_review_reasons") or r.get("height_review")
                    in ("state_unverified", "retain_alternatives", "near_zero_or_constrained",
                        "raw_forces_unavailable")
                }
            )
        ],
        uncertainty_scope="Force spans describe the supplied weights only. No calibrated coverage or reliability probability.",
        height_comparisons=comparisons,
        force_partition_comparisons=partition_comparisons,
        force_partition_comparison_count=partition_count,
        incompatible_force_panels=incompatible_panels,
        counts=dict(Counter(r["status"] for r in reports)),
        qualification=_qualification(rows, reports, set(aligned["excluded_groups"])),
        height_review=dict(Counter(r.get("height_review", "unavailable") for r in reports)),
        net_reversals=conflicts,
        decision_weight=None,
        reliability_probability=None,
        eligible_for_calibration=False,
        strata=[
            dict(metal=m, adsorbate=a, weight_ref=w, parents=len(p))
            for (m, a, w), p in strata.items()
        ],
        scope="Whole-system cancellation does not establish stability. Only explicit adsorbate groups support height review.",
    )
    if compact:
        aligned["frames"] = [
            {k: v for k, v in r.items() if k not in ("groups", "atom_map", "rigid", "rigid_groups")}
            for r in reports
        ]


def _branch_index(abc, pin, holdout_metals):
    if abc is None or abc["structures_sha256"] != pin:
        raise ValueError("paired_abc_structure_digest_mismatch")
    if set(abc["paired"]["holdout_metals"]) != set(holdout_metals):
        raise ValueError("paired_abc_holdout_mismatch")
    origins = {row["pair_id"]: row for row in abc["paired"]["origins"]}
    structures = defaultdict(list)
    for branch in abc["structures"]:
        if branch["status"] == "proposal":
            key = (branch["pair_id"], branch["arm"], branch["structure_sha256"], branch.get("weight_ref"))
            structures[key].append(branch)
    return origins, structures


def _paired_branch(index, row, arm, settings):
    origins, structures = index
    origin = origins.get(row["pair_id"])
    if origin is None or origin["dft_settings_hash"] != settings or any(
        row.get(field) != origin[field]
        for field in ("initial_hash", "parent_id", "metal", "facet", "adsorbate",
                      "acceptance_rule", "environment")
    ):
        raise ValueError("paired_abc_origin_mismatch")
    if row.get("rotation_group") != origin.get("rotation_group"):
        raise ValueError("paired_abc_rotation_mismatch")
    ml = row["ml"]
    signature = digest(dict(geometry=ml["geometry"], active_mask=ml["active_mask"]))
    matches = structures.get((row["pair_id"], arm, signature, ml["weight_ref"]), [])
    if len(matches) != 1:
        raise ValueError("paired_abc_branch_missing_or_ambiguous")
    branch = matches[0]
    if "mask_basis" in branch and branch["mask_basis"] != row.get("mask_basis"):
        raise ValueError("paired_abc_constraint_basis_mismatch")
    fingerprint = branch.get("weights_sha256")
    if fingerprint is None or fingerprint != ml.get("weights_sha256"):
        raise ValueError("paired_abc_weight_mismatch")
    reasons = []
    scan = branch.get("screening", {})
    if scan:
        reference_energy_convention([ml, scan], source="ml")
        if abs(ml["energy_ev"] - scan["energy_ev"]) > 1e-8:
            raise ValueError("paired_abc_scan_energy_mismatch")
    if scan.get("retain_for_review"):
        reasons.append("scan_extremum_or_model_disagreement")
    if branch.get("endpoint_evidence", {}).get("retain_as_alternative"):
        reasons.append("endpoint_identity_or_coordination_review")
    return dict(structure_sha256=signature, weights_sha256=fingerprint,
                branch_sha256=digest(branch), retain_reasons=reasons,
                endpoint_identity=branch.get("identity"))


def paired_export(args, comparisons, aligned, abc=None):
    """Attach screening observations only. The downstream evaluator owns arm outcomes."""
    import re

    plan = args["pair_plan"]
    energy_options = {field: plan[field] for field in ("energy_kind", "energy_reference") if field in plan}
    expected_energy = reference_energy_convention([plan])
    arms = plan["arms"]
    held = plan["holdout_metals"]
    expected = plan.get("expected_design_sha256", {})
    budgets = plan.get("budget_comparisons", {})
    if (
        not isinstance(arms, dict)
        or not arms
        or not set(arms) <= {"B", "C"}
        or not isinstance(held, list)
        or not isinstance(expected, dict)
        or not isinstance(budgets, dict)
        or any(
            not isinstance(by_arm, dict)
            or not by_arm.keys() <= arms.keys()
            or any(not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha) for sha in by_arm.values())
            for by_arm in expected.values()
        )
    ):
        raise ValueError("invalid_arm_or_holdout_plan")
    if any(not isinstance(by_arm, dict) or not by_arm.keys() <= arms.keys()
           for by_arm in budgets.values()):
        raise ValueError("invalid_paired_budget_groups_or_arms")
    branch_index = (
        _branch_index(abc, plan["abc_structures_sha256"], held)
        if "abc_structures_sha256" in plan else None
    )
    origins = {}
    paired_ids = {}
    splits = {}
    runs = []
    screens = []
    checked_designs = set()
    checked_budgets = set()
    indexed = defaultdict(list)
    for row in args["aligned_frames"]:
        if not row.get("endpoint"):
            indexed[row["comparison_group"]].append(row)
    for comparison in comparisons:
        group = comparison["comparison_group"]
        check = comparison.get("dft_check", {})
        pending_mode = check.get("reason") == "dft_candidate_coverage_mismatch" and plan.get(
            "allow_pending_references"
        ) is True
        if check.get("status") != "compared" and not pending_mode:
            continue
        settings = check.get("settings_hash")
        available_references = [r["dft"] for r in indexed[group] if r.get("dft") is not None]
        actual_energy = reference_energy_convention(available_references)
        if energy_options and available_references and actual_energy != expected_energy:
            raise ValueError("paired_energy_convention_mismatch")
        if pending_mode:
            settings = plan.get("dft_settings_hash")
            if not isinstance(settings, str) or not settings.strip():
                raise ValueError("pending_reference_requires_dft_settings_hash")
            if any(row.get("dft") is not None and row["dft"]["settings_hash"] != settings
                   for row in indexed[group]):
                raise ValueError("pending_reference_settings_mismatch")
        elif "dft_settings_hash" in plan and plan["dft_settings_hash"] != settings:
            raise ValueError("paired_reference_settings_mismatch")
        for arm, model in arms.items():
            rows = [r for r in indexed[group] if r["ml"]["weight_ref"] == model]
            if not rows:
                raise ValueError("missing_arm_weight")
            model_comparison = comparison["model_comparisons"][model]
            if model_comparison["missing_candidates"]:
                raise ValueError("incomplete_arm_prediction_pool")
            kept = set(
                model_comparison[
                    "top_k_candidate_ids_including_boundary_ties"
                ]
            )
            links = {
                row["candidate_id"]: _paired_branch(branch_index, row, arm, settings)
                for row in rows
            } if branch_index is not None else {}
            review_candidates = {key for key, link in links.items() if link["retain_reasons"]}
            kept.update(review_candidates)
            candidates = []
            for r in rows:
                dft = r.get("dft") or {}
                key = r["candidate_id"]
                candidates.append(
                    dict(
                        candidate_id=key,
                        kept=key in kept,
                        valid=dft.get("valid"),
                        dft_ev=dft.get("energy_ev"),
                        ml_ev=r["ml"]["energy_ev"],
                        stratum=r.get("stratum") if r.get("stratum") is not None else (
                            "/".join(r[field] for field in ("metal", "facet", "adsorbate"))
                            if branch_index is not None
                            and plan.get("sampling") in ("stratified_srswor", "independent_bernoulli")
                            else None
                        ),
                        **({"first_rejected_stage": r.get("first_rejected_stage")}
                           if "selection_stages" in plan else {}),
                        source_sha256=digest([
                            r["initial_hash"], r.get("source_sha256"), r["ml"]["geometry"],
                            r["ml"]["active_mask"], r["ml"].get("weights_sha256"),
                            *([r["mask_basis"]] if any(
                                len(set(flags)) > 1 for flags in r["ml"]["active_mask"]
                            ) else []),
                            *([links[key]["branch_sha256"]] if key in links else []),
                        ]),
                        **(
                            {"inclusion_probability": r["inclusion_probability"]}
                            if "inclusion_probability" in r
                            else {}
                        ),
                        **({"sampled": r["sampled"]} if "sampled" in r else {}),
                    )
                )
            design = dict(
                    candidates=candidates,
                    validity_rule=plan["validity_rule"],
                    k=min(comparison["top_k"], len(rows)),
                    degeneracy_ev=args.get("tie_tolerance_ev", 1e-6),
                    composition=sorted(rows[0]["ml"]["geometry"]["species"]),
                    model_version=model,
                    dft_settings_hash=settings,
                    **(energy_options or (
                        dict(energy_kind=actual_energy[0], energy_reference=actual_energy[1])
                        if actual_energy[0] is not None else {}
                    )),
                    **{k: plan[k] for k in ("sampling", "draw", "selection_stages") if k in plan},
            )
            if arm in expected.get(group, {}):
                design["expected_design_sha256"] = expected[group][arm]
                checked_designs.add((group, arm))
            if arm in budgets.get(group, {}):
                budget = budgets[group][arm]
                fields = {"priority", "budgets", "cost_unit", "target_recall", "candidate_costs"}
                if not isinstance(budget, dict) or budget.keys() != fields:
                    raise ValueError("invalid_paired_screening_budget")
                costs = budget["candidate_costs"]
                if not isinstance(costs, dict) or costs.keys() != {r["candidate_id"] for r in candidates}:
                    raise ValueError("paired_budget_candidate_mismatch")
                for candidate in candidates:
                    candidate["cost"] = costs[candidate["candidate_id"]]
                design["budget_comparison"] = {k: v for k, v in budget.items() if k != "candidate_costs"}
                checked_budgets.add((group, arm))
            audit = screening(design)
            if "budget_comparison" in audit and review_candidates:
                report = audit["budget_comparison"]
                priority = design["budget_comparison"]["priority"]
                last_required = max(i for i, key in enumerate(priority, 1) if key in review_candidates)
                for strategy in report["budgets"]:
                    strategy["covers_review_candidates"] = strategy["retained_count"] >= last_required
                report["required_review_candidates"] = sorted(review_candidates)
                report["first_review_and_target_budget"] = next((
                    item["budget"] for item in report["budgets"]
                    if item["covers_review_candidates"] and item["top_k_recall"] is not None
                    and item["top_k_recall"] >= report["target_recall"]
                ), None)
            audit.update(
                missed_ids=sorted(set(audit["target_ids"]) - kept)
                if "target_ids" in audit
                else None,
                retained_count=len(kept),
                rejected_count=len(rows) - len(kept),
                requested_k=comparison["top_k"],
                comparison_group=group,
                arm=arm,
                weight_ref=model,
                parent_count=len({r["parent_id"] for r in rows}),
            )
            parents = defaultdict(list)
            for row in rows:
                parents[row["metal"], row["facet"], row["adsorbate"], row["parent_id"]].append(row)
            audit["parent_support"] = [
                dict(
                    metal=metal,
                    facet=facet,
                    adsorbate=adsorbate,
                    parent_id=parent,
                    candidates=len(observations),
                    retained=sum(r["candidate_id"] in kept for r in observations),
                    labelled=sum(type((r.get("dft") or {}).get("valid")) is bool for r in observations),
                )
                for (metal, facet, adsorbate, parent), observations in sorted(parents.items())
            ]
            if links:
                audit["branch_links"] = links
            screens.append(audit)
            screen_sha = digest(audit)
            targets = set(audit.get("target_ids", ()))
            for row in rows:
                origin = {
                    field: row[field]
                    for field in (
                        "pair_id",
                        "initial_hash",
                        "parent_id",
                        "metal",
                        "facet",
                        "adsorbate",
                        "acceptance_rule",
                        "environment",
                    )
                }
                if not all(
                    isinstance(v, str) and v.strip() for v in origin.values()
                ) or not re.fullmatch("[0-9a-f]{64}", origin["initial_hash"]):
                    raise ValueError("invalid_pair_identity")
                origin["dft_settings_hash"] = settings
                if "rotation_group" in row:
                    rotation = row["rotation_group"]
                    if not isinstance(rotation, str) or not rotation.strip():
                        raise ValueError("invalid_rotation_group")
                    origin["rotation_group"] = rotation
                pid = origin["pair_id"]
                if paired_ids.setdefault((group, row["candidate_id"]), pid) != pid:
                    raise ValueError("conflicting_pair_id")
                if origins.setdefault(pid, origin) != origin:
                    raise ValueError("unmatched_pair")
                for field in ("parent_id", "initial_hash", "rotation_group"):
                    if field not in origin:
                        continue
                    test = origin["metal"] in held
                    if splits.setdefault((field, origin[field]), test) != test:
                        raise ValueError("pair_holdout_leakage")
                candidate = row["candidate_id"]
                is_target = candidate in targets
                valid = bool((row.get("dft") or {}).get("valid") is True)
                run = dict(
                    origin,
                    arm=arm,
                    weight_ref=model,
                    frame_sha256=digest(row),
                    screen_sha256=screen_sha,
                    batch_sha256=aligned["batch_sha256"],
                    top_k_recall=int(candidate in kept) if is_target else None,
                    false_elimination_rate=int(candidate not in kept)
                    if valid and audit["status"] == "census" else None,
                    pool_top_k_recall=audit["top_k_recall"],
                    pool_false_elimination_rate=audit["false_elimination_rate"],
                    screening_standard_error=audit["standard_error"],
                    false_elimination_interval=audit["false_elimination_interval"],
                    screening_status=audit["status"],
                    **{
                        field: audit[field]
                        for field in ("top_k_recall_bounds", "false_elimination_bounds")
                        if field in audit
                    },
                )
                if candidate in links:
                    run["branch_evidence"] = links[candidate]
                runs.append(dict(run, evidence_sha256=digest(run)))
    if checked_designs != {(group, arm) for group, values in expected.items() for arm in values}:
        raise ValueError("expected_screening_group_or_arm_missing")
    if checked_budgets != {(group, arm) for group, values in budgets.items() for arm in values}:
        raise ValueError("paired_budget_group_or_arm_missing")
    if len({(r["pair_id"], r["arm"]) for r in runs}) != len(runs):
        raise ValueError("duplicate_pair_arm")
    aligned["screening"] = screens
    aligned["paired"] = dict(
        origins=list(origins.values()), holdout_metals=held, runs=runs,
        closed=False,
    )
    aligned["paired_sha256"] = digest(aligned["paired"])
    aligned["scope"] = (
        "Screening observations only. Direct DFT arm, independent acceptance and measured costs are not inferred."
    )


def review_initial_screen(batch):
    """Review a single ordered local screen without fabricating a DFT reference."""
    from ase import Atoms
    from ase.constraints import FixAtoms

    from chem_compute_ml.adsorption import describe, force_metrics
    from chem_compute_ml.mlp_fitting_data import MlpGeometry

    predictions = batch["initial_predictions"]
    group, policy = batch["comparison_group"], batch["adsorption"]
    if not is_identifier(group) or not isinstance(predictions, dict) or not 2 <= len(predictions) <= 16:
        raise ValueError("expected_one_screen_of_two_to_sixteen_candidates")
    frames, rows, identity = {}, [], None
    for key, ml in predictions.items():
        source = _initial_source({"candidate_id": key}, ml)
        geo = MlpGeometry.model_validate(ml["geometry"])
        mask = np.asarray(ml["active_mask"])
        size = len(geo.species)
        if (
            not is_identifier(key) or not is_identifier(ml["weight_ref"])
            or len(geo.positions_angstrom) != size or not raw_prediction(ml, size)
            or mask.shape != (size, 3) or mask.dtype != bool or not np.all(mask == mask[:, :1])
            or not compatible_energy_units(ml) or not isfinite(ml["energy_ev"])
            or isinstance(ml["energy_ev"], bool)
        ):
            raise ValueError("invalid_initial_screen_frame")
        signature = (
            source["manifest_sha256"], source["receipt_sha256"], source["atom_identity_sha256"],
            ml["weight_ref"], ml["weights_sha256"],
            geo.species, geo.pbc, geo.cell_angstrom, mask.tobytes(),
        )
        if identity is not None and signature != identity:
            raise ValueError("initial_screen_batch_or_atom_layout_mismatch")
        identity = signature
        fixed = np.flatnonzero(~mask[:, 0]).tolist()
        atoms = Atoms(geo.species, positions=geo.positions_angstrom, cell=geo.cell_angstrom,
                      pbc=geo.pbc, constraint=FixAtoms(indices=fixed))
        try:
            geometry = describe(atoms, policy)
            metrics = force_metrics(atoms, policy, ml["forces_ev_per_angstrom"])
        except (IndexError, ZeroDivisionError, np.linalg.LinAlgError) as exc:
            raise ValueError("invalid_initial_screen_geometry_or_policy") from exc
        frames[key] = dict(
            source=source, fixed_indices=fixed, active_dof=int(mask.sum()),
            anchors=geometry["anchors"], incomplete=geometry["incomplete"],
            contacts=geometry["contacts"], normal=metrics["normal"], advice=metrics["advice"],
        )
        for basis in ("raw", "active"):
            part = metrics[basis]
            frames[key][basis] = {
                field: part[field] for field in ("adsorbate", "slab", "surface", "layers", "net", "normal")
            }
            frames[key][basis]["anchor_forces"] = [
                dict(index=i, species=geo.species[i], vector=part["forces"][i]) for i in geometry["anchors"]
            ]
        rows.append(dict(ml, status="ok", model=ml["weight_ref"], comparison_group=group, candidate_id=key))
    return dict(
        comparison_group=group, frames=frames, adsorption=policy, force_unit="eV/angstrom",
        atom_index_base=0, species=list(geo.species),
        scope="Submitted single points only. Contact-based anchors may be incomplete. "
              "Energy ranking is not a force threshold or DFT validation. Electronic state unverified.",
    ), rows
