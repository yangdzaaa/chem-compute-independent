"""Apply an independently checked inference result to a matched forward condition."""

import math

import numpy as np

from .kinetics_inference import bind_inference_document
from .kinetics_inference_forward import prepare
from .open_kinetics import open_transient, resolved_open_network


def bind_condition_networks(item, predictions):
    """Fill declared fit conditions with a passing parent's effective network."""
    handoff = item["handoff"]
    bindings = item["condition_network_from"]
    if (
        item.get("task_family") != "microkinetics"
        or handoff.get("model") != "fit_kinetics"
        or not isinstance(bindings, dict)
        or not bindings
        or not set(bindings.values()) <= set(item.get("depends_on", []))
    ):
        raise ValueError("fit_conditions_require_declared_open_network_dependencies")
    document = handoff["document"]
    condition_ids = {row["id"] for row in document["conditions"]}
    if bindings.keys() - condition_ids:
        raise ValueError("fit_condition_dependency_targets_unknown_condition")
    conditions = []
    for condition in document["conditions"]:
        source = bindings.get(condition["id"])
        if source is not None:
            if "network" in condition or condition.get("che") is not None:
                raise ValueError("fit_condition_already_supplies_network_or_CHE")
            condition = dict(condition, network=resolved_open_network(predictions[source]))
        conditions.append(condition)
    return dict(item, handoff=dict(handoff, document=dict(document, conditions=conditions)))


def carry_fit_condition_evidence(prediction, source):
    """Keep immutable input provenance separate from the fitted output."""
    for key in (
        "md_source",
        "periodic_state",
        "molecular_thermal",
        "local_activity",
        "joint_exposure_observation",
    ):
        if key in source:
            prediction[key] = source[key]
    barriers = {row["ts"]: row["neb_evidence"] for row in source["rates"] if "neb_evidence" in row}
    for row in prediction["rates"]:
        if row["ts"] in barriers:
            row["fit_reference_neb_evidence"] = barriers[row["ts"]]


def bind_fit(child, parent_item, fit):
    binding = child["fit_from_task"]
    keys = {"task_id", "condition_id", "max_validation_weighted_rmse"}
    if not keys <= binding.keys() or binding.keys() - keys - {"propagate_bootstrap"}:
        raise ValueError("fit_replay_requires_condition_and_validation_limit")
    propagate = binding.get("propagate_bootstrap", False)
    if type(propagate) is not bool:
        raise ValueError("propagate_bootstrap_must_be_boolean")
    handoff = child["handoff"]
    if handoff.get("model") != "open" or set(handoff) - {"model", "time_s", "sample_times_s"}:
        raise ValueError("fit_replay_uses_bound_condition_with_only_time_overrides")
    limit = binding["max_validation_weighted_rmse"]
    validation = fit.get("independent_validation") or {}
    validation_rmse = (validation.get("metrics") or {}).get("weighted_rmse")
    sensitivity = fit.get("sensitivity") or {}
    if (
        fit.get("mode") != "fit"
        or fit.get("status") != "converged"
        or (fit.get("training") or {}).get("status") != "complete"
        or validation.get("status") != "complete"
        or sensitivity.get("status") != "full_local_rank"
        or sensitivity.get("parameters_near_bounds")
        or fit.get("nearby_objective_distinct_start_indices")
        or type(limit) not in (int, float)
        or not math.isfinite(limit)
        or limit < 0
        or validation_rmse is None
        or not 0 <= validation_rmse <= limit
    ):
        raise ValueError("fit_replay_requires_identifiable_fit_and_passing_holdout")
    spec, problem_hash = bind_inference_document(parent_item["handoff"]["document"])
    if problem_hash != fit["problem_sha256"]:
        raise ValueError("fit_replay_problem_digest_mismatch")
    prepared = prepare(spec)[binding["condition_id"]]
    values = fit["parameter_values_ev"]
    network = _fitted_network(prepared, spec.parameters, values, handoff)
    uncertainty = fit.get("uncertainty") or {}
    evidence = dict(
        task_id=binding["task_id"],
        condition_id=binding["condition_id"],
        problem_sha256=fit["problem_sha256"],
        parameters_ev=values,
        validation_weighted_rmse=validation_rmse,
        max_validation_weighted_rmse=limit,
        che=prepared.che_evidence,
        parameter_uncertainty={k: v for k, v in uncertainty.items() if k != "replicates"},
    )
    if propagate:
        evidence["forward_uncertainty"] = _propagate(
            prepared, spec.parameters, handoff, uncertainty
        )
    return network, evidence


def _fitted_network(prepared, parameters, values, handoff):
    if set(values) != {p.id for p in parameters} or any(
        not p.lower_ev <= values[p.id] <= p.upper_ev for p in parameters
    ):
        raise ValueError("fit_replay_invalid_parameter_values")
    network = dict(prepared.network)
    shifts = {
        name: math.fsum(
            values[p.id]
            for p in parameters
            if p.kind == "species_energy_shift" and name in p.targets
        )
        for name in network["species"]
    }
    network["species"] = {
        name: dict(row, g_ev=row["g_ev"] + shifts[name]) for name, row in network["species"].items()
    }
    barrier_shifts = prepared.barrier_coefficients @ np.array([values[p.id] for p in parameters])
    network["steps"] = [
        dict(step, forward_barrier_ev=step["forward_barrier_ev"] + float(shift))
        for step, shift in zip(network["steps"], barrier_shifts, strict=True)
    ]
    horizon = network["time_s"]
    if "time_s" in handoff and not 0 < handoff["time_s"] <= horizon:
        raise ValueError("fit_replay_time_outside_bound_horizon")
    if "time_s" in handoff:
        network["time_s"] = handoff["time_s"]
        network["sample_times_s"] = []
    if "sample_times_s" in handoff:
        network["sample_times_s"] = handoff["sample_times_s"]
    return network


def _propagate(prepared, parameters, handoff, uncertainty):
    if uncertainty.get("status") != "estimated":
        return {"status": "insufficient_fit_samples", "fit_status": uncertainty.get("status")}
    rows = [
        row["estimate"]["values_ev"]
        for row in uncertainty["replicates"]
        if row["estimate"]["status"] == "converged"
    ]
    if not 10 <= len(rows) <= 256 or uncertainty["usable"] != len(rows):
        raise ValueError("fit_replay_requires_10_to_256_usable_bootstrap_samples")
    tail = (1 - uncertainty["level"]) / 2
    outputs = []
    for row in rows:
        values = dict(zip((p.id for p in parameters), row, strict=True))
        network = _fitted_network(prepared, parameters, values, handoff)
        outputs.append(open_transient(dict(network, sample_times_s=[])))
    fields = ("coverage", "reservoir_production_per_site_s", "yield_per_site")
    intervals = {
        field: {
            key: np.quantile([row[field][key] for row in outputs], [tail, 1 - tail]).tolist()
            for key in outputs[0][field]
        }
        for field in fields
    }
    return dict(
        status="estimated",
        samples=len(rows),
        level=uncertainty["level"],
        scope="conditional_on_fit_bootstrap_at_fixed_condition",
        intervals=intervals,
    )
