"""Apply an independently checked inference result to a matched forward condition."""

import math

import numpy as np

from .kinetics_inference_forward import digest, prepare
from .kinetics_inference_inputs import InferenceInput


def bind_fit(child, parent_item, fit):
    binding = child["fit_from_task"]
    if set(binding) != {"task_id", "condition_id", "max_validation_weighted_rmse"}:
        raise ValueError("fit_replay_requires_condition_and_validation_limit")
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
    spec = InferenceInput.model_validate(parent_item["handoff"]["document"])
    if digest(spec.model_dump(mode="json")) != fit["problem_sha256"]:
        raise ValueError("fit_replay_problem_digest_mismatch")
    prepared = prepare(spec)[binding["condition_id"]]
    values = fit["parameter_values_ev"]
    if set(values) != {p.id for p in spec.parameters} or any(
        not p.lower_ev <= values[p.id] <= p.upper_ev for p in spec.parameters
    ):
        raise ValueError("fit_replay_invalid_parameter_values")
    network = dict(prepared.network)
    shifts = {
        name: math.fsum(
            values[p.id]
            for p in spec.parameters
            if p.kind == "species_energy_shift" and name in p.targets
        )
        for name in network["species"]
    }
    network["species"] = {
        name: dict(row, g_ev=row["g_ev"] + shifts[name]) for name, row in network["species"].items()
    }
    barrier_shifts = prepared.barrier_coefficients @ np.array(
        [values[p.id] for p in spec.parameters]
    )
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
    evidence = dict(
        task_id=binding["task_id"],
        condition_id=binding["condition_id"],
        problem_sha256=fit["problem_sha256"],
        parameters_ev=values,
        validation_weighted_rmse=validation_rmse,
        max_validation_weighted_rmse=limit,
        che=prepared.che_evidence,
    )
    return network, evidence
