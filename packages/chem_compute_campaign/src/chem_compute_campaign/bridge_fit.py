"""Apply an independently checked inference result to a matched forward condition."""

import math

import numpy as np

from .kinetics_inference import bind_inference_document
from .kinetics_inference_forward import prepare
from .open_kinetics import (
    net_product_selectivity,
    open_transient,
    resolved_open_network,
    window_production,
)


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
        "aimd_evidence",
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
    products = source.get("local_activity", {}).get("products")
    if products:
        selection = net_product_selectivity(
            prediction["reservoir_production_per_site_s"],
            products,
            prediction["flux_resolution_per_site_s"],
        )
        prediction["selectivity"] = selection["values"]
        prediction["selectivity_evidence"] = selection
        prediction["selectivity_basis"] = "molar_net_production_of_listed_products"


def bind_fit(child, parent_item, fit, *, products=()):
    binding = child["fit_from_task"]
    keys = {"task_id", "condition_id", "max_validation_weighted_rmse"}
    if not keys <= binding.keys() or binding.keys() - keys - {
        "propagate_bootstrap",
        "bootstrap_index",
    }:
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
    uncertainty = fit.get("uncertainty") or {}
    index = binding.get("bootstrap_index")
    if "bootstrap_index" in binding:
        members = [
            row
            for row in uncertainty.get("replicates", [])
            if row["index"] == index and row["estimate"]["status"] == "converged"
        ]
        if type(index) is not int or index < 0 or propagate or len(members) != 1:
            raise ValueError("fit_replay_requires_one_converged_bootstrap_index")
        values = dict(
            zip((p.id for p in spec.parameters), members[0]["estimate"]["values_ev"], strict=True)
        )
    network = _fitted_network(prepared, spec.parameters, values, handoff)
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
    if index is not None:
        evidence["bootstrap_index"] = index
    if propagate:
        evidence["forward_uncertainty"] = _propagate(
            prepared, spec.parameters, handoff, uncertainty, products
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


def _propagate(prepared, parameters, handoff, uncertainty, products):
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
    unusable = {}
    for row in rows:
        values = dict(zip((p.id for p in parameters), row, strict=True))
        network = _fitted_network(prepared, parameters, values, handoff)
        if not products:
            network["sample_times_s"] = []
        try:
            outputs.append(open_transient(network))
        except ValueError as exc:
            reason = str(exc)
            if reason not in {"negative_free_energy_barrier", "rate_out_of_range"}:
                raise
            unusable[reason] = unusable.get(reason, 0) + 1
    scope = "conditional_on_fit_bootstrap_at_fixed_condition"
    if unusable:
        return dict(
            status="unusable_fit_samples",
            samples=len(rows),
            level=uncertainty["level"],
            scope=scope,
            unusable_samples=unusable,
            intervals=None,
        )
    fields = ("coverage", "reservoir_production_per_site_s", "yield_per_site")
    intervals = {
        field: {
            key: np.quantile([row[field][key] for row in outputs], [tail, 1 - tail]).tolist()
            for key in outputs[0][field]
        }
        for field in fields
    }
    result = dict(
        status="estimated",
        samples=len(rows),
        level=uncertainty["level"],
        scope=scope,
        intervals=intervals,
    )
    if products:
        result["selectivity"] = _selectivity_intervals(
            [
                (row["reservoir_production_per_site_s"], row["flux_resolution_per_site_s"])
                for row in outputs
            ],
            products,
            tail,
        )
        end = outputs[0]["time_s"]
        starts = sorted({0.0, *(row["time_s"] for row in outputs[0]["history"])} - {end})
        result["production_windows"] = []
        for start in starts:
            windows = [window_production(row, start) for row in outputs]
            result["production_windows"].append(
                dict(
                    window_s=[start, end],
                    level=uncertainty["level"],
                    production_per_site_s={
                        name: np.quantile(
                            [rates[name] for rates, _ in windows], [tail, 1 - tail]
                        ).tolist()
                        for name in products
                    },
                    selectivity=_selectivity_intervals(windows, products, tail),
                )
            )
    return result


def _selectivity_intervals(samples, products, tail):
    selections = [
        net_product_selectivity(rates, products, resolution) for rates, resolution in samples
    ]
    unusable = {}
    for sample in selections:
        if sample["values"] is None:
            status = sample["status"]
            unusable[status] = unusable.get(status, 0) + 1
    return dict(
        status="unresolved_samples" if unusable else "estimated",
        unresolved_samples=unusable,
        intervals=None
        if unusable
        else {
            name: np.quantile(
                [sample["values"][name] for sample in selections], [tail, 1 - tail]
            ).tolist()
            for name in products
        },
    )
