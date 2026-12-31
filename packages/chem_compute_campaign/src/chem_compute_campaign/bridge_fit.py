"""Apply an independently checked inference result to a matched forward condition."""

import math

import numpy as np

from .kinetics_inference import bind_inference_document
from .kinetics_inference_design import prepare_candidate
from .kinetics_inference_forward import prepare
from .kinetics_inference_replay import extrapolation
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
        "design_id",
        "joint_outputs",
        "require_training_marginal_support",
    }:
        raise ValueError("fit_replay_requires_condition_and_validation_limit")
    propagate = binding.get("propagate_bootstrap", False)
    if type(propagate) is not bool:
        raise ValueError("propagate_bootstrap_must_be_boolean")
    joint = binding.get("joint_outputs", False)
    if type(joint) is not bool or (joint and not propagate):
        raise ValueError("joint_outputs_requires_bootstrap_propagation")
    require_support = binding.get("require_training_marginal_support", False)
    if type(require_support) is not bool:
        raise ValueError("require_training_marginal_support_must_be_boolean")
    handoff = child["handoff"]
    if handoff.get("model") != "open" or set(handoff) - {
        "model", "time_s", "sample_times_s", "steady_review",
    }:
        raise ValueError("fit_replay_uses_bound_condition_with_only_time_overrides_or_steady_review")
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
        or sensitivity.get("step_stable") is not True
        or sensitivity.get("parameters_near_bounds")
        or fit.get("nearby_objective_distinct_start_indices")
        or type(limit) not in (int, float)
        or not math.isfinite(limit)
        or limit < 0
        or validation_rmse is None
        or not 0 <= validation_rmse <= limit
    ):
        raise ValueError("fit_replay_requires_identifiable_fit_and_passing_holdout")
    by_condition = validation.get("condition_metrics") or {}
    if not by_condition or any(
        not 0 <= (row or {}).get("weighted_rmse", math.inf) <= limit
        for row in by_condition.values()
    ):
        raise ValueError("fit_replay_requires_each_holdout_condition_to_pass")
    spec, problem_hash = bind_inference_document(parent_item["handoff"]["document"])
    if problem_hash != fit["problem_sha256"]:
        raise ValueError("fit_replay_problem_digest_mismatch")
    prepared = prepare(spec)
    training = [row for row in prepared.values() if row.specification.partition == "training"]
    design_evidence = None
    design_id = binding.get("design_id")
    if "design_id" in binding:
        design = spec.settings.experiment_design
        rows = (fit.get("experiment_design") or {}).get("candidates", [])
        candidates = [row for row in design.candidates if row.id == design_id] if design else []
        evaluated = [row for row in rows if row["id"] == design_id and row["status"] == "evaluated"]
        if (
            len(candidates) != 1
            or len(evaluated) != 1
            or candidates[0].training_template != binding["condition_id"]
            or binding["condition_id"] in parent_item.get("condition_network_from", {})
        ):
            raise ValueError("fit_replay_design_requires_evaluated_fixed_network_training_template")
        prepared, coordinates = prepare_candidate(
            candidates[0],
            design,
            spec,
            {key: value.specification for key, value in prepared.items()},
        )
        if evaluated[0].get("coordinates") != coordinates:
            raise ValueError("fit_replay_design_coordinates_mismatch")
        design_evidence = dict(
            id=design_id,
            training_template=binding["condition_id"],
            conditions=coordinates,
            interpretation="prospective_template_energies_held_fixed",
            validation_at_design=False,
        )
    else:
        prepared = prepared[binding["condition_id"]]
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
    domain = extrapolation(prepared, training, observation_end_s=network["time_s"])
    if require_support and domain["status"] != "within_marginal_training_ranges":
        raise ValueError("fit_replay_outside_or_unassessed_training_marginal_support")
    independent_endpoint = (
        design_evidence is None
        and prepared.specification.partition == "holdout"
        and any(row.time.end_s == network["time_s"] for row in prepared.specification.observations)
    )
    evidence = dict(
        task_id=binding["task_id"],
        condition_id=binding["condition_id"],
        problem_sha256=fit["problem_sha256"],
        parameters_ev=values,
        validation_weighted_rmse=validation_rmse,
        validation_weighted_rmse_by_condition={
            key: row["weighted_rmse"] for key, row in by_condition.items()
        },
        max_validation_weighted_rmse=limit,
        scientific_qualification=fit["scientific_qualification"],
        data_origin_verified=fit["data_origin_verified"],
        model_applicability=dict(domain, holdout_includes_output_endpoint=independent_endpoint),
        che=prepared.che_evidence,
        parameter_uncertainty={k: v for k, v in uncertainty.items() if k != "replicates"},
    )
    if index is not None:
        evidence["bootstrap_index"] = index
    if design_evidence is not None:
        evidence["experiment_design"] = design_evidence
    if propagate:
        evidence["forward_uncertainty"] = _propagate(
            prepared, spec.parameters, handoff, uncertainty, products, joint=joint
        )
    if "steady_review" in handoff:
        # Perturb the resolved network, not the fitted parameters (one shift
        # may affect several steps). Bootstrap forward intervals do not
        # describe uncertainty in the resulting local control coefficients.
        network["steady_review"] = handoff["steady_review"]
        evidence["control_basis"] = dict(
            scope="single_resolved_network_not_parameter_sensitivity",
            parameter_targets={p.id: p.targets for p in spec.parameters},
            parameter_kinds={p.id: p.kind for p in spec.parameters},
            bootstrap_control_intervals=False,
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


def _propagate(prepared, parameters, handoff, uncertainty, products, *, joint=False):
    if uncertainty.get("status") != "estimated":
        return {"status": "insufficient_fit_samples", "fit_status": uncertainty.get("status")}
    members = [row for row in uncertainty["replicates"] if row["estimate"]["status"] == "converged"]
    rows = [row["estimate"]["values_ev"] for row in members]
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
    if joint:
        identifiers = [row["index"] for row in members]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("fit_replay_duplicate_bootstrap_indices")
        product_columns = np.array(
            [[row["reservoir_production_per_site_s"][key] for key in products] for row in outputs]
        )
        coverage_names = list(outputs[0]["coverage"])
        coverages = [[row["coverage"][key] for key in coverage_names] for row in outputs]
        name_order = [
            *(f"parameter_ev:{row.id}" for row in parameters),
            *(f"coverage_per_site:{name}" for name in coverage_names),
            *(f"net_production_per_site_s:{name}" for name in products),
        ]
        joint_values = np.column_stack((rows, coverages, product_columns))
        if len(name_order) > 128:
            raise ValueError("fit_replay_joint_output_limit")
        result["joint_parameter_output"] = dict(
            draw_indices=identifiers,
            fields=name_order,
            covariance=np.cov(joint_values, rowvar=False, ddof=1).tolist(),
            scope="empirical_matched_fit_draws_at_one_condition",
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
