"""Propagate qualified fitted samples to open and optional lattice predictions."""

import math
from inspect import getsource
from itertools import combinations

import numpy as np
from scipy.constants import Boltzmann, elementary_charge

from . import lattice_kmc, lattice_kmc_model, lattice_kmc_products
from .kinetics_inference_forward import PredictionError, digest, fitted_network, predict


def lattice_source_sha256():
    return digest(
        {
            module.__name__: getsource(module)
            for module in (lattice_kmc, lattice_kmc_model, lattice_kmc_products)
        }
    )


def condition_coordinates(entry):
    network = entry.network
    values = {
        "temperature_k": network["steps"][0]["temperature_k"],
        "observation_end_s": max(row.time.end_s for row in entry.specification.observations),
    }
    values.update(
        {
            f"activity/{name}": row.reservoir()
            for name, row in entry.specification.network.species.items()
            if not row.sites
        }
    )
    for name, row in (network.get("film_boundary") or {}).items():
        for field in ("initial_activity", "exchange_s_inv", "amount_per_site_per_activity"):
            values[f"film/{name}/{field}"] = row[field]
    for label in ("initial", "pools"):
        values.update({f"{label}/{name}": amount for name, amount in network[label].items()})
    lateral = network.get("lateral_interactions")
    if lateral:
        values.update(
            {
                f"lateral/{name}/{other}": coefficient
                for name, row in lateral["interactions_ev_per_amount"].items()
                for other, coefficient in row.items()
            }
        )
    for step in network["steps"]:
        coverage = step.get("coverage_barrier")
        if coverage:
            for field in ("reference_amount_per_site", "slope_ev_per_amount"):
                values.update(
                    {
                        f"coverage_barrier/{step['ts']}/{field}/{name}": amount
                        for name, amount in coverage[field].items()
                    }
                )
    che = entry.che_evidence
    if che is not None:
        nernst = Boltzmann * che["temperature_k"] / elementary_charge * math.log(10)
        values["potential_SHE_v"] = che["potential_v"] - (
            nernst * che["ph"] if che["convention"]["potential_scale"] == "RHE" else 0
        )
        values["pH"] = che["ph"]
    grid = entry.potential_evidence
    if grid is not None:
        values[f"potential_v/{grid['potential_scale']}"] = grid["potential_v"]
    return values


def extrapolation(entry, training, *, observation_end_s=None, finite_reservoirs=()):
    coordinates = condition_coordinates(entry)
    reference = [condition_coordinates(row) for row in training]
    outside = {}
    unavailable = set().union(*(row.keys() for row in reference)) - coordinates.keys()
    # The upstream activity is replaced during kMC. A fixed-feed fit cannot
    # validate the time-dependent inventory, even at the same initial activity.
    for name in finite_reservoirs:
        coordinates.pop(f"activity/{name}", None)
        unavailable.add(f"inventory/{name}")
    for key, value in coordinates.items():
        if any(key not in row for row in reference):
            unavailable.add(key)
            continue
        if key == "observation_end_s":
            # A condition can have early and late observations. Comparing only
            # terminal times both hides early extrapolation and rejects interpolation.
            axis = [
                o.time.end_s for condition in training for o in condition.specification.observations
            ]
            targets = (
                [observation_end_s] if observation_end_s is not None
                else sorted({o.time.end_s for o in entry.specification.observations})
            )
        else:
            axis = [row[key] for row in reference]
            targets = [value]
        lo, hi = min(axis), max(axis)
        # A fixed floor can hide orders of magnitude on nonnegative axes.
        # Retain roundoff tolerance near zero for signed energy and potential shifts.
        scale_free = key == "observation_end_s" or key.startswith(
            ("activity/", "film/", "initial/", "pools/")
        ) or "/reference_amount_per_site/" in key
        atol = 0.0 if scale_free else 1e-12
        for target in targets:
            if (target < lo and not math.isclose(target, lo, abs_tol=atol)) or (
                target > hi and not math.isclose(target, hi, abs_tol=atol)
            ):
                outside[key] = dict(value=target, training_range=[lo, hi])
                break
    return dict(
        status="outside_marginal_training_range"
        if outside
        else ("partially_unassessed" if unavailable else "within_marginal_training_ranges"),
        outside=outside,
        unassessed=sorted(unavailable),
        joint_support_assessed=False,
    )


def forward_sample(entry, parameters, values, budget):
    try:
        result = predict(entry, parameters, values, budget.solve)
    except PredictionError as exc:
        return dict(status="prediction_failed", error=exc.diagnostic)
    network = fitted_network(entry, parameters, values)
    observations, unresolved = [], []
    for row, prediction in zip(
        entry.specification.observations, result["observations"], strict=True
    ):
        if (
            prediction["steady_check"]
            and prediction["steady_check"]["status"] != "within_tolerance"
        ):
            unresolved.append(dict(id=row.id, steady_check=prediction["steady_check"]))
            continue
        observations.append(
            dict(
                prediction,
                unit=row.conversion.unit if row.conversion else row.observable.unit,
                time=row.time.model_dump(mode="json", exclude_none=True),
            )
        )
    return dict(
        status="evaluated",
        network=network,
        network_sha256=digest(network),
        observations=observations,
        unresolved_steady_observations=unresolved,
    )


def lattice_sample(mapping, forward, sample_id):
    document = mapping.document.model_dump(mode="json", exclude_none=True)
    if mapping.independent_sample_streams:
        namespace = int(digest([mapping.condition_id, forward["network_sha256"]])[:12], 16)
        document["seeds"] = [
            int(
                np.random.SeedSequence([namespace, sample_id, seed]).generate_state(
                    1, dtype=np.uint64
                )[0]
            )
            % 2**53
            for seed in document["seeds"]
        ]
    document["network"] = dict(
        document=forward["network"],
        site_type_pools=mapping.site_type_pools,
        evidence_kind="replay",
        source=f"kinetics_inference/{sample_id}/{forward['network_sha256']}",
    )
    options = dict(
        event_budget=mapping.event_budget,
        detail="replicas",
        selectivity=mapping.selectivity.model_dump(mode="json"),
    )
    try:
        sampled = lattice_kmc.run_lattice_kmc(document, options=options)
    except (ValueError, ArithmeticError) as exc:
        return dict(status="lattice_mapping_or_rate_rejected", reason=str(exc))
    production = sampled["windows"]["production"]
    sel = production.get("selectivity") or {}
    reversible = []
    for rule in sampled["rates"]:
        rates = [rule["forward_s_inv"], rule["reverse_s_inv"]]
        provenance = rule["provenance"]
        upstream = provenance["upstream_rate"]
        activities = provenance["reservoir_activities"]
        basis = dict(rule_id=rule["rule_id"], rate_basis=provenance["rate_basis"])
        if min(rates) <= 0:
            reversible.append(dict(basis, status="zero_effective_rate"))
            continue
        expected = math.log(upstream["forward_s_inv"]) - math.log(upstream["reverse_s_inv"])
        expected += math.fsum(
            (upstream["reactants"].get(name, 0) - upstream["products"].get(name, 0))
            * math.log(activity)
            for name, activity in activities.items()
            if activity > 0
        )
        difference = math.log(rates[0]) - math.log(rates[1]) - expected
        reversible.append(
            dict(
                basis,
                status="consistent_activity_fold"
                if abs(difference) <= 1e-10
                else "rate_ratio_mismatch",
                log_ratio_residual=difference,
            )
        )
    convention = forward["network"]["steps"][0]
    receipt = dict(
        status=sampled["status"],
        event_budget_per_replica=mapping.event_budget,
        events_by_replica={str(row["seed"]): row["events_total"] for row in sampled["replicas"]},
        production_window_s=[document["equilibration_s"], document["end_time_s"]],
        selectivity=sel,
        chemistry=sampled["chemical_balance"],
        sampling_status=production["sampling_status"],
        scientific_qualification=sampled["scientific_qualification"],
        normalization=sampled["normalization"],
        rate_ratio_checks=reversible,
        rate_context=dict(
            upstream_network_sha256=forward["network_sha256"],
            temperature_k=convention["temperature_k"],
            reference_state=convention["reference_state"],
            rate_unit="s^-1 per matching lattice assignment",
            reservoir_boundary="finite_inventory" if mapping.document.inventory else "fixed_activity",
        ),
        effective_rates=[
            dict(
                rule_id=rule["rule_id"],
                forward_s_inv=rule["forward_s_inv"],
                reverse_s_inv=rule["reverse_s_inv"],
                reservoir_activities=rule["provenance"]["reservoir_activities"],
                rate_basis=rule["provenance"]["rate_basis"],
                replaced_reference_activities=rule["provenance"].get("replaced_reference_activities", {}),
            )
            for rule in sampled["rates"]
        ],
        independent_sample_streams=mapping.independent_sample_streams,
        replica_selectivity=[
            dict(
                seed=row["seed"],
                selectivity=row.get("windows", {}).get("production", {}).get("selectivity"),
            )
            for row in sampled["replicas"]
        ],
    )
    if mapping.document.inventory:
        receipt["inventory_model"] = sampled["inventory_model"]
        receipt["inventory_by_replica"] = {
            str(row["seed"]): {
                key: row[key] for key in (
                    "trajectory_time_s", "inventory", "inventory_cumulative_exchange", "inventory_balance",
                )
            }
            for row in sampled["replicas"]
        }
    if sampled["status"] == "partial":
        receipt["resume_handoff"] = dict(
            model="lattice_kmc",
            document=document,
            options=options,
            checkpoint=sampled["checkpoint"],
        )
    return receipt


def ranking(fractions):
    maxima = [
        tuple(
            sorted(k for k, v in row.items() if math.isclose(v, max(row.values()), abs_tol=1e-12))
        )
        for row in fractions
    ]
    winners = sorted({tie[0] for tie in maxima if len(tie) == 1})
    comparisons = []
    if fractions:
        for first, second in combinations(sorted(fractions[0]), 2):
            differences = [row[first] - row[second] for row in fractions]
            greater = sum(value > 1e-12 for value in differences)
            less = sum(value < -1e-12 for value in differences)
            comparisons.append(
                dict(
                    products=[first, second],
                    first_higher=greater,
                    second_higher=less,
                    ties=len(fractions) - greater - less,
                    reversal_observed=bool(greater and less),
                )
            )
    return dict(
        unique_winner_counts={winner: maxima.count((winner,)) for winner in winners},
        ties=sum(len(tie) > 1 for tie in maxima),
        reversal_observed=len(winners) > 1,
        pairwise_order=comparisons,
    )


def summarize_samples(rows, level):
    series = {}
    selections = {}
    spatial = []
    spatial_reports = {}
    for row in rows:
        for obs in row["forward"].get("observations", ()):
            series.setdefault(obs["id"], []).append(obs["predicted"])
            if "product_fractions" in obs:
                selections.setdefault(obs["id"], []).append(obs["product_fractions"])
        lattice = row.get("lattice", {})
        sel = lattice.get("selectivity", {})
        if lattice.get("status") == "complete" and sel.get("status") == "defined":
            spatial.append({p["reservoir"]: p["fraction"] for p in sel["products"]})
            spatial_reports.setdefault(row["forward"]["network_sha256"], []).append(lattice)
    tail = (1 - level) / 2
    return dict(
        observables={
            key: dict(
                n_samples=len(values),
                empirical_quantiles=np.quantile(values, [tail, 1 - tail]).tolist(),
            )
            for key, values in series.items()
        },
        forward_product_rankings={key: ranking(rows) for key, rows in selections.items()},
        lattice_product_ranking=ranking(spatial) if spatial else None,
        lattice_uncertainty=_lattice_uncertainty(list(spatial_reports.values())),
    )


def _lattice_uncertainty(reports):
    if not reports:
        return None
    products = {}
    streams = [report for group in reports for report in group]
    declared_independent = all(report["independent_sample_streams"] for report in streams)
    seeds = [seed for report in streams for seed in report["events_by_replica"]]
    independent = declared_independent and all(report["events_by_replica"] for report in streams)
    independent = independent and len(seeds) == len(set(seeds))
    groups = [
        [report["selectivity"]["products"] for report in (group if independent else group[:1])]
        for group in reports
    ]
    for columns in zip(*(list(zip(*group, strict=True)) for group in groups), strict=True):
        name = columns[0][0]["reservoir"]
        if any(row["reservoir"] != name for group in columns for row in group):
            raise ValueError("lattice_sample_products_mismatch")
        estimates = [float(np.mean([row["fraction"] for row in group])) for group in columns]
        errors = [[row["standard_error"] for row in group] for group in columns]
        between = float(np.var(estimates, ddof=1)) if len(estimates) > 1 else None
        within = (
            float(np.mean([np.sum(np.square(group)) / len(group) ** 2 for group in errors]))
            if all(value is not None for group in errors for value in group)
            else None
        )
        adjusted = (
            max(0.0, between - within)
            if independent and between is not None and within is not None
            else None
        )
        products[name] = dict(
            variance_across_parameter_sample_estimates=between,
            mean_conditional_replica_estimator_variance=within,
            estimated_parameter_variance_after_mc_correction=adjusted,
            mc_correction_truncated_at_zero=bool(adjusted == 0 and between < within)
            if adjusted is not None
            else None,
        )
    return dict(
        distinct_completed_parameter_samples=len(reports),
        conditional_simulation_estimates=sum(map(len, groups)),
        independent_sample_streams=independent,
        stream_status=(
            "disjoint_seeds"
            if independent
            else "shared_or_missing_seeds"
            if declared_independent
            else "independence_not_requested"
        ),
        scope="descriptive_variance_of_net_selectivity_fractions",
        products=products,
    )
