"""Compare mean-field and spatial kinetics at matched activities and times."""

import math
from collections import Counter

import numpy as np

from .bridge_snapshot import _digest, _encode
from .lattice_kmc_products import paired_ratio_evidence
from .open_kinetics import net_product_selectivity, resolved_open_network, window_production


def _same(left, right):
    return math.isclose(left, right, abs_tol=1e-12, rel_tol=1e-10)


def bind_spatial(item, prediction):
    binding = item["spatial_from_task"]
    if set(binding) != {"task_id", "frame_ref", "site_particle_ids", "mapping_ref"}:
        raise ValueError("spatial_bridge_requires_explicit_frame_and_particle_mapping")
    source = prediction.get("md_source") or {}
    periodic = prediction.get("periodic_state") or {}
    frame = periodic.get("observation", {}).get("frame_ref")
    if (
        prediction.get("type") != "open_mass_action"
        or not source.get("input_identity_checked")
        or not source.get("joint_blocks")
        or not all(row["coordinates_verified"] for row in source["joint_blocks"])
        or not frame
        or binding["frame_ref"] != frame
        or not isinstance(binding["mapping_ref"], str)
        or not binding["mapping_ref"].strip()
    ):
        raise ValueError("spatial_bridge_requires_bound_MD_coordinates_and_periodic_frame")
    handoff = item["handoff"]
    if handoff.get("model") != "lattice_kmc":
        raise ValueError("spatial_bridge_requires_lattice_kmc_child")
    document = handoff["document"]
    context = document["network"]
    if set(context) != {"site_type_pools", "evidence_kind"}:
        raise ValueError("spatial_bridge_supplies_network_document_and_source")
    lattice = document["lattice"]
    if lattice["mode"] != "explicit" or lattice["source"] != frame:
        raise ValueError("spatial_bridge_requires_explicit_lattice_at_selected_frame")
    sites = lattice["sites"]
    particles = binding["site_particle_ids"]
    md = (source.get("replicas") or [source])[0]
    surface = {md["particle_ids"][i] for i in md["surface"]}
    if (
        len(sites) != len(particles)
        or {site["id"] for site in sites} != particles.keys()
        or any(type(i) is not int for i in particles.values())
        or len(set(particles.values())) != len(particles)
        or not set(particles.values()) <= surface
    ):
        raise ValueError("spatial_site_particle_mapping_mismatch")
    pool_counts = Counter(context["site_type_pools"][site["site_type"]] for site in sites)
    initial_counts = Counter(site["initial"] for site in sites)
    size = len(sites)
    if (
        not size
        or set(pool_counts) != prediction["pool_totals"].keys()
        or set(initial_counts) - prediction["initial"].keys()
        or any(
            not _same(initial_counts[name] / size, value)
            for name, value in prediction["initial"].items()
        )
        or any(
            not _same(pool_counts[name] / size, value)
            for name, value in prediction["pool_totals"].items()
        )
        or (
            document.get("tof_site_types") is not None
            and set(document["tof_site_types"]) != {site["site_type"] for site in sites}
        )
    ):
        raise ValueError("spatial_site_basis_or_initial_amount_mismatch")
    if any(rule["rate"]["mode"] != "open_network" for rule in document["rules"]):
        raise ValueError("spatial_bridge_requires_mapped_network_rates")
    if any(row.get("coverage_barrier") is not None for row in prediction["rates"]):
        raise ValueError("coverage_dependent_barrier_requires_explicit_spatial_interactions")
    start, end = document["equilibration_s"], document["end_time_s"]
    if not 0 <= start < end or not _same(end, prediction["time_s"]):
        raise ValueError("spatial_bridge_requires_matching_time_window")
    window, resolution = window_production(prediction, start)
    products = prediction["local_activity"]["products"]
    network = resolved_open_network(prediction)
    mapped = dict(document, network=dict(context, document=network, source=binding["mapping_ref"]))
    evidence = dict(
        particle_ids=particles,
        frame_ref=frame,
        mapping_ref=binding["mapping_ref"],
        window_s=[start, end],
        mean_field_flux_per_site_s=window,
        site_count=size,
        spatial_design_sha256=_digest(
            _encode({key: document[key] for key in sorted(document) if key != "seeds"})
        ),
        products=products,
        mean_field_window_selectivity=net_product_selectivity(window, products, resolution),
        joint_exposure=prediction["joint_exposure_observation"],
        md_profile_refs=[
            dict(seed=row.get("seed"), profile_sha256=row["profile_sha256"])
            for row in (source.get("replicas") or [source])
        ],
        periodic_outcar_sha256=periodic["observation"]["outcar_sha256"],
        neb_qualifications={
            row["ts"]: row["neb_evidence"]["qualification_id"]
            for row in prediction["rates"]
            if "neb_evidence" in row
        },
        mean_field_sampling_uncertainty=next(
            (
                row
                for row in prediction.get("uncertainty", {}).get("time_window_production_sem", [])
                if _same(row["start_s"], start) and _same(row["end_s"], end)
            ),
            None,
        ),
    )
    if "fit_evidence" in prediction:
        evidence["mean_field_fit_evidence"] = prediction["fit_evidence"]
        uncertainty = prediction["fit_evidence"].get("forward_uncertainty", {})
        evidence["mean_field_fit_window_uncertainty"] = next(
            (
                row
                for row in uncertainty.get("production_windows", [])
                if row["window_s"] == [start, end]
            ),
            None,
        )
        evidence["fit_reference_neb_qualifications"] = {
            row["ts"]: row["fit_reference_neb_evidence"]["qualification_id"]
            for row in prediction["rates"]
            if "fit_reference_neb_evidence" in row
        }
    if "aimd_evidence" in prediction:
        evidence["aimd_evidence"] = prediction["aimd_evidence"]
    return dict(handoff, document=mapped), evidence


def compare_spatial(result, evidence):
    production = result["windows"]["production"]
    if production["replica_count"] != len(result["replicas"]):
        raise ValueError("spatial_bridge_requires_completed_window")
    spatial = {row["reservoir"]: row["tof_per_site_s"] for row in production["reservoir_fluxes"]}
    mean = evidence["mean_field_flux_per_site_s"]
    products = evidence["products"]
    for name in products:
        if name not in spatial or name not in mean:
            raise ValueError("spatial_bridge_requires_matching_reservoir_products")
    spatial_mean = {name: spatial[name]["mean"] for name in products}
    fit_window = evidence.get("mean_field_fit_window_uncertainty")
    interval_comparison = {}
    if fit_window:
        for name in products:
            kmc_interval = spatial[name].get("ci95")
            if kmc_interval is None:
                interval_comparison[name] = "insufficient_spatial_sampling"
            else:
                low, high = fit_window["production_per_site_s"][name]
                interval_comparison[name] = (
                    "disjoint" if high < kmc_interval[0] or kmc_interval[1] < low else "overlap"
                )
    return dict(
        evidence,
        kmc_flux_per_site_s={name: spatial[name] for name in products},
        kmc_minus_mkm_per_site_s={name: spatial_mean[name] - mean[name] for name in products},
        kmc_window_selectivity=net_product_selectivity(
            spatial_mean, products, dict.fromkeys(products, 0.0)
        ),
        marginal_interval_comparison=interval_comparison,
        difference_uncertainty={
            "status": "joint_covariance_unavailable",
            "standard_error": None,
            "ci95": None,
        },
    )


def compare_bootstrap_conditions(parents):
    """Aggregate paired forward predictions and completed kMC draws per condition."""
    groups = {}
    for key, result in parents.items():
        comparison = result["mean_field_comparison"]
        fit = comparison["mean_field_fit_evidence"]
        index = fit["bootstrap_index"]
        condition = fit["condition_id"]
        signature = (
            fit["problem_sha256"],
            fit["task_id"],
            comparison["spatial_design_sha256"],
            comparison["frame_ref"],
            comparison["particle_ids"],
            comparison["mapping_ref"],
            comparison["window_s"],
            comparison["products"],
        )
        seeds = {replica["seed"] for replica in result["replicas"]}
        products = comparison["products"]
        means = comparison["kmc_flux_per_site_s"]
        errors = [means[name]["standard_error"] for name in products]
        if len(seeds) < 2 or any(value is None for value in errors):
            raise ValueError("paired_spatial_draw_requires_completed_independent_replica_outputs")
        group = groups.setdefault(condition, (signature, {}, set()))
        _, draws, used = group
        if signature != group[0] or index in draws or seeds & used:
            raise ValueError("paired_spatial_draw_condition_design_index_or_seed_mismatch")
        draws[index] = (
            key,
            [comparison["mean_field_flux_per_site_s"][name] for name in products],
            [means[name]["mean"] for name in products],
            errors,
        )
        used.update(seeds)

    reports = {}
    for condition, (signature, draws, _) in groups.items():
        if len(draws) < 3:
            raise ValueError("paired_spatial_condition_requires_three_distinct_draws")
        ids, mean, spatial, errors = zip(*[draws[i] for i in sorted(draws)], strict=True)
        mean, spatial, errors = map(np.asarray, (mean, spatial, errors))
        products = signature[-1]
        delta = spatial - mean
        spread = delta.var(axis=0, ddof=1)
        simulation = np.mean(errors**2, axis=0)
        selection = net_product_selectivity(
            dict(zip(products, spatial.mean(0), strict=True)),
            products,
            dict.fromkeys(products, 0.0),
        )
        ratio = selection["values"]
        reports[condition] = dict(
            draw_indices=sorted(draws),
            spatial_task_ids=ids,
            window_s=signature[-2],
            products=products,
            mean_field_and_spatial_sample_covariance=np.cov(
                np.column_stack((mean, spatial)).T, ddof=1
            ).tolist(),
            difference_mean_per_site_s=delta.mean(0).tolist(),
            difference_between_draw_variance=spread.tolist(),
            mean_conditional_simulation_variance=simulation.tolist(),
            estimated_parameter_variance=[
                float(between - within) if between > within else None
                for between, within in zip(spread, simulation, strict=True)
            ],
            kmc_selectivity=selection,
            paired_flux_uncertainty=paired_ratio_evidence(
                spatial.tolist(), [1.0] * len(products), list(ratio.values()) if ratio else None
            ),
        )
    return dict(
        kind="prediction",
        type="paired_spatial_bootstrap",
        conditions=reports,
        variance_scope="paired_draw_and_conditional_simulation_at_fixed_activity",
    )
