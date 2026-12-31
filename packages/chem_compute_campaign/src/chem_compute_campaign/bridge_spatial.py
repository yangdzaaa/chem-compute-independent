"""Compare mean-field and spatial kinetics at matched activities and times."""

import math
from collections import Counter
from typing import Any

import numpy as np

from .bridge_snapshot import _digest, _encode
from .lattice_kmc_products import paired_ratio_evidence
from .open_kinetics import net_product_selectivity, resolved_open_network, window_production


def _same(left, right):
    return math.isclose(left, right, abs_tol=1e-12, rel_tol=1e-10)


def _spatial_network(prediction: dict[str, Any]) -> dict[str, Any]:
    """Carry the physical electrode inputs through the standard kMC mapper once."""
    document = resolved_open_network(prediction)
    binding: dict[str, Any] = dict(document=document)
    if "che" in prediction or "potential_response" in prediction:
        from .kinetic_conditions import Conditions, PotentialResponse

        key, model = ("che", Conditions) if "che" in prediction else ("potential_response", PotentialResponse)
        evidence = prediction[key]
        # Restore only overwritten terms from the original input. Do not
        # subtract a rounded shift or reapply CHE to resolved energies.
        base = evidence.get("unshifted")
        if not base:
            raise ValueError("refresh_electrode_parent_for_unshifted_inputs")
        document["sample_times_s"] = base["sample_times_s"]
        for name, energy in base["species_g_ev"].items():
            document["species"][name] = dict(document["species"][name], g_ev=energy)
        barriers = base["forward_barriers_ev"]
        for step in document["steps"]:
            if step["ts"] in barriers:
                step["forward_barrier_ev"] = barriers[step["ts"]]
        binding[key] = {name: evidence[name] for name in model.model_fields}
    return binding


def _recorded_condition(
    page: dict[str, Any], index: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A spatial comparison needs integrated yields, not just endpoint fluxes."""
    if type(index) is not int or page.get("type") != "open_condition_sweep":
        raise ValueError("spatial_condition_requires_recorded_grid_index")
    row = next((r for r in page["conditions"] if r["index"] == index), None)
    if not row:
        raise ValueError("spatial_condition_not_on_recorded_page")
    if row["status"] != "evaluated":
        raise ValueError("spatial_condition_failed")
    prediction = row["prediction"]
    if "yield_per_site" not in prediction or "history" not in prediction:
        raise ValueError("spatial_condition_requires_full_window_history")
    # Do not lose outer source evidence and accidentally accept a synthetic
    # lattice for a frame-bound network.
    bound = {key: page[key] for key in ("periodic_state", "md_source") if key in page}
    condition = {
        key: row[key] for key in (
            "temperature_k", "temperature_evidence", "potential_v", "potential_scale", "ph", "reservoir",
        ) if key in row
    }
    condition.update(grid_sha256=page["grid_sha256"], condition_index=index)
    return dict(prediction, **bound), condition


def bind_spatial(item, prediction):
    binding = item["spatial_from_task"]
    condition = None
    if "condition_index" in binding:
        binding = dict(binding)
        prediction, condition = _recorded_condition(prediction, binding.pop("condition_index"))
    source = prediction.get("md_source") or {}
    periodic = prediction.get("periodic_state") or {}
    frame = periodic.get("observation", {}).get("frame_ref")
    mapping = binding.get("mapping_ref")
    if (
        prediction.get("type") != "open_mass_action"
        or not isinstance(mapping, str)
        or not mapping.strip()
    ):
        raise ValueError("spatial_bridge_requires_open_prediction_and_mapping_ref")
    handoff = item["handoff"]
    if handoff.get("model") != "lattice_kmc":
        raise ValueError("spatial_bridge_requires_lattice_kmc_child")
    document = handoff["document"]
    context = document["network"]
    if set(context) != {"site_type_pools", "evidence_kind"}:
        raise ValueError("spatial_bridge_supplies_network_document_and_source")
    lattice = document["lattice"]
    if lattice["mode"] != "explicit":
        raise ValueError("spatial_bridge_requires_explicit_lattice")
    sites = lattice["sites"]
    binding_keys = binding.keys() - {"film_replay"}
    if binding_keys == {"task_id", "mapping_ref", "products"}:
        products = binding["products"]
        if (
            source
            or periodic
            or context["evidence_kind"] != "synthetic"
            or lattice["source"] != mapping
            or not isinstance(products, list)
            or not products
            or not all(
                isinstance(name, str) and name in prediction["reservoir_activities"]
                for name in products
            )
            or len(set(products)) != len(products)
        ):
            raise ValueError(
                "synthetic_spatial_mapping_requires_explicit_lattice_and_reservoir_products"
            )
        particles = {}
    else:
        if binding_keys != {"task_id", "frame_ref", "site_particle_ids", "mapping_ref"}:
            raise ValueError("spatial_bridge_requires_explicit_frame_and_particle_mapping")
        if (
            not source.get("input_identity_checked")
            or not source.get("joint_blocks")
            or not all(row["coordinates_verified"] for row in source["joint_blocks"])
            or not frame
            or binding["frame_ref"] != frame
        ):
            raise ValueError("spatial_bridge_requires_bound_MD_coordinates_and_periodic_frame")
        if lattice["source"] != frame:
            raise ValueError("spatial_bridge_requires_explicit_lattice_at_selected_frame")
        particles = binding["site_particle_ids"]
        md = (source.get("replicas") or [source])[0]
        surface = {md["particle_ids"][i] for i in md["surface"]} & set(periodic["particle_ids"])
        if (
            len(sites) != len(particles)
            or {site["id"] for site in sites} != particles.keys()
            or any(type(i) is not int for i in particles.values())
            or len(set(particles.values())) != len(particles)
            or not set(particles.values()) <= surface
        ):
            raise ValueError("spatial_site_particle_mapping_mismatch")
        products = prediction["local_activity"]["products"]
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
    if not 0 <= start < end or end != prediction["time_s"]:
        raise ValueError("spatial_bridge_requires_matching_time_window")
    window, resolution = window_production(prediction, start)
    film_replay = None
    if "film_replay" in binding:
        from .bridge_film import bind_film_replay

        network, film_replay = bind_film_replay(
            prediction, binding["film_replay"], context, mapping
        )
    else:
        network = dict(context, **_spatial_network(prediction), source=mapping)
    mapped = dict(document, network=network)
    activities = prediction["reservoir_activities"]
    reaction_conditions = {
        row["ts"]: dict(
            temperature_k=row["temperature_k"],
            reference_state=row["reference_state"],
            reaction_enthalpy_status=row["reaction_enthalpy_status"],
            reaction_enthalpy_kj_mol=row.get("reaction_enthalpy_kj_mol"),
            **{
                key: {name: activities[name] for name in row[side] if name in activities}
                for key, side in (
                    ("reactant_activities", "reactants"),
                    ("product_activities", "products"),
                )
            },
        )
        for row in prediction["rates"]
        if "reaction_enthalpy_status" in row
    }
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
        joint_exposure=prediction.get("joint_exposure_observation"),
        md_profile_refs=[
            dict(seed=row.get("seed"), profile_sha256=row["profile_sha256"])
            for row in ((source.get("replicas") or [source]) if source else [])
        ],
        periodic_outcar_sha256=periodic["observation"]["outcar_sha256"] if periodic else None,
        neb_qualifications={
            row["ts"]: row["neb_evidence"]["qualification_id"]
            for row in prediction["rates"]
            if "neb_evidence" in row
        },
        mean_field_sampling_uncertainty=next(
            (
                row
                for row in prediction.get("uncertainty", {}).get("time_window_production_sem", [])
                if row["start_s"] == start and row["end_s"] == end
            ),
            None,
        ),
    )
    if condition is not None:
        evidence["condition"] = condition
        evidence["spatial_design_sha256"] = _digest(
            _encode([evidence["spatial_design_sha256"], condition], sort_keys=True)
        )
    if not source:
        evidence["geometry_basis"] = "caller_synthetic_sites"
    if film_replay is not None:
        evidence["film_replay"] = film_replay
        evidence["spatial_design_sha256"] = _digest(
            _encode(
                [
                    evidence["spatial_design_sha256"],
                    film_replay["stage_end_times_s"],
                    network["potential_response"],
                ],
                sort_keys=True,
            )
        )
    if reaction_conditions:
        evidence["reaction_enthalpy_conditions"] = reaction_conditions
    if molecular := prediction.get("molecular_thermal"):
        evidence["molecular_source"] = {
            key: molecular[key] for key in ("analysis_id", "sha256", "conditions", "alignment_ref")
        }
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
    if "mlp_trajectory" in source:
        evidence["mlp_trajectory"] = source["mlp_trajectory"]
    if isinstance(handoff.get("options"), dict) and handoff["options"].get("detail") == "compact":
        from .lattice_kmc import Options

        options = Options.model_validate(handoff["options"])
        options._comparison_products = tuple(products)
        options._bootstrap_exposure = "bootstrap_index" in prediction.get("fit_evidence", {})
        handoff = dict(handoff, options=options)
    return dict(handoff, document=mapped), evidence


def compare_spatial(result, evidence):
    production = result["windows"]["production"]
    if production["replica_count"] != len(result["replicas"]):
        raise ValueError("spatial_bridge_requires_completed_window")
    spatial = {row["reservoir"]: row["tof_per_site_s"] for row in production["reservoir_fluxes"]}
    exposure = production.get("event_exposure")
    if "row_limit" in result:
        # Bootstrap draws retain the tracked rules for the first-passage reducer;
        # the presentation page still uses the requested bounds.
        if exposure and "bootstrap_index" in evidence.get("mean_field_fit_evidence", {}):
            start = result["row_offset"]
            production["event_exposure"] = exposure[start:start + result["row_limit"]]
        available = production["row_counts"]["reservoir_fluxes"] - result["row_offset"]
        visible = max(0, min(result["row_limit"], available))
        del production["reservoir_fluxes"][visible:]
    mean = evidence["mean_field_flux_per_site_s"]
    products = evidence["products"]
    for name in products:
        if name not in spatial or name not in mean:
            raise ValueError("spatial_bridge_requires_matching_reservoir_products")
    spatial_mean = {name: spatial[name]["mean"] for name in products}
    samples = []
    for replica in result["replicas"]:
        rows = replica.get("windows", {}).get("production", {}).get("reservoir_fluxes")
        if rows is None:
            break
        flux = {row["reservoir"]: row["tof_per_site_s"]["mean"] for row in rows}
        if set(products) - flux.keys():
            break
        samples.append([flux[name] for name in products])
    simulation_covariance = None
    ratio_evidence = None
    selection = net_product_selectivity(spatial_mean, products, dict.fromkeys(products, 0.0))
    if 2 <= len(samples) == len(result["replicas"]):
        simulation_covariance = (
            np.atleast_2d(np.cov(np.asarray(samples).T, ddof=1)) / len(samples)
        ).tolist()
        if selection["values"] is not None:
            ratio_evidence = paired_ratio_evidence(
                samples, [1.0] * len(products), selection["values"].values()
            )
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
        kmc_simulation_mean_covariance_per_site_s2=simulation_covariance,
        kmc_window_selectivity=dict(
            selection,
            conditional_simulation_ratio_evidence=(
                dict(zip(products, ratio_evidence, strict=True))
                if ratio_evidence is not None
                else None
            ),
            conditional_simulation_covariance=(
                _selectivity_covariance(selection, ratio_evidence, simulation_covariance, None)[
                    "conditional_simulation_covariance"
                ]
                if ratio_evidence is not None
                else None
            ),
        ),
        **({"kmc_event_exposure": exposure} if exposure is not None else {}),
        **(
            {
                "kmc_competition": {
                    key: value
                    for key, value in production["competition"].items()
                    if key != "replicas"
                }
            }
            if "competition" in production
            else {}
        ),
        marginal_interval_comparison=interval_comparison,
        difference_uncertainty={
            "status": "joint_covariance_unavailable",
            "standard_error": None,
            "ci95": None,
        },
    )


def compare_bootstrap_conditions(parents, options=None):
    """Aggregate paired forward predictions and completed kMC draws per condition."""
    options = {} if options is None else options
    if not isinstance(options, dict) or options.keys() - {
        "group_by_design",
        "first_passage_rules",
        "contrast_designs",
        "competition_channels",
        "joint_simulation_covariance",
    }:
        raise ValueError("invalid_spatial_bootstrap_options")
    by_design = options.get("group_by_design", False)
    contrast = options.get("contrast_designs", False)
    rules = options.get("first_passage_rules", [])
    channels = options.get("competition_channels", [])
    joint_simulation = options.get("joint_simulation_covariance", False)
    if (
        type(by_design) is not bool
        or type(contrast) is not bool
        or type(joint_simulation) is not bool
        or (contrast and not by_design)
        or any(
            not isinstance(names, list)
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
            for names in (rules, channels)
        )
    ):
        raise ValueError("invalid_spatial_bootstrap_options")
    groups = {}
    condition_sources = {}
    condition_seeds = {}
    competition_designs = {}
    for key, result in parents.items():
        comparison = result["mean_field_comparison"]
        fit = comparison["mean_field_fit_evidence"]
        index = fit["bootstrap_index"]
        condition = fit["condition_id"]
        design = comparison["spatial_design_sha256"]
        source = fit["problem_sha256"], fit["task_id"], fit.get("experiment_design")
        if condition_sources.setdefault(condition, source) != source:
            raise ValueError("paired_spatial_draw_condition_design_index_or_seed_mismatch")
        signature = (
            fit["problem_sha256"],
            fit["task_id"],
            comparison["spatial_design_sha256"],
            comparison["frame_ref"],
            comparison["particle_ids"],
            comparison["mapping_ref"],
            comparison.get("site_count"),
            comparison["window_s"],
            comparison["products"],
        )
        seeds = {replica["seed"] for replica in result["replicas"]}
        products = comparison["products"]
        means = comparison["kmc_flux_per_site_s"]
        errors = [means[name]["standard_error"] for name in products]
        if len(seeds) < 2 or any(value is None for value in errors):
            raise ValueError("paired_spatial_draw_requires_completed_independent_replica_outputs")
        group = groups.setdefault((condition, design if by_design else None), (signature, {}))
        _, draws = group
        used = condition_seeds.setdefault(condition, set())
        if signature != group[0] or index in draws or seeds & used:
            raise ValueError("paired_spatial_draw_condition_design_index_or_seed_mismatch")
        exposure = {row["rule_id"]: row for row in comparison.get("kmc_event_exposure", [])}
        if set(rules) - exposure.keys():
            raise ValueError("paired_spatial_first_passage_requires_tracked_rules")
        competition = None
        if channels:
            observed = comparison.get("kmc_competition") or {}
            entries = {row["id"]: row for row in observed.get("channels", [])}
            if observed.get("status") != "complete" or set(channels) - entries.keys():
                raise ValueError("paired_spatial_competition_requires_completed_named_channels")
            competition_signature = (
                observed["origin"],
                observed["start_s"],
                observed["end_s"],
                "nonabsorbed_start" in observed,
                sorted(
                    (name, [(path["rule_id"], path["direction"]) for path in row["paths"]])
                    for name, row in entries.items()
                ),
            )
            group_key = condition if contrast else (condition, design)
            if (
                competition_designs.setdefault(group_key, competition_signature)
                != competition_signature
            ):
                raise ValueError("paired_spatial_competition_definition_mismatch")
            competition = dict(
                origin=observed["origin"],
                outcomes=observed["outcomes"],
                risk_set_at_start=observed["risk_set_at_start"],
                channels={name: entries[name] for name in channels},
            )
            if "nonabsorbed_start" in observed:
                competition["nonabsorbed_start"] = observed["nonabsorbed_start"]
        draws[index] = (
            key,
            [comparison["mean_field_flux_per_site_s"][name] for name in products],
            [means[name]["mean"] for name in products],
            errors,
            {rule: exposure[rule] for rule in rules},
            competition,
            comparison.get("kmc_simulation_mean_covariance_per_site_s2"),
        )
        used.update(seeds)

    reports = {}
    comparables = {}
    for (condition, design), (signature, draws) in groups.items():
        if len(draws) < 3:
            raise ValueError("paired_spatial_condition_requires_three_distinct_draws")
        ids, mean, spatial, errors, exposure, competition, conditional_cov = zip(
            *[draws[i] for i in sorted(draws)], strict=True
        )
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
        report = dict(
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
        if rules:
            report["first_passage_by_draw"] = [
                {"draw_index": index, "rules": rows}
                for index, rows in zip(sorted(draws), exposure, strict=True)
            ]
        if channels:
            report["competition_by_draw"] = [
                dict(draw_index=index, **row)
                for index, row in zip(sorted(draws), competition, strict=True)
            ]
        if joint_simulation:
            if any(value is None for value in conditional_cov):
                report["joint_variance"] = dict(status="requires_paired_replica_fluxes")
            else:
                noise_covariance = np.asarray(conditional_cov).mean(0)
                observed, remainder = _noise_adjusted_covariance(delta, noise_covariance)
                spatial_observed, spatial_remainder = _noise_adjusted_covariance(
                    spatial, noise_covariance
                )
                report["joint_variance"] = dict(
                    status="estimated"
                    if remainder is not None
                    else "unresolved_below_simulation_noise",
                    scope="between_parameter_draws",
                    observed_difference_covariance_per_site_s2=observed.tolist(),
                    conditional_simulation_covariance_per_site_s2=noise_covariance.tolist(),
                    estimated_parameter_covariance_per_site_s2=remainder.tolist()
                    if remainder is not None
                    else None,
                    observed_spatial_flux_covariance_per_site_s2=spatial_observed.tolist(),
                    spatial_flux_parameter_covariance_per_site_s2=spatial_remainder.tolist()
                    if spatial_remainder is not None
                    else None,
                    selectivity=_selectivity_covariance(
                        selection,
                        report["paired_flux_uncertainty"],
                        noise_covariance,
                        spatial_remainder,
                    ),
                )
        if by_design:
            report["site_count"] = signature[-3]
            reports.setdefault(condition, {})[design] = report
            if contrast:
                comparables.setdefault(condition, {})[design] = (
                    signature[-3:],
                    tuple(sorted(draws)),
                    mean,
                    spatial,
                    errors,
                    conditional_cov if joint_simulation else None,
                )
        else:
            reports[condition] = report
    return dict(
        kind="prediction",
        type="paired_spatial_bootstrap",
        conditions=reports,
        variance_scope="paired_draw_and_conditional_simulation_at_fixed_activity",
        **({"grouping": "condition_and_spatial_design"} if by_design else {}),
        **({"design_contrasts": _contrast_designs(comparables)} if contrast else {}),
    )


def _noise_adjusted_covariance(rows, noise):
    observed = np.atleast_2d(np.cov(rows.T, ddof=1))
    remainder = observed - noise
    scale = max(np.abs(observed).max(), np.abs(noise).max())
    eigenvalues, vectors = np.linalg.eigh(remainder)
    if eigenvalues[0] < -scale * 1e-10:
        return observed, None
    if eigenvalues[0] < 0:
        remainder = (vectors * eigenvalues.clip(min=0.0)) @ vectors.T
    return observed, remainder


def _selectivity_gradient(selection):
    shares = np.array(list(selection["values"].values()))
    return (np.eye(len(shares)) - shares[:, None]) / selection["denominator_per_site_s"]


def _selectivity_covariance(selection, ratios, noise, parameter):
    if not ratios or any(row["status"] != "bounded" for row in ratios):
        return dict(
            status="unresolved_selectivity_denominator",
            conditional_simulation_covariance=None,
            parameter_covariance=None,
        )
    gradient = _selectivity_gradient(selection)
    return dict(
        status="first_order_at_mean_product_flux",
        conditional_simulation_covariance=(gradient @ noise @ gradient.T).tolist(),
        parameter_covariance=(gradient @ parameter @ gradient.T).tolist()
        if parameter is not None
        else None,
    )


def _contrast_designs(groups):
    from itertools import combinations

    result = {}
    for condition, designs in groups.items():
        if not 2 <= len(designs) <= 8:
            raise ValueError("design_contrast_requires_two_to_eight_designs")
        rows = []
        result[condition] = rows
        for before, after in combinations(sorted(designs), 2):
            (sites_a, window, products), indices, mkm, a, err_a, cov_a = designs[before]
            (sites_b, other_window, other_products), other_indices, other_mkm, b, err_b, cov_b = (
                designs[after]
            )
            if (
                not sites_a
                or not sites_b
                or window != other_window
                or products != other_products
                or indices != other_indices
                or not np.array_equal(mkm, other_mkm)
            ):
                raise ValueError("design_contrast_requires_identical_draws_products_MKM_and_window")
            delta = b - a
            conditional_var = np.mean(err_a**2 + err_b**2, axis=0)
            observed_var = delta.var(0, ddof=1)
            joint = {}
            if cov_a is not None and cov_b is not None:
                if any(covariance is None for covariance in (*cov_a, *cov_b)):
                    joint = {"joint_variance": dict(status="requires_paired_replica_fluxes")}
                else:
                    noise_a, noise_b = np.asarray(cov_a).mean(0), np.asarray(cov_b).mean(0)
                    conditional = noise_a + noise_b
                    _, remainder = _noise_adjusted_covariance(delta, conditional)
                    joint = {
                        "joint_variance": dict(
                            status="estimated"
                            if remainder is not None
                            else "unresolved_below_simulation_noise",
                            conditional_simulation_covariance_per_site_s2=conditional.tolist(),
                            estimated_parameter_covariance_per_site_s2=remainder.tolist()
                            if remainder is not None
                            else None,
                            selectivity=_contrast_selectivity(a, b, products, noise_a, noise_b),
                        )
                    }
            rows.append(
                dict(
                    designs=[before, after],
                    site_counts=[sites_a, sites_b],
                    draw_indices=list(indices),
                    window_s=window,
                    products=products,
                    mean_delta_per_site_s=delta.mean(0).tolist(),
                    paired_draw_covariance_per_site_s2=np.atleast_2d(
                        np.cov(delta.T, ddof=1)
                    ).tolist(),
                    observed_draw_variance_per_site_s2=observed_var.tolist(),
                    mean_conditional_simulation_variance_per_site_s2=conditional_var.tolist(),
                    estimated_parameter_variance_per_site_s2=[
                        float(v - noise) if v > noise else None
                        for v, noise in zip(observed_var, conditional_var, strict=True)
                    ],
                    inference="descriptive_paired_draws_disjoint_simulation_streams",
                    **joint,
                )
            )
    return result


def _contrast_selectivity(a, b, products, noise_a, noise_b):
    selections = [
        net_product_selectivity(
            dict(zip(products, values.mean(0), strict=True)), products, dict.fromkeys(products, 0.0)
        )
        for values in (a, b)
    ]
    for values, selection in zip((a, b), selections, strict=True):
        shares = selection["values"]
        ratios = paired_ratio_evidence(
            values, [1.0] * len(products), shares.values() if shares is not None else None
        )
        if not ratios or any(row["status"] != "bounded" for row in ratios):
            return dict(status="unresolved_selectivity_denominator")
    grad_a, grad_b = map(_selectivity_gradient, selections)
    noise = grad_a @ noise_a @ grad_a.T + grad_b @ noise_b @ grad_b.T
    paired_rows = (b - b.mean(0)) @ grad_b.T - (a - a.mean(0)) @ grad_a.T
    observed, remainder = _noise_adjusted_covariance(paired_rows, noise)
    return dict(
        status="estimated" if remainder is not None else "unresolved_below_simulation_noise",
        basis="difference_of_ratios_at_mean_product_flux",
        difference={
            product: selections[1]["values"][product] - selections[0]["values"][product]
            for product in products
        },
        observed_covariance=observed.tolist(),
        conditional_simulation_covariance=noise.tolist(),
        estimated_parameter_covariance=remainder.tolist() if remainder is not None else None,
    )
