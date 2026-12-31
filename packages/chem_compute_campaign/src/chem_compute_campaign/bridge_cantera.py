"""Cross-check an observed mean-field trajectory on the mapped Cantera backend."""

from typing import Any

from .open_kinetics import net_product_selectivity, resolved_open_network


def _grid_point(
    source: dict[str, Any], page: dict[str, Any], index: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    from .kinetic_sweep import _temperature_document, prepare_sweep

    if type(index) is not int or page.get("type") != "open_condition_sweep":
        raise ValueError("cantera_condition_requires_recorded_grid_index")
    row = next((r for r in page["conditions"] if r["index"] == index), None)
    if not row or row["status"] != "evaluated":
        raise ValueError("cantera_condition_not_on_recorded_page" if not row else "cantera_condition_failed")
    if row["potential_v"] is not None or row["ph"] is not None:
        raise ValueError("cantera_mapping_does_not_support_electrochemical_conditions: use model=open")
    context = dict(
        grid_sha256=page["grid_sha256"], condition_index=index,
        temperature_evidence=row["temperature_evidence"], normalization=page["normalization"],
    )
    for key in ("barrier_hypothesis", "control_source"):
        if key in page:
            context[key] = page[key]
    observed = row["prediction"]
    if "reservoir" not in row and observed.get("type") == "open_mass_action":
        return resolved_open_network(observed, preserve_pressures=True), observed, context

    # Summary rows omit the reaction document. Rebuild it only from the
    # exact input grid, not from a convenient baseline at another temperature.
    if "periodic_state" in source:
        from .bridge_snapshot import same_input
        from .periodic_handoff import _bind_signed_state

        document = dict(source)
        binding = document.pop("periodic_state")
        if "free_energy" not in binding:
            raise ValueError("cantera_condition_requires_recorded_free_energy_table")
        source, mapped = _bind_signed_state(document, binding)
        if not same_input(mapped, page.get("periodic_state")):
            raise ValueError("cantera_condition_periodic_binding_mismatch")
        context.update(periodic_species=mapped["species"], periodic_system_ref=mapped["system_ref"])
    cfg, base, identity, channels = prepare_sweep(source)
    if identity != page["grid_sha256"]:
        raise ValueError("cantera_condition_grid_mismatch")
    cases = cfg.condition_sweep.temperatures
    case = next((c for c in cases if c.temperature_k == row["temperature_k"]), None)
    if cases and case is None:
        raise ValueError("cantera_condition_temperature_mismatch")
    network, _ = _temperature_document(base, case, channels)
    network.pop("steady_review", None)
    if "history" in observed:
        network["sample_times_s"] = [sample["time_s"] for sample in observed["history"]]
    if "reservoir" in row:
        context["reservoir"] = row["reservoir"]
        context["pressure_basis"] = "ideal_gas_control_activity_times_original_standard_pressure"
        for name, activity in row["reservoir"]["activities"].items():
            gas = network["species"][name]
            if gas.get("pressure_bar") is None or gas.get("standard_pressure_bar") is None:
                raise ValueError("cantera_mapping_requires_explicit_ideal_gas_pressure_and_standard")
            gas["pressure_bar"] = activity * gas["standard_pressure_bar"]
    return network, observed, context


def bind_cantera(
    handoff: dict[str, Any], parent: dict[str, Any], source: dict[str, Any], link: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Bind the effective solver input, not a second nominal copy of the reaction network."""
    if set(handoff) != {"cantera_mapped"} or "network" in handoff["cantera_mapped"]:
        raise ValueError("provide_one_cantera_network_source")
    if {"che", "potential_response", "potential_protocol"} & parent.keys():
        raise ValueError("cantera_mapping_does_not_support_electrochemical_conditions: use model=open")
    if "condition_index" in link:
        network, parent, context = _grid_point(source, parent, link["condition_index"])
    else:
        network = resolved_open_network(parent, preserve_pressures=True)
        context = dict(normalization=parent["normalization"])
    options = dict(handoff["cantera_mapped"], network=network)
    reviewed = parent.get("steady_review", {}).get("selectivity")
    if reviewed and "selectivity_products" not in options:
        options["selectivity_products"] = list(reviewed)
    return {"cantera_mapped": options}, parent, context


def _steady_comparison(
    review: dict[str, Any], native: dict[str, Any], network: dict[str, Any],
) -> dict[str, Any]:
    """Compare only matched stationary paired shifts, not finite-time flux slopes."""
    from .kinetic_sweep import RATE_CONTROL, SELECTIVITY_CONTROL, recorded_controls

    sensitivity = native["sensitivity"]
    steady = sensitivity.get("steady_control", {})
    ts, shift = sensitivity["transition_state"], sensitivity["shift_ev"]
    probe = review.get("control_probe", {})
    output: dict[str, Any] = dict(
        status="unavailable", transition_state=ts, shift_ev=shift, temperature_k=native["temperature_k"],
        parent_review=review["status"], cantera_window=steady.get("status"),
        difference_convention="cantera_minus_parent",
    )
    if review.get("control_unavailable") or review["status"] != "consistent_sampled_endpoints":
        return dict(output, reason=review.get("control_unavailable", "parent_review_unresolved"))
    if steady.get("status") != "sampled_window_stationary":
        return dict(output, reason=steady.get("reason") or sensitivity.get("reason") or "no_native_steady_control")
    target = next((step for step in network["steps"] if step["ts"] == ts), None)
    channel = probe.get("channels", {}).get(ts, {})
    if (not target or target["temperature_k"] != native["temperature_k"]
            or channel.get("forward_barrier_ev") != target["forward_barrier_ev"]
            or sensitivity.get("method") != "paired_transition_state_energy_central_difference"
            or probe.get("parameter") != "paired_transition_state_shift_at_fixed_state_energies"
            or probe.get("step_ev") != shift or review.get("step_ev") != shift):
        return dict(output, reason="paired_shift_or_reference_not_matched")
    rates = recorded_controls(review, RATE_CONTROL)
    fractions = recorded_controls(review, SELECTIVITY_CONTROL)
    same_products = set(review.get("selectivity", {})) == set(steady["products"])
    pairs: dict[str, Any] = {}
    for name, row in steady["products"].items():
        rate = rates.get(name, {}).get(ts)
        if row["status"] != "evaluated" or rate is None:
            continue
        pairs[name] = dict(parent_rate_control=rate, rate_control_difference=row["rate_control"] - rate)
        fraction = fractions.get(name, {}).get(ts)
        if same_products and fraction is not None:
            pairs[name].update(parent_selectivity_control=fraction,
                               selectivity_control_difference=row["selectivity_control"] - fraction)
    if not pairs:
        return dict(output, reason="no_common_resolved_product")
    return dict(output, status="compared", dimensionless=True, products=pairs)


def compare_parent(
    task_id: str, digest: str, parent: dict[str, Any], native: dict[str, Any],
    mapped: dict[str, Any], context: dict[str, Any],
) -> dict[str, Any]:
    """Use the actual source samples as a separate check from the adapter's internal rerun."""
    network = mapped["network"]
    history = {row["time_s"]: row for row in parent.get("history", [])}
    coverage = parent["coverage"]
    rates = parent["reservoir_production_per_site_s"]
    endpoint = native["endpoint"]
    step = network["steps"][0]
    comparison = dict(
        **context, comparison_scope="recorded_history" if history else "recorded_endpoint",
        task_id=task_id, parent_sha256=digest, method_profile=step["method_profile"],
        reference_state=step["reference_state"],
        gas_partial_pressures_bar={name: network["species"][name]["pressure_bar"] for name in rates},
        difference_convention="cantera_minus_parent",
        coverage_difference={k: endpoint["coverage"][k] - v for k, v in coverage.items()},
        net_flux_difference_per_site_s={
            k: endpoint["reservoir_production_per_site_s"][k] - v for k, v in rates.items()
        },
    )
    if history:
        history[network["time_s"]] = dict(coverage=coverage, production_per_site_s=rates)
        if sorted(history) != [row["time_s"] for row in native["history"]]:
            raise ValueError("cantera_parent_sampling_mismatch")
        comparison.update(
            history_max_abs_coverage_difference=max(
                abs(v - history[row["time_s"]]["coverage"][k])
                for row in native["history"] for k, v in row["coverage"].items()
            ),
            history_max_abs_net_flux_difference_per_site_s=max(
                abs(v - history[row["time_s"]]["production_per_site_s"][k])
                for row in native["history"] for k, v in row["reservoir_production_per_site_s"].items()
            ),
        )
    if "steady_review" in parent and "sensitivity" in native:
        comparison["steady_control_comparison"] = _steady_comparison(parent["steady_review"], native, network)
    products = mapped.get("selectivity_products", [])
    if products and "flux_resolution_per_site_s" not in parent:
        return dict(comparison, selectivity_status="parent_flux_resolution_not_recorded")
    if products:
        split = net_product_selectivity(rates, products, parent["flux_resolution_per_site_s"])
        comparison.update(
            selectivity_basis="molar_net_production_of_listed_products",
            parent_selectivity=split, max_abs_selectivity_difference=None,
        )
        if split["values"] is not None and endpoint["selectivity"] is not None:
            comparison["max_abs_selectivity_difference"] = max(
                abs(v - endpoint["selectivity"][k]) for k, v in split["values"].items()
            )
    return comparison
