"""Cross-check an observed mean-field trajectory on the mapped Cantera backend."""

from typing import Any

from .open_kinetics import net_product_selectivity, resolved_open_network


def bind_cantera(handoff: dict[str, Any], parent: dict[str, Any]) -> dict[str, Any]:
    """Bind the effective solver input, not a second nominal copy of the reaction network."""
    if set(handoff) != {"cantera_mapped"} or "network" in handoff["cantera_mapped"]:
        raise ValueError("provide_one_cantera_network_source")
    if {"che", "potential_response", "potential_protocol"} & parent.keys():
        raise ValueError("cantera_mapping_does_not_support_electrochemical_conditions: use model=open")
    network = resolved_open_network(parent, preserve_pressures=True)
    options = dict(handoff["cantera_mapped"], network=network)
    reviewed = parent.get("steady_review", {}).get("selectivity")
    if reviewed and "selectivity_products" not in options:
        options["selectivity_products"] = list(reviewed)
    return {"cantera_mapped": options}


def compare_parent(
    task_id: str, digest: str, parent: dict[str, Any], native: dict[str, Any], products: list[str],
) -> dict[str, Any]:
    """Use the actual source samples as a separate check from the adapter's internal rerun."""
    history = {row["time_s"]: row for row in parent["history"]}
    coverage = parent["coverage"]
    rates = parent["reservoir_production_per_site_s"]
    history[parent["time_s"]] = dict(coverage=coverage, production_per_site_s=rates)
    if sorted(history) != [row["time_s"] for row in native["history"]]:
        raise ValueError("cantera_parent_sampling_mismatch")
    endpoint = native["endpoint"]
    step = parent["rates"][0]
    comparison = dict(
        task_id=task_id, parent_sha256=digest, method_profile=step["method_profile"],
        reference_state=step["reference_state"], normalization=parent["normalization"],
        gas_partial_pressures_bar={name: parent["species"][name]["pressure_bar"] for name in rates},
        difference_convention="cantera_minus_parent",
        coverage_difference={k: endpoint["coverage"][k] - v for k, v in coverage.items()},
        net_flux_difference_per_site_s={
            k: endpoint["reservoir_production_per_site_s"][k] - v for k, v in rates.items()
        },
        history_max_abs_coverage_difference=max(
            abs(v - history[row["time_s"]]["coverage"][k])
            for row in native["history"] for k, v in row["coverage"].items()
        ),
        history_max_abs_net_flux_difference_per_site_s=max(
            abs(v - history[row["time_s"]]["production_per_site_s"][k])
            for row in native["history"] for k, v in row["reservoir_production_per_site_s"].items()
        ),
    )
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
