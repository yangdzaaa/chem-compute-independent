"""Project explicitly listed reservoir products, not gross releases or measured FE."""

import math
from typing import Any

from .open_kinetics import net_product_selectivity


def project_split(
    row: dict[str, Any], products: list[str], equivalents: dict[str, float] | None,
) -> dict[str, Any]:
    if "prediction" not in row or "split" in row:
        return row
    pred = row["prediction"]
    rates = pred["reservoir_production_per_site_s"]
    if not set(products) <= rates.keys():
        return dict(row, reason="listed_reservoir_product_not_recorded")
    net = {name: rates[name] for name in products}
    floor = pred.get("flux_resolution_per_site_s", {})
    review = pred.get("steady_review", {})
    reviewed = review.get("selectivity") or {}
    matched = set(products) == reviewed.keys()
    sampled = (
        matched and review.get("status") == "consistent_sampled_endpoints"
        and pred.get("residual_within_tolerance") is True
        and pred.get("steady_window") == "within_tolerance"
    )
    split: dict[str, Any] = dict(
        net_per_site_s=net, steady_review=review.get("status", "not_evaluated"),
        sampled_endpoints_support=sampled, leader=None,
    )
    formation = pred.get("reservoir_formation_per_site_s", {})
    if set(products) <= formation.keys():
        split["gross_formation_per_site_s"] = {name: formation[name] for name in products}
    if review.get("control_unavailable"):
        split["control_unavailable"] = review["control_unavailable"]
    weights = equivalents or dict.fromkeys(products, 1.0)
    production = {name: net[name] * weights[name] for name in products}
    resolution: dict[str, float] | None = None
    if set(products) <= floor.keys():
        resolution = {name: floor[name] * weights[name] for name in products}
        stats = net_product_selectivity(production, products, resolution)
        split.update(
            denominator_per_site_s=stats["denominator_per_site_s"],
            denominator_resolution_per_site_s=math.fsum(resolution.values()),
            individually_unresolved=[name for name in products if abs(production[name]) <= resolution[name]],
        )
        if stats["status"] != "resolved":
            return dict(row, reason=stats["status"], split=split)
        fractions = stats["values"]
    elif sampled and not equivalents:
        # Earlier compact pages retained the solver's reviewed fractions but
        # not its resolution. Reuse only that exact denominator and basis.
        fractions = reviewed
        split["source"] = "recorded_steady_review"
    else:
        return dict(row, reason="flux_resolution_not_recorded", split=split)

    split["fractions"] = fractions
    best = max(fractions.values())
    winners = [name for name in products if fractions[name] == best]
    if len(winners) > 1:
        split.update(lead_status="tie", tied_products=winners)
    elif resolution is None:
        split["lead_status"] = "flux_resolution_not_recorded"
    else:
        # Fractions have the same positive denominator. Compare weighted
        # numerators at the solver's numerical floors, not a statistical CI.
        lower = max(production[name] - resolution[name] for name in products)
        possible = [name for name in products if production[name] + resolution[name] >= lower]
        if len(possible) == 1:
            split.update(lead_status="numerically_separated", leader=possible[0])
        else:
            split.update(lead_status="within_flux_resolution", unresolved_products=possible)
    if sampled and not equivalents and review.get("selectivity_sigma"):
        split.update(
            selectivity_sigma=review["selectivity_sigma"],
            uncertainty_method=review["uncertainty_method"],
        )
    return dict(row, prediction=dict(pred, net_product_selectivity=fractions), split=split)
