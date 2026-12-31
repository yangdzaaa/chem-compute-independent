"""Occupancy on a named pool: preserve the solver's original reference-site basis."""

import math
from typing import Any

Row = dict[str, Any]


def site_pools(handoff: Row) -> dict[str, Row]:
    """Recover the same weights as the open solver. Include vacancy species."""
    species = handoff.get("species", {})
    initial = handoff.get("initial", {})
    if not initial or any(name not in species or not species[name].get("sites") for name in initial):
        return {}
    if {name for name, item in species.items() if item.get("sites")} != set(initial):
        return {}
    result = {}
    for pool, capacity in handoff.get("pools", {}).items():
        weights = {name: species[name]["sites"][pool] for name in sorted(initial)
                   if pool in species[name]["sites"]}
        if (type(capacity) in (int, float) and math.isfinite(capacity) and capacity > 0 and weights
                and all(type(x) is int and x > 0 for x in weights.values())):
            result[pool] = dict(pool_capacity=capacity, site_weights=weights)
    return result


def selected_pool(pools: Row, pool: str, species: str) -> Row:
    basis = pools.get(pool)
    if not basis or species not in basis["site_weights"]:
        raise ValueError("select_recorded_site_pool_used_by_surface_species")
    return dict(site_pool=pool, pool_unit="sites/reference site", **basis)


def project_pool(row: Row, basis: Row, target: str) -> Row:
    prediction = row.get("prediction", {})
    if not prediction or "site_fraction" in prediction:  # Failed or already projected.
        return row
    amounts = prediction.get("coverage", {})
    weights = basis["site_weights"]
    if any(type(amounts.get(k)) not in (float, int) or not math.isfinite(amounts[k]) or amounts[k] < 0
           for k in weights):
        return dict(row, reason="incomplete_site_pool_amounts")
    terms = {name: weight * amounts[name] for name, weight in weights.items()}
    accounted = math.fsum(terms.values())
    capacity = basis["pool_capacity"]
    residual = accounted - capacity
    fields = dict(surface_amount=amounts[target], pool_amount=accounted, pool_residual=residual,
                  pool_contributions=terms)
    # Match the integrated-site check in open_kinetics. Do not silently
    # renormalize partial or inconsistent data by their observed total.
    if abs(residual) > 1e-11 * min(capacity, 1) + 1e-8 * capacity:
        return dict(row, **fields, reason="site_pool_balance_failure")
    return dict(row, **fields, prediction={**prediction, "site_fraction": {target: terms[target] / capacity}})
