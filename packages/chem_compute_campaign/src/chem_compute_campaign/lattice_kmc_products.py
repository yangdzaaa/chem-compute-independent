"""Product flux ratios over explicitly selected reservoirs."""

import math
from statistics import stdev
from typing import Literal

import numpy as np
from pydantic import Field
from scipy.stats import t

from .kinetic_handoff import Input, Name
from .lattice_kmc_model import Positive


class ProductSelectivity(Input):
    products: dict[Name, Positive] = Field(min_length=2, max_length=64)
    basis: Literal["gross_production", "net_production"]
    source: Name


def product_values(definition, window):
    flux = window[4][0] if definition.basis == "gross_production" else window[3]
    return [flux[name] for name in definition.products]


def _fractions(values, weights):
    if any(value < 0 for value in values):
        return None, "net_consumption"
    if not any(values):
        return None, "zero_product_flux"
    terms = [
        math.log(value) + math.log(weight) if value else -math.inf
        for value, weight in zip(values, weights, strict=True)
    ]
    largest_log = max(terms)
    scaled = [math.exp(term - largest_log) for term in terms]
    total = math.fsum(scaled)
    return [value / total for value in scaled], "defined"


def _mean(rows):
    return [math.fsum(value / len(rows) for value in column) for column in zip(*rows, strict=True)]


def paired_ratio_evidence(rows, weights, fractions):
    """Fieller intervals and the sampling impact of paired product flux."""
    count = len(rows)
    if count < 2 or fractions is None:
        return None
    flux = np.asarray(rows, dtype=float)
    with np.errstate(divide="ignore"):
        logarithms = np.log(np.abs(flux)) + np.log(weights)
    scaled = np.sign(flux) * np.exp(logarithms - np.max(logarithms))
    denominator = np.asarray([math.fsum(row) for row in scaled])
    mean_denominator = float(denominator.mean())
    var_denominator = float(denominator.var(ddof=1)) / count
    mean_products = scaled.mean(axis=0)
    multiplier = float(t.isf(0.025, count - 1)) ** 2
    quadratic = mean_denominator**2 - multiplier * var_denominator
    variance_per_product = scaled.var(axis=0, ddof=1) / count
    # Sums from each end avoid subtracting a dominant variance to get the
    # contribution from the other products.
    before = np.concatenate(([0.0], np.cumsum(variance_per_product[:-1])))
    after = np.concatenate((np.cumsum(variance_per_product[:0:-1])[::-1], [0.0]))
    evidence = []
    for index, fraction in enumerate(fractions):
        numerator = scaled[:, index]
        mean_numerator = float(mean_products[index])
        var_numerator = float(variance_per_product[index])
        residual = numerator - fraction * denominator
        paired_variance = float(np.var(residual, ddof=1)) / count
        independent_variance = (1 - fraction) ** 2 * var_numerator + fraction**2 * float(
            before[index] + after[index]
        )
        row = {
            "status": "denominator_unresolved",
            "ci95": None,
            "paired_standard_error": None,
            "standard_error_ignoring_product_covariance": None,
            "covariance_effect_on_standard_error": None,
        }
        if mean_denominator > 0:
            for name, variance in (
                ("paired_standard_error", paired_variance),
                ("standard_error_ignoring_product_covariance", independent_variance),
            ):
                error = math.sqrt(variance) / mean_denominator
                row[name] = error if math.isfinite(error) else None
            paired_error = row["paired_standard_error"]
            unpaired_error = row["standard_error_ignoring_product_covariance"]
            if paired_error is not None and unpaired_error is not None:
                row["covariance_effect_on_standard_error"] = paired_error - unpaired_error
        if quadratic > 0 and mean_denominator > 0:
            # Center the Fieller quadratic at the ratio of paired means.
            # This keeps the discriminant nonnegative without subtracting
            # two nearly equal variances for proportional product fluxes.
            center = mean_numerator / mean_denominator
            residual = numerator - center * denominator
            var_residual = float(np.var(residual, ddof=1)) / count
            cov_residual = float(np.dot(
                residual - residual.mean(), denominator - mean_denominator
            )) / (count * (count - 1))
            linear = multiplier * cov_residual
            radius = math.hypot(linear, math.sqrt(quadratic * multiplier * var_residual))
            lower = center + (-linear - radius) / quadratic
            upper = center + (-linear + radius) / quadratic
            if math.isfinite(lower) and math.isfinite(upper):
                row.update(status="bounded", ci95=[lower, upper])
        evidence.append(row)
    return evidence


def selectivity_report(definition, windows):
    matrices = [product_values(definition, window) for window in windows]
    weights = list(definition.products.values())
    means = _mean(matrices)
    fractions, status = _fractions(means, weights)
    paired = paired_ratio_evidence(matrices, weights, fractions)
    uncertainty = None
    if fractions is not None and len(matrices) > 1:
        leave_one = [
            _fractions(_mean(matrices[:index] + matrices[index + 1 :]), weights)[0]
            for index in range(len(matrices))
        ]
        if all(row is not None for row in leave_one):
            uncertainty = [
                stdev(column) * (len(matrices) - 1) / math.sqrt(len(matrices))
                for column in zip(*leave_one, strict=True)
            ]
    return {
        "status": status,
        "basis": definition.basis,
        "source": definition.source,
        "estimator": "weighted product flux divided by total weighted product flux across replicas",
        "uncertainty": "delete-one-replica jackknife" if uncertainty is not None else None,
        "products": [
            {
                "reservoir": name,
                "weight": weight,
                "mean_flux_molecules_per_s": means[index],
                "fraction": fractions[index] if fractions is not None else None,
                "standard_error": uncertainty[index] if uncertainty is not None else None,
                "paired_flux_uncertainty": paired[index] if paired is not None else None,
            }
            for index, (name, weight) in enumerate(definition.products.items())
        ],
    }


def selectivity_block_series(definition, observations):
    means = [
        _mean([product_values(definition, window) for window in block])
        for block in zip(*observations, strict=True)
    ]
    weights = list(definition.products.values())
    fractions, _ = _fractions(_mean(means), weights)
    return [_fractions(row, weights)[0] for row in means], paired_ratio_evidence(
        means, weights, fractions
    )
