"""Product flux ratios over explicitly selected reservoirs."""

import math
from statistics import stdev
from typing import Literal

from pydantic import Field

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
    largest = max(values)
    if not largest:
        return None, "zero_product_flux"
    max_weight = max(weight for value, weight in zip(values, weights, strict=True) if value)
    scaled = [
        (value / largest) * (weight / max_weight) if value else 0.0
        for value, weight in zip(values, weights, strict=True)
    ]
    total = math.fsum(scaled)
    if not total:
        # Extreme inverse scales can underflow both normalized factors.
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


def selectivity_report(definition, windows):
    matrices = [product_values(definition, window) for window in windows]
    weights = list(definition.products.values())
    fractions, status = _fractions(_mean(matrices), weights)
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
                "fraction": fractions[index] if fractions is not None else None,
                "standard_error": uncertainty[index] if uncertainty is not None else None,
            }
            for index, (name, weight) in enumerate(definition.products.items())
        ],
    }


def selectivity_block_series(definition, observations):
    weights = list(definition.products.values())
    return [
        _fractions(_mean([product_values(definition, window) for window in block]), weights)[0]
        for block in zip(*observations, strict=True)
    ]
