"""Time-window bookkeeping and block estimates for lattice trajectories."""

import math
from bisect import bisect_right
from dataclasses import dataclass
from itertools import islice, pairwise
from statistics import stdev

from .kinetic_handoff import Input
from .lattice_kmc_model import Positive
from .lattice_kmc_observables import window_durations
from .lattice_kmc_products import selectivity_block_series


@dataclass(frozen=True)
class Sampling:
    equilibration: float
    end: float
    boundaries: tuple[float, ...]

    @classmethod
    def build(cls, model):
        start, end = model.equilibration_s, model.end_time_s
        count = model.production_blocks
        boundaries = ()
        if count:
            boundaries = (*(start + (end - start) * (i / count) for i in range(count)), end)
            if any(a >= b for a, b in pairwise(boundaries)):
                raise ValueError("lattice_block_windows_below_clock_precision")
        return cls(start, end, boundaries)

    @property
    def row_count(self):
        return 2 + max(0, len(self.boundaries) - 1)

    def spans(self, start, end):
        yield from enumerate(window_durations(self.equilibration, start, end))
        if not self.boundaries or end <= self.equilibration:
            return
        first = max(0, bisect_right(self.boundaries, start) - 1)
        for index in range(first, len(self.boundaries) - 1):
            lower, upper = self.boundaries[index : index + 2]
            if lower >= end:
                break
            yield index + 2, min(end, upper) - max(start, lower)

    def count_rows(self, event_time):
        if event_time < self.equilibration:
            return (0,)
        if not self.boundaries:
            return (1,)
        return (1, bisect_right(self.boundaries, event_time) + 1)


def _series_error(values):
    scale = max(map(abs, values))
    if not scale:
        return 0.0, None
    relative = [value / scale for value in values]
    mean = math.fsum(relative) / len(relative)
    centered = [value - mean for value in relative]
    variance = math.fsum(value**2 for value in centered)
    covariance = math.fsum(a * b for a, b in pairwise(centered))
    return (
        stdev(relative) / math.sqrt(len(relative)) * scale,
        covariance / variance if variance and len(relative) >= 4 else None,
    )


def _combine_block_errors(series):
    errors, lags = zip(*(_series_error(row) for row in series), strict=True)
    available = [lag for lag in lags if lag is not None]
    return {
        "batch_mean_standard_error": math.hypot(*(error / len(errors) for error in errors)),
        "max_abs_lag1": max(map(abs, available), default=None),
    }


def block_errors(window, observations, compiled, definition=None):
    """Per-replica batch means combined over independent trajectories."""
    for index, row in enumerate(window.get("coverage", [])):
        row["blocks"] = _combine_block_errors(
            [[block[0][index] for block in replica] for replica in observations]
        )
    for index, row in enumerate(window.get("pairs", [])):
        row["probability"]["blocks"] = _combine_block_errors(
            [[block[1][index][0] for block in replica] for replica in observations]
        )
    for index, row in enumerate(window.get("event_fluxes", [])):
        for column, key in enumerate(
            ("forward_events_per_s", "reverse_events_per_s", "net_events_per_s"), 2
        ):
            row[key]["blocks"] = _combine_block_errors(
                [[block[2][index][column] for block in replica] for replica in observations]
            )
    for row in window.get("reservoir_fluxes", []):
        name = row["reservoir"]
        row["tof_per_site_s"]["blocks"] = _combine_block_errors(
            [
                [block[3][name] / compiled.tof_site_count for block in replica]
                for replica in observations
            ]
        )
        for direction, key in enumerate(("produced_molecules_per_s", "consumed_molecules_per_s")):
            row[key]["blocks"] = _combine_block_errors(
                [[block[4][direction][name] for block in replica] for replica in observations]
            )
    if definition is not None:
        blocks = selectivity_block_series(definition, observations)
        report = window["selectivity"]
        report["defined_block_count"] = sum(block is not None for block in blocks)
        for index, row in enumerate(report["products"]):
            row["blocks"] = (
                _combine_block_errors([[block[index] for block in blocks]])
                if all(block is not None for block in blocks)
                else None
            )


class ReviewTolerance(Input):
    coverage: Positive
    pair_probability: Positive
    tof_per_site_s: Positive


def exposure_report(model, tracked, trajectories, limit=None):
    """Observed event counts and integrated propensities in the realized states."""
    rows = []
    for column, (rule, _, _) in islice(enumerate(tracked), limit):
        expected = math.fsum(exposure[column] / len(trajectories) for exposure, _ in trajectories)
        observed = sum(counts[2 * rule] + counts[2 * rule + 1] for _, counts in trajectories)
        rows.append(
            {
                "rule_id": model.rules[rule].id,
                "mean_integrated_propensity_events_per_replica": expected,
                "observed_events": observed,
                "zero_event_replica_count": sum(
                    not (counts[2 * rule] or counts[2 * rule + 1]) for _, counts in trajectories
                ),
                "status": "observed"
                if observed
                else "exposed_without_event"
                if expected
                else "no_exposure",
            }
        )
    return rows


def compare_windows(previous, current, tolerances):
    """Compare point estimates of like-for-like residence and flux observables."""
    if not previous.get("replica_count") or not current.get("replica_count"):
        return {"status": "incomplete"}
    comparisons = (
        ("coverage", "coverage", None, ("site_type", "state")),
        (
            "pairs",
            "pair_probability",
            "probability",
            (
                "edge_kind",
                "edge_orientation",
                "left_type",
                "right_type",
                "left_state",
                "right_state",
            ),
        ),
        ("reservoir_fluxes", "tof_per_site_s", "tof_per_site_s", ("reservoir",)),
    )
    change = {}
    for table, field, value, identity in comparisons:
        left = {tuple(row[key] for key in identity): row for row in previous[table]}
        right = {tuple(row[key] for key in identity): row for row in current[table]}
        if left.keys() != right.keys():
            raise ValueError(f"lattice_comparison_observables_mismatch:{table}")
        shifts = []
        for key, row in left.items():
            a, b = (row[value], right[key][value]) if value else (row, right[key])
            difference = abs(a["mean"] - b["mean"])
            if not math.isfinite(difference):
                raise ValueError(f"lattice_comparison_difference_out_of_range:{table}")
            shifts.append((difference, key))
        if shifts:
            amount, example = max(shifts)
            limit = getattr(tolerances, field)
            change[field] = {
                "maximum_absolute_difference": amount,
                "observable": dict(zip(identity, example, strict=True)),
                "tolerance": limit,
                "within_tolerance": amount <= limit,
            }
    return {
        "status": "within_tolerance"
        if all(row["within_tolerance"] for row in change.values())
        else "above_tolerance",
        "comparison_basis": "point estimates",
        "observables": change,
    }
