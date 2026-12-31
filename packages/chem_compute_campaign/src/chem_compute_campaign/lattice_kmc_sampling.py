"""Time-window bookkeeping and block estimates for lattice trajectories."""

import math
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice, pairwise
from statistics import stdev

from pydantic import Field
from scipy.stats import beta, t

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

    def windows(self):
        return (
            (0.0, self.equilibration),
            (self.equilibration, self.end),
            *pairwise(self.boundaries),
        )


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
    effective_blocks = 0.0
    for row, lag in zip(series, lags, strict=True):
        count = len(row)
        if not count:
            continue
        if lag is None:
            effective_blocks += count
            continue
        # The lag-1 adjustment is a diagnostic for the reported block series.
        # It does not alter the standard error above, which is combined across
        # independent replicas and remains the established receipt quantity.
        effective_blocks += max(1.0, min(float(count), count * (1 - lag) / (1 + lag)))
    return {
        "batch_mean_standard_error": math.hypot(*(error / len(errors) for error in errors)),
        "max_abs_lag1": max(map(abs, available), default=None),
        "block_count": sum(len(row) for row in series),
        "effective_block_count": effective_blocks,
        "effective_block_fraction": (
            effective_blocks / sum(len(row) for row in series) if any(series) else None
        ),
    }


def block_errors(window, observations, compiled, definition=None, *, row_offset=0):
    """Per-replica batch means combined over independent trajectories."""
    for index, row in enumerate(window.get("coverage", []), row_offset):
        row["blocks"] = _combine_block_errors(
            [[block[0][index] for block in replica] for replica in observations]
        )
    for index, row in enumerate(window.get("pairs", []), row_offset):
        row["probability"]["blocks"] = _combine_block_errors(
            [[block[1][index][0] for block in replica] for replica in observations]
        )
    for index, row in enumerate(window.get("event_fluxes", []), row_offset):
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
        blocks, paired = selectivity_block_series(definition, observations)
        report = window["selectivity"]
        report["defined_block_count"] = sum(block is not None for block in blocks)
        for index, row in enumerate(report["products"]):
            row["blocks"] = (
                _combine_block_errors([[block[index] for block in blocks]])
                if all(block is not None for block in blocks)
                else None
            )
            row["paired_block_flux_uncertainty"] = (
                paired[index]
                if paired is not None and all(block is not None for block in blocks)
                else None
            )


class ReviewTolerance(Input):
    coverage: Positive
    pair_probability: Positive
    tof_per_site_s: Positive
    selectivity: Positive | None = Field(
        default=None, description="Maximum absolute product fraction change (0.01 = one percentage point)."
    )


def exposure_report(model, tracked, trajectories, start, end, limit=None, *, row_offset=0):
    """Observed event counts and integrated propensities in the realized states."""
    rows = []
    stop = row_offset + limit if limit is not None else None
    for column, (rule, _, _) in islice(enumerate(tracked), row_offset, stop):
        expected = math.fsum(exposure[column] / len(trajectories) for exposure, *_ in trajectories)
        observed = sum(counts[2 * rule] + counts[2 * rule + 1] for _, counts, *_ in trajectories)
        replicas = len(trajectories)
        hits = sum(bool(counts[2 * rule] or counts[2 * rule + 1]) for _, counts, *_ in trajectories)
        exposed = sum(exposure[column] > 0 for exposure, *_ in trajectories)
        complete = all(time >= end for *_, time, _ in trajectories)
        rows.append(
            {
                "rule_id": model.rules[rule].id,
                "mean_integrated_propensity_events_per_replica": expected,
                "observed_events": observed,
                "zero_event_replica_count": replicas - hits,
                "replicas_with_exposure": exposed,
                "first_passage": _first_passage(trajectories, column, start, end),
                "window_event_probability": {
                    "estimate": hits / replicas if complete else None,
                    "hit_replicas": hits,
                    "replica_count": replicas,
                    "ci95": _binomial_interval(hits, replicas)
                    if replicas > 1 and (exposed or hits) and complete
                    else None,
                    "method": "Clopper-Pearson across independent replicas with the same physical window",
                },
                "status": "observed"
                if observed
                else "incomplete"
                if not complete
                else "exposed_without_event"
                if exposed
                else "no_exposure",
            }
        )
    return rows


def _first_passage(trajectories, column, start, end):
    waits = []
    completed = 0
    absorbing = 0
    for _, _, first_times, time, absorbed_at in trajectories:
        hit = first_times[column]
        complete = time >= end
        completed += complete
        if hit is not None:
            waits.append({"status": "hit", "wait_s": hit - start})
        elif absorbed_at is not None and absorbed_at <= end:
            absorbing += 1
            waits.append(
                {
                    "status": "absorbed_without_hit",
                    "observed_s": max(0.0, min(time, end) - start),
                    "absorbed_at_elapsed_s": max(0.0, absorbed_at - start),
                }
            )
        else:
            waits.append(
                {
                    "status": "right_censored" if complete else "incomplete",
                    "observed_s": max(0.0, min(time, end) - start),
                }
            )
    result = {
        "completed_replicas": completed,
        "absorbed_without_hit_replicas": absorbing,
        "method": "fixed-window empirical first-hit probabilities across independent replicas; pointwise exact intervals",
    }
    if len(waits) == 1:
        result["observation"] = waits[0]
        return result
    if completed == len(waits):
        hit_times = sorted(row["wait_s"] for row in waits if row["status"] == "hit")
        halfway = (len(waits) - 1) // 2
        result["median_wait_s"] = hit_times[halfway] if len(hit_times) > halfway else None
        duration = end - start
        has_exposure = any(exposure[column] > 0 for exposure, *_ in trajectories)
        result["checkpoints"] = []
        for fraction in (0.25, 0.5, 0.75, 1.0):
            elapsed = duration * fraction
            hits = sum(wait < elapsed for wait in hit_times) if fraction != 1 else len(hit_times)
            result["checkpoints"].append(
                {
                    "elapsed_s": elapsed,
                    "hit_replicas": hits,
                    "probability": hits / len(waits),
                    "ci95": _binomial_interval(hits, len(waits)) if has_exposure or hits else None,
                }
            )
    return result


@lru_cache(maxsize=1024)
def _binomial_interval(hits, trials):
    lower = float(beta.ppf(0.025, hits, trials - hits + 1)) if hits else 0.0
    upper = float(beta.isf(0.025, hits + 1, trials - hits)) if hits < trials else 1.0
    return (lower, upper)


def _difference_evidence(shifts, left_count, right_count, tolerance):
    if min(left_count, right_count) < 2:
        return {"status": "insufficient_replicas"}
    intervals = []
    for difference, key, left_error, right_error in shifts:
        if left_error is None or right_error is None or not (left_error or right_error):
            continue
        scale = max(left_error, right_error)
        left_var, right_var = (left_error / scale) ** 2, (right_error / scale) ** 2
        df = (left_var + right_var) ** 2 / (
            left_var**2 / (left_count - 1) + right_var**2 / (right_count - 1)
        )
        margin = float(t.isf(0.025 / len(shifts), df)) * math.hypot(left_error, right_error)
        lower, upper = difference - margin, difference + margin
        if math.isfinite(lower) and math.isfinite(upper):
            intervals.append((lower, upper, key))
    if not intervals:
        return {"status": "unresolved_variance"}
    covered = sum(-tolerance <= lower <= upper <= tolerance for lower, upper, _ in intervals)
    separated = [row for row in intervals if row[0] > tolerance or row[1] < -tolerance]
    if separated:
        status = "difference_exceeds_tolerance"
        candidates = separated
    else:
        status = "within_tolerance" if covered == len(shifts) else "inconclusive"
        candidates = intervals
    lower, upper, key = max(candidates, key=lambda row: max(abs(row[0]), abs(row[1])))
    return {
        "status": status,
        "interval_observables": len(intervals),
        "total_observables": len(shifts),
        "witness": key,
        "difference_interval95": [lower, upper],
        "method": "Welch with Bonferroni correction within this observable family",
    }


def compare_windows(previous, current, tolerances, *, independent=False):
    """Compare matched residence and flux observables."""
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
            difference = b["mean"] - a["mean"]
            if not math.isfinite(difference):
                raise ValueError(f"lattice_comparison_difference_out_of_range:{table}")
            shifts.append((difference, key, a["standard_error"], b["standard_error"]))
        if shifts:
            difference, example, _, _ = max(shifts, key=lambda row: abs(row[0]))
            amount = abs(difference)
            limit = getattr(tolerances, field)
            change[field] = {
                "maximum_absolute_difference": amount,
                "observable": dict(zip(identity, example, strict=True)),
                "tolerance": limit,
                "within_tolerance": amount <= limit,
            }
            if independent:
                evidence = _difference_evidence(
                    shifts, previous["replica_count"], current["replica_count"], limit
                )
                if "witness" in evidence:
                    evidence["witness"] = dict(zip(identity, evidence["witness"], strict=True))
                change[field]["uncertainty_evidence"] = evidence
    if tolerances.selectivity is not None:
        change["selectivity"] = _compare_selectivity(
            previous, current, tolerances.selectivity, independent=independent
        )
    status = "within_tolerance"
    if any(row["within_tolerance"] is False for row in change.values()):
        status = "above_tolerance"
    elif any(row["within_tolerance"] is None for row in change.values()):
        status = "incomplete"
    return {
        "status": status,
        "comparison_basis": "point estimates",
        "observables": change,
    }


def _compare_selectivity(previous, current, tolerance, *, independent):
    left = previous.get("selectivity")
    right = current.get("selectivity")
    if not left or not right or any(report["status"] != "defined" for report in (left, right)):
        if not independent:
            return {
                "within_tolerance": None,
                "tolerance": tolerance,
                "first_status": left["status"] if left else "product_definition_missing",
                "last_status": right["status"] if right else "product_definition_missing",
            }
        return {
            "within_tolerance": False,
            "uncertainty_evidence": {"status": "undefined_selectivity"},
        }
    shifts = []
    for a, b in zip(left["products"], right["products"], strict=True):
        if (a["reservoir"], a["weight"], left["basis"]) != (
            b["reservoir"],
            b["weight"],
            right["basis"],
        ):
            raise ValueError("lattice_size_selectivity_identity_mismatch")
        errors = []
        for product in (a, b):
            paired = product["paired_flux_uncertainty"]
            errors.append(
                paired["paired_standard_error"]
                if paired and paired["status"] == "bounded"
                else None
            )
        shifts.append((b["fraction"] - a["fraction"], a["reservoir"], *errors))
    difference, reservoir, *_ = max(shifts, key=lambda row: abs(row[0]))
    result = {
        "maximum_absolute_difference": abs(difference),
        "observable": {"reservoir": reservoir},
        "tolerance": tolerance,
        "within_tolerance": abs(difference) <= tolerance,
    }
    if independent:
        result["uncertainty_evidence"] = _difference_evidence(
            shifts, previous["replica_count"], current["replica_count"], tolerance
        )
    else:
        # The two production blocks come from the same trajectories.
        for label, report in (("first", left), ("last", right)):
            result[label + "_fraction"] = next(
                p["fraction"] for p in report["products"] if p["reservoir"] == reservoir
            )
        result.update(basis=left["basis"], last_minus_first_fraction=difference)
    return result
