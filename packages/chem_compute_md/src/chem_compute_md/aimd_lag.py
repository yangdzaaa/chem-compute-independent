"""Bounded pairing of observed AIMD frames by physical time differences."""

import math
from collections import deque

import numpy as np


def interval_exceeds(start: float, end: float, limit: float) -> bool:
    """A rounded time origin should not break a block exactly at its save limit."""
    slack = min(limit / 8, 2 * max(math.ulp(start), math.ulp(end), math.ulp(limit)))
    return end - start > limit + slack


class ObservedLagPairs:
    def __init__(self, edges, value_width, observable):
        self.edges = np.asarray(edges, dtype=float)
        widths = np.diff(self.edges)
        # Bound roundoff by the neighbouring bins, including the discarded
        # interval below a positive first edge. Never move an entire bin.
        left = self.edges[0] or widths[0]
        self.max_slack = np.minimum(np.r_[left, widths], np.r_[widths, widths[-1]]) / 8
        self.edge_roundoff = 2 * np.spacing(self.edges)
        self.value_width = value_width
        self.observable = observable
        self.waiting = deque()
        self.origins = deque()
        self.pair_values = 0

    def clear(self):
        self.waiting.clear()
        self.origins.clear()

    def append(self, time, value):
        # A nominal 0.1 fs can be observed as 0.3 - 0.2, or after a
        # much larger restart offset. Use the same boundary for queue
        # admission, eviction and assignment, without changing measured lags.
        slack = np.minimum(self.max_slack, np.maximum(self.edge_roundoff, 2 * math.ulp(time)))
        edges = self.edges - slack
        while self.waiting and time - self.waiting[0][0] >= edges[0]:
            self.origins.append(self.waiting.popleft())
        while self.origins and time - self.origins[0][0] >= edges[-1]:
            self.origins.popleft()
        if (len(self.waiting) + len(self.origins) + 1) * self.value_width > 262_144:
            raise ValueError(f"{self.observable}_lag_history_budget_exceeded_reduce_maximum_lag")
        self.waiting.append((time, value))
        if not self.origins:
            return None
        self.pair_values += len(self.origins) * self.value_width
        if self.pair_values > 16_000_000:
            raise ValueError(f"{self.observable}_pair_budget_exceeded_narrow_window_or_lags")
        lags = np.asarray([time - origin for origin, _ in self.origins])
        bins = np.searchsorted(edges, lags, side="right") - 1
        return bins, lags, np.asarray([sample for _, sample in self.origins])


class LagCorrelation:
    def __init__(self, edges):
        self.edges = edges
        self.pairs = ObservedLagPairs(edges, 1, "correlation")
        self.centers = np.zeros((2, len(edges) - 1))
        self.sums = np.zeros((7, len(edges) - 1))

    def end_block(self):
        self.pairs.clear()

    def add(self, time, value):
        pairs = self.pairs.append(time, value)
        if pairs is None:
            return
        bins, lags, left = pairs
        size = len(self.edges) - 1
        counts = np.bincount(bins, minlength=size)
        # Use an actual pair per bin, not the first frame of a possibly
        # unrelated block. A constant marginal then has exactly zero variance.
        fresh = np.flatnonzero((counts > 0) & (self.sums[0] == 0))
        if fresh.size:
            # Origins are chronological, so their lag bins are descending.
            self.centers[0, fresh] = left[np.searchsorted(-bins, -fresh)]
            self.centers[1, fresh] = value
        left = left - self.centers[0, bins]
        right = value - self.centers[1]
        self.sums[0] += counts
        self.sums[1] += np.bincount(bins, weights=lags, minlength=size)
        self.sums[2] += np.bincount(bins, weights=left, minlength=size)
        self.sums[3] += counts * right
        self.sums[4] += np.bincount(bins, weights=left**2, minlength=size)
        self.sums[5] += counts * right**2
        self.sums[6] += np.bincount(bins, weights=left * right[bins], minlength=size)

    def report(self):
        result = []
        for index, (count, lag, sx, sy, xx, yy, xy) in enumerate(self.sums.T):
            coefficient = None
            if count >= 2:
                var_x, var_y = xx - sx**2 / count, yy - sy**2 / count
                if var_x > 0 and var_y > 0:
                    coefficient = float(
                        np.clip((xy - sx * sy / count) / np.sqrt(var_x * var_y), -1, 1)
                    )
            result.append(
                dict(
                    lag_interval_fs=self.edges[index : index + 2],
                    pairs=int(count),
                    mean_observed_lag_fs=float(lag / count) if count else None,
                    pearson=coefficient,
                )
            )
        return dict(
            weighting="equal_weight_per_observed_pair_within_each_contiguous_block",
            effective_samples_status="not_estimated_from_binned_lags",
            bins=result,
        )
