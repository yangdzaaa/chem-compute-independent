"""Keep native measured lag support for residence-conditioned, lateral MSD comparisons."""

from __future__ import annotations

from typing import Any

import numpy as np

Record = dict[str, Any]


def region_archive(transport: Record, edges: list[float]) -> Record:
    """Exclude residence-event tables, keeping counts and both cohorts for each layer."""
    reduced: Record = dict(
        edges_nm=edges,
        lag_ps=transport["lag_ps"],
        fit_ps=transport["fit_ps"],
        image_sampling=transport.get("image_sampling"),
    )
    for marker in ("C", "N"):
        reduced[marker] = [
            {
                field: row[field]
                for field in (
                    "surviving_origins",
                    "reentered_origins",
                    "initially_occupied_origins",
                    "retained_origin_fraction",
                    "lateral_msd_nm2",
                    "initial_cohort_lateral_msd_nm2",
                    "fit_support",
                    "signed_slope_nm2_ps",
                    "initial_cohort_signed_slope_nm2_ps",
                    "signed_survivor_minus_cohort_slope_nm2_ps",
                )
                if field in row
            }
            for row in transport[marker]
        ]
    return reduced


def _occupancy(layer: Record, lags: int) -> Record:
    """Count pairs, not distinct particles or first return events."""
    total = layer.get("initially_occupied_origins")
    kept = layer["surviving_origins"]
    back = layer.get("reentered_origins")
    if total is None:
        return {}  # legacy compact survivor curves did not retain the denominator
    if len(total) != lags or len(kept) != lags or (back is not None and len(back) != lags):
        raise ValueError("layer origin counts need one entry per lag")
    continuous = []
    endpoints = []
    for i, (n, k) in enumerate(zip(total, kept, strict=True)):
        r = back[i] if back is not None else 0
        if any(type(v) is not int or v < 0 for v in (n, k, r)) or k + r > n or (i == 0 and k != n):
            raise ValueError("inconsistent layer survival and reentry counts")
        continuous.append(k / n if n else None)
        if back is not None:
            endpoints.append((k + r) / n if n else None)
    if layer.get("retained_origin_fraction", continuous) != continuous:
        raise ValueError("retained fraction disagrees with observed layer origins")
    result = dict(
        initially_occupied_origins=total,
        surviving_origins=kept,
        retained_origin_fraction=continuous,
    )
    if back is not None:
        result.update(reentered_origins=back, endpoint_occupied_fraction=endpoints)
    return result


def region_curve(run: Record, marker: str, layer_nm: list[float], cohort: str) -> Record:
    from .lammps_images import VERSION

    if (run.get("declared_time_grid") or {}).get("engine") in ("lammps_real", "lammps_metal") and (
        run.get("lammps_coordinates") or {}
    ).get("version") != VERSION:
        raise ValueError("legacy LAMMPS MSD lacks image-column evidence; reread the original dump")
    series = run.get("transport")
    if not series:
        raise ValueError("regional MSD needs a full transport_fit_ps result")
    edges = run.get("edges_nm", series.get("edges_nm"))
    if not edges or layer_nm[0] not in edges:
        raise ValueError("select an original measured layer_nm")
    i = edges.index(layer_nm[0])
    if edges[i : i + 2] != layer_nm:
        raise ValueError("residence-conditioned MSD cannot merge or split layers")
    layer = series[marker][i]
    initial = cohort == "initial"
    field = "initial_cohort_lateral_msd_nm2" if initial else "lateral_msd_nm2"
    counts = "initially_occupied_origins" if initial else "surviving_origins"
    if not layer.get(field) or not layer.get(counts):
        raise ValueError("need full, not compact, transport results for initial cohort")
    time = series["lag_ps"]
    y = layer[field]
    pairs = layer[counts]
    if (
        len(time) != len(y)
        or len(time) != len(pairs)
        or time[0] != 0
        or not np.isfinite(time).all()
        or not (np.diff(time) > 0).all()
    ):
        raise ValueError("invalid regional MSD lag grid")
    valid = []
    for t, value, count in zip(time, y, pairs, strict=True):
        if type(count) is not int or count < 0 or (count == 0) != (value is None):
            raise ValueError("regional MSD and origin counts disagree")
        if count:
            if not np.isfinite(value) or value < 0:
                raise ValueError("invalid regional MSD value")
            valid.append((t, value))
    low, high = series["fit_ps"]
    support = [t for t, _ in valid if low <= t <= high]
    declared = layer["fit_support"]["cohort_lags_ps" if initial else "survivor_lags_ps"]
    if support != declared:
        raise ValueError("regional MSD fit support disagrees with measured origins")
    fit = None
    if len(support) >= 3 and support[0] == low and support[-1] == high:
        from .msd_fit import MsdFitParameters, fit_msd

        # Replay the descriptive fit on measured points only. Historical
        # results may retain the curve but not its negative slope.
        fitted = fit_msd(
            [t for t, _ in valid],
            [v for _, v in valid],
            MsdFitParameters(
                dimensions=2, time_unit="ps", msd_unit="nm^2", fit_start=low, fit_end=high
            ),
        )
        slope = fitted.get("slope")
        prior = layer.get(
            "initial_cohort_signed_slope_nm2_ps" if initial else "signed_slope_nm2_ps"
        )
        if slope is not None:
            if prior is not None and not np.isclose(slope, prior, rtol=1e-7, atol=1e-12):
                raise ValueError("stored regional slope differs from measured MSD")
            fit = dict(
                slope_nm2_ps=slope,
                candidate_diffusion_cm2_s=fitted.get("candidate_diffusion_cm2_s"),
                status=fitted.get("reason", fitted["status"]),
            )
    return dict(
        seed=run.get("seed"),
        lag_ps=time,
        msd_nm2=y,
        fit_lag_ps=support if fit else None,
        fit=fit,
        requested_fit_ps=[low, high],
        origin_pairs=pairs,
        **_occupancy(layer, len(time)),
        other_cohort_msd_nm2=layer.get(
            "lateral_msd_nm2" if initial else "initial_cohort_lateral_msd_nm2"
        ),
        signed_survivor_minus_cohort_slope_nm2_ps=layer.get(
            "signed_survivor_minus_cohort_slope_nm2_ps"
        ),
        image_sampling=series.get("image_sampling"),
    )


def capture_residence(run: Record) -> Record:
    """Keep exact pairs for both markers; these span the outer edges, not individual layers."""
    fields = ("occupied_origins", "continuous_pairs", "intermittent_pairs")
    source = run.get("residence_lags")
    if source is None:
        source = dict(
            **run["survival_sampling"],
            C=run["C"],
            N=run["N"],
            origin_lags_ps=run["origin_lags_ps"],
            time_range_ps=run.get("time_range_ps") or [run["time_ps"][0], run["time_ps"][-1]],
        )
    return {
        **{
            k: source[k]
            for k in (
                "retained_stride",
                "time_range_ps",
                "maximum_observed_gap_ps",
                "origin_lags_ps",
            )
        },
        **{key: {k: source[key][k] for k in fields} for key in ("C", "N")},
    }


def residence_curves(profile: Record, marker: str) -> Record:
    if marker not in ("C", "N") or not profile.get("edges_nm"):
        raise ValueError("require C or N within the measured outer height edges")
    curves = []
    for run in profile["replicas"]:
        stats = run.get("residence_lags")
        if not stats:
            raise ValueError(
                "need residence_lag_frames or full max_lag_frames in the original analysis"
            )
        time = stats["origin_lags_ps"]
        if (
            not time
            or time[0] != 0
            or not np.isfinite(time).all()
            or not (np.diff(time) > 0).all()
            or len(time) > run["frames"]
        ):
            raise ValueError("invalid measured residence lags")
        total = stats[marker]["occupied_origins"]
        kept = stats[marker]["continuous_pairs"]
        endpoints = stats[marker]["intermittent_pairs"]
        observed = _occupancy(
            dict(
                initially_occupied_origins=total,
                surviving_origins=kept,
                reentered_origins=[b - a for a, b in zip(kept, endpoints, strict=True)],
            ),
            len(time),
        )
        curves.append(
            dict(
                **observed,
                lag_ps=time,
                seed=run.get("seed"),
                time_range_ps=stats["time_range_ps"],
                retained_stride=stats["retained_stride"],
                maximum_observed_gap_ps=stats["maximum_observed_gap_ps"],
            )
        )
    edges = profile["edges_nm"]
    return dict(
        marker=marker,
        layer_nm=[edges[0], edges[-1]],
        replicas=curves,
        scope="All retained origins including pending density frames. Closed outer height interval; observed endpoints only. Compare original sampling intervals; occupied origins overlap. No pooling.",
    )
