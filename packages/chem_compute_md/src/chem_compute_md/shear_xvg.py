"""Bind measured, unsmoothed pressure-tensor columns to the viscosity estimators."""

from __future__ import annotations

import hashlib
import math
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from .local_output import parse_md_artifacts, project_xvg

Record = dict[str, Any]
SHEAR_COMPONENTS = ("Pres-XY", "Pres-XZ", "Pres-YZ")


def shear_series(rows: list[list[float]], labels: dict[str, str]) -> Record:
    match = re.fullmatch(
        r"(?i:Time|t)\s*(?:\((fs|ps|ns)\)|\[(fs|ps|ns)\])", labels.get("xaxis", "")
    )
    if not match:
        raise ValueError("shear_xvg requires an explicit Time (fs), Time (ps), or Time (ns) axis")
    unit = next(value for value in match.groups() if value)
    if not re.fullmatch(
        r"(?:(?i:pressure|stress)\s*)?(?:\(bar\)|\[bar\]|bar)", labels.get("yaxis", "")
    ):
        raise ValueError("shear_xvg requires an unambiguous pressure axis in bar")
    components = SHEAR_COMPONENTS
    indices = []
    for component in components:
        candidates = [
            int(key[1:])
            for key, value in labels.items()
            if key.startswith("s") and value == component
        ]
        if len(candidates) != 1 or candidates[0] + 1 >= len(rows[0]):
            raise ValueError(f"shear_xvg requires exactly one measured {component} column")
        indices.append(candidates[0])
    scale = {"fs": 0.001, "ps": 1.0, "ns": 1000.0}[unit]
    times = [r[0] * scale for r in rows]
    if not all(math.isfinite(t) for t in times) or any(a >= b for a, b in pairwise(times)):
        raise ValueError("shear_xvg requires strictly increasing physical time")
    return dict(
        time_ps=times,
        shear_bar=[[r[i + 1] for i in indices] for r in rows],
        time_unit=unit,
        time_to_ps=scale,
        pressure_unit="bar",
        series_indices=dict(zip(components, indices, strict=True)),
    )


def load_shear(path: Path, source: Record, method: str, options: Record) -> tuple[Record, Record]:
    gk = method == "green_kubo"
    channel = "observable" if gk else "flux"
    if (
        options.get("property") != "viscosity"
        or not options.get("volume_nm3")
        or {
            "time_ps",
            "observable",
            "flux",
            "replicas",
            "gk_stream_states",
            "current_contributors",
        }.intersection(options)
        or options.get(channel + "_unit", "bar") != "bar"
        or ("flux_unit" if gk else "observable_unit") in options
    ):
        raise ValueError(
            "shear_xvg requires fixed-volume viscosity without other signals or conflicting units"
        )
    if "source_edr_sha256" in source and not source.get("expected_sha256"):
        raise ValueError("EDR provenance requires the matching shear XVG expected_sha256")
    bundle = project_xvg(path, "shear", source.get("expected_sha256"))
    parsed = parse_md_artifacts(bundle, include_xvg_rows=True).data["files"][0]
    series = shear_series(parsed["xvg_rows"], parsed["xvg_labels"])
    time, values = series.pop("time_ps"), series.pop("shear_bar")
    start, stop = 0, len(time)
    if "window_ps" in source:
        first, last = source["window_ps"]
        low = math.nextafter(first, -math.inf)
        high = math.nextafter(last, math.inf)
        if (
            not first < last
            or math.nextafter(first, math.inf) < time[0]
            or math.nextafter(last, -math.inf) > time[-1]
        ):
            raise ValueError("shear_xvg window_ps must increase within observed times")
        start, stop = bisect_left(time, low), bisect_right(time, high)
        if start == stop:
            raise ValueError("no observed pressure in window_ps")
    # Identify the original pressure history before trimming. Reordered
    # legends, a different time origin or text formatting must not turn two
    # cuts of the same recording into independent evidence.
    tensor = np.asarray(values, dtype="<f8")
    tensor[tensor == 0] = 0.0
    evidence = dict(
        shear_history_sha256=hashlib.sha256(tensor).hexdigest(),
        path=source["path"],
        source_sha256=parsed["source_sha256"],
        row_count=len(time),
        selected_rows=stop - start,
        first_row_index=start,
        last_row_index=stop - 1,
        observed_window_ps=[time[start], time[stop - 1]],
        **series,
        limitations="Uses the named upper shear terms as recorded. No tensor symmetrization. Check instantaneous versus averaged output, temporal resolution, fixed volume and equilibrium separately.",
    )
    if "source_edr_sha256" in source:
        evidence["source_edr_sha256"] = source["source_edr_sha256"]
    result = dict(options, time_ps=time[start:stop])
    result.setdefault("curve_page", dict(limit=128))
    result[channel] = values[start:stop]
    result[channel + "_unit"] = "bar"
    return result, evidence


def review_shear_runs(
    resolve: Callable[[str], Path],
    runs: list[Record],
    method: str,
    options: Record,
    evaluate: Callable[[str, Record], Record],
) -> Record:
    """Consume ordered files one at a time, carrying just the existing bounded GK moments."""
    if (
        method != "green_kubo"
        or "max_lag" not in options
        or {
            "blocks",
            "replica_id",
            "trajectory_ref",
            "gk_stream_state",
            "gk_stream_states",
        }.intersection(options)
    ):
        raise ValueError(
            "shear_xvg runs require Green-Kubo with max_lag and without extra stream or block options"
        )
    if (
        not 1 <= len(runs) <= 16
        or any(not r.get("segments") for r in runs)
        or sum(len(r["segments"]) for r in runs) > 64
    ):
        raise ValueError("expected 1 to 16 pressure runs and at most 64 files")
    lag = options["max_lag"]
    if type(lag) is not int or not 1 <= lag <= 1024:
        raise ValueError("shear_xvg runs require max_lag in 1-1024")
    minimum = max(16, lag + 2)
    states = []
    sources = []
    owners: dict[tuple[str, str], int] = {}
    shared_sources: dict[str, set[str]] = {}
    for i, run in enumerate(runs):
        state: Record = {}
        segments = []
        # A short restart file is not a short run. Retain only the prefix
        # until the unchanged GK estimator can initialize its full lag tail.
        prefix_t: list[float] = []
        prefix_y: list[list[float]] = []
        for j, part in enumerate(run["segments"]):
            request, source = load_shear(resolve(part["path"]), part, method, options)
            # Two disjoint exports from one EDR can have entirely different
            # signals. Multiple cuts within a single declared run are fine.
            for key in ("shear_history_sha256", "source_edr_sha256"):
                digest = source.get(key)
                if digest and owners.setdefault((key, digest), i) != i:
                    shared_sources.setdefault("shared_" + key, set()).add(digest)
            earlier = len(prefix_t)
            overlap = 0
            if earlier:
                times, values = request["time_ps"], request["observable"]
                dt = (
                    (prefix_t[-1] - prefix_t[0]) / (earlier - 1)
                    if earlier > 1
                    else (times[1] - times[0] if len(times) > 1 else 0.0)
                )
                if abs(times[0] - prefix_t[-1]) <= 1e-8 * dt:
                    if values[0] != prefix_y[-1]:
                        raise ValueError("Green-Kubo stream duplicate boundary sample has changed")
                    overlap = 1
                elif times[0] < prefix_t[-1]:
                    raise ValueError("Green-Kubo run requires ordered, non-overlapping segments")
                # GK validates the full retained time axis (including seams)
                # before accepting any products or yielding a result.
                prefix_t.extend(times[overlap:])
                prefix_y.extend(values[overlap:])
                request["time_ps"] = prefix_t
                request["observable"] = prefix_y
                del times, values
            if not state and len(request["time_ps"]) < minimum:
                if j == len(run["segments"]) - 1:
                    raise ValueError(
                        f"Green-Kubo run requires at least {minimum} unique samples for this max_lag"
                    )
                prefix_t, prefix_y = request["time_ps"], request["observable"]
                segments.append(
                    dict(
                        **source,
                        total=len(prefix_t),
                        appended=len(prefix_t) - earlier,
                        boundary_duplicates=overlap,
                    )
                )
                continue
            request.update(
                replica_id=run.get("replica_id"),
                trajectory_ref=run.get("trajectory_ref"),
                gk_stream_state=state,
            )
            if len(runs) > 1 or j < len(run["segments"]) - 1:
                request.update(curve_page={"limit": 0})
                request.pop("plateau_window_ps", None)
                request.pop("plateau_tolerance", None)
            result = evaluate(method, request)
            del request
            state = result.pop("gk_stream_state")
            samples = result.pop("stream_samples")
            if earlier:
                samples["appended"] -= earlier
                samples["boundary_duplicates"] = overlap
                prefix_t, prefix_y = [], []
            segments.append(dict(**source, **samples))
        states.append(state)
        sources.append(segments)
    if len(states) == 1:
        return dict(
            result,
            segments=sources[0],
            samples=state["samples"],
            state_sha256=state["sha256"],
            replica_id=run.get("replica_id"),
            trajectory_ref=run.get("trajectory_ref"),
        )
    review = dict(options, gk_stream_states=states, observable_unit="bar")
    review.pop("variable_volume", None)  # Already checked for each segment.
    review.setdefault("curve_page", {"limit": 128})
    ensemble = evaluate(method, review)
    ensemble["samples_appended"] = sum(state["samples"] for state in states)
    for member, segments in zip(ensemble["replicas"], sources, strict=True):
        member["segments"] = segments
    if shared_sources:
        ensemble.pop("replica_summary", None)
        ensemble.update(
            replica_summary_status="reused_shear_source",
            **{key: sorted(digests) for key, digests in shared_sources.items()},
        )
    return ensemble
