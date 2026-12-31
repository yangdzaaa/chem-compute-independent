"""Bind measured, unsmoothed pressure-tensor columns to the viscosity estimators."""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from itertools import pairwise
from pathlib import Path
from typing import Any

from .local_output import parse_md_artifacts, project_xvg

Record = dict[str, Any]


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
    components = ("Pres-XY", "Pres-XZ", "Pres-YZ")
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
    evidence = dict(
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
    result = dict(options, time_ps=time[start:stop])
    result.setdefault("curve_page", dict(limit=128))
    result[channel] = values[start:stop]
    result[channel + "_unit"] = "bar"
    return result, evidence
