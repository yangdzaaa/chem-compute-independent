"""Piecewise affine, fixed-pH CHE path comparison over a declared voltage window."""

import math
from itertools import pairwise
from typing import Any, Literal

from chem_compute_core.scientific_plot import (
    PlotAxis,
    PlotDataset,
    PlotPoint,
    PlotSource,
    ScientificPlot,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .free_energy_plot import path_sources


class PotentialComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)
    condition_index: int = Field(ge=0, description="Zero-based condition fixing pH and potential scale.")
    window_v: list[float] = Field(min_length=2, max_length=2, description="Increasing voltage bounds.")
    plot: Literal["largest_step_delta_g_ev", "net_delta_g_ev"] | None = None

    @model_validator(mode="after")
    def ordered(self) -> "PotentialComparison":
        if self.window_v[0] >= self.window_v[1]:
            raise ValueError("che_comparison_requires_increasing_window")
        return self


Row = dict[str, Any]


def _response(path: Row, anchor: float, window: list[float]) -> Row:
    result = {key: path[key] for key in (
        "path_id", "status", "bound", "limiting_steps", "limiting_potential_v",
        "potential_interval_v", "potential_independent_uphill", "blockers",
        "net_stoichiometry", "net_electrons_consumed", "net_protons_consumed",
    ) if key in path}
    if path["status"] == "unresolved":
        return dict(result, unresolved_steps=[
            s["step_id"] for s in path["steps"] if s["status"] != "balanced"
        ])
    left, right = window
    # Use the same voltage resolution as the CHE limiting-step comparison.
    # An endpoint tie is not evidence for an additional interior segment.
    def in_frame(value: float) -> float:
        nearest = min(window, key=lambda edge: abs(value - edge))
        return nearest if math.isclose(value, nearest, rel_tol=0, abs_tol=1e-12) else value

    steps = path["steps"]
    result["feasible_window_v"] = None
    if path["status"] == "resolved":
        lo, hi = path["potential_interval_v"]
        start = left if lo is None else max(left, in_frame(lo))
        end = right if hi is None else min(right, in_frame(hi))
        if start <= end:
            result["feasible_window_v"] = [start, end]
    limit = path["limiting_potential_v"]
    result["limit_in_window"] = limit is not None and left <= in_frame(limit) <= right

    # The upper envelope of the steps is convex. Equal slopes can only
    # tie or stay ordered. Pop a line if its winning interval has vanished.
    lines: dict[float, float] = {}
    for step in steps:
        slope = step["electrons_consumed"]
        lines[slope] = max(lines.get(slope, -math.inf), step["delta_g_ev"])
    hull: list[tuple[float, float, float]] = []
    for slope, intercept in sorted(lines.items()):
        crossing = -math.inf
        while hull:
            previous, value, begins = hull[-1]
            crossing = anchor + (value - intercept) / (slope - previous)
            if crossing > begins:
                break
            hull.pop()
        hull.append((slope, intercept, crossing if hull else -math.inf))
    switches = [v for _, _, v in hull if left < in_frame(v) < right]

    def point(voltage: float) -> Row:
        energies = {s["step_id"]: s["delta_g_ev"] + (voltage - anchor) * s["electrons_consumed"]
                    for s in steps}
        largest = max(energies.values())
        # Use the same per-extent roundoff scale as the path feasibility check.
        active = [
            s["step_id"] for s in steps
            if largest - energies[s["step_id"]] <= 1e-12 * max(map(abs, s["stoichiometry"].values()))
        ]
        return dict(potential_v=voltage, largest_step_delta_g_ev=largest,
                    largest_steps=active, net_delta_g_ev=math.fsum(energies.values()))

    def step_response(step: Row) -> Row:
        # This is a root of one signed step, not a switch of the upper envelope.
        slope = step["electrons_consumed"]
        root = in_frame(anchor - step["delta_g_ev"] / slope) if slope else None
        return dict(
            step_id=step["step_id"], stoichiometry=step["stoichiometry"],
            delta_g_at_condition_ev=step["delta_g_ev"], slope_ev_per_v=slope,
            zero_in_window_v=root if root is not None and left <= root <= right else None,
            uphill_side_of_zero="above" if slope > 0 else "below" if slope < 0 else None,
        )

    vertices = [left, *switches, right]
    return dict(
        result, switches_v=switches, points=[point(v) for v in vertices],
        intervals=[
            dict(window_v=[a, b], largest_steps=point(a / 2 + b / 2)["largest_steps"])
            for a, b in pairwise(vertices)
        ],
        step_responses=[step_response(s) for s in steps],
    )


def compare_potentials(
    options: PotentialComparison, series: list[Row], temperature: float, states: dict[str, Row],
    reference: Row, reference_ref: str, method: str,
) -> Row:
    if options.condition_index >= len(series) or not series[options.condition_index].get("pathways"):
        raise ValueError("che_comparison_requires_condition_and_paths")
    selected = series[options.condition_index]
    condition = selected["condition"]
    paths = [_response(path, condition["potential_v"], options.window_v) for path in selected["pathways"]]
    for row, path in zip(paths, selected["pathways"], strict=True):
        if row["status"] != "unresolved":
            row["state_sources"] = path_sources(path["steps"], states)
    # Independent reaction differences can survive different absolute energy
    # zeroes. Preserve each trace, but flag unlike conventions before ranking.
    differences = []
    resolved = [row["state_sources"] for row in paths if "state_sources" in row]
    if len(resolved) > 1:
        for key in ("energy_reference", "standard_state", "method_version"):
            labels = {source[key] for group in resolved for source in group.values()
                      if source.get("sites") and isinstance(source.get(key), str)}
            if len(labels) > 1:
                differences.append(key)
    report: Row = dict(
        reference=reference, reference_ref=reference_ref, method_profile=method,
        differing_surface_conventions=differences, selectivity_evaluated=False,
        basis="as_written", kinetics_evaluated=False, condition=condition, temperature_k=temperature,
        **options.model_dump(), pathways=paths,
    )
    if not options.plot:
        return report
    datasets = []
    for index, row in enumerate(paths):
        if row["status"] == "unresolved":
            continue
        datasets.append(PlotDataset(
            dataset_id=f"response-{index + 1}", label=row["path_id"], x_unit="V", y_unit="eV",
            points=[PlotPoint(x=p["potential_v"], y=p[options.plot], point_id=str(i))
                    for i, p in enumerate(row["points"])],
            source=PlotSource(
                analysis_input_identity=dict(
                    condition=dict(condition, temperature_k=temperature), reference=reference, response=row,
                ),
                point_sources={str(i): p for i, p in enumerate(row["points"])},
                source_ref=dict(reference=reference_ref, method_profile=method),
                data_note="Signed CHE reaction energies as written. Not barriers or kinetic rate control.",
            ),
        ))
    if not datasets:
        return report
    title = f"CHE at {temperature:g} K, pH {condition['ph']:g}"
    if differences:
        title += "\nCheck before ranking: " + ", ".join(differences)
    document = ScientificPlot(
        figure_id="che-potential-comparison", title=title,
        x_axis=PlotAxis(label=f"Potential vs {condition['scale']}", unit="V"),
        y_axis=PlotAxis(label="Net reaction free energy" if options.plot == "net_delta_g_ev"
                        else "Largest step free energy", unit="eV"),
        datasets=datasets,
    )
    return dict(report, document=document.model_dump(mode="json"), figure_identity=document.identity())
