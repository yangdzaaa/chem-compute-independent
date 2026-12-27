"""Fixed-charge CHE profiles from signed state energies sharing one reference."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from chem_compute_core.electrochemistry import (
    ElectrochemicalReservoirConvention,
    electrochemical_reservoir_corrections,
)
from pydantic import BaseModel, ConfigDict, Field


class _ProfileInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class Reservoir(_ProfileInput):
    potential_v: float
    scale: Literal["SHE", "RHE"]
    ph: float


class Consumption(_ProfileInput):
    """Cumulative counts from the common origin, never incremental step counts."""

    electrons: Annotated[int, Field(ge=0)]
    protons: Annotated[int, Field(ge=0)]


class CHEProfile(_ProfileInput):
    basis: Literal["cumulative_from_common_reference"]
    reference: Reservoir
    reference_ref: str = Field(min_length=1, max_length=256, pattern=r"\S")
    conditions: list[Reservoir] = Field(min_length=1, max_length=6)
    counts: dict[str, Consumption] = Field(min_length=2, max_length=24)


def che_profile(baseline: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Shift each declared state once. Connecting lines would imply unsupported barriers."""
    from chem_compute_core.scientific_plot import (
        PlotAxis,
        PlotDataset,
        PlotPage,
        PlotPoint,
        PlotSource,
        PlotStyle,
        ScientificPlot,
    )

    config = CHEProfile.model_validate(profile)
    if len(set(config.conditions)) != len(config.conditions):
        raise ValueError("che_duplicate_condition")
    rows = baseline["rows"]
    labels = [row["state_id"] for row in rows]
    if len(labels) != len(config.counts) or set(labels) != set(config.counts):
        raise ValueError("che_counts_must_match_states")
    temperature = baseline["temperature_k"]
    reference = config.reference
    series = []
    datasets = []
    for index, target in enumerate(config.conditions):
        convention = ElectrochemicalReservoirConvention(
            potential_scale=target.scale, potential_reference_scale=reference.scale,
        )
        points = []
        energies = []
        shifts = []
        sources = {}
        for x, row in enumerate(rows):
            name = row["state_id"]
            consumed = config.counts[name]
            try:
                electron, proton = electrochemical_reservoir_corrections(
                    convention=convention, electrons_consumed=consumed.electrons,
                    protons_consumed=consumed.protons, potential_v=target.potential_v,
                    potential_reference_v=reference.potential_v, ph=target.ph,
                    ph_reference=reference.ph, temperature_k=temperature,
                )
                energy = math.fsum((row["delta_g_ev"], electron, proton))
            except OverflowError as exc:
                raise ValueError("che_nonfinite_shift") from exc
            shifts.append({"state_id": name, "electron_ev": electron, "proton_ev": proton})
            energies.append(energy)
            if x:
                points.append(PlotPoint(x=x - 0.5, y=None))
            # Equal energies (especially the common origin) must not hide a condition.
            spacing = 0.8 / len(config.conditions)
            center = x + (index - (len(config.conditions) - 1) / 2) * spacing
            points.extend([
                PlotPoint(x=center - 0.4 * spacing, y=energy, point_id=name),
                PlotPoint(x=center + 0.4 * spacing, y=energy),
            ])
            sources[name] = {
                "evidence": row["evidence"], "baseline_ev": row["delta_g_ev"],
                "counts": consumed.model_dump(), "reference": reference.model_dump(),
                "condition": target.model_dump(), "temperature_k": temperature,
            }
        series.append({"condition": target.model_dump(), "energies_ev": energies, "shifts": shifts})
        datasets.append(PlotDataset(
            dataset_id=f"che-{index + 1}", points=points, y_unit="eV",
            label=f"{target.potential_v:g} V vs {target.scale}, pH {target.ph:g}",
            source=PlotSource(
                point_sources=sources, source_ref={"reference": config.reference_ref,
                    "method_profile": baseline["method_profile"]},
                data_note="Fixed-charge CHE levels relative to one reference. No transition barriers.",
            ),
        ))
    indexed = len(labels) > 10 or any(len(s) > 12 for s in labels)
    ticks = {float(i): str(i + 1) if indexed else s for i, s in enumerate(labels)}
    wide = len(labels) > 5 or sum(map(len, labels)) > 25 or len(datasets) > 2
    document = ScientificPlot(
        figure_id="che-free-energy", title=f"CHE free energy at {temperature:g} K",
        x_axis=PlotAxis(label="State index" if indexed else "Reaction state", tick_labels=ticks, minor_ticks=0),
        y_axis=PlotAxis(label="Relative free energy", unit="eV"),
        style=PlotStyle(page=PlotPage(width_mm=522.31) if wide else PlotPage()),
        datasets=datasets,
    )
    return {
        "basis": config.basis, "reference": reference.model_dump(), "reference_ref": config.reference_ref,
        "state_order": labels, "series": series, "unit": "eV", "temperature_k": temperature,
        "document": document.model_dump(mode="json"),
        "figure_identity": document.identity(),
    }
