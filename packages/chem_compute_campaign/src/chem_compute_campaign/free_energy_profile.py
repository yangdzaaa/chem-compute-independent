"""CHE profiles and supported metal comparisons from signed state energies."""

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


class SiteComparison(_ProfileInput):
    support_id: str = Field(pattern=r"\S")
    support_formula: str = Field(pattern=r"\S")
    monomers: dict[str, str] = Field(min_length=1)
    energy_kind: Literal["electronic", "gibbs"]


def site_comparison(baseline: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Compare n M/S with Mn/S + (n-1) S. No gas/bulk convention is inferred."""
    from ase.formula import Formula

    config = SiteComparison.model_validate(profile)
    rows = baseline["rows"]
    by_id = {row["state_id"]: row for row in rows}
    info: dict[str, tuple[str, int, str]] = {}
    for row in rows:
        name = row["state_id"]
        if row.get("support_id") != config.support_id:
            raise ValueError(f"site_support_mismatch:{name}")
        if config.energy_kind == "electronic" and row["delta_frequency_ev"] != 0:
            raise ValueError(f"electronic_comparison_contains_thermal_term:{name}")
        if not row.get("net_formula"):
            raise ValueError(f"site_metal_formula_required:{name}")
        counts = Formula(row["net_formula"], strict=True).count()
        refs = row["reference_stoichiometry"]
        if len(counts) != 1 or len(refs) != 1:
            raise ValueError(f"single_element_site_series_required:{name}")
        metal, size = next(iter(counts.items()))
        reference, coefficient = next(iter(refs.items()))
        if metal not in config.monomers or size < 1 or coefficient != -size:
            raise ValueError(f"site_reference_per_atom_required:{name}")
        info[name] = metal, size, reference
    for metal, monomer in config.monomers.items():
        if monomer not in info or info[monomer][:2] != (metal, 1):
            raise ValueError(f"site_monomer_mismatch:{metal}")
        if not any(element == metal and n > 1 for element, n, _ in info.values()):
            raise ValueError(f"site_cluster_required:{metal}")
    comparisons = []
    for name, (metal, size, reference) in info.items():
        state = by_id[name]
        monomer = config.monomers[metal]
        single = by_id[monomer]
        if info[monomer][2] != reference or not math.isclose(
            state["delta_reference_ev"] / size, single["delta_reference_ev"], rel_tol=0, abs_tol=1e-8
        ):
            raise ValueError(f"site_reservoir_mismatch:{name}")
        total = state["delta_g_ev"]
        difference = total - size * single["delta_g_ev"]
        if not math.isfinite(difference):
            raise ValueError(f"site_comparison_nonfinite:{name}")
        comparisons.append({
            "metal": metal, "size": size, "state_id": name, "monomer_id": monomer,
            "reference": reference, "formation_ev": total, "formation_per_atom_ev": total / size,
            "aggregation_ev": difference if size > 1 else None,
            "relative_to_monomer_per_atom_ev": difference / size,
        })
    return {**config.model_dump(), "rows": comparisons, "kinetics_evaluated": False,
            "aggregation_reaction": "n M/S -> Mn/S + (n-1) S"}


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
