"""Adapt validated molecular spectra to the existing portable plot format."""

from __future__ import annotations

from typing import Any

from chem_compute_core.molecular_analysis import identity
from chem_compute_core.scientific_plot import PlotStick, ScientificPlot

from .project_plots import plot_from_spectra


def _ensemble_row(group: dict[str, Any], sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Use the reported grid as-is. Only sticks need population factors."""
    if group["status"] != "available":
        raise ValueError("plot_requires_available_weighted_spectra:" + group["reason"])
    binding = group["request"]
    first = sources[group["members"][0]["case"]]
    members: list[dict[str, Any]] = []
    sticks: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []
    outputs = {}
    for member in group["members"]:
        row = sources[member["case"]]
        outputs[row["path"]] = {"sha256": member["source_sha256"]}
        members.append({
            **member, "path": row["path"], "sample_index": row.get("sample_index"),
            "analysis_id": row["analysis_id"], "first_stick_index": len(sticks),
            "sticks": row["sticks"],
        })
        omitted.extend({**item, "case": member["case"]} for item in row["omitted"])
        for line in row["sticks"]:
            sticks.append({
                "index": len(sticks), "x": line["x"], "weight": member["weight"] * line["weight"],
                "frequency_cm1": line.get("frequency_cm1"),
            })
    # Do not attribute this curve to the first conformer's file or segment.
    return {
        **{k: first[k] for k in ("engine", "reader", "request", "fwhm_unit", "wavelength_view")},
        **{k: group[k] for k in ("points", "status", "x_unit", "y_unit")},
        "path": binding["reaction_path"], "sha256": group["reaction_sha256"], "output_identity": outputs,
        "analysis_id": group["ensemble_analysis_id"], "processing_id": identity(group),
        "sticks": sticks, "omitted": omitted, "normalization_divisor": 1.0,
        "parameters": {
            **first["parameters"], "temperature_k": group["temperature_k"], "species": group["species"],
            "case_id": binding.get("case_id"), "spectral_case_id": binding.get("spectral_case_id"),
            "spectral_ensemble_analysis_id": group["spectral_ensemble_analysis_id"],
            "reaction_path": binding["reaction_path"], "members": members,
        },
    }


def batch_plot(report: dict[str, Any], selection: str) -> ScientificPlot:
    sources = report["rows"]
    if selection == "sources":
        rows = sources
    elif selection == "weighted" and report["weighted"]:
        rows = [_ensemble_row(group, sources) for group in report["weighted"]]
    else:
        raise ValueError("plot_series_requires_sources_or_declared_weighted_spectra")
    plot = plot_from_spectra(rows, report["analysis_id"])
    for dataset, row in zip(plot.datasets, rows, strict=True):
        settings = row["parameters"]
        if selection == "weighted":
            dataset.label = f"{settings['species']} · {settings['temperature_k']:g} K"
            if settings["case_id"]:
                dataset.label += f" · {settings['case_id']}"
        if settings["kind"] == "ir":
            dataset.raw_sticks = [
                PlotStick(mode_index=s.get("mode_index", s["index"]), frequency_cm1=s["frequency_cm1"],
                          intensity_km_mol=s["weight"]) for s in row["sticks"]
            ]
    return plot
