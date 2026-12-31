"""Editable coverage scatter with one self-contained record for source-table replay."""

import csv
import io
import json
from copy import deepcopy
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from chem_compute_core.scientific_plot import (
    PlotAxis,
    PlotDataset,
    PlotPoint,
    PlotSeriesStyle,
    PlotSource,
    ScientificPlot,
)

if TYPE_CHECKING:
    from .free_energy_profile import CHEProfile

Row = dict[str, Any]


def coverage_plot(table: Row, lookup: dict[str, Row], config: "CHEProfile", method: str) -> Row:
    selection = table.get("selection")
    if not selection:
        return {"status": "unavailable", "reason": "no_usable_coverage_states"}
    metric = selection["plot"]
    labels = {
        "cell_g_ev": "Adsorption free energy per cell",
        "average_g_ev": "Average free energy per adsorbate",
        "incremental_g_ev": "Incremental free energy of addition",
    }
    temperature = table["temperature_k"]
    ids = [row["state_id"] for row in table["rows"]]
    # Keep only inputs to this comparison, once per figure. Do not depend on
    # live calculation directories, pathway overlays or other selected states.
    replay = dict(
        baseline=dict(rows=[lookup[name] for name in ids], method_profile=method, temperature_k=temperature),
        profile=dict(config.model_dump(include={"basis", "reference", "reference_ref", "conditions"}),
                     counts={name: config.counts[name].model_dump() for name in ids}, coverage_series=selection),
    )
    digest = sha256(json.dumps(replay, sort_keys=True, allow_nan=False).encode()).hexdigest()
    datasets = []
    gas = selection.get("ideal_gas_sweep")
    count = len(gas["partial_pressures_bar"]) if gas else len(config.conditions)
    for index in range(count):
        if gas:
            pressure = gas["partial_pressures_bar"][index]
            label = f"{gas['reference_id']}: {pressure:g} bar"
        else:
            condition = config.conditions[index]
            label = f"{condition.potential_v:g} V vs {condition.scale}, pH {condition.ph:g}"
        points = []
        sources = {}
        for row in table["rows"]:
            name = row["state_id"]
            if gas:
                level = row["gas_conditions"][index]
                source = {k: v for k, v in level.items() if k not in labels}
                # Whole-cell stoichiometry need not equal the selected average or increment.
                source["metric_shift_ev"] = (
                    level[metric] - row["conditions"][0][metric] if level[metric] is not None else None
                )
            else:
                level = next(v for v in row["conditions"] if v["condition"] == condition.model_dump())
                source = dict(
                    potential_v=condition.potential_v, scale=condition.scale, ph=condition.ph,
                    reference_v=config.reference.potential_v, reference_scale=config.reference.scale,
                    reference_ph=config.reference.ph,
                )
            points.append(PlotPoint(point_id=name, x=row["occupied_fraction"], y=level[metric]))
            sources[name] = dict(
                temperature_k=temperature, **source, support_sha256=table["support"]["artifact_sha256"],
                metric=metric, adsorbate_count=row["adsorbate_count"], unit_formula=selection["unit_formula"],
                sites_per_cell=selection["sites_per_cell"], sites_per_adsorbate=selection["sites_per_adsorbate"],
                site_basis_ref=selection["site_basis_ref"], artifact_sha256=row["artifact_sha256"],
                **({k: row[k] for k in ("from_state", "increment_status", "previous_candidates")}
                   if metric == "incremental_g_ev" else {}),
            )
        datasets.append(PlotDataset(
            dataset_id=f"coverage-{index + 1}", points=points, y_unit="eV",
            label=label,
            style=PlotSeriesStyle(marker=("circle", "square", "triangle", "diamond", "cross", "circle")[index]),
            source=PlotSource(
                input_identity={"coverage": replay} if not index else {},
                source_ref={"reference": config.reference_ref, "method_profile": method},
                source_sha256=digest, point_sources=sources,
                data_note="Selected configurations, not an equilibrium isotherm. Null increments are unresolved.",
            ),
        ))
    if not any(p.y is not None for d in datasets for p in d.points):
        return {"status": "unavailable", "reason": "no_resolved_coverage_points"}
    document = ScientificPlot(
        figure_id="che-coverage-" + metric, kind="scatter", datasets=datasets,
        title=f"{'Ideal gas' if gas else 'CHE'} adsorption at {temperature:g} K",
        x_axis=PlotAxis(label="Occupied site fraction"),
        y_axis=PlotAxis(label=labels[metric], unit="eV"),
    )
    return dict(status="ok", document=document.model_dump(mode="json"), figure_identity=document.identity())


def _render(replay: Row) -> ScientificPlot:
    from .free_energy_profile import che_profile

    profile = che_profile(replay["baseline"], replay["profile"])
    plot = profile["coverage_energy_table"].get("plot", {})
    if plot.get("status") != "ok":
        raise ValueError("no_resolved_coverage_points")
    expected = ScientificPlot.model_validate(plot["document"])
    if "parent" in replay:
        parent = replay["parent"]
        if not isinstance(parent, dict) or set(parent) != {"source_revision", "source_figure_identity"}:
            raise ValueError("coverage_plot_source_mismatch")
        canonical = expected.datasets[0].source.input_identity["coverage"]
        canonical["parent"] = parent
        digest = sha256(json.dumps(canonical, sort_keys=True, allow_nan=False).encode()).hexdigest()
        for dataset in expected.datasets:
            source = dataset.source
            source.source_ref.update(**parent, derived_from="stored_coverage_ledger")
            source.source_sha256 = digest
            source.data_note = "Recomputed from a stored coverage ledger, not a fresh calculation or isotherm."
    return expected


def _checked_source(document: ScientificPlot) -> Row:
    """Validate the source and numbers before reusing a plot, allowing presentation edits."""
    if not document.datasets or document.kind != "scatter":
        raise ValueError("expected_che_coverage_scatter")
    replay = document.datasets[0].source.input_identity.get("coverage")
    if (not isinstance(replay, dict) or not isinstance(replay.get("baseline"), dict)
            or not isinstance(replay.get("profile"), dict)
            or not isinstance(replay["profile"].get("coverage_series"), dict)):
        raise ValueError("expected_che_coverage_scatter")
    expected = _render(replay)
    if document.figure_id != expected.figure_id or len(expected.datasets) != len(document.datasets):
        raise ValueError("coverage_plot_source_mismatch")
    for actual, original in zip(document.datasets, expected.datasets, strict=True):
        if (actual.points != original.points or actual.source != original.source
                or actual.dataset_id != original.dataset_id or actual.y_unit != "eV" or actual.x_unit is not None):
            raise ValueError("coverage_plot_source_mismatch")
    return replay


def recondition_coverage(document: ScientificPlot, revision: str, task: Row) -> ScientificPlot:
    """Change only the selected controls or plotted metric. Keep the entire original energy basis."""
    replay = deepcopy(_checked_source(document))
    profile = replay["profile"]
    series = profile["coverage_series"]
    gas = series.get("ideal_gas_sweep")
    key = "partial_pressures_bar" if gas else "conditions"
    if task.keys() - {"source_plot", key, "plot"} or not ({key, "plot"} & task.keys()):
        raise ValueError(f"coverage_replay_expects_{key}_or_plot")
    if key in task:
        (gas if gas else profile)[key] = task[key]
    if "plot" in task:
        series["plot"] = task["plot"]
    replay["parent"] = dict(source_revision=revision, source_figure_identity=document.identity())
    return _render(replay)


def coverage_csv(document: ScientificPlot) -> str:
    """Recheck the recorded inputs and ordinates, not cosmetic edits or live files."""
    from .kinetic_sweep_artifact import _cell

    _checked_source(document)
    rows = []
    identity = document.identity()
    for original in document.datasets:
        for point in original.points:
            assert point.point_id is not None
            rows.append({
                "dataset_id": original.dataset_id, "point_id": _cell(point.point_id),
                "x": point.x, "y": point.y, "x_basis": "occupied_site_fraction", "y_unit": "eV",
                **{"source." + k: _cell(v) for k, v in original.source.point_sources[point.point_id].items()},
                **{k: _cell(v) for k, v in original.source.source_ref.items()},
                "source_sha256": original.source.source_sha256, "figure_identity": identity,
            })
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()
