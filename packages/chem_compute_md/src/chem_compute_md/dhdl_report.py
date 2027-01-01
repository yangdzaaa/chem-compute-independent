"""Write measured native GROMACS free-energy diagnostics without rerunning the fit."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

from chem_compute_core.runtime_support import JsonDict
from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import render_plot

from .aimd_sampling_export import _write_new_bundle
from .bias_report import _style


def _table(rows: list[JsonDict]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def _estimates(result: JsonDict) -> tuple[str, str, list[JsonDict]]:
    """Map matrix rows back to native states; never plot a vector lambda as scalar."""
    native = result["gromacs_dhdl"]
    order = native["result_state_indices"]
    states = native["lambda_states"]
    rows = []
    if result["method"] == "ti" and "active_components" in result["uncertainty"]:
        for window in result["uncertainty"]["windows"]:
            for name, component in window["components"].items():
                rows.append(
                    dict(
                        state=window["state_index"],
                        x=window["state_index"],
                        value_kj_mol=component["mean_kj_mol"],
                        error_kj_mol=component["sem_kj_mol"],
                        series=name,
                        error_kind="block SEM" if component["sem_kj_mol"] is not None else None,
                    )
                )
        return "Native state", "Mean partial derivative", rows
    if result["method"] == "ti":
        for state, w in zip(order, result["uncertainty"]["windows"], strict=True):
            rows.append(
                dict(
                    state=state,
                    x=states[state][0],
                    value_kj_mol=w["mean_kj_mol"],
                    error_kj_mol=w["sem_kj_mol"],
                    series="Derivative",
                    error_kind="block SEM" if w["sem_kj_mol"] is not None else None,
                )
            )
        return "Lambda", "Mean dH/dlambda", rows
    if result["method"] == "bar":
        for pair in result["pairs"]:
            left, right = pair["state_indices"]
            rows.append(
                dict(
                    state=right,
                    from_state=left,
                    x=right,
                    value_kj_mol=pair["delta_kj_mol"],
                    error_kj_mol=pair["uncertainty"].get("sem_kj_mol"),
                    series="Adjacent BAR",
                    error_kind="block SEM"
                    if pair["uncertainty"].get("sem_kj_mol") is not None
                    else None,
                )
            )
        return "Destination state", "Adjacent free energy difference", rows
    targets = set(result["target_state_indices"])
    for i, state in enumerate(order):
        rows.append(
            dict(
                state=state,
                from_state=order[0],
                x=state,
                value_kj_mol=result["free_energy_differences_kj_mol"][0][i],
                error_kj_mol=result["uncertainty_kj_mol"][0][i],
                series="Unsampled" if i in targets else "Sampled",
                error_kind="MBAR standard uncertainty",
                weight_effective_sample_count=result["weight_effective_sample_count"][i],
            )
        )
    return (
        "Native state",
        f"Free energy relative to state {order[0]}",
        sorted(rows, key=lambda row: row["state"]),
    )


def write_dhdl_report(
    destination: Path, result: JsonDict, readiness: JsonDict, compact: bool
) -> JsonDict:
    native = result["gromacs_dhdl"]
    windows = native["windows"]
    data = json.dumps(
        dict(readiness=readiness, result=result), allow_nan=False, sort_keys=True
    ).encode()
    digest = hashlib.sha256(data).hexdigest()
    method = result["method"].upper()
    x, y, rows = _estimates(result)
    for row in rows:
        row["lambda_vector"] = native["lambda_states"][row["state"]]
    datasets = []
    for index, name in enumerate(dict.fromkeys(r["series"] for r in rows)):
        datasets.append(
            dict(
                dataset_id=f"series-{index}",
                label=name,
                x_unit="1",
                y_unit="kJ/mol",
                points=[
                    dict(
                        x=r["x"],
                        y=r["value_kj_mol"],
                        point_id=f"series-{index}-state-{r['state']}",
                        error=r["error_kj_mol"],
                    )
                    for r in rows
                    if r["series"] == name
                ],
                style=dict(marker="square" if index else "circle", marker_size_pt=6, width_pt=1.2),
                source=dict(
                    engine="md_analysis_free_energy",
                    source_sha256=digest,
                    source_ref=dict(file="analysis.json"),
                    data_note=result["limitations"],
                ),
            )
        )
    plot = ScientificPlot.model_validate(
        dict(
            figure_id="dhdl",
            kind="scatter",
            title=f"{method} at {result['temperature_k']:g} K",
            x_axis=dict(label=x, unit="1"),
            y_axis=dict(label=y, unit="kJ/mol"),
            style=_style() | dict(show_legend=len(datasets) > 1),
            datasets=datasets,
        )
    )
    sources = []
    for w in windows:
        diagnostics = w.get("sampling", {})
        sources.append(
            dict(
                state=w["state_index"],
                replica_id=w.get("replica_id"),
                lambda_vector=json.dumps(w["lambda_vector"]),
                start_ps=w["time_range_ps"][0],
                stop_ps=w["time_range_ps"][1],
                recorded_first_ps=w["recorded_time_range_ps"][0],
                recorded_last_ps=w["recorded_time_range_ps"][1],
                first_observation_ps=w["observed_time_range_ps"][0],
                last_observation_ps=w["observed_time_range_ps"][1],
                sample_count=w["sample_count"],
                retained_count=diagnostics.get("retained_sample_count"),
                time_effective_count=diagnostics.get("effective_sample_count"),
                segments=len(w.get("segments", [w])),
                duplicates_removed=w.get("overlap_rows_removed", 0),
            )
        )
    if any(w.get("production") for w in windows):
        for record, window in zip(sources, windows, strict=True):
            production = window.get("production", {})
            record.update(
                production_seed=production.get("seed"),
                tpr_sha256=production.get("tpr_sha256"),
                mdp_sha256=production.get("mdp_sha256"),
                production_binding_sha256=window.get("production_binding_sha256"),
            )
    files = [
        ("analysis.json", data),
        ("windows.csv", _table(sources)),
        ("estimates.csv", _table(rows)),
        ("dhdl.plot.json", plot.model_dump_json().encode()),
        ("dhdl.png", render_plot(plot, dpi=160)),
    ]
    order = native["result_state_indices"]
    if method == "TI" and "active_components" in result["uncertainty"]:
        components = result["uncertainty"]["active_components"]
        edges = []
        for segment in result["uncertainty"]["segments"]:
            edges.append(
                dict(
                    from_state=segment["from_state"],
                    to_state=segment["to_state"],
                    **{
                        f"step_{name}": value
                        for name, value in zip(components, segment["delta_lambda"], strict=True)
                    },
                    **{
                        f"delta_{name}_kj_mol": value
                        for name, value in zip(
                            components, segment["component_delta_kj_mol"], strict=True
                        )
                    },
                    delta_kj_mol=segment["delta_kj_mol"],
                )
            )
        files.append(("path-segments.csv", _table(edges)))
    if method == "MBAR":
        matrices = []
        targets = set(result["target_state_indices"])
        for i, source in enumerate(order):
            for j, target in enumerate(order):
                matrices.append(
                    dict(
                        from_state=source,
                        to_state=target,
                        from_sampled=i not in targets,
                        to_sampled=j not in targets,
                        delta_kj_mol=result["free_energy_differences_kj_mol"][i][j],
                        standard_uncertainty_kj_mol=result["uncertainty_kj_mol"][i][j],
                        directed_overlap=result["overlap"][i][j],
                    )
                )
        files.append(("state-pairs.csv", _table(matrices)))
    manifest: JsonDict = dict(
        schema_version="chem.compute.md.dhdl-report.v1",
        method=result["method"],
        temperature_k=result["temperature_k"],
        file_sha256={},
        window_count=len(windows),
        state_rows=native["result_state_indices"],
        scientific_qualification_passed=False,
        limitations=result["limitations"],
    )
    if method == "MBAR":
        link = result["overlap_diagnostics"].get(
            "weakest_adjacent_link_row_indices",
            result["overlap_diagnostics"].get("weakest_adjacent_link_state_indices"),
        )
        manifest["weakest_adjacent_sampled_native_states"] = (
            [order[i] for i in link] if link else None
        )
        manifest["overlap_status"] = result["overlap_diagnostics"]["identifiability"]
    path = Path(_write_new_bundle(destination, files, manifest, max_bytes=32 * 1024**2))
    report = dict(
        **manifest,
        manifest_path=str(path),
        manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    if compact:
        result = {
            k: v
            for k, v in result.items()
            if k
            in (
                "method",
                "temperature_k",
                "delta_kj_mol",
                "native_endpoints",
                "dhdl_exclusions",
                "scientific_qualification_passed",
                "limitations",
            )
        }
        result["estimates"] = rows
    return dict(result, report=report)
