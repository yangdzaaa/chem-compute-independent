"""Adapt validated molecular spectra to the existing portable plot format."""

from __future__ import annotations

from math import ceil, floor, log10
from pathlib import PurePosixPath
from typing import Any

from chem_compute_core.molecular_analysis import identity
from chem_compute_core.scientific_plot import PlotStick, ScientificPlot

from .project_plots import plot_from_spectra


def _nmr_conditions(row: dict[str, Any]) -> dict[str, Any]:
    """Keep user declarations separate from the printed calculation route."""
    spec = row["request"]
    return {
        **{k: row[k] for k in ("case", "route", "task_id", "task_analysis_id", "calculation_id") if k in row},
        "declared_model": {k: spec[k] for k in ("method", "basis", "environment", "solvation_model") if k in spec},
        **{k: row[k] for k in ("sample_environment_checked", "manual_reference_environment") if k in row},
        "reference_origin": "calculated" if "nmr_reference" in row else "manual",
    }


def _ensemble_row(group: dict[str, Any], sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Use the reported grid as-is. Only sticks need population factors."""
    if group["status"] != "available":
        raise ValueError("plot_requires_available_weighted_spectra:" + group["reason"])
    binding = group["request"]
    exchange = group.get("nmr_exchange") == "fast"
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
            "analysis_id": row["analysis_id"], **({} if exchange else {"first_stick_index": len(sticks)}),
            "sticks": row["sticks"],
            **(_nmr_conditions(row) if row["kind"] == "nmr" else {}),
        })
        omitted.extend({**item, "case": member["case"]} for item in row["omitted"])
        if exchange:
            continue
        for line in row["sticks"]:
            sticks.append({
                "index": len(sticks), "x": line["x"], "weight": member["weight"] * line["weight"],
                "frequency_cm1": line.get("frequency_cm1"),
            })
    settings = first["parameters"]
    if exchange:
        # A line belongs to a graph site, not to a contributing molecule.
        sticks = group["sticks"]
        settings = {**group["parameters"], "nmr_exchange": "fast", "site_index_basis": group["site_index_basis"],
                    "calibration": group["calibration"], "raw_sticks": sticks}
    # Do not attribute this curve to the first conformer's file or segment.
    return {
        **{k: first[k] for k in ("engine", "reader", "request", "fwhm_unit", "wavelength_view")},
        **{k: group[k] for k in ("points", "status", "x_unit", "y_unit")},
        **({"nmr_reference": first["nmr_reference"]} if "nmr_reference" in first else {}),
        "path": binding["reaction_path"], "sha256": group["reaction_sha256"], "output_identity": outputs,
        "analysis_id": group["ensemble_analysis_id"], "processing_id": identity(group),
        "sticks": sticks, "omitted": omitted, "normalization_divisor": 1.0,
        "parameters": {
            **settings, "temperature_k": group["temperature_k"], "species": group["species"],
            "case_id": binding.get("case_id"), "spectral_case_id": binding.get("spectral_case_id"),
            "spectral_ensemble_analysis_id": group["spectral_ensemble_analysis_id"],
            **({"spectral_case_temperature_k": group["spectral_case_temperature_k"]}
               if "spectral_case_temperature_k" in group else {}),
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
    trace = report.get("experimental_trace")
    if trace and trace["status"] != "available":
        raise ValueError(trace["reason"])
    if trace and "weighted_maxima" in trace:
        if selection != "weighted":
            raise ValueError("post_weighting_normalization_requires_weighted_display")
        for row, maximum in zip(rows, trace["weighted_maxima"], strict=True):
            # _ensemble_row built a presentation row; replace its points
            # instead of mutating the shared, physically weighted array.
            row["parameters"].update(normalize=True, normalization_stage="after_weighting",
                                     weighted_y_unit=row["y_unit"])
            row.update(y_unit="relative", normalization_divisor=maximum,
                       processing_id=identity([row["processing_id"], "after_weighting", maximum]),
                       points=[{"x": p["x"], "y": p["y"] / maximum} for p in row["points"]])
    plot = spectrum_plot(rows, report["analysis_id"], weighted=selection == "weighted")
    if selection == "sources":
        for alignment in report.get("comparisons", []):
            if alignment.get("kind") == "nmr" and alignment["status"] == "compared":
                for case in (alignment["left"], alignment["right"]):
                    evidence = plot.datasets[case].source.spectrum_parameters
                    evidence.setdefault("nmr_comparisons", []).append(alignment)
    if trace:
        from chem_compute_core.scientific_plot import PlotDataset, PlotSeriesStyle, PlotSource

        info = trace["source"]
        measured = PlotSource(
            output_origin="experimental_csv", source_sha256=info["sha256"],
            output_identity={info["path"]: {"sha256": info["sha256"]}},
            point_sources={str(row["row"]): row for row in trace["readings"]},
            spectrum_parameters={k: v for k, v in trace.items() if k not in ("points", "readings")},
            data_note="Measured absorbance. Each series divided by its own sampled maximum; shape only.",
        )
        plot.datasets.append(PlotDataset(
            dataset_id="measured", label="Measured · " + info["label"], x_unit=trace["x_unit"],
            y_unit=trace["y_unit"], points=trace["points"], source=measured,
            style=PlotSeriesStyle(color="#222222", dash="dash-dot"),
        ))
        plot.y_axis.label = "Individually normalized intensity"
        plot.title += " · shape comparison"
    return plot


def spectrum_plot(rows: list[dict[str, Any]], figure_id: str, *, weighted: bool = False) -> ScientificPlot:
    if (rows and all(row.get("parameters", {}).get("kind") == "nmr" for row in rows)
            and any(row["request"].get("isotope") != rows[0]["request"].get("isotope") for row in rows)):
        raise ValueError("plot_requires_matching_declared_nmr_isotope")
    if (any(row.get("parameters", {}).get("nmr_exchange") == "fast" for row in rows)
            and any(row["parameters"].get("calibration") != rows[0]["parameters"].get("calibration") for row in rows)):
        raise ValueError("plot_requires_common_fast_exchange_calibration")
    plot = plot_from_spectra(rows, figure_id)
    for dataset, row in zip(plot.datasets, rows, strict=True):
        settings = row["parameters"]
        if not weighted and "case" in row:
            # A replay can select and reorder cases. Keep the table's IDs
            # instead of the generic plotter's one-based display positions.
            settings_meta = dataset.source.spectrum_parameters
            settings_meta.update({k: row[k] for k in ("case", "route") if k in row})
            if len(rows) > 1 or "archive_source" in row:
                dataset.label = f"{row['engine'].upper()} · case {row['case']}"
                origin = row.get("task_id") or "/".join(PurePosixPath(row.get("path", "")).parts[-2:])
                if origin:
                    dataset.label += " · " + (origin if len(origin) <= 36 else "…" + origin[-35:])
        if weighted:
            dataset.label = f"{settings['species']} · {settings['temperature_k']:g} K"
            if settings.get("nmr_exchange") == "fast":
                dataset.label += f" · {row['request']['isotope']} · fast exchange"
            if settings["case_id"]:
                dataset.label += f" · {settings['case_id']}"
        elif settings["kind"] in {"uv_vis", "raman"}:
            dataset.source.spectrum_parameters["raw_sticks"] = row["sticks"]
            if "archive_source" in row:
                dataset.source.spectrum_parameters["archive_source"] = row["archive_source"]
        if settings["kind"] == "nmr":
            evidence = dataset.source.spectrum_parameters
            if "isotope" in row["request"]:
                evidence["declared_isotope"] = row["request"]["isotope"]
            if "nmr_followup" in row:
                evidence["nmr_followup"] = row["nmr_followup"]
            if "nmr_reference" in row:
                evidence["nmr_reference"] = row["nmr_reference"]
                evidence["reference_ppm"] = row["nmr_reference"]["shielding_ppm"]
            if not weighted:
                evidence["raw_sticks"] = row["sticks"]
                if row.get("kind") == "nmr":
                    evidence.update(_nmr_conditions(row))
                    if row.get("sample_environment_checked"):
                        dataset.label += f" · sample {row['request']['environment']}"
                    if medium := row.get("manual_reference_environment"):
                        dataset.label += f" · manual ref in {medium}"
                    if len(rows) > 1:
                        sigma = evidence["reference_ppm"]
                        dataset.label += f" · {evidence['reference_origin']} ref shielding {sigma} ppm"
        if settings["kind"] in {"ir", "raman", "uv_vis"}:
            missing = {"unreported_raman_activity", "missing_or_invalid_energy_or_oscillator_strength"}
            if any(o["reason"] in missing or o.get("missing_positive_mode") for o in row["omitted"]):
                dataset.label += " · partial"
                dataset.source.data_status = "partial"
        if settings["kind"] == "ir":
            dataset.raw_sticks = [
                PlotStick(mode_index=s.get("mode_index", s["index"]), frequency_cm1=s["frequency_cm1"],
                          intensity_km_mol=s["weight"]) for s in row["sticks"]
            ]
    return plot


def _level_title(label: str, conditions: dict[str, Any], cases: str = "") -> str:
    suffix = f" · {cases}" if cases else ""
    if high := conditions.get("single_point_model"):
        suffix += f" · SP {high['method']}/{high['basis']}"
    return f"{label} · {conditions['temperature_k']:g} K · {conditions['target']}{suffix}"


def _level_value(y: float) -> str:
    return f"{y:+.3g}" if y and (abs(y) < .005 or abs(y) >= 10000) else f"{y:+.2f}"


def _energy_step(span: float) -> float:
    base = 10.0 ** floor(log10(span / 6))
    return next((k * base for k in (1, 2, 2.5, 5) if k * base >= span / 6), 10 * base)


def _label_levels(plot: ScientificPlot) -> ScientificPlot:
    """Label plateaus in their own columns; a six-row legend can obscure the levels."""
    from chem_compute_core.scientific_plot import PlotAnnotation

    values = [d.points[0].y for d in plot.datasets if d.points[0].y is not None]
    lower, upper = min(values), max(values)
    span = max(upper - lower, .001) if upper > lower else 1.0
    plot.y_axis.major_step = _energy_step(span)
    plot.y_axis.bounds = (lower - .08 * span, upper + .12 * span)
    plot.style.show_legend = False
    plot.style.title_font.size_pt = 14
    plot.style.annotation_font.size_pt = 12
    plot.style.axis_font.size_pt = 18
    plot.style.tick_font.size_pt = 15
    for dataset, y in zip(plot.datasets, values, strict=True):
        plot.annotations.append(PlotAnnotation(
            annotation_id=dataset.dataset_id + ".value", dataset_id=dataset.dataset_id,
            x=dataset.points[0].x, y=y + span * .02, text=_level_value(y),
        ))
    return plot


def _paired_levels(report: dict[str, Any], selection: dict[str, Any]) -> ScientificPlot:
    pair, label = selection["compare"], selection.get("label")
    if ("case_id" in selection or not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
            or not isinstance(label, str)):
        raise ValueError("plot_reaction_requires_label_and_ordered_pair")
    matches = [
        row for row in report.get("comparisons", [])
        if row["status"] == "compared" and [row["left"], row["right"]] == pair
        and (label in row.get("forward_barrier_shift_kj_mol", {})
             or (row.get("kind") == "single_point_correction" and label in row["right_minus_left_kj_mol"]))
    ]
    if len(matches) != 1:
        raise ValueError("plot_requires_unique_compared_barriers")
    comparison = matches[0]
    first, second = [reaction_plot(report, {"case_id": case, "label": label}) for case in pair]
    for plot, side, case, offset, color in (
        (first, "left", pair[0], -.19, "#0072B2"), (second, "right", pair[1], .19, "#D55E00"),
    ):
        for i, data in enumerate(plot.datasets):
            data.dataset_id = f"{side}.{data.dataset_id}"
            data.label = f"{case} · {data.label}"
            data.style.color = color
            for point, extent in zip(data.points, (-.15, .15), strict=True):
                point.x = i + offset + extent
            for evidence in data.source.point_sources.values():
                evidence["comparison"] = comparison
    conditions = second.datasets[0].source.point_sources["left"]["conditions"]
    return _label_levels(ScientificPlot(
        figure_id=identity([report["analysis_id"], selection, "paired-gibbs-levels-v2"]),
        title=_level_title(label, conditions, f"{pair[0]} (left) vs {pair[1]} (right)"),
        x_axis=first.x_axis, y_axis=first.y_axis, datasets=first.datasets + second.datasets,
    ))


def _level_member(member: dict[str, Any]) -> dict[str, Any]:
    from chem_compute_core.molecular_irc import irc_witnesses

    evidence = {k: member[k] for k in (
        "species", "path", "sha256", "segment_index", "g_hartree", "weight", "state", "atom_map", "spin_check",
        "candidate_id", "degeneracy", "optimization", "single_point", "irc_mode_source", "irc_mode_alignment",
        "followup_summary",
    ) if k in member}
    if paths := irc_witnesses(member):
        evidence["irc_witnesses"] = paths
    return evidence


def _level_sources(members: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    sources = {}
    for member in members:
        for record in (member, *member.get("irc_witnesses", [])):
            for source in (record, record.get("followup_summary"), record.get("trajectory"), record.get("optimization"),
                           record.get("single_point"), record.get("irc_mode_source")):
                if source and "path" in source and "sha256" in source:
                    sources[source["path"]] = {"sha256": source["sha256"]}
    return sources


def _paired_populations(report: dict[str, Any], selection: dict[str, Any]) -> ScientificPlot:
    pair, name = selection["compare"], selection["species"]
    quantity = selection["quantity"]
    energy = quantity == "relative_g_kj_mol"
    if "case_id" in selection or not isinstance(pair, list) or len(pair) != 2:
        raise ValueError("plot_ensemble_pair_requires_ordered_cases")
    matches = [
        row for row in report.get("comparisons", [])
        if row.get("kind") in ("temperature_populations", "single_point_populations") and row["status"] == "compared"
        and [row["left"], row["right"]] == pair
    ]
    if len(matches) != 1:
        raise ValueError("plot_requires_unique_compared_populations")
    change = matches[0]
    mapping = [row for row in change["population_changes"] if row["species"] == name]
    if not mapping:
        raise ValueError("compared_ensemble_species_required")
    if energy and any("reference_rule" not in row for row in mapping):
        raise ValueError("checked_common_reference_required")
    first, second = [ensemble_plot(report, dict(species=name, quantity=quantity, case_id=key)) for key in pair]
    left, right = first.datasets[0], second.datasets[0]
    for side, data, color in (("left", left, "#0072B2"), ("right", right, "#D55E00")):
        data.dataset_id = side + "." + quantity
        data.label = f"{change[side + '_temperature_k']:g} K"
        if change["kind"] == "single_point_populations":
            low = data.source.field_parameters["conditions"]
            model = low.get("single_point_model", low)
            data.label += f" · {model['method']}/{model['basis']}"
        data.style.color = color
        if energy:
            index = mapping[0]["reference_" + side + "_index"]
            data.label += f" · zero #{index}"
            data.source.data_note = (
                "Zero is the lowest-G conformer of the first case, evaluated at each condition. "
                "No degeneracy term is subtracted from individual G values."
            )
            data.source.field_parameters.update(
                selection=selection, reference_index=index,
                reference_stationary_identity=mapping[0]["reference_stationary_identity"],
            )
        # Point IDs remain the original
        # per-case indices so that links to the table are still valid.
        data.points = [data.points[row[side + "_index"]] for row in mapping]
        for point, row in zip(data.points, mapping, strict=True):
            point.x = row["left_index"]
            if energy:
                point.y = row["left_relative_g_kj_mol" if side == "left" else "right_relative_g_same_reference_kj_mol"]
                evidence = data.source.point_sources[str(point.point_id)]
                evidence["local_relative_g_kj_mol"] = evidence.pop("relative_g_kj_mol")
                evidence["local_reference_index"] = evidence.pop("reference_conformer_index")
                evidence.update(relative_g_kj_mol=point.y, reference_conformer_index=row["reference_" + side + "_index"])
            data.source.point_sources[str(point.point_id)]["comparison"] = row
    first.figure_id = identity([report["analysis_id"], selection, "population-pair-v1"])
    first.title = f"{name} · {pair[0]} vs {pair[1]}"
    first.datasets.append(right)
    first.x_axis.label = "Conformer index in first case (zero-based)"
    first.style.show_legend = True
    first.style.legend_position = "upper right"
    first.style.legend_font.size_pt = 12
    if energy:
        first.title += f" · zero: {pair[0]} minimum"
        values = [p.y for d in first.datasets for p in d.points if p.y is not None]
        span = max(values) - min(values) or 1
        first.y_axis.bounds = (min(values) - .1 * span, max(values) + .35 * span)
    else:
        first.y_axis.bounds = (0, 120)
        first.y_axis.tick_labels = {i: str(i) for i in range(0, 101, 20)}
    return first


def ensemble_plot(report: dict[str, Any], selection: dict[str, Any]) -> ScientificPlot:
    """Display a complete population, without inventing a reaction or interpolating conformers."""
    from chem_compute_core.scientific_plot import PlotAxis, PlotDataset, PlotPoint, PlotSource

    if not isinstance(selection, dict) or selection.keys() - {"case_id", "species", "quantity", "compare"}:
        raise ValueError("plot_ensemble_requires_species_quantity_and_optional_case_id")
    name, quantity = selection.get("species"), selection.get("quantity")
    if not isinstance(name, str) or not name or quantity not in ("weight", "relative_g_kj_mol"):
        raise ValueError("plot_ensemble_requires_species_and_weight_or_relative_g_kj_mol")
    if "compare" in selection:
        return _paired_populations(report, selection)
    run = report
    if "runs" in report:
        runs = [row for row in report["runs"] if row["id"] == selection.get("case_id")]
        if "case_id" not in selection or len(runs) != 1 or runs[0]["status"] == "blocked":
            raise ValueError("plot_ensemble_requires_available_case_id")
        run = runs[0]
    elif "case_id" in selection:
        raise ValueError("plot_case_id_requires_cases")
    group = run["ensembles"].get(name)
    if not run["conditions"].get("ensemble_only") or not group or group["status"] != "complete":
        raise ValueError("plot_requires_complete_conformer_ensemble")
    members = [
        {**_level_member(row), **{k: row[k] for k in (
            "index", "stationary_identity", "optimized_id", "task_id", "task_analysis_id", "calculation_id",
            "relative_g_kj_mol", "reference_conformer_index", "route_corrections", "thermal_block",
        ) if k in row}}
        for row in run["conformers"] if row["species"] == name and row["status"] == "used"
    ]
    population = quantity == "weight"
    label, unit = ("Population", "%") if population else ("Relative Gibbs energy", "kJ/mol")
    source = PlotSource(
        engine=run["engine"], parser_contract=run["reader"], analysis_id=run["analysis_id"],
        data_status="complete", output_identity=_level_sources(members),
        point_sources={str(m["index"]): m for m in members},
        field_parameters=dict(selection=selection, conditions=run["conditions"], ensemble=group),
        data_note=("Degeneracy-weighted Boltzmann population in percent." if population else
                   "Relative to the lowest conformer Gibbs energy, without a degeneracy shift."),
    )
    values = [100 * m["weight"] if population else m["relative_g_kj_mol"] for m in members]
    series = PlotDataset(
        dataset_id=quantity, label=name, y_unit=unit, source=source,
        points=[PlotPoint(x=m["index"], y=y, point_id=str(m["index"]))
                for m, y in zip(members, values, strict=True)],
    )
    series.style.color = "#0072B2" if population else "#D55E00"
    plot = ScientificPlot(
        figure_id=identity([report["analysis_id"], selection, "ensemble-bars-v1"]), kind="bar",
        title=_level_title(name, run["conditions"], str(run.get("id", ""))),
        x_axis=PlotAxis(label="Conformer index (zero-based)", bounds=(-.5, len(members)-.5),
                        major_step=ceil(len(members)/12), minor_ticks=0),
        y_axis=PlotAxis(label=label, unit=unit, bounds=(0, 100 if population else (max(values) or 1)*1.1)),
        datasets=[series],
    )
    plot.style.show_legend = False
    plot.style.axis_font.size_pt = 16
    plot.style.tick_font.size_pt = 13
    return plot


def reaction_plot(report: dict[str, Any], selection: dict[str, Any] | None) -> ScientificPlot:
    """Draw stationary Gibbs levels only. Neither an electronic IRC trace nor an interpolation."""
    from chem_compute_core.scientific_plot import PlotAxis, PlotDataset, PlotPoint, PlotSource

    if selection is None:
        selection = {}
    if not isinstance(selection, dict) or selection.keys() - {"case_id", "label", "compare"}:
        raise ValueError("plot_reaction_requires_label_and_optional_case_id")
    if "compare" in selection:
        return _paired_levels(report, selection)
    run = report
    if "runs" in report:
        runs = [r for r in report["runs"] if r["id"] == selection.get("case_id")]
        if len(runs) != 1 or runs[0]["status"] == "blocked":
            raise ValueError("plot_reaction_requires_available_case_id")
        run = runs[0]
    elif "case_id" in selection:
        raise ValueError("plot_case_id_requires_cases")
    rows = [r for r in run["reactions"] if "label" not in selection or r["label"] == selection["label"]]
    if len(rows) != 1:
        raise ValueError("plot_reaction_requires_unique_label")
    row = rows[0]
    if row["status"] != "complete" or "delta_g_kj_mol" not in row or "exchange" in row or "kind" in row:
        raise ValueError("plot_requires_complete_stoichiometric_reaction")
    levels = [("Reactants", row["reactants"], 0.0)]
    if "ts" in row:
        levels.append(("TS", {row["ts"]: 1}, row["forward_barrier_kj_mol"]))
    levels.append(("Products", row["products"], row["delta_g_kj_mol"]))
    datasets = []
    for i, (role, coefficients, y) in enumerate(levels):
        members = [
            _level_member(m)
            for m in run["conformers"] if m["status"] == "used" and m["species"] in coefficients
        ]
        evidence = dict(
            case_id=run.get("id"), conditions=run["conditions"], reaction=row, members=members,
            coefficients=coefficients, level=role, ensemble_g_hartree={
                name: run["ensembles"][name]["g_hartree"] for name in coefficients},
        )
        datasets.append(PlotDataset(
            dataset_id=role, label=f"{role}: {_level_value(y)}", y_unit="kJ/mol",
            points=[PlotPoint(x=i-.28, y=y, point_id="left"), PlotPoint(x=i+.28, y=y, point_id="right")],
            source=PlotSource(
                engine=run["engine"], parser_contract=run["reader"], analysis_id=run["analysis_id"],
                point_sources={"left": evidence, "right": evidence}, data_status="complete",
                data_note="Relative ensemble Gibbs energy; stationary levels, not an IRC trajectory.",
                output_identity=_level_sources(members),
            ),
        ))
    return _label_levels(ScientificPlot(
        figure_id=identity([report["analysis_id"], selection, "gibbs-levels-v2"]),
        title=_level_title(row["label"], run["conditions"], str(run.get("id", ""))),
        x_axis=PlotAxis(label="Stationary states", tick_labels={i: v[0] for i, v in enumerate(levels)},
                        major_step=1, bounds=(-.5, len(levels)-.5)),
        y_axis=PlotAxis(label="Relative Gibbs energy", unit="kJ/mol"), datasets=datasets,
    ))


def irc_iteration_plot(engine: str, report: dict[str, Any]) -> ScientificPlot:
    """Discrete ORCA optimizations, not a reaction coordinate or a Gibbs barrier."""
    from chem_compute_core.scientific_plot import PlotAxis, PlotDataset, PlotPoint, PlotSource

    model = report.get("electronic_model")
    if (engine != "orca" or report["status"] != "matched" or not model
            or report.get("energy_scope") != "molecular"):
        raise ValueError("irc_plot_requires_matched_molecular_orca_paths_and_model")
    datasets = []
    energies: list[float] = []
    last = 0
    for direction in ("forward", "reverse"):
        record = report["records"][direction]
        iterations = record.get("irc_iterations")
        if not iterations or len(iterations) != record["trajectory"]["frame_count"]:
            raise ValueError(direction + "_confirmed_irc_iterations_required")
        points = [PlotPoint(point_id=str(row["iteration"]), x=row["iteration"], y=row["energy_hartree"])
                  for row in iterations]
        energies.extend(row["energy_hartree"] for row in iterations)
        last = max(last, iterations[-1]["iteration"])
        source = PlotSource(
            engine=engine, parser_contract=record["reader"], segment_index=record["segment"]["segment_index"],
            output_identity={file["path"]: {"sha256": file["sha256"]} for file in (record, record["trajectory"])},
            data_status="complete", analysis_id=identity([engine, model, direction, record]),
            data_note="Printed IRC iteration energies in Eh, checked against displaced XYZ frames. No TS energy.",
            field_parameters=dict(electronic_model=model, direction=direction, endpoint=report["assignment"][direction],
                                  state=record["state"], atom_map=record["atom_map"], segment=record["segment"],
                                  path=record["path"], trajectory=record["trajectory"]),
            point_sources={str(row["iteration"]): row for row in iterations},
        )
        series = PlotDataset(
            dataset_id=direction, label=direction + " to " + report["assignment"][direction],
            y_unit="Eh", points=points, source=source,
        )
        forward = direction == "forward"
        series.style.marker = "circle" if forward else "square"
        series.style.marker_hollow = not forward
        series.style.marker_size_pt = 7 if forward else 11
        series.style.color = "#0072B2" if forward else "#D55E00"
        datasets.append(series)
    lo, hi = min(energies), max(energies)
    width = max(hi - lo, 1e-6)
    # Spell out the absolute Hartree ticks: an automatic axis offset could
    # otherwise make this look like a profile relative to an unobserved TS.
    bottom, top = lo - .1 * width, hi + .28 * width
    step = _energy_step(top - bottom)
    decimals = max(1, 1 - floor(log10(step)))
    ticks = {i*step: f"{i*step:.{decimals}f}" for i in range(ceil(bottom/step), floor(top/step) + 1)}
    pad = max(.15, last * .04)
    plot = ScientificPlot(
        figure_id=identity(["irc-iterations-v1", report]), kind="scatter",
        title=f"ORCA IRC optimization · {model['method']}/{model['basis']} · {model['environment']}",
        x_axis=PlotAxis(label="Iteration within branch (0 = first displacement)", minor_ticks=0,
                        major_step=max(1, (last + 9) // 10), bounds=(-pad, last + pad)),
        y_axis=PlotAxis(label="Electronic energy", unit="Eh", bounds=(bottom, top), tick_labels=ticks),
        datasets=datasets,
    )
    plot.style.legend_position = "upper left"
    plot.style.legend_font.size_pt = 12
    plot.style.axis_font.size_pt = 16
    plot.style.tick_font.size_pt = 13
    return plot


def save_irc_plot(
    service: Any, request: dict[str, Any], engine: str, report: dict[str, Any],
) -> dict[str, Any]:
    try:
        plot = irc_iteration_plot(engine, report)
    except ValueError as error:
        return {"status": "blocked", "reason": str(error)}
    saved: dict[str, Any] = service._save_plot(request, plot)
    return saved


def torsion_plot(report: dict[str, Any]) -> ScientificPlot:
    """Acquisition order per traverse; never draw through a missing or ambiguous step."""
    from chem_compute_core.scientific_plot import PlotAxis, PlotDataset, PlotPoint, PlotSource

    review, source = report["scan_peak_review"], report["scan_source"]
    datasets = []
    for i, branch in enumerate(review["branches"], 1):
        rows = [report["frames"][j] for j in branch["frame_indices"]]
        trace = PlotSource(
            engine="gaussian", analysis_id=report["analysis_id"], segment_index=source["segment_index"],
            source_sha256=source["sha256"], parser_contract=source["parser_version"],
            data_note=review["scope"], data_status="sampled",
            field_parameters=dict(scan=source, reference_hartree=review["reference_hartree"]),
            point_sources={str(r["scan_point"]): dict(frame_index=r["frame_index"], energy_hartree=r["energy_hartree"])
                           for r in rows},
        )
        series = PlotDataset(
            dataset_id=f"branch-{i}", label=f"{i} {branch['direction']}", x_unit="degree", y_unit="kJ/mol",
            points=[PlotPoint(point_id=str(r["scan_point"]), x=r["unwrapped_degree"],
                              y=r["above_sampled_minimum_kj_mol"]) for r in rows], source=trace,
        )
        series.style.marker = "circle" if branch["direction"] == "increasing" else "square"
        series.style.color = "#0072B2" if branch["direction"] == "increasing" else "#D55E00"
        datasets.append(series)
    return ScientificPlot(
        figure_id=identity(["relaxed-torsion-v1", report["analysis_id"], review]), kind="line",
        title="Relaxed torsion scan (sampled points, not a TS)",
        x_axis=PlotAxis(label=f"{review['axis']} (unwrapped)", unit="degree"),
        y_axis=PlotAxis(label="Electronic energy above sampled minimum", unit="kJ/mol"),
        datasets=datasets,
    )
