"""Disconnected CHE plateaus: individual states or a declared stoichiometric path."""

import math
from fractions import Fraction
from itertools import pairwise
from typing import Any

from chem_compute_core.scientific_plot import (
    PlotAxis,
    PlotDataset,
    PlotPage,
    PlotPoint,
    PlotSource,
    PlotStyle,
    ScientificPlot,
)


def plateaus(ids: list[str], values: list[float], index: int, count: int) -> list[PlotPoint]:
    # Separate equal levels horizontally. A null ordinate breaks the line:
    # no connecting segment, peak or inferred activation barrier.
    spacing = 0.8 / count
    points = []
    for x, (name, energy) in enumerate(zip(ids, values, strict=True)):
        if x:
            points.append(PlotPoint(x=x - 0.5, y=None))
        center = x + (index - (count - 1) / 2) * spacing
        points.extend([
            PlotPoint(x=center - 0.4 * spacing, y=energy, point_id=name),
            PlotPoint(x=center + 0.4 * spacing, y=energy),
        ])
    return points


def figure(
    labels: list[str], datasets: list[PlotDataset], temperature: float, *, path_id: str | None = None,
) -> dict[str, Any]:
    indexed = len(labels) > 10 or any(len(s) > 12 for s in labels)
    ticks = {float(i): str(i + 1) if indexed else s for i, s in enumerate(labels)}
    wide = (len(labels) > 5 or sum(map(len, labels)) > 25 or len(datasets) > 2
            or (path_id and any(len(d.label) > 48 for d in datasets)))
    style = PlotStyle(page=PlotPage(width_mm=522.31) if wide else PlotPage())
    if path_id:
        style.legend_font.size_pt = 14
    document = ScientificPlot(
        figure_id="che-free-energy" if path_id is None else "che-reaction-path",
        title=f"CHE free energy at {temperature:g} K" + (f" · {path_id}" if path_id else ""),
        x_axis=PlotAxis(label="State index" if indexed else "Reaction state", tick_labels=ticks, minor_ticks=0),
        y_axis=PlotAxis(label="Relative free energy" if not path_id else "Free energy from start", unit="eV"),
        style=style,
        datasets=datasets,
    )
    return {"document": document.model_dump(mode="json"), "figure_identity": document.identity()}


def _levels(steps: list[dict[str, Any]], rows: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    # Minimum initial amounts that make *all* prefixes nonnegative. This
    # includes co-reactants consumed later, without counting CHE carriers as
    # explicit material or inventing a composition for a transition state.
    names = sorted({key for step in steps for key in step["stoichiometry"]})
    prefixes = [dict.fromkeys(names, Fraction(0))]
    for step in steps:
        terms = step["stoichiometry"]
        prefixes.append({k: prefixes[-1][k] + Fraction(str(terms.get(k, 0))) for k in names})
    start = {k: -min(prefix[k] for prefix in prefixes) for k in names}
    levels = []
    for i, net in enumerate(prefixes):
        amounts = {k: float(start[k] + net[k]) for k in names if start[k] + net[k]}
        level = dict(
            index=i, after_step=steps[i - 1]["step_id"] if i else None, amounts=amounts,
            reference_ev=math.fsum(step["reference_delta_g_ev"] for step in steps[:i]),
        )
        for field in ("delta_static_ev", "delta_frequency_ev", "delta_reference_ev"):
            level[field] = math.fsum(float(net[k]) * rows[k][field] for k in names if field in rows[k])
        if i:
            level["stoichiometry"] = steps[i - 1]["stoichiometry"]
        levels.append(level)
    return levels


def path_sources(
    steps: list[dict[str, Any]], rows: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Bind each path, including intermediates absent from the net reaction."""
    sources = {
        name: {k: rows[name][k] for k in (
            "evidence", "reference_stoichiometry", "delta_static_ev", "delta_frequency_ev",
            "delta_reference_ev", "delta_g_ev", "energy_reference", "reference_state", "system_ref",
            "sites", "support_id", "net_formula", "charge", "standard_state", "method_version",
            "adsorbate_harmonics", "reference_corrections", "support_zero",
        ) if k in rows[name]}
        for name in sorted({key for s in steps for key in s["stoichiometry"]})
    }
    for name, identity in sources.items():
        static = rows[name].get("static_sources")
        if static and "origin" in static["adsorbed"]:
            identity["static_origins"] = [
                {field: point[field] for field in (
                    "origin", "source_dir", "artifact_sha256", "geometry_hash", "energy_ev", "energy_kind",
                    "energy_unit", "method_version", "formula",
                ) if field in point} | {"role": role}
                for role, point in (
                    ("adsorbed", static["adsorbed"]), ("support", static["support"]),
                    *((f"reference:{k}", v) for k, v in static["references"].items()),
                )
            ]
    return sources


def _step_flags(steps, values):
    """Use the same per-extent tolerance as the CHE upper envelope and feasibility check."""
    largest = max(values)
    flags = []
    for step, delta in zip(steps, values, strict=True):
        tol = 1e-12 * max(map(abs, step["stoichiometry"].values()))
        n = step.get("electrons_consumed")
        flags.append(dict(is_largest_step=largest - delta <= tol,
                          potential_independent_uphill=None if n is None else n == 0 and delta > tol))
    return flags


def path_figure(
    path_id: str, series: list[dict[str, Any]], rows: dict[str, dict[str, Any]],
    reference: dict[str, Any], reference_ref: str, method: str, temperature: float,
) -> dict[str, Any]:
    selected = [next(p for p in item["pathways"] if p["path_id"] == path_id) for item in series]
    first = selected[0]
    steps = first["steps"]
    if first["status"] == "unresolved":
        return {"path_plot": dict(
            path_id=path_id, status="unresolved", blockers=first.get("blockers", []),
            unresolved_steps=[s["step_id"] for s in steps if s["status"] != "balanced"],
        )}
    levels = _levels(steps, rows)
    ids = [str(level["index"]) for level in levels]
    labels = [" + ".join(
        (f"{n:g} " if n != 1 else "") + name for name, n in level["amounts"].items()
    ) or "∅" for level in levels]
    sources = path_sources(steps, rows)
    for level, step in zip(levels[1:], steps, strict=True):
        level["electrons_consumed"] = step["electrons_consumed"]
    curves = []
    for item, path in zip(series, selected, strict=True):
        curves.append(dict(
            condition=item["condition"],
            **{key: [math.fsum(s[field] for s in path["steps"][:i]) for i in range(len(levels))]
               for key, field in (("energies_ev", "delta_g_ev"), ("electron_ev", "electron_shift_ev"),
                                  ("proton_ev", "proton_shift_ev"))},
        ))
    if not any(c["condition"] == reference for c in curves):
        curves.insert(0, dict(condition=reference, energies_ev=[row["reference_ev"] for row in levels],
                              electron_ev=[0.0] * len(levels), proton_ev=[0.0] * len(levels)))
    datasets = []
    for index, curve in enumerate(curves):
        target = curve["condition"]
        prefix = "Ref: " if target == reference else ""
        flags = _step_flags(steps, [b - a for a, b in pairwise(curve["energies_ev"])])
        label = f"{prefix}{target['potential_v']:g} V vs {target['scale']}, pH {target['ph']:g}"
        for field, caption in (("is_largest_step", "max dG"), ("potential_independent_uphill", "U-independent uphill")):
            names = [step["step_id"] for step, flag in zip(steps, flags, strict=True) if flag[field]]
            if names:
                listing = ", ".join(names)
                if len(listing) > 20:
                    listing = f"{len(names)} step(s), see CSV"
                label += f" · {caption}: " + listing
        datasets.append(PlotDataset(
            dataset_id=f"path-{index + 1}", points=plateaus(ids, curve["energies_ev"], index, len(curves)),
            y_unit="eV", label=label,
            source=PlotSource(
                analysis_input_identity=sources,
                point_sources={
                    key: dict(level, condition=target, reference=reference, temperature_k=temperature,
                              electron_ev=curve["electron_ev"][i], proton_ev=curve["proton_ev"][i])
                    for i, (key, level) in enumerate(zip(ids, levels, strict=True))
                },
                source_ref={"reference": reference_ref, "method_profile": method, "path_id": path_id},
                data_note="Cumulative signed step energies relative to the initial mixture, not activation barriers.",
            ),
        ))
    return dict(
        path_plot=dict(path_id=path_id, status="ok", basis="relative_to_initial_mixture",
                       levels=levels, series=curves, unit="eV"),
        **figure(labels, datasets, temperature, path_id=path_id),
    )


def path_levels_csv(document: ScientificPlot) -> str:
    """Reconcile a saved CHE path with its own ledger, not with a fresh external calculation."""
    import csv
    import io

    from chem_compute_core.electrochemistry import (
        ElectrochemicalReservoirConvention,
        electrochemical_reservoir_corrections,
    )

    from .free_energy_checks import check_energy_context
    from .free_energy_profile import ReactionStep, Reservoir
    from .kinetic_sweep_artifact import _cell

    issue = "che_path_plot_source_mismatch"
    if (not document.datasets or document.figure_id != "che-reaction-path"
            or document.kind != "line" or document.y_axis.unit != "eV"):
        raise ValueError(issue)
    origin = document.datasets[0].source
    states = origin.analysis_input_identity
    check_energy_context(states.values())
    ref = origin.source_ref
    if not states or any(row["reference_state"] != ref["reference"] for row in states.values()):
        raise ValueError(issue)
    for state in states.values():
        expected = 0.0 if state.get("support_zero") else math.fsum(
            state[key] for key in ("delta_static_ev", "delta_frequency_ev", "delta_reference_ev")
        )
        if not math.isclose(expected, state["delta_g_ev"], abs_tol=1e-9, rel_tol=0):
            raise ValueError(issue)
    initial = origin.point_sources["0"]
    reference = Reservoir.model_validate(initial["reference"])
    ids = [str(i) for i in range(len(origin.point_sources))]
    steps = []
    for key in ids[1:]:
        level = origin.point_sources[key]
        step = ReactionStep(step_id=level["after_step"], stoichiometry=level["stoichiometry"])
        energy = math.fsum(states[name]["delta_g_ev"] * n for name, n in step.stoichiometry.items())
        # Older documents lack electron counts. A zero shift at the reference
        # potential does not establish that a step is potential-independent.
        step_data = dict(step.model_dump(), reference_delta_g_ev=energy)
        if "electrons_consumed" in level:
            n = level["electrons_consumed"]
            if type(n) not in (int, float) or not math.isfinite(n):
                raise ValueError(issue)
            step_data["electrons_consumed"] = n
        steps.append(step_data)
    if not steps:
        raise ValueError(issue)
    levels = _levels(steps, states)
    identity = document.identity()
    rows = []
    for index, dataset in enumerate(document.datasets):
        source = dataset.source
        detail = source.point_sources
        if (source.source_ref != ref or source.analysis_input_identity != states or set(detail) != set(ids)
                or dataset.y_unit != "eV"):
            raise ValueError(issue)
        target = Reservoir.model_validate(detail["0"]["condition"])
        values = {p.point_id: p.y for p in dataset.points if p.point_id is not None}
        electron_unit, _ = electrochemical_reservoir_corrections(
            convention=ElectrochemicalReservoirConvention(
                potential_scale=target.scale, potential_reference_scale=reference.scale),
            electrons_consumed=1, protons_consumed=1, potential_v=target.potential_v,
            potential_reference_v=reference.potential_v, ph=target.ph,
            ph_reference=reference.ph, temperature_k=initial["temperature_k"],
        )
        heights = []
        for i, key in enumerate(ids):
            recorded = detail[key]
            height = values[key]
            if (height is None or recorded["temperature_k"] != initial["temperature_k"]
                    or recorded["reference"] != initial["reference"]
                    or recorded["condition"] != detail["0"]["condition"]
                    or any(recorded[k] != v for k, v in levels[i].items())
                    or not math.isclose(height, math.fsum((levels[i]["reference_ev"], recorded["electron_ev"],
                                                          recorded["proton_ev"])), abs_tol=1e-9, rel_tol=0)):
                raise ValueError(issue)
            heights.append(height)
            prior = detail[ids[i - 1]] if i else None
            terms = recorded.get("stoichiometry", {})
            n = recorded.get("electrons_consumed")
            if n != (steps[i - 1].get("electrons_consumed") if i else None):
                raise ValueError(issue)
            row = dict(
                path_id=ref["path_id"], dataset_id=dataset.dataset_id, index=i,
                temperature_k=initial["temperature_k"], potential_v=target.potential_v,
                potential_scale=target.scale, ph=target.ph, step_id=recorded["after_step"],
                amounts=recorded["amounts"], stoichiometry=terms or None, relative_g_ev=height,
                step_delta_g_ev=height - heights[i - 1] if i else None,
                electrons_consumed=n, is_largest_step=None, potential_independent_uphill=None,
                reference_state=ref["reference"], reference_potential_v=reference.potential_v,
                reference_scale=reference.scale, reference_ph=reference.ph, method_profile=ref["method_profile"],
                figure_identity=identity,
            )
            for field, label in (
                ("delta_static_ev", "step_static_ev"), ("delta_frequency_ev", "step_frequency_ev"),
                ("delta_reference_ev", "step_reference_correction_ev"),
                ("electron_ev", "step_electron_shift_ev"), ("proton_ev", "step_proton_shift_ev"),
            ):
                row[label] = recorded[field] - prior[field] if prior else None
            if n is not None and not math.isclose(row["step_electron_shift_ev"], n * electron_unit,
                                                  abs_tol=1e-9, rel_tol=0):
                raise ValueError(issue)
            rows.append(row)
        step_rows = rows[-len(steps):]
        flags = _step_flags(steps, [r["step_delta_g_ev"] for r in step_rows])
        for row, flag in zip(step_rows, flags, strict=True):
            row.update(flag)
        if dataset.points != plateaus(ids, heights, index, len(document.datasets)):
            raise ValueError(issue)

    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows({k: _cell(v) for k, v in row.items()} for row in rows)
    return output.getvalue()
