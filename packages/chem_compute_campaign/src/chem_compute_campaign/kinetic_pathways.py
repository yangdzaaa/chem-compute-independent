"""Compare mapped, same-composition hops on one signed free-energy scale."""

import csv
import io
import math
from pathlib import Path
from typing import Any

from ase.formula import Formula
from pydantic import Field, model_validator

from .kinetic_handoff import Input, Name

Row = dict[str, Any]


class SurfacePath(Input):
    path_id: Name
    states: list[Name] = Field(min_length=2, max_length=65)
    transition_states: list[Name | None] = Field(
        description="One mapped transition name per hop; null if the barrier has not been established.",
    )

    @model_validator(mode="after")
    def aligned(self) -> "SurfacePath":
        if len(self.transition_states) + 1 != len(self.states):
            raise ValueError("declare_transition_or_null_for_each_hop")
        return self


def _components(row: Row) -> list[Row]:
    """Keep each frame attached to its checked energy, role and signed coefficient."""
    static = row["static_sources"]
    ledger = []
    for role, name, coefficient, source in (
        ("adsorbed", row["state_id"], 1, static["adsorbed"]),
        ("support", row["system_ref"], -1, static["support"]),
        *(("reference", key, value, static["references"][key])
          for key, value in row["reference_stoichiometry"].items()),
    ):
        term = {k: source[k] for k in (
            "energy_ev", "energy_kind", "energy_reference", "artifact_sha256", "frame_id", "geometry_hash",
            "method_version", "source_dir",
        ) if k in source}
        if isinstance(origin := source.get("origin"), dict):
            term["origin"] = {k: origin[k] for k in ("task_id", "calculation_id", "local_archive") if k in origin}
        ledger.append(dict(role=role, name=name, coefficient=coefficient, **term))
    return ledger


def _state(row: Row, zero: float, task_id: str) -> Row:
    point = row["static_sources"]["adsorbed"]
    return dict(
        role="minimum", name=row["state_id"], task_id=task_id, artifact_sha256=point["artifact_sha256"],
        relative_g_ev=row["delta_g_ev"] - zero, status="recorded", static_components=_components(row),
        reference_sha256={k: v["artifact_sha256"] for k, v in row["static_sources"]["references"].items()},
        **{k: row[k] for k in ("reference_corrections", "adsorbate_harmonics") if k in row},
        **{k: row[k] for k in ("delta_static_ev", "delta_frequency_ev", "delta_reference_ev",
                               "delta_g_ev", "evidence", "reference_stoichiometry")},
    )


def _path(path: SurfacePath, rows: dict[str, Row], transitions: dict[str, Row], zero: float, task_id: str) -> Row:
    missing = sorted(set(path.states) - rows.keys())
    if missing:
        return dict(path_id=path.path_id, status="unavailable", reason="missing_minima", missing_states=missing)
    levels = [_state(rows[path.states[0]], zero, task_id)]
    partial = False
    for i, name in enumerate(path.transition_states):
        a, b = path.states[i:i+2]
        start = levels[-1]
        end = _state(rows[b], zero, task_id)
        level: Row = dict(role="transition", name=name, reactant=a, product=b, relative_g_ev=None,
                          forward_barrier_ev=None, reverse_barrier_ev=None,
                          reaction_free_energy_ev=end["delta_g_ev"] - start["delta_g_ev"])
        bound = transitions.get(name) if name is not None else None
        if not bound:
            level["status"] = "unmapped_transition" if name else "missing_transition"
            partial = True
        elif {a, b} != {bound["initial"], bound["final"]}:
            level["status"] = "mapped_endpoints_differ"
            partial = True
        else:
            direction = "forward" if a == bound["initial"] else "reverse"
            forward, reverse = bound["forward_barrier_ev"], bound["reverse_barrier_ev"]
            if direction != bound["direction"]:
                forward, reverse = reverse, forward
            level.update(
                status="mapped", source_direction=direction, relative_g_ev=start["relative_g_ev"] + forward,
                forward_barrier_ev=forward, reverse_barrier_ev=reverse, **bound["evidence"],
            )
        levels.extend((level, end))
    for i, row in enumerate(levels):
        row["index"] = i
    return dict(path_id=path.path_id, status="partial" if partial else "mapped", levels=levels,
                reaction_free_energy_ev=levels[-1]["delta_g_ev"] - levels[0]["delta_g_ev"])


def check_minima(rows: dict[str, Row], origin: Row, selected: set[str]) -> bool:
    """Check a common adsorption baseline and report whether the support frame is identical."""
    support_frames = set()
    for key in selected:
        row = rows[key]
        support = row["static_sources"]["support"]
        support_frames.add((support["artifact_sha256"], support.get("frame_id")))
        if (any(row[k] != origin[k] for k in ("charge", "sites", "reference_state", "reference_stoichiometry"))
                or Formula(row["net_formula"]).count() != Formula(origin["net_formula"]).count()
                or not math.isclose(row["delta_reference_ev"], origin["delta_reference_ev"], rel_tol=0, abs_tol=1e-9)):
            raise ValueError(f"surface_path_reference_mismatch:{key}")
    return len(support_frames) == 1


def path_report(
    paths: list[SurfacePath], zero_state: str | None, table: Row, source: str, transitions: dict[str, Row],
) -> Row:
    if len({p.path_id for p in paths}) != len(paths):
        raise ValueError("duplicate_surface_path_id")
    starts = {p.states[0] for p in paths}
    if zero_state is None and len(starts) == 1:
        zero_state = starts.pop()
    rows = {row["state_id"]: row for row in table["rows"]}
    if zero_state is None or zero_state not in rows:
        raise ValueError("select_one_recorded_zero_state_for_all_paths")
    origin = rows[zero_state]
    # The periodic binder checks temperature, units, energy type and shared static
    # sources. A bare difference of unlike adsorption references is not a hop.
    selected = {name for p in paths for name in p.states} & rows.keys()
    common_frame = check_minima(rows, origin, selected | {zero_state})
    zero = origin["delta_g_ev"]
    routes = [_path(path, rows, transitions, zero, source) for path in paths]
    for route in routes:
        issues = {name: table["unavailable_states"][name] for name in route.get("missing_states", [])
                  if name in table.get("unavailable_states", {})}
        if issues:
            route.update(reason="unavailable_minima", state_issues=issues, reference_impacts=[
                impact for impact in table.get("reference_impacts", []) if not issues.keys().isdisjoint(impact["states"])
            ])
    status = "ok" if all(p["status"] == "mapped" for p in routes) else "partial"
    if not any(p.get("levels") for p in routes):
        status = "unavailable"
    return dict(
        status=status, pathways=routes, zero_state=zero_state, zero_g_ev=zero, reference_task_id=source,
        system_ref=origin["system_ref"], temperature_k=origin["temperature_k"], unit="eV",
        reference_state=origin["reference_state"], method_profile=origin["method_profile"],
        common_support_frame=common_frame,
        zero_support_sha256=origin["static_sources"]["support"]["artifact_sha256"],
        zero_support_frame_id=origin["static_sources"]["support"].get("frame_id"),
        zero_frame_id=origin["static_sources"]["adsorbed"].get("frame_id"),
        zero_artifact_sha256=origin["static_sources"]["adsorbed"]["artifact_sha256"],
        reservoir_origin=table.get("che_profile", {}).get("reference"),
        basis="signed_minima_and_directionally_bound_harmonic_barriers" if transitions else "signed_minima_only",
        endpoint_mapping="caller_supplied", geometry_equivalence_verified=False, constant_potential_verified=False,
    )


def path_artifact(task: Row, project: Path) -> tuple[Any, Row]:
    from chem_compute_core.scientific_plot import (
        PlotAxis,
        PlotDataset,
        PlotPoint,
        PlotSource,
        ScientificPlot,
    )

    from .kinetic_sweep_artifact import recorded_inspection

    reply = recorded_inspection(task, project, "kinetic_channel")
    report = reply.get("kinetic_channel", {})
    paths = report.get("pathways", [])
    available = [p for p in paths if p.get("levels")]
    if not available:
        raise ValueError("no_recorded_surface_path_with_minima")
    context = {k: v for k, v in report.items() if k != "pathways"}
    context["unavailable_paths"] = [p for p in paths if not p.get("levels")]
    context.update(snapshot_token=reply["snapshot_token"], solver_invocations=reply["solver_invocations"],
                   evidence_scope="historical_snapshot_only")
    datasets = []
    for j, path in enumerate(available):
        points: list[PlotPoint] = []
        sources = {}
        spacing = .84 / len(available)
        for row in path["levels"]:
            if row["relative_g_ev"] is None:
                continue
            i = row["index"]
            if points:
                points.append(PlotPoint(x=i - .5, y=None))
            center = i + (j - (len(available) - 1) / 2) * spacing
            points.extend([
                PlotPoint(x=center-.4*spacing, y=row["relative_g_ev"], point_id=str(i)),
                PlotPoint(x=center+.4*spacing, y=row["relative_g_ev"]),
            ])
            sources[str(i)] = row
        missing = [r for r in path["levels"] if r["relative_g_ev"] is None]
        datasets.append(PlotDataset(
            dataset_id=f"path-{j+1}", label=path["path_id"] + (" (partial)" if missing else ""),
            points=points, y_unit="eV", source=PlotSource(
                source_ref=dict(snapshot_token=reply["snapshot_token"], path_id=path["path_id"]),
                point_sources=sources, analysis_input_identity=dict(context=context, missing=dict(levels=missing)),
                data_note="Signed minima and mapped harmonic barriers only; no interpolation or kinetic assignment.",
            ),
        ))
    count = max(len(p["levels"]) for p in available)
    ticks = {float(i): f"TS{(i+1)//2}" if i % 2 else str(i//2) for i in range(count)}
    if len(ticks) > 15:
        ticks = {float(i): str(i//2) for i in range(0, count, 2*math.ceil(count/24))}
    document = ScientificPlot(
        figure_id="surface-paths", title=f"Recorded surface paths at {context['temperature_k']:g} K · {reply['snapshot_token'][:10]}",
        x_axis=PlotAxis(label="Path position", tick_labels=ticks, minor_ticks=0),
        y_axis=PlotAxis(label=f"Free energy from {context['zero_state']}", unit="eV"), datasets=datasets,
    )
    return document, dict(context=context, paths=paths)


def path_csv(payload: Row, identity: str) -> str:
    from .kinetic_sweep_artifact import _cell

    rows = []
    context = dict(payload["context"])
    context["report_status"] = context.pop("status")
    context.pop("unavailable_paths")
    for path in payload["paths"]:
        common = dict(path_id=path["path_id"], path_status=path["status"], **context,
                      path_delta_g_ev=path.get("reaction_free_energy_ev"), figure_identity=identity)
        for level in path.get("levels", [path]):
            rows.append({**common, **level})
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader()
    writer.writerows({k: _cell(v) for k, v in row.items()} for row in rows)
    return output.getvalue()
