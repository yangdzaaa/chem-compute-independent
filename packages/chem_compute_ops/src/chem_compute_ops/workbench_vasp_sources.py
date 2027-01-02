"""Reconcile file facts recorded alongside VASP workbench observations."""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from chem_compute_ops.workbench_projection_text import _stable_id
from chem_compute_ops.workbench_result_values import _portable_file_identity

if TYPE_CHECKING:
    from chem_compute_ops.workbench_projection_models import WorkbenchFigure


def source_identity(outputs: object, name: str) -> dict[str, Any] | None:
    """Apply the same public binding rules without converting unrelated files."""
    if not isinstance(outputs, Mapping) or name not in outputs:
        return None
    return _portable_file_identity(outputs if len(outputs) > 32 else {name: outputs[name]}).get(name)


def cached_source_problem(figure: WorkbenchFigure) -> str | None:
    """Check workbench-managed curves, including archived calculations, before reuse."""
    slot = figure.figure_id.partition(".history.")[0]
    owner = figure.task_ids[0]
    if (figure.figure_type == "custom_xy" and len(figure.series) == 1
            and figure.series[0].series_id == _stable_id(f"series:{owner}:{slot}:oszicar:energy_ev")):
        # Only the explicit fallback series can use this binding. Never
        # relabel a legacy OUTCAR observation from a coincident digest.
        name = "OSZICAR"
        if not figure.source_ref or not figure.output_identity:
            return "OSZICAR 缓存来源未核实。请核对原文件后重新解析。"
    elif figure.figure_type == "dos":
        name = "DOSCAR"
    elif any(slot == _stable_id(f"figure:{owner}:{key}") for key in (
        "ionic:free_energy", "ionic:delta_e", "electronic:energy", "electronic:changes"
    )):
        name = "OSZICAR"
    elif any(slot == _stable_id(f"figure:{owner}:{key}") for key in (
        "force:cartesian", "force:active", "aimd_temperature", "energy_ev", "energy_sigma0_ev"
    )):
        name = "OUTCAR"
    elif figure.figure_type == "convergence_curve" and figure.source_ref:
        # Long task keys may have been shortened independently of the
        # figure id. Resolve the recorded artifact without using its title.
        matches = [
            key for key in ("OSZICAR", "OUTCAR")
            if (bound := source_identity(figure.output_identity, key))
            and figure.source_ref.ref_id == "sha256:" + bound["sha256"]
        ]
        if len(matches) != 1:
            return "缓存来源未核实。请核对原文件后重新解析。"
        name = matches[0]
    else:
        return None
    error = f"{name} 缓存来源不一致。请核对原文件后重新解析。"
    source = figure.source_ref.ref_id if figure.source_ref else None
    if (figure.figure_type == "convergence_curve" and figure.data_status != "unavailable"
            and (not source or not figure.output_identity)):
        return f"{name} 缓存来源未核实。请核对原文件后重新解析。"
    if figure.output_identity:
        identity = source_identity(figure.output_identity, name)
        if source and (not identity or source != "sha256:" + identity["sha256"]):
            return error
    for series in figure.series:
        if series.task_ids and series.task_ids != figure.task_ids:
            return error
        if figure.calculation_id and series.calculation_id not in (None, figure.calculation_id):
            return error
        for point in series.points:
            if figure.data_status == "unavailable" and point.y is not None:
                return error
            if point.task_ids and point.task_ids != figure.task_ids:
                return error
            if figure.calculation_id and point.calculation_id not in (None, figure.calculation_id):
                return error
            if point.source_ref:
                ref = point.source_ref.ref_id
                if ref.startswith("sha256:") and ref != source:
                    return error
                if ref.startswith("analysis.") and figure.analysis_id and ref != figure.analysis_id:
                    return error
    return None


def observed_sources(result: Mapping[str, Any]) -> set[str]:
    """A partial observation replaces only the files sampled by that event."""
    analysis = result.get("analysis_result")
    if not isinstance(analysis, Mapping):
        return set()
    names = {"OSZICAR", "OUTCAR", "DOSCAR"}
    files = analysis.get("files")
    observed = names.intersection(files) if isinstance(files, Mapping) else set()
    if "oszicar_summary" in analysis:
        observed.add("OSZICAR")
    if any(key in analysis for key in ("outcar_summary", "energy_summary", "force_summary",
                                       "energy_ev", "energy_sigma0_ev", "max_force_ev_per_ang")):
        observed.add("OUTCAR")
    if analysis.get("analysis_kind") == "dos":
        observed.add("DOSCAR")
    # Running snapshots without an explicit file selection replace both
    # histories, including a log that disappeared since the last sample.
    if result.get("intermediate_observation") is True and not isinstance(files, Mapping):
        observed.update(("OSZICAR", "OUTCAR"))
    outputs = result.get("output_identity")
    if not observed and isinstance(outputs, Mapping):
        observed.update(names.intersection(outputs))
    return observed


def source_problem(result: Mapping[str, Any], name: str) -> str | None:
    """Check all *declared* bindings for one file, including historical formats.

    A regular output parse records boolean presence flags and the OSZICAR
    digest on electronic_history. Imports can also supply per-file metadata.
    Absence of optional duplicate metadata is not a contradiction.
    """
    analysis = result.get("analysis_result")
    if not isinstance(analysis, Mapping):
        return None
    mismatch = f"{name} 来源不一致。"
    unknown = f"{name} 来源未核实。"
    missing = f"{name} 文件缺失。"
    sections: list[Mapping[str, Any]] = []
    outputs = result.get("output_identity")
    identity = source_identity(outputs, name)
    for table in (outputs, analysis.get("output_identity"), analysis.get("files")):
        if table is not None and not isinstance(table, Mapping):
            return unknown
        if not table or name not in table:
            continue
        item = table[name]
        if item is False:
            return missing
        if item is True:
            continue
        if not isinstance(item, Mapping):
            return unknown
        sections.append(item)
    primary = analysis.get(name.lower() + "_summary")
    if isinstance(primary, Mapping):
        sections.append(primary)
    # Status on a nested observation describes that quantity alone. Its
    # explicit byte facts still refer to the underlying file.
    file_sections = len(sections)
    if (name == "OSZICAR" and isinstance(primary, Mapping)
            and isinstance(history := primary.get("electronic_history"), Mapping)):
        sections.append(history)
    if name == "OUTCAR":
        for key in ("energy_summary", "force_summary"):
            if isinstance(extra := analysis.get(key), Mapping):
                sections.append(extra)
    if (name == "DOSCAR" and isinstance(plot := analysis.get("plot_data"), Mapping)
            and plot.get("schema_version") == "chem.compute.vasp.dos-plot.v1"):
        sections.append(plot)
    digest = identity["sha256"] if identity else None
    size = None
    for index, item in enumerate(sections):
        if index < file_sections:
            if item.get("status") in ("timeout", "failed", "unverified", "unknown", "unavailable"):
                return unknown
            if item.get("exists") is False or item.get("status") == "missing":
                return missing
        if item.get("source_unchanged", True) is not True or item.get("source_name", name) != name:
            return mismatch
        for key in ("sha256", "source_sha256"):
            if key not in item:
                continue
            value = item[key]
            if not isinstance(value, str) or not re.fullmatch("[0-9a-fA-F]{64}", value):
                return unknown
            if digest is not None and value.lower() != digest:
                return mismatch
            digest = value.lower()
        for key in ("bytes", "byte_size", "source_bytes"):
            value = item.get(key)
            if value is None:
                continue
            if type(value) is not int or value < 0:
                return unknown
            if size is not None and size != value:
                return mismatch
            size = value
    if not identity:
        for claims in (analysis.get("files"), analysis.get("output_identity")):
            if isinstance(claims, Mapping) and name in claims:
                return unknown
        declared = isinstance(primary, Mapping) or (name == "OUTCAR" and "energy_ev" in analysis)
        if isinstance(outputs, Mapping) and (name in outputs or (outputs and declared)):
            return unknown
        if digest is not None and (name != "DOSCAR" or outputs):
            return unknown
    return None
