"""Structured engine result tables converted into workbench figures."""
# ruff: noqa: RUF001 -- preserve existing Chinese figure text.
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from chem_compute_ops.workbench_gaussian_geometry import GEOMETRY_LABELS, geometry_tables
from chem_compute_ops.workbench_gaussian_spectroscopy import gaussian_ir_figures
from chem_compute_ops.workbench_msd import finite_metric, msd_fit_figures, xvg_receipt_matches
from chem_compute_ops.workbench_projection_models import (
    WorkbenchFigure,
    WorkbenchFigurePoint,
    WorkbenchFigureSeries,
    WorkbenchReference,
)
from chem_compute_ops.workbench_projection_text import _identifier, _safe_text, _stable_id
from chem_compute_ops.workbench_result_values import (
    _action_label,
    _diffusion_candidate,
    _molecular_energy_label,
    _portable_file_identity,
)
from chem_compute_ops.workbench_vasp_figures import (
    _vasp_electronic_figures,
    _vasp_force_figures,
    _vasp_ionic_figures,
    _vasp_temperature_figures,
)
from chem_compute_ops.workbench_vasp_sources import (
    observed_sources,
    source_identity,
    source_problem,
)


def _vasp_scalar_source(analysis: Mapping[str, Any], key: str, value: float) -> str | None:
    """Mirror project_endpoint_scalars; E0 is never the free-energy fallback."""
    out = analysis.get("outcar_summary")
    out = out if isinstance(out, Mapping) else {}
    if key == "energy_sigma0_ev":
        return "OUTCAR" if finite_metric(out.get(key)) and out[key] == value else None
    total = out.get("total_energy_ev")
    if total is not None:
        return "OUTCAR" if finite_metric(total) and total == value else None
    log = analysis.get("oszicar_summary")
    files = analysis.get("files")
    if (("total_energy_ev" in out or (isinstance(files, Mapping) and files.get("OUTCAR") is False))
            and out.get("run_header_count", 0) in (0, 1)
            and isinstance(log, Mapping) and finite_metric(log.get("last_free_energy"))
            and log["last_free_energy"] == value):
        return "OSZICAR"
    return None


def _numeric_figures(
    *,
    engine: str,
    task_id: str,
    action: str,
    source_id: str,
    result: Mapping[str, Any],
    previous_figures: Sequence[WorkbenchFigure] = (),
) -> list[WorkbenchFigure]:
    analysis = result.get("analysis_result")
    if not isinstance(analysis, Mapping):
        return []
    sources = observed_sources(result) if engine == "vasp" else set()
    energy_label = _molecular_energy_label(engine, analysis)
    candidates = {
        "energy_ev": ("计算能量", "计算能量", "eV", "custom_xy"),
        "last_scf_energy_hartree": (energy_label, energy_label, "Hartree", "custom_xy"),
    }
    diffusion = _diffusion_candidate(analysis)
    if diffusion:
        candidates["diffusion_coefficient"] = (
            "候选扩散系数", "候选扩散系数", diffusion[1], "custom_xy"
        )
    if engine.lower() == "vasp":
        outcar_summary = analysis.get("outcar_summary")
        energy_summary = analysis.get("energy_summary")
        sigma0 = outcar_summary.get("energy_sigma0_ev") if isinstance(outcar_summary, Mapping) else None
        if sigma0 is None and isinstance(energy_summary, Mapping):
            sigma0 = energy_summary.get("energy_sigma0_ev")
        if isinstance(sigma0, (int, float)) and not isinstance(sigma0, bool) and math.isfinite(sigma0):
            candidates["energy_sigma0_ev"] = ("E(sigma→0)", "E(sigma→0)", "eV", "custom_xy")
    figures: list[WorkbenchFigure] = []
    energy_file = None
    for key, (title, y_label, unit, figure_type) in candidates.items():
        value = analysis.get(key)
        if key == "diffusion_coefficient" and diffusion:
            value = diffusion[0]
        if key == "energy_sigma0_ev":
            outcar_summary = analysis.get("outcar_summary")
            energy_summary = analysis.get("energy_summary")
            value = outcar_summary.get(key) if isinstance(outcar_summary, Mapping) else None
            if value is None and isinstance(energy_summary, Mapping):
                value = energy_summary.get(key)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
        ):
            continue
        task_key = f"{_identifier(engine)}:{_identifier(task_id)}"
        figure_id = _stable_id(f"figure:{engine}:{task_id}:{key}")
        series_id = _stable_id(f"series:{engine}:{task_id}:{key}")
        identity = None
        note = "计算结果观察值 暂不代表科学资格或论文结论"
        if engine == "vasp" and key in ("energy_ev", "energy_sigma0_ev"):
            name = _vasp_scalar_source(analysis, key, value)
            identity = source_identity(result.get("output_identity"), name) if name else None
            if key == "energy_ev":
                energy_file = name
            if name == "OSZICAR":
                # Keep the same replaceable figure slot, but distinguish this
                # series from historical OUTCAR bindings when reopening it.
                series_id = _stable_id(f"series:{task_key}:{figure_id}:oszicar:energy_ev")
                label = "OSZICAR F（电子自由能，非 E0）"
            elif key == "energy_sigma0_ev":
                label = "OUTCAR E(sigma→0)" if name else "E(sigma→0) 来源未核实"
            else:
                label = "OUTCAR TOTEN（电子自由能 F）" if name else "能量定义及来源未核实"
            note = f"VASP {label}；结果观察，不代表科学资格或论文结论。"
        point = WorkbenchFigurePoint(
            task_ids=[task_key],
            point_id=_stable_id(f"point:{engine}:{task_id}:{action}:{key}"),
            x=f"{task_id} · {'中途观察' if result.get('intermediate_observation') is True else _action_label(action)}",
            y=float(value),
            label=task_id,
            status="preliminary",
            source_ref=WorkbenchReference(ref_id=source_id, ref_type="run") if source_id else None,
        )
        figures.append(
            WorkbenchFigure(
                task_ids=[task_key],
                figure_id=figure_id,
                source_ref=(WorkbenchReference(ref_id="sha256:" + identity["sha256"], ref_type="artifact")
                            if identity else None),
                output_identity=_portable_file_identity(result.get("output_identity")) if identity else {},
                figure_type=figure_type,
                chart_type="scatter",
                title=f"{engine.upper()} · {task_id} · {title}",
                x_axis_label="任务操作",
                y_axis_label=y_label,
                y_axis_unit=unit,
                data_note=note,
                parser_contract=(result.get("parser_contract") if isinstance(result.get("parser_contract"), str) else None),
                point_update="replace",
                series=[
                    WorkbenchFigureSeries(
                        task_ids=[task_key],
                        series_id=series_id,
                        label=engine.upper(),
                        points=[point],
                    )
                ],
            )
        )
        if key == "diffusion_coefficient":
            figures[-1].data_note = "候选扩散系数。拟合区间、线性扩散区与统计收敛需独立核查。"
        elif result.get("intermediate_observation") is True:
            figures[-1].data_note = "计算运行中的临时能量观察, 不代表最终收敛或自由能结果"
    if not diffusion and ("diffusion_coefficient" in analysis or "diffusion_coefficient_candidate_cm2_s" in analysis):
        slot = _stable_id(f"figure:{engine}:{task_id}:diffusion_coefficient")
        figures.extend(_unavailable(f, "扩散系数数值或单位未核实。") for f in previous_figures
                       if f.figure_id == slot)
    figures.extend(_xvg_updates(result, engine, task_id, previous_figures))
    dos = _dos_plot_figures(analysis, engine=engine, task_id=task_id)
    mentions_dos = any(
        isinstance(table, Mapping) and "DOSCAR" in table
        for table in (analysis.get("files"), analysis.get("output_identity"), result.get("output_identity"))
    )
    if engine == "vasp" and (dos or mentions_dos) and (issue := source_problem(result, "DOSCAR")):
        # A failed file check affects every current selection that used
        # this DOSCAR. Unsupported plot options alone keep the last view.
        supplied = {f.figure_id for f in dos}
        for previous in previous_figures:
            if (previous.figure_type == "dos" and previous.task_ids == [f"vasp:{_identifier(task_id)}"]
                    and ".history." not in previous.figure_id and previous.figure_id not in supplied):
                dos.append(previous.model_copy())
        for figure in dos:
            figure.source_ref = None
            figure.series = []
            figure.data_status = "unavailable"
            figure.point_update = "replace"
            figure.data_note = issue + "不能沿用旧曲线。"
    figures.extend(dos)
    if "OUTCAR" in sources:
        energy_ids = {_stable_id(f"figure:vasp:{task_id}:{key}") for key in ("energy_ev", "energy_sigma0_ev")}
        supplied = {f.figure_id for f in figures}
        for previous in previous_figures:
            if previous.figure_id in energy_ids and previous.figure_id not in supplied:
                figures.append(previous.model_copy())
        for figure in figures:
            if figure.figure_id not in energy_ids:
                continue
            name = energy_file if figure.figure_id == _stable_id(f"figure:vasp:{task_id}:energy_ev") else "OUTCAR"
            problem = source_problem(result, name or "OUTCAR")
            if problem or figure.figure_id not in supplied:
                figure.series = []
                figure.source_ref = None
                figure.data_status = "unavailable"
                figure.data_note = (problem or "OUTCAR 本次未读到该能量。") + "不能沿用旧曲线。"
    histories = (
        ("OSZICAR", _vasp_ionic_figures),
        ("OUTCAR", _vasp_force_figures),
        ("OUTCAR", _vasp_temperature_figures),
        ("OSZICAR", _vasp_electronic_figures),
    )
    for name, history in histories:
        if name in sources:
            figures.extend(history(result, task_id=task_id, previous_figures=previous_figures))
    if engine == "gaussian":
        figures.extend(_gaussian_geometry_figures(analysis, task_id=task_id, source_id=source_id))
    if engine in {"gaussian", "orca"}:
        figures.extend(gaussian_ir_figures(analysis, task_id=task_id, source_id=source_id, engine=engine))
    return figures


def _gaussian_geometry_figures(
    analysis: Any, *, task_id: str, source_id: str
) -> list[WorkbenchFigure]:
    tables = geometry_tables(analysis)
    if tables is None:
        return []
    task_key = f"gaussian:{_identifier(task_id)}"
    series = []
    for key, label in GEOMETRY_LABELS.items():
        points = [
            WorkbenchFigurePoint(
                task_ids=[task_key],
                point_id=_stable_id(f"geometry:{task_id}:{key}:{table['table_index']}"),
                x=table["table_index"] + 1,
                y=table["rows"].get(key, {}).get("ratio"),
                label=f"检查表 {table['table_index'] + 1} · {label}",
                status="preliminary" if key in table["rows"] else "pending",
                source_ref=WorkbenchReference(ref_id=source_id, ref_type="run")
                if source_id
                else None,
            )
            for table in tables
        ]
        if points:
            series.append(
                WorkbenchFigureSeries(
                    task_ids=[task_key],
                    series_id=_stable_id(f"geometry:{task_id}:{key}"),
                    label=label,
                    points=points,
                )
            )
    if tables:
        series.append(
            WorkbenchFigureSeries(
                task_ids=[task_key],
                series_id=_stable_id(f"geometry:{task_id}:threshold"),
                label="本次阈值",
                color="#555555",
                points=[
                    WorkbenchFigurePoint(
                        task_ids=[task_key],
                        point_id=_stable_id(f"geometry:{task_id}:threshold:{table['table_index']}"),
                        x=table["table_index"] + 1,
                        y=1.0,
                        label="本次阈值",
                        status="preliminary",
                        source_ref=WorkbenchReference(ref_id=source_id, ref_type="run")
                        if source_id
                        else None,
                    )
                    for table in tables
                ],
            )
        )
    return [
        WorkbenchFigure(
            task_ids=[task_key],
            figure_id=_stable_id(f"figure:gaussian:{task_id}:geometry_convergence"),
            figure_type="convergence_curve",
            chart_type="line",
            title=f"Gaussian · {task_id} · 几何判据观察",
            x_axis_label="当前阶段的几何检查表序号",
            y_axis_label="原表值 / 本次阈值",
            y_axis_unit="1",
            point_update="replace",
            series=series,
            data_note="仅当前日志段; 使用打印值与各自阈值的比值, 1 为阈值; 缺项不补值。YES/NO 与优化完成分别查看, 不作为科学合格结论。"
            + (
                " 仅保留最近 128 张检查表。"
                if analysis.get("geometry_convergence", {}).get("history_truncated")
                else ""
            ),
        )
    ]


def _dos_plot_figures(
    analysis: Mapping[str, Any], *, engine: str, task_id: str
) -> list[WorkbenchFigure]:
    plot = analysis.get("plot_data")
    if (
        engine != "vasp"
        or not isinstance(plot, Mapping)
        or plot.get("schema_version") != "chem.compute.vasp.dos-plot.v1"
    ):
        return []
    digest = plot.get("source_sha256")
    fermi = plot.get("fermi_energy_ev")
    projection = plot.get("projection")
    elements = plot.get("elements", [])
    candidates = plot.get("series")
    if (
        not isinstance(digest, str)
        or not re.fullmatch(r"[a-f0-9]{64}", digest)
        or plot.get("energy_reference") != "E-E_F"
        or plot.get("x_axis_unit") != "eV"
        or plot.get("y_axis_unit") != "states/eV/cell"
        or isinstance(fermi, bool)
        or not isinstance(fermi, (float, int))
        or not math.isfinite(fermi)
        or not isinstance(projection, str)
        or projection not in {"total", "spd", "element_spd"}
        or not isinstance(elements, list)
        or len(elements) > 4
        or (projection == "element_spd" and not elements)
        or (projection != "element_spd" and bool(elements))
        or any(not isinstance(el, str) or not re.fullmatch(r"[A-Z][a-z]?", el) for el in elements)
        or len(set(elements)) != len(elements)
        or not isinstance(candidates, list)
        or not 1 <= len(candidates) <= 32
    ):
        return []
    source = WorkbenchReference(ref_id=f"sha256:{digest}", ref_type="artifact")
    task_key = f"{_identifier(engine)}:{_identifier(task_id)}"
    slot = json.dumps([engine, task_id, projection, sorted(elements)], ensure_ascii=False)
    series = []
    total_points = 0
    for index, candidate in enumerate(candidates):
        values = candidate.get("points") if isinstance(candidate, Mapping) else None
        if not isinstance(values, list) or not 2 <= len(values) <= 10000:
            return []
        total_points += len(values)
        if total_points > 50000:
            return []
        points = []
        previous = None
        for order, pair in enumerate(values):
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(
                    isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v)
                    for v in pair
                )
            ):
                return []
            if previous is not None and pair[0] <= previous:
                return []
            previous = pair[0]
            points.append(
                WorkbenchFigurePoint(
                    task_ids=[task_key],
                    point_id=_stable_id(f"dos:{slot}:{index}:{order}"),
                    x=pair[0],
                    y=pair[1],
                    source_ref=source,
                )
            )
        series.append(
            WorkbenchFigureSeries(
                task_ids=[task_key],
                series_id=_stable_id(f"dos-series:{slot}:{index}"),
                label=_safe_text(candidate.get("label"), fallback=f"DOS {index + 1}"),
                points=points,
            )
        )
    label = {
        "total": "总态密度",
        "spd": "轨道投影态密度",
        "element_spd": f"{' / '.join(elements)} 轨道投影态密度",
    }[projection]
    return [
        WorkbenchFigure(
            task_ids=[task_key],
            figure_id=_stable_id(f"dos-figure:{slot}"),
            figure_type="dos",
            chart_type="line",
            title=f"{task_id} · {label}",
            x_axis_label="E - E_F",
            x_axis_unit="eV",
            y_axis_label="DOS",
            y_axis_unit="states/eV/cell",
            series=series,
            source_ref=source,
            point_update="replace",
            data_note=f"E_F = {fermi:.6g} eV; 原始自旋通道, 未镜像、平滑或归一化; 投影为所选原子在计算晶胞内的总和, 不保证补足总 DOS。方法、收敛与科学用途需另行核查。",
        )
    ]


def _unavailable(figure: WorkbenchFigure, reason: str) -> WorkbenchFigure:
    return figure.model_copy(update={
        "series": [], "source_ref": None, "data_status": "unavailable",
        "point_update": "replace", "data_note": reason + "请核对原文件后重新解析。",
    })


def _xvg_slot(analysis: Mapping[str, Any], engine: str, task_id: str, *, legacy: bool = False) -> str:
    plot = analysis.get("plot_data") or {}
    candidates = plot.get("series")
    if not isinstance(candidates, list):
        candidates = []
    # Keep unlike observables and units separate, including older results without selection.
    identity = {
        "selection": analysis.get("selection"),
        **(
            {"analysis_inputs": _portable_file_identity(analysis.get("analysis_input_identity"))}
            if analysis.get("analysis_input_identity")
            else {}
        ),
        **(
            {"rdf_parameters": analysis.get("rdf_parameters")}
            if analysis.get("analysis_kind") == "rdf"
            else {}
        ),
        **(
            {
                "msd_parameters": analysis.get("msd_parameters"),
                "gromacs_version": analysis.get("gromacs_version"),
                "msd_fit_method": (
                    analysis["parser_parameters"].get("msd_fit_diagnostics")
                    if isinstance(analysis.get("parser_parameters"), Mapping)
                    else None
                ),
            }
            if analysis.get("analysis_kind") == "msd"
            else {}
        ),
        **(
            {"sampling_profile": analysis["sampling_diagnostics"].get("profile_id")}
            if isinstance(analysis.get("sampling_diagnostics"), Mapping)
            else {}
        ),
        "x_axis_label": plot.get("x_axis_label"),
        "y_axis_label": plot.get("y_axis_label"),
        "labels": [item.get("label") for item in candidates if isinstance(item, Mapping)],
    }
    method = analysis.get("msd_parameters")
    if (not legacy and analysis.get("analysis_kind") == "msd" and isinstance(method, Mapping)
            and method.get("profile_id") == "gromacs.msd.atom-3d.v1"):
        # Address one requested window even when a newer parse cannot fit.
        # Status and tool versions are recorded evidence, not new windows.
        identity.update(x_axis_label="时间间隔 (ps)", y_axis_label="MSD (nm²)",
                        selection=method.get("analysis_selection"),
                        msd_fit_method="md.msd.linear-fit-diagnostics.v1",
                        labels=[method.get("analysis_selection")])
    if not identity["selection"]:
        identity["title"] = plot.get("title")
    return f"{engine}:{task_id}:{analysis.get('analysis_kind')}:{json.dumps(identity, sort_keys=True, ensure_ascii=False)}"


def _xvg_updates(result: Mapping[str, Any], engine: str, task_id: str,
                 previous: Sequence[WorkbenchFigure]) -> list[WorkbenchFigure]:
    analysis = result["analysis_result"]
    plot = analysis.get("plot_data")
    has_plot = isinstance(plot, Mapping) and plot.get("schema_version") == "chem.compute.md.xvg-plot.v1"
    if not has_plot and not (
        plot is None and analysis.get("analysis_kind") == "msd"
        and isinstance(analysis.get("msd_parameters"), Mapping)
        and analysis.get("plot_error") in ("xvg_msd_unit_conflict", "xvg_msd_group_conflict",
                                            "xvg_msd_single_group_required")
    ):
        return []
    slot = _xvg_slot(analysis, engine, task_id)
    fid = _stable_id(f"xvg-figure:{slot}")
    task_key = f"{_identifier(engine)}:{_identifier(task_id)}"
    previous = [f for f in previous if f.task_ids == [task_key] and ".history." not in f.figure_id]
    if (analysis.get("analysis_kind") == "energy" and previous
            and not isinstance(analysis.get("sampling_diagnostics"), Mapping)):
        # A raw-only retry may omit the sampling receipt entirely. Reuse
        # the matching slot only if this task previously displayed it.
        prior_slot = _xvg_slot(
            {**analysis, "sampling_diagnostics": {"profile_id": "gromacs.energy.sampling-diagnostics.v1"}},
            engine, task_id,
        )
        prior_id = _stable_id(f"xvg-figure:{prior_slot}")
        if any(f.figure_id == prior_id for f in previous):
            slot, fid = prior_slot, prior_id
    if analysis.get("analysis_kind") == "msd" and previous:
        # Older IDs included the fit receipt. Preserve external figure
        # references when upgrading; match subsequent partial reads by series.
        legacy_slot = _xvg_slot(analysis, engine, task_id, legacy=True)
        legacy_id = _stable_id(f"xvg-figure:{legacy_slot}")
        raw_id = _stable_id(f"xvg-series:{slot}:0")
        fid = next((f.figure_id for f in previous if f.figure_id == legacy_id or (
            f.series and f.series[0].series_id == raw_id)), fid)
    updated = []
    if has_plot and xvg_receipt_matches(analysis, result):
        updated = _xvg_plot_figures(analysis, engine=engine, task_id=task_id, slot=slot, fid=fid)
        if updated:
            updated.extend(_md_sampling_figures(analysis, engine=engine, task_id=task_id, original=updated[0]))
    ids = {fid}
    if analysis.get("analysis_kind") == "msd":
        ids.update((fid + ":residual", fid + ":log-log"))
    elif analysis.get("analysis_kind") == "energy" and any(
        f.figure_type == "sampling_diagnostics" for f in previous
    ):
        ids.update(_stable_id(f"sampling:{fid}:{i}:{key}") for i in range(32) for key in ("mean", "sem"))
    ids.difference_update(f.figure_id for f in updated)
    reason = "本次拟合或统计证据未核实。" if updated else "XVG 文件来源、原子组、单位或数据未核实。"
    for prior in previous:
        if prior.figure_id in ids:
            updated.append(_unavailable(prior, reason))
    if not updated and analysis.get("analysis_kind") == "msd":
        updated.append(WorkbenchFigure(
            task_ids=[task_key], figure_id=fid, figure_type="md_timeseries",
            title=f"{engine.upper()} · {task_id} · MSD", chart_type="line",
            x_axis_label="时间间隔", y_axis_label="MSD", point_update="replace",
            data_status="unavailable", data_note=reason + "请核对原文件后重新解析。",
        ))
    return updated


def _xvg_unit(label: object) -> str | None:
    # The standalone CSV has separate unit columns. Do not fill them from
    # an observable name or an expected default.
    if isinstance(label, str):
        match = re.search(r"\((ps|ns|fs|nm|nm²|nm\^2|kJ/mol|kcal/mol|K)\)\s*$", label)
        if match:
            return match[1].replace("^2", "²")
    return None


def _xvg_plot_figures(
    analysis: Mapping[str, Any], *, engine: str, task_id: str, slot: str, fid: str
) -> list[WorkbenchFigure]:
    plot = analysis["plot_data"]
    source = WorkbenchReference(ref_id=f"sha256:{plot['source_sha256']}", ref_type="artifact")
    task_key = f"{_identifier(engine)}:{_identifier(task_id)}"
    candidates = plot.get("series")
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 32:
        return []
    series = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, Mapping):
            return []
        values = candidate.get("points")
        if not isinstance(values, list) or not 1 <= len(values) <= 10000:
            return []
        points = []
        for order, pair in enumerate(values):
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(map(finite_metric, pair))
            ):
                return []
            points.append(
                WorkbenchFigurePoint(
                    task_ids=[task_key],
                    point_id=_stable_id(f"xvg:{slot}:{index}:{order}"),
                    x=pair[0],
                    y=pair[1],
                    source_ref=source,
                )
            )
        series.append(
            WorkbenchFigureSeries(
                task_ids=[task_key],
                series_id=_stable_id(f"xvg-series:{slot}:{index}"),
                label=_safe_text(candidate.get("label"), fallback=f"数据列 {index + 2}"),
                points=points,
            )
        )
    note = "原文件数据, 统计收敛与科学资格尚未评估"
    parameters = analysis.get("parser_parameters")
    files = parameters.get("input_files") if isinstance(parameters, Mapping) else None
    if analysis.get("analysis_input_identity") and isinstance(files, Mapping):
        labels = {"source": "分析源", "tpr": "TPR", "index": "索引"}
        names = [
            f"{label}: {_safe_text(files[role], fallback='文件名未提供')}"
            for role, label in labels.items()
            if isinstance(files.get(role), str)
        ]
        if names:
            note += "; " + ", ".join(names)
    if plot.get("sampled"):
        note += f"; 原文件 {plot.get('row_count')} 点, 显示最多 {max(len(s.points) for s in series)} 个原始代表点, 保留极值, 未平滑"
    if plot.get("warnings"):
        note += "; 坐标或单位未完整标注"
    title = _safe_text(plot.get("title"), fallback="分析曲线")
    if len(series) == 1 and series[0].label not in title:
        title += f" · {series[0].label}"
    return msd_fit_figures(
        analysis,
        WorkbenchFigure(
            task_ids=[task_key],
            figure_id=fid,
            figure_type="rdf" if analysis.get("analysis_kind") == "rdf" else "md_timeseries",
            chart_type="line",
            title=f"{engine.upper()} · {task_id} · {title}",
            x_axis_label=_safe_text(plot.get("x_axis_label"), fallback="X (单位未标注)"),
            y_axis_label=_safe_text(plot.get("y_axis_label"), fallback="Y (单位未标注)"),
            x_axis_unit=_xvg_unit(plot.get("x_axis_label")),
            y_axis_unit=_xvg_unit(plot.get("y_axis_label")),
            parser_contract="chem.compute.md.xvg.v1" if analysis.get("parser_contract") == "chem.compute.md.xvg.v1" else None,
            series=series,
            source_ref=source,
            data_note=note,
            point_update="replace",
        ),
    )


def _md_sampling_figures(
    analysis: Any, *, engine: str, task_id: str, original: WorkbenchFigure
) -> list[WorkbenchFigure]:
    if not isinstance(analysis, Mapping) or analysis.get("analysis_kind") != "energy":
        return []
    diagnostic = analysis.get("sampling_diagnostics")
    plot = analysis.get("plot_data")
    if not isinstance(diagnostic, Mapping) or not isinstance(plot, Mapping):
        return []
    digest = diagnostic.get("source_sha256")
    count, rows = diagnostic.get("sample_count"), diagnostic.get("series")
    parser = analysis.get("parser_parameters")
    if not isinstance(parser, Mapping):
        return []
    try:
        checksum = hashlib.sha256(json.dumps(diagnostic, sort_keys=True, allow_nan=False).encode()).hexdigest()
    except (TypeError, ValueError):
        return []
    if (
        diagnostic.get("schema_version") != "chem.compute.md.sampling-diagnostics.v1"
        or diagnostic.get("profile_id") != "gromacs.energy.sampling-diagnostics.v1"
        or diagnostic.get("qualification") != "not_evaluated"
        or parser.get("sampling_diagnostics_sha256") != checksum
        or type(count) is not int or count != plot.get("row_count")
        or not isinstance(rows, list) or len(rows) != len(original.series)
        or (not plot.get("warnings") and (
            diagnostic.get("time_axis_label") != plot.get("x_axis_label")
            or diagnostic.get("value_axis_label") != plot.get("y_axis_label")
        ))
        or not isinstance(digest, str)
        or not re.fullmatch(r"[a-f0-9]{64}", digest)
        or plot.get("source_sha256") != digest
    ):
        return []
    # Share the curve's version slot, source and input-file explanation.
    figures: list[WorkbenchFigure] = []
    for index, item in enumerate(rows):
        if not isinstance(item, Mapping) or item.get("status") != "estimated":
            continue
        if item.get("label") != plot["series"][index].get("label"):
            continue
        blocks = item.get("blocks")
        if not isinstance(blocks, list) or not 1 <= len(blocks) <= 32:
            continue
        error_points, mean_points = [], []
        slot = f"sampling:{original.figure_id}:{index}"
        for power, block in enumerate(blocks):
            if not isinstance(block, Mapping):
                break
            block_values: list[Any] = [block.get(k) for k in ("block_size", "mean", "sem")]
            size, mean, sem = block_values
            ci = block.get("conditional_ci95")
            if (
                not all(map(finite_metric, (size, mean, sem)))
                or type(size) is not int or size != 2**power or count // size < 4
                or type(block.get("block_count")) is not int or block["block_count"] != count // size
                or type(block.get("discarded_tail_count")) is not int or block["discarded_tail_count"] != count % size
                or sem < 0
                or not isinstance(ci, list)
                or len(ci) != 2
                or not all(map(finite_metric, ci))
                or not ci[0] <= mean <= ci[1]
            ):
                break
            common: dict[str, Any] = {
                "task_ids": original.task_ids,
                "x": math.log2(size),
                "source_ref": original.source_ref,
                "label": f"每块 {size:g} 点; {block.get('block_count')} 块; 舍弃尾点 {block.get('discarded_tail_count')}",
            }
            error_points.append(
                WorkbenchFigurePoint(**common, point_id=_stable_id(f"{slot}:sem:{size}"), y=sem)
            )
            mean_points.append(
                WorkbenchFigurePoint(
                    **common,
                    point_id=_stable_id(f"{slot}:mean:{size}"),
                    y=mean,
                    error_low=mean - ci[0],
                    error_high=ci[1] - mean,
                )
            )
        else:
            label = _safe_text(item.get("label"), fallback="数据列")
            for suffix, title, points in (
                ("sem", "分块均值标准误", error_points),
                ("mean", "分块均值与条件95%区间", mean_points),
            ):
                figures.append(
                    WorkbenchFigure(
                        task_ids=original.task_ids,
                        figure_id=_stable_id(f"{slot}:{suffix}"),
                        figure_type="sampling_diagnostics",
                        chart_type="line",
                        title=f"{engine.upper()} · {task_id} · {label} · {title}",
                        x_axis_label="log₂(每块原始样本数)",
                        y_axis_unit=original.y_axis_unit,
                        y_axis_label=_safe_text(
                            diagnostic.get("value_axis_label"), fallback="原始单位未标注"
                        ),
                        source_ref=original.source_ref,
                        parser_contract=original.parser_contract,
                        point_update="replace",
                        data_note=f"全部原始 {diagnostic.get('sample_count')} 点; 未删除平衡段; 各分块不足整块的尾点不参与该级分块, 数量见各点提示。区间以平稳且块近似独立为条件, 未自动选择平台, 不证明收敛。方法 {diagnostic.get('profile_id')}; "
                        + (original.data_note or ""),
                        series=[
                            WorkbenchFigureSeries(
                                task_ids=original.task_ids,
                                series_id=_stable_id(f"{slot}:{suffix}:series"),
                                label=label,
                                points=points,
                            )
                        ],
                    )
                )
    return figures
