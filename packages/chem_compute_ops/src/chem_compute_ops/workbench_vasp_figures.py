"""VASP observed force, temperature, ionic and electronic figure conversion."""
# ruff: noqa: RUF001 -- preserve existing Chinese figure text.
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from chem_compute_ops.workbench_force import active_magnitude, magnitude, mask_warning
from chem_compute_ops.workbench_projection_models import (
    WorkbenchFigure,
    WorkbenchFigurePoint,
    WorkbenchFigureSeries,
    WorkbenchReference,
)
from chem_compute_ops.workbench_projection_text import _identifier, _stable_id
from chem_compute_ops.workbench_vasp_sources import source_identity, source_problem


def _vasp_force_figures(
    result: Mapping[str, Any],
    *,
    task_id: str,
    previous_figures: Sequence[WorkbenchFigure] = (),
) -> list[WorkbenchFigure]:
    """Plot complete OUTCAR force-block maxima as source-bound observations."""
    analysis = result.get("analysis_result")
    summary = analysis.get("outcar_summary") if isinstance(analysis, Mapping) else None
    identity = source_identity(result.get("output_identity"), "OUTCAR")
    figure_ids = {
        _stable_id(f"figure:vasp:{task_id}:force:{key}") for key in ("cartesian", "active")
    }
    if not isinstance(summary, Mapping):
        if not any(figure.figure_id in figure_ids for figure in previous_figures):
            return []
        summary = {}
    problem = source_problem(result, "OUTCAR")
    if problem:
        identity = None
    history = summary.get("force_history")
    history = (
        history
        if identity
        and summary.get("force_scope") != "finite_difference_series"
        and summary.get("force_history_schema_version")
        == "chem.compute.vasp.outcar-force-history.v1"
        and isinstance(history, list)
        else []
    )
    task_key = f"vasp:{_identifier(task_id)}"
    source = (
        WorkbenchReference(ref_id="sha256:" + identity["sha256"], ref_type="artifact")
        if identity
        else None
    )
    segments: list[list[tuple[int, int, Any]]] = []
    current: list[tuple[int, int, Any]] = []
    use_iterations = bool(history) and all(
        isinstance(row, Mapping)
        and type(row.get("ionic_iteration")) is int
        and row["ionic_iteration"] > 0
        for row in history
    )
    previous = None
    for index, row in enumerate(history):
        ordinal = row.get("step") if isinstance(row, Mapping) else None
        if type(ordinal) is not int or ordinal <= 0:
            if current:
                segments.append(current)
                current = []
            previous = None
            continue
        step = row["ionic_iteration"] if use_iterations else ordinal
        if previous is not None and (step != previous + 1 or ordinal != current[-1][2]["step"] + 1):
            segments.append(current)
            current = []
        current.append((index, step, row))
        previous = step
    if current:
        segments.append(current)

    # Availability at the last step alone cannot invalidate valid earlier frames.
    invalid_mask = mask_warning({**summary, "active_force_available": True})

    note = (
        "OUTCAR完整TOTAL-FORCE块的逐步力观察（解析版本 chem.compute.vasp.outcar-force-history.v1）；"
        "不代表收敛合格、科学资格或论文结论\uff1b"
        "仅保留已完成力块的最大力\uff0c活动自由度最大力按解析器提供的约束摘要记录。"
        "缺失值留空，步号不连续或无效处断段，不排序、不补值、不自动判定失败。"
    )
    if segments and not use_iterations:
        note += "未能逐块核实离子步号，横轴按完整力块顺序显示。"
    if segments and summary.get("latest_force_block_complete") is False:
        note += "末步未完整，仅展示此前的完整力块。"
    if not segments:
        note += "本次快照未获得已绑定来源的有效完整力块\uff0c不能沿用旧曲线。"
    figures = []
    for key, title, label in (
        ("cartesian", "逐离子步最大笛卡尔力", "最大笛卡尔力"),
        ("active", "逐离子步最大活动力", "最大活动力"),
    ):
        values = {}
        for segment in segments:
            for index, _, row in segment:
                raw = magnitude(row.get("max_force_ev_per_ang"))
                values[index] = raw if key == "cartesian" else (
                    None if invalid_mask else active_magnitude(row, raw)
                )
        available = any(v is not None for v in values.values())
        reason = "活动方向或约束未核实。" if key == "active" else "最大力缺测。"
        figures.append(
            WorkbenchFigure(
                task_ids=[task_key],
                figure_id=_stable_id(f"figure:vasp:{task_id}:force:{key}"),
                output_identity={"OUTCAR": identity} if identity else {},
                figure_type="convergence_curve",
                chart_type="line",
                title=f"VASP · {task_id} · {title}",
                x_axis_label="离子步号" if use_iterations else "完整力块顺序号",
                y_axis_label=label,
                y_axis_unit="eV/Å",
                data_note=(problem or "") + note + (reason if segments and not available else ""),
                source_ref=source,
                data_status="preliminary" if available else "unavailable",
                point_update="replace",
                series=[
                    WorkbenchFigureSeries(
                        task_ids=[task_key],
                        series_id=_stable_id(f"force:{task_id}:{key}:segment:{order}"),
                        label=f"OUTCAR · 观察段 {order + 1}",
                        points=[
                            WorkbenchFigurePoint(
                                task_ids=[task_key],
                                point_id=_stable_id(f"force:{task_id}:{key}:{index}"),
                                x=step,
                                y=values[index],
                                label=(f"完整力块 {row['step']} · 离子步 {step}" if use_iterations
                                       else f"完整力块 {index + 1} · 序号 {step}"),
                                source_ref=source,
                            )
                            for index, step, row in segment
                        ],
                    )
                    for order, segment in enumerate(segments)
                ],
            )
        )
    return figures


def _vasp_temperature_figures(
    result: Mapping[str, Any],
    *,
    task_id: str,
    previous_figures: Sequence[WorkbenchFigure] = (),
) -> list[WorkbenchFigure]:
    """Plot explicit OUTCAR AIMD temperature observations bound to OUTCAR."""
    analysis = result.get("analysis_result")
    summary = analysis.get("outcar_summary") if isinstance(analysis, Mapping) else None
    identity = source_identity(result.get("output_identity"), "OUTCAR")
    figure_id = _stable_id(f"figure:vasp:{task_id}:aimd_temperature")
    if not isinstance(summary, Mapping):
        if not any(figure.figure_id == figure_id for figure in previous_figures):
            return []
        summary = {}
    problem = source_problem(result, "OUTCAR")
    if problem:
        identity = None
    history = summary.get("aimd_temperature_history")
    bound = (
        identity
        and isinstance(summary.get("source_sha256"), str)
        and summary.get("aimd_temperature_history_schema_version")
        == "chem.compute.vasp.outcar-aimd-temperature.v1"
        and isinstance(history, list)
    )
    history = history if bound and isinstance(history, list) else []
    task_key = f"vasp:{_identifier(task_id)}"
    source = (
        WorkbenchReference(ref_id="sha256:" + identity["sha256"], ref_type="artifact")
        if identity
        else None
    )

    def finite_kelvin(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            value = float(value)
        except OverflowError:
            return None
        return value if math.isfinite(value) and value >= 0 else None

    segments: list[list[WorkbenchFigurePoint]] = []
    previous = None
    for index, row in enumerate(history):
        if not isinstance(row, Mapping):
            previous = None
            continue
        value = finite_kelvin(row.get("temperature_k"))
        ordinal = row.get("observation", index + 1)
        if value is None or type(ordinal) is not int or ordinal <= 0:
            previous = None
            continue
        if previous is None or ordinal != previous + 1:
            segments.append([])
        previous = ordinal
        segments[-1].append(
            WorkbenchFigurePoint(
                task_ids=[task_key],
                point_id=_stable_id(f"aimd-temperature:{task_id}:{index}"),
                x=ordinal,
                y=value,
                label=f"温度观察 {ordinal}",
                source_ref=source,
            )
        )
    note = (
        "OUTCAR中明确标记T=或temperature T=的瞬时温度观察\uff1b横轴是记录出现顺序\uff0c"
        "不代表恒温器设置正确、热平衡完成、采样充分、热力学收敛或科学资格。"
        "仅保留已绑定来源的有限非负Kelvin值\uff0c不从动能、目标温度或平均值反推。"
        "本曲线属于preliminary观察\uff0c不代表AIMD结果或论文结论。"
    )
    if len(segments) > 1:
        note += "温度记录缺测或序号不连续处断段。"
    if not segments:
        note += "本次快照未获得已绑定来源的有效温度观察\uff0c不能沿用旧曲线。"
    return [
        WorkbenchFigure(
            task_ids=[task_key],
            figure_id=figure_id,
            output_identity={"OUTCAR": identity} if identity else {},
            figure_type="convergence_curve",
            chart_type="line",
            title=f"VASP · {task_id} · AIMD瞬时温度观察",
            x_axis_label="温度记录出现顺序",
            y_axis_label="瞬时温度",
            y_axis_unit="K",
            data_note=(problem or "") + note,
            source_ref=source,
            data_status="preliminary" if segments else "unavailable",
            point_update="replace",
            series=[
                WorkbenchFigureSeries(
                    task_ids=[task_key],
                    series_id=_stable_id(f"aimd-temperature:{task_id}:series:{order}"),
                    label=f"OUTCAR · 温度观察段 {order + 1}",
                    points=segment,
                )
                for order, segment in enumerate(segments)
            ],
        )
    ]


def _vasp_ionic_figures(
    result: Mapping[str, Any], *, task_id: str, previous_figures: Sequence[WorkbenchFigure] = ()
) -> list[WorkbenchFigure]:
    """Plot observed OSZICAR ionic values, without inferring convergence."""
    analysis = result.get("analysis_result")
    summary = analysis.get("oszicar_summary") if isinstance(analysis, Mapping) else None
    rows = summary.get("ionic_steps") if isinstance(summary, Mapping) else None
    identity = source_identity(result.get("output_identity"), "OSZICAR")
    files = analysis.get("files") if isinstance(analysis, Mapping) else None
    observed_files = isinstance(files, Mapping) and "OSZICAR" in files
    if not isinstance(summary, Mapping) or (not identity and not observed_files):
        prior_id = _stable_id(f"figure:vasp:{task_id}:ionic:free_energy")
        if not any(f.figure_id == prior_id for f in previous_figures):
            return []
    problem = source_problem(result, "OSZICAR")
    if problem:
        identity = None
    rows = rows if isinstance(rows, list) and identity else []
    source = (
        WorkbenchReference(ref_id="sha256:" + identity["sha256"], ref_type="artifact")
        if identity
        else None
    )
    task_key = f"vasp:{_identifier(task_id)}"
    segments: list[list[tuple[int, int, Any]]] = []
    current: list[tuple[int, int, Any]] = []
    previous = None
    for index, row in enumerate(rows[-128:], start=max(0, len(rows) - 128)):
        step = row.get("step") if isinstance(row, Mapping) else None
        if type(step) is not int or step <= 0:
            if current:
                segments.append(current)
                current = []
            previous = None
            continue
        if previous is not None and step != previous + 1:
            segments.append(current)
            current = []
        current.append((index, step, row))
        previous = step
    if current:
        segments.append(current)

    def finite(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            return float(value) if math.isfinite(value) else None
        except OverflowError:
            return None

    note = (
        "OSZICAR离子步观察；F是电子自由能，不是热化学自由能；"
        "汇总行d E保留原值、含义依计算模式\uff0c不能一概作为相邻离子能量差\uff0c"
        "也不是电子步dE或几何力阈值。缺失值留空，步号不连续或无效处断段。"
        "曲线非单调不自动判失败。离子步观察不代表收敛合格、科学资格或论文结论。"
    )
    if not segments:
        note += "本次快照未获得已绑定来源的有效OSZICAR离子步记录\uff0c不能沿用旧曲线。"
    if len(rows) > 128:
        note += f"已截断\uff1a共{len(rows)}条记录\uff0c仅显示末128条\uff0c保留原步号。"
    figures = []
    for field, title, label in (
        ("free_energy", "离子步电子自由能", "电子自由能 F"),
        ("delta_e", "离子步汇总 d E", "离子步汇总 d E\uff08原值\uff09"),
    ):
        figures.append(
            WorkbenchFigure(
                task_ids=[task_key],
                figure_id=_stable_id(f"figure:vasp:{task_id}:ionic:{field}"),
                output_identity={"OSZICAR": identity} if identity else {},
                figure_type="convergence_curve",
                chart_type="line",
                title=f"VASP · {task_id} · {title}",
                x_axis_label="原始离子步序号",
                y_axis_label=label,
                y_axis_unit="eV",
                data_note=(problem or "") + note,
                source_ref=source,
                data_status="preliminary" if any(
                    finite(row.get(field)) is not None for segment in segments for _, _, row in segment
                ) else "unavailable",
                point_update="replace",
                series=[
                    WorkbenchFigureSeries(
                        task_ids=[task_key],
                        series_id=_stable_id(f"ionic:{task_id}:{field}:segment:{order}"),
                        label=f"OSZICAR · 观察段 {order + 1}",
                        points=[
                            WorkbenchFigurePoint(
                                task_ids=[task_key],
                                point_id=_stable_id(f"ionic:{task_id}:{field}:{index}"),
                                x=step,
                                y=finite(row.get(field)),
                                label=f"记录 {index + 1} · 离子步 {step}",
                                source_ref=source,
                            )
                            for index, step, row in segment
                        ],
                    )
                    for order, segment in enumerate(segments)
                ],
            )
        )
    return figures


def _vasp_electronic_figures(
    result: Mapping[str, Any],
    *,
    task_id: str,
    previous_figures: Sequence[WorkbenchFigure] = (),
) -> list[WorkbenchFigure]:
    analysis = result.get("analysis_result")
    summary = analysis.get("oszicar_summary") if isinstance(analysis, Mapping) else None
    history = summary.get("electronic_history") if isinstance(summary, Mapping) else None
    if not isinstance(history, Mapping):
        ids = {
            _stable_id(f"figure:vasp:{task_id}:electronic:{key}") for key in ("energy", "changes")
        }
        if not any(figure.figure_id in ids for figure in previous_figures):
            return []
        history = {}
    identity = source_identity(result.get("output_identity"), "OSZICAR")
    problem = source_problem(result, "OSZICAR")
    if problem:
        identity = None
    bound = (
        identity
        and isinstance(history.get("source_sha256"), str)
        and history.get("schema_version") == "chem.compute.vasp.oszicar-electronic.v1"
        and history.get("status") == "available"
    )
    cycles = history.get("cycles")
    cycles = cycles if bound and isinstance(cycles, list) else []
    segments: list[tuple[Any, list[tuple[int, int, Any]]]] = []
    truncated = len(cycles) > 8
    for cycle in cycles[-8:]:
        if not isinstance(cycle, Mapping) or type(cycle.get("record_index")) is not int:
            continue
        rows = cycle.get("steps")
        if not isinstance(rows, list):
            continue
        truncated |= len(rows) > 128
        current: list[tuple[int, int, Any]] = []
        previous = None
        for index, row in enumerate(rows[-128:], start=max(0, len(rows) - 128)):
            step = row.get("N") if isinstance(row, Mapping) else None
            if type(step) is not int or step <= 0 or (previous is not None and step != previous + 1):
                if current:
                    segments.append((cycle["record_index"], current))
                    current = []
                previous = None
            if type(step) is not int or step <= 0:
                continue
            current.append((index, step, row))
            previous = step
        if current:
            segments.append((cycle["record_index"], current))
    truncated |= len(segments) > 8
    segments = segments[-8:]

    def finite(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            return float(value) if math.isfinite(value) else None
        except OverflowError:
            return None

    valid = any(
        finite(row.get(field)) is not None
        for _, segment in segments
        for _, _, row in segment
        for field in ("E", "dE", "deps")
    )
    note = (
        "OSZICAR电子自洽观察, 不代表收敛合格; E/dE/d eps均保留带符号原值, "
        "不是离子步汇总d E或热化学自由能。循环记录按解析顺序编号, 不推断真实离子步; "
        "缺失值留空, 循环边界及无效或不连续N处断段, 不平滑/补值或自动判定失败。"
    )
    if truncated:
        note += "已截断: 最近8个循环内至多显示末8个连续段, 每循环末128条; 保留原电子N。"
    if not valid:
        note += "本次无已绑定来源的有效电子观察, 不能沿用旧曲线。"
        segments = []
    source = (
        WorkbenchReference(ref_id="sha256:" + identity["sha256"], ref_type="artifact")
        if identity
        else None
    )
    task_key = f"vasp:{_identifier(task_id)}"

    def figure(key: str, title: str, label: str, fields: tuple[str, ...]) -> WorkbenchFigure:
        field_valid = any(
            finite(row.get(field)) is not None
            for _, segment in segments
            for _, _, row in segment
            for field in fields
        )
        return WorkbenchFigure(
            task_ids=[task_key],
            figure_id=_stable_id(f"figure:vasp:{task_id}:electronic:{key}"),
            output_identity={"OSZICAR": identity} if identity else {},
            figure_type="convergence_curve",
            chart_type="line",
            title=f"VASP · {task_id} · 电子自洽{title}",
            x_axis_label="原始电子迭代 N",
            y_axis_label=label,
            y_axis_unit="eV",
            data_note=(problem or "") + note + ("" if field_valid else "本图缺少有效值, 不能沿用旧曲线。"),
            source_ref=source,
            data_status="preliminary" if field_valid else "unavailable",
            point_update="replace",
            series=[
                WorkbenchFigureSeries(
                    task_ids=[task_key],
                    series_id=_stable_id(f"scf:{task_id}:{field}:{cycle}:{order}"),
                    label=f"循环记录 {cycle} · 段 {order + 1} · {field}",
                    points=[
                        WorkbenchFigurePoint(
                            task_ids=[task_key],
                            point_id=_stable_id(f"scf:{task_id}:{field}:{cycle}:{index}"),
                            x=step,
                            y=finite(row.get(field)),
                            label=f"循环记录 {cycle} · 记录 {index + 1} · N={step}",
                            source_ref=source,
                        )
                        for index, step, row in segment
                    ],
                )
                for order, (cycle, segment) in enumerate(segments if field_valid else [])
                for field in fields
            ],
        )

    return [
        figure(key, title, label, fields)
        for key, title, label, fields in (
            ("energy", "电子能量", "电子步自由能 E", ("E",)),
            ("changes", "能量变化", "电子步 dE / d eps", ("dE", "deps")),
        )
    ]
