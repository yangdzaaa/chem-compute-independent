"""Project the engine's native IR result for both HTTP and MCP task views."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from chem_compute_ops.workbench_projection_models import (
    WorkbenchFigure,
    WorkbenchFigurePoint,
    WorkbenchFigureSeries,
    WorkbenchReference,
)
from chem_compute_ops.workbench_projection_text import _identifier, _stable_id


def gaussian_ir_figures(
    analysis: Mapping[str, Any], *, task_id: str, source_id: str, engine: str = "gaussian"
) -> list[WorkbenchFigure]:
    spectrum = analysis.get("ir_spectrum")
    if (
        not isinstance(spectrum, Mapping)
        or spectrum.get("schema_version") != f"chem.compute.{engine}.ir-spectrum.v1"
        or spectrum.get("source_sha256") != analysis.get("source_sha256")
    ):
        return []
    if spectrum.get("status") != "available" and analysis.get("job_type") != "frequency":
        return []
    task_key = f"{engine}:{_identifier(task_id)}"
    reference = WorkbenchReference(ref_id=source_id, ref_type="run") if source_id else None
    points = [
        WorkbenchFigurePoint(
            task_ids=[task_key],
            point_id=_stable_id(f"ir:{task_id}:{index}"),
            x=point["x"],
            y=point["y"],
            source_ref=reference,
        )
        for index, point in enumerate(spectrum["points"])
    ]
    profile = spectrum["profile"]
    return [
        WorkbenchFigure(
            task_ids=[task_key],
            figure_id=_stable_id(f"figure:{engine}:{task_id}:ir"),
            figure_type="spectrum",
            chart_type="line",
            title=f"{'Gaussian' if engine == 'gaussian' else 'ORCA'} · {task_id} · 红外光谱",
            x_axis_label="波数",
            x_axis_unit=spectrum["x_axis_unit"],
            y_axis_label="红外强度密度",
            y_axis_unit=spectrum["y_axis_unit"],
            point_update="replace",
            source_ref=reference,
            series=[
                WorkbenchFigureSeries(
                    task_ids=[task_key],
                    series_id=_stable_id(f"series:{engine}:{task_id}:ir"),
                    label="IR",
                    points=points,
                )
            ]
            if points
            else [],
            data_note=(
                f"Lorentzian 展宽; 半高宽 {profile['fwhm_cm1']:g} cm⁻¹; "
                f"频率缩放 {profile['frequency_scale_factor']:g}; 未归一化; "
                f"保留 {len(spectrum['sticks'])} 个原始模式(含零强度); "
                f"参数版本 {profile['version']}。"
                if points
                else "当前输出段没有配对的频率与红外强度。"
            ),
        )
    ]
