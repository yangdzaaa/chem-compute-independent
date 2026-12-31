"""Render source-bound MSD diagnostics with existing journal-style XY components."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from itertools import pairwise
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chem_compute_ops.workbench_projection import WorkbenchFigure, WorkbenchFigureSeries


def finite_metric(value: object) -> bool:
    if not isinstance(value, (float, int)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _pairs(values: Any, count: int) -> bool:
    return (isinstance(values, list) and len(values) == count
            and all(isinstance(v, list) and len(v) == 2 and all(map(finite_metric, v)) for v in values)
            and all(a[0] < b[0] for a, b in pairwise(values)))


def xvg_source_matches(analysis: Mapping[str, Any], outer: Any = None) -> bool:
    """Each project GROMACS parse consumes one XVG. Never match an unrelated TPR."""
    plot = analysis.get("plot_data")
    if not isinstance(plot, Mapping):
        return False
    source = plot.get("source_sha256")
    if not isinstance(source, str) or not re.fullmatch("[0-9a-f]{64}", source):
        return False
    size = None
    for identity in (analysis.get("output_identity"), outer):
        if identity is None or identity == {}:
            continue
        if not isinstance(identity, Mapping):
            return False
        files = [v for k, v in identity.items() if isinstance(k, str) and k.lower().endswith(".xvg")]
        if len(files) != 1 or not isinstance(files[0], Mapping) or files[0].get("sha256") != source:
            return False
        for key in ("bytes", "byte_size"):
            if key in files[0]:
                claimed = files[0][key]
                if type(claimed) is not int or claimed <= 0 or size not in (None, claimed):
                    return False
                size = claimed
    if plot.get("raw_only") is True:
        # This parse deliberately kept original labels after rejecting the fit.
        fit = analysis.get("msd_fit_diagnostics")
        return (
            isinstance(fit, Mapping) and fit.get("status") == "unavailable"
            and fit.get("source_sha256") == source and fit.get("reason") == analysis.get("plot_error")
            and bool(fit.get("reason")) and "candidate_diffusion_cm2_s" not in fit
            and plot.get("raw_axis_labels") == {k: plot.get(k + "_axis_label") for k in ("x", "y")}
        )
    method = analysis.get("msd_parameters")
    if analysis.get("analysis_kind") != "msd" or not isinstance(method, Mapping):
        return True
    if method.get("profile_id") != "gromacs.msd.atom-3d.v1":
        return True
    if "series" not in plot:
        # Compact results can retain only the binding and diagnostic arrays.
        return True
    series = plot["series"]
    if not isinstance(series, list) or len(series) != 1 or not isinstance(series[0], Mapping):
        return False
    selection = method.get("analysis_selection")
    if (not isinstance(selection, str) or not selection.strip()
            or analysis.get("selection", selection) != selection or series[0].get("label") != selection):
        return False
    native = re.search(r"\bD\[([^\]]+)\]\s*=", str(plot.get("raw_legend", "")))
    if native:
        group = native[1].strip()
        if group.isdecimal() == selection.isdecimal() and group.casefold() != selection.strip().casefold():
            return False
    raw = plot.get("raw_axis_labels", {})
    if not isinstance(raw, Mapping):
        return False
    for axis, allowed in (("x", ("ps",)), ("y", ("nm^2", "nm²", "nm2", r"nm\S2\N"))):
        if plot.get(axis + "_axis_unit") not in (*allowed, None):
            return False
        for label in (plot.get(axis + "_axis_label"), raw.get(axis, "")):
            if not isinstance(label, str):
                return False
            if axis == "y" and re.search(r"\b(?:RMSD|RMSF|energy|temperature)\b", label, re.I):
                return False
            unit = re.search(r"(?:\(([^()]*)\)|\[([^\[\]]*)\]|/\s*([^/\s]+))\s*$", label)
            if unit and (unit[1] or unit[2] or unit[3] or "").strip() not in (*allowed, "单位未标注"):
                return False
    return True


def _check_display(d: Mapping[str, Any], plot: Mapping[str, Any]) -> bool:
    """Check the diagnostic points without fitting a sampled display curve."""
    count = d["fit_count"]
    line, residuals = d["fit_line"], d["residual_points"]
    start, end = d["actual_fit_window"]
    slope, intercept = d["slope"], d["intercept"]
    if (not _pairs(line, 2) or not _pairs(residuals, min(512, count))
            or d["diagnostic_display_sampled"] is not (count > 512)):
        return False
    for points in (line, residuals):
        if points[0][0] != start or points[-1][0] != end:
            return False
    # The producer fits relative lags, then reports an absolute intercept.
    # Inverting that subtraction loses bits, enough to invalidate a near-zero
    # residual. Verify the reported intercept in the original direction.
    first = line[0][1]
    if not math.isclose(first - slope * start, intercept, rel_tol=1e-12):
        return False

    def predicted(lag: float) -> float:
        return float(slope * (lag - start) + first)

    if not math.isclose(predicted(end), line[1][1], rel_tol=1e-12):
        return False
    if count <= 512 and not math.isclose(
        math.hypot(*(v[1] for v in residuals)) / math.sqrt(count), d["residual_rmse"], rel_tol=1e-10
    ):
        return False
    positive, logs = d["log_log_count"], d["log_log_points"]
    if type(positive) is not int or not 0 <= positive <= count:
        return False
    if positive < 3:
        if logs != [] or d.get("log_log_exponent") is not None:
            return False
    elif not finite_metric(d["log_log_exponent"]) or not _pairs(logs, min(512, positive)):
        return False
    if "series" not in plot:
        return True
    raw = plot["series"][0]["points"]
    n = plot["row_count"]
    if (type(n) is not int or n != d["sample_count"] or not isinstance(raw, list)
            or not 1 <= len(raw) <= min(n, 10000) or not _pairs(raw, len(raw))
            or any(x < 0 or y < 0 for x, y in raw)):
        return False
    if plot.get("sampled", False) is not (n > len(raw)):
        return False
    p = d["parameters"]
    if not raw[0][0] <= p["fit_start"] < p["fit_end"] <= raw[-1][0]:
        return False
    selected = [(x, y) for x, y in raw if p["fit_start"] <= x <= p["fit_end"]]
    if n > len(raw):
        # The producer preserves the file endpoints. Check count bounds and
        # shared residuals, never regress the decimated display instead.
        left, right = raw[0][0], raw[-1][0]
        shared = dict(selected)
        return (
            len(selected) <= count <= n - (len(raw) - len(selected))
            and (p["fit_start"] > left or start == left)
            and (p["fit_end"] < right or end == right)
            and (p["fit_start"] > left or p["fit_end"] < right or count == n)
            and all(start <= x <= end for x in shared)
            and all(math.isclose(shared[x] - predicted(x), error, rel_tol=1e-10)
                    for x, error in residuals if x in shared)
        )
    if len(selected) != count or (selected[0][0], selected[-1][0]) != (start, end):
        return False
    residual_by_x = dict(residuals)
    errors = []
    log_pairs = []
    for x, y in selected:
        err = y - predicted(x)
        if x in residual_by_x and not math.isclose(err, residual_by_x.pop(x), rel_tol=1e-10):
            return False
        errors.append(err)
        if x > 0 and y > 0:
            log_pairs.append((math.log10(x), math.log10(y)))
    if residual_by_x or positive != len(log_pairs):
        return False
    if not math.isclose(math.hypot(*errors) / math.sqrt(count), d["residual_rmse"], rel_tol=1e-10):
        return False
    if positive >= 3:
        # The display covers a subset of the positive pairs in source order.
        it = iter(log_pairs)
        for a, b in logs:
            if not any(math.isclose(a, u, abs_tol=1e-13) and math.isclose(b, v, abs_tol=1e-13)
                       for u, v in it):
                return False
        if not _regression_agrees(log_pairs, d["log_log_exponent"]):
            return False
    return _regression_agrees(selected, slope, d)


def _regression_agrees(points: list[tuple[float, float]], slope: float,
                       d: Mapping[str, Any] | None = None) -> bool:
    # Verify the producer's unweighted OLS identities on complete data only.
    if all(y == points[0][1] for _, y in points):
        return slope == 0 and (d is None or (
            d.get("r_squared") is None and math.isclose(d["intercept"], points[0][1])
        ))
    mx, my = (math.fsum(col) / len(points) for col in zip(*points, strict=True))
    xx = math.fsum((x - mx)**2 for x, _ in points)
    xy = math.fsum((x - mx) * (y - my) for x, y in points)
    yy = math.fsum((y - my)**2 for _, y in points)
    if not xx or not math.isclose(slope * xx, xy, rel_tol=1e-9, abs_tol=1e-12 * math.sqrt(xx * yy)):
        return False
    if d is None:
        return True
    if not math.isclose(slope * mx + d["intercept"], my, abs_tol=1e-12 * abs(slope * mx)):
        return False
    if not yy:
        return d.get("r_squared") is None
    return finite_metric(d.get("r_squared")) and math.isclose(
        d["r_squared"], (xy / math.sqrt(xx * yy))**2, abs_tol=1e-10
    )


def xvg_receipt_matches(analysis: Mapping[str, Any], receipt: Mapping[str, Any]) -> bool:
    """Check the parsed file and any declared trajectory/TPR versions together."""
    from chem_compute_ops.workbench_result_values import _portable_file_identity

    inputs = receipt.get("analysis_input_identity")
    parsed = analysis.get("analysis_input_identity")
    if inputs and parsed:
        if not isinstance(inputs, Mapping) or not isinstance(parsed, Mapping):
            return False
        actual = _portable_file_identity(inputs)
        if (not actual or len(actual) != len(inputs) or len(actual) != len(parsed)
                or actual != _portable_file_identity(parsed)):
            return False
    return xvg_source_matches(analysis, receipt.get("output_identity"))


def verified_msd_fit(analysis: Any) -> Mapping[str, Any] | None:
    """Validate portable scientific evidence as well as the serialized receipt."""
    if not isinstance(analysis, Mapping) or analysis.get("analysis_kind") != "msd":
        return None
    try:
        return _checked_fit(analysis)
    except (ArithmeticError, KeyError, TypeError, ValueError):
        return None


def _checked_fit(analysis: Mapping[str, Any]) -> Mapping[str, Any] | None:
    d, plot, method, parser = (analysis[k] for k in (
        "msd_fit_diagnostics", "plot_data", "msd_parameters", "parser_parameters"
    ))
    if not all(isinstance(v, Mapping) for v in (d, plot, method, parser)):
        return None
    if (not xvg_source_matches(analysis) or d.get("source_sha256") != plot["source_sha256"]
            or d.get("profile_id") != "md.msd.linear-fit-diagnostics.v1"
            or method.get("profile_id") != "gromacs.msd.atom-3d.v1"
            or not isinstance(d.get("native_fit", {}), Mapping)
            or d.get("qualification") != "not_evaluated"):
        return None
    digest = hashlib.sha256(json.dumps(d, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if parser.get("msd_fit_diagnostics_sha256") != digest:
        return None
    declared = parser.get("msd_fit_diagnostics", {})
    if not isinstance(declared, Mapping) or any(d.get(k) != v for k, v in declared.items()):
        return None
    if any(key in parser and parser[key] != analysis.get(key)
           for key in ("msd_parameters", "selection", "gromacs_version", "analysis_kind")):
        return None
    p = d["parameters"]
    if (not isinstance(p, Mapping) or type(p["dimensions"]) is not int
            or (p["dimensions"], p["time_unit"], p["msd_unit"]) != (3, "ps", "nm^2")
            or p["interval"] != "inclusive" or p["time_origin"] != "lag_from_reference"
            or p["regression"] != "unweighted_ols_with_intercept"
            or not finite_metric(p["fit_start"]) or not finite_metric(p["fit_end"])
            or not 0 <= p["fit_start"] < p["fit_end"]):
        return None
    if any(p[k] != method[other] or type(method[other]) is bool for k, other in (
        ("dimensions", "dimensions"), ("time_unit", "time_unit"), ("msd_unit", "msd_unit"),
        ("fit_start", "msd_fit_start_ps"), ("fit_end", "msd_fit_end_ps"),
    )):
        return None
    if (method.get("fit_time_origin", "lag_from_reference") != "lag_from_reference"
            or method.get("position_type", "atom") != "atom"
            or method.get("periodic", True) is not True
            or method.get("make_molecules_whole", True) is not True):
        return None
    lag = method.get("msd_max_lag_ps", p["fit_end"])
    if not finite_metric(lag) or lag < p["fit_end"]:
        return None
    if "analysis_start_ps" in method or "analysis_end_ps" in method:
        start, end, restart = (method[k] for k in ("analysis_start_ps", "analysis_end_ps", "msd_restart_ps"))
        if (not all(map(finite_metric, (start, end, restart)))
                or start < 0 or not 0 < restart <= end - start or lag > end - start):
            return None
    if d.get("status") == "unavailable":
        return d if (isinstance(d.get("reason"), str) and d.get("candidate_diffusion_cm2_s") is None) else None
    if d.get("status") != "estimated":
        return None
    if (type(d["fit_count"]) is not int or type(d["sample_count"]) is not int
            or not 3 <= d["fit_count"] <= d["sample_count"] <= 250_000):
        return None
    if not all(finite_metric(d[k]) for k in ("slope", "intercept", "residual_rmse", "candidate_diffusion_cm2_s")):
        return None
    conversion = d["unit_conversion"]
    if (not isinstance(conversion, Mapping) or conversion["output_unit"] != "cm^2/s"
            or conversion["formula"] != "slope / (2 * dimensions) * msd_per_time_to_cm2_s"
            or conversion["msd_per_time_to_cm2_s"] != 0.01 or d["slope_unit"] != "nm^2/ps"
            or d["slope"] < 0 or d["residual_rmse"] < 0
            or not math.isclose(d["candidate_diffusion_cm2_s"], d["slope"] / 6 * 0.01, rel_tol=1e-12)):
        return None
    direct = analysis.get("diffusion_coefficient_candidate_cm2_s")
    if direct is not None and (
        not finite_metric(direct) or not math.isclose(direct, d["candidate_diffusion_cm2_s"], rel_tol=1e-12)
    ):
        return None
    window = d["actual_fit_window"]
    if (not isinstance(window, list) or len(window) != 2 or not all(map(finite_metric, window))
            or not p["fit_start"] <= window[0] < window[1] <= p["fit_end"]):
        return None
    r2 = d.get("r_squared")
    if r2 is not None and (not finite_metric(r2) or not 0 <= r2 <= 1):
        return None
    return d if _check_display(d, plot) else None


def msd_fit_figures(analysis: Any, original: WorkbenchFigure) -> list[WorkbenchFigure]:
    from chem_compute_ops.workbench_projection import (
        WorkbenchFigure,
        WorkbenchFigurePoint,
        WorkbenchFigureSeries,
    )

    d = verified_msd_fit(analysis)
    if d is None or d.get("status") != "estimated":
        if analysis.get("analysis_kind") == "msd" and "msd_fit_diagnostics" in analysis:
            original.data_note = (original.data_note or "") + "。拟合证据未核实。仅显示原始曲线。"
        return [original]

    def series(key: str, label: str, values: Any) -> WorkbenchFigureSeries:
        if not isinstance(values, list) or not 1 <= len(values) <= 512:
            raise ValueError("invalid_msd_diagnostic_points")
        points = []
        for i, pair in enumerate(values):
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in pair
                )
            ):
                raise ValueError("invalid_msd_diagnostic_points")
            points.append(
                WorkbenchFigurePoint(
                    task_ids=original.task_ids,
                    point_id=f"{original.figure_id}:{key}:{i}",
                    x=pair[0],
                    y=pair[1],
                    source_ref=original.source_ref,
                )
            )
        return WorkbenchFigureSeries(
            task_ids=original.task_ids,
            series_id=f"{original.figure_id}:{key}",
            label=label,
            points=points,
        )

    p = d["parameters"]
    note = (
        f"完整原始 {d['sample_count']} 点中, 请求区间 {p['fit_start']:.6g}-{p['fit_end']:.6g} {p['time_unit']}, "
        f"实际 {d['actual_fit_window'][0]:.6g}-{d['actual_fit_window'][1]:.6g} ps, 选中 {d['fit_count']} 点; "
        f"候选 D = {d['candidate_diffusion_cm2_s']:.6g} cm²/s; "
        f"残差 RMSE = {d['residual_rmse']:.6g} nm²; "
        "未自动选择扩散线性区, 不提供相关MSD的OLS置信区间, 科学资格未评估。"
    )
    if d.get("native_fit", {}).get("status") == "nonfinite":
        note += " 原软件D为非有限值, 未使用; 此为独立显式区间拟合。"
    if d.get("diagnostic_display_sampled"):
        note += " 残差/log-log最多显示512个原始点, 回归使用全部选中点。"
    try:
        fit = series("fit", "区间线性拟合(候选)", d["fit_line"])
        overlay = original.model_copy(
            update={"series": [*original.series, fit], "data_note": f"{original.data_note}; {note}"}
        )
        residuals = series("residual", "原始值 - 区间线性拟合", d["residual_points"])
        zero = series("zero", "零残差参考", [[v[0], 0] for v in d["fit_line"]])
        common: dict[str, Any] = {
            "task_ids": original.task_ids,
            "figure_type": "md_timeseries",
            "chart_type": "line",
            "source_ref": original.source_ref,
            "parser_contract": original.parser_contract,
            "data_note": note,
            "point_update": "replace",
        }
        figures = [
            overlay,
            WorkbenchFigure(
                **common,
                figure_id=f"{original.figure_id}:residual",
                title=f"{original.title} · 区间拟合残差",
                x_axis_label=original.x_axis_label,
                x_axis_unit="ps",
                y_axis_label="残差 (nm²)",
                y_axis_unit="nm²",
                series=[residuals, zero],
            ),
        ]
        values = d.get("log_log_points")
        if values:
            logs = series("log-log", "所选区间的原始正值点", values)
            a, b = values[0], values[-1]
            ref = series("alpha1", "alpha = 1 参考斜率(首点锚定)", [a, [b[0], a[1] + b[0] - a[0]]])
            figures.append(
                WorkbenchFigure(
                    **{
                        **common,
                        "data_note": note
                        + f" 同区间正值 {d['log_log_count']} 点的幂指数 alpha = {d['log_log_exponent']:.6g}; 零值不取对数, alpha不作为自动合格阈值。",
                    },
                    figure_id=f"{original.figure_id}:log-log",
                    title=f"{original.title} · log-log 变化规律",
                    x_axis_label=f"log₁₀[时间间隔 / {p['time_unit']}]",
                    y_axis_label="log₁₀[MSD / nm²]",
                    series=[logs, ref],
                )
            )
        return figures
    except (ValueError, KeyError, TypeError):
        return [original]
