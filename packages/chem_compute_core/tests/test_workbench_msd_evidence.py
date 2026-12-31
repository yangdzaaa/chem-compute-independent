"""Cross-check the workbench against the project XVG producer, without a live MD run."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from chem_compute_ops.workbench_msd import verified_msd_fit
from chem_compute_ops.workbench_projection import record_project_operation_result
from chem_compute_ops.workbench_result_values import _numeric_result_rows
from test_md_sampling_workflow import energy_result as _energy
from test_msd_fit_workflow import fitted_result as _fixture

fitted_result: Callable[[Path], dict[str, Any]] = _fixture
energy_result: Callable[[Path], dict[str, Any]] = _energy


def sign(data: dict[str, Any]) -> None:
    digest = hashlib.sha256(json.dumps(
        data["msd_fit_diagnostics"], sort_keys=True, allow_nan=False
    ).encode()).hexdigest()
    data["parser_parameters"]["msd_fit_diagnostics_sha256"] = digest


def project(tmp_path: Path, data: dict[str, Any], task: str = "A", **more: Any) -> dict[str, Any]:
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    path = record_project_operation_result(
        project_root=project, engine="md", task_id=task, action="analyze",
        result={"status": "ok", "analysis_result": data, **more},
    )
    view = json.loads(path.read_text())
    assert isinstance(view, dict)
    return view


@pytest.mark.parametrize(("field", "value"), [
    ("candidate_diffusion_cm2_s", 999.0), ("fit_count", 3.5), ("sample_count", 8),
    ("fit_count", 4), ("r_squared", 2), ("r_squared", 0.1), ("log_log_count", 3.0),
    ("log_log_exponent", 1.0), ("actual_fit_window", [0.02, 0.05]),
    ("source_sha256", None), ("source_sha256", "Z" * 64), ("slope_unit", "nm^2/ns"),
    ("unit_conversion", {}), ("native_fit", None), ("slope", 10**350),
    ("diagnostic_display_sampled", True), ("residual_rmse", 0),
    ("fit_line", [[0.01, 1], [0.05, 2]]), ("log_log_points", []),
    ("residual_points", [[1, 42]]), ("qualification", "qualified"),
])
def test_rehashed_inconsistent_fit_is_not_evidence(tmp_path: Path, field: str, value: Any) -> None:
    data = fitted_result(tmp_path)
    assert verified_msd_fit(data)
    data["msd_fit_diagnostics"][field] = value
    if field == "source_sha256":
        data["plot_data"][field] = value
    sign(data)
    assert verified_msd_fit(data) is None


def test_reopen_invalidates_only_old_fit_and_recovers(tmp_path: Path) -> None:
    data = fitted_result(tmp_path)
    project(tmp_path, data, "B")
    before = project(tmp_path, data)
    d = data["msd_fit_diagnostics"]
    candidate = d["candidate_diffusion_cm2_s"]
    d["candidate_diffusion_cm2_s"] = 999
    sign(data)
    after = project(tmp_path, data)
    def owned(view: dict[str, Any], task: str) -> list[dict[str, Any]]:
        return [f for f in view["figures"] if f["task_ids"] == ["md:" + task] and f["series"]]
    assert owned(before, "B") == owned(after, "B")
    raw, = owned(after, "A")
    assert len(raw["series"]) == 1 and "未核实" in raw["data_note"]
    assert len(raw["series"][0]["points"]) == 7
    assert "999" not in raw["data_note"]
    d["candidate_diffusion_cm2_s"] = candidate
    sign(data)
    restored = project(tmp_path, data)
    assert owned(before, "A") == owned(restored, "A")
    assert all("A" in f["title"] and "0.01" in f["data_note"] for f in owned(restored, "A"))
    for figure in owned(restored, "A"):
        units = (figure["x_axis_unit"], figure["y_axis_unit"])
        assert units == ((None, None) if "log-log" in figure["title"] else ("ps", "nm²"))
        assert figure["parser_contract"] == data["parser_contract"]


@pytest.mark.parametrize("conflict", ["inner", "outer", "bytes", "raw_label", "unit", "selection",
                                      "fit_label", "input", "wrong_group", "quantity"])
def test_xvg_provenance_conflict_cannot_reuse_last_fit(tmp_path: Path, conflict: str) -> None:
    data = fitted_result(tmp_path)
    binding = json.loads(json.dumps(data["output_identity"]))
    project(tmp_path, data, output_identity=binding)
    if conflict == "inner":
        data["output_identity"]["msd.xvg"]["sha256"] = "b" * 64
    elif conflict == "outer":
        binding["msd.xvg"]["sha256"] = "a" * 64
    elif conflict == "bytes":
        binding["msd.xvg"]["bytes"] += 1
    elif conflict == "raw_label":
        data["plot_data"]["raw_axis_labels"]["x"] = "Time (ns)"
    elif conflict == "unit":
        data["plot_data"]["y_axis_label"] = "MSD (Å²)"
    elif conflict == "fit_label":
        data["plot_data"]["x_axis_unit"] = "fs"
    elif conflict == "input":
        data["analysis_input_identity"] = {"source": {"sha256": "f" * 64, "bytes": 123}}
        project(tmp_path, data, "C", output_identity=binding)
        outer = {"source": {"sha256": "a" * 64, "bytes": 123}}
        view = project(tmp_path, data, "C", output_identity=binding, analysis_input_identity=outer)
        assert not any(f["series"] for f in view["figures"] if f["task_ids"] == ["md:C"])
        assert any(f["series"] for f in view["figures"] if f["task_ids"] == ["md:A"])
        return
    elif conflict == "quantity":
        data["plot_data"]["raw_axis_labels"]["y"] = "RMSD (nm^2)"
    elif conflict == "wrong_group":
        data["selection"] = "Water"
    else:
        data["plot_data"]["series"][0]["label"] = "different"
    view = project(tmp_path, data, output_identity=binding)
    assert not any(f["series"] for f in view["figures"])


def test_damaged_residual_or_raw_pair_cannot_relabel_slope(tmp_path: Path) -> None:
    data = fitted_result(tmp_path)
    data["plot_data"]["series"][0]["points"][2][1] += 0.01
    assert verified_msd_fit(data) is None
    data = fitted_result(tmp_path)
    data["msd_fit_diagnostics"]["residual_points"][1][0] += 0.01
    sign(data)
    assert verified_msd_fit(data) is None


def test_bad_candidate_does_not_hide_sibling_energy(tmp_path: Path) -> None:
    data = {"energy_ev": 0.0, "diffusion_coefficient": 0.0,
            "units": {"diffusion_coefficient": "cm^2/s"}}
    first = project(tmp_path, data)
    row, = [r for r in first["raw_results"] if r["type"] == "diffusion_coefficient"]
    assert "候选" in row["label"] and row["value"] == "0 cm²/s"
    assert any(f["y_axis_unit"] == "cm²/s" and "候选" in f["title"] for f in first["figures"])
    changed = project(tmp_path, {**data, "diffusion_coefficient_unit": "m^2/s"})
    assert not any(r.get("value") for r in changed["raw_results"] if r["type"] == "diffusion_coefficient")
    figure, = [f for f in changed["figures"] if f["series"]]
    assert figure["y_axis_unit"] == "eV"


def test_candidate_unit_in_metric_name_and_explicit_conflict() -> None:
    def rows(**kwargs: Any) -> list[dict[str, Any]]:
        return _numeric_result_rows(analysis=kwargs, source_id="source", engine="md",
                                    task_id="a", action="analyze")
    key = "diffusion_coefficient_candidate_cm2_s"
    good, = rows(**{key: 1.23e-5})
    assert good["value"] == "1.23e-05 cm²/s" and "候选" in good["label"]
    for bad in ({key: 1.23e-5, "units": {key: "m²/s"}},
                {"diffusion_coefficient": 1}, {key: -1}, {key: True}, {key: 10**350}):
        assert not any(r.get("value") for r in rows(**bad))


@pytest.mark.parametrize("error", ["unit", "digest", "count", "block_count", "remainder", "group", "noninteger"])
def test_sampling_diagnostics_cannot_outlive_own_evidence(tmp_path: Path, error: str) -> None:
    data = energy_result(tmp_path)
    before = project(tmp_path, data)
    assert len(before["figures"]) == 3
    d = data["sampling_diagnostics"]
    block = d["series"][0]["blocks"][-1]
    if error == "unit":
        d["value_axis_label"] = "Energy (eV)"
    elif error == "count":
        d["sample_count"] += 1
    elif error == "block_count":
        block["block_count"] += 1
    elif error == "remainder":
        block["discarded_tail_count"] += 1
    elif error == "group":
        d["series"][0]["label"] = "Temperature"
    elif error == "noninteger":
        block["block_size"] = 2.5
    if error != "digest":
        data["parser_parameters"]["sampling_diagnostics_sha256"] = hashlib.sha256(
            json.dumps(d, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
    else:
        data["parser_parameters"]["sampling_diagnostics_sha256"] = "e" * 64
    view = project(tmp_path, data)
    raw, = [f for f in view["figures"] if f["series"]]
    assert raw["y_axis_label"] == "Energy (kJ/mol)" and len(raw["series"][0]["points"]) == 257
    assert (raw["x_axis_unit"], raw["y_axis_unit"]) == ("ps", "kJ/mol")


@pytest.mark.parametrize("n", [3, 513, 25_001])
def test_actual_fit_uses_all_rows_including_zero_and_flat_series(tmp_path: Path, n: int) -> None:
    from chem_compute_md.msd_fit import MsdFitParameters, xvg_msd_fit

    data = fitted_result(tmp_path)
    method = data["msd_parameters"]
    method.update(msd_fit_start_ps=0.0, msd_fit_end_ps=n-1, msd_max_lag_ps=n-1, analysis_end_ps=n)
    rows = [[float(i), 0.1 if n == 3 else 0.006 * i] for i in range(n)]
    plot = data["plot_data"]
    plot.update(row_count=n, sampled=n > 10000)
    plot["series"][0]["points"] = rows[::5] if plot["sampled"] else rows
    data["parser_parameters"] = {}
    data["msd_fit_diagnostics"] = xvg_msd_fit(
        rows, source_sha256=plot["source_sha256"], sample_count=n, legends={},
        parameters=MsdFitParameters(dimensions=3, time_unit="ps", msd_unit="nm^2",
                                    fit_start=0, fit_end=n-1),
    )
    sign(data)
    checked = verified_msd_fit(data)
    assert checked and checked["fit_count"] == n
    assert checked["candidate_diffusion_cm2_s"] == pytest.approx(0 if n == 3 else 1e-5)
    data["msd_fit_diagnostics"]["fit_count"] -= 1
    sign(data)
    assert verified_msd_fit(data) is None


def test_msd_estimate_requires_fit_lag_compatible_with_profile(tmp_path: Path) -> None:
    data = fitted_result(tmp_path)
    data["msd_parameters"]["msd_max_lag_ps"] = 0.02
    assert verified_msd_fit(data) is None


@pytest.mark.parametrize("change", ["profile", "version", "clipping", "fit_time_origin", "formula", "conversion"])
def test_parser_context_contradiction_keeps_the_original_series(tmp_path: Path, change: str) -> None:
    data = fitted_result(tmp_path)
    d = data["msd_fit_diagnostics"]
    if change == "profile":
        data["parser_parameters"]["msd_parameters"] = dict(data["msd_parameters"], msd_fit_end_ps=0.04)
    elif change == "version":
        data["parser_parameters"]["gromacs_version"] = "2026.1"
    elif change == "clipping":
        data["msd_parameters"]["analysis_end_ps"] = 0.03
    elif change == "fit_time_origin":
        data["msd_parameters"]["fit_time_origin"] = "absolute"
    elif change == "formula":
        d["unit_conversion"]["formula"] = "slope / 2"
    else:
        d["unit_conversion"]["msd_per_time_to_cm2_s"] = 1
    sign(data)
    assert verified_msd_fit(data) is None
    raw, = project(tmp_path, data)["figures"]
    assert len(raw["series"]) == 1


def test_job_versions_are_not_reassigned_after_invalid_diagnostics(tmp_path: Path) -> None:
    data = fitted_result(tmp_path)
    first, second = ("calculation." + k * 64 for k in ("a", "b"))
    project(tmp_path, data, calculation_id=first)
    data["msd_fit_diagnostics"]["fit_count"] = 0
    sign(data)
    current = project(tmp_path, data, calculation_id=second)
    old = [f for f in current["figures"] if f["calculation_id"] == first]
    new = [f for f in current["figures"] if f["calculation_id"] == second and f["series"]]
    assert len(old) == 3 and all(".history." in f["figure_id"] for f in old)
    assert len(new) == 1 and len(new[0]["series"]) == 1
    assert all(p["calculation_id"] == second for p in new[0]["series"][0]["points"])


def test_multiple_fit_windows_stay_independent_on_repair(tmp_path: Path) -> None:
    data = fitted_result(tmp_path)
    second_fit: Callable[[Path, float], dict[str, Any]] = _fixture
    second = second_fit(tmp_path, 0.04)
    project(tmp_path, data)
    before = project(tmp_path, second)["figures"]
    assert len(before) == 6
    data["msd_fit_diagnostics"]["candidate_diffusion_cm2_s"] = -1
    sign(data)
    after = project(tmp_path, data)["figures"]
    original = {f["figure_id"]: f for f in before}
    assert sum(f == original[f["figure_id"]] for f in after) == 3
    assert sum(bool(f["series"]) for f in after) == 4


@pytest.mark.parametrize("error", [None, "xvg_msd_unit_conflict", "xvg_msd_group_conflict"])
def test_removed_diagnostic_does_not_leave_current_residuals(tmp_path: Path, error: str | None) -> None:
    data = fitted_result(tmp_path)
    initial = project(tmp_path, data)["figures"]
    partial = {k: v for k, v in data.items() if k not in ("msd_fit_diagnostics", "parser_parameters")}
    if error:
        partial.pop("plot_data")
        partial["plot_error"] = error
    after = project(tmp_path, partial)["figures"]
    assert len(after) == len(initial)
    assert sum(len(f["series"]) for f in after) == int(error is None)
    assert project(tmp_path, data)["figures"] == initial


def test_same_analysis_cannot_report_two_different_candidate_values(tmp_path: Path) -> None:
    data = fitted_result(tmp_path)
    data["diffusion_coefficient_candidate_cm2_s"] = 999
    assert verified_msd_fit(data) is None
    raw, = project(tmp_path, data)["figures"]
    assert len(raw["series"]) == 1


def test_first_source_conflict_survives_reopening_as_unavailable(tmp_path: Path) -> None:
    data = fitted_result(tmp_path)
    first = project(tmp_path, data, output_identity={"msd.xvg": {"sha256": "f" * 64}})
    item, = first["figures"]
    assert not item["series"] and item["data_status"] == "unavailable"
    assert item["source_ref"] is None and "未核实" in item["data_note"]
    assert len(project(tmp_path, data)["figures"]) == 3


@pytest.mark.parametrize("conflict", ["output_identity", "analysis_input_identity"])
def test_table_review_and_note_share_fit_evidence(tmp_path: Path, conflict: str) -> None:
    from chem_compute_ops.project_task_store import _task_review, analysis_metrics

    data = fitted_result(tmp_path)
    data["analysis_input_identity"] = {"source": {"sha256": "b" * 64, "bytes": 42}}
    data["energy_ev"] = -1.0
    data["diffusion_coefficient_candidate_cm2_s"] = data["msd_fit_diagnostics"]["candidate_diffusion_cm2_s"]
    receipt = {"analysis_result": data, conflict: data[conflict]}
    record = {"analysis_id": "stored"}
    valid = _task_review(record, receipt)["observations"]
    summary = valid["msd_fit_diagnostics"]
    for field in ("slope", "slope_unit", "sample_count", "fit_count", "actual_fit_window",
                  "r_squared", "candidate_diffusion_cm2_s", "source_sha256"):
        assert summary[field] == data["msd_fit_diagnostics"][field]
    assert valid["candidate_diffusion_cm2_s"] == summary["candidate_diffusion_cm2_s"]
    assert analysis_metrics(receipt)["msd_fit_diagnostics"] == summary
    assert "residual_points" not in summary
    wrong = {key: {**item, "sha256": "c" * 64} for key, item in data[conflict].items()}
    mismatch = {conflict: wrong}
    for view in (_task_review(record, {**receipt, **mismatch}), _task_review({**record, **mismatch}, receipt)):
        assert view["observations"]["msd_fit_status"] == "unavailable"
        assert "sampling_review" in view["findings"]
        assert "candidate_diffusion_cm2_s" not in view["observations"]
    assert "candidate_diffusion_cm2_s" not in analysis_metrics({**receipt, **mismatch})["msd_fit_diagnostics"]
    good = project(tmp_path, data, **{conflict: data[conflict]})
    bad = project(tmp_path, data, **mismatch)
    assert "cm" in str(good["tasks"][0]["stages"][0]["result_note"]["findings"])
    assert "cm" not in str(bad["tasks"][0]["stages"][0]["result_note"]["findings"])
    assert not any("diffusion" in r["type"] and r["value"] is not None for r in bad["raw_results"])
    assert any(r["type"] == "energy_ev" and r["value"] == "-1 eV" for r in bad["raw_results"])
    assert all(f["data_status"] == "unavailable" for f in bad["figures"] if "扩散系数" in f["title"])


@pytest.mark.parametrize("field", ["source", "point_task", "point_run", "series_task", "series_run", "file"])
def test_cached_xvg_provenance_rechecked_on_read_and_export(tmp_path: Path, field: str) -> None:
    from chem_compute_ops.project_plots import plot_from_figure
    from chem_compute_ops.workbench_projection import WorkbenchFigure

    data = fitted_result(tmp_path)
    view = project(tmp_path, data, output_identity=data["output_identity"])
    for payload in view["figures"]:
        figure = WorkbenchFigure.model_validate(payload)
        assert plot_from_figure(figure).datasets
        figure.calculation_id = "run-A"
        series = figure.series[0]
        point = series.points[0]
        if field == "source":
            point.source_ref = figure.source_ref.model_copy(update={"ref_id": "sha256:" + "c" * 64})
        elif field == "file":
            figure.output_identity = {"other.xvg": {"sha256": "d" * 64}}
        elif field.endswith("_task"):
            (point if field.startswith("point") else series).task_ids = ["md:different"]
        else:
            (point if field.startswith("point") else series).calculation_id = "run-B"
        cached = WorkbenchFigure.model_validate(figure.model_dump())
        assert not cached.series and cached.data_status == "unavailable"
        with pytest.raises(ValueError, match="project_figure_unavailable"):
            plot_from_figure(figure)


def test_raw_energy_refresh_cannot_keep_older_confidence_bars(tmp_path: Path) -> None:
    data = energy_result(tmp_path)
    initial = project(tmp_path, data)
    assert len(initial["figures"]) == 3
    plain = {k: v for k, v in data.items() if k not in ("sampling_diagnostics", "parser_parameters")}
    after = project(tmp_path, plain)
    assert [f["figure_type"] for f in after["figures"] if f["series"]] == ["md_timeseries"]
    assert project(tmp_path, data)["figures"] == initial["figures"]


def test_untrusted_raw_xvg_y_does_not_break_other_metrics(tmp_path: Path) -> None:
    data = fitted_result(tmp_path)
    data["energy_ev"] = -1
    data["plot_data"]["series"][0]["points"][2][1] = 10**350
    figures = project(tmp_path, data)["figures"]
    assert [f["y_axis_unit"] for f in figures if f["series"]] == ["eV"]
    assert any(f["data_status"] == "unavailable" for f in figures)


@pytest.mark.parametrize("offset", [0, 1234])
def test_residuals_follow_the_producers_relative_lag_origin(tmp_path: Path, offset: int) -> None:
    from chem_compute_md.msd_fit import MsdFitParameters, xvg_msd_fit

    data = fitted_result(tmp_path)
    rows = [[float(offset + i), i / 10] for i in range(5)]
    start, end = float(offset + 1), float(offset + 4)
    data["msd_parameters"].update(msd_fit_start_ps=start, msd_fit_end_ps=end,
                                  msd_max_lag_ps=end, analysis_end_ps=end + 1)
    plot = data["plot_data"]
    plot.update(row_count=len(rows), sampled=False)
    plot["series"][0]["points"] = rows
    data["parser_parameters"] = {}
    fit = data["msd_fit_diagnostics"] = xvg_msd_fit(
        rows, source_sha256=plot["source_sha256"], sample_count=len(rows), legends={},
        parameters=MsdFitParameters(dimensions=3, time_unit="ps", msd_unit="nm^2",
                                    fit_start=start, fit_end=end),
    )
    assert fit["status"] == "estimated"
    sign(data)
    assert verified_msd_fit(data) == fit
    assert fit["candidate_diffusion_cm2_s"] == pytest.approx(.1 / 6 * .01)
    for key, replacement in (("slope", .11), ("actual_fit_window", [start + 1, end]), ("intercept", 1.0)):
        old = fit[key]
        fit[key] = replacement
        sign(data)
        assert verified_msd_fit(data) is None
        fit[key] = old
