"""Cross-check each VASP observation against its own archived file."""
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from chem_compute_ops.workbench_projection import record_project_operation_result
from chem_compute_ops.workbench_projection_models import WorkbenchFigure
from chem_compute_ops.workbench_runtime import ProjectionFileStore, ProjectionReadError
from chem_compute_ops.workbench_service import WorkbenchProject, WorkbenchService

Payload = dict[str, Any]


def _source() -> Payload:
    return {
        "status": "ok", "analysis_id": "analysis." + "1" * 64, "output_origin": "local_import",
        "output_identity": {"OSZICAR": {"sha256": "a" * 64, "bytes": 412},
                            "OUTCAR": {"sha256": "c" * 64, "bytes": 731}},
        "analysis_result": {
            "files": {"OSZICAR": True, "OUTCAR": True},
            "energy_ev": -95., "max_force_ev_per_ang": 3,
            "oszicar_summary": {
                "ionic_steps": [{"step": 1, "free_energy": -102., "delta_e": 0}],
                "electronic_history": {
                    "schema_version": "chem.compute.vasp.oszicar-electronic.v1",
                    "source_sha256": "a" * 64, "status": "available",
                    "cycles": [{"record_index": 1, "steps": [{"N": 1, "E": -101., "dE": 0}]}],
                },
            },
            "outcar_summary": {
                "source_sha256": "c" * 64, "source_bytes": 731, "source_unchanged": True,
                "energy_sigma0_ev": -94., "max_force_ev_per_ang": 3,
                "force_history_schema_version": "chem.compute.vasp.outcar-force-history.v1",
                "force_history": [{"step": 1, "max_force_ev_per_ang": 3, "active_max_force_ev_per_ang": 0}],
                "aimd_temperature_history_schema_version": "chem.compute.vasp.outcar-aimd-temperature.v1",
                "aimd_temperature_history": [{"observation": 1, "temperature_k": 300.}],
            },
        },
    }


def _project(root: Path, data: Payload, task: str = "si") -> Payload:
    before = deepcopy(data)
    p = record_project_operation_result(project_root=root, engine="vasp", task_id=task,
                                        action="analyze", result=data)
    assert data == before
    payload: Payload = json.loads(p.read_text())
    return payload


def _curves(projection: Payload, name: str, task: str = "si") -> list[Payload]:
    return [f for f in projection["figures"] if f["task_ids"] == ["vasp:" + task]
            and (" · 离子步" in f["title"] or "电子自洽" in f["title"]) == (name == "OSZICAR")]


@pytest.mark.parametrize("file", ["OSZICAR", "OUTCAR"])
@pytest.mark.parametrize("problem", ["file_hash", "summary_hash", "bytes", "changed", "timeout", "missing"])
def test_only_unverified_file_loses_its_values_and_recovers(tmp_path: Path, file: str, problem: str) -> None:
    other = "OSZICAR" if file == "OUTCAR" else "OUTCAR"
    data = _source()
    initial = _project(tmp_path, data)
    assert len(_curves(initial, "OSZICAR")) == 4 and len(_curves(initial, "OUTCAR")) == 5
    assert all(f["series"] for f in initial["figures"])
    bad = deepcopy(data)
    analysis = bad["analysis_result"]
    summary = analysis[file.lower() + "_summary"]
    if problem == "file_hash":
        analysis["files"][file] = {"sha256": "b" * 64}
    elif problem == "summary_hash":
        summary["source_sha256"] = "b" * 64
    elif problem == "bytes":
        analysis["files"][file] = {**data["output_identity"][file], "byte_size": 999}
    elif problem == "changed":
        summary["source_unchanged"] = False
    elif problem == "timeout":
        analysis["files"][file] = {"exists": True, "status": "timeout"}
    else:
        analysis["files"][file] = False
    blocked = _project(tmp_path, bad)
    assert _curves(blocked, other) == _curves(initial, other)
    empty = _curves(blocked, file)
    assert len(empty) == len(_curves(initial, file))
    assert all(not f["series"] and f["data_status"] == "unavailable" for f in empty)
    reason = {"timeout": "未核实", "missing": "缺失"}.get(problem, "不一致")
    assert all(reason in f["data_note"] and not f.get("source_ref") for f in empty)
    findings = blocked["tasks"][0]["stages"][0]["result_note"]["findings"]
    assert "可用图源标识 1/2" in findings[0] and any(file in f and reason in f for f in findings)
    assert blocked["result_state"] == "needs_review"
    if file == "OUTCAR":
        assert not any(r.get("value") for r in blocked["raw_results"]
                       if r["type"] in ("energy_ev", "max_force_ev_per_ang"))
    recovered = _project(tmp_path, data)
    assert recovered["figures"] == initial["figures"]
    assert not any(r["type"] == "warning" and r["status"] == "review"
                   and file in r["label"] for r in recovered["raw_results"])


def test_same_source_gap_and_delayed_update_cannot_bridge_or_repopulate(tmp_path: Path) -> None:
    data = _source()
    data["task_event_recorded_at_ns"] = 10
    summary = data["analysis_result"]["oszicar_summary"]
    summary["ionic_steps"].append({"step": 3, "free_energy": -99., "delta_e": -.2})
    summary["electronic_history"]["cycles"][0]["steps"].append({"N": 3, "E": -99., "dE": .1})
    first = _project(tmp_path, data)
    for f in _curves(first, "OSZICAR"):
        assert all(len(s["points"]) == 1 for s in f["series"])
    _project(tmp_path, data, task="other")
    broken = deepcopy(data)
    broken["task_event_recorded_at_ns"] = 12
    broken["analysis_result"]["oszicar_summary"]["electronic_history"]["source_sha256"] = "d" * 64
    _project(tmp_path, broken)
    latest = _project(tmp_path, data)
    assert all(not f["series"] for f in _curves(latest, "OSZICAR"))
    assert all(f["series"] for f in _curves(latest, "OSZICAR", task="other"))
    assert _curves(latest, "OUTCAR") == _curves(first, "OUTCAR")


def test_dos_only_event_cannot_invalidate_geometry_or_mix_output(tmp_path: Path) -> None:
    initial = _project(tmp_path, _source())
    data: Payload = {
        "status": "ok", "output_identity": {"DOSCAR": {"sha256": "e" * 64}},
        "analysis_result": {
            "analysis_kind": "dos",
            "plot_data": {
                "schema_version": "chem.compute.vasp.dos-plot.v1",
                "source_sha256": "e" * 64, "projection": "total", "energy_reference": "E-E_F",
                "fermi_energy_ev": 4.0, "x_axis_unit": "eV", "y_axis_unit": "states/eV/cell",
                "series": [{"label": "Total", "points": [[-1.0, 0], [0.0, 3.0]]}],
            },
        },
    }
    for sha in ("e", "f", "e"):
        data["analysis_result"]["plot_data"]["source_sha256"] = sha * 64
        figures = _project(tmp_path, data)["figures"]
        assert [f for f in figures if f["figure_type"] != "dos"] == initial["figures"]
        dos, = [f for f in figures if f["figure_type"] == "dos"]
        assert bool(dos["series"]) is (sha == "e")
        assert bool(dos.get("source_ref")) is (sha == "e")
    other = _project(tmp_path, data, "other")
    data["analysis_result"] = {"analysis_kind": "dos", "files": {"DOSCAR": {"status": "timeout"}}}
    missing = _project(tmp_path, data)
    assert [f for f in missing["figures"] if f["task_ids"] == ["vasp:other"]] == [
        f for f in other["figures"] if f["task_ids"] == ["vasp:other"]
    ]
    prior, = [f for f in missing["figures"] if f["figure_type"] == "dos" and f["task_ids"] == ["vasp:si"]]
    assert not prior["series"] and "未核实" in prior["data_note"]


def test_wrong_project_projection_is_neither_read_nor_merged(tmp_path: Path) -> None:
    original = _project(tmp_path, _source())
    path = tmp_path / ".chem-compute/workbench/projection.json"
    store = ProjectionFileStore(path)
    foreign = dict(original, workspace_id="workspace." + "9" * 20)
    path.write_text(json.dumps(foreign))
    with pytest.raises(ProjectionReadError, match="workspace"):
        store.read()
    with pytest.raises(ValueError, match="workspace"):
        _project(tmp_path, _source())
    assert json.loads(path.read_text()) == foreign
    path.write_text(json.dumps(original))
    assert store.read().projection.workspace_id == original["workspace_id"]


@pytest.mark.parametrize("fault", ["point", "file", "task", "calculation", "status", "owner", "lost"])
def test_recheck_persisted_curve_before_read_or_export(tmp_path: Path, fault: str) -> None:
    data = _project(tmp_path, _source())
    fig = _curves(data, "OSZICAR")[0]
    point = fig["series"][0]["points"][0]
    if fault == "point":
        point["source_ref"]["ref_id"] = "sha256:" + "b" * 64
    elif fault == "file":
        fig["output_identity"]["OSZICAR"]["sha256"] = "b" * 64
    elif fault == "calculation":
        fig["calculation_id"] = "one"
        point["calculation_id"] = "two"
    elif fault == "status":
        fig["data_status"] = "unavailable"
    elif fault == "owner":
        fig["task_ids"] = ["vasp:another"]
    elif fault == "lost":
        fig["output_identity"] = {}
    else:
        point["task_ids"] = ["vasp:other"]
    assert not WorkbenchFigure.model_validate(fig).series
    path = tmp_path / ".chem-compute/workbench/projection.json"
    path.write_text(json.dumps(data))
    cached = ProjectionFileStore(path).read().projection
    assert sum(bool(f.series) for f in cached.figures) == 8
    invalid, = [f for f in cached.figures if not f.series]
    assert invalid.figure_id == fig["figure_id"] and invalid.data_status == "unavailable"
    assert not invalid.source_ref and invalid.point_update == "replace"


def test_page_and_detail_recheck_same_record_before_comparison_or_replay(tmp_path: Path) -> None:
    source = _source()
    source["analysis_result"]["diagnostic_summary"] = {
        "nelm_limit_contacts": 4, "complete_steps": 5, "nonconverged_steps": 3,
        "unknown_scf_steps": 1, "latest_frame_confirmed": True, "endpoint_scf_converged": True,
    }
    record = {
        "engine": "vasp", "project_root": str(tmp_path), "event_id": "one", "task_id": "sample",
        "analysis_id": source["analysis_id"], "output_identity": source["output_identity"],
        "operation_results": {"analyze": source},
    }
    review: Payload = {
        "labels": {"kind": "test"}, "analysis_id": source["analysis_id"],
        "observations": {"energy_ev": -95, "complete_steps": 5, "nonconverged_steps": 3},
    }
    compact = {k: v for k, v in record.items() if k != "operation_results"}
    entity = sha256(str(tmp_path).encode()).hexdigest() + ":sample"
    reads: list[list[str]] = []

    def page(scope: str, **kwargs: list[str]) -> tuple[list[SimpleNamespace], None]:
        reads.append(kwargs["entity_ids"])
        return [SimpleNamespace(key=SimpleNamespace(entity_id=entity), payload={"record": record})], None

    project = SimpleNamespace(id="demo", root=tmp_path)
    service = SimpleNamespace(
        operations={"demo": SimpleNamespace(store=SimpleNamespace(read_scope_recent_page=page))},
        _application_call=lambda *args: {
            "tasks": [{**compact, "review": review}],
            "task": {**record, "review": {**review, "segments": [{"frames": [{"step": 1}]}]}},
        },
    )
    for name in ("OSZICAR", "OUTCAR", None):
        source["analysis_result"]["files"] = {name: {"status": "timeout"}} if name else {}
        response = WorkbenchService.call(
            cast(WorkbenchService, service), cast(WorkbenchProject, project), "tasks", {"view": "full"}
        )
        for row in [response["task"], *response["tasks"]]:
            checked = row["review"]
            assert checked["labels"] == review["labels"]
            if name:
                assert "未核实" in checked["source_issue"]
            if name == "OUTCAR":
                assert not checked.get("segments") and not checked.get("observations")
            else:
                assert checked["observations"]["energy_ev"] == -95
                assert checked["observations"]["nelm_limit_contacts"] == 4
        assert "segments" not in response["tasks"][0]["review"]
    assert reads == [[entity]] * 3
    assert "nelm_limit_contacts" not in review["observations"]


def test_scf_contacts_are_not_failures_and_endpoint_is_separate(tmp_path: Path) -> None:
    data = _source()
    data["analysis_result"]["outcar_summary"]["nelm_reached"] = True
    data["analysis_result"]["diagnostic_summary"] = {
        "complete_steps": 5, "nonconverged_steps": 3, "unknown_scf_steps": 1,
        "nelm_limit_contacts": 4, "endpoint_scf_converged": True, "latest_frame_confirmed": True,
    }
    note = _project(tmp_path, data)["tasks"][0]["stages"][0]["result_note"]
    assert "vasp_electronic_not_converged" not in str(note["diagnostics"])
    text = " ".join(note["findings"])
    assert "3/5" in text and "NELM 触限 4" in text and "未确认 1" in text and "末帧 SCF 收敛" in text
    data["analysis_result"]["diagnostic_summary"]["latest_frame_confirmed"] = False
    note = _project(tmp_path, data)["tasks"][0]["stages"][0]["result_note"]
    assert "末帧 SCF 收敛" not in str(note)
    data["analysis_result"]["diagnostic_summary"]["complete_steps"] = 0
    note = _project(tmp_path, data)["tasks"][0]["stages"][0]["result_note"]
    assert "/0" not in str(note)


def test_temperature_window_keeps_source_ordinals_and_gaps(tmp_path: Path) -> None:
    data = _source()
    summary = data["analysis_result"]["outcar_summary"]
    summary["aimd_temperature_history"] = [
        {"observation": 211, "temperature_k": 300}, {"observation": 212, "temperature_k": None},
        {"observation": 213, "temperature_k": 0}, {"observation": 215, "temperature_k": 315},
    ]
    figure, = [f for f in _project(tmp_path, data)["figures"] if f["y_axis_unit"] == "K"]
    segments = [[(p["x"], p["y"]) for p in s["points"]] for s in figure["series"]]
    assert segments == [[(211, 300)], [(213, 0)], [(215, 315)]]
    assert "断段" in figure["data_note"]


def test_no_scf_samples_do_not_discard_bound_ionic_records(tmp_path: Path) -> None:
    data = _source()
    summary = data["analysis_result"]["oszicar_summary"]
    summary["electronic_history"]["status"] = "unavailable"
    figures = _curves(_project(tmp_path, data), "OSZICAR")
    assert [bool(f["series"]) for f in figures] == [True, True, False, False]


@pytest.mark.parametrize("file", ["OSZICAR", "OUTCAR"])
def test_partial_source_notice_keeps_unmentioned_file_and_history(tmp_path: Path, file: str) -> None:
    payload = _source()
    other = "OUTCAR" if file == "OSZICAR" else "OSZICAR"
    initial = _project(tmp_path, payload)
    payload["analysis_result"] = {"files": {file: {"status": "timeout"}}}
    payload["output_identity"].pop(other)
    after = _project(tmp_path, payload)
    assert _curves(after, other) == _curves(initial, other)
    assert all(not f["series"] for f in _curves(after, file))


def test_cache_replacement_with_new_outcar_cannot_keep_old_energy(tmp_path: Path) -> None:
    data = _source()
    _project(tmp_path, data)
    data["output_identity"]["OUTCAR"]["sha256"] = "d" * 64
    data["analysis_result"] = {"files": {"OUTCAR": True}, "outcar_summary": {"source_sha256": "d" * 64}}
    refreshed = _project(tmp_path, data)
    assert not any(f["series"] for f in _curves(refreshed, "OUTCAR"))
    assert not any(r.get("value") is not None for r in refreshed["raw_results"]
                   if r.get("type") in ("energy_ev", "max_force_ev_per_ang"))
    assert all(f["series"] for f in _curves(refreshed, "OSZICAR"))


def test_cached_unavailable_snapshot_does_not_replace_historical_calculation(tmp_path: Path) -> None:
    data = _source()
    data["calculation_id"] = "calculation." + "a" * 64
    _project(tmp_path, data)
    next_version = deepcopy(data)
    next_version["calculation_id"] = "calculation." + "b" * 64
    next_version["analysis_result"]["oszicar_summary"]["source_sha256"] = "b" * 64
    refreshed = _project(tmp_path, next_version)
    for f in _curves(refreshed, "OSZICAR"):
        assert bool(f["series"]) is (f["calculation_id"] == data["calculation_id"])
    assert sum(bool(f["series"]) for f in _curves(refreshed, "OSZICAR")) == 4


def test_presence_flag_without_identity_does_not_establish_bound_energy(tmp_path: Path) -> None:
    data = _source()
    data["output_identity"] = {}
    data["analysis_result"] = {"files": {"OUTCAR": True}, "energy_ev": -1}
    view = _project(tmp_path, data)
    assert view["result_state"] == "needs_review"
    assert not any(f["series"] for f in view["figures"])
    energy, = [r for r in view["raw_results"] if r["type"] == "energy_ev"]
    assert energy["value"] is None


def test_report_never_attributes_project_level_curve_to_unrelated_file(tmp_path: Path) -> None:
    data = _project(tmp_path, _source(), task="subtask-" + "X" * 100)
    ionic = next(f for f in data["figures"] if "离子步电子自由能" in f["title"])
    assert WorkbenchFigure.model_validate(ionic).series
    ionic["output_identity"]["OSZICAR"]["sha256"] = "9" * 64
    assert not WorkbenchFigure.model_validate(ionic).series


def test_vasp_energy_fallback_is_bound_to_oszicar_not_outcar(tmp_path: Path) -> None:
    data = _source()
    analysis = data["analysis_result"]
    out = analysis["outcar_summary"]
    log = analysis["oszicar_summary"]
    out.update(total_energy_ev=None, energy_sigma0_ev=-94.)
    log.update(last_free_energy=-95., ionic_steps=[{"step": 1, "free_energy": -95., "e0": -94.}])

    def energy():
        view = _project(tmp_path, data)
        return next(f for f in view["figures"] if f["title"].endswith("计算能量"))

    figure = energy()
    assert figure["data_note"].startswith("VASP OSZICAR F")
    assert figure["source_ref"]["ref_id"] == "sha256:" + "a" * 64
    assert WorkbenchFigure.model_validate(figure).series[0].points[0].y == -95.
    for s in ("OSZICAR", "OUTCAR"):
        cached = deepcopy(figure)
        cached["output_identity"][s]["sha256"] = "b" * 64
        assert bool(WorkbenchFigure.model_validate(cached).series) == (s == "OUTCAR")
    assert not WorkbenchFigure.model_validate(dict(figure, output_identity={})).series
    log["source_sha256"] = "b" * 64
    assert not energy()["series"]
    out["total_energy_ev"] = -95.
    original = energy()
    assert original["data_note"].startswith("VASP OUTCAR TOTEN")
    assert original["source_ref"]["ref_id"] == "sha256:" + "c" * 64
    # Even a matching OSZICAR hash must not rebind a prior OUTCAR observation.
    original["source_ref"] = figure["source_ref"]
    assert not WorkbenchFigure.model_validate(original).series
    del out["total_energy_ev"], log["source_sha256"]
    unknown = energy()
    assert "来源未核实" in unknown["data_note"] and not unknown.get("source_ref")


@pytest.mark.parametrize("outcar", ["absent", "sigma_only", "toten"])
@pytest.mark.parametrize("changed", [None, "OUTCAR", "OSZICAR"])
def test_vasp_free_energy_row_and_figure_check_the_same_source(
    tmp_path: Path, outcar: str, changed: str | None,
) -> None:
    data = _source()
    analysis = data["analysis_result"]
    analysis["oszicar_summary"].update(last_free_energy=-95.)
    if outcar == "absent":
        del data["output_identity"]["OUTCAR"], analysis["outcar_summary"]
        analysis["files"]["OUTCAR"] = False
    else:
        analysis["outcar_summary"]["total_energy_ev"] = -95. if outcar == "toten" else None
    if changed and changed in data["output_identity"]:
        data["output_identity"][changed]["sha256"] = "b" * 64
    view = _project(tmp_path, data)
    row = next(r for r in view["raw_results"] if r["type"] == "energy_ev")
    figure = next(f for f in view["figures"] if f["title"].endswith("计算能量"))
    source = "OUTCAR" if outcar == "toten" else "OSZICAR"
    assert source in figure["data_note"]
    if changed == source:
        assert not figure["series"] and row["status"] == "pending" and row["value"] is None
    else:
        assert figure["series"][0]["points"][0]["y"] == -95.
        assert row["status"] == "preliminary" and row["value"] == "-95 eV"
