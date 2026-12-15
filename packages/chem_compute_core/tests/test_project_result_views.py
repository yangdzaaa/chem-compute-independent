"""Compact, task-bound result retrieval and multi-file analysis."""

from pathlib import Path
from shutil import copyfile

import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module


@pytest.fixture
def project(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    server = load_chem_mcp_server()
    for directory in ("a", "b"):
        output = project / directory
        output.mkdir()
        copyfile(
            Path(__file__).resolve().parents[2]
            / "chem_compute_vasp/tests/fixtures/outcar_minimal_converged.txt",
            output / "OUTCAR",
        )
    return server, dict(project_root=str(project), engine="vasp", backend="local")


def test_parallel_project_analysis_preserves_scope_order_and_failure(project, monkeypatch):
    import contextvars
    import threading

    server, args = project
    module = load_mcp_module("mcp_project_results")
    original = module._analyze_one
    barrier = threading.Barrier(2, timeout=5)
    context = contextvars.ContextVar("test_project")
    context.set("parent")

    def check(child):
        assert context.get() == "parent"
        context.set(child["task_id"])
        if child["task_id"] != "missing":
            barrier.wait()
        return original(child)

    monkeypatch.setattr(module, "_analyze_one", check)
    result = server.chem_compute_project_analyze(dict(
        args, local_outputs={"first": "a", "next": "b", "missing": "missing"},
        execute=True, max_workers=2, task_family="relax",
    ))
    assert result["max_workers"] == 2
    assert result["recorded_count"] == 2
    assert result["retry_task_ids"] == ["missing"]
    assert [r["task_id"] for r in result["results"]] == ["first", "next", "missing"]
    assert context.get() == "parent"


def test_local_batch_retains_good_results_and_reuses_their_parses(project):
    server, args = project
    analyze = server.chem_compute_project_analyze
    paths = {"first": "a", "missing": "not-found", "second": "b"}
    query = dict(args, local_outputs=paths, task_family="relax")
    assert analyze(query)["status"] == "planned"
    result = analyze(dict(query, execute=True))
    assert result["status"] == "partial", result
    assert [r["task_id"] for r in result["results"]] == list(paths)
    assert result["retry_task_ids"] == ["missing"]
    assert result["recorded_count"] == 2
    assert [r["analysis_recorded"] for r in result["results"]] == [True, False, True]
    for row in result["results"][::2]:
        assert row["metrics"]["energy_ev"] is not None
        assert row["task_record_ref"].startswith("chem-task://")
        assert "analysis_result" not in row
    repeat = analyze(dict(query, execute=True, local_outputs={"first": "a"}))
    assert repeat["results"][0]["parse_reused"]
    assert not repeat["can_promote_to_success"]


def test_result_selection_uses_one_filtered_read(project, monkeypatch):
    from chem_compute_ops import sqlite_durable_state_store as storage

    server, args = project
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    query = dict(args, local_outputs={"a": "a", "b": "b"}, task_family="relax", execute=True)
    assert server.chem_compute_project_analyze(query)["status"] == "ok"
    pages = []
    original = storage.SqliteDurableStateStore.read_scope_recent_page

    def counted(self, *args, **kwargs):
        pages.append(kwargs.get("entity_ids"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(storage.SqliteDurableStateStore, "read_scope_recent_page", counted)
    tasks = server.build_tools("compute")["chem_compute_project_tasks"].handler
    result = tasks(dict(project_root=args["project_root"], view="results", task_ids=["b", "x", "a"]))
    assert result["missing_task_ids"] == ["x"]
    assert [r["task_id"] for r in result["tasks"]] == ["b", "a"]
    assert len(pages) == 1 and len(pages[0]) == 3


def test_result_view_does_not_reread_or_accept_unverified_data(project):
    server, args = project
    receipt = server.chem_compute_project_analyze(
        dict(
            args,
            task_id="one",
            vasp_output_dir=str(Path(args["project_root"]) / "a"),
            task_family="relax",
            execute=True,
        )
    )
    assert receipt["status"] == "ok", receipt
    assert receipt["task_card"]["next_action"] == "review"
    assert receipt["task_card"]["stage"] == "analyzed"
    (Path(args["project_root"]) / "a" / "OUTCAR").unlink()
    tasks = server.build_tools("compute")["chem_compute_project_tasks"].handler
    query = dict(project_root=args["project_root"], view="results")
    page = tasks(dict(query, task_ids=["not-recorded", "one"]))
    assert page["status"] == "partial"
    assert page["missing_task_ids"] == ["not-recorded"]
    row = page["tasks"][0]
    assert row["metrics"]["energy_ev"] == receipt["analysis_result"]["energy_ev"]
    assert row["assessment_status"] == "not_evaluated"
    assert row["analysis_status"] == "recorded" and row["analysis_id"] == receipt["analysis_id"]
    assert tasks(query)["tasks"][0] == row
    assert tasks(dict(query, task_id="one"))["task"] == row
    assert tasks(dict(query, view="annotate", task_ids=["one"]))["status"] == "blocked"
    store = load_mcp_module("project_tasks")
    record = store.latest_task(dict(args, task_id="one"))
    record["output_identity"] = {}
    from chem_compute_ops.project_task_store import recorded_result_card

    assert "metrics" not in recorded_result_card(record)


def test_explicit_summary_keeps_metrics_and_links_to_persisted_details(project):
    server, args = project
    output = str(Path(args["project_root"]) / "a")
    receipt = server.chem_compute_project_analyze(dict(
        args, task_id="brief", vasp_output_dir=output, task_family="relax",
        execute=True, receipt_detail="summary",
    ))
    assert receipt["analysis_detail"] == "summary"
    assert "visualization_structures" not in receipt and "task_card" not in receipt
    assert "qualification_ceiling" in receipt["analysis_result"]
    assert "outcar_summary" not in receipt["analysis_result"]
    tasks = server.build_tools("compute")["chem_compute_project_tasks"].handler
    record = tasks(receipt["details_call"]["arguments"])["task"]
    raw = record["operation_results"]["analyze"]["analysis_result"]
    assert raw["outcar_summary"]
    assert raw["energy_ev"] == receipt["analysis_result"]["energy_ev"]


def test_force_ratio_requires_an_active_force_and_a_negative_ionic_threshold():
    from chem_compute_ops.project_task_store import analysis_metrics

    data = {
        "diagnostic_summary": {"active_max_force_ev_per_ang": 0.015},
        "max_force_ev_per_ang": 0.12,
        "convergence": {"mode": "ionic_and_electronic", "thresholds": {"EDIFFG": -0.02}},
    }

    def summary():
        return analysis_metrics({"analysis_result": data})["diagnostic_summary"]

    assert summary()["active_force_to_target_ratio"] == pytest.approx(0.75)
    data["convergence"]["thresholds"]["EDIFFG"] = 0.02
    assert "active_force_to_target_ratio" not in summary()
    data["convergence"]["thresholds"]["EDIFFG"] = -0.02
    data["diagnostic_summary"].clear()
    assert "active_force_to_target_ratio" not in summary()


def test_sampling_view_preserves_uncertainty_and_limits_series():
    from chem_compute_ops.project_task_store import analysis_metrics

    series = [
        dict(
            label="temperature",
            mean=0,
            effective_sample_count=3,
            correlated_sem=0.2,
            blocks=[1] * 30,
        )
    ] * 13
    metrics = analysis_metrics(
        {
            "analysis_result": {
                "sampling_diagnostics": dict(status="partial", value_axis_label="K", series=series)
            }
        }
    )
    sampling = metrics["sampling_diagnostics"]
    assert sampling["value_axis_label"] == "K" and sampling["series_count"] == 13
    assert len(sampling["series"]) == 12
    assert sampling["series"][0] == dict(
        label="temperature", mean=0, effective_sample_count=3, correlated_sem=0.2
    )


def test_gaussian_batch_qualification_and_parsing_are_separate(project):
    server, args = project
    root = Path(args["project_root"])
    (root / "sample.log").write_text(
        " SCF Done: E(RHF) = -12.34 A.U. after 5 cycles\n"
        " Optimization completed.\n Stationary point found.\n"
        + " Frequencies -- 123.0 456.0 789.0\n" * 6
        + " Normal termination of Gaussian 16\n"
    )
    request = dict(
        args,
        engine="gaussian",
        execute=True,
        local_outputs={"molecule": "sample.log"},
        analyze_arguments={"use_cclib": False, "checks": ["minimum", "thermochemistry"]},
    )
    result = server.chem_compute_project_analyze(request)
    assert result["status"] == "ok", result
    row = result["results"][0]
    assert row["metrics"]["checks"] == {"minimum": "PASS", "thermochemistry": "BLOCK"}
    assert row["metrics"]["frequency_count"] == 18
    assert "gaussian_check_blocked" in row["scientific_warnings"]
    tasks = server.build_tools("compute")["chem_compute_project_tasks"].handler
    saved = tasks(dict(project_root=str(root), view="results", task_id="molecule"))["task"]
    assert saved["metrics"] == row["metrics"] and saved["assessment_status"] == "not_evaluated"


def test_batch_conflicts_block_before_any_analysis(project):
    server, args = project
    for extra in (
        {"task_id": "mixed"},
        {"backend": "remote"},
        {"remote_workdir": "/elsewhere"},
        {"vasp_output_dir": "a"},
        {"local_outputs": {"first": "a", "bad": "../outside"}},
    ):
        r = server.chem_compute_project_analyze(
            {**args, "execute": True, "local_outputs": {"first": "a"}, **extra}
        )
        assert r["status"] == "blocked" and not r.get("execution_performed")
    assert load_mcp_module("project_tasks").latest_task(dict(args, task_id="first")) is None
