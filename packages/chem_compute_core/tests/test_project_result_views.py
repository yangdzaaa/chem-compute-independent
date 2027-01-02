"""Compact, task-bound result retrieval and multi-file analysis."""

from pathlib import Path
from shutil import copyfile

import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server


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


def test_trajectory_rules_do_not_leak_between_batch_items(project):
    server, args = project
    args.update(local_outputs={"first": "a", "next": "b"}, execute=True, task_family="relax", max_workers=2)
    rule = {"bonds": [{"i_1based": 1, "j_1based": 999, "min_ang": 0, "max_ang": 3}]}
    for checks in ({"elsewhere": rule}, {"first": {"workdir": "b"}}):
        assert server.chem_compute_project_analyze(dict(args, trajectory_checks=checks))["status"] == "blocked"
    result = server.chem_compute_project_analyze(dict(args, trajectory_checks={"first": rule}))
    first, second = result["results"]
    assert not first["analysis_recorded"] and "bond_atom_index_invalid" in str(first)
    assert second["analysis_recorded"] and result["recorded_count"] == 1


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
    assert result["recorded_count"] == 2, [(r["task_id"], r["status"], r.get("blockers")) for r in result["results"]]
    assert result["retry_task_ids"] == ["missing"]
    assert [r["task_id"] for r in result["results"]] == ["first", "next", "missing"]
    assert context.get() == "parent"


@pytest.mark.parametrize("readback", [False, True])
def test_analysis_batch_reports_unverified_persistence_even_after_write(project, monkeypatch, readback):
    from chem_compute_ops import project_task_store

    server, args = project
    original = project_task_store.save_task_event
    written = set()

    def save(values, **kwargs):
        if values["task_id"] == "first" and not readback:
            raise OSError("cannot save task")
        ref = original(values, **kwargs)
        written.add(values["task_id"])
        return ref

    read = project_task_store.read_task_record

    def checked_read(ref, values, *args, **kwargs):
        if readback and values.get("task_id") == "first" and "first" in written:
            raise ValueError("cannot verify task")
        return read(ref, values, *args, **kwargs)

    monkeypatch.setattr(project_task_store, "save_task_event", save)
    monkeypatch.setattr(project_task_store, "read_task_record", checked_read)
    result = server.chem_compute_project_analyze(dict(
        args, local_outputs={"first": "a", "next": "b"}, execute=True, task_family="relax",
    ))
    first, second = result["results"]
    assert first["status"] == "partial" and not first["analysis_recorded"], first
    assert first["persistence_status"] == "failed" and first["retry_permitted"] is False
    assert "analysis_record_unverified" in first["blockers"]
    assert "metrics" not in first and second["analysis_recorded"]
    assert result["status"] == "partial" and result["recorded_count"] == 1
    assert result["review_task_ids"] == ["first"] and result["retry_task_ids"] == []
    assert ("first" in written) == readback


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


def test_batch_review_uses_bound_labels_and_explicit_pagination(project):
    server, args = project
    tasks = server.build_tools("compute")["chem_compute_project_tasks"].handler
    outputs = {"a": "a", "b": "b"}
    query = dict(args, local_outputs=outputs, task_family="relax", execute=True)
    assert server.chem_compute_project_analyze(query)["recorded_count"] == 2
    common = dict(project_root=args["project_root"])
    for task_id, phase in (("a", "alpha"), ("b", "beta")):
        saved = tasks(dict(common, view="annotate", task_id=task_id, note="phase comparison",
                           labels={"phase": phase, "model": "test"}))
        assert saved["status"] == "recorded", saved
    criteria = {"labels": {"phase": ["alpha", "gamma"], "model": ["test"]}}
    select = dict(common, view="results", task_ids=["b", "missing", "a"], review_filter=criteria)
    page = tasks(select)
    assert page["status"] == "partial" and page["missing_task_ids"] == ["missing"]
    assert page["selection"]["task_ids"] == ["a"] and page["selection"]["examined"] == 2
    assert page["tasks"][0]["review"]["analysis_id"] == page["tasks"][0]["analysis_id"]
    assert tasks(dict(select, if_task_version=page["task_version"]))["not_modified"]
    criteria["labels"]["phase"] = ["beta"]
    assert tasks(dict(select, if_task_version=page["task_version"]))["selection"]["task_ids"] == ["b"]
    assert tasks(dict(common, view="full", review_filter=criteria))["status"] == "blocked"
    assert tasks(dict(common, view="results", task_id="b", review_filter=criteria))["status"] == "blocked"
    page = tasks(dict(common, view="results", review_filter={"findings": ["absent"]}, limit=1))
    assert page["selection"]["matched"] == 0 and page["has_more"] and page["total"] == 2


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


@pytest.mark.parametrize("view", ["summary", "full", "results"])
def test_task_cards_selected_fields_and_conditional_read(project, view):
    server, args = project
    analysis = dict(args, local_outputs={"a": "a", "b": "b"}, task_family="relax", execute=True)
    assert server.chem_compute_project_analyze(analysis)["status"] == "ok"
    tasks = server.build_tools("compute")["chem_compute_project_tasks"].handler
    query = dict(project_root=args["project_root"], task_ids=["b", "missing", "a"], view=view)
    page = tasks(query)
    assert page["status"] == "partial" and page["missing_task_ids"] == ["missing"]
    assert [row["task_id"] for row in page["tasks"]] == ["b", "a"]
    if view == "summary":
        assert "input_identity" not in page["tasks"][0]
        assert page["tasks"][0]["next_action"] == "review"
    fields = {"full": "context.engine", "results": "analysis_status", "summary": "stage"}
    selection = dict(query, fields=[fields[view], "absent.field"])
    selected = tasks(selection)
    item = selected["tasks"][0]
    assert item["missing_fields"] == ["absent.field"]
    assert item["task_id"] == "b"
    assert "operation_results" not in item
    if view == "full":
        assert item["context"] == {"engine": "vasp"}
    else:
        assert item[fields[view]] == page["tasks"][0][fields[view]]
    repeated = tasks(dict(selection, if_task_version=selected["task_version"]))
    assert repeated["not_modified"] and repeated["tasks"] == []
    assert repeated["missing_task_ids"] == ["missing"]
    changed = tasks(dict(query, if_task_version=selected["task_version"]))
    assert changed["tasks"] == page["tasks"]


def test_task_selection_is_read_only_and_keeps_receipt_identity(project):
    server, args = project
    tasks = server.build_tools("compute")["chem_compute_project_tasks"].handler
    query = dict(project_root=args["project_root"], task_id="a")
    assert server.chem_compute_project_analyze(dict(
        args, task_id="a", vasp_output_dir=str(Path(args["project_root"]) / "a"),
        task_family="relax", execute=True,
    ))["status"] == "ok"
    first = tasks(dict(query, view="full", fields=["context.engine"]))
    assert "related_records" not in first
    assert first["task"]["context"] == {"engine": "vasp"}
    assert first["task_record_ref"].startswith("chem-task://")
    assert tasks(dict(query, view="annotate", note="no", fields=["task_id"]))["status"] == "blocked"
    assert tasks(dict(query, task_ids=["a"]))["status"] == "blocked"
    assert tasks(dict(query, if_task_version=first["task_version"]))["task"]
    again = dict(query, view="full", fields=["context.engine"], if_task_version=first["task_version"])
    assert tasks(again)["not_modified"]
    assert tasks(dict(query, view="annotate", note="new event"))["status"] == "recorded"
    assert tasks(again)["task"]["task_id"] == "a"


def test_task_columns_skill_stdio(project, monkeypatch):
    server, args = project
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    analysis = dict(args, local_outputs={"a": "a", "b": "b"}, task_family="relax", execute=True)
    assert server.chem_compute_project_analyze(analysis)["status"] == "ok"
    name = "chem_compute_project_tasks"
    query = skill_example("chem-real-compute-orchestration", name, case="task_columns")
    query["project_root"] = args["project_root"]
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        servers = call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)
        assert servers["status"] == "ok"
        catalog = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "chem-compute", "tool": name, "detail": "input",
        }, 3)
        assert "if_task_version" in catalog["tools"][0]["inputSchema"]["properties"]
        result = call_mcp_tool(process, name, query, 4)
        assert result["missing_task_ids"] == ["missing"]
        assert [row["task_id"] for row in result["tasks"]] == ["b", "a"]
        assert result["tasks"][0]["context"] == {"engine": "vasp"}
        assert "operation_results" not in result["tasks"][0]
        query["if_task_version"] = result["task_version"]
        assert call_mcp_tool(process, name, query, 5)["not_modified"]
    finally:
        process.terminate()
        process.wait(timeout=10)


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
    assert row["review"]["observations"]["energy_ev"] == row["metrics"]["energy_ev"]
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
    assert "observations" not in recorded_result_card(record)["review"]


@pytest.mark.parametrize("status", ["partial", "unavailable", "estimated"])
def test_review_exposes_unavailable_sampling_and_only_valid_candidates(status):
    from chem_compute_ops.project_task_store import _task_review

    def review(key, data):
        return _task_review({"analysis_id": "test"}, {"analysis_result": {key: data}})

    for key in ("sampling_diagnostics", "msd_fit_diagnostics"):
        data = {"status": status}
        if status == "estimated":
            data["candidate_diffusion_cm2_s"] = 0.0
        else:
            data["reason"] = "too_few_fit_points"
        checked = review(key, data)
        obs = checked["observations"]
        assert ("sampling_review" in checked["findings"]) == (status != "estimated")
        prefix = "sampling" if key == "sampling_diagnostics" else "msd_fit"
        assert obs[prefix + "_status"] == status
        if status != "estimated":
            assert obs[prefix + "_reason"] == "too_few_fit_points"
        elif key == "msd_fit_diagnostics":
            assert obs["candidate_diffusion_cm2_s"] == 0.0


@pytest.mark.parametrize(("status", "value"), [
    ("partial", 1.2), ("review", 1.2), ("estimated", True), ("estimated", -1.0),
    ("estimated", float("inf")), ("estimated", "1e-5"), ("unavailable", 1.0), ("", 1.5),
])
def test_review_and_summary_never_promote_bad_diffusion(status, value):
    from chem_compute_ops.project_task_store import _task_review, analysis_metrics

    fit = {"status": status, "candidate_diffusion_cm2_s": value}
    data = {"analysis_result": {"msd_fit_diagnostics": fit}}
    summary = analysis_metrics(data)["msd_fit_diagnostics"]
    review = _task_review({"analysis_id": "test"}, data)
    assert "candidate_diffusion_cm2_s" not in summary
    assert "candidate_diffusion_cm2_s" not in review["observations"]
    assert "sampling_review" in review["findings"]


def test_review_separates_recorded_energy_force_and_numeric_convergence():
    from chem_compute_ops.project_task_store import _task_review

    data = {"diagnostic_summary": {"active_max_force_ev_per_ang": 0.015},
            "convergence": {"mode": "ionic_and_electronic", "status": "not_converged",
                            "thresholds": {"EDIFFG": -0.02}},
            "max_force_ev_per_ang": 3.0, "energy_ev": -5.3752}
    receipt = {"analysis_result": data, "scientific_warnings": ["vasp_runtime_error", "vasp_output_incomplete"]}
    record = {"analysis_id": "test", "context": {"engine": "vasp"}}
    checked = _task_review(record, receipt)
    assert {"not_converged", "runtime_error", "output_incomplete"} <= set(checked["findings"])
    obs = checked["observations"]
    assert obs["energy_ev"] == -5.3752 and obs["max_force_ev_per_ang"] == 3.0
    assert obs["force_threshold_ev_per_ang"] == 0.02
    assert obs["active_force_to_target_ratio"] == pytest.approx(0.75)
    assert obs["convergence_status"] == "not_converged"
    data["convergence"].update(mode="ionic", status="unknown")
    data["diagnostic_summary"]["endpoint_force_below_negative_ediffg"] = True
    open_run = _task_review(record, receipt)
    assert "convergence_unverified" in open_run["findings"]
    assert open_run["observations"]["active_force_to_target_ratio"] == pytest.approx(0.75)
    data["outcar_summary"] = {"ionic_settings": {"IBRION": 0}}
    assert "force_threshold_ev_per_ang" not in _task_review(record, receipt)["observations"]
    data.pop("outcar_summary")
    data["convergence"]["thresholds"]["EDIFFG"] = 0.02
    assert "active_force_to_target_ratio" not in _task_review(record, receipt)["observations"]
    data["convergence"]["thresholds"]["EDIFFG"] = -0.02
    data["scalar_scope"] = "finite_difference_series"
    displaced = _task_review(record, receipt)["observations"]
    assert not {"energy_ev", "max_force_ev_per_ang", "active_max_force_ev_per_ang",
                "active_force_to_target_ratio"} & displaced.keys()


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
    query = dict(project_root=str(root), view="results", review_filter={"findings": ["check_blocked"]})
    selection = tasks(query)
    assert selection["selection"]["task_ids"] == ["molecule"]
    review = selection["tasks"][0]["review"]
    assert review["blocked_checks"] == ["thermochemistry"]
    assert review["observations"]["last_scf_energy_hartree"] == -12.34
    assert "imaginary_modes" not in review["findings"]


def test_compact_orca_receipts_keep_printed_energy_definition_and_mode_counts():
    from chem_compute_ops.project_task_store import analysis_metrics

    data = {
        "last_scf_energy_hartree": -75.2, "energy_scope": "qmmm",
        "energy_selection": {"label": "FINAL SINGLE POINT ENERGY", "kind": "final_electronic",
                             "unit": "hartree"},
        "frequency_count": 3, "imaginary_frequency_count": 0,
    }
    receipt = {"engine": "orca", "analysis_result": data}
    compact = load_mcp_module("mcp_results")._project_collect_parse_receipt(receipt)
    assert compact["analysis_result"] == data
    assert analysis_metrics(receipt) == data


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


def test_project_handoff_by_scheduler_numbers(project, monkeypatch):
    from chem_compute_ops import project_task_store, sqlite_durable_state_store

    server, args = project
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    for task, job, target in (("a", "51", "north"), ("b", "51", "south"),
                              ("c", "51_3", "north"), ("other", "510", "north")):
        key = dict(args, backend="remote", task_id=task, target=target,
                   remote_root="/scratch/test", remote_workdir=f"/scratch/test/{task}")
        project_task_store.save_task_event(key, action="submit_intent", result={
            "status": "submitted", "job_id": job, "input_identity": {"POSCAR": {"sha256": "a" * 64}},
        })
        if task == "c":
            project_task_store.save_task_event(key, action="analyze", result={
                "status": "ok", "task_id": task, "analysis_result": {"energy_ev": -4.25},
                "parser_contract": "fixture", "output_origin": "collected",
                "output_identity": {"OUTCAR": {"sha256": "b" * 64, "bytes": 256}},
            })
    name = "chem_compute_project_tasks"
    query = dict(project_root=args["project_root"], job_ids=["51_3", "99", "51"], view="results")
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        result = call_mcp_tool(process, name, query, 2)
        assert result.get("missing_job_ids") == ["99"], result
        assert result["ambiguous_job_ids"] == ["51"]
        assert result["status"] == "partial" and result["live_state_verified"] is False
        assert [row["task_id"] for row in result["tasks"]] == ["c"]
        assert result["tasks"][0]["metrics"]["energy_ev"] == -4.25
        assert not result["tasks"][0]["source_rechecked"]
        assert {item["target"] for item in result["job_matches"]["51"]} == {"north", "south"}
        scoped = dict(query, target="north", view="full", fields=["context.remote_workdir", "input_identity"])
        rows = call_mcp_tool(process, name, scoped, 3)["tasks"]
        assert [row["task_id"] for row in rows] == ["c", "a"]
        assert rows[1]["context"]["remote_workdir"] == "/scratch/test/a"
        assert rows[1]["input_identity"]["POSCAR"]["sha256"] == "a" * 64
        # Switching from ambiguous job numbers to task IDs or a site page
        # must not bring the other site's allocation back into the ledger.
        site = dict(project_root=args["project_root"], target="north", view="full", fields=["context.target"])
        first = call_mcp_tool(process, name, dict(site, limit=2), 4)
        assert first["total"] == 3 and first["has_more"]
        resume = dict(site, cursor=first["next_cursor"])
        last = call_mcp_tool(process, name, resume, 5)
        assert {r["task_id"] for r in first["tasks"] + last["tasks"]} == {"a", "c", "other"}
        drift = call_mcp_tool(process, name, dict(resume, target="south"), 6)
        assert drift["blockers"] == ["task_cursor_invalid_or_scope_mismatch"]
        batch = call_mcp_tool(process, name, dict(site, task_ids=["a", "b"]), 7)
        assert batch["missing_task_ids"] == ["b"] and [r["task_id"] for r in batch["tasks"]] == ["a"]
        single = call_mcp_tool(process, name, dict(site, task_id="b"), 8)
        assert single["blockers"] == ["task_record_target_mismatch"]
        assert not call_mcp_tool(process, name, dict(site, target="unused"), 9)["tasks"]
        query_text = "这批排队到底该不该催\uff0c哪些重复了\uff1f"
        found = call_mcp_tool(process, "chem_compute_list_tools", dict(query=query_text, detail="index"), 10)
        assert name in {tool["name"] for tool in found["tools"]}

        def discover(text, number, **scope):
            return call_mcp_tool(process, "chem_compute_list_tools", dict(query=text, detail="index", **scope), number)

        question = "51_3、51、999 哪些收回了\uff0c还缺什么\uff1f"
        handoff = discover(question, 11, execution_mode="controlled")["next_call"]
        assert handoff["tool"] == name
        assert handoff["arguments"]["job_ids"] == ["51_3", "51", "999"]
        resumed = call_mcp_tool(process, name, handoff["arguments"], 12)
        assert resumed["ambiguous_job_ids"] == ["51"] and resumed["missing_job_ids"] == ["999"]
        assert resumed["tasks"][0]["metrics"]["energy_ev"] == -4.25
        second = discover("作业号 00051 51_3 72+0\uff0c帮我取回结果", 13, server="compute")
        assert second["next_call"]["arguments"]["job_ids"] == ["00051", "51_3", "72+0"]
        for number, text in enumerate((
            "温度 300、400、500 K 哪些收回了\uff0c还缺什么\uff1f",
            "原子编号 51、99 哪些收回了\uff0c还缺什么\uff1f",
            "订单 51、99 哪些收回了\uff0c还缺什么\uff1f",
            "作业号 51 99 取回结果 unknown_parameter",
            "作业号 51 99 在 300 K 下还缺什么",
            "51、99", "作业号 51、99 取消并重投", "作业号 51、99 300度还缺什么",
        ), 14):
            assert discover(text, number).get("next_call", {}).get("tool") != name
        assert not discover(question, 22, search_servers=["vasp"])["tools"]
        assert not discover(question, 23, stage="submit")["tools"]
        bare = discover("401、405、999 哪些收回了\uff0c还缺什么\uff1f", 24, stage="monitor")
        assert bare["next_call"]["arguments"]["job_ids"] == ["401", "405", "999"]
        no_ids = discover("只有作业号\uff0c失败后怎么继续\uff1f", 25)
        assert no_ids["tools"][0]["name"] == name and "restart_review" in no_ids["tools"][0]["description"]
        assert "next_call" not in no_ids
        restart = discover("作业号\uff1a51、51_3\uff0c失败后怎么继续\uff1f", 26)["next_call"]
        assert restart["tool"] == name and restart["arguments"]["job_ids"] == ["51", "51_3"]
        assert "restart_review" in restart["arguments"]["fields"] and "execute" not in restart["arguments"]
        assert "restart_review" not in handoff["arguments"]["fields"]
        repair = discover("作业编号 00051、51_3\uff0c文件只补齐缺的", 34)["next_call"]
        assert repair["tool"] == name and repair["arguments"]["job_ids"] == ["00051", "51_3"]
        assert repair["arguments"]["fields"] == handoff["arguments"]["fields"]
        assert "execute" not in repair["arguments"]
        for number, text in enumerate((
            "51 文件只补缺的", "订单号 51 文件只补缺的", "作业号 51 步文件只补缺的",
            "模型编号 51 文件只补缺的", "作业号 51 文件只补缺的 unknown_parameter",
        ), 35):
            assert discover(text, number).get("next_call", {}).get("tool") != name
        lookup = call_mcp_tool(process, name, restart["arguments"], 27)
        assert lookup["ambiguous_job_ids"] == ["51"] and not lookup["live_state_verified"]
        for number, text in enumerate((
            "作业号 506、507 步后怎么续算", "温度 300、400 度续算", "模型编号 506、507 作业失败后继续",
            "作业 506、507 号模型续算", "作业号 506、507 续算 unknown_parameter", "506、507 怎么续算",
        ), 28):
            assert discover(text, number).get("next_call", {}).get("tool") != name
    finally:
        process.terminate()
        process.wait(timeout=10)

    # Replay in a fresh assist session with a different project's same-number job.
    other = Path(args["project_root"]).parent / "different"
    other.mkdir()
    project_task_store.save_task_event(
        dict(key, project_root=str(other), task_id="foreign"), action="submit_intent",
        result={"status": "submitted", "job_id": "51_3"},
    )
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(other), "CHEM_COMPUTE_EXECUTION_MODE": "assist",
    })
    try:
        initialize_mcp(process)
        local = call_mcp_tool(process, name, dict(job_ids=["51_3"], view="results"), 2)
        assert [r["task_id"] for r in local["tasks"]] == ["foreign"]
        saved = call_mcp_tool(process, handoff["tool"], handoff["arguments"], 3)
        assert [r["task_id"] for r in saved["tasks"]] == ["c"]
        assert "next_call" not in saved["tasks"][0]
        for number, match in enumerate(saved["job_matches"]["51"], 4):
            choice = match["next_call"]
            assert choice["arguments"]["job_ids"] == ["51"]
            assert choice["arguments"]["execution_mode"] == "controlled"
            assert choice["arguments"]["project_root"] == args["project_root"]
            picked = call_mcp_tool(process, choice["tool"], choice["arguments"], number)
            assert [r["task_id"] for r in picked["tasks"]] == [match["task_id"]]
            assert not picked["live_state_verified"] and "next_call" not in picked["tasks"][0]
    finally:
        process.terminate()
        process.wait(timeout=10)

    pages = []
    store = sqlite_durable_state_store.SqliteDurableStateStore
    original = store.read_scope_recent_page

    def observe(self, *args, **kwargs):
        page = original(self, *args, **kwargs)
        pages.append([row.payload["task_id"] for row in page[0]])
        return page

    monkeypatch.setattr(store, "read_scope_recent_page", observe)
    lookup = server.build_tools("compute")[name].handler
    assert lookup(dict(query, task_ids=["a"]))["status"] == "blocked"
    assert lookup(dict(query, view="annotate", note="no"))["status"] == "blocked"
    assert lookup(scoped)["missing_job_ids"] == ["99"]
    assert len(pages) == 1 and sorted(pages[0]) == ["a", "c"]


def test_reopen_duplicate_files_keeps_task_and_analysis_identity(project):
    server, args = project
    tools = server.build_tools("compute")

    def invoke(action, **options):
        reply = server.invoke_mcp_tool(
            "compute", "chem_compute_project_" + action, tools,
            dict(project_root=args["project_root"], **options), execution_mode="assist",
        )
        assert reply["call_status"] == "ok", reply.get("error")
        return reply["payload"]

    def analyze(task, directory, **options):
        result = invoke("analyze", engine="vasp", backend="local", task_id=task, task_family="relax",
                        vasp_output_dir=directory, execute=True, **options)
        assert result["status"] == "ok"

    analyze("first", "a")
    window = dict(start="2020-01-01T00:00Z", end="2100-01-01T00:00Z")
    baseline = invoke("tasks", view="results", result_window=window)["result_refs"]
    analyze("first", "b")
    analyze("copy", "b")
    tools = server.build_tools("compute")

    def check(task):
        row = invoke("tasks", view="results", task_id=task, seen_result_refs=baseline,
                     fields=["review.findings"])["task"]
        return row["result_comparison"]

    original = check("first")
    assert original["output"] == original["analysis"] == "seen"
    duplicate = check("copy")
    assert duplicate["matching_files_ref"] == baseline[0]
    assert duplicate["output"] == duplicate["analysis"] == "not_in_baseline"
    assert original["output_key"] != duplicate["output_key"]
    analyze("first", "b", analysis_kind="convergence")
    updated = check("first")
    assert updated["output"] == "seen" and updated["analysis"] == "not_in_baseline"
    source = Path(args["project_root"]) / "b" / "OUTCAR"
    source.write_text(source.read_text().replace("-12.34560000", "-11.34560000"))
    assert check("copy") == duplicate  # Only a new import can replace recorded evidence.
    analyze("copy", "b")
    assert "matching_files_ref" not in check("copy")


def test_export_selected_window_results_preserves_prior_versions(project):
    import hashlib
    import json

    server, args = project
    tools = server.build_tools("compute")
    root = Path(args["project_root"])

    def invoke(action, **kwargs):
        reply = server.invoke_mcp_tool(
            "compute", "chem_compute_project_" + action, tools,
            dict(project_root=str(root), **kwargs), execution_mode="assist",
        )
        assert reply["call_status"] == "ok", reply.get("error")
        return reply["payload"]

    def analyze():
        receipt = invoke("analyze", engine="vasp", backend="local", local_outputs={"same": "a"},
                         task_family="relax", execute=True)
        assert receipt["status"] == "ok"
        return receipt["results"][0]["metrics"]["energy_ev"]

    outcar = root / "a/OUTCAR"
    first = analyze()
    original = outcar.read_text()
    outcar.write_text(original.replace("-12.34560000", "-11.34560000"))
    second = analyze()
    assert first != second
    query = dict(view="results", result_window={"start": "2020-01-01T00:00Z", "end": "2100-01-01T00:00Z"}, limit=1)
    newest = invoke("tasks", **query)
    assert newest["has_more"]
    older = invoke("tasks", **query, cursor=newest["next_cursor"])
    # The user wants the earlier result first, not whatever now belongs to this task ID.
    chosen = older["result_refs"] + newest["result_refs"]
    outcar.write_text(original.replace("-12.34560000", "-10.34560000"))
    latest = analyze()
    assert latest not in {first, second}
    # Two other local calculations have exactly the same output basename.
    # A recipient cannot dereference project-local task references to tell the files apart.
    logs = {}
    for phase, energy in (("gas", -12.34), ("water", -12.39)):
        (root / phase).mkdir()
        path = root / phase / "sample.log"
        path.write_text(f" SCF Done: E(RHF) = {energy} A.U. after 5 cycles\n Normal termination of Gaussian 16\n")
        logs[phase] = str(path.relative_to(root))
    assert invoke("analyze", engine="gaussian", backend="local", execute=True,
                  local_outputs=logs, analyze_arguments={"use_cclib": False})["recorded_count"] == 2
    gaussian = invoke("tasks", view="results", engine="gaussian")["tasks"]
    chosen.extend(row["task_record_ref"] for row in gaussian)
    expected = [hashlib.sha256(text.encode()).hexdigest()
                for text in (original, original.replace("-12.34560000", "-11.34560000"))]
    expected.extend(hashlib.sha256((root / logs[r["task_id"]]).read_bytes()).hexdigest() for r in gaussian)
    (root / "gas").rename(root / "moved")
    current = invoke("tasks", task_id="same", view="results")["task"]
    selected = invoke("tasks", view="results", result_refs=chosen)
    assert [row["metrics"]["energy_ev"] for row in selected["tasks"][:2]] == [first, second]
    assert [row["task_record_ref"] for row in selected["tasks"]] == chosen
    destination = root / "chosen.json"
    request = dict(view="export", result_refs=chosen, export_path=str(destination))
    preview = invoke("tasks", **request)
    assert preview["status"] == "planned" and not destination.exists()
    assert invoke("tasks", **request, execute=True, task_id="same")["status"] == "blocked"
    linked = root / "linked"
    linked.symlink_to(root.parent, target_is_directory=True)
    for parent in (root.parent, linked):
        unsafe = dict(request, export_path=str(parent / "outside.json"))
        assert invoke("tasks", **unsafe, execute=True)["status"] == "blocked"
    assert not (root.parent / "outside.json").exists()
    for bad in (chosen[0].rsplit("/", 1)[0], chosen[0].rsplit("/", 1)[0] + "/" + "0" * 32,
                chosen[0].replace(chosen[0].split("/")[2], "0" * 64)):
        assert invoke("tasks", **dict(request, result_refs=[chosen[1], bad]), execute=True)["status"] == "blocked"
    assert not destination.exists()
    result = invoke("tasks", **request, execute=True)
    assert result["status"] == "exported", result.get("blockers")
    body = destination.read_bytes()
    assert preview["sha256"] == result["sha256"] == hashlib.sha256(body).hexdigest()
    rows = json.loads(body)["tasks"]
    assert [row["recorded_at_ns"] for row in rows[:2]] == [p["tasks"][0]["recorded_at_ns"] for p in (older, newest)]
    assert [row["metrics"]["energy_ev"] for row in rows[:2]] == [first, second]
    assert [row["engine"] for row in rows] == ["vasp", "vasp", "gaussian", "gaussian"]
    assert [row["task_record_ref"] for row in rows] == chosen
    assert [row["analysis_id"] for row in rows] == [row["analysis_id"] for row in selected["tasks"]]
    assert all(row["assessment_status"] == "not_evaluated" and not row["source_rechecked"] for row in rows)
    assert [next(iter(row["output_identity"].values()))["sha256"] for row in rows] == expected
    identities = invoke("tasks", view="results", result_refs=chosen, fields=["output_identity"])
    assert [row["output_identity"] for row in rows] == [row["output_identity"] for row in identities["tasks"]]
    assert str(root).encode() not in body
    assert all(row["historical"] and "next_call" not in row and not row["can_promote_to_success"] for row in rows)
    assert invoke("tasks", **request, execute=True)["status"] == "blocked"
    assert destination.read_bytes() == body
    assert invoke("tasks", task_id="same", view="results")["task"] == current


def test_handoff_to_current_project_requires_exact_archive_root(project, monkeypatch):
    from chem_compute_ops.project_task_store import latest_task, save_task_event

    server, args = project
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    tools = server.build_tools("compute")

    def call(tool, **values):
        result = server.invoke_mcp_tool("compute", "chem_compute_" + tool, tools, values)
        assert result["call_status"] == "ok", result.get("error")
        return result["payload"]

    def history(**spec):
        return call("campaign_evidence_matrix", efficiency={"history": spec})["efficiency"]["history"]

    inputs = [{"rel": f"Cu_FCC111/{i:04d}_NO"} for i in range(1, 1080)]
    receipts = [dict(job_id=str(i), target="north", workdir=r["rel"]) for i, r in enumerate(inputs, 1)]
    stale = [dict(JobId=r["job_id"], WorkDir="/run/" + r["workdir"], JobState="PENDING")
             for r in receipts[1:]]
    saved = history(inputs=inputs, receipts=receipts, allocations=stale, remote_root="/run", save_snapshot=True)
    keys = []
    for i, receipt in enumerate(receipts[:4], 1):
        root = "/other" if i == 1 else "/run"
        key = dict(args, backend="remote", task_id=f"case-{i}", target="north",
                   remote_root=root, remote_workdir=root + "/" + receipt["workdir"])
        keys.append(key)
        job = dict(job_id=receipt["job_id"])
        save_task_event(key, action="submit", result=dict(job, status="submitted"))
        if i != 4:
            save_task_event(key, action="status", result=dict(
                job, status="completed", scheduler_identity_verified=True, scheduler_terminal_confirmed=True))
        if i == 3:
            save_task_event(key, action="collect", result=dict(
                job, status="collected", output_origin="collected",
                output_identity={"OUTCAR": {"sha256": "b" * 64, "bytes": 256}}))

    before = [latest_task(key) for key in keys]
    page = history(snapshot_ref=saved["snapshot_ref"], handoff_limit=5, group_limit=0)
    assert page["snapshot_io"]["written_bytes"] == 0
    rows = page["handoff"]
    assert {r["target"] for r in rows} == {"north"}
    current = call("project_tasks", project_root=args["project_root"], view="results", target=rows[0]["target"],
                   job_ids=[r["job_id"] for r in rows], fields=["stage", "next_action"])
    assert not current["live_state_verified"] and current["missing_job_ids"] == ["5"]
    cards = {r["task_id"]: r["next_action"] for r in current["tasks"]}
    actions = {}
    for row in rows:
        matches = current["job_matches"][row["job_id"]]
        if len(matches) == 1 and matches[0]["remote_workdir"] == row["remote_workdir"]:
            actions[row["job_id"]] = cards[matches[0]["task_id"]]
    assert rows[0]["remote_workdir"] == "/run/Cu_FCC111/0001_NO"
    assert actions == {"2": "collect", "3": "analyze", "4": "monitor"}
    assert before == [latest_task(key) for key in keys]


def test_reopen_molecular_labels_keeps_engine_scope_for_single_task_and_revision(project):
    import hashlib

    server, args = project
    root = Path(args["project_root"])
    tools = server.build_tools("compute")

    def invoke(name, **kw):
        reply = server.invoke_mcp_tool("compute", "chem_compute_project_" + name, tools,
                                      dict(project_root=str(root), **kw), execution_mode="assist")
        assert reply["call_status"] == "ok", reply.get("error")
        return reply["payload"]

    outputs = {}
    for phase, energy in (("gas", -12.34), ("water", -12.39)):
        (root / phase).mkdir()
        path = root / phase / "sample.log"
        path.write_text(f" SCF Done: E(RHF) = {energy} A.U. after 5 cycles\n Normal termination of Gaussian 16\n")
        outputs[phase] = str(path.relative_to(root))
    result = invoke("analyze", engine="gaussian", backend="local", execute=True,
                    local_outputs=outputs, analyze_arguments={"use_cclib": False})
    assert result["recorded_count"] == 2
    assert invoke("analyze", engine="vasp", backend="local", execute=True, task_family="relax",
                  local_outputs={"surface": "a"})["recorded_count"] == 1
    for task in ("gas", "water", "surface"):
        assert invoke("tasks", task_id=task, view="annotate", note="conditions",
                      labels={"molecule": "sample", "phase": task})["status"] == "recorded"

    tools = server.build_tools("compute")
    query = dict(view="results", engine="gaussian", limit=1, review_filter={"labels": {"molecule": ["sample"]}})
    first = invoke("tasks", **query)
    second = invoke("tasks", **query, cursor=first["next_cursor"])
    rows = first["tasks"] + second["tasks"]
    assert {r["review"]["labels"]["phase"]: r["review"]["observations"]["last_scf_energy_hartree"]
            for r in rows} == {"gas": -12.34, "water": -12.39}
    ref = rows[0]["task_record_ref"]
    task = rows[0]["task_id"]
    # Advance the current card so the selected revision now goes through history replay.
    assert invoke("tasks", task_id=task, view="annotate", note="reviewed")["status"] == "recorded"
    saved = invoke("tasks", view="full", engine="gaussian", record_ref=ref)["task"]
    assert saved["task_id"] == task and saved["output_identity"]
    assert {item["sha256"] for item in saved["output_identity"].values()} == {
        hashlib.sha256((root / outputs[task]).read_bytes()).hexdigest()
    }
    for selector in (dict(task_id=task), dict(record_ref=ref)):
        wrong = invoke("tasks", view="full", engine="vasp", **selector)
        assert wrong["status"] == "blocked" and "task" not in wrong
        assert wrong["blockers"] == ["task_record_engine_mismatch"]


def test_reopen_partial_qe_archive_keeps_integrity_separate_from_original_exit(project, monkeypatch):
    server, args = project
    retention = {
        "integrity": "evidence_changed", "recorded_state": "failed", "attempt_state": "evidence_changed",
        "required": ["started.json", "receipt.json", "version.log", "version.err", "aimd.in", "stdout.log"],
        "missing": ["version.err", "version.log"], "changed": [], "unverified": [],
        "matched": ["aimd.in", "stdout.log"],
    }
    observation = dict(
        engine="qe", task="optimization", run_id="relax", attempt=1,
        input_sha256="b" * 64, receipt_sha256="a" * 64, failure="nonzero_exit", exit_code=3,
        status="partial", state="evidence_changed", blockers=["aimd_artifact_changed"],
        qe_retention=retention, parsed_trajectory={"last_native_step": 1},
    )

    def call(name, **kw):
        return server.invoke_mcp_tool(
            "compute", "chem_compute_project_" + name, server.build_tools("compute"),
            {"project_root": args["project_root"], **kw},
        )["payload"]

    host = load_mcp_module("project_host")
    monkeypatch.setattr(host, "_monitor_engine", lambda _: observation)
    request = dict(engine="md", task_id="surface", aimd_run_id="relax", execute=True)
    result = call("monitor", **request)
    assert result["monitor"]["failure"]["blockers"] == ["aimd_artifact_changed"]
    assert result["monitor"]["latest_valid_step"] is None
    assert result["monitor_snapshot"]["qe_retention"] == retention
    monkeypatch.setattr(host, "_monitor_engine", lambda _: pytest.fail("saved snapshot must not refresh"))
    saved = call("monitor", task_ids=["surface"])["tasks"][0]
    assert saved["monitor_snapshot"]["qe_retention"] == retention
    for row in (call("tasks")["tasks"][0], call("tasks", view="results", task_id="surface")["task"]):
        assert row["stage"] == "evidence_changed" and row["next_action"] == "review"
        assert row["qe_retention"] == dict(retention, observed_at=saved["observed_at"], source_rechecked=False)
        assert "next_call" not in row and "native_recovery" not in row
    # Older readers had no file-level evidence: never infer matches from a name.
    observation.pop("qe_retention")
    monkeypatch.setattr(host, "_monitor_engine", lambda _: observation)
    call("monitor", **request)
    assert "qe_retention" not in call("tasks", task_id="surface")["task"]


@pytest.mark.parametrize("seconds", [None, 0, 2.294])
def test_project_imports_one_pinned_external_pyscf_observation(project, seconds):
    import hashlib
    import json

    server, base = project
    root = Path(base["project_root"])
    tools = server.build_tools("compute")

    def invoke(name, **kw):
        reply = server.invoke_mcp_tool("compute", "chem_compute_project_" + name, tools,
                                      dict(project_root=str(root), task_id="water", engine="pyscf", **kw),
                                      execution_mode="assist")
        assert reply["call_status"] == "ok", reply.get("error")
        return reply["payload"]

    log = root / "water.log"
    log.write_text("""PySCF version 2.15.1
[INPUT] num. atoms = 3
[INPUT] charge = 0
[INPUT] spin (= nelec alpha-beta = 2S) = 0
[INPUT]  1 O 0 0 0 AA
[INPUT]  2 H 0.9572 0 0 AA
[INPUT]  3 H -0.239 0.927 0 AA
basis = sto-3g
method = RKS
XC functionals = PBE
converged SCF energy = -75.22
""")
    fragment = dict(atom=[["O", [0, 0, 0]], ["H", [0.9572, 0, 0]], ["H", [-0.239, 0.927, 0]]],
                    unit="Angstrom", charge=0, spin=0)
    sha = hashlib.sha256(log.read_bytes()).hexdigest()
    opts = dict(expected_sha256=sha, exit_code=0, pyscf_fragment=fragment)

    def analyze(path="water.log", execute=True, **kwargs):
        return invoke("analyze", log_path=path, analyze_arguments={**opts, **kwargs}, execute=execute)

    assert analyze(execute=False)["status"] == "planned"
    outside = root.parent / "water.log"
    copyfile(log, outside)
    assert "log_path_outside_project" in analyze(str(outside))["blockers"]
    assert "pyscf_output_changed" in analyze(expected_sha256="1" * 64)["blockers"]
    assert "pyscf_pinned_successful_log_required" in analyze(exit_code=1)["blockers"]
    partial = root / "partial.log"
    partial.write_text(log.read_text().split("converged SCF energy")[0])
    assert "missing_or_ambiguous_termination" in analyze(
        partial.name, expected_sha256=hashlib.sha256(partial.read_bytes()).hexdigest()
    )["blockers"]
    for change, code in ((dict(spin=2), "state"), (dict(atom=fragment["atom"][::-1]), "geometry")):
        assert f"pyscf_input_{code}_mismatch" in analyze(pyscf_fragment={**fragment, **change})["blockers"]
    process = root / "receipt.json"
    if seconds is not None:
        raw = log.read_bytes()
        payload = dict(tool_id="python", execution_location="local_process", transport="local_subprocess",
                       status="completed", exit_code=0, stdout=raw.decode(), stdout_bytes_seen=len(raw),
                       stdout_sha256=sha, stdout_truncated=False, duration_seconds=seconds,
                       command_preview="private-process-command", workdir="private-process-directory")
        opts["process_receipt_path"] = process.name
        assert "process_receipt_path_outside_project" in analyze(process_receipt_path=str(outside))["blockers"]
        for mismatch in (dict(stdout=raw.decode().replace("75.22", "75.23")), dict(stdout_sha256="0" * 64),
                         dict(stdout_truncated=True), dict(exit_code=1), dict(duration_seconds=-1)):
            process.write_text(json.dumps({**payload, **mismatch}))
            assert analyze()["status"] == "blocked"
        process.write_text(json.dumps(payload))
    result = analyze()
    assert result["status"] == "ok" and not result["can_promote_to_success"]
    assert "task_record_already_exists" in analyze()["blockers"]
    card = invoke("tasks", view="results")["task"]
    assert card["task_record_ref"] == result["task_record_ref"]
    assert card["output_origin"] == "local_import" and not card["job_ids"]
    assert card["assessment_status"] == "not_evaluated" and card["metrics"]["energy_hartree"] == -75.22
    assert card["metrics"]["reported_process_wall_seconds"] == seconds
    assert "pyscf_reuse" not in card
    if seconds is None:
        plan = dict(fragment, method="rks", xc="pbe", basis="STO-3G", medium="gas", grid="3")
        first = invoke("tasks", view="results", pyscf_reuse=plan, fields=["metrics"])
        review = first["task"]["pyscf_reuse"]
        assert review["status"] == "review_candidate" and not review["can_promote_to_success"]
        assert review["matched"] == ["atom", "charge", "spin", "method", "xc", "basis"]
        assert review["unknown"] == ["medium", "grid"]
        assert first["task"]["analysis_id"] == card["analysis_id"]
        for variant in (dict(atom=fragment["atom"][::-1]), dict(basis="def2-SVP"),
                        dict(method="UKS", spin=1, charge=1), dict(xc="PBE0")):
            item = invoke("tasks", view="results", fields=["metrics"], if_task_version=first["task_version"],
                          pyscf_reuse={**plan, **variant})["task"]
            assert item["pyscf_reuse"]["status"] == "conflict"
            assert set(item["pyscf_reuse"]["conflicts"]) == set(variant)
        partial = invoke("tasks", view="results", pyscf_reuse={"basis": "sto-3g"})["task"]
        assert partial["pyscf_reuse"]["status"] == "incomplete"
        assert "atom" in partial["pyscf_reuse"]["unknown"]
        assert invoke("tasks", view="results", pyscf_reuse={"atom": fragment["atom"]})["status"] == "blocked"
        assert invoke("tasks", view="results", pyscf_reuse=plan, execute=True)["status"] == "blocked"
        assert invoke("tasks", view="results")["task"] == card
    log.write_text("replaced")
    saved = invoke("tasks", view="full")["task"]
    assert not saved.get("calculation_id") and saved["output_identity"]["water.log"]["sha256"] == sha
    info = saved["operation_results"]["analyze"]["analysis_result"]
    assert "private-process" not in str((saved, card, result))
    if seconds is not None:
        assert saved["analysis_input_identity"][process.name]["sha256"] == hashlib.sha256(process.read_bytes()).hexdigest()
        assert set(saved["output_identity"]) == {"water.log"}
    assert info["printed_model"] == {"basis": "sto-3g", "method": "RKS", "xc": "PBE"}
    assert info["printed_input_check"] == "matched" and info["pyscf_fragment"] == fragment


def test_discover_saved_pyscf_source_without_claiming_a_live_check(project):
    server, _ = project
    search = server.chem_compute_list_tools
    for query in ("PySCF 单点复用", "上次的 PySCF 单点原件", "PySCF 单点的原始日志还在吗\uff1f",
                  "我上次的水单点对应的原文件还在吗\uff1f", "check my original PySCF single-point log",
                  "PySCF single point output file", "Is my PySCF log still available?"):
        card = search(dict(query=query, detail="index"))["tools"][0]
        assert card["name"] == "chem_compute_project_tasks"
        assert "PySCF 原件另核" in card["description"]
    spec, = search(dict(server="compute", tool=card["name"], detail="input"))["tools"]
    guide = spec["inputSchema"]["properties"]["fields"]["description"]
    assert "operation_results.analyze.analysis_result.source_project_path" in guide
    assert "chem_compute_campaign_hash_manifest" in guide and "No automatic recheck" in guide
    assert not search(dict(query="PySCF 原件 unknown_parameter"))["tools"]


def test_scan_bound_static_labels_through_empty_pages(project):
    from chem_compute_ops.project_task_store import save_task_event

    server, args = project
    tools = server.build_tools("compute")

    def tasks(**kw):
        result = server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools,
                                       dict(project_root=args["project_root"], **kw))
        assert result["call_status"] == "ok", result
        return result["payload"]

    labels = dict(reference="clean_static", parent="relaxed", parent_contcar_sha256="a" * 64,
                  method_source_sha256="b" * 64)

    def bind(task, values):
        assert tasks(view="annotate", task_id=task, note="reference review", labels=values)["status"] == "recorded"

    done = server.chem_compute_project_analyze(dict(args, local_outputs={"done": "a"}, task_family="static", execute=True))
    assert done["recorded_count"] == 1
    bind("done", labels)
    for i, (task, values) in enumerate((
        ("running", labels), ("partial", {"parent": "relaxed"}),
        ("other", dict(labels, parent_contcar_sha256="c" * 64)),
        ("different", dict(labels, method_source_sha256="d" * 64)),
    )):
        job = str(900 + i)
        record = dict(args, task_family="static", task_id=task, backend="remote", target="site.fixture",
                      remote_root="/validation", remote_workdir=f"/validation/{task}/same")
        save_task_event(record, action="submit", result=dict(status="submitted", job_id=job))
        save_task_event(record, action="status", result=dict(status="running", scheduler_terminal_confirmed=False, job_id=job))
        bind(task, values)

    def read(pages, **kw):
        return tasks(view="results", engine="vasp", limit=1, fields=["vasp_adsorption_run"],
                     review_filter=dict(task_family=["static"], labels={k: [v] for k, v in labels.items()},
                                        scan_pages=pages), **kw)

    first = read(2)
    assert first["tasks"] == [] and first["has_more"] and not first["selection"]["covered_from_start"]
    tail = read(5, cursor=first["next_cursor"])
    assert not tail["has_more"] and not tail["selection"]["covered_from_start"]
    page = read(5)
    selection = page["selection"]
    assert selection["covered_from_start"] and selection["pages"] == 5
    assert selection["matched_by_evidence"] == {
        "monitor": ["running"], "recorded_analysis": ["done"], "reconcile": [], "unknown": [], "review": [],
    }
    assert selection["unverified_label_task_ids"] == ["partial"]
    assert not selection["side_effects_executed"] and not selection["live_state_verified"]
    assert page["tasks"] == tail["tasks"]
    assert read(5, if_task_version=page["task_version"])["not_modified"]
    save_task_event(dict(record, task_id="running", remote_workdir="/validation/running/same"), action="status",
                    result=dict(status="unknown", job_ids=["900"], blockers=["remote_unreachable"]))
    groups = read(5)["selection"]["matched_by_evidence"]
    assert not groups["monitor"] and groups["unknown"] + groups["reconcile"] == ["running"]


def test_clean_static_lookup_uses_project_pins_and_effective_offsets(project):
    from shutil import copytree

    from chem_compute_ops.project_task_store import save_task_event
    from packages.chem_compute_vasp.tests.test_adsorption_directory_series import (
        _call,
        _sync_force_positions,
        _write_run,
    )

    server, args = project
    root = Path(args["project_root"])
    archive = root / "archive"
    archive.mkdir()
    tools = server.build_tools("compute")

    def tasks(**kw):
        reply = server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools,
                                      dict(project_root=str(root), **kw))
        assert reply["call_status"] == "ok", reply
        return reply["payload"]

    for name, atoms, cutoff in (("bare", (0,), 270), ("covered", (0, 1, 2), 400), ("gas", (1, 2), 400)):
        folder = _write_run(archive, name, -11, atoms=atoms)
        if name == "gas":
            for file in (folder / "POSCAR", folder / "CONTCAR"):
                file.write_text(file.read_text().replace("3.000000", "14.000000"))
        _sync_force_positions(folder)
        xml = folder / "vasprun.xml"
        mesh = "1 1 1" if name == "gas" else "10 10 1"
        xml.write_text(xml.read_text().replace(
            "<modeling>", f'<modeling><parameters><i name="ENMAX">{cutoff}</i><i name="GGA">PE</i></parameters>'
            f'<kpoints><generation param="Monkhorst-Pack"><v name="divisions">{mesh}</v>'
            '<v name="usershift">0.5 0 0</v></generation></kpoints>',
        ))
        result = server.chem_compute_project_analyze(dict(args, task_id=name, execute=True, vasp_output_dir=str(folder)))
        assert result["status"] == "ok", result

    inventory = _call(dict(task_id="archive", clean_search_root=str(archive), reference_review_only=True))
    case, = inventory["hypotheses"]
    link = case["static_preview"]
    preview = _call(dict(link["arguments"], workdir=str(root / "dry"), periodic_boundary_flags=[True, True, False]),
                    link["tool"])
    assert not preview["files_written"]
    lookup = dict(parent_task_id="bare", method_task_id="covered", source=preview["clean_static_review"]["source"],
                  target_if_confirmed=case["target_if_confirmed"])
    query = dict(view="results", limit=1, clean_static_lookup=lookup)
    labels = tasks(**query)["selection"]["review_filter"]["labels"]
    assert labels["offsets"] == ["0.0 0.5 0.0"]
    assert labels["mesh"] == ["10 10 1"] and labels["cutoff_ev"] == ["400.0"]
    assert labels["method_source_sha256"] == [lookup["source"]["slab_adsorbate"]["expected_output_sha256"]["OUTCAR"]]
    assert labels["parent_contcar_sha256"] == [lookup["source"]["clean_slab"]["expected_contcar_sha256"]]
    job = dict(args, task_family="static", task_id="other", backend="remote", target="site.fixture",
               remote_root="/validation", remote_workdir="/validation/other")
    save_task_event(job, action="submit", result=dict(status="submitted", job_id="900"))
    assert tasks(view="annotate", task_id="other", note="fixture",
                 labels={k: v[0] for k, v in labels.items()})["status"] == "recorded"
    assert tasks(**query)["selection"]["matched_by_evidence"]["monitor"] == ["other"]
    wrong = tasks(**dict(query, clean_static_lookup=dict(lookup, parent_task_id="gas")))
    assert wrong["status"] == "blocked" and not wrong["retry_permitted"]
    # Neither a shared basename nor identical bytes elsewhere identify this import.
    auto = {k: lookup[k] for k in ("source", "target_if_confirmed")}
    copied = copytree(archive / "bare", root / "elsewhere" / "bare")
    analyze = server.chem_compute_project_analyze
    assert analyze(dict(args, task_id="copy", execute=True, vasp_output_dir=str(copied)))["status"] == "ok"
    selection = tasks(view="results", clean_static_lookup=auto)["selection"]
    assert (selection["parent_task_id"], selection["method_task_id"]) == ("bare", "covered")
    assert selection["matched_by_evidence"]["monitor"] == ["other"]
    assert analyze(dict(args, task_id="alias", execute=True, vasp_output_dir=str(archive / "bare")))["status"] == "ok"
    ambiguous = tasks(view="results", clean_static_lookup=auto)
    assert ambiguous["blockers"] == ["clean_static_import_ambiguous_select_task"]
    assert set(ambiguous["recorded_import_candidates"]["parent_task_id"]) == {"bare", "alias"}
    partial = dict(auto, parent_task_id="bare")
    assert tasks(view="results", clean_static_lookup=partial)["selection"]["method_task_id"] == "covered"
    xml = archive / "covered/vasprun.xml"
    xml.write_bytes(xml.read_bytes() + b"\n")
    assert analyze(dict(args, task_id="new", execute=True, vasp_output_dir=str(xml.parent)))["status"] == "ok"
    stale = tasks(view="results", clean_static_lookup=partial)
    assert stale["blockers"] == ["clean_static_sources_unverified_recheck_imports"]
    assert not stale["retry_permitted"]
    (archive / "covered/vasprun.xml").write_text("replaced")
    changed = tasks(**query)
    assert changed["blockers"] == ["clean_static_sources_unverified_recheck_imports"]
    assert not changed["retry_permitted"] and not (root / "dry").exists()


@pytest.mark.parametrize("saved", [False, True, "managed"])
def test_site_choice_keeps_job_collection_query_separate_from_requeued_attempt(project, monkeypatch, saved):
    import hashlib

    from chem_compute_ops.project_task_store import latest_task, save_task_event

    server, base = project
    source = Path(base["project_root"]) / "a" / "OUTCAR"
    if saved == "managed":
        folder = source.parents[1] / "03_计算" / "sample"
        folder.mkdir(parents=True)
        source = copyfile(source, folder / "OUTCAR")
    digest = hashlib.sha256(source.read_bytes()).hexdigest() if saved else "f" * 64
    size = source.stat().st_size if saved else 120
    transfer = dict(local_dir=str(source.parent), artifacts=[dict(
        name="OUTCAR", local_path=str(source), remote_path="/validation/sample/OUTCAR",
        local_sha256=digest, remote_sha256=digest, size=size,
    )]) if saved else {}
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    records = {}
    for site in ("north", "south"):
        args = dict(base, backend="remote", task_id=f"{site}-sample", target=site,
                    remote_root="/validation", remote_workdir="/validation/sample")
        save_task_event(args, action="submit", result=dict(status="submitted", job_id="981"))
        save_task_event(args, action="status", result=dict(status="completed", job_ids=["981"],
                                                            scheduler_terminal_confirmed=True))
        save_task_event(args, action="collect", result=dict(
            task_id=args["task_id"], status="partial", collection_status="partial", output_origin="collected",
            output_identity={"OUTCAR": {"sha256": digest, "bytes": size}},
            vasp_collection=dict(remote_workdir=args["remote_workdir"], expected=["OUTCAR", "CONTCAR", "vasprun.xml"],
                                 collection_status="failed", transfer_summary={"received_files": 1},
                                 missing=["CONTCAR"], unverified=["vasprun.xml"], **transfer),
        ))
        if site == "south":
            stamp = "2035-06-11T01:00:00"
            save_task_event(args, action="reconcile", result=dict(
                status="observed", job_ids=["981"], scheduler_terminal_confirmed=False,
                scheduler_identity=dict(job_id="981", submit_time=stamp, restarts="1"),
                verified_requeue_submit_times={"981": stamp},
            ))
            save_task_event(args, action="monitor", result=dict(status="running", job_ids=["981"]))
        records[site] = (args, latest_task(args)["event_id"])

    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        page = call_mcp_tool(process, "chem_compute_list_tools", {
            "query": "作业号 981\uff0c计算没跑完还是文件没收全\uff1f", "detail": "index",
        }, 2)
        call = page["next_call"]
        assert call["tool"] == "chem_compute_project_tasks"
        reply = call_mcp_tool(process, call["tool"], call["arguments"], 3)
        assert reply["ambiguous_job_ids"] == ["981"] and not reply["tasks"]
        choices = {item["target"]: item["next_call"] for item in reply["job_matches"]["981"]}
        rows = {}
        for i, (site, choice) in enumerate(choices.items(), 4):
            assert choice["tool"] == call["tool"] and choice["arguments"] == dict(call["arguments"], target=site)
            scoped = call_mcp_tool(process, choice["tool"], choice["arguments"], i)
            assert not scoped["live_state_verified"]
            rows[site], = scoped["tasks"]
        assert rows["north"]["next_action"] == "collect"
        scope = rows["north"]["review"]["collection"]
        assert scope["without_recorded_identity"] == ["CONTCAR", "vasprun.xml"]
        assert scope["missing"] == ["CONTCAR"] and scope["unverified"] == ["vasprun.xml"]
        assert rows["south"]["next_action"] == "monitor" and not rows["south"].get("review", {}).get("collection")

        def inspect(site):
            selected = choices[site]
            options = dict(selected["arguments"], fields=scope["inspect_fields"])
            return call_mcp_tool(process, selected["tool"], options, next(seq))["tasks"][0]

        seq = iter(range(7, 15))
        assert inspect("south")["local_outcar"]["status"] == "verify_allocation_first"
        row = inspect("north")
        assert row["collection_repair"]["collection"] == scope
        hint = row["local_outcar"]
        if saved:
            assert hint["status"] == "file_matches_at_lookup", hint
            assert hint["next_call"]["arguments"] == {"path": str(source)}
            result = server.chem_compute_call_tool(hint["next_call"])["result"]
            assert result["source_sha256"] == hint["expected_source_sha256"] == digest
            assert result["total_energy_ev"] == pytest.approx(-12.3456)
            repair = row["collection_repair"]
            if saved == "managed":
                assert repair["reuse_if_unchanged"] == ["OUTCAR"] and not repair["source_rechecked"]
                preview = repair["preview"]
                params = preview["arguments"]
                assert preview["tool"] == "chem_compute_project_collect"
                assert params["artifact_names"] == ["OUTCAR", "CONTCAR", "vasprun.xml"]
                assert params["task_id"] == "north-sample" and params["local_dir"] == str(source.parent)
                assert params["expected_partial_sha256"] == {"OUTCAR": digest}
                assert params["expected_allocation_sha256"] and not params["execute"] and not params["parse"]
                planned = call_mcp_tool(process, preview["tool"], params, next(seq))
                assert planned["status"] == "planned", planned.get("blockers")
            else:
                assert "preview" not in repair and repair["preview_blocker"] == "collection_directory_requires_review"
            source.write_bytes(source.read_bytes() + b"\n")
            assert "next_call" not in inspect("north")["local_outcar"]
            source.unlink()
            assert "next_call" not in inspect("north")["local_outcar"]
        else:
            assert hint == {"status": "local_binding_unverified"}
            assert "preview" not in row["collection_repair"]
        for site, (args, event) in records.items():
            assert "next_call" not in rows[site] and latest_task(args)["event_id"] == event
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_offline_project_summary_preserves_site_and_observation_time(project, monkeypatch):
    from shutil import copytree

    from chem_compute_ops.project_task_store import save_task_event

    server, args = project
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    old = "2025-08-09T00:00:00Z"
    later = "2025-08-10T00:00:00Z"
    for site in ("north", "south"):
        key = dict(args, backend="remote", task_id="sample-" + site, target=site,
                   remote_root="/validation", remote_workdir="/validation/sample")
        save_task_event(key, action="submit", result=dict(status="submitted", job_id="981"))
        save_task_event(key, action="status", result=dict(status="running", job_ids=["981"], observed_at=old))
    save_task_event(key, action="status", result=dict(status="unknown", job_ids=["981"], observed_at=later,
                                                      blockers=["remote_unreachable"]))

    root = Path(args["project_root"])
    tools = server.build_tools("compute")

    def read(path, **options):
        response = server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools,
                                          dict(project_root=str(path), **options))
        assert response["call_status"] == "ok"
        return response["payload"]

    page = read(root)
    assert not page["live_state_verified"]
    north, south = sorted(page["tasks"], key=lambda item: item["target"])
    assert north["job_ids"] == south["job_ids"] == ["981"]
    assert north["observed_at"] == south["observed_at"] == old
    assert north["last_check_status"] == "running"
    assert south["last_check_status"] == "unknown" and south["last_checked_at"] == later
    assert north["next_action"] == south["next_action"] == "monitor"
    saved = read(root, view="results", task_id=south["task_id"])
    assert not saved["live_state_verified"]
    moved = copytree(root, root.parent / "moved")
    missing = read(moved, view="results", job_ids=["981"])
    assert missing["missing_job_ids"] == ["981"] and not missing["tasks"]
    assert missing["missing_job_scope"] and not missing["live_state_verified"]
    stale = read(moved, view="results", record_ref=saved["task_record_ref"])
    assert stale["blockers"] == ["task_record_project_mismatch"] and not stale["retry_permitted"]


def test_completed_legacy_run_has_read_only_first_collect_preview(project):
    from chem_compute_ops.project_task_store import latest_task, save_task_event

    server, base = project
    root = Path(base["project_root"])
    tools = server.build_tools("compute")

    def invoke(name, arguments):
        reply = server.invoke_mcp_tool("compute", name, tools, arguments, execution_mode="assist")
        assert reply["call_status"] == "ok", reply
        return reply["payload"]

    args = dict(base, backend="remote", task_family="static", task_id="alias-4",
                remote_workdir="/synthetic/run-4", workdir=str(root / "legacy"))
    save_task_event(args, action="status", result=dict(
        status="completed", job_ids=["222"], scheduler_terminal_confirmed=True,
    ))
    original = latest_task(args)
    query = dict(project_root=str(root), task_id=args["task_id"], view="results")
    first = invoke("chem_compute_project_tasks", query)["task"]
    fields = first["review"]["collection"]["inspect_fields"]
    assert fields == ["collection_repair"]

    def read():
        return invoke("chem_compute_project_tasks", dict(query, fields=[*fields, "next_call"]))["task"]

    row = read()
    call = row["next_call"]
    assert call["arguments"]["execute"] and call["arguments"]["expected_allocation_sha256"]
    repair = row["collection_repair"]
    assert not repair["source_rechecked"] and repair["status"] == "retained_manifest_unavailable"
    preview = repair["preview"]
    local = "03_计算/alias-4"
    assert preview["tool"] == call["tool"] == "chem_compute_project_collect"
    assert preview["arguments"] == dict(
        call["arguments"], execute=False, parse=False, local_dir=local, execution_mode="assist",
    )
    assert preview["arguments"]["artifact_names"] == ["OUTCAR", "vasprun.xml"]
    planned = invoke(preview["tool"], preview["arguments"])
    assert planned["status"] == "planned" and not planned["collect_executed"]
    assert not planned["execute_requested"] and not planned["execution_performed"]
    assert not (root / local).exists() and latest_task(args) == original

    # A legacy path cannot silently claim an occupied directory.
    (root / local).mkdir(parents=True)
    assert "preview" not in read()["collection_repair"]
    assert latest_task(args) == original

    # A recorded, layout-compliant directory takes priority over the fallback.
    folder = root / "03_计算" / "bound"
    folder.mkdir()
    args.update(task_id="other", workdir=str(folder))
    save_task_event(args, action="status", result=dict(
        status="completed", job_ids=["223"], scheduler_terminal_confirmed=True,
    ))
    query["task_id"] = args["task_id"]
    assert read()["collection_repair"]["preview"]["arguments"]["local_dir"] == "03_计算/bound"
