"""Use only observed terminal contradictions to stop campaign advancement."""

import pytest
from _mcp_test_helpers import call_mcp_tool, import_vasp_server, initialize_mcp, start_mcp_server
from test_vasp_campaign_relax_completion import _remote_row


def make(root, tag, forces, accuracy=True):
    folder = root / f"{tag}_relax"
    folder.mkdir()
    pos = "slab\n1\n3 0 0\n0 3 0\n0 0 12\nCu H\n1 1\nSelective dynamics\nDirect\n0 0 0 F F F\n0 0 .2 T T T\n"
    (folder / "POSCAR").write_text(pos)
    (folder / "CONTCAR").write_text(pos)
    (folder / "INCAR").write_text("IBRION=2\nNSW=40\nNELM=6\nEDIFFG=-0.02\n")
    rows = ["vasp.6.4\nIBRION = 2\nEDIFFG = -0.02\nNELM = 6\n"]
    osz = []
    for n, f in enumerate(forces, 1):
        rows.extend(
            [
                f"Iteration {n}( 1)\nIteration {n}( 6)\n",
                "aborting loop because EDIFF is reached\n",
                f"POSITION TOTAL-FORCE (eV/Angst)\n----\n0 0 0 3 0 0\n0 0 2.4 {f} 0 0\n----\n",
                "FREE ENERGIE OF THE ION-ELECTRON SYSTEM\nfree energy TOTEN = -1.0 eV\n",
            ]
        )
        osz.append(f"DAV: 6 -0.1E+01 -0.6E-06 -0.1E-06 1 0.1E-07\n {n} F= -1.0 E0= -1.0 d E =-.1\n")
    if accuracy:
        rows.append(
            "reached required accuracy - stopping structural energy minimisation\nGeneral timing and accounting informations for this job:\n"
        )
    (folder / "OUTCAR").write_text("".join(rows))
    (folder / "OSZICAR").write_text("".join(osz))
    return folder


def test_campaign_uses_terminal_mobile_force_and_signed_stopping_rule(tmp_path):
    ok = make(tmp_path, "ok", [0.1, 0.01])
    conflict = make(tmp_path, "conflict", [0.1, 0.2])
    energy = make(tmp_path, "energy", [0.1, 0.2])
    stale = make(tmp_path, "older_force", [0.1])
    partial = make(tmp_path, "truncated_force", [0.2, 0.01])
    log = partial / "OUTCAR"
    log.write_text(log.read_text().replace("0 0 2.4 0.01 0 0\n", ""))
    for path in (energy / "INCAR", energy / "OUTCAR"):
        path.write_text(path.read_text().replace("-0.02", "0.02"))
    out = stale / "OUTCAR"
    out.write_text(
        out.read_text().replace(
            "reached required accuracy", "Iteration 2( 1)\nreached required accuracy"
        )
    )
    with start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}
    ) as server:
        initialize_mcp(server)
        args = dict(
            backend="local",
            include_scheduler_state=False,
            task_dirs=[str(d) for d in (ok, conflict, energy, stale, partial)],
        )
        reply = call_mcp_tool(
            server,
            "chem_compute_call_tool",
            dict(server="vasp", tool="monitor_vasp_campaign_readonly", arguments=args),
            2,
        )
        report = reply["result"]
        assert report["queue"]["status"] == "not_requested"
        records = {t["name"]: t["stages"][0] for t in report["stage_dag"]["tasks"]}
        assert records[ok.name]["state"] == "finished"
        assert records[ok.name]["metrics"]["max_force_ev_per_ang"] == 3
        assert records[ok.name]["metrics"]["active_max_force_ev_per_ang"] == 0.01
        assert records[conflict.name]["state"] == "blocked"
        assert records[conflict.name]["next_action"] not in {
            "advance_downstream",
            "prepare_restart",
        }
        assert (
            records[conflict.name]["metrics"]["ionic_stop_conflict"] == "active_force_not_converged"
        )
        assert records[energy.name]["state"] == "finished"
        assert records[energy.name]["metrics"]["absolute_ionic_energy_change_ev"] == 0
        for folder in (stale, partial):
            assert records[folder.name]["state"] == "blocked"
            assert (
                records[folder.name]["metrics"]["ionic_stop_conflict"]
                == "final_ionic_force_table_missing"
            )


@pytest.mark.parametrize("energy", [False, True])
def test_native_summary_fixture_agrees_on_ionic_conflict(tmp_path, energy):
    vasp = import_vasp_server()
    path = make(tmp_path, "sample", [0.1, 0.2])
    out = path / "OUTCAR"
    if energy:
        out.write_text(
            out.read_text().replace("-0.02", "0.02").replace("TOTEN = -1.0", "TOTEN = -1.1", 1)
        )
    # Run the generated stdlib parser on synthetic local files, without a scheduler.
    summary = _remote_row(path)
    local = vasp.classify_vasp_task_dir(path, {})
    reduced = vasp.classify_remote_campaign_summary(summary, {})
    for record in (local, reduced):
        assert record["state"] == "blocked"
        assert record["metrics"]["ionic_stop_conflict"] == (
            "adjacent_ionic_energy_change_missing_or_above_threshold"
            if energy
            else "active_force_not_converged"
        )
        if energy:
            assert record["metrics"]["absolute_ionic_energy_change_ev"] == pytest.approx(0.1)


def test_campaign_attention_selects_one_local_review_without_assuming_job_stopped(tmp_path):
    cycle = make(tmp_path, "cycle", [0.5, 0.8, 0.51, 0.79, 0.53, 0.8], False)
    new = make(tmp_path, "initial", [0.5], False)
    down = make(tmp_path, "declining", [0.8, 0.6, 0.4, 0.3, 0.2], False)
    failed = make(tmp_path, "scf", [0.6, 0.01])
    out = failed / "OUTCAR"
    out.write_text(out.read_text().replace("EDIFF is reached", "EDIFF was not reached"))
    with start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}
    ) as server:
        initialize_mcp(server)
        args = dict(
            backend="local",
            include_scheduler_state=False,
            task_dirs=[str(d) for d in (cycle, new, down, failed)],
        )
        report = call_mcp_tool(
            server,
            "chem_compute_call_tool",
            dict(server="vasp", tool="monitor_vasp_campaign_readonly", arguments=args),
            2,
        )["result"]
        attention = report["relaxation_attention"]
        assert attention["limited_history_count"] == attention["observe_count"] == 1
        review = {row["task"]: row for row in attention["review"]}
        assert set(review) == {cycle.name, failed.name}
        assert review[failed.name]["scf_failures"] == 2
        row = review[cycle.name]
        assert row["reason"] == "alternating_active_force"
        assert row["nelm_contacts"] == row["observed_steps"] == 5
        assert row["scf_failures"] == row["scf_unknown"] == 0
        assert row["scheduler_state"] is None
        for task in report["stage_dag"]["tasks"]:
            stage = task["stages"][0]
            assert stage["next_action"] != "prepare_restart"
        advice = call_mcp_tool(server, "chem_compute_call_tool", row["review_request"], 3)["result"]
        assert advice["workdir"] == str(cycle)
        assert advice["status"] == "ok"
        assert "diagnosis" in advice


def test_remote_summary_attention_does_not_join_gaps_or_offer_a_local_restart(tmp_path):
    from servers.vasp_campaign_monitor import _relaxation_attention
    from servers.vasp_campaign_snapshot import remote_campaign_summary_row_is_valid

    folder = make(tmp_path, "sample", [0.4] * 5, False)
    row = _remote_row(folder)
    assert remote_campaign_summary_row_is_valid(row)
    stage = dict(
        stage="relax",
        state="running",
        task_family="relax",
        scheduler_state="running",
        workdir=str(folder),
        metrics=row["metrics"],
    )
    dag = dict(backend="remote", tasks=[dict(stages=[stage])])
    (entry,) = _relaxation_attention(dag)["review"]
    assert entry["reason"] == "active_force_not_declining"
    assert entry["scheduler_state"] == "running"
    assert "review_request" not in entry
    stage["state"] = "pending"
    assert _relaxation_attention(dag)["review"] == []
    stage["state"] = "running"
    row["metrics"]["recent_force_cycles"][0][2] = "False"
    assert not remote_campaign_summary_row_is_valid(row)
    path = folder / "OUTCAR"
    path.write_text(path.read_text().replace("Iteration 5(", "Iteration 7("))
    stage["metrics"] = _remote_row(folder)["metrics"]
    assert stage["metrics"]["recent_force_cycles"] == [[7, 0.4, True, 6]]
    assert _relaxation_attention(dag)["limited_history_count"] == 1


@pytest.mark.parametrize(
    "marker", ["EDIFF was not reached", "electronic self-consistency was not achieved"]
)
def test_ionic_marker_cannot_override_explicit_scf_failure_without_nelm(tmp_path, marker):
    vasp = import_vasp_server()
    folder = make(tmp_path, "failed", [0.1, 0.01])
    path = folder / "OUTCAR"
    path.write_text(path.read_text().replace("EDIFF is reached", marker))
    summary = _remote_row(folder)
    local = vasp.classify_vasp_task_dir(folder, {})
    reduced = vasp.classify_remote_campaign_summary(summary, {})
    for record in (local, reduced):
        assert record["metrics"]["recent_force_cycles"][-1][2] is False
    assert [local["state"], reduced["state"]] == ["continuable", "continuable"]


def test_campaign_attention_respects_recovery_window_and_single_rebound(tmp_path):
    from _mcp_test_helpers import skill_example

    changed = make(tmp_path, "smearing", [0.4] * 5, False)
    compound = make(tmp_path, "optimizer", [0.4] * 5, False)
    pending = make(tmp_path, "pending_method", [0.4] * 5, False)
    rebound = make(tmp_path, "rebound", [0.4, 0.39, 0.38, 0.37, 0.6], False)
    for folder, change in ((changed, "SIGMA = 0.2"), (compound, "IBRION = 2; POTIM = .1")):
        path = folder / "OUTCAR"
        path.write_text(path.read_text().replace("Iteration 5( 1)", change + "\nIteration 5( 1)"))
    with (pending / "OUTCAR").open("a") as stream:
        stream.write("POTIM = .1\n")
    unchanged = make(tmp_path, "comment", [0.6, 0.5, 0.4, 0.3, 0.2], False)
    out = unchanged / "OUTCAR"
    out.write_text(out.read_text().replace("Iteration 5( 1)", "IBRION = 2 ! old; POTIM = .1\nIteration 5( 1)"))
    folders = [changed, compound, pending, rebound, unchanged]
    for folder in folders:
        out = folder / "OUTCAR"
        out.write_text(out.read_text().replace("NELM = 6", "NELM = 6\nNSW = 40"))
    with start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}
    ) as server:
        initialize_mcp(server)
        request = skill_example(
            "chem-vasp-real-compute-runbook", "monitor_vasp_campaign_readonly", case="offline_campaign"
        )
        request["arguments"]["task_dirs"] = list(map(str, folders))
        report = call_mcp_tool(server, "chem_compute_call_tool", request, 2)["result"]
        attention = report["relaxation_attention"]
        assert [row["task"] for row in attention["review"]] == []
        assert attention["limited_history_count"] == 2
        assert attention["observe_count"] == 2
        records = {t["name"]: t["stages"][0]["metrics"] for t in report["stage_dag"]["tasks"]}
        for index, folder in enumerate(folders, 3):
            diagnosis = call_mcp_tool(
                server, "chem_compute_call_tool",
                dict(server="vasp", tool="vasp_recovery_advice", arguments={"workdir": str(folder)}),
                index,
            )["result"]["diagnosis"]
            health = diagnosis["trajectory_health"]
            action = "continue_monitoring" if folder == unchanged else "observe"
            assert health["trajectory_advice"]["action"] == action, health["trajectory_advice"]
            expected = 5 if folder in (unchanged, rebound) else 0 if folder == pending else 1
            progress = health["segments"][-1]["progress"]
            assert (progress["observed_steps"] if health["current_segment_has_frames"] else 0) == expected
            for metrics in (records[folder.name], _remote_row(folder)["metrics"]):
                assert len(metrics.get("recent_force_cycles", [])) == expected


def test_campaign_reports_early_failures_without_borrowing_old_restart(tmp_path):
    from _mcp_test_helpers import skill_example
    from jsonschema import validate

    oom = make(tmp_path, "memory", [0.2], accuracy=False)
    (oom / "vasp.err").write_text("out of memory\n")
    ok = make(tmp_path, "ok", [0.01])
    stopped = make(tmp_path, "stopped", [0.2], accuracy=False)
    with (stopped / "OUTCAR").open("a") as stream:
        stream.write("ZBRENT: fatal error in bracketing\n")
    startup = tmp_path / "startup_relax"
    startup.mkdir()
    (startup / "vasp.err").write_text("vasp_module_missing\n")
    with start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}
    ) as server:
        initialize_mcp(server)
        request = skill_example(
            "chem-vasp-real-compute-runbook", "monitor_vasp_campaign_readonly", case="offline_campaign"
        )
        request["arguments"]["task_dirs"] = list(map(str, (ok, stopped, startup, oom)))
        servers = call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)
        assert request["server"] in servers["servers"]
        query = dict(server=request["server"], tools=[request["tool"]], detail="full")
        catalog = call_mcp_tool(server, "chem_compute_list_tools", query, 3)
        validate(request["arguments"], catalog["tools"][0]["inputSchema"])
        report = call_mcp_tool(server, "chem_compute_call_tool", request, 4)["result"]
    stages = {t["name"]: t["stages"][0] for t in report["stage_dag"]["tasks"]}
    assert stages[ok.name]["next_action"] == "advance_downstream"
    assert {f["task"]: f["failure_family"] for f in report["recent_failures"]} == {
        stopped.name: "runtime_zbrent",
        startup.name: "module_missing",
        oom.name: "resource_oom",
    }
    assert stages[oom.name]["failure"]["auto_recoverable"] is True
    for path in (stopped, startup):
        assert stages[path.name]["state"] == "blocked"
        assert stages[path.name]["failure"]["auto_recoverable"] is False
        assert stages[path.name]["next_action"] == "manual_or_recovery_review"
