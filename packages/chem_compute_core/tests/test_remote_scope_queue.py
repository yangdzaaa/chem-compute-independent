from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server


def test_layout_rejects_empty_roots_and_preserves_site_scope_in_stdio(tmp_path):
    env = {
        "CHEM_REMOTE_PROJECT_ROOTS": '{"bounded":"/private/work"}',
        "CHEM_REMOTE_PROJECT_ROOT": "",
        "CHEM_REMOTE_PROFILE_ID": "bounded",
        "CHEM_REMOTE_SSH_TARGET": "",
        "CHEM_REMOTE_YZW_SSH_TARGET": "",
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        "CHEM_COMPUTE_COMMAND_SSH": "/usr/bin/false",
    }
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        ids = iter(range(2, 100))

        def call(request):
            return call_mcp_tool(server, "chem_compute_call_tool", request, next(ids))

        missing = call({
            "server": "remote-cluster", "tool": "remote_task_layout_profile",
            "arguments": {"target": "default", "remote_root": "/private/work"},
        })
        assert missing["result"]["blockers"] == ["remote_target_not_configured"]
        profile = call({
            "server": "remote-cluster", "tool": "remote_cluster_profile",
            "arguments": {"target": "bounded", "remote_root": "/private/other"},
        })
        assert profile["result_status"] == "blocked"
        assert profile["result"]["configuration_error"] == "remote_path_outside_configured_root"
        assert not profile["result"].get("remote_root")

        for tool, case in (("remote_task_layout_profile", "bounded_project"),
                           ("remote_task_path_plan", "bounded_project")):
            request = skill_example("chem-real-compute-orchestration", tool, case=case)
            args = request["arguments"]
            for target, root in (
                ("unconfigured", None), ("bounded", "/"), ("bounded", "relative"),
                ("bounded", "/private/work/../other"), ("bounded", "/private/work-other"),
                ("bounded", "//private/work"), ("bounded", "/private/work/ "),
            ):
                args["target"] = target
                args.pop("remote_root", None)
                if root is not None:
                    args["remote_root"] = root
                reply = call(request)
                assert reply["result_status"] != "ok"
                blocked = reply["result"]
                assert blocked["blockers"] and not blocked["side_effects_executed"]
                assert not ({"shared_layout", "plan"} & blocked.keys())
            args.update(target="bounded", remote_root="/private/work/./case/")
            plan = call(request)["result"]
            assert plan["remote_root"] == "/private/work/case"
            if tool.endswith("plan"):
                assert plan["plan"]["workdir"] == "/private/work/case/calculations/water_01"
            else:
                assert plan["shared_layout"]["remote_root"] == "/private/work/case"
            args.pop("remote_root")
            assert call(request)["result"]["remote_root"] == "/private/work"


def test_bad_layout_scope_never_reaches_inventory_or_admission(monkeypatch):
    layout = load_mcp_module("mcp_remote_layout")
    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOTS", '{"bounded":"/private/work"}')

    def unexpected(*args, **kwargs):
        raise AssertionError("an invalid namespace must stop before any probe or mutation")

    monkeypatch.setattr(layout, "admit_remote_mutation", unexpected)
    calls = dict(process_executor=unexpected, remote_executor=unexpected)
    for root in ("/", "/private/other", "/private/work/../other"):
        args = dict(target="bounded", engine="vasp", remote_root=root)
        audit = layout.remote_task_path_audit(
            dict(args, workdir=root + "/calculations/si_01"), **calls,
        )
        write = layout.remote_task_materialize_dirs(dict(args, logical_task_id="si"), **calls)
        for result in (audit, write):
            assert result["status"] == "BLOCK" and result["blockers"]
            assert not result["side_effects_executed"]


def test_scoped_contract(monkeypatch):
    catalog = load_mcp_module("mcp_remote_catalog")
    calls = []
    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOTS", '{"cluster":"/approved"}')
    for name, key in catalog.ROOT_FIELDS.items():
        spec = catalog.ToolSpec(name, "", {"properties": {}}, lambda args: calls.append(args) or {})
        tool = catalog.scoped_remote_tool(spec)
        assert "remote_root" in tool.input_schema["properties"]
        args = {"target": "cluster", key: "/approved/project/a"}
        tool.handler(args)
        assert calls.pop()["remote_root"] == "/approved"
        tool.handler(dict(args, remote_root="/approved/project"))
        assert calls.pop()["remote_root"] == "/approved/project"
        for root in ("/", "/other", "/approved/b", "/approved/../other"):
            assert tool.handler(dict(args, remote_root=root))["status"] == "BLOCK"
        assert not calls


def test_sftp_explicit_root_keeps_every_operand_in_scope(monkeypatch):
    catalog = load_mcp_module("mcp_transfer_catalog")
    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOTS", '{"cluster":"/approved"}')
    tool = next(t for t in catalog.remote_transfer_tools() if t.name == "remote_sftp_batch")
    assert "remote_root" in tool.input_schema["properties"]
    args = {"target": "cluster", "remote_root": "/approved/task",
            "batch_lines": ["mkdir /approved/task/a", "rename /approved/task/a /approved/b"]}
    assert tool.handler(args)["failure_class"] == "remote_path_policy"
    assert tool.handler(dict(args, remote_root="/outside"))["side_effects_executed"] is False
    assert tool.handler(dict(args, batch_lines=args["batch_lines"][:1]))["failure_class"] == "authorization_required"


def test_partial_queue_and_dependencies():
    cluster = load_mcp_module("servers.remote_cluster")
    rows = [f"{i}|p|j|u|RUNNING|0:01|1|n|/run/{i}" for i in range(1, 118)]
    rows[1] += "|"
    rows[2] += "|afterok:1"
    result = cluster.remote_slurm_queue(
        {
            "fixture_stdout": "\n".join(rows),
            "scheduler_match_count": 520,
            "expected_jobs": {str(i): f"/run/{i}" for i in range(1, 521)},
        }
    )
    assert result["completeness"] == "partial"
    assert len(result["missing_job_ids"]) == 403
    assert [j["dependency_status"] for j in result["jobs"][:3]] == ["unknown", "none", "present"]


def test_chemistry_scheduler_uses_exact_nodes_and_observed_partitions():
    gaussian = load_mcp_module("mcp_gaussian_resources")
    vasp = load_mcp_module("servers.vasp_submission_nodes")
    args = dict(
        authorized_nodes=["cn1", "cn10", "cn2"],
        fixture_sinfo_stdout="cn1|idle|64|0/64/0/64|short|none\ncn10|idle|64|0/64/0/64|short|none\n"
                             "cn2|idle|104|0/104/0/104|long|none\n",
        fixture_squeue_stdout="4|short|a|u|RUNNING|0|2|cn[10-11]|/dir/cn1\n"
                              "5|short|b|u|PENDING|0|1|(Resources)|/dir/cn1\n",
        partition_candidates=["short"],
    )
    for select in [gaussian.select_gaussian_submit_node, vasp.select_vasp_submit_node]:
        result = select(args, backend="local", target="default", family="opt")
        assert (result["node"], result["partition"]) == ("cn1", "short")
        assert {r["node"]: r["active_jobs"] for r in result["candidates"]} == {"cn1": 0, "cn10": 1}
        single = {**args, "partition_candidates": [], "authorized_nodes": ["cn2"]}
        assert select(single, backend="local", target="default", family="opt")["partition"] == "long"
        single.update(resources={"partition": "short"}, queue_allowed=True)
        assert select(single, backend="local", target="default", family="opt")["status"] == "blocked"


def test_partial_or_failed_queue_is_not_a_clear_workdir(monkeypatch):
    gaussian = load_mcp_module("mcp_gaussian_resources")
    vasp = load_mcp_module("servers.vasp_submission_nodes")
    for execution in ({"status": "failed"}, {"queue": {"status": "failed"}},
                      {"queue": {"status": "completed", "stdout_truncated": True}}, {}):
        snapshot = ([], [], execution)
        monkeypatch.setattr(gaussian, "collect_gaussian_scheduler_snapshot", lambda *a, data=snapshot: data)
        result = gaussian.gaussian_active_workdir_conflict({}, backend="remote", target="default", resolved_workdir="/a")
        assert "queue_snapshot_unavailable" in result["blockers"]
        result = vasp.vasp_active_submit_conflict({}, backend="remote", target="default", workdir="/a",
                                                 logical_task_id="x", scheduler_snapshot=snapshot)
        assert "queue_snapshot_unavailable" in result["blockers"]


def test_queue_recheck(monkeypatch):
    cluster = load_mcp_module("servers.remote_cluster")
    outputs = iter(["1|p|j|u|RUNNING|0:01|1|n|/run/1|", "2|q|j|u|PENDING|0:00|1|n|/run/2|(null)"])
    monkeypatch.setattr(
        cluster, "remote_text_or_fixture", lambda *a, **k: (next(outputs), {"status": "completed"})
    )
    result = cluster.remote_slurm_queue({"expected_jobs": {"1": "/run/1", "2": "/run/2"}})
    assert result["completeness"] == "complete"
    assert len(result["jobs"]) == 2
    assert result["jobs"][1]["dependency_status"] == "none"
