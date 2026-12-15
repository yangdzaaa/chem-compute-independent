from _mcp_router_helpers import load_mcp_module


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
