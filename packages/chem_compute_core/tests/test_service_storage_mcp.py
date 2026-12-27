"""Exercise every services route through a real source router and a private project."""

import hashlib
import json
from time import perf_counter

from _mcp_test_helpers import call_mcp_tool, skill_example
from test_storage_recovery_mcp import _router


def test_services_round_trip_after_restart(tmp_path):
    root = tmp_path / "project"
    reports = root / "reports"
    reports.mkdir(parents=True)
    source = reports / "adsorption.md"
    source.write_bytes(b"Cu adsorption report\n")
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    base = {"project_root": str(root), "config_path": str(tmp_path / "private.json")}
    env = {"CHEM_COMPUTE_TASK_AUTHORITY_DSN": "", "CHEM_COMPUTE_SERVICES_CONFIG": base["config_path"]}
    timings = {}

    def call(action, *, case=None, **kwargs):
        name = "services_" + action
        request = (
            skill_example("chem-real-compute-orchestration", name, case=case, reference="storage.md")
            if case else {}
        )
        request.update(base, **kwargs)
        assert request.keys() <= schemas[name]["properties"].keys()
        started = perf_counter()
        receipt = call_mcp_tool(
            process, "chem_compute_call_tool",
            {"server": "services", "tool": name, "arguments": request},
            10 + sum(map(len, timings.values())),
        )
        result = receipt["result"]
        assert result["status"] == "ok", result
        timings.setdefault(name, []).append(round((perf_counter() - started) * 1000, 2))
        return result

    with _router(root, env) as process:
        catalog = call_mcp_tool(
            process, "chem_compute_list_tools", {"server": "services", "detail": "input"}, 3,
        )
        schemas = {row["name"]: row["inputSchema"] for row in catalog["tools"]}
        assert call("status")["settings"]["artifacts"] == "local"
        # A named descriptor does not select the backend or initiate a connection.
        connection = call("connect", service="redis", profile="unused",
                          connection={"endpoint": "redis://127.0.0.1:1"})
        assert not connection["project_settings_changed"]
        configured = call("configure", settings={"cache_ttl_seconds": 73}, expected_revision=0)
        assert configured["revision"] == 1
        receipt = call("file_put", case="record_analysis_file")["receipt"]
        assert receipt["sha256"] == sha
        plan = call("migration_plan", source="reports", settings={"cache_ttl_seconds": 85})
        assert not plan["target_writes_performed"] and plan["inventory_count"] == 1
        args = {"migration_id": plan["migration_id"]}
        assert call("migration_apply", **args)["phase"] == "copied"

    with _router(root, env) as process:
        assert call("migration_status", **args)["inventory"][0]["sha256"] == sha
        assert call("migration_verify", **args)["phase"] == "verified"
        assert call("migration_activate", **args)["phase"] == "active"
        assert call("status")["settings"]["cache_ttl_seconds"] == 85
        assert call("migration_rollback", **args)["target_copies_retained"]
        assert call("status")["settings"] == configured["settings"]
        assert call("file_list")["files"] == [receipt]
        key = receipt["artifact_id"]
        assert call("file_inspect", artifact_id=key)["receipt"] == receipt
        restored = call("file_get", case="recover_analysis_file", artifact_id=key)
        assert restored["sha256"] == sha
        assert (root / "recovered/adsorption.md").read_bytes() == source.read_bytes()
        index = call("search_import", source="reports", format="documents", activate=True)
        hits = call("search_query", mode="lexical", query="adsorption")
        assert hits["index_id"] == index["index_id"]
        hit, = hits["results"]
        assert hit["source_ref"] == "reports/adsorption.md"
        assert hit["metadata"]["source_sha256"] == sha
        assert call("search_query", mode="lexical", query="unmatchedzzz")["results"] == []
        vectors = root / "reports.jsonl"
        vectors.write_text(json.dumps({
            "vector_id": "report", "source_ref": hit["source_ref"], "embedding": [2, 0, 0],
            "metadata": {"source_sha256": sha},
        }))
        vector_index = call("search_import", source=vectors.name, format="jsonl", activate=True,
                            embedding={"provider": "existing", "model": "fixture", "dimension": 3})
        matches = call("search_query", case="imported_vector_lookup")
        assert matches["index_id"] == vector_index["index_id"] != hits["index_id"]
        match, = matches["results"]
        assert match["score"] == 1 and match["source_ref"] == hit["source_ref"]
        assert match["metadata"]["source_sha256"] == sha
    assert set(timings) == set(schemas)
    print("SERVICE_TIMINGS_MS", json.dumps({"sha256": sha, "timings": timings}))
