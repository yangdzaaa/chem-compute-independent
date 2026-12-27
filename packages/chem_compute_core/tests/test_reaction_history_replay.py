"""Allocation identity and revision recovery through the source MCP service."""

from copy import deepcopy
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

TOOL = "chem_compute_campaign_evidence_matrix"


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("offline-history"))
    p = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": root, "CHEM_COMPUTE_EVIDENCE_ROOT": root,
    })
    try:
        initialize_mcp(p)
        ids = count(4)
        assert call_mcp_tool(p, "chem_compute_list_servers", {"compact": True}, 2)["status"] == "ok"
        schema = call_mcp_tool(p, "chem_compute_list_tools", {
            "server": "compute", "tool": TOOL, "detail": "full",
        }, 3)["tools"][0]["inputSchema"]
        assert "efficiency" in schema["properties"]

        def run(data, reason=None):
            r = call_mcp_tool(p, TOOL, {"efficiency": {"history": data}}, next(ids))
            if reason:
                assert r.get("reason") == reason and "efficiency" not in r, (reason, r.get("reason"))
                return
            assert r["status"] == "ok", r.get("reason")
            return r["efficiency"]["history"]

        yield run
    finally:
        p.terminate()
        p.wait(timeout=10)


@pytest.fixture
def archive():
    example = skill_example("chem-real-compute-orchestration", TOOL, case="historical-pagination")
    spec = example["efficiency"]["history"]
    spec["receipts"][0].update(target="site-a", task_id="task-a")
    return spec


def test_nested_identity_cannot_change_allocation_cost(history, archive):
    alloc = archive["allocations"][0]
    segment = dict(segment_id="resize", start_s=0, end_s=900, AllocCPUS=36)
    alloc.update(allocation_segments=[segment], allocation_segments_complete=True)
    for key, other in (("target", "site-b"), ("task_id", "task-b")):
        alloc["allocation_segments"] = [segment | {key: other}]
        history(archive, "scheduler_allocation_segment_identity_mismatch")
    alloc["allocation_segments"] = [segment | {"target": "site-a", "task_id": "task-a"}]
    assert history(archive)["dft_core_hours"]["sum"] == 9


@pytest.mark.parametrize("section", ["snapshot", "reviews", "allocations"])
def test_snapshot_revision_preserves_original_task_and_job_ids(history, archive, section):
    saved = history(archive | {"save_snapshot": True})
    ref = saved["snapshot_ref"]
    item = archive[section][0]
    for bad in ({"task_id": "task-b"}, {"job_id" if section == "allocations" else "JobId": "333"}):
        record = dict(collection=section, action="upsert", id="12", row=item | bad)
        history({"snapshot_ref": ref, "changes": [record]}, "historical_job_identity_mismatch")
    replay = history({"snapshot_ref": ref, "detail_ids": ["12"]})
    assert replay["snapshot_ref"] == ref
    assert replay["details"] == saved["details"]
    assert replay["dft_core_hours"]["sum"] == 1
    assert replay["snapshot_io"]["written_bytes"] == 0


def test_snapshot_limits_and_stale_records_do_not_change_verified_total(history, archive):
    saved = history(archive | {"save_snapshot": True})
    original = {"snapshot_ref": saved["snapshot_ref"]}
    for change, reason in (
        ({"group_limit": 501}, "snapshot_group_limit_must_be_between_0_and_500"),
        ({"detail_ids": ["999"]}, "unknown_historical_job"),
        ({"changes": [dict(collection="reviews", action="remove", id="999")]},
         "unknown_historical_snapshot_removal"),
    ):
        history(original | change, reason)
    for key, value, reason in (
        ("group_by", ["unmeasured"], "invalid_historical_group_by"),
        ("remote_root", "/another", "historical_job_directory_mismatch"),
    ):
        history(archive | {key: value}, reason)
    modified = deepcopy(archive)
    modified["allocations"][0]["JobId"] = "999"
    history(modified, "unmatched_history_receipt")
    assert history(original)["dft_core_hours"] == saved["dft_core_hours"]
