"""Offline receipt joins and immutable historical pages, using the published examples."""

from copy import deepcopy

import pytest
from _mcp_test_helpers import call_mcp_tool, skill_example, start_mcp_server
from chem_compute_campaign.historical_cost import HistoricalSnapshot, history
from jsonschema import validate
from test_bridge_history import SKILL, TOOL, _discover_history


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    example = skill_example(SKILL, TOOL, case="historical-pagination")
    data = example["efficiency"]["history"]
    data["receipts"][0].update(target="site-a", allocation_epoch="first")
    data["allocations"][0].update(target="site-a", SLUID="first")
    return data


@pytest.mark.parametrize("collection", ["snapshot", "allocations", "reviews"])
@pytest.mark.parametrize("field,other,reason", [
    ("target", "site-b", "historical_target_mismatch"),
    ("allocation_epoch", "second", "historical_allocation_epoch_mismatch"),
])
def test_identity_conflicts_block_totals_and_scientific_review(archive, collection, field, other, reason):
    original = history({**archive, "save_snapshot": True})
    ref = original["snapshot_ref"]
    assert original["dft_core_hours"] == {"n": 1, "mean": 1.0, "sum": 1.0, "unknown": 1}
    row = archive[collection][0]
    if field == "allocation_epoch" and collection == "allocations":
        field = "SLUID"
    row[field] = other
    with pytest.raises(ValueError, match=reason):
        history(archive)
    change = dict(collection=collection, id=12, action="upsert", row=row)
    with pytest.raises(ValueError, match=reason):
        history(dict(snapshot_ref=ref, changes=[change]))
    original_page = history(dict(snapshot_ref=ref, detail_ids=[12]))
    assert original_page["details"] == original["details"]
    assert original_page["snapshot_io"]["written_bytes"] == 0


def test_historical_immutable_readback_withdraw_and_repair(archive):
    saved = history({**archive, "save_snapshot": True})
    ref = saved["snapshot_ref"]
    store = HistoricalSnapshot()
    old = store.manifest(ref)
    shard = store.record_shard("12")
    rows = {name: [archive[name][0]] for name in ("receipts", "reviews", "allocations", "snapshot")}
    repair = {"shard": shard, "records": rows}
    lookup = {"snapshot_ref": ref, "detail_ids": ["12"], "group_limit": 0}
    path = store.store.shards / (old["records"][shard] + ".json")
    path.unlink()
    with pytest.raises(ValueError, match="unavailable_resend_full_history"):
        history(lookup)
    wrong = deepcopy(repair)
    wrong["records"]["allocations"][0]["ElapsedRaw"] = 3600
    with pytest.raises(ValueError, match="historical_shard_repair_digest_mismatch"):
        history(dict(lookup, repair_records=wrong))
    restored = history(dict(lookup, repair_records=repair))
    assert restored["details"] == saved["details"]
    changes = [dict(action="remove", collection=k, id="12") for k in ("allocations", "reviews")]
    child = history(dict(lookup, changes=changes, compare_to_ref=ref, change_limit=1))
    assert child["changed_record_count"] == 2 and child["removed_records"] == {"allocations": ["12"]}
    assert child["scientific_acceptance"] is child["dft_core_hours"]["sum"] is None
    assert child["dft_core_hours"]["unknown"] == 2
    delta = dict(snapshot_ref=child["snapshot_ref"], compare_to_ref=ref, change_cursor=child["next_change_cursor"])
    assert history(delta)["removed_records"] == {"reviews": ["12"]}
    with pytest.raises(ValueError, match="historical_change_cursor_changed"):
        history(dict(delta, snapshot_ref=ref))
    page = history(dict(lookup, group_filter={"metal": "Cu"}, as_of_s=145, max_observation_age_s=40))
    assert page["observation_age"]["status"] == "stale"
    assert page["matching_totals"]["dft_core_hours_bounds"] == [1, 1]
    assert page["current_status"] is None
    assert page["snapshot_io"]["written_bytes"] == 0


def test_history_identity_through_stdio(archive):
    with start_mcp_server("compute") as process:
        _discover_history(process)
        schema = call_mcp_tool(process, "chem_compute_list_tools",
                               {"server": "chem-compute", "tool": TOOL, "detail": "full"}, 3)["tools"][0]

        def run(spec, request_id):
            args = {"efficiency": {"history": spec}}
            validate(args, schema["inputSchema"])
            return call_mcp_tool(process, TOOL, args, request_id)

        saved = run(dict(archive, save_snapshot=True), 4)["efficiency"]["history"]
        ref = saved["snapshot_ref"]
        wrong = dict(archive["reviews"][0], target="site-b")
        change = dict(action="upsert", collection="reviews", id="12", row=wrong)
        assert run(dict(snapshot_ref=ref, changes=[change]), 5)["reason"] == "historical_target_mismatch"
        lookup = skill_example(SKILL, TOOL, case="historical-snapshot-read")["efficiency"]["history"]
        read = run(dict(lookup, snapshot_ref=ref), 6)["efficiency"]["history"]
        assert read["details"] == saved["details"] and read["snapshot_io"]["written_bytes"] == 0
        assert read["report_boundary"]["scientific_claim_release"] is False


def test_reused_epoch_cannot_charge_the_same_cluster_twice(archive):
    archive["receipts"][1].update(target="site-b", allocation_epoch="first")
    archive["allocations"].append(dict(
        archive["allocations"][0], WorkDir="/offline-archive/Ag_FCC111/01_NO3", JobId="13",
    ))
    archive["allocations"][1].pop("target")
    assert history(archive)["dft_core_hours"]["sum"] == 2.0
    archive["receipts"][1]["target"] = "site-a"
    with pytest.raises(ValueError, match="scheduler_allocation_epoch_reused_across_jobs"):
        history(archive)


@pytest.mark.parametrize("collection,row", [
    ("receipts", {"job_id": "12"}),
    ("snapshot", {"job_id": "12", "workdir": None}),
    ("snapshot", {"job_id": "12", "workdir": "/offline-archive/Cu_FCC111/01_NO3", "state": ["PENDING"]}),
    ("reviews", {"job_id": "12"}),
    ("reviews", {"job_id": "12", "workdir": "/offline-archive/Cu_FCC111/01_NO3"}),
    ("allocations", {"JobId": "12", "WorkDir": "/offline-archive/Cu_FCC111/01_NO3", "SLUID": ""}),
    ("allocations", {"JobId": "12", "WorkDir": "/offline-archive/Cu_FCC111/01_NO3", "SLUID": "  "}),
    ("receipts", {"job_id": "12", "workdir": "Cu_FCC111/01_NO3", "target": []}),
    ([], None),
    ("allocations", None),
    ("allocations", {}),
])
def test_malformed_change_does_not_replace_saved_snapshot(archive, collection, row):
    original = history(dict(archive, save_snapshot=True))
    change = dict(action="upsert", collection=collection, id="12")
    if row is not None:
        change["row"] = row
    with pytest.raises(ValueError):
        history(dict(snapshot_ref=original["snapshot_ref"], changes=[change]))
    read = history(dict(snapshot_ref=original["snapshot_ref"], detail_ids=["12"]))
    assert read["details"] == original["details"] and read["snapshot_io"]["written_bytes"] == 0


def test_pages_and_metadata_revision_keep_costs_and_identities(archive):
    # Span two group chunks and one page boundary without a full second census.
    ids = list(range(130))
    rels = [f"Cu_FCC111/{i + 1:03}_NO3" for i in ids]
    spec = dict(
        inputs=[{"rel": rel, "site": f"s{i:03}"} for i, rel in enumerate(rels)],
        receipts=[{"job_id": str(i), "workdir": rel} for i, rel in enumerate(rels)],
        snapshot_observed_s=100, group_by=["metal", "site"], group_limit=127,
    )
    first = history(dict(spec, save_snapshot=True))
    ref = first["snapshot_ref"]
    assert first["group_count"] == 130 and first["current_status"] is None
    second = history(dict(snapshot_ref=ref, group_cursor=first["next_group_cursor"], group_limit=5))
    assert [g["site"] for g in first["groups"] + second["groups"]] == [f"s{i:03}" for i in ids]
    assert second["next_group_cursor"] is None and second["snapshot_io"]["written_bytes"] == 0
    with pytest.raises(ValueError, match="historical_group_cursor_changed"):
        history(dict(snapshot_ref=ref, group_cursor=first["next_group_cursor"], group_filter={"metal": "Cu"}))
    with pytest.raises(ValueError, match="historical_snapshot_observation_reversed"):
        history(dict(snapshot_ref=ref, snapshot_metadata={"snapshot_observed_s": 99}))
    revised = history(dict(snapshot_ref=ref, group_limit=0, compare_to_ref=ref,
                           snapshot_metadata={"snapshot_observed_s": 110}))
    assert revised["snapshot_ref"] != ref and revised["metadata_changed"]
    assert revised["changed_record_count"] == 0
    assert revised["dft_core_hours"] == first["dft_core_hours"]
    assert revised["snapshot_io"]["written_bytes"] < first["snapshot_io"]["written_bytes"]
    repeated = history(dict(snapshot_ref=ref, changes=[], snapshot_metadata={"snapshot_observed_s": 100}))
    assert repeated["snapshot_ref"] == ref and repeated["snapshot_io"]["written_bytes"] == 0
