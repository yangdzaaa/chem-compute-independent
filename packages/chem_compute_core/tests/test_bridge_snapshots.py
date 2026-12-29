import pytest
from _mcp_router_helpers import load_mcp_module


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    fn = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups

    def run(**kw):
        task = dict(
            task_family="bridge_batch",
            batch_ref="demo",
            project_id="test",
            source_ref="v1",
            changes_only=True,
        )
        return fn({"task": task | kw})

    return run


def item(i, e=1.0):
    return dict(
        task_id=i,
        task_family="periodic_review",
        gate_status="PASS",
        handoff=dict(completed=True, error_markers=[], source_sha256="a" * 64, energy_sigma0_ev=e),
    )


def test_cross_process(batch, tmp_path):
    a = batch(items=[item("a"), item("b")])
    token = a["snapshot_token"]
    same = batch(since_token=token, changes=[], detail_ids=["a"])
    assert same["reused"] == 2 and same["rows"] == []
    for k in ("batch_ref", "project_id", "source_ref"):
        assert batch(since_token=token, changes=[], **{k: "other"})["status"] == "BLOCK"
    b = batch(since_token=token, changes=[item("a", 3.0)], removed_ids=["b"])
    assert b["removed_ids"] == ["b"] and len(b["rows"]) == 1
    assert batch(since_token=token, changes=[], removed_ids=["x"])["status"] == "BLOCK"
    assert batch(changes=[])["status"] == "BLOCK"
    path = next(tmp_path.rglob(token + ".json"))
    path.write_bytes(b"{}")
    assert batch(since_token=token, changes=[])["status"] == "BLOCK"
    restored = batch(since_token=token, items=[item("a"), item("b")])
    assert restored["baseline"] == "unavailable" and len(restored["rows"]) == 2
    assert batch(since_token=token, changes=[])["reused"] == 2


@pytest.mark.parametrize("size", [1079, 4096, 10000])
def test_stdio_delta_scale(size, tmp_path, monkeypatch):
    import json
    from concurrent.futures import ThreadPoolExecutor
    from time import perf_counter

    from _mcp_test_helpers import (
        call_mcp_tool,
        initialize_mcp,
        instrumented_router,
        router_stdio_parameters,
        skill_example,
        start_mcp_server,
    )

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    name = "chem_compute_campaign_plan_followups"
    envelope = dict(
        task_family="bridge_batch",
        changes_only=True,
        batch_ref="protocol",
        project_id="fixture",
        source_ref=f"synthetic-{size}",
    )
    items = [item(str(i)) for i in range(size)]
    items[0]["handoff"]["engine"] = "vasp"
    items[1]["depends_on"] = ["0"]
    items[2]["depends_on"] = ["1"]

    def call(label, *, crash=False, **fields):
        if crash:
            # Install the same publication fault inside the selected runtime.
            process = instrumented_router(router_stdio_parameters(tmp_path), """
import os
from pathlib import Path

replace = os.replace
root = Path(os.environ["CHEM_COMPUTE_EVIDENCE_ROOT"]) / "bridge-snapshots"

def publish(source, target, *args, **kw):
    if Path(target).parent == root:
        os._exit(75)
    return replace(source, target, *args, **kw)

os.replace = publish
""")
        else:
            process = start_mcp_server("compute")
        try:
            initialize_mcp(process)
            assert call_mcp_tool(process, "chem_compute_list_servers", {}, 2)["status"] == "ok"
            schemas = call_mcp_tool(
                process,
                "chem_compute_list_tools",
                dict(
                    server="chem-compute",
                    tool=name,
                    detail="full",
                ),
                3,
            )
            assert schemas["tools"][0]["inputSchema"]
            message = {
                "jsonrpc": "2.0",
                "method": "tools/call",
                "id": 4,
                "params": {"name": name, "arguments": {"task": envelope | fields}},
            }
            raw = (json.dumps(message, ensure_ascii=False) + "\n").encode()
            start = perf_counter()
            process.stdin.write(raw)
            process.stdin.flush()
            reply = process.stdout.readline()
            elapsed = perf_counter() - start
            if crash:
                assert not reply and process.wait(timeout=10) == 75
                return
            response = json.loads(reply)
            result = json.loads(response["result"]["content"][0]["text"])
            print(
                size,
                label,
                round(elapsed, 4),
                len(raw),
                len(reply),
                result.get("snapshot_io"),
                result.get("solver_invocations"),
                str(result.get("snapshot_token", ""))[:12],
                result.get("caveats", []) if "snapshot_token" not in result else "",
                flush=True,
            )
            return result, len(raw), len(reply)
        finally:
            if process.poll() is None:
                process.terminate()
            process.communicate(timeout=10)

    cold, cold_request, cold_reply = call("cold", items=items)
    baseline = cold["snapshot_token"]
    assert cold["solver_invocations"] == size
    first_page, _, page_reply = call(
        "page", since_token=baseline, snapshot_page={"limit": 25}, detail_ids=["0"]
    )
    assert first_page["solver_invocations"] == 0 and first_page["total"] == size
    assert first_page["snapshot_io"]["written_bytes"] == 0
    assert first_page["snapshot_io"]["read_bytes"] < cold["snapshot_io"]["written_bytes"]
    assert cold["snapshot_io"]["written_bytes"] < cold_reply / 3
    assert first_page["details"]["0"]["required_followups"][0]["energy_sigma0_ev"] == 1.0
    assert page_reply < cold_reply / 10
    second_page, *_ = call(
        "page-next",
        since_token=baseline,
        snapshot_page={"limit": 25, "cursor": first_page["next_cursor"]},
    )
    assert [row["task_id"] for row in first_page["rows"] + second_page["rows"]] == (
        sorted(str(i) for i in range(size))[:50]
    )
    hot, hot_request, hot_reply = call("warm", since_token=baseline, changes=[])
    assert hot["reused"] == size and hot["solver_invocations"] == 0
    assert hot["snapshot_token"] == baseline and hot["rows"] == []
    assert hot_request < cold_request / 50 and hot_reply < cold_reply / 50
    assert hot["snapshot_io"] == dict(
        read_bytes=cold["snapshot_io"]["written_bytes"], written_bytes=0
    )
    if size == 1079:
        compact, *_ = call(
            "warm-compact",
            since_token=baseline,
            changes=[],
            removed_ids=[],
            detail_ids=[],
            refresh=False,
            summary_limit=0,
        )
        assert compact == dict(hot, matching_row_count=0, rows_truncated=False)
    new = item("0", 2.0)
    if size == 1079:
        with ThreadPoolExecutor(max_workers=3) as pool:
            writer = pool.submit(call, "one", since_token=baseline, changes=[new], detail_ids=["0"])
            readers = [
                pool.submit(
                    call,
                    "concurrent-reader",
                    since_token=baseline,
                    snapshot_page={"limit": 25},
                    detail_ids=["0"],
                )
                for _ in range(2)
            ]
            changed, *_ = writer.result()
            for reader in readers:
                observed, *_ = reader.result()
                assert observed["snapshot_token"] == baseline
                assert observed["rows"] == first_page["rows"]
                assert observed["details"] == first_page["details"]
    else:
        changed, *_ = call("one", since_token=baseline, changes=[new], detail_ids=["0"])
    assert changed["reused"] == size - 3 and changed["solver_invocations"] == 3
    assert {row["task_id"] for row in changed["rows"]} == {"0", "1", "2"}
    assert changed["snapshot_io"]["written_bytes"] < cold["snapshot_io"]["written_bytes"] / 2
    token = changed["snapshot_token"]
    page, _, changed_reply = call(
        "changed-page",
        since_token=token,
        snapshot_page={"limit": 2, "compare_to_token": baseline},
    )
    assert [row["task_id"] for row in page["rows"]] == ["0", "1"]
    assert page["matching_row_count"] == 3 and page["next_after"] == "1"
    assert page["solver_invocations"] == 0 and changed_reply < cold_reply / 30
    assert token != baseline
    full, *_ = call("full-reference", items=[new, *items[1:]], detail_ids=["0"])
    assert full["details"] == changed["details"] and full["snapshot_token"] == token
    reordered, *_ = call("reorder", since_token=token, items=[*items[:0:-1], new])
    assert reordered["solver_invocations"] == 0 and reordered["snapshot_token"] == token
    assert reordered["rows"] == [] and reordered["snapshot_io"]["written_bytes"] == 0
    paused, *_ = call("deadline", since_token=token, changes=[items[0]], timeout_s=1e-12)
    assert (paused["pending"], paused["failed"], paused["solver_invocations"]) == (1, 2, 0)
    fixed, *_ = call("recover", since_token=paused["snapshot_token"], changes=[])
    assert fixed["snapshot_token"] == baseline and fixed["solver_invocations"] == 3
    lost, *_ = call("remove", since_token=token, changes=[], removed_ids=["0"])
    assert lost["removed_ids"] == ["0"] and lost["failed"] == 2
    assert lost["solver_invocations"] == 0
    # A new publication leaves an outstanding page on the old token unchanged.
    rest, *_ = call(
        "changed-page-next",
        since_token=token,
        snapshot_page={"limit": 2, "cursor": page["next_cursor"], "compare_to_token": baseline},
    )
    assert [row["task_id"] for row in rest["rows"]] == ["2"] and rest["next_after"] is None
    removed, *_ = call(
        "removed-page",
        since_token=lost["snapshot_token"],
        snapshot_page={"limit": 1, "compare_to_token": token},
    )
    assert removed["removed_ids"] == ["0"] and removed["matching_row_count"] == 2
    removed_next, *_ = call(
        "removed-page-next",
        since_token=lost["snapshot_token"],
        snapshot_page={"limit": 1, "compare_to_token": token, "cursor": removed["next_cursor"]},
    )
    assert removed_next["removed_ids"] == [] and removed_next["next_after"] is None
    assert [row["task_id"] for row in removed["rows"] + removed_next["rows"]] == ["1", "2"]
    wrong_cursor, *_ = call(
        "wrong-snapshot-cursor",
        since_token=token,
        snapshot_page={"limit": 2, "cursor": first_page["next_cursor"]},
    )
    assert wrong_cursor["caveats"] == ["snapshot_cursor_requires_original_tokens_and_view"]
    inspection = skill_example("chem-real-compute-orchestration", name, case="inspect-attempt")
    inspection["task"]["snapshot_page"]["inspect"]["task_id"] = "1"
    inspected, inspect_request, inspect_reply = call(
        "inspect-block",
        since_token=lost["snapshot_token"],
        snapshot_page=inspection["task"]["snapshot_page"],
    )
    assert inspected["row"]["status"] == "BLOCK" and inspected["detail_status"] == "available"
    assert inspected["input"] == items[1] and inspected["parent_digests"] == {"0": None}
    assert inspected["caveats"] == ["dependency_failed_or_missing:['0']"]
    assert inspect_request < cold_request / 50 and inspect_reply < cold_reply / 50
    recovered, *_ = call("reinsert", since_token=lost["snapshot_token"], changes=[new])
    assert recovered["snapshot_token"] == token and recovered["solver_invocations"] == 3
    extra, *_ = call("add", since_token=token, changes=[item("extra", 4.0)])
    assert extra["solver_invocations"] == 1 and extra["total"] == size + 1
    assert extra["rows"][0]["energy_sigma0_ev"] == 4
    limited, _, limited_reply = call("limited", items=[new, *items[1:]], summary_limit=0)
    assert limited["snapshot_token"] == token
    assert limited["rows_truncated"] and limited["matching_row_count"] == size
    assert limited["snapshot_io"]["written_bytes"] == 0 and limited_reply < cold_reply / 50

    # Compare a truncated change collection against the complete result from both inputs.
    revisions = [item(str(i), 7.0) for i in range(4, size, max(59, size // 72))]
    bulk, *_ = call(
        "bulk-change",
        since_token=token,
        changes=revisions,
        removed_ids=["3"],
        summary_limit=2,
    )
    assert bulk["rows_truncated"] and bulk["solver_invocations"] == len(revisions)
    bulk_token = bulk["snapshot_token"]
    reference_inputs = {row["task_id"]: row for row in [new, *items[1:], *revisions]}
    del reference_inputs["3"]
    reference, *_ = call("bulk-full-reference", items=list(reference_inputs.values()))
    assert reference["snapshot_token"] == bulk_token
    expected = {row["task_id"]: row for row in reference["rows"]}
    selection = {"limit": 13, "compare_to_token": token}
    observed, deleted = [], []
    while True:
        batch_page, *_ = call("bulk-change-page", since_token=bulk_token, snapshot_page=selection)
        observed.extend(batch_page["rows"])
        deleted.extend(batch_page["removed_ids"])
        if "next_cursor" not in batch_page:
            break
        selection["cursor"] = batch_page["next_cursor"]
    assert observed == [expected[key] for key in sorted(row["task_id"] for row in revisions)]
    assert deleted == ["3"]
    if size == 10000:
        first, *_ = call(
            "multipage-start",
            since_token=bulk_token,
            snapshot_page={"limit": 13, "compare_to_token": token},
        )
        view = {"limit": 13, "compare_to_token": token, "cursor": first["next_cursor"]}
        with ThreadPoolExecutor(max_workers=3) as pool:
            writer = pool.submit(
                call,
                "withdraw-during-page",
                since_token=bulk_token,
                changes=[],
                removed_ids=[revisions[0]["task_id"]],
            )
            readers = [
                pool.submit(call, "multipage-reader", since_token=bulk_token, snapshot_page=view)
                for _ in range(2)
            ]
            withdrawn, *_ = writer.result()
            for reader in readers:
                second, *_ = reader.result()
                assert second["snapshot_token"] == bulk_token
                assert second["rows"] == observed[13:26] and not second["removed_ids"]
        rejected, *_ = call(
            "multipage-wrong-version",
            since_token=withdrawn["snapshot_token"],
            snapshot_page=view,
        )
        assert rejected["caveats"] == ["snapshot_cursor_requires_original_tokens_and_view"]
    from hashlib import sha256

    shard = sha256(b"0").hexdigest()[0]
    snapshot_root = tmp_path / "bridge-snapshots"
    manifest = json.loads((snapshot_root / f"{token}.json").read_bytes())
    (snapshot_root / "records" / f"{manifest['shards'][shard]}.json").write_bytes(b"{}")
    inspection["task"]["snapshot_page"]["inspect"]["task_id"] = "0"
    projection = dict(since_token=token, snapshot_page=inspection["task"]["snapshot_page"])
    unavailable, *_ = call("inspect-corrupt", **projection)
    assert (
        unavailable["row"]["status"] == "ok" and unavailable["detail_status"] == "shard_unavailable"
    )
    assert "input" not in unavailable
    still_indexed, *_ = call(
        "changed-page-corrupt",
        since_token=token,
        snapshot_page={"limit": 2, "compare_to_token": baseline},
    )
    assert still_indexed["rows"] == page["rows"]
    replacements = [
        row for row in (new, *items[1:]) if sha256(row["task_id"].encode()).hexdigest()[0] == shard
    ]
    audit_rows, *_ = call(
        "unavailable",
        since_token=token,
        snapshot_page={"limit": 500, "unavailable_only": True},
    )
    observed_missing = [row["task_id"] for row in audit_rows["rows"]]
    if "next_cursor" in audit_rows:
        remainder, *_ = call(
            "unavailable-next",
            since_token=token,
            snapshot_page={
                "limit": 500,
                "unavailable_only": True,
                "cursor": audit_rows["next_cursor"],
            },
        )
        observed_missing.extend(row["task_id"] for row in remainder["rows"])
        assert remainder["next_after"] is None
    assert observed_missing == sorted(row["task_id"] for row in replacements)
    first_missing, *_ = call(
        "unavailable-first", since_token=token, snapshot_page={"limit": 1, "unavailable_only": True}
    )
    restored, *_ = call("restore-shard", since_token=token, changes=replacements, summary_limit=0)
    assert restored["snapshot_token"] == token and restored["baseline"] == "restored"
    assert restored["solver_invocations"] == len(replacements)
    assert restored["reused"] + len(replacements) == size
    assert restored["snapshot_io"]["written_bytes"] < cold["snapshot_io"]["written_bytes"] / 5
    stale_view, *_ = call(
        "unavailable-cursor-after-repair",
        since_token=token,
        snapshot_page={
            "limit": 1,
            "unavailable_only": True,
            "cursor": first_missing["next_cursor"],
        },
    )
    assert stale_view["caveats"] == ["snapshot_cursor_requires_original_tokens_and_view"]
    inspected, *_ = call("inspect-repaired", **projection)
    assert inspected["detail_status"] == "available" and inspected["input"] == new
    if size == 10000:
        version_after_crash = item("0", 6.0)
        indexed = set(snapshot_root.glob("*.json"))
        call("crash", crash=True, since_token=token, changes=[version_after_crash])
        assert set(snapshot_root.glob("*.json")) == indexed
        unchanged, *_ = call("read-after-crash", since_token=token, changes=[])
        assert unchanged["reused"] == size and unchanged["snapshot_token"] == token
        recovered, *_ = call("resume-after-crash", since_token=token, changes=[version_after_crash])
        reference, *_ = call("crash-full-reference", items=[version_after_crash, *items[1:]])
        assert recovered["solver_invocations"] == 3
        assert recovered["snapshot_token"] == reference["snapshot_token"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [
                pool.submit(call, "same-publication", since_token=token, changes=[item("0", 8)])
                for _ in range(2)
            ]
            left, right = [future.result()[0] for future in results]
        assert left["snapshot_token"] == right["snapshot_token"]
        assert left["rows"] == right["rows"]
        final, *_ = call("contended-token-readable", since_token=left["snapshot_token"], changes=[])
        assert final["solver_invocations"] == 0 and final["reused"] == size
    if size == 1079:
        invalid = dict(item("extra"), gate_status="PENDING")
        rejected, *_ = call("failed-added-item", since_token=token, changes=[invalid])
        assert rejected["failed"] == 1 and rejected["reused"] == size
        fixed, *_ = call(
            "retry-added-item",
            since_token=rejected["snapshot_token"],
            changes=[item("extra", 4.0)],
            retry_ids=["extra"],
        )
        assert (
            fixed["solver_invocations"] == 1 and fixed["snapshot_token"] == extra["snapshot_token"]
        )


def test_concurrent_branches(batch):
    from concurrent.futures import ThreadPoolExecutor

    token = batch(items=[item("a")])["snapshot_token"]

    def run(e):
        return batch(since_token=token, changes=[item("a", e)])["snapshot_token"]

    with ThreadPoolExecutor(4) as pool:
        tokens = list(pool.map(run, [2, 3, 2, 3]))
    assert tokens[:2] == tokens[2:] and tokens[0] != tokens[1]
    for n, t in enumerate(tokens[:2], 2):
        out = batch(since_token=t, changes=[], detail_ids=["a"])
        assert out["details"]["a"]["required_followups"][0]["energy_sigma0_ev"] == n


def test_reorder_and_deadline_recovery(batch):
    items = [item("a"), dict(item("b"), depends_on=["a"]), item("c")]
    baseline = batch(items=items)
    token = baseline["snapshot_token"]
    reordered = batch(since_token=token, items=items[::-1])
    assert reordered["snapshot_token"] == token
    assert reordered["rows"] == [] and reordered["reused"] == 3
    assert baseline["snapshot_io"]["written_bytes"] == reordered["snapshot_io"]["read_bytes"]
    assert reordered["snapshot_io"]["written_bytes"] == 0
    pending = batch(since_token=token, changes=[item("a", 2.0)], timeout_s=1e-12)
    assert pending["pending"] == 1 and pending["failed"] == 1
    assert pending["reused"] == 1 and pending["solver_invocations"] == 0
    assert {row["task_id"] for row in pending["rows"]} == {"a", "b"}
    fixed = batch(since_token=pending["snapshot_token"], changes=[], detail_ids=["a"])
    assert fixed["status"] == "ok" and fixed["solver_invocations"] == 2
    assert fixed["details"]["a"]["required_followups"][0]["energy_sigma0_ev"] == 2.0


def test_recheck_external(batch, tmp_path):
    import hashlib
    import os

    from test_campaign_handoffs import interface, plan

    data = dict(interface.__wrapped__(), exports=["qe"])
    path = tmp_path / "qe.log"
    original = "!    total energy              =   -2.0 Ry\nJOB DONE.\n"
    path.write_text(original)
    fragment = plan(data)["required_followups"][0]["fragment_sha256"]["qe"]
    data["output_files"] = {
        "qe": dict(
            path=str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            fragment_sha256=fragment,
            exit_code=0,
        )
    }
    task = dict(task_id="file", gate_status="PASS", task_family="md_interface", handoff=data)
    a = batch(items=[task])
    assert a["status"] == "ok"
    previous = path.stat()
    path.write_text(original.replace("-2.0", "-3.0"))
    os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    assert (path.stat().st_mtime_ns, path.stat().st_size) == (
        previous.st_mtime_ns,
        previous.st_size,
    )
    out = batch(since_token=a["snapshot_token"], changes=[], detail_ids=["file"])
    assert out["failed"] == 1 and out["reused"] == 0
    assert out["snapshot_token"] != a["snapshot_token"]
    path.write_text(original)
    restored = batch(since_token=out["snapshot_token"], changes=[], retry_ids=["file"])
    assert restored["status"] == "ok" and restored["solver_invocations"] == 1
    assert restored["snapshot_token"] == a["snapshot_token"]


def test_interrupted_publication_retains_baseline(batch, tmp_path, monkeypatch):
    import os

    token = batch(items=[item("a"), item("b")])["snapshot_token"]
    task = dict(since_token=token, changes=[item("a", 2.0)])

    def interrupted(*_):
        raise OSError("interrupted before publishing")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupted)
        assert batch(**task)["status"] == "BLOCK"
    assert [p.name for p in (tmp_path / "bridge-snapshots").glob("*.json")] == [token + ".json"]
    assert batch(since_token=token, changes=[])["reused"] == 2
    recovered = batch(**task)
    assert recovered["recomputed"] == recovered["reused"] == 1
    assert recovered["rows"][0]["energy_sigma0_ev"] == 2.0


def test_damaged_record_shard_can_be_rebuilt(batch, tmp_path):
    import json

    initial = batch(items=[item("a"), item("b")])
    token = initial["snapshot_token"]
    directory = tmp_path / "bridge-snapshots"
    manifest = json.loads((directory / f"{token}.json").read_bytes())
    for digest in manifest["shards"].values():
        (directory / "records" / f"{digest}.json").write_bytes(b"{}")
    assert batch(since_token=token, changes=[])["status"] == "BLOCK"
    page = batch(since_token=token, snapshot_page={"limit": 1})
    assert page["status"] == "ok" and page["view"] == "recorded_snapshot"
    assert (
        batch(since_token=token, snapshot_page={"limit": 1}, detail_ids=["a"])["status"] == "BLOCK"
    )
    repaired = batch(since_token=token, items=[item("a"), item("b")])
    assert repaired["snapshot_token"] == token and repaired["solver_invocations"] == 2
    assert batch(since_token=token, changes=[])["reused"] == 2


@pytest.mark.parametrize("substitute", ["symlink", "fifo", "directory"])
def test_snapshot_rejects_nonregular_storage_entry(batch, tmp_path, substitute):
    import os

    items = [item("a"), item("b")]
    token = batch(items=items)["snapshot_token"]
    manifest = next(tmp_path.rglob(f"{token}.json"))
    saved = tmp_path / "saved-manifest"
    manifest.rename(saved)
    if substitute == "symlink":
        manifest.symlink_to(saved)
    elif substitute == "fifo":
        os.mkfifo(manifest)
    else:
        manifest.mkdir()
    assert batch(since_token=token, changes=[])["caveats"] == [
        "baseline_unavailable_resend_full_items"
    ]
    if substitute == "directory":
        manifest.rmdir()
    else:
        manifest.unlink()
    saved.rename(manifest)
    assert batch(since_token=token, changes=[])["reused"] == 2


def test_snapshot_solver_revision_cannot_replay_old_result(batch, tmp_path):
    import json
    from hashlib import sha256

    items = [item("a"), item("b")]
    token = batch(items=items)["snapshot_token"]
    manifest = next(tmp_path.rglob(f"{token}.json"))
    old = json.loads(manifest.read_bytes())
    old["scope"][0] = "bridge.v18"
    raw = json.dumps(old, separators=(",", ":")).encode()
    old_token = sha256(raw).hexdigest()
    old_path = manifest.with_name(old_token + ".json")
    old_path.write_bytes(raw)
    old_path.chmod(0o600)
    assert batch(since_token=old_token, changes=[])["caveats"] == [
        "baseline_unavailable_resend_full_items"
    ]
    rebuilt = batch(since_token=old_token, items=items)
    assert rebuilt["baseline"] == "unavailable"
    assert rebuilt["snapshot_token"] == token and rebuilt["solver_invocations"] == 2
    assert old_path.read_bytes() == raw


def test_legacy_source_review_updates_only_affected_component(batch, tmp_path, monkeypatch):
    import json
    from hashlib import sha256

    from chem_compute_campaign import handoff_batch

    # Reproduce the previous release's successful solver receipt for a withdrawn source.
    bad = dict(item("parent"), acceptance_withdrawn=True, withdrawal_source_ref="r2")
    child = dict(item("child"), depends_on=["parent"])
    with monkeypatch.context() as patch:
        patch.setattr(handoff_batch, "source_issue", lambda task: None)

        def invoke(args):
            return dict(status="ok", required_followups=[args["task"]["handoff"]])

        old = handoff_batch.replay(
            dict(batch_ref="demo", project_id="test", source_ref="v1", changes_only=True,
                 items=[bad, child, item("independent")]),
            invoke,
        )
    assert old["failed"] == 0
    path = next(tmp_path.rglob(old["snapshot_token"] + ".json"))
    manifest = json.loads(path.read_bytes())
    del manifest["source_gate_policy"]
    raw = json.dumps(manifest, separators=(",", ":")).encode()
    token = sha256(raw).hexdigest()
    previous = path.with_name(f"{token}.json")
    previous.write_bytes(raw)
    previous.chmod(0o600)
    assert batch(since_token=token, snapshot_page={"limit": 2})["caveats"] == [
        "source_recheck_required_resend_empty_changes"
    ]
    for changes in ([], [item("independent", 3.0)]):
        result = batch(since_token=token, changes=changes)
        assert result["failed"] == 2 and result["solver_invocations"] == len(changes)
        assert {r["task_id"] for r in result["rows"] if r["status"] == "BLOCK"} == {"parent", "child"}
        assert result["reused"] == 1 - len(changes)
        repaired = batch(since_token=result["snapshot_token"], changes=[item("parent")])
        assert repaired["status"] == "ok" and repaired["reused"] == 1
        warm = batch(since_token=repaired["snapshot_token"], changes=[])
        assert warm["reused"] == 3 and warm["snapshot_io"]["written_bytes"] == 0
    assert previous.read_bytes() == raw


def test_corrupt_detail_repair_decodes_only_affected_shard(batch, tmp_path, monkeypatch):
    import json
    import zlib
    from hashlib import sha256

    originals = [item(str(i)) for i in range(1079)]
    baseline = batch(items=originals)
    token = baseline["snapshot_token"]
    path = next(tmp_path.rglob(f"{token}.json"))
    manifest = json.loads(path.read_bytes())
    group = sha256(b"0").hexdigest()[0]
    record = path.parent / "records" / f"{manifest['shards'][group]}.json"
    damaged = json.loads(zlib.decompress(record.read_bytes()))["records"]
    record.write_bytes(b"incomplete")
    replacement = [entry["item"] for entry in damaged.values()]
    from chem_compute_campaign.bridge_snapshot import Snapshot

    hashed = []
    shard_id = Snapshot._shard_id

    def observe_id(key):
        hashed.append(key)
        return shard_id(key)

    with monkeypatch.context() as patch:
        patch.setattr(Snapshot, "_shard_id", staticmethod(observe_id))
        page = batch(since_token=token, snapshot_page={"limit": 1, "unavailable_only": True})
    assert page["matching_row_count"] == len(replacement)
    assert page["rows"][0]["task_id"] == min(entry["task_id"] for entry in replacement)
    assert hashed == []  # The intact index locates every damaged shard member.
    rejected = batch(since_token=token, changes=replacement[1:])
    assert rejected["caveats"] == ["snapshot_shard_recovery_requires_missing_inputs"]

    decode = zlib.decompress
    decoded = []

    def observe(raw):
        data = decode(raw)
        decoded.append(set(json.loads(data)))
        return data

    with monkeypatch.context() as patch:
        patch.setattr(zlib, "decompress", observe)
        restored = batch(since_token=token, changes=replacement)
    assert restored["baseline"] == "restored"
    assert restored["snapshot_token"] == token
    assert restored["solver_invocations"] == len(replacement)
    assert restored["reused"] == 1079 - len(replacement)
    assert not any("records" in table for table in decoded)
    assert len(decoded) == 1


def test_damaged_index_preserves_unrelated_reads_and_requires_full_repair(batch, tmp_path):
    import json
    from hashlib import sha256

    original = [item("0"), item("1")]
    initial = batch(items=original)
    token = initial["snapshot_token"]
    root = tmp_path / "bridge-snapshots"
    manifest = json.loads((root / f"{token}.json").read_bytes())
    shard = sha256(b"0").hexdigest()[0]
    path = root / "indices" / f"{manifest['indices'][shard]}.json"
    path.write_bytes(b"unfinished")
    denied = batch(since_token=token, changes=[])
    assert denied["caveats"] == ["baseline_unavailable_resend_full_items"]
    first = batch(since_token=token, snapshot_page={"inspect": {"task_id": "0"}})
    assert first["caveats"] == ["snapshot_index_shard_unavailable_resend_full_items"]
    second = batch(since_token=token, snapshot_page={"inspect": {"task_id": "1"}})
    assert second["detail_status"] == "available"
    repaired = batch(since_token=token, items=original)
    assert repaired["snapshot_token"] == token and repaired["baseline"] == "unavailable"
    assert batch(since_token=token, changes=[])["reused"] == 2


def test_dependencies(batch):
    mid = dict(item("b"), depends_on=["a"])
    last = dict(item("c"), depends_on=["b"])
    a = batch(items=[last, mid, item("a"), item("d")])
    b = batch(since_token=a["snapshot_token"], changes=[item("a", 2.0)])
    assert b["recomputed"] == 3 and b["reused"] == 1
    assert {r["task_id"] for r in b["rows"]} == {"a", "b", "c"}
    c = batch(since_token=b["snapshot_token"], changes=[], removed_ids=["a"])
    assert c["failed"] == 2
    d = batch(since_token=c["snapshot_token"], changes=[item("a", 2.0)])
    assert d["failed"] == 0 and d["reused"] == 1
    assert batch(items=[mid, dict(item("a"), depends_on=["b"])])["status"] == "BLOCK"


@pytest.mark.parametrize("invalid", [["b"], ["a"], False, [None], [" "], ["d", "d"]])
def test_invalid_dependency_stays_local_and_is_repairable_from_snapshot(batch, invalid):
    a, b, c = item("a"), dict(item("b"), depends_on=["a"]), dict(item("c"), depends_on=["b"])
    others = [item(str(i)) for i in range(12)]
    before = batch(items=[c, b, a, *others])
    assert before["status"] == "ok"
    bad = batch(since_token=before["snapshot_token"], changes=[dict(a, depends_on=invalid)])
    assert bad["status"] == "partial" and bad["failed"] == 3 and bad["reused"] == len(others)
    assert {r["task_id"] for r in bad["rows"] if r["status"] == "BLOCK"} == {"a", "b", "c"}
    assert bad["solver_invocations"] == 0
    reason = next(r["reason"] for r in bad["rows"] if r["task_id"] == "a")
    assert reason == ("dependency_cycle_in_lineage" if invalid in (["a"], ["b"])
                      else "unique_dependency_ids_required")
    recovered = batch(since_token=bad["snapshot_token"], changes=[a])
    assert recovered["status"] == "ok" and recovered["reused"] == len(others)
    assert {r["task_id"] for r in recovered["rows"]} == {"a", "b", "c"}
    assert batch(since_token=recovered["snapshot_token"], changes=[])["recomputed"] == 0


def test_retry_only_selected_failure_and_dependencies(batch):
    first = dict(item("a"), gate_status="PENDING")
    unrelated = dict(item("unrelated"), gate_status="PENDING")
    child = dict(item("b"), depends_on=["a"])
    start = batch(items=[child, unrelated, first, item("unaffected")])
    assert start["failed"] == 3
    repaired = batch(
        since_token=start["snapshot_token"],
        changes=[item("a")],
        retry_ids=["a"],
        detail_ids=["b", "unrelated"],
    )
    assert repaired["status"] == "partial"
    assert repaired["failed"] == 1 and repaired["solver_invocations"] == 2
    assert repaired["reused"] == 2
    assert repaired["details"]["unrelated"]["status"] == "BLOCK"
    assert repaired["details"]["b"]["status"] == "ok"
    assert {row["task_id"] for row in repaired["rows"]} == {"a", "b"}
    assert (
        batch(since_token=repaired["snapshot_token"], changes=[], retry_ids=["b"])["status"]
        == "BLOCK"
    )


def test_checkpoint_survives_multiple_failed_retries(tmp_path, monkeypatch):
    import json
    import zlib

    from chem_compute_campaign.handoff_batch import replay

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    options = dict(batch_ref="resume", project_id="probe", source_ref="fixture", changes_only=True)
    parent = item("source")
    child = dict(
        task_id="fit",
        task_family="microkinetics",
        gate_status="PASS",
        depends_on=["source"],
        handoff=dict(model="fit_kinetics", document={"demo": "fixture", "n": 1}, max_forward_solves=1),
    )
    fail = False

    def solve(args):
        node = args["task"]
        if node["task_id"] == "fit":
            if fail:
                raise TimeoutError
            if "checkpoint" not in node["handoff"]:
                return dict(
                    status="partial",
                    caveats=["paused"],
                    required_followups=[dict(checkpoint={"step": 1})],
                )
            assert node["handoff"]["checkpoint"] == {"step": 1}
        return dict(status="ok", required_followups=[node["handoff"]])

    def run(**kw):
        return replay(options | kw, solve)

    originals = [item(f"other-{index}") for index in range(1079)]
    initial = run(items=[child, parent, *originals])
    token = initial["snapshot_token"]
    drifted = dict(child, handoff=dict(child["handoff"], document={"demo": "fixture", "n": True}))
    refused = run(since_token=token, changes=[drifted], resume_ids=["fit"])
    assert refused["rows"][0]["reason"] == "resume_checkpoint_document_changed"
    assert refused["solver_invocations"] == 0
    fail = True
    for _ in range(2):
        stalled = run(since_token=token, changes=[], resume_ids=["fit"])
        assert stalled["pending"] == 1 and stalled["reused"] == len(originals) + 1
        token = stalled["snapshot_token"]
    changed = run(since_token=token, changes=[item("source", 3.0)], resume_ids=["fit"])
    assert changed["failed"] == 1
    assert changed["rows"][-1]["reason"] == "resume_checkpoint_dependencies_changed"
    fail = False
    decode = zlib.decompress
    decoded = set()

    def observe(raw):
        data = decode(raw)
        table = json.loads(data)
        if "records" in table:
            decoded.add(table["id"])
        return data

    with monkeypatch.context() as patch:
        patch.setattr(zlib, "decompress", observe)
        restored = run(since_token=changed["snapshot_token"], changes=[parent], resume_ids=["fit"])
    assert restored["status"] == "ok" and restored["reused"] == len(originals)
    assert len(decoded) <= 2
    reference = run(items=[child, parent, *originals], since_token=restored["snapshot_token"])
    assert reference["snapshot_token"] == restored["snapshot_token"]


def test_bound_system_blocks_only_unrelated_component(batch):
    parent = dict(item("a"), system_ref="target")
    child = dict(item("b"), system_ref="target", depends_on=["a"])
    other = dict(item("c"), system_ref="target")
    original = batch(system_ref="target", items=[child, other, parent])
    alien = dict(parent, system_ref="other")
    mismatched = batch(system_ref="target", since_token=original["snapshot_token"], changes=[alien])
    assert mismatched["failed"] == 2 and mismatched["reused"] == 1
    assert mismatched["rows"][0]["reason"] == "batch_item_system_ref_mismatch"
    good = batch(system_ref="target", since_token=mismatched["snapshot_token"], changes=[parent])
    assert good["status"] == "ok" and good["recomputed"] == 2
    assert (
        batch(system_ref="other", since_token=original["snapshot_token"], changes=[])["status"]
        == "BLOCK"
    )


def test_isolation(batch, tmp_path, monkeypatch):
    import os

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path / "one"))
    token = batch(items=[item("a")])["snapshot_token"]
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path / "two"))
    assert batch(since_token=token, changes=[])["status"] == "BLOCK"
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path / "one"))
    if hasattr(os, "geteuid"):
        with monkeypatch.context() as patch:
            patch.setattr(os, "geteuid", lambda: -1)
            assert batch(since_token=token, changes=[])["status"] == "BLOCK"
    next(tmp_path.rglob(token + ".json")).chmod(0o644)
    assert batch(since_token=token, changes=[])["status"] == "BLOCK"
