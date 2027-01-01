import pytest
from _mcp_router_helpers import load_mcp_module


@pytest.fixture
def overview(tmp_path, monkeypatch):
    mod = load_mcp_module("project_status_overview")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    return mod, dict(target="default", project_root=str(tmp_path), remote_root="/calc")


def test_manifest_running_only_and_change_detection(overview, tmp_path, monkeypatch):
    mod, args = overview
    path = tmp_path / "receipts.tsv"
    path.write_text(
        "job_id\tworkdir\tstate\n" + "".join(f"{i}\ts/{i}\tRUNNING\n" for i in range(1, 1080))
    )
    args.update(status_scope="project", manifest_path="receipts.tsv")
    calls = []
    active = {"1"}

    def delegate(*, server, tool, arguments):
        calls.append((tool, arguments))
        if tool == "remote_slurm_queue":
            return dict(
                result=dict(
                    status="ok",
                    completeness="complete",
                    jobs=[
                        dict(
                            job_id=str(i),
                            workdir=f"/calc/s/{i}",
                            state="RUNNING" if str(i) in active else "PENDING",
                            dependency_status="none",
                            reason="Resources",
                        )
                        for i in range(1, 1079)
                    ],
                )
            )
        assert arguments["status_only"]
        assert set(arguments["workdirs"]) == {f"/calc/s/{i}" for i in active}
        assert set(arguments["job_ids"]) == active | {"1079"}
        return dict(result={"status": "completed"})

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", delegate)
    monkeypatch.setattr(
        mod,
        "_summary",
        lambda s, j, w: dict(
            job_id=j,
            workdir=w,
            identity="matched",
            status="completed" if j == "1079" else "running",
            progress_status="observed",
            progress={"ionic_steps": 4},
        ),
    )
    result = mod.project_status_overview(args)
    assert result["counts"] == {"pending": 1077, "running": 1, "completed": 1}
    assert result["total"] == 1079 and len(calls) == 2 and len(result["jobs"]) == 2
    assert result["can_promote_to_success"] is False
    assert not result.get("changes")
    saved = mod.project_status_overview(dict(args, max_age_seconds=60))
    assert saved["source"] == "cached" and len(calls) == 2
    page = mod.project_status_overview(
        dict(args, receipt_detail="full", page_token=result["page_token"], offset=2, limit=20)
    )
    assert page["next_offset"] == 22 and page["jobs"][0]["status"] == "pending" and len(calls) == 2
    active.add("2")
    delta = mod.project_status_overview(dict(args, changes_only=True))
    assert len(calls) == 4 and [j["job_id"] for j in delta["jobs"]] == ["2"]
    assert delta["counts"]["pending"] == 1076 and delta["changes"] == {"pending->running": 1}
    stale = mod.project_status_overview(dict(args, page_token=result["page_token"], offset=2))
    assert stale["status"] == "ok" and stale["counts"] == result["counts"] and len(calls) == 4


def test_task_selection_is_scoped_and_preserves_unknowns(overview, monkeypatch):
    mod, args = overview

    def selected(query):
        assert query["engine"] == "vasp"
        record = dict(
            project_root=query["project_root"],
            task_id="a",
            job_ids=["8"],
            context={"remote_workdir": "/calc/run", "target": "default", "remote_root": "/calc"},
        )
        uncertain = dict(record, task_id="b", job_ids=["9"], submission_uncertain=True)
        return [{"a": record, "b": uncertain}.get(task) for task in query["task_ids"]]

    monkeypatch.setattr(mod, "selected_latest_tasks", selected)
    result = mod.project_status_overview(dict(args, task_ids=["a", "b"], execute=False))
    assert (
        result["status"] == "planned" and result["total"] == 1 and result["skipped_tasks"] == ["b"]
    )
    result = mod.project_status_overview(dict(args, task_ids=["a"], target="other", execute=False))
    assert result["status"] == "blocked"


@pytest.mark.parametrize("index,identity", [(0, "matched"), (1, "mismatch"), (None, "mismatch")])
def test_array_controller_directory_requires_matching_saved_index(overview, monkeypatch, index, identity):
    mod, args = overview
    record = dict(project_root=args["project_root"], task_id="H2-sp", job_ids=["731_0"], context={
        "engine": "vasp", "target": "default", "remote_workdir": "/calc/H2",
        "remote_root": "/calc", "scheduler_workdir": "/calc/controller", "array_task_index": index,
    })
    monkeypatch.setattr(mod, "selected_latest_tasks", lambda _: [record])
    def observe(**request):
        from servers.remote_monitor_snapshot import _exclude_unverified_outputs

        assert request["arguments"]["workdirs"] == ["/calc/H2"]
        lookup = {"731_0": {"JobId": "731_0", "WorkDir": "/calc/controller",
                            "JobState": "COMPLETED", "StartTime": "2026-01-01T00:00:00", "ExitCode": "0:0"}}
        task = {"workdir": "/calc/H2", "resolved_workdir": "/calc/H2", "files": {
            name: {"path_status": "observed", "resolved_path": "/calc/H2/" + name, "mtime_epoch_seconds": mtime}
            for name, mtime in (("OUTCAR", 1767225610), ("OSZICAR", 1767225590))
        }}
        _exclude_unverified_outputs([task], lookup)
        assert "OSZICAR" in task["excluded_outputs"]
        assert ("OUTCAR" not in task["excluded_outputs"]) == (index == 0)
        return {"result": {"status": "completed", "jobs": {"lookup_by_job": lookup},
                           "transport_receipt": {"status": "fixture"}}}

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", observe)
    result = mod.project_status_overview(dict(args, task_ids=["H2-sp"], execute=True))
    assert result["jobs"][0]["identity"] == identity, result
    assert result["jobs"][0]["workdir"] == "/calc/H2"
    from servers.remote_monitor_snapshot import ARRAY_DIRECTORIES

    assert ARRAY_DIRECTORIES.get() is None


def test_unavailable_queue_does_not_trigger_mass_directory_queries(overview, monkeypatch):
    mod, args = overview
    tools = []

    def delegate(**kwargs):
        tools.append(kwargs["tool"])
        return {"result": None, "error": {"code": "timed_out"}}

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", delegate)
    result = mod.project_status_overview(
        dict(args, expected_jobs={str(i): str(i) for i in range(1079)})
    )
    assert tools == ["remote_slurm_queue"]
    assert result["status"] == "partial" and result["counts"] == {"unknown": 1079}
    assert "timed_out" in result["issues"]
    assert result["pending_recheck_count"] == 1079 and result["retry_after_seconds"] == 1

    def recovered(**kwargs):
        tools.append(kwargs["tool"])
        return dict(result=_pending(1079))

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", recovered)
    resumed = mod.project_status_overview(
        dict(
            args,
            expected_jobs={str(i): str(i) for i in range(1079)},
            changes_only=True,
            since_token=result["resume_token"],
            max_age_seconds=60,
            limit=1,
        )
    )
    assert tools == ["remote_slurm_queue", "remote_slurm_queue"]
    assert resumed["source"] == "resumed" and resumed["counts"] == {"pending": 1079}
    assert resumed["changes"] == {"observation_restored": 1079}
    assert resumed["jobs"][0]["observed_at"] >= result["observed_at"]


def test_manifest_replacement_with_same_size_and_mtime_invalidates_warm_read(overview, monkeypatch):
    import os
    from pathlib import Path

    mod, args = overview
    project = Path(args["project_root"])
    manifest = project / "receipts.tsv"
    manifest.write_text("job_id\tworkdir\n1\told\n")
    args.update(status_scope="project", manifest_path=manifest.name, receipt_detail="full")
    calls = []

    def snapshot(*, arguments, **kwargs):
        assert arguments["job_ids"] == ["1"]
        calls.append(1)
        return {"result": {"status": "ok"}}

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", snapshot)
    monkeypatch.setattr(
        mod,
        "_summary",
        lambda _, job, workdir: dict(
            job_id=job,
            workdir=workdir,
            status="pending",
            identity="matched",
        ),
    )
    previous = mod.project_status_overview(args)
    assert previous["jobs"][0]["workdir"] == "/calc/old"
    assert mod.project_status_overview(dict(args, max_age_seconds=60))["reads"] == 0
    before_cache = mod._manifest_bindings.cache_info()
    refreshed = mod.project_status_overview(args)
    assert refreshed["source"] == "live" and refreshed["reads"] == 1
    assert mod._manifest_bindings.cache_info().hits == before_cache.hits + 1
    when = manifest.stat()
    replacement = manifest.with_suffix(".new")
    replacement.write_text("job_id\tworkdir\n1\tnew\n")
    os.utime(replacement, ns=(when.st_atime_ns, when.st_mtime_ns))
    replacement.replace(manifest)
    current = mod.project_status_overview(dict(args, max_age_seconds=60))
    assert current["source"] == "live" and len(calls) == 3
    assert current["jobs"][0]["workdir"] == "/calc/new"
    assert current["changes"] == {"binding_replaced": 1}


def test_lost_transport_keeps_dated_baseline_separate_from_live_state(overview, monkeypatch):
    mod, args = overview
    args.update(expected_jobs={str(i): str(i) for i in range(33)})
    replies = iter(
        [
            dict(
                status="ok",
                completeness="complete",
                jobs=[
                    dict(job_id=str(i), workdir=f"/calc/{i}", state="PENDING") for i in range(33)
                ],
            ),
            dict(status="remote_unreachable"),
            dict(status="remote_unreachable"),
        ]
    )
    monkeypatch.setattr(mod, "lifecycle_delegate_tool", lambda **kw: dict(result=next(replies)))
    original = mod.project_status_overview(args)
    for _ in range(2):
        later = mod.project_status_overview(dict(args, changes_only=True))
        assert later["counts"] == {"unknown": 33}
        assert later["last_complete"] == {
            "observed_at": original["observed_at"],
            "counts": {"pending": 33},
        }
        assert not any("->" in k for k in later["changes"])
        assert "remote_slurm_queue_remote_unreachable" in later["issues"]


def test_bad_or_mismatched_binding_and_preview(overview, monkeypatch):
    mod, args = overview
    calls = []
    monkeypatch.setattr(mod, "lifecycle_delegate_tool", lambda **kw: calls.append(kw))
    for jobs in ({"1": "/else/x"}, {"2": "/calc/../root"}, {"1;": "sub"}, {"1": "a", "2": "a"}):
        assert mod.project_status_overview(dict(args, expected_jobs=jobs))["status"] == "blocked"
    assert (
        mod.project_status_overview(dict(args, expected_jobs={"1": "x"}, execute=False))["status"]
        == "planned"
    )
    assert not calls


def test_missing_identity_or_accounting_never_means_completed(overview, monkeypatch):
    mod, args = overview
    args.update(expected_jobs={str(i): f"/calc/{i}" for i in range(33)})

    def delegate(*, server, tool, arguments):
        if tool == "remote_slurm_queue":
            return dict(
                result=dict(
                    status="partial",
                    completeness="partial",
                    jobs=[dict(job_id="1", workdir="/calc/WRONG", state="RUNNING")],
                )
            )
        assert "1" not in arguments["job_ids"]
        return dict(result=None, error={"code": "timeout"})

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", delegate)
    result = mod.project_status_overview(args)
    assert result["status"] == "partial" and result["counts"] == {"unknown": 33}
    assert result["jobs"][1]["status"] == "unknown"
    assert next(j for j in result["jobs"] if j["job_id"] == "1")["identity"] == "mismatch"
    assert result["issues"]


def test_monitor_reads_hash_checked_snapshot_and_heartbeat_without_ssh(overview, monkeypatch):
    mod, args = overview
    args.pop("target")
    args.update(anomaly_reasons=["monitor_unhealthy"])
    calls = []

    def monitor(query, *, read_only):
        assert read_only
        calls.append(query["action"])
        if query["action"] == "status":
            return dict(
                status="ok",
                worker_heartbeat={"status": "overdue"},
                monitor={
                    "status": "active",
                    "project_root": query["project_root"],
                    "settings": dict(
                        target="default", remote_root="/calc", job_ids=["2"], workdirs=["/calc/2"]
                    ),
                },
                latest_snapshot_ref="chem-monitor://x/latest",
            )
        assert query["snapshot_ref"] == "chem-monitor://x/latest"
        return dict(
            status="ok",
            snapshot={
                "observed_at": "2026-01-01T01:00:00Z",
                "target": "default",
                "jobs": {"lookup_by_job": {"2": {"WorkDir": "/calc/2"}}},
            },
        )

    monkeypatch.setattr(mod, "background_monitor_control", monitor)
    monkeypatch.setattr(
        mod, "_summary", lambda s, j, w: dict(job_id=j, status="running", identity="matched")
    )
    result = mod.project_status_overview(dict(args, monitor_id="x"))
    assert calls == ["status", "snapshot"]
    assert result["worker_heartbeat"]["status"] == "overdue" and result["counts"] == {"running": 1}
    assert result["source"] == "monitor" and result["age_seconds"] > 0
    assert result["selected_count"] == 1
    assert "monitor_unhealthy" in result["jobs"][0]["anomaly_reasons"]


def test_monitor_overview_cannot_update_or_publish_stale_state(overview, monkeypatch, tmp_path):
    mod, args = overview
    control = load_mcp_module("project_monitor_control")
    values = load_mcp_module("project_monitor_values")
    monkeypatch.setattr(control, "_monitor_directory", lambda *_: tmp_path)
    delivery = load_mcp_module("project_monitor_delivery")

    def forbidden(*args, **kwargs):
        pytest.fail("read-only monitor overview attempted a write, delivery or remote call")

    # Reading receipts may update the in-memory projection, never the monitor or transport.
    monkeypatch.setattr(control, "_refresh_worker_state", forbidden)
    monkeypatch.setattr(control, "_atomic_json", forbidden)
    monkeypatch.setattr(delivery.monitor_storage, "write", forbidden)
    for name in ("send_direct", "offer_to_reply", "_queue", "_append_wakeup_receipt"):
        monkeypatch.setattr(delivery, name, forbidden)
    monkeypatch.setattr(mod, "lifecycle_delegate_tool", forbidden)
    args.pop("target")
    args.update(monitor_id="example")
    snapshot = dict(target="site", observed_at=values._utc_now(), jobs={})
    state = dict(
        schema_version=values.MONITOR_SCHEMA,
        monitor_id="example",
        project_root=str(tmp_path),
        status="running",
        last_snapshot_sha256=mod._hash(snapshot),
        settings=dict(target="site", remote_root="/calc", job_ids=["123"], workdirs=["/calc/a"]),
    )
    (tmp_path / "state.json").write_bytes(values._json_bytes(state))
    path = tmp_path / "latest_snapshot.json"
    path.write_bytes(values._json_bytes(snapshot))
    (tmp_path / "wakeup_receipts.jsonl").write_bytes(
        values._json_bytes(dict(batch_id="batch", status="queued", event_ids=["pending"]))
    )

    def files():
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.rglob("*") if p.is_file()}

    def preview(query):
        original = files()
        result = mod.project_status_overview(query)
        assert files() == original
        return result

    result = preview(args)
    assert result["counts"] == {"unknown": 1} and result["source"] == "monitor"
    assert preview(dict(args, project_root=str(tmp_path.parent)))[
        "blockers"
    ] == ["monitor_project_mismatch"]
    # A second worker can commit a valid snapshot between the two reads.
    # Binding that new sample to the first read's old membership is unsafe.
    before = control.background_monitor_control

    def concurrent_read(query, **kwargs):
        assert kwargs["read_only"] is True
        result = before(query, **kwargs)
        if query["action"] == "status":
            assert result["monitor"]["queued_count"] == 1
            result["monitor"]["last_snapshot_sha256"] = "a" * 64
        return result

    with monkeypatch.context() as local:
        local.setattr(mod, "background_monitor_control", concurrent_read)
        assert preview(args)["blockers"] == ["monitor_snapshot_changed_during_read"]
    path.write_bytes(values._json_bytes(dict(snapshot, target="other")))
    assert preview(args)["blockers"] == ["monitor_snapshot_hash_mismatch"]


def test_changes_ignore_clock_and_retry_incomplete_progress(overview, monkeypatch):
    mod, args = overview
    args.update(expected_jobs={"1": "/calc/a"})
    steps = iter((1, 1, 2, None, 3))
    monkeypatch.setattr(
        mod, "lifecycle_delegate_tool", lambda **kw: {"result": {"status": "completed"}}
    )

    def summary(s, j, w):
        step = next(steps)
        return dict(
            job_id=j,
            status="running",
            identity="matched",
            progress_status="observed" if step else "unavailable",
            progress=dict(ionic_steps=step, remaining_walltime_seconds=clock.pop()),
        )

    clock = list(range(5))
    monkeypatch.setattr(mod, "_summary", summary)
    mod.project_status_overview(args)
    assert not mod.project_status_overview(dict(args, changes_only=True))["jobs"]
    assert mod.project_status_overview(dict(args, changes_only=True))["changes"] == {"updated": 1}
    assert mod.project_status_overview(args)["status"] == "partial"
    assert mod.project_status_overview(dict(args, max_age_seconds=90))["source"] == "live"


def test_failed_followup_keeps_queue_evidence(overview, monkeypatch):
    mod, args = overview
    args.update(expected_jobs={str(i): str(i) for i in range(33)})

    def query(tool, **kw):
        if tool == "remote_slurm_queue":
            return dict(
                result=dict(
                    status="ok",
                    completeness="complete",
                    jobs=[
                        dict(job_id=str(i), state="RUNNING", workdir=f"/calc/{i}")
                        for i in range(33)
                    ],
                )
            )
        return {"result": {"status": "failed"}}

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", query)
    result = mod.project_status_overview(args)
    assert result["counts"] == {"running": 33} and result["progress_unavailable"] == 33
    assert result["reads"] == 3 and result["status"] == "partial"


def _pending(count=33):
    return dict(
        status="ok",
        completeness="complete",
        jobs=[
            dict(job_id=str(i), workdir=f"/calc/{i}", state="PENDING", reason="Resources")
            for i in range(count)
        ],
    )


def test_live_partition_change_survives_matching_progress_probe(overview, monkeypatch):
    mod, args = overview
    args.update(expected_jobs={str(i): str(i) for i in range(36)})
    queue = _pending(36)
    first = queue["jobs"][9]
    first.update(state="RUNNING", partition="cpu")
    detail = dict(JobId="9", JobState="RUNNING", WorkDir="/calc/9")
    current = dict(first, partition=None)

    def delegate(*, server, tool, arguments):
        if tool == "remote_slurm_queue":
            return {"result": queue}
        assert tool == "remote_vasp_monitor_snapshot" and arguments["job_ids"] == ["9"]
        return {
            "result": dict(
                status="ok",
                transport_receipt={"status": "fixture"},
                jobs={"lookup_by_job": {"9": detail}},
                queue=dict(completeness="complete", jobs=[current]),
            )
        }

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", delegate)
    read = mod.project_status_overview
    read(args)
    assert read(dict(args, changes_only=True))["changes"] == {}
    first["partition"] = "long"
    delta = read(dict(args, changes_only=True))
    assert delta["changes"] == {"updated": 1}
    (row,) = delta["jobs"]
    assert row["job_id"] == "9" and row["partition"] == "long"
    assert row["partition_source"] == "slurm_queue" and row["scheduler_source"] == "slurm_snapshot"
    assert "partition" not in row.get("resources", {})
    # A detail-only retry must not copy the previous observation's queue partition.
    resumed = read(dict(args, since_token=delta["resume_token"], max_age_seconds=60))
    assert resumed["reads"] == 1 and resumed["source"] == "resumed"
    assert not resumed["jobs"][0].get("partition")
    detail["Partition"] = "exact"
    row = read(args)["jobs"][0]
    assert row["resources"]["partition"] == "exact" and not row.get("partition_source")
    detail.pop("Partition")

    def check_no_fallback():
        result = read(dict(args, receipt_detail="full"))
        row = next(job for job in result["jobs"] if job["job_id"] == "9")
        assert not row.get("partition") and not row.get("partition_source")

    first["partition"] = None
    check_no_fallback()
    first["partition"] = "cpu"
    detail["JobState"] = current["state"] = "PENDING"
    check_no_fallback()
    detail["JobState"] = current["state"] = "RUNNING"
    detail["WorkDir"] = "/calc/other"
    check_no_fallback()
    detail.update(WorkDir="/calc/9", JobId="99")
    check_no_fallback()


def test_short_observation_cursor_checks_scope_and_reuses_only_the_selector(overview, monkeypatch):
    import json

    mod, args = overview
    queue = _pending(1079)
    calls = []

    def fetch(**kw):
        calls.append(kw["tool"])
        return dict(result=queue)

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", fetch)
    query = dict(args, expected_jobs={str(i): str(i) for i in range(1079)}, include_progress=False)
    first = mod.project_status_overview(query)
    request = first["next_observation"]["arguments"]
    assert len(json.dumps(request)) < 512 and "expected_jobs" not in request
    calls.clear()
    for override in ({"project_root": args["project_root"] + "x"}, {"expected_jobs": {"1": "1"}},
                     {"target": "different"}, {"execution_mode": "controlled"},
                     {"since_cursor": "1" * 64 + "." + first["page_token"]}):
        assert mod.project_status_overview(dict(request, **override))["status"] == "blocked"
    assert mod.project_status_overview(dict(request, execute=False))["status"] == "planned"
    assert not calls
    queue["jobs"][1078].update(state="RUNNING", reason="node")
    changed = mod.project_status_overview(request)
    assert changed["changes"] == {"pending->running": 1}
    assert [row["job_id"] for row in changed["jobs"]] == ["1078"]
    assert calls == ["remote_slurm_queue"]
    assert mod.project_status_overview(request)["status"] == "blocked"
    unchanged = mod.project_status_overview(dict(query, since_token=changed["page_token"], max_age_seconds=90))
    assert unchanged["jobs"] == [] and unchanged["reads"] == 0
    explicit = dict(query, since_token=changed["page_token"], changes_only=False)
    assert mod.project_status_overview(explicit)["status"] == "blocked"


def test_single_task_incremental_status_uses_overview_only_when_requested(overview, monkeypatch):
    mod, args = overview
    facade = load_mcp_module("mcp_project_observation")
    monkeypatch.setattr(mod, "project_status_overview", lambda call: {"overview": call})
    monkeypatch.setattr(facade, "_tracked_project_status", lambda call: {"tracked": call})
    query = dict(args, task_id="A")
    assert facade.chem_compute_project_status(query)["tracked"]["task_id"] == "A"
    params = dict(query, since_token="a" * 64)
    subset = facade.chem_compute_project_status(params)["overview"]
    assert subset["task_ids"] == ["A"] and "task_id" not in subset
    assert "task_id" in params and "task_ids" not in params
    mixed = dict(params, task_ids=["B"])
    assert facade.chem_compute_project_status(mixed)["overview"] == mixed


def test_token_check_and_delta_pagination_are_bound_to_observation(overview, monkeypatch):
    mod, args = overview
    queue = _pending(1079)
    args.update(expected_jobs={str(i): str(i) for i in range(1079)}, include_progress=False)
    calls = []

    def fetch(**kw):
        calls.append(kw["arguments"])
        return dict(result=queue)

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", fetch)
    first = mod.project_status_overview(args)
    delta = dict(args, changes_only=True, since_token=first["page_token"], limit=1)
    unchanged = mod.project_status_overview(dict(delta, max_age_seconds=90))
    assert unchanged["source"] == "cached" and unchanged["jobs"] == []
    assert unchanged["reads"] == 0 and unchanged["changes"] == {}
    for i in (16, 100):
        queue["jobs"][i].update(state="RUNNING", reason="node")
    second = mod.project_status_overview(delta)
    assert second["changes"] == {"pending->running": 2}
    assert second["jobs"][0]["job_id"] == "16"
    page = mod.project_status_overview(dict(delta, page_token=second["page_token"], offset=1))
    assert page["jobs"][0]["job_id"] == "100"
    cached = mod.project_status_overview(
        dict(delta, max_age_seconds=90, since_token=second["page_token"])
    )
    assert cached["jobs"] == [] and cached["changes"] == {}
    independent = mod.project_status_overview(dict(delta, max_age_seconds=90))
    assert independent["source"] == "cached" and independent["reads"] == 0
    assert independent["changes"] == second["changes"] and independent["jobs"] == second["jobs"]
    assert mod.project_status_overview(delta)["status"] == "blocked"
    assert mod.project_status_overview(dict(delta, target="elsewhere"))["status"] == "blocked"
    assert len(calls) == 2


@pytest.mark.parametrize("count", [1079, 10001])
def test_postgres_project_status_changes_and_revocation(overview, monkeypatch, count):
    import hashlib
    import json
    import os
    from datetime import UTC, datetime
    from pathlib import Path
    from time import monotonic
    from urllib.parse import urlsplit
    from uuid import uuid4

    from chem_compute_ops.postgresql_durable_state_store import PostgresqlDurableStateStore
    from psycopg import connect, sql

    dsn = os.environ.get("CHEM_COMPUTE_TEST_DURABLE_STATE_DSN")
    if not dsn:
        pytest.skip("requires the dedicated Chem Compute test database")
    destination = urlsplit(dsn)
    assert (destination.hostname, destination.port, destination.path) == (
        "localhost",
        54329,
        "/chem_compute_test",
    )
    schema = "test_status_" + uuid4().hex[:12]
    PostgresqlDurableStateStore(dsn=dsn, schema=schema)
    monkeypatch.setenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", dsn)
    monkeypatch.setenv("CHEM_COMPUTE_TASK_AUTHORITY_SCHEMA", schema)
    mod, args = overview
    args.update(
        target="offline-fixture",
        status_scope="project",
        include_progress=False,
        anomalies_only=True,
        limit=2,
    )
    project = str(Path(args["project_root"]).resolve())
    prefix = hashlib.sha256(project.encode()).hexdigest()
    table = sql.Identifier(schema, "durable_state_records")
    queue = _pending(count)
    reads, authority_pages, encodes = [], [], []
    read_page = mod.read_task_authority_page
    write_snapshot = mod._write_saved

    def measure_page(*args, **kwargs):
        begin = monotonic()
        result = read_page(*args, **kwargs)
        authority_pages.append(monotonic() - begin)
        return result

    def scheduler(*, tool, **kwargs):
        assert tool == "remote_slurm_queue"
        reads.append(tool)
        return dict(result=queue)

    def measure_snapshot(*args, **kwargs):
        begin = monotonic()
        token = write_snapshot(*args, **kwargs)
        encodes.append(monotonic() - begin)
        return token

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", scheduler)
    monkeypatch.setattr(mod, "read_task_authority_page", measure_page)
    monkeypatch.setattr(mod, "_write_saved", measure_snapshot)
    try:

        def entries():
            stamp = datetime.now(UTC).isoformat()
            for index in range(count):
                task = f"t{index}"
                payload = dict(
                    task_id=task,
                    engine="vasp",
                    record=dict(
                        task_id=task,
                        project_root=project,
                        job_ids=[str(index)],
                        context=dict(
                            engine="vasp",
                            target=args["target"],
                            remote_root="/calc",
                            remote_workdir=f"/calc/{index}",
                        ),
                    ),
                )
                body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
                yield (
                    "daily_task",
                    f"{prefix}:{task}",
                    "chem_compute.task-authority.v1",
                    1,
                    body,
                    hashlib.sha256(body.encode()).hexdigest(),
                    stamp,
                )

        with connect(dsn) as connection, connection.cursor() as cursor:
            cursor.executemany(
                sql.SQL("insert into {} values (%s,%s,%s,%s,%s,%s,%s)").format(table), entries()
            )

        def status(label, **arguments):
            authority_pages.clear()
            encodes.clear()
            begin = monotonic()
            result = mod.project_status_overview(dict(args, **arguments))
            print(
                count,
                label,
                len(authority_pages),
                round(sum(authority_pages), 3),
                round(sum(encodes), 3),
                round(monotonic() - begin, 3),
                len(json.dumps(result).encode()),
            )
            return result

        cold = status("postgres_cold")
        assert cold["status"] == "ok", cold.get("blockers")
        assert cold["counts"] == {"pending": count}, cold
        assert cold["reads"] == 1 and len(authority_pages) == (count + 998) // 999
        empty = status(
            "postgres_no_change",
            changes_only=True,
            since_token=cold["page_token"],
            max_age_seconds=120,
        )
        assert empty["changes"] == {} and not empty["jobs"] and empty["reads"] == 0
        queue["jobs"][3].update(reason="DependencyNeverSatisfied", dependency_status="present")
        changed = status("postgres_one_change", changes_only=True, since_token=cold["page_token"])
        assert changed["jobs"][0]["anomaly_reasons"] == ["dependency_unsatisfied"]
        assert changed["changes"] == {"updated": 1}
        queue["jobs"][4].update(reason="DependencyNeverSatisfied", dependency_status="present")
        page = status(
            "postgres_page",
            page_token=changed["page_token"],
            limit=1,
            changes_only=True,
            since_token=cold["page_token"],
        )
        assert page["jobs"][0]["task_id"] == "t3" and page["reads"] == 0 and not authority_pages
        queue["jobs"][3].update(reason="Resources", dependency_status="none")
        cleared = status("postgres_clear", changes_only=True, since_token=changed["page_token"])
        cleared_t3 = next(row for row in cleared["jobs"] if row["task_id"] == "t3")
        assert cleared_t3["cleared_anomaly_reasons"] == ["dependency_unsatisfied"]
        with connect(dsn) as connection:
            connection.execute(
                sql.SQL("delete from {} where entity_id = %s").format(table), (f"{prefix}:t3",)
            )
            # The reader sees the last committed binding while the deletion is open.
            assert status("postgres_uncommitted", max_age_seconds=120)["total"] == count
        final = status(
            "postgres_revoked",
            changes_only=True,
            since_token=cleared["page_token"],
            anomalies_only=False,
            max_age_seconds=120,
        )
        assert final["changes"] == {"removed": 1} and final["total"] == count - 1
        assert final["jobs"][0]["task_id"] == "t3"
        assert len(reads) == 4
        if count == 1079:
            from _mcp_test_helpers import call_mcp_tool, skill_example

            project_path = Path(project)
            (project_path / "case.json").write_text(
                json.dumps({"count": count, "all_pending": True})
            )
            source_args = skill_example(
                "chem-real-compute-orchestration",
                "chem_compute_project_status",
                case="project_cursor",
            )
            source_args.update(project_root=project, remote_root="/calc", target="offline-fixture")
            with _source_status_server(
                project_path, project_path / "source-evidence", task_dsn=dsn
            ) as process:
                tool = "chem_compute_project_status"
                assert (
                    call_mcp_tool(process, "chem_compute_list_servers", {"compact": True})["status"]
                    == "ok"
                )
                properties = call_mcp_tool(
                    process,
                    "chem_compute_list_tools",
                    {
                        "server": "compute",
                        "tool": tool,
                        "detail": "full",
                    },
                )["tools"][0]["inputSchema"]["properties"]
                assert source_args.keys() <= properties.keys()
                fresh = call_mcp_tool(process, tool, source_args)
                assert fresh["counts"] == final["counts"] == {"pending": count - 1}
                page = call_mcp_tool(
                    process,
                    tool,
                    {
                        "project_root": project,
                        "page_cursor": fresh["next_page_cursor"],
                    },
                )
                assert page["reads"] == 0
                assert [row["task_id"] for row in page["jobs"]] == ["t2", "t4"]
        with connect(dsn) as connection:
            connection.execute(
                sql.SQL("update {} set payload_sha256 = %s where entity_id = %s").format(table),
                ("f" * 64, f"{prefix}:t4"),
            )
        corrupt = status("postgres_corrupt", max_age_seconds=120)
        assert corrupt["blockers"] == ["durable state record integrity check failed"]
        assert len(reads) == 4
    finally:
        with connect(dsn) as connection:
            connection.execute(sql.SQL("drop schema {} cascade").format(sql.Identifier(schema)))


def test_timeout_fallback_is_dated_opt_in_and_does_not_overwrite_baseline(overview, monkeypatch):
    mod, args = overview
    args.update(expected_jobs={str(i): str(i) for i in range(33)}, timeout_seconds=2)
    replies = iter(
        [
            _pending(),
            dict(status="remote_unreachable"),
            dict(status="remote_unreachable"),
            dict(status="permission_denied"),
        ]
    )

    def fetch(**kw):
        assert 0 < kw["arguments"]["timeout_seconds"] <= 2
        return dict(result=next(replies))

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", fetch)
    baseline = mod.project_status_overview(args)
    for _ in range(2):
        fallback = mod.project_status_overview(dict(args, stale_if_error_seconds=60))
        assert fallback["status"] == "partial" and fallback["source"] == "stale"
        assert fallback["observed_at"] == baseline["observed_at"]
        assert fallback["age_seconds"] >= 0 and fallback["freshness"] == "historical"
        assert fallback["counts"] == {"pending": 33} and fallback["reads"] == 1
        assert "remote_slurm_queue_remote_unreachable" in fallback["issues"]
        assert not fallback["can_promote_to_success"] and fallback["execution_performed"]
    denied = mod.project_status_overview(dict(args, stale_if_error_seconds=60))
    assert denied["counts"] == {"unknown": 33}
    assert denied["source"] != "stale"


@pytest.mark.parametrize("exception", [TimeoutError, ConnectionResetError])
def test_interrupted_status_refresh_does_not_drop_baseline(overview, monkeypatch, exception):
    mod, args = overview
    args.update(expected_jobs={str(i): str(i) for i in range(33)})
    monkeypatch.setattr(mod, "lifecycle_delegate_tool", lambda **kw: dict(result=_pending()))
    first = mod.project_status_overview(args)

    def interrupt(**kw):
        raise exception

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", interrupt)
    result = mod.project_status_overview(
        dict(args, changes_only=True, since_token=first["page_token"], stale_if_error_seconds=90)
    )
    assert result["source"] == "stale" and result["status"] == "partial"
    assert result["changes_unavailable"] and not result["jobs"]
    assert result["page_token"] == first["page_token"] and result["reads"] == 1


def test_single_snapshot_timeout_respects_stale_deadline(overview, monkeypatch):
    mod, args = overview
    args.update(expected_jobs={"1": "1"}, stale_if_error_seconds=60)
    replies = iter(
        [
            dict(status="ok"),
            dict(status="failed", deadline_exceeded=True),
            dict(status="failed", deadline_exceeded=True),
        ]
    )
    monkeypatch.setattr(mod, "lifecycle_delegate_tool", lambda **kw: dict(result=next(replies)))
    monkeypatch.setattr(
        mod,
        "_summary",
        lambda snapshot, job, path: dict(
            job_id=job, workdir=path, status="pending", identity="matched"
        ),
    )
    assert mod.project_status_overview(args)["status"] == "ok"
    assert mod.project_status_overview(args)["source"] == "stale"
    monkeypatch.setattr(mod, "_age", lambda stamp: 61.0)
    expired = mod.project_status_overview(args)
    assert expired["source"] == "live" and expired["counts"] == {"unknown": 1}
    assert expired["status"] == "partial" and expired["reads"] == 1


def test_concurrent_refresh_is_nonblocking_and_scoped(overview, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    mod, args = overview
    args.update(expected_jobs={str(i): str(i) for i in range(33)})
    entered, release = threading.Event(), threading.Event()
    calls = []

    def fetch(**kw):
        calls.append(kw["arguments"]["target"])
        if len(calls) == 2:
            entered.set()
            assert release.wait(5)
        return dict(result=_pending())

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", fetch)
    mod.project_status_overview(args)
    with ThreadPoolExecutor(max_workers=1) as pool:
        live = pool.submit(mod.project_status_overview, args)
        try:
            assert entered.wait(3)
            cached = mod.project_status_overview(dict(args, stale_if_error_seconds=60))
            assert cached["source"] == "stale" and cached["reads"] == 0
            assert "refresh_in_progress" in cached["issues"]
            waiting = mod.project_status_overview(args)
            assert waiting["status"] == "partial" and waiting["counts"] == {"unknown": 33}
            assert waiting["reads"] == 0 and "refresh_in_progress" in waiting["issues"]
            assert mod.project_status_overview(dict(args, target="different"))["source"] == "live"
            assert len(calls) == 3
        finally:
            release.set()
        assert live.result()["status"] == "ok"


def test_status_skill_reads_monitor_evidence_and_recovers_after_corruption(
    overview, tmp_path, monkeypatch
):
    from datetime import UTC, datetime, timedelta

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    mod, _ = overview
    values = load_mcp_module("project_monitor_values")
    tool = "chem_compute_project_status"
    args = skill_example("chem-real-compute-orchestration", tool, case="saved_status_overview")
    args["project_root"] = str(tmp_path)
    evidence_root = tmp_path / "evidence"
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    config = load_mcp_module("project_monitor_config")
    storage = load_mcp_module("monitor_storage")
    monitor = config._monitor_directory(args, args["monitor_id"])
    monitor.mkdir(parents=True, exist_ok=True)
    observed = datetime.now(UTC) - timedelta(minutes=5)
    started = observed - timedelta(minutes=5)
    path = "/calc/a"
    snapshot = dict(
        status="ok",
        observed_at=observed.isoformat(),
        target="fixture",
        queue={
            "completeness": "complete",
            "jobs": [dict(job_id="101", state="RUNNING", workdir=path)],
        },
        jobs={
            "lookup_by_job": {
                "101": dict(
                    JobId="101", JobState="RUNNING", WorkDir=path, StartTime=started.isoformat()
                )
            }
        },
        transport_receipt={"status": "fixture", "execution_location": "fixture"},
        progress=[
            dict(
                workdir=path,
                resolved_workdir=path,
                path_status="observed",
                recent_outcar_forces="\n".join(
                    f" FORCES: max atom, RMS {force} 0.001"
                    for force in (0.12, 0.09, 0.07, 0.06, 0.04)
                ),
            )
        ],
        convergence_evidence={
            path: dict(
                schema="chem.compute.vasp.monitor-convergence.v1",
                status="observed",
                workdir=path,
                outcar_mtime=observed.timestamp(),
                outcar_sha256="a" * 64,
                input_texts={"INCAR": "IBRION=2; NSW=100; EDIFF=1e-6; EDIFFG=-0.025"},
                forces=dict(
                    active_max_force_ev_per_ang=0.0375,
                    complete_force_blocks=12,
                    latest_force_block_complete=True,
                ),
                electronic=dict(cycles=12, last_cycle_converged=True),
            )
        },
    )
    state = dict(
        schema_version=values.MONITOR_SCHEMA,
        monitor_id=args["monitor_id"],
        project_root=str(tmp_path.resolve()),
        status="running",
        last_snapshot_sha256=mod._hash(snapshot),
        settings=dict(
            target="fixture", remote_root="/calc", workdirs=[path], job_ids=["101"], poll_seconds=30
        ),
    )
    history = monitor / "latest_snapshot.json"
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence_root),
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        },
    )
    try:
        initialize_mcp(process)
        # Initialization may race the asynchronous startup scan. Publish the
        # live fixture's PID first so recovery never restarts this monitor.
        for name, payload in (
            ("process.json", {"pid": process.pid}),
            (
                "heartbeat.json",
                {"monitor_id": args["monitor_id"], "pid": process.pid, "heartbeat_at": observed.isoformat()},
            ),
            (history.name, snapshot),
            ("state.json", state),
        ):
            storage.write(monitor, name, payload)
        assert (
            call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 1)["status"]
            == "ok"
        )
        schema = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            {
                "server": "chem-compute",
                "tool": tool,
                "detail": "full",
            },
            2,
        )["tools"][0]
        assert schema["annotations"]["readOnlyHint"] is True
        assert {"monitor_id", "since_token", "page_token"} <= schema["inputSchema"][
            "properties"
        ].keys()
        report = call_mcp_tool(process, tool, args, 3)
        assert report["status"] == "partial", report.get("blockers")
        assert report["source"] == "monitor" and report["freshness"] == "historical"
        assert report["age_seconds"] >= 299 and report["worker_heartbeat"]["status"] == "overdue"
        assert report["snapshot_sha256"] == state["last_snapshot_sha256"]
        assert not report["scientific_qualification_passed"] and not report["execution_performed"]
        (job,) = report["jobs"]
        scientific = job["numerical_evidence"]
        assert scientific["active_max_force_ev_per_ang"] == 0.0375
        assert scientific["force_threshold_ev_per_ang"] == 0.025
        assert scientific["force_to_threshold_ratio"] == pytest.approx(1.5)
        assert scientific["electronic_status"] == "converged"
        assert job["progress"]["force_trend"]["label"] == "down"
        assert job["next_step"] and job["allocation_epoch"] == started.isoformat()
        storage.write(monitor, history.name, {"status": "corrupt"})
        refusal = call_mcp_tool(process, tool, args, 4)
        assert refusal["blockers"] == ["monitor_snapshot_hash_mismatch"]
        # An authentic snapshot may contain an OUTCAR from the previous allocation.
        snapshot["convergence_evidence"][path]["outcar_mtime"] = (
            started - timedelta(seconds=1)
        ).timestamp()
        state["last_snapshot_sha256"] = mod._hash(snapshot)
        storage.write(monitor, history.name, snapshot)
        storage.write(monitor, "state.json", state)
        restored = call_mcp_tool(process, tool, args, 5)
        current = restored["jobs"][0]["numerical_evidence"]
        assert (
            current["active_max_force_ev_per_ang"] is None
            and current["force_to_threshold_ratio"] is None
        )
        assert current["electronic_status"] == "unknown" and current["missing"]
    finally:
        process.kill()
        process.wait()


def test_overview_skips_engine_files_for_scheduler_only_gaussian(overview, monkeypatch):
    mod, args = overview

    def read(*, server, tool, arguments):
        assert server == "remote-cluster"
        assert tool == "remote_vasp_monitor_snapshot"
        assert arguments["workdirs"] == []
        return {"result": {"status": "ok"}}

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", read)
    monkeypatch.setattr(
        mod,
        "_summary",
        lambda _s, job, path: dict(
            job_id=job,
            workdir=path,
            status="running",
            identity="matched",
        ),
    )
    args.update(engine="gaussian", expected_jobs={"44": "gaussian"})
    unfilled = mod.project_status_overview(args)
    assert unfilled["status"] == "partial"
    assert unfilled["issues"] == ["engine_progress_requires_single_task_status"]
    result = mod.project_status_overview(dict(args, include_progress=False))
    assert result["engine"] == "gaussian" and result["status"] == "ok"
    assert result["jobs"][0]["progress_status"] == "not_requested"


def test_scheduler_monitor_reports_the_job_without_claiming_project_path_match(
    overview, monkeypatch
):
    mod, args = overview
    args.pop("target")
    observed_at = mod.datetime.now(mod.UTC).isoformat()
    snapshot = {
        "status": "ok",
        "target": "default",
        "observed_at": observed_at,
        "jobs": {
            "lookup_by_job": {"8": {"JobId": "8", "JobState": "PENDING", "WorkDir": "/calc/b"}}
        },
        "transport_receipt": {"status": "fixture"},
    }

    def monitor(query, *, read_only):
        assert read_only
        if query["action"] == "snapshot":
            return {"snapshot": snapshot}
        return dict(
            monitor=dict(
                project_root=args["project_root"],
                status="running",
                settings=dict(
                    monitor_kind="slurm",
                    target="default",
                    remote_root="/calc",
                    job_ids=["8"],
                ),
            ),
            worker_heartbeat={"status": "recent"},
            latest_snapshot_ref="chem-monitor://batch/latest",
        )

    monkeypatch.setattr(mod, "background_monitor_control", monitor)
    report = mod.project_status_overview(
        dict(args, monitor_id="batch", receipt_detail="full", include_progress=False)
    )
    assert report["status"] == "ok" and report["source"] == "monitor", report
    assert report["engine"] == "unknown"
    (job,) = report["jobs"]
    assert job["status"] == "pending" and job["dependency_status"] == "unknown"
    assert job["identity_scope"] == "scheduler_allocation_only"


def test_bad_snapshot_row_does_not_hide_other_jobs(overview, monkeypatch):
    mod, args = overview
    args.update(expected_jobs={"1": "a", "2": "b"})
    monkeypatch.setattr(mod, "lifecycle_delegate_tool", lambda **kw: {"result": {"status": "ok"}})

    def summary(_snapshot, job, path):
        if job == "1":
            raise ValueError("invalid OUTCAR record")
        return dict(
            job_id=job,
            workdir=path,
            status="running",
            identity="matched",
            progress_status="observed",
        )

    monkeypatch.setattr(mod, "_summary", summary)
    report = mod.project_status_overview(args)
    assert report["counts"] == {"unknown": 1, "running": 1}
    assert report["pending_recheck_count"] == 1
    assert report["jobs"][0]["warnings"] == ["invalid_job_snapshot_evidence"]


def test_same_directory_cannot_assign_one_force_to_two_allocations(overview):
    from project_status_overview_evidence import SnapshotRows

    path = "/calc/restart"
    jobs = {job: dict(JobId=job, WorkDir=path, StartTime="2026-11-01T00:00:00Z")
            for job in ("101", "102")}
    evidence = dict(schema="chem.compute.vasp.monitor-convergence.v1", status="observed",
                    workdir=path, outcar_mtime=1_800_000_000, input_texts={"INCAR": "EDIFFG=-0.03"},
                    forces=dict(complete_force_blocks=1, latest_force_block_complete=True,
                                active_max_force_ev_per_ang=0.01))

    def summary(snapshot, job, workdir):
        return dict(job_id=job, workdir=workdir, identity="matched", status="running")

    for ids in [("101", "102"), ("102",)]:
        index = SnapshotRows(dict(jobs={"lookup_by_job": {i: jobs[i] for i in ids}},
                                  convergence_evidence={path: evidence}))
        for job in ids:
            row = index.summary(summary, job, path)
            assert row["status"] == "running"
            assert row["numerical_evidence"]["active_max_force_ev_per_ang"] == (
                None if len(ids) == 2 else .01)


@pytest.mark.parametrize("present", [
    {"active_max_force_ev_per_ang": .13},
    {"outcar_sha256": "b" * 64},
    {"electronic_status": "criterion_observed_in_tail"},
])
def test_cached_force_does_not_replace_newer_direct_observation(overview, present):
    from types import SimpleNamespace

    mod, _ = overview
    row = dict(job_id="123", identity="matched", allocation_epoch="2026-12-18T10:00:00Z",
               workdir="/calc/x", numerical_evidence=dict(missing={"active_force": "unknown"}, **present))
    old = dict(row, observed_at="2026-12-18T10:00:01Z",
               numerical_evidence=dict(active_max_force_ev_per_ang=.01, outcar_sha256="a" * 64,
                                       electronic_status="unknown"))
    mod._recent_monitor_evidence(row, SimpleNamespace(summary=lambda *_: old), "c" * 64)
    for field, value in present.items():
        assert row["numerical_evidence"].get(field) == value


def test_vasp_status_keeps_restarted_scf_and_aimd_evidence_separate(overview):
    from project_status_overview_evidence import _vasp_evidence

    path = "/calc/trajectory"
    row = {"workdir": path, "observed_at": "2026-12-17T00:01:00+00:00"}
    task = {
        "path_status": "observed",
        "resolved_workdir": path,
        "files": {"OUTCAR": {"path_status": "observed", "resolved_path": path + "/OUTCAR"}},
        "outcar_tail": "Iteration 3(1)\nEDIFF is reached\n vasp.6.4\nIteration 1(1)\n",
        "latest_outcar_iteration": "Iteration 1(2)",
    }
    allocation = {"StartTime": "2026-12-17T00:00:00+00:00"}
    incomplete = _vasp_evidence(row, task, None, allocation)
    assert incomplete["electronic_status"] == "unknown"
    task["outcar_tail"] += "Iteration 1(2)\nEDIFF is reached\n"
    matched = _vasp_evidence(row, task, None, allocation)
    assert matched["electronic_status"] == "criterion_observed_in_tail"
    assert matched["active_max_force_ev_per_ang"] is None
    native = dict(
        schema="chem.compute.vasp.monitor-convergence.v1",
        status="observed",
        workdir=path,
        outcar_mtime=1_800_000_000,
        input_texts={"INCAR": "IBRION = 0\nEDIFFG = -0.03\n"},
        forces=dict(
            active_max_force_ev_per_ang=0.08,
            complete_force_blocks=2,
            latest_force_block_complete=True,
        ),
        normal_termination=True,
    )
    earlier = _vasp_evidence(row, task, native, allocation)
    assert earlier["active_max_force_ev_per_ang"] is None
    assert earlier["missing"]["active_force"] == "latest_outcar_segment_complete_force_unavailable"
    native["input_texts"]["POSCAR"] = "Cu\n1\n1 0 0\n0 1 0\n0 0 1\nCu\n1\nDirect\n0 0 0\n"
    task["outcar_tail"] += "TOTAL-FORCE\n-----\n0 0 0 .08 0 0\n-----\n"
    aimd = _vasp_evidence(row, task, native, allocation)
    assert aimd["active_max_force_ev_per_ang"] == pytest.approx(0.08)
    assert aimd["force_threshold_ev_per_ang"] is None
    assert aimd["force_to_threshold_ratio"] is None
    assert aimd["force_criterion_status"] == "not_applicable_to_aimd"


def test_lammps_status_repeated_run_invalidates_previous_thermo(overview):
    from project_status_overview_logs import _engine_progress

    def status(body, *, complete=True):
        return _engine_progress(
            "md",
            None,
            {
                "log.lammps": {
                    "text": body,
                    "truncated": False,
                    "last_line_complete": complete,
                }
            },
            ["log.lammps"],
            {"md_backend": "lammps"},
        )

    old = "Step Temp\n99 300\nERROR: Lost atoms\n"
    second = old + "run 200\nSetting up Verlet run ...\nStep Temp\n100 310\n"
    assert not status(second)["error_observed"]
    assert status(second + "120 311", complete=False)["step"] == 100
    assert status(second + "run 200\n")["step"] is None
    assert status(second + "Reading restart file ...\n")["restart_marker_observed"]


@pytest.mark.parametrize("worker_status", ["running", "monitoring", "event_ready"])
def test_exact_task_reuses_only_fresh_bound_monitor_evidence(overview, monkeypatch, worker_status):
    from datetime import timedelta

    mod, args = overview
    now = mod.datetime.now(mod.UTC)
    started = (now - timedelta(minutes=1)).isoformat()
    path = "/calc/run"
    target = "offline-status-fixture"
    args.update(task_ids=["task-a"], target=target)
    record = dict(
        task_id="task-a",
        project_root=args["project_root"],
        job_ids=["77"],
        background_monitor={"monitor_id": "worker"},
        context=dict(engine="vasp", remote_workdir=path, target=target, remote_root="/calc"),
    )
    evidence = dict(
        schema="chem.compute.vasp.monitor-convergence.v1",
        status="observed",
        workdir=path,
        outcar_mtime=now.timestamp(),
        input_texts={"INCAR": "EDIFFG=-0.02"},
        forces=dict(
            active_max_force_ev_per_ang=0.04,
            complete_force_blocks=1,
            latest_force_block_complete=True,
        ),
        electronic=dict(cycles=1, last_cycle_converged=True),
    )
    allocation = dict(JobId="77", JobState="RUNNING", WorkDir=path, StartTime=started)
    snapshot = dict(
        status="ok",
        target=target,
        observed_at=now.isoformat(),
        jobs={"lookup_by_job": {"77": allocation}},
        transport_receipt={"status": "fixture"},
        queue={
            "completeness": "complete",
            "jobs": [dict(job_id="77", state="RUNNING", workdir=path)],
        },
        progress=[
            dict(
                workdir=path,
                resolved_workdir=path,
                path_status="observed",
                recent_outcar_forces="FORCES: max atom, RMS 0.04 0.004",
            )
        ],
    )
    calls = []

    def probe(*, server, tool, arguments):
        calls.append(tool)
        assert server == "remote-cluster" and tool == "remote_vasp_monitor_snapshot"
        assert arguments["status_only"] and arguments["workdirs"] == [path]
        return {"result": dict(snapshot, scheduler_timezone="UTC")}

    heartbeat_status = "recent"

    def worker(arguments, *, read_only):
        assert read_only
        if arguments["action"] == "status":
            return dict(
                monitor=dict(
                    project_root=args["project_root"],
                    status=worker_status,
                    settings=dict(
                        target=target,
                        job_ids=["77"],
                        workdirs=[path],
                    ),
                ),
                worker_heartbeat=dict(status=heartbeat_status, expected_within_seconds=60),
                latest_snapshot_ref="latest",
            )
        site_start = (now - timedelta(minutes=1) + timedelta(hours=8)).replace(tzinfo=None)
        site = dict(allocation, StartTime=site_start.isoformat())
        return dict(
            snapshot=dict(snapshot, jobs={"lookup_by_job": {"77": site}}, scheduler_timezone="site_local",
                          convergence_evidence={path: dict(evidence, timezone_offset_seconds=28800)}),
            snapshot_sha256="a" * 64,
        )

    monkeypatch.setattr(mod, "selected_latest_tasks", lambda _: [record])
    monkeypatch.setattr(mod, "lifecycle_delegate_tool", probe)
    monkeypatch.setattr(mod, "background_monitor_control", worker)
    first = mod.project_status_overview(args)
    (row,) = first["jobs"]
    assert first["reads"] == 1 and row["monitor_health"]["status"] == "recent"
    assert row["numerical_evidence"]["force_to_threshold_ratio"] == 2
    assert row["numerical_evidence"]["snapshot_sha256"] == "a" * 64
    assert row["numerical_evidence"]["observed_at"] == snapshot["observed_at"]
    evidence["outcar_mtime"] = (now - timedelta(minutes=2)).timestamp()
    second = mod.project_status_overview(dict(args, receipt_detail="full"))
    (row,) = second["jobs"]
    assert row["numerical_evidence"]["force_to_threshold_ratio"] is None
    planned = row["read_evidence"]
    assert planned["tool"] == "remote_vasp_monitor_snapshot"
    assert planned["arguments"]["job_ids"] == ["77"] and planned["arguments"]["workdirs"] == [path]
    assert planned["arguments"]["timeout_seconds"] == 30
    assert len(calls) == 2
    heartbeat_status = "overdue"
    dropped = mod.project_status_overview(
        dict(args, changes_only=True, since_token=second["page_token"])
    )
    assert dropped["changes"] == {"updated": 1}
    assert dropped["jobs"][0]["monitor_health"]["status"] == "overdue"
    heartbeat_status = "recent"
    evidence["outcar_mtime"] = now.timestamp()
    resumed = mod.project_status_overview(
        dict(args, changes_only=True, since_token=dropped["page_token"])
    )
    assert resumed["changes"] == {"updated": 1}
    assert resumed["jobs"][0]["numerical_evidence"]["force_to_threshold_ratio"] == 2


def test_local_vasp_status_skill_incremental_and_restarts(tmp_path):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "chem_compute_project_status"
    args = skill_example("chem-real-compute-orchestration", tool, case="local_vasp_progress")
    args["project_root"] = str(tmp_path)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    run = tmp_path / args["workdir"]
    run.mkdir()
    outcar = run / "OUTCAR"
    (run / "POSCAR").write_text(
        "Cu\n1\n1 0 0\n0 1 0\n0 0 1\nCu\n2\nSelective dynamics\nDirect\n0 0 0 T T T\n.5 .5 .5 F F F\n"
    )
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        },
    )
    try:
        initialize_mcp(process)
        assert (
            call_mcp_tool(process, "chem_compute_list_servers", {"compact": True})["status"] == "ok"
        )
        schema = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            {
                "server": "compute",
                "tool": tool,
                "detail": "full",
            },
        )["tools"][0]["inputSchema"]
        assert args.keys() <= schema["properties"].keys()
        pending = call_mcp_tool(process, tool, args, 2)
        assert (
            pending["status"] == "partial" and pending["numerical_evidence"]["status"] == "missing"
        )
        outcar.write_text(
            "vasp.6.4\nNIONS = 2\nEDIFFG = -.03\nIteration 1(1)\nEDIFF is reached\n"
            + " filler\n" * 1000
            + "TOTAL-FORCE\n-----\n0 0 0 .06 0 0\n.5 .5 .5 0 0 40\n-----\n"
        )
        cold = call_mcp_tool(process, tool, args, 3)
        assert cold["status"] == "ok", cold
        assert cold["numerical_evidence"]["active_max_force_ev_per_ang"] == pytest.approx(0.06)
        assert cold["numerical_evidence"]["force_to_threshold_ratio"] == pytest.approx(2)
        assert cold["numerical_evidence"]["electronic_status"] == "criterion_observed"
        assert cold["progress"]["recent_active_forces_ev_per_ang"] == [0.06]
        warm = call_mcp_tool(process, tool, dict(args, receipt_detail="full"), 4)
        assert warm["progress"]["bytes_read"] == 0
        assert warm["progress"]["observation_version"] == cold["progress"]["observation_version"]
        parser_tool = "vasp_parse_outcar_summary"
        parser_schema = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            {
                "server": "vasp",
                "tool": parser_tool,
                "detail": "full",
            },
            19,
        )["tools"][0]["inputSchema"]["properties"]
        parser_args = {"path": str(outcar), "backend": "local", "incremental": True}
        assert parser_args.keys() <= parser_schema.keys()
        analysis = call_mcp_tool(
            process,
            "chem_compute_call_tool",
            {
                "server": "vasp",
                "tool": parser_tool,
                "arguments": parser_args,
            },
            20,
        )["result"]
        assert analysis["observation_version"] == warm["progress"]["observation_version"]
        assert analysis["bytes_read"] == 0
        assert (
            analysis["active_max_force_ev_per_ang"]
            == warm["numerical_evidence"]["active_max_force_ev_per_ang"]
        )
        with outcar.open("a") as stream:
            stream.write("Iteration 2(1)\nTOTAL-FORCE\n-----\n0 0 0 .045 0 0\n.5 .5 .5 0 0 50")
        partial = call_mcp_tool(process, tool, args, 5)
        assert partial["status"] == "partial" and partial["progress"]["read_strategy"] == "append"
        assert partial["progress"]["bytes_read"] < cold["progress"]["bytes_read"]
        assert partial["numerical_evidence"]["force_to_threshold_ratio"] == pytest.approx(2)
        assert partial["numerical_evidence"]["newer_force_block_incomplete"]
        with outcar.open("a") as stream:
            stream.write("\n-----\nGeneral timing and accounting informations\n")
        final = call_mcp_tool(process, tool, args, 6)
        assert final["numerical_evidence"]["force_to_threshold_ratio"] == pytest.approx(1.5)
        assert final["numerical_evidence"]["status"] == "criterion_not_met_at_terminal_output"
        with outcar.open("a") as stream:
            stream.write("vasp.6.5\nIteration 1(1)\n")
        restarted = call_mcp_tool(process, tool, args, 7)
        assert restarted["progress"]["segment"] == 2 and not restarted["progress"]["completed"]
        assert restarted["numerical_evidence"]["force_to_threshold_ratio"] is None
        assert not restarted["scientific_qualification_passed"]
        for index, (mode, nsw) in enumerate(((-1, 0), (2, 0), (5, 1), (0, 5), (2, 3)), 21):
            with outcar.open("a") as stream:
                stream.write(
                    f"vasp.6.5\nNIONS = 2\nIBRION = {mode}; NSW = {nsw} ! old; NSW = 0\n"
                    "EDIFFG = -3D-2\nIteration 1(1)\nEDIFF is reached\n"
                    "TOTAL-FORCE\n-----\n0 0 0 .06 0 0\n.5 .5 .5 0 0 40\n-----\n"
                    "General timing and accounting informations\n"
                )
            row = call_mcp_tool(process, tool, args, index)["numerical_evidence"]
            assert row["active_max_force_ev_per_ang"] == pytest.approx(.06)
            if mode == 2 and nsw:
                assert row["force_to_threshold_ratio"] == pytest.approx(2)
                assert row["status"] == "criterion_not_met_at_terminal_output"
            else:
                assert row["force_to_threshold_ratio"] is row["force_threshold_ev_per_ang"] is None
                assert row["force_criterion_status"].startswith("not_applicable")
                assert "force_threshold" not in row["missing"]
                assert row["status"] == "observed"
    finally:
        process.kill()
        process.communicate(timeout=10)


def _offline_status_transport(control):
    """Inject synthetic reads into a source server while leaving its router intact."""
    import json
    import os
    import shlex
    import subprocess
    import sys
    from contextlib import nullcontext
    from pathlib import Path
    from time import monotonic, sleep
    from tracemalloc import get_traced_memory, start, stop

    import project_status_overview as status
    import project_status_overview_logs as engine_logs

    control = Path(control)
    read_records = status._project_records

    def records(args):
        case = json.loads((control / "case.json").read_bytes())
        if "records" in case:
            return iter(case["records"])
        return read_records(args)

    def observe(*, server, tool, arguments):
        assert server == "remote-cluster" and arguments["target"] in {
            "offline-fixture",
            "offline-other",
        }
        case = json.loads((control / "case.json").read_bytes())
        if arguments["target"] == case.get("hold_site"):
            (control / "site-entered").touch()
            deadline = monotonic() + 8
            while not (control / "site-release").exists() and monotonic() < deadline:
                sleep(0.01)
            raise TimeoutError
        if tool == "remote_slurm_queue":
            if case.get("hold"):
                (control / "entered").touch()
                deadline = monotonic() + 8
                while not (control / "release").exists():
                    if monotonic() >= deadline:
                        raise TimeoutError
                    sleep(0.01)
            queue = _pending(case["count"])
            if not case.get("all_pending"):
                for row in queue["jobs"][:34]:
                    row.update(state="RUNNING", reason=None)
            if case.get("change"):
                queue["jobs"][200].update(
                    reason="DependencyNeverSatisfied",
                    dependency="afterok:17",
                    dependency_status="present",
                )
            if case.get("ten_percent"):
                for row in queue["jobs"][-(case["count"] // 10) :]:
                    row.update(
                        reason="Dependency", dependency="afterany:17", dependency_status="present"
                    )
            if case.get("membership"):
                queue["jobs"][201] = dict(
                    job_id=str(case["count"]), workdir=f"/calc/{case['count']}", state="PENDING"
                )
            return {"result": queue}
        assert tool == "remote_vasp_monitor_snapshot"
        native = arguments.get("include_convergence_evidence")
        assert arguments.get("status_only") or native
        jobs = arguments["job_ids"]
        if native and case.get("native_timeout"):
            raise TimeoutError
        if case.get("interrupt") and "32" in jobs:
            raise TimeoutError
        observed_at = status.datetime.now(status.UTC).isoformat()
        evidence = {
            f"/calc/{job}": dict(
                schema="chem.compute.vasp.monitor-convergence.v1",
                status="observed",
                workdir=f"/calc/{job}",
                outcar_mtime=1_780_000_000,
                input_texts={"INCAR": "EDIFFG=-0.02"},
                forces=dict(
                    active_max_force_ev_per_ang=0.03,
                    complete_force_blocks=1,
                    latest_force_block_complete=True,
                ),
                electronic=dict(cycles=2, last_cycle_converged=True),
            )
            for job in jobs
            if native and (not case.get("native_partial") or job != "1")
        }
        return {
            "result": dict(
                status="ok",
                observed_at=observed_at,
                target=arguments["target"],
                jobs={
                    "lookup_by_job": {
                        job: dict(
                            JobId=job,
                            JobState=case.get("states", {}).get(job, "RUNNING"),
                            ExitCode="127:0"
                            if case.get("states", {}).get(job) == "FAILED"
                            else None,
                            WorkDir=f"/calc/{job}",
                            StartTime=f"2026-01-01T0{case.get('restart', 0) if job == '1' else 0}:00:00+00:00",
                            SubmitTime=f"2025-12-{case.get('submission', 22) if job == '2' else 22}T00:00:00+00:00",
                        )
                        for job in jobs
                    }
                },
                queue={"completeness": "complete", "jobs": []},
                transport_receipt={"status": "fixture", "execution_location": "fixture"},
                convergence_evidence=evidence,
                progress=[
                    dict(
                        workdir=path,
                        resolved_workdir=path,
                        path_status="observed",
                        recent_outcar_forces=" FORCES: max atom, RMS 0.08 0.01\n FORCES: max atom, RMS 0.05 0.01",
                    )
                    for path in arguments["workdirs"]
                ],
            )
        }

    def log_tail(*, target, remote_command, timeout_seconds, tool_id, **kwargs):
        assert tool_id == "project-log-tail" and timeout_seconds > 0
        program, option, script, path, *args = shlex.split(remote_command)
        assert (program, option) == ("python3", "-c") and path.startswith("/calc/")
        case = json.loads((control / "case.json").read_bytes())
        if target == case.get("lost_log_site"):
            raise TimeoutError
        local = control / "offline-files" / target / path.removeprefix("/calc/")
        completed = subprocess.run(
            [sys.executable, "-c", script, str(local), *args],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        return dict(status="completed", exit_code=completed.returncode, stdout=completed.stdout)

    query = status.project_status_overview

    def measured(args):
        marker = control / f"hold-reader-{os.getpid()}"
        if marker.exists():
            marker.with_suffix(".entered").touch()
            deadline = monotonic() + 8
            while marker.exists() and monotonic() < deadline:
                sleep(0.01)
        start()
        begin = monotonic()
        try:
            result = query(args)
            result["fixture_query_seconds"] = monotonic() - begin
            result["fixture_peak_python_bytes"] = get_traced_memory()[1]
            return result
        finally:
            stop()

    status.lifecycle_delegate_tool = observe
    engine_logs.run_remote_snapshot_process = log_tail
    status._project_records = records
    status.snapshot_connection_scope = lambda _target: nullcontext()
    status.project_status_overview = measured


def _source_status_server(control, evidence, *, task_dsn=""):
    import os
    import subprocess
    import sys

    from _mcp_test_helpers import ROOT, initialize_mcp

    path = ROOT / "tools" / "mcp"
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import runpy, sys; sys.path[:0] = sys.argv[1:3]; "
                "from test_project_status_overview import _offline_status_transport; "
                "_offline_status_transport(sys.argv[3]); sys.argv[:] = sys.argv[4:]; "
                "runpy.run_path(sys.argv[0], run_name='__main__')"
            ),
            str(path),
            str(ROOT / "packages" / "chem_compute_core" / "tests"),
            str(control),
            str(path / "chem_mcp_server.py"),
        ],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=dict(
            os.environ,
            CHEM_COMPUTE_EVIDENCE_ROOT=str(evidence),
            CHEM_COMPUTE_PROJECT_ROOT=str(control),
            CHEM_COMPUTE_TASK_AUTHORITY_DSN=task_dsn,
        ),
    )
    try:
        initialize_mcp(process)
    except Exception:
        process.kill()
        process.communicate(timeout=10)
        raise
    return process


def test_truncated_queue_rechecks_exact_missing_allocations(overview, monkeypatch):
    mod, args = overview
    jobs = {str(i): str(i) for i in range(520)}
    args.update(expected_jobs=jobs, receipt_detail="full", limit=520)
    queue = _pending(117)
    queue.update(status="partial", completeness="partial")
    queue["jobs"][1].update(dependency_status="none", dependency="")
    queue["jobs"][2].update(dependency_status="present", dependency="afterok:77")
    queue["jobs"][6].update(workdir="/calc/reused-job")
    queue["jobs"].reverse()
    queue["jobs"].append({"error": "bad row"})
    remotes = []

    def delegate(*, server, tool, arguments):
        assert server == "remote-cluster"
        if tool == "remote_slurm_queue":
            return {"result": queue}
        assert arguments["workdirs"] == []
        remotes.extend(arguments["job_ids"])
        return {
            "result": dict(
                status="ok",
                transport_receipt={"status": "fixture"},
                jobs={
                    "lookup_by_job": {
                        job: dict(JobId=job, JobState="PENDING", WorkDir=f"/calc/{job}")
                        for job in arguments["job_ids"]
                        if job != "250"
                    }
                    | (
                        {"250": {"JobId": "250", "JobState": "COMPLETED", "WorkDir": "/calc/250"}}
                        if "250" in arguments["job_ids"]
                        else {}
                    ),
                    "errors_by_job": (
                        {"250": {"failure_class": "accounting_unavailable"}}
                        if "250" in arguments["job_ids"]
                        else {}
                    ),
                },
                queue={"completeness": "complete", "jobs": []},
            )
        }

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", delegate)
    result = mod.project_status_overview(args)
    assert result["counts"] == {"pending": 518, "unknown": 2}
    assert result["dependency_counts"] == {"unknown": 516, "none": 1, "present": 1}
    assert set(remotes) == set(jobs) - {str(i) for i in range(117)}
    assert len(remotes) == len(set(remotes)) == 403
    assert result["pending_recheck_count"] == 1
    assert "queue_invalid_row" in result["issues"]
    assert result["anomaly_reason_counts"] == {
        "scheduler_unknown": 2,
        "binding_conflict": 1,
        "terminal_unconfirmed": 1,
    }
    remotes.clear()
    resumed = mod.project_status_overview(
        dict(args, changes_only=True, since_token=result["resume_token"], max_age_seconds=60)
    )
    assert resumed["reads"] == 1 and remotes == ["250"]
    assert resumed["counts"]["unknown"] == 2 and resumed["changes"] == {}


def test_permission_error_keeps_prior_page_and_rejects_stale_downgrade(overview, monkeypatch):
    mod, args = overview
    args.update(expected_jobs={str(i): str(i) for i in range(33)})
    monkeypatch.setattr(mod, "lifecycle_delegate_tool", lambda **kw: {"result": _pending()})
    first = mod.project_status_overview(args)
    monkeypatch.setattr(
        mod,
        "lifecycle_delegate_tool",
        lambda **kw: {"result": {"status": "BLOCK", "blockers": ["permission_denied"]}},
    )
    denied = mod.project_status_overview(dict(args, stale_if_error_seconds=90))
    assert denied["source"] == "live" and denied["counts"] == {"unknown": 33}
    assert "page_token" not in denied and denied["changes_unavailable"]
    previous_page = mod.project_status_overview(
        dict(args, page_token=first["page_token"], receipt_detail="full")
    )
    assert previous_page["reads"] == 0 and previous_page["counts"] == first["counts"]


def test_multi_engine_skill_isolates_bad_bindings_and_rechecks_repairs(tmp_path):
    import json

    from _mcp_test_helpers import call_mcp_tool, skill_example

    def record(task, job, path, engine="vasp", target="offline-fixture"):
        return dict(
            task_id=task,
            project_root=str(tmp_path),
            job_ids=[job],
            context=dict(engine=engine, target=target, remote_root="/calc", remote_workdir=path),
        )

    records = [
        record("good", "0", "/calc/0"),
        record("outside", "1", "/outside"),
        record("bad-id", "?", "/calc/2"),
        record("ambiguous", "3", "/calc/3"),
        record("other-engine", "3", "/calc/4", "gaussian"),
        record("shared", "5", "5"),
        record("shared-orca", "6", "/calc/5", "orca"),
        record("other-site", "3", "/calc/3", "gaussian", "offline-other"),
    ]
    spec = tmp_path / "case.json"
    spec.write_text(json.dumps(dict(records=records)))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    server = _source_status_server(tmp_path, evidence)
    tool = "chem_compute_project_status"
    args = skill_example("chem-real-compute-orchestration", tool, case="multi_engine_status")
    args.update(project_root=str(tmp_path), receipt_detail="full", max_age_seconds=90)
    try:
        result = call_mcp_tool(server, tool, args, 1)
        assert result["status"] == "partial", result
        assert {row["task_id"] for row in result["jobs"]} == {"good", "other-site"}
        assert result["reads"] == 2
        assert result["skipped_tasks"] == sorted(r["task_id"] for r in records[1:-1])
        records[1]["context"]["remote_workdir"] = "1"
        records[2]["job_ids"] = ["2"]
        spec.write_text(json.dumps(dict(records=records)))
        updated = call_mcp_tool(server, tool, args, 2)
        assert updated["changes"] == {"added": 2}
        assert updated["skipped_tasks"] == sorted(r["task_id"] for r in records[3:-1])
        cached = call_mcp_tool(server, tool, args, 3)
        assert cached["reads"] == 0 and cached["jobs"] == updated["jobs"]
    finally:
        server.kill()
        server.communicate(timeout=10)


def test_multi_site_progress_identity_and_targeted_resume(overview, monkeypatch):
    import threading

    mod, args = overview
    cases = {
        "east": ("vasp", "/calc/vasp"),
        "west": ("gaussian", "/calc/g16"),
        "third": ("orca", "/calc/orca"),
        "fourth": ("md", "/calc/md"),
    }
    args.pop("target")
    args.update(status_scope="project", engine="all", receipt_detail="full", max_age_seconds=60)
    values = {
        "vasp": {"ionic_steps": 8},
        "gaussian": {"opt_step": 7, "scf_cycle": 5},
        "orca": {"latest_complete_step": {"max gradient": {"value": 0.02}}, "segment": 2},
        "md": {"time_ps": 1.2, "step": 600, "checkpoint_present": True},
    }
    records = [
        dict(
            task_id=engine,
            project_root=args["project_root"],
            job_ids=["77"],
            context=dict(engine=engine, target=site, remote_root="/calc", remote_workdir=path),
            last_observation=dict(
                job_ids=["77"], observed_at="2026-01-01T00:00:00+00:00", progress=values[engine]
            ),
        )
        for site, (engine, path) in cases.items()
    ]
    monkeypatch.setattr(mod, "_project_records", lambda _: iter(records))
    calls = []
    separate_read = threading.Event()
    timeout = True

    def probe(*, server, tool, arguments):
        assert server == "remote-cluster" and tool == "remote_vasp_monitor_snapshot"
        site = arguments["target"]
        calls.append(site)
        if site == "west" and timeout:
            assert separate_read.wait(3)
            raise TimeoutError
        if site == "third":
            separate_read.set()
        path = cases[site][1]
        return {
            "result": dict(
                status="ok",
                target=site,
                transport_receipt={"status": "fixture"},
                jobs={"lookup_by_job": {"77": dict(JobId="77", JobState="PENDING", WorkDir=path)}},
                queue={"completeness": "complete", "jobs": []},
            )
        }

    monkeypatch.setattr(mod, "lifecycle_delegate_tool", probe)
    first = mod.project_status_overview(args)
    assert first["counts"] == {"pending": 3, "unknown": 1}, first
    assert first["reads"] == 4
    assert len({row["allocation_key"] for row in first["jobs"]}) == 4
    assert first["pending_recheck_count"] == 1
    assert next(row for row in first["site_observations"] if row["target"] == "west")["issues"] == [
        "remote_vasp_monitor_snapshot_timeout"
    ]
    calls.clear()
    timeout = False
    request = first["next_observation"]["arguments"]
    assert request["max_age_seconds"] == 60
    recovered = mod.project_status_overview(request)
    assert recovered["freshness"] == "mixed_observation_times"
    assert "max_age_seconds" not in recovered["next_observation"]["arguments"]
    assert recovered["reads"] == 1 and calls == ["west"]
    assert recovered["counts"] == {"pending": 4}
    assert recovered["changes"] == {"observation_restored": 1}
    assert {row["target"] for row in recovered["site_observations"] if row["reads"]} == {"west"}
    rows = mod.project_status_overview(dict(args, page_token=recovered["page_token"]))["jobs"]
    for row in rows:
        assert row["recorded_evidence"]["engine_progress"] == values[row["engine"]]
        assert row["recorded_evidence"]["freshness"] == "historical"


def test_site_deadline_returns_completed_shards_and_retries_only_unfinished(overview, monkeypatch):
    from threading import Event
    from time import monotonic, sleep

    mod, args = overview
    args.pop("target")
    args.update(engine="all", status_scope="project", timeout_seconds=1, include_progress=False)
    release, entered, left = Event(), Event(), Event()
    calls = []
    stalled = True
    sites = ("east", "west", "north", "south")

    def records(_):
        for site in sites:
            yield dict(
                task_id=site,
                project_root=args["project_root"],
                job_ids=["7"],
                context=dict(
                    engine="vasp", target=site, remote_root="/calc", remote_workdir="/calc/7"
                ),
            )

    def scheduler(*, tool, arguments, **_):
        site = arguments["target"]
        calls.append(site)
        assert tool == "remote_vasp_monitor_snapshot"
        if site == "east" and stalled:
            entered.set()
            release.wait(5)
            left.set()
            raise TimeoutError
        return {
            "result": dict(
                status="ok",
                target=site,
                transport_receipt={"status": "fixture"},
                jobs={
                    "lookup_by_job": {"7": dict(JobId="7", JobState="PENDING", WorkDir="/calc/7")}
                },
            )
        }

    monkeypatch.setattr(mod, "_project_records", records)
    monkeypatch.setattr(mod, "lifecycle_delegate_tool", scheduler)
    try:
        begin = monotonic()
        first = mod.project_status_overview(args)
        assert entered.is_set() and monotonic() - begin < 2
        assert first["counts"] == {"pending": 3, "unknown": 1}
        by_site = {site["target"]: site for site in first["site_observations"]}
        assert by_site["east"]["pending_batches"] == {"active": 1}
        assert all(by_site[site]["pending_batches"] == {} for site in sites[1:])
        repeated = mod.project_status_overview(
            dict(
                args,
                changes_only=True,
                since_token=first["resume_token"],
                max_age_seconds=60,
            )
        )
        assert repeated["changes"] == {} and repeated["reads"] == 0
        assert repeated["retry_after_seconds"] == 1
        assert repeated["resume_token"] == first["resume_token"]
        assert calls.count("east") == 1
    finally:
        release.set()
        assert left.wait(2)
    grace = monotonic() + 1
    while mod._SITE_READS:
        assert monotonic() < grace
        sleep(0.005)
    stalled = False
    calls.clear()
    recovered = mod.project_status_overview(
        dict(
            args,
            changes_only=True,
            since_token=repeated["resume_token"],
            max_age_seconds=60,
        )
    )
    assert calls == ["east"]
    assert recovered["changes"] == {"observation_restored": 1}
    assert recovered["counts"] == {"pending": 4}


@pytest.mark.parametrize("size", [1079, 4096, 8192, 12289])
def test_source_mcp_overview_large_cohort_resume_and_two_readers(tmp_path, size):
    import json
    import os
    from concurrent.futures import ThreadPoolExecutor
    from time import monotonic, sleep

    from _mcp_test_helpers import call_mcp_tool, skill_example

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    spec = tmp_path / "case.json"
    project = tmp_path / "project"
    project.mkdir()
    manifest = project / "receipts.tsv"
    manifest.write_text("job_id\tworkdir\n" + "".join(f"{i}\t{i}\n" for i in range(size)))
    args = dict(
        target="offline-fixture",
        project_root=str(project),
        remote_root="/calc",
        status_scope="project",
        manifest_path=manifest.name,
        limit=2,
    )
    tool = "chem_compute_project_status"

    def write_case(**case):
        spec.write_text(json.dumps(dict(count=size, **case)))

    def server():
        return _source_status_server(tmp_path, evidence)

    def report_metrics(label, result):
        persisted = sum(
            snapshot.stat().st_size for snapshot in (evidence / "status-overviews").glob("*.json")
        )
        print(
            size,
            label,
            result["reads"],
            round(result["fixture_query_seconds"], 4),
            result["fixture_peak_python_bytes"],
            len(json.dumps(result, ensure_ascii=False).encode()),
            persisted,
        )

    first, second = server(), server()
    try:
        write_case()
        cold = call_mcp_tool(first, tool, args, 1)
        assert cold["status"] == "ok", cold.get("blockers")
        assert cold["reads"] == 3 and cold["counts"] == {"running": 34, "pending": size - 34}
        report_metrics("cold", cold)
        next_read = cold["next_observation"]
        assert next_read["tool"] == tool and "manifest_path" not in next_read["arguments"]
        narrow = call_mcp_tool(second, tool, dict(next_read["arguments"], max_age_seconds=90), 31)
        assert narrow["source"] == "cached" and narrow["reads"] == 0 and narrow["jobs"] == []
        warm = call_mcp_tool(second, tool, dict(args, max_age_seconds=90), 1)
        assert warm["source"] == "cached" and warm["reads"] == 0
        assert warm["jobs"] == cold["jobs"] and warm["counts"] == cold["counts"]
        report_metrics("warm", warm)
        repeated = call_mcp_tool(first, tool, dict(args, max_age_seconds=90), 0)
        assert repeated["reads"] == 0 and repeated["jobs"] == warm["jobs"]
        report_metrics("warm_same_process", repeated)
        page = call_mcp_tool(
            second,
            tool,
            dict(
                args,
                page_token=cold["page_token"],
                receipt_detail="full",
                offset=34,
            ),
            2,
        )
        assert page["reads"] == 0 and page["jobs"][0]["dependency_status"] == "unknown"
        assert page["next_offset"] == 36 and page["selected_count"] == size

        write_case(change=True)
        delta = call_mcp_tool(
            first, tool, dict(args, changes_only=True, since_token=cold["page_token"]), 2
        )
        assert delta["changes"] == {"updated": 1} and delta["anomaly_jobs"] == 1, delta
        assert delta["jobs"][0]["job_id"] == "200"
        report_metrics("one_change", delta)
        other_reader = call_mcp_tool(
            second,
            tool,
            dict(
                args,
                changes_only=True,
                since_token=cold["page_token"],
                max_age_seconds=90,
            ),
            38,
        )
        assert other_reader["reads"] == 0 and other_reader["source"] == "cached"
        assert (
            other_reader["jobs"] == delta["jobs"]
            and other_reader["page_token"] == delta["page_token"]
        )

        write_case(change=True, interrupt=True)
        partial = call_mcp_tool(first, tool, args, 3)
        assert partial["status"] == "partial" and partial["reads"] == 3
        assert partial["pending_recheck_count"] == 2 and partial["progress_unavailable"] == 2
        report_metrics("partial", partial)
        write_case(change=True)
        resumed = call_mcp_tool(
            second,
            tool,
            dict(
                args,
                changes_only=True,
                since_token=partial["resume_token"],
                max_age_seconds=90,
            ),
            3,
        )
        assert resumed["status"] == "ok" and resumed["source"] == "resumed"
        assert (
            resumed["freshness"] == "mixed_observation_times"
            and resumed["observed_at"] == partial["observed_at"]
        )
        assert resumed["reads"] == 1 and resumed["counts"] == cold["counts"]
        assert resumed["changes"] == {"updated": 2}
        assert [row["job_id"] for row in resumed["jobs"]] == ["32", "33"]
        report_metrics("resumed", resumed)

        abandoned = server() if size == 1079 else None
        write_case(change=True, hold=True)
        with ThreadPoolExecutor(max_workers=2) as worker:
            future = worker.submit(call_mcp_tool, first, tool, args, 4)
            try:
                deadline = monotonic() + 6
                while not (tmp_path / "entered").exists():
                    assert monotonic() < deadline
                    sleep(0.01)
                waiting = call_mcp_tool(second, tool, dict(args, stale_if_error_seconds=90), 4)
                assert waiting["source"] == "stale" and waiting["reads"] == 0
                assert "refresh_in_progress" in waiting["issues"]
                report_metrics("concurrent", waiting)
                if abandoned:
                    marker = tmp_path / f"hold-reader-{abandoned.pid}"
                    marker.touch()
                    abandoned_call = worker.submit(call_mcp_tool, abandoned, tool, args, 4)
                    while not marker.with_suffix(".entered").exists():
                        assert monotonic() < deadline
                        sleep(0.01)
                    abandoned.kill()
                    with pytest.raises((AssertionError, EOFError, ValueError)):
                        abandoned_call.result(timeout=2)
                    still_available = call_mcp_tool(
                        second, tool, dict(args, stale_if_error_seconds=90), 26
                    )
                    assert still_available["source"] == "stale" and still_available["reads"] == 0
            finally:
                (tmp_path / "release").touch()
                if abandoned:
                    abandoned.kill()
                    abandoned.communicate(timeout=5)
            refreshed = future.result(timeout=8)
        assert refreshed["counts"] == cold["counts"] and refreshed["anomaly_jobs"] == 1

        (cache,) = evidence.glob("status-overviews/*.json")
        cache.write_bytes(cache.read_bytes()[:-12])
        blocked = call_mcp_tool(second, tool, dict(args, page_token=refreshed["page_token"]), 5)
        assert blocked["blockers"] == ["overview_changed_restart_pagination"]
        write_case(change=True)
        recovered = call_mcp_tool(second, tool, args, 6)
        assert recovered["status"] == "ok" and recovered["reads"] == 3
        assert recovered["counts"] == refreshed["counts"]
        report_metrics("recovered_after_corruption", recovered)

        manifest.write_text(
            "job_id\tworkdir\n"
            + "".join(f"{i}\t{i}\n" for i in reversed(range(size + 1)) if i != 201)
        )
        write_case(change=True, membership=True, restart=1, submission=23)
        membership_args = dict(
            args, changes_only=True, since_token=recovered["page_token"], limit=10
        )
        membership = call_mcp_tool(first, tool, membership_args, 7)
        report_metrics("binding_delta", membership)
        assert membership["changes"] == {
            "added": 1,
            "removed": 1,
            "allocation_restarted": 1,
            "job_id_reused": 1,
        }
        assert membership["total"] == size and membership["counts"] == recovered["counts"]
        assert {row["job_id"] for row in membership["jobs"]} == {"1", "2", "201", str(size)}
        assert membership["selected_count"] == 4 and membership["next_offset"] is None
        older = call_mcp_tool(
            second,
            tool,
            dict(args, page_token=recovered["page_token"], receipt_detail="full", offset=0),
            7,
        )
        assert older["reads"] == 0 and older["page_token"] == recovered["page_token"]
        assert older["counts"] == recovered["counts"]
        unrelated = tmp_path / "unrelated" / project.name
        unrelated.mkdir(parents=True)
        (unrelated / manifest.name).write_bytes(manifest.read_bytes())
        refusal = call_mcp_tool(
            second,
            tool,
            dict(args, project_root=str(unrelated), page_token=recovered["page_token"]),
            8,
        )
        assert refusal["blockers"] == ["overview_changed_restart_pagination"]
        manifest.write_text("job_id\tworkdir\n")
        dropped = call_mcp_tool(
            first, tool, dict(membership_args, since_token=membership["page_token"]), 9
        )
        assert dropped["total"] == 0 and dropped["changes"] == {"removed": size}
        assert dropped["reads"] == 0 and dropped["selected_count"] == size
        assert not dropped["execution_performed"]
        assert all(row["status"] == "removed" for row in dropped["jobs"])

        manifest.write_text("job_id\tworkdir\n" + "".join(f"{i}\t{i}\n" for i in range(size)))
        write_case()
        comparison = call_mcp_tool(first, tool, args, 10)
        write_case(ten_percent=True)
        wide_delta = call_mcp_tool(
            second,
            tool,
            dict(
                args,
                changes_only=True,
                since_token=comparison["page_token"],
                limit=10,
            ),
            10,
        )
        assert wide_delta["selected_count"] == size // 10
        assert wide_delta["changes"] == {"updated": size // 10}
        assert wide_delta["next_offset"] == 10
        report_metrics("ten_percent_change", wide_delta)
        fast_anomaly = call_mcp_tool(
            first, tool, dict(args, max_age_seconds=90, anomalies_only=True), 25
        )
        assert fast_anomaly["total"] == size and fast_anomaly["reads"] == 0
        assert fast_anomaly["jobs"] == [] and fast_anomaly["selected_count"] == 0
        report_metrics("warm_anomalies", fast_anomaly)

        if size == 1079:
            native = skill_example(
                "chem-real-compute-orchestration", tool, case="bounded_native_status"
            )
            discovery = call_mcp_tool(first, "chem_compute_list_servers", {"compact": True}, 11)
            assert discovery["status"] == "ok"
            schema = call_mcp_tool(
                first,
                "chem_compute_list_tools",
                {
                    "server": "compute",
                    "tool": tool,
                    "detail": "full",
                },
                12,
            )["tools"][0]["inputSchema"]
            assert native.keys() <= schema["properties"].keys()
            cursor_example = skill_example(
                "chem-real-compute-orchestration", tool, case="project_cursor"
            )
            assert "page_cursor" in schema["properties"]
            cursor_args = dict(
                cursor_example,
                project_root=str(project),
                target="offline-fixture",
                remote_root="/calc",
                manifest_path=manifest.name,
            )
            write_case()
            first_page = call_mcp_tool(first, tool, cursor_args, 28)
            cursor = first_page["next_page_cursor"]
            next_args = {"project_root": str(project), "page_cursor": cursor}
            next_page = call_mcp_tool(second, tool, next_args, 29)
            assert next_page["reads"] == 0
            assert [job["job_id"] for job in next_page["jobs"]] == ["2", "3"]
            other_project = tmp_path / "cursor-other"
            other_project.mkdir()
            bad_project = call_mcp_tool(
                second, tool, dict(next_args, project_root=str(other_project)), 30
            )
            assert bad_project["blockers"] == ["overview_cursor_scope_mismatch"]
            conflict = call_mcp_tool(second, tool, dict(next_args, anomalies_only=True), 31)
            assert conflict["status"] == "blocked"
            for request_id in (32, 33):
                call_mcp_tool(first, tool, cursor_args, request_id)
            expired = call_mcp_tool(second, tool, next_args, 34)
            assert expired["blockers"] == ["overview_changed_restart_pagination"]
            restarted = call_mcp_tool(second, tool, cursor_args, 35)
            assert restarted["jobs"][0]["job_id"] == first_page["jobs"][0]["job_id"]
            assert restarted["jobs"][0]["status"] == first_page["jobs"][0]["status"]
            write_case(native_partial=True)
            partial = call_mcp_tool(first, tool, native, 13)
            assert partial["reads"] == 2
            assert partial["native_evidence_reads"] == {
                "eligible": 2,
                "attempted": 2,
                "recovered": 1,
            }
            by_job = {row["job_id"]: row for row in partial["jobs"]}
            assert by_job["0"]["numerical_evidence"]["force_to_threshold_ratio"] == 1.5
            assert by_job["1"]["read_evidence"]["arguments"]["workdirs"] == ["/calc/1"]
            write_case()
            repaired = call_mcp_tool(first, tool, native, 14)
            assert repaired["native_evidence_reads"]["recovered"] == 2
            assert not repaired["scientific_qualification_passed"]
            write_case(native_timeout=True)
            timed_out = call_mcp_tool(first, tool, native, 16)
            assert timed_out["counts"] == {"running": 2}
            assert timed_out["pending_recheck_count"] == 2 and timed_out["reads"] == 2
            write_case()
            evidence_retry = call_mcp_tool(
                second,
                tool,
                dict(
                    native,
                    changes_only=True,
                    since_token=timed_out["resume_token"],
                    max_age_seconds=60,
                ),
                17,
            )
            assert evidence_retry["source"] == "resumed" and evidence_retry["reads"] == 1
            assert evidence_retry["pending_recheck_count"] == 0
            assert evidence_retry["native_evidence_reads"]["recovered"] == 2

            joined = skill_example(
                "chem-real-compute-orchestration", tool, case="multi_engine_status"
            )
            assert joined.keys() <= schema["properties"].keys()
            joined["project_root"] = str(project)
            write_case(
                records=[
                    dict(
                        task_id="east-vasp",
                        project_root=str(project),
                        job_ids=["0"],
                        context=dict(
                            engine="vasp",
                            target="offline-fixture",
                            remote_root="/calc",
                            remote_workdir="/calc/0",
                        ),
                    ),
                    dict(
                        task_id="west-gaussian",
                        project_root=str(project),
                        job_ids=["0"],
                        context=dict(
                            engine="gaussian",
                            target="offline-other",
                            remote_root="/calc",
                            remote_workdir="/calc/0",
                        ),
                        last_observation=dict(
                            job_ids=["0"],
                            observed_at="2026-01-01T01:00:00+00:00",
                            progress={"opt_step": 2, "scf_cycle": 7},
                        ),
                    ),
                ]
            )
            combined = call_mcp_tool(first, tool, joined, 15)
            assert combined["counts"] == {"running": 2} and combined["reads"] == 2
            by_engine = {row["engine"]: row for row in combined["jobs"]}
            assert by_engine["gaussian"]["recorded_evidence"]["engine_progress"]["opt_step"] == 2
            assert by_engine["gaussian"]["recorded_evidence"]["freshness"] == "historical"
            assert by_engine["gaussian"]["allocation_key"] != by_engine["vasp"]["allocation_key"]
            status_records = json.loads(spec.read_bytes())["records"]
            write_case(records=status_records, hold_site="offline-other")
            partial_site = call_mcp_tool(first, tool, dict(joined, timeout_seconds=1), 39)
            assert (tmp_path / "site-entered").exists()
            assert partial_site["counts"] == {"running": 1, "unknown": 1}
            site_resume = dict(
                joined,
                changes_only=True,
                max_age_seconds=60,
                since_token=partial_site["resume_token"],
            )
            same_site = call_mcp_tool(second, tool, site_resume, 40)
            assert same_site["reads"] == 0 and same_site["issues"] == ["site_refresh_in_progress"]
            assert same_site["resume_token"] == partial_site["resume_token"]
            write_case(records=status_records)
            (tmp_path / "site-release").touch()
            deadline = monotonic() + 2
            while True:
                continued = call_mcp_tool(second, tool, site_resume, 41)
                if continued["reads"]:
                    break
                assert monotonic() < deadline
                sleep(0.01)
            assert continued["counts"] == {"running": 2} and continued["reads"] == 1
            assert continued["changes"] == {"observation_restored": 1}

            anomaly_args = skill_example(
                "chem-real-compute-orchestration", tool, case="live_engine_anomalies"
            )
            assert anomaly_args.keys() <= schema["properties"].keys()
            assert "evidence_stale" in schema["properties"]["anomaly_reasons"]["items"]["enum"]
            anomaly_args["project_root"] = str(project)
            cases = [
                (
                    "gaussian",
                    "offline-fixture",
                    "0",
                    "oxide.log",
                    "Entering Gaussian System\nStep number 4\nError termination\n"
                    "Link1: Proceeding to internal job step number 2\nStep number 1\n"
                    "Entering Link 1 = l502.exe\nCycle 7\nError termination",
                ),
                (
                    "orca",
                    "offline-other",
                    "1",
                    "oxide.out",
                    "Program Version 6.1.0\n****ORCA TERMINATED NORMALLY****\n"
                    "JOB NUMBER 2\nGEOMETRY OPTIMIZATION CYCLE 2\nORCA finished by error termination\n",
                ),
                (
                    "md",
                    "offline-fixture",
                    "2",
                    "oxide.log",
                    "Step Time\n100 0.2\nRestarting from checkpoint\nStep Time\n500 1.0\n"
                    "Step Time\n600 1.2\nStep Time\n700 1.4",
                ),
            ]
            records = []
            for engine, site, job, name, content in cases:
                path = tmp_path / "offline-files" / site / job
                path.mkdir(parents=True)
                (path / name).write_text(content)
                if engine == "md":
                    (path / "oxide.cpt").write_bytes(b"fixture checkpoint metadata only")
                records.append(
                    dict(
                        task_id=engine,
                        project_root=str(project),
                        job_ids=[job],
                        context=dict(
                            engine=engine,
                            target=site,
                            remote_root="/calc",
                            remote_workdir=f"/calc/{job}",
                            input_file={
                                "gaussian": "oxide.gjf",
                                "orca": "oxide.inp",
                                "md": "oxide.tpr",
                            }[engine],
                        ),
                    )
                )
            write_case(records=records)
            current = call_mcp_tool(first, tool, anomaly_args, 18)
            assert current["status"] == "ok" and current["total"] == 3
            assert current["anomaly_reason_counts"] == {"engine_error": 1}
            assert current["jobs"][0]["progress"]["last_reported_cycle"] == 2
            assert not current["jobs"][0]["progress"]["termination_observed"]
            all_rows = call_mcp_tool(
                second,
                tool,
                dict(
                    anomaly_args,
                    page_token=current["page_token"],
                    limit=10,
                    anomalies_only=False,
                    anomaly_reasons=["engine_error"],
                ),
                19,
            )
            assert all_rows["reads"] == 0 and all_rows["selected_count"] == 1
            broad = dict(anomaly_args, anomalies_only=False)
            del broad["anomaly_reasons"]
            evidence = call_mcp_tool(
                second,
                tool,
                dict(
                    broad,
                    page_token=current["page_token"],
                    limit=10,
                ),
                20,
            )
            by_engine = {row["engine"]: row for row in evidence["jobs"]}
            assert by_engine["gaussian"]["progress"]["opt_step"] == 1
            assert by_engine["gaussian"]["progress"]["scf_cycle"] == 7
            assert by_engine["md"]["progress"]["step"] == 600
            assert by_engine["md"]["progress"]["time_ps"] == 1.2
            assert by_engine["md"]["progress"]["checkpoint_present"] is True
            assert current["engine_log_bytes_read"] > 0
            for item in by_engine.values():
                for source in item["engine_evidence"]["files"]:
                    if source["status"] == "observed":
                        assert source["file_version"][2:4] == [source["size_bytes"], source["mtime_ns"]]
            unchanged_logs = call_mcp_tool(
                second,
                tool,
                dict(
                    anomaly_args,
                    changes_only=True,
                    since_token=current["page_token"],
                ),
                36,
            )
            assert unchanged_logs["engine_log_bytes_read"] == 0
            assert unchanged_logs["jobs"] == [] and unchanged_logs["changes"] == {}

            log = tmp_path / "offline-files" / "offline-fixture" / "0" / "oxide.log"
            original = log.stat()
            updated_bytes = log.read_bytes().replace(b"Step number 1", b"Step number 2")
            rotated = log.with_name("rotated.log")
            rotated.write_bytes(updated_bytes)
            os.utime(rotated, ns=(original.st_atime_ns, original.st_mtime_ns))
            rotated.replace(log)
            rotated_status = call_mcp_tool(
                first,
                tool,
                dict(
                    broad,
                    changes_only=True,
                    since_token=unchanged_logs["page_token"],
                ),
                37,
            )
            assert rotated_status["engine_log_bytes_read"] == len(updated_bytes)
            assert rotated_status["changes"] == {"updated": 1}
            assert rotated_status["jobs"][0]["progress"]["opt_step"] == 2
            write_case(records=records, lost_log_site="offline-other")
            failed = call_mcp_tool(
                first,
                tool,
                dict(
                    anomaly_args,
                    changes_only=True,
                    since_token=rotated_status["page_token"],
                ),
                21,
            )
            assert failed["status"] == "partial" and failed["pending_recheck_count"] == 1
            assert failed["jobs"][0]["unconfirmed_anomaly_reasons"] == ["engine_error"]
            assert failed["jobs"][0]["anomaly_reasons"] == ["progress_unavailable"]
            assert failed["jobs"][0]["engine_evidence"]["status"] == "transport_unavailable"
            write_case(records=records, restart=1)
            retry = call_mcp_tool(
                second,
                tool,
                dict(
                    anomaly_args,
                    changes_only=True,
                    since_token=failed["resume_token"],
                    max_age_seconds=60,
                ),
                22,
            )
            assert retry["source"] == "resumed" and retry["reads"] == 2
            assert retry["jobs"][0]["binding_change"] == "allocation_restarted"
            assert retry["jobs"][0]["previous_allocation_anomaly_reasons"] == [
                "progress_unavailable",
                "engine_error",
            ]
            assert retry["jobs"][0]["anomaly_reasons"] == ["engine_error"]
            assert "stdout" not in retry["jobs"][0]["engine_evidence"]

            orca_dir = tmp_path / "offline-files" / "offline-other" / "1"
            (orca_dir / "oxide.out").write_text(
                "Program Version 6.1.0\nGEOMETRY OPTIMIZATION CYCLE 3\n"
                "****ORCA TERMINATED NORMALLY****\n"
            )
            write_case(records=records, restart=1)
            resolved = call_mcp_tool(
                first,
                tool,
                dict(
                    anomaly_args,
                    changes_only=True,
                    since_token=retry["page_token"],
                ),
                23,
            )
            assert resolved["jobs"][0]["cleared_anomaly_reasons"] == ["engine_error"]
            assert resolved["jobs"][0]["progress"]["termination_observed"] is True
            assert resolved["anomaly_jobs"] == 0

            (orca_dir / "oxide.out").unlink()
            (orca_dir / "stderr").write_text("/bin/sh: orca: command not found\n")
            write_case(records=records, states={"1": "FAILED"})
            startup = call_mcp_tool(
                second,
                tool,
                dict(
                    anomaly_args,
                    anomaly_reasons=["startup_symptom"],
                ),
                24,
            )
            assert startup["counts"] == {"failed": 1, "running": 2}
            assert startup["jobs"][0]["engine_evidence"]["startup_symptoms"] == [
                "executable_not_found"
            ]
            assert startup["jobs"][0]["read_evidence"]["arguments"]["task_ids"] == ["orca"]

            old_output = orca_dir / "oxide.out"
            old_output.write_text("****ORCA TERMINATED NORMALLY****\n")
            os.utime(old_output, (1, 1))
            stale_log = call_mcp_tool(
                first,
                tool,
                dict(
                    anomaly_args,
                    anomaly_reasons=["evidence_stale"],
                ),
                27,
            )
            row = stale_log["jobs"][0]
            assert row["progress_status"] == "unavailable"
            assert row["engine_evidence"]["status"] == "predates_allocation"
            assert "termination_observed" not in row["progress"]
    finally:
        for process in (first, second):
            process.kill()
            process.communicate(timeout=10)


def test_saved_status_recovers_only_the_exact_committed_event_snapshot(overview, tmp_path, monkeypatch):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    mod, _ = overview
    config = load_mcp_module("project_monitor_config")
    storage = load_mcp_module("monitor_storage")
    values = load_mcp_module("project_monitor_values")
    tool = "chem_compute_project_status"
    args = skill_example("chem-real-compute-orchestration", tool, case="saved_status_overview")
    args.update(project_root=str(tmp_path))
    monkeypatch.delenv("CHEM_COMPUTE_TASK_AUTHORITY_DSN", raising=False)
    folder = config._monitor_directory(args, args["monitor_id"])
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = dict(
        status="partial", target="fixture", observed_at=values._utc_now(),
        queue={"completeness": "complete", "jobs": []},
        jobs={
            "lookup_by_job": {
                "101": dict(JobId="101", WorkDir="/calc/a", JobState="FAILED", ExitCode="1:0",
                            StartTime="2025-10-10T12:00:00", detail_source="scontrol"),
                "102": None,
            },
            "errors_by_job": {"102": {"failure_class": "scheduler_job_not_found"}},
        },
        transport_receipt={"status": "fixture", "execution_location": "fixture"},
    )
    digest = mod._hash(snapshot)
    state = dict(
        schema_version=values.MONITOR_SCHEMA, monitor_id=args["monitor_id"],
        project_root=str(tmp_path.resolve()), status="interrupted", last_snapshot_sha256=digest,
        settings=dict(target="fixture", remote_root="/calc", job_ids=["101", "102"],
                      workdirs=["/calc/a", "/calc/b"], poll_seconds=30),
    )
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
           "CHEM_COMPUTE_TASK_AUTHORITY_DSN": ""}
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        storage.write(folder, "process.json", {"pid": server.pid})
        storage.write(folder, "state.json", state)
        old = dict(snapshot, observed_at="2025-10-11T00:00:00Z")
        storage.write(folder, f"snapshot-{mod._hash(old)}.json", old, immutable=True)
        missing = call_mcp_tool(server, tool, args, 2)
        assert missing["blockers"] == ["monitor_snapshot_missing"]
        storage.write(folder, f"snapshot-{digest}.json", snapshot, immutable=True)
        recovered = call_mcp_tool(server, tool, args, 3)
        assert recovered["status"] == "partial", recovered.get("blockers")
        assert recovered["snapshot_sha256"] == digest and recovered["snapshot_ref"].endswith("/" + digest)
        assert "monitor_latest_missing_event_snapshot_verified" in recovered["issues"]
        assert recovered["freshness"] == "historical" and not recovered["execution_performed"]
        assert recovered["counts"] == {"failed": 1, "unknown": 1}
        by_job = {row["job_id"]: row for row in recovered["jobs"]}
        assert by_job["101"]["scheduler_terminal_confirmed"]
        assert "scheduler_job_not_found" in by_job["102"]["warnings"]
        assert missing["calculation_status"] == "unknown" and not missing["retry_submission_permitted"]
        assert missing["next_action"] == "verify_monitor_binding_and_recheck_existing_jobs"
        assert storage.read(folder, "latest_snapshot.json") is None
        storage.write(folder, "latest_snapshot.json", old)
        refused = call_mcp_tool(server, tool, args, 4)
        assert refused["blockers"] == ["monitor_snapshot_hash_mismatch"]
