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
    assert stale["status"] == "blocked" and len(calls) == 4


def test_task_selection_is_scoped_and_preserves_unknowns(overview, monkeypatch):
    mod, args = overview

    def page(query, limit):
        assert query["engine"] == "vasp"
        record = dict(
            project_root=query["project_root"],
            task_id="a",
            job_ids=["8"],
            context={"remote_workdir": "/calc/run", "target": "default", "remote_root": "/calc"},
        )
        uncertain = dict(record, task_id="b", job_ids=["9"], submission_uncertain=True)
        return dict(
            entries=[dict(payload=dict(record=r)) for r in (record, uncertain)], has_more=True
        )

    monkeypatch.setattr(mod, "read_task_authority_page", page)
    result = mod.project_status_overview(dict(args, task_ids=["a", "b"], execute=False))
    assert (
        result["status"] == "planned" and result["total"] == 1 and result["skipped_tasks"] == ["b"]
    )
    result = mod.project_status_overview(dict(args, task_ids=["a"], target="other", execute=False))
    assert result["status"] == "blocked"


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


def test_monitor_overview_cannot_update_or_publish_stale_state(overview, monkeypatch, tmp_path):
    mod, args = overview
    control = load_mcp_module("project_monitor_control")
    values = load_mcp_module("project_monitor_values")
    monkeypatch.setattr(control, "_monitor_directory", lambda *_: tmp_path)
    monkeypatch.setattr(
        control, "_refresh_worker_state", lambda *_: pytest.fail("wrote worker state")
    )
    monkeypatch.setattr(
        control, "_refresh_notification_delivery", lambda *_: pytest.fail("sent notification")
    )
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
    result = mod.project_status_overview(args)
    assert result["counts"] == {"unknown": 1} and result["source"] == "monitor"
    assert mod.project_status_overview(dict(args, project_root=str(tmp_path.parent)))[
        "blockers"
    ] == ["monitor_project_mismatch"]
    path.write_bytes(values._json_bytes(dict(snapshot, target="other")))
    assert mod.project_status_overview(args)["blockers"] == ["monitor_snapshot_hash_mismatch"]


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
    assert result["reads"] == 2 and result["status"] == "partial"


def _pending(count=33):
    return dict(
        status="ok", completeness="complete",
        jobs=[dict(job_id=str(i), workdir=f"/calc/{i}", state="PENDING", reason="Resources")
              for i in range(count)],
    )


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
    assert mod.project_status_overview(delta)["status"] == "blocked"
    assert mod.project_status_overview(dict(delta, target="elsewhere"))["status"] == "blocked"
    assert len(calls) == 2


def test_timeout_fallback_is_dated_opt_in_and_does_not_overwrite_baseline(overview, monkeypatch):
    mod, args = overview
    args.update(expected_jobs={str(i): str(i) for i in range(33)}, timeout_seconds=2)
    replies = iter([_pending(), dict(status="remote_unreachable"), dict(status="remote_unreachable"),
                    dict(status="permission_denied")])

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
    result = mod.project_status_overview(dict(
        args, changes_only=True, since_token=first["page_token"], stale_if_error_seconds=90
    ))
    assert result["source"] == "stale" and result["status"] == "partial"
    assert result["changes_unavailable"] and not result["jobs"]
    assert result["page_token"] == first["page_token"] and result["reads"] == 1


def test_single_snapshot_timeout_respects_stale_deadline(overview, monkeypatch):
    mod, args = overview
    args.update(expected_jobs={"1": "1"}, stale_if_error_seconds=60)
    replies = iter([dict(status="ok"), dict(status="failed", deadline_exceeded=True),
                    dict(status="failed", deadline_exceeded=True)])
    monkeypatch.setattr(mod, "lifecycle_delegate_tool", lambda **kw: dict(result=next(replies)))
    monkeypatch.setattr(mod, "_summary", lambda snapshot, job, path: dict(
        job_id=job, workdir=path, status="pending", identity="matched"
    ))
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
