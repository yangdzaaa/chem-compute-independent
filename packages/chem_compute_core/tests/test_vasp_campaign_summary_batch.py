"""Campaign summaries isolate malformed rows and preserve input failures."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
from servers import vasp


def _healthy_row(workdir):
    return {
        "workdir": workdir,
        "name": "relax",
        "files": {name: {"exists": True, "size": 1} for name in ("OUTCAR", "OSZICAR", "CONTCAR")},
        "outcar_summary": {
            "completed": True,
            "reached_required_accuracy": True,
            "nelm_reached": False,
            "error_markers": [],
        },
        "outcar_tail": (
            "reached required accuracy - stopping structural energy minimisation\n"
            "General timing and accounting informations for this job:\n"
        ),
        "stderr_summary": {"markers": []},
        "metrics": {"ionic_steps": 1, "energy_toten_ev": -2.5},
        "family_inputs": {"metadata": {"task_family": "relax"}, "incar_text": "NSW=40"},
    }


def test_progress_files_are_not_a_live_scheduler_observation(tmp_path):
    directory = tmp_path / "static"
    directory.mkdir()
    (directory / "INCAR").write_text("NSW=0\n")
    (directory / "OUTCAR").write_text("Iteration 1( 1)\n")
    (directory / "OSZICAR").write_text("DAV:   1 -2.2\n")
    local = vasp.classify_vasp_task_dir(directory, {})
    remote = vasp.classify_remote_campaign_summary({
        "workdir": str(directory), "files": local["files"], "metrics": local["metrics"],
    }, {})
    for task in (local, remote):
        assert task["state"] == "unverified"
        assert vasp.next_vasp_stage_action(task["state"]) == "check_job_status"
        vasp.apply_scheduler_state_to_campaign_tasks([task], [
            {"workdir": str(directory), "job_id": "7", "state": "RUNNING"},
        ])
        assert task["state"] == "running"


def _read_force_pair(path):
    from servers.vasp_campaign_snapshot import classify_remote_campaign_summary

    script = vasp.build_remote_campaign_summary_script([str(path)], remote_root=str(path))
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True, timeout=30)
    assert "Selective dynamics" not in result.stdout
    remote = classify_remote_campaign_summary(json.loads(result.stdout), {})["metrics"]
    local = vasp.classify_vasp_campaign({"backend": "local", "task_dirs": [str(path)]})
    return local["tasks"][0]["metrics"], remote


def test_campaign_force_basis_on_local_and_remote_summary(tmp_path):
    (tmp_path / "INCAR").write_text("NSW=20; EDIFFG= -2D-2 ! signed force target\n")
    header = "H2\n1\n1 1 0\n0 1 0\n0 0 1\nH\n2\nSelective dynamics\nDirect\n0 0 0 F F F\n"
    table = "POSITION TOTAL-FORCE (eV/Angst)\n---\n0 0 0 3 0 0\n0 0 .5 .01 0 0\n---\n"
    (tmp_path / "OUTCAR").write_text(table)
    for flags, target in (("T T T", .01), ("T F F", .01 / 2**.5)):
        (tmp_path / "POSCAR").write_text(header + f"0 0 .5 {flags}\n")
        for metrics in _read_force_pair(tmp_path):
            assert metrics["max_force_ev_per_ang"] == 3
            assert metrics["active_max_force_ev_per_ang"] == pytest.approx(target)
            assert metrics["max_force_atom_1based"] == 1
            assert metrics["active_max_force_atom_1based"] == 2
            assert metrics["latest_force_block_complete"] is True
            assert metrics["ediffg"] == -.02
    (tmp_path / "OUTCAR").write_text(table + "POSITION TOTAL-FORCE\n---\n0 0 0 1 0 0\n")
    for metrics in _read_force_pair(tmp_path):
        assert metrics["latest_force_block_complete"] is False
        assert metrics["active_max_force_ev_per_ang"] is None
    (tmp_path / "OUTCAR").write_text(table + " vasp.6\n")
    for metrics in _read_force_pair(tmp_path):
        assert metrics["max_force_ev_per_ang"] is None
    (tmp_path / "OUTCAR").write_text(table)
    (tmp_path / "POSCAR").write_text("invalid\n")
    (tmp_path / "INCAR").write_text("EDIFFG=NaN\n")
    for metrics in _read_force_pair(tmp_path):
        assert metrics["max_force_ev_per_ang"] == 3
        assert metrics["active_max_force_ev_per_ang"] is None and metrics["ediffg"] is None


def test_explicit_empty_manifest_never_expands_to_project(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "INCAR").write_text("NSW=0\n")
    manifest = tmp_path / "empty.tsv"
    manifest.write_text("task_id\tworkdir\n")
    args = dict(target="test-cluster", backend="remote", remote_fixture_mode="local_snapshot",
                remote_root=str(tmp_path), project_root=str(tmp_path), manifest_path=str(manifest))
    for backend in ("remote", "local"):
        result = vasp.classify_vasp_campaign({**args, "backend": backend})
        assert not result["tasks"] and result["count"] == 0


@pytest.mark.parametrize("backend", ["local", "remote"])
def test_campaign_inventory_preserves_object_and_surfaces_each_bad_record(tmp_path, backend):
    path = tmp_path / "wave 1" / "run" / "surface" / "Cu,001"
    path.mkdir(parents=True)
    (path / "INCAR").write_text("NSW=0\n")
    name = path.relative_to(tmp_path).as_posix()
    args = dict(backend=backend, project_root=str(tmp_path), remote_root=str(tmp_path),
                remote_fixture_mode="local_snapshot", include_scheduler_state=False)
    manifest = tmp_path / "tasks.csv"
    for options in ({}, {"task_dirs": [name]}, {"task_dirs": [name + "/INCAR"]}):
        result = vasp.classify_vasp_campaign({**args, **options})
        assert result["status"] == "ok" and result["count"] == 1
        assert result["tasks"][0]["workdir"] == str(path)
    for text in (
        f'\ufeffid,workdir\r\n1,"{name}"\r\n',
        f'site\toutput\nCu\t{name}/INCAR\n',
        json.dumps({"tasks": [{"output": name}]}),
        json.dumps([name, name + "/INCAR"]),
    ):
        manifest.write_text(text)
        result = vasp.classify_vasp_campaign({**args, "manifest_path": str(manifest)})
        assert result["status"] == "ok" and result["count"] == 1
        assert result["tasks"][0]["workdir"] == str(path)
    manifest.write_text(f"# selected structures\n\nid\tworkdir\n1\t{name}\n2\n3\t\n")
    partial = vasp.classify_vasp_campaign_dag({**args, "manifest_path": str(manifest)})
    assert partial["status"] == "partial" and len(partial["tasks"]) == 1
    assert [row["row"] for row in partial["inventory_errors"]] == [5, 6]
    assert partial["can_promote_to_success"] is False
    for invalid in (
        'id,other\nwrong,run\n',
        'id,workdir,path\n1,wrong,run\n',
        'id,workdir\n1,"broken\n',
        'id,workdir,Workdir\n1,x,y\n',
        '{"tasks": {"workdir": "wrong"}}',
        '{"tasks": [], "task_dirs": ["other"]}',
        '{"tasks": [], "tasks": ["other"]}',
        '[{"workdir": false}]',
        'not-json-or-header',
    ):
        manifest.write_text(invalid)
        failed = vasp.classify_vasp_campaign({**args, "manifest_path": str(manifest)})
        assert failed["status"] == "BLOCK" and not failed["tasks"], invalid
        assert failed["blockers"] == ["campaign_inventory_unverified"]


def test_fast_inventory_avoids_unused_directories_and_rejects_partial_transport(tmp_path, monkeypatch):
    import tempfile

    from servers import vasp_campaign_paths, vasp_campaign_snapshot

    args = dict(backend="remote", target="fixture", project_root="/project",
                remote_root="/project", include_scheduler_state=False)
    completed = dict(status="completed", exit_code=0, stdout="/project/run\n")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(vasp_campaign_snapshot, "fetch_remote_campaign_task_summaries",
                        lambda *args, **kwargs: [{"workdir": "/project/run", "state": "finished"}])
    for change in (dict(exit_code=1), dict(timed_out=True), dict(stderr_truncated=True),
                   dict(exit_code=None), dict(stdout="/other/run\n"), {}):
        monkeypatch.setattr(vasp_campaign_paths, "run_remote_process",
                            lambda response={**completed, **change}, **kw: response)
        result = vasp.classify_vasp_campaign(args)
        assert result["status"] == ("BLOCK" if change else "ok"), change
        assert not result.get("snapshot_root")
    assert not list(tmp_path.glob("chem_compute_vasp_campaign_*"))


@pytest.mark.parametrize("transport", [
    {"status": "failed", "failure_class": "timeout"},
    {"status": "completed", "stdout": "/project/a", "stdout_truncated": True},
    {"status": "completed", "stdout": "\n".join(f"/project/run-{i}" for i in range(501))},
])
def test_campaign_discovery_never_certifies_incomplete_inventory(transport, monkeypatch):
    from servers import vasp_campaign_paths

    monkeypatch.setattr(vasp_campaign_paths, "run_remote_process", lambda **_: transport)
    result = vasp.classify_vasp_campaign_dag({
        "backend": "remote", "target": "test-cluster", "project_root": "/project",
        "remote_root": "/project", "include_scheduler_state": False,
    })
    assert result["status"] == "BLOCK" and result["blockers"] == ["campaign_inventory_unverified"]
    assert not result["tasks"]


def test_same_basename_isolated_between_remote_snapshot_tasks(tmp_path):
    from _mcp_test_helpers import write_completed_vasp_task, write_minimal_vasp_input_set

    first, second = (tmp_path / name / "static" for name in ("support", "adsorbate"))
    write_completed_vasp_task(first, task_family="static", logical_task_id="slab")
    write_minimal_vasp_input_set(second)
    args = dict(target="test-cluster", backend="remote", remote_fixture_mode="local_snapshot",
                remote_root=str(tmp_path), task_dirs=[str(first), str(second)])
    result = vasp.classify_vasp_campaign(args)
    assert result["count"] == 2
    a, b = result["tasks"]
    assert (a["workdir"], b["workdir"]) == (str(first), str(second))
    assert a["state"] == "finished" and b["state"] == "not_started"
    assert a["snapshot_workdir"] != b["snapshot_workdir"]
    assert not b["files"]["OUTCAR"]["exists"]


def test_remote_campaign_limits_resolved_reads_and_keeps_healthy_siblings(tmp_path, monkeypatch):
    from servers import vasp_campaign_snapshot

    project = tmp_path / "project"
    static = project / "static"
    static.mkdir(parents=True)
    (static / "INCAR").write_text("NSW=0\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "OUTCAR").write_text("inaccessible\n")
    linked = project / "linked"
    linked.symlink_to(outside, target_is_directory=True)
    mixed = project / "mixed"
    mixed.mkdir()
    (mixed / "OUTCAR").symlink_to(outside / "OUTCAR")
    script = vasp.build_remote_campaign_summary_script(
        list(map(str, (static, linked, mixed))), remote_root=str(project)
    )
    stdout = subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True, timeout=30).stdout
    assert "inaccessible" not in stdout
    monkeypatch.setattr(vasp_campaign_snapshot, "run_remote_process",
                        lambda **kwargs: {"status": "completed", "exit_code": 0, "stdout": stdout})
    tasks = vasp.fetch_remote_campaign_task_summaries(
        "test-cluster", list(map(str, (static, linked, mixed))), 20, {}, remote_root=str(project),
    )
    assert tasks[0]["state"] == "not_started"
    assert [row["remote_error"] for row in tasks[1:]] == ["remote_path_outside_configured_root"] * 2


def test_monitor_offline_selection_skips_scheduler_and_isolates_missing_observation(tmp_path, monkeypatch):
    from servers import vasp_campaign_monitor, vasp_campaign_paths

    task = tmp_path / "relax"
    task.mkdir()
    (task / "INCAR").write_text("NSW=3\n")
    args = dict(target="test-cluster", backend="remote", remote_fixture_mode="local_snapshot",
                remote_root=str(tmp_path), task_dirs=[str(task)], include_scheduler_state=False,
                stage_rules=[{"stage": "static", "path": "static", "task_family": "static"}])
    monkeypatch.setattr(vasp_campaign_monitor, "_scheduler_snapshot",
                        lambda *_: pytest.fail("scheduler explicitly disabled"))

    def timeout(**kwargs):
        assert kwargs["remote_root"] == str(tmp_path)
        return {"status": "failed", "execution": {"failure_class": "timeout"}}

    monkeypatch.setattr(vasp_campaign_paths, "snapshot_remote_single_vasp_workdir", timeout)
    result = vasp.monitor_vasp_campaign_readonly(args)
    assert result["queue"]["status"] == result["nodes"]["status"] == "not_requested"
    assert result["status"] == result["stage_dag"]["status"] == "partial"
    stage = result["stage_dag"]["tasks"][0]["stages"][1]
    assert stage["state"] == "unverified" and stage["next_action"] == "retry_observation"
    assert stage["remote_error"] == "timeout"


@pytest.fixture
def fetch(monkeypatch):
    builds = []

    def fake_build(workdirs):
        builds.append(list(workdirs))
        return "fixture summary command"

    monkeypatch.setattr('servers.vasp_campaign_snapshot.build_remote_campaign_summary_script', fake_build)

    def run(workdirs, rows=(), *, stdout=None):
        if stdout is None:
            stdout = "\n".join(json.dumps(row) for row in rows)
        monkeypatch.setattr(
            'servers.vasp_campaign_snapshot.run_remote_process',
            lambda **_kwargs: {"status": "completed", "exit_code": 0, "stdout": stdout, "stderr": ""},
        )
        return vasp.fetch_remote_campaign_task_summary_batch("fixture-target", workdirs, 30, {})

    run.builds = builds
    return run


def test_scheduler_can_add_descendants_without_expanding_into_siblings():
    names = ["/campaign", "/campaign/b", "/campaign/a/static", "/campaign/a2"]
    jobs = [dict(job_id=str(i), workdir=path, state="RUNNING") for i, path in enumerate(names)]
    for queue in [jobs, jobs[::-1]]:
        tasks = [{"workdir": "/campaign/a", "state": "finished"}]
        vasp.apply_scheduler_state_to_campaign_tasks(tasks, queue, add_scheduler_only_tasks=True)
        assert [(t["workdir"], t["state"]) for t in tasks] == [
            ("/campaign/a", "finished"), ("/campaign/a/static", "running"),
        ]


@pytest.mark.parametrize("change", [
    {"exit_code": 1}, {"exit_code": None}, {"exit_code": False},
    {"timed_out": True}, {"stdout_truncated": True}, {"stderr_truncated": True}, {"truncated": True},
])
def test_campaign_batch_requires_complete_transport(change, monkeypatch):
    path = "/campaign/a/relax"
    reply = {"status": "completed", "exit_code": 0, "stdout": json.dumps(_healthy_row(path)), **change}
    monkeypatch.setattr("servers.vasp_campaign_snapshot.run_remote_process", lambda **kwargs: reply)
    task, = vasp.fetch_remote_campaign_task_summary_batch("fixture", [path], 30, {})
    assert task["state"] == "blocked" and task["remote_error"] == "remote_summary_transport_incomplete"


def _assert_isolated(tasks, bad="/campaign/a/relax", good="/campaign/b/relax"):
    assert len(tasks) == 2
    by_path = {task["source_workdir"]: task for task in tasks}
    assert set(by_path) == {bad, good}
    assert by_path[bad]["state"] == "blocked"
    assert by_path[good]["state"] == "finished"


@pytest.mark.parametrize("broken_kind", ["malformed", "recursion"])
def test_bad_json_does_not_swallow_healthy_rows(fetch, broken_kind):
    paths = ["/campaign/a/relax", "/campaign/b/relax"]
    broken = '{"workdir":'
    if broken_kind == "recursion":
        depth = 10_000
        broken = '{"nested":' + "[" * depth + "0" + "]" * depth + "}"
        with pytest.raises(RecursionError):
            json.loads(broken)
    stdout = broken + "\n" + json.dumps(_healthy_row(paths[1]))

    _assert_isolated(fetch(paths, stdout=stdout))


@pytest.mark.parametrize(
    "field",
    ["files", "outcar_summary", "stderr_summary", "metrics", "family_inputs", "metadata"],
)
@pytest.mark.parametrize("invalid", [None, [], "broken", 7])
def test_wrong_object_type_blocks_only_its_own_path(fetch, field, invalid):
    paths = ["/campaign/a/relax", "/campaign/b/relax"]
    bad = _healthy_row(paths[0])
    if field == "metadata":
        bad["family_inputs"][field] = invalid
    else:
        bad[field] = invalid

    tasks = fetch(paths, [bad, _healthy_row(paths[1])])

    _assert_isolated(tasks)
    assert next(task for task in tasks if task["source_workdir"] == paths[0])["remote_error"] == (
        "remote_summary_invalid_row"
    )


@pytest.mark.parametrize("field", ["completed", "reached_required_accuracy"])
def test_string_false_completion_evidence_cannot_finish_a_task(fetch, field):
    path = "/campaign/a/relax"
    row = _healthy_row(path)
    row["outcar_summary"][field] = "false"

    tasks = fetch([path], [row])

    assert len(tasks) == 1
    assert tasks[0]["source_workdir"] == path
    assert tasks[0]["state"] == "blocked"
    assert tasks[0]["remote_error"] == "remote_summary_invalid_row"


@pytest.mark.parametrize("unknown", ["/other/relax", None, 7, ["/campaign/a/relax"]])
def test_unknown_or_nonstring_response_paths_are_ignored(fetch, unknown):
    path = "/campaign/a/relax"
    tasks = fetch([path], [_healthy_row(unknown), _healthy_row(path)])

    assert len(tasks) == 1
    assert tasks[0]["source_workdir"] == path
    assert tasks[0]["state"] == "finished"


@pytest.mark.parametrize("duplicate", ["healthy-first", "healthy-last", "both-healthy"])
def test_duplicate_responses_block_instead_of_selecting_a_successful_row(fetch, duplicate):
    paths = ["/campaign/a/relax", "/campaign/b/relax"]
    healthy = _healthy_row(paths[0])
    error = {"workdir": paths[0], "family_error": "fixture input unreadable"}
    duplicates = [healthy, error] if duplicate == "healthy-first" else [error, healthy]
    if duplicate == "both-healthy":
        duplicates = [healthy, copy.deepcopy(healthy)]

    tasks = fetch(paths, [*duplicates, _healthy_row(paths[1])])

    _assert_isolated(tasks)
    assert next(task for task in tasks if task["source_workdir"] == paths[0])["remote_error"] == (
        "remote_summary_duplicate_row"
    )


def test_response_order_follows_requested_paths(fetch):
    paths = [f"/campaign/{name}/relax" for name in ("a", "b", "c")]

    tasks = fetch(paths, [_healthy_row(path) for path in reversed(paths)])

    assert [task["source_workdir"] for task in tasks] == paths
    assert all(task["state"] == "finished" for task in tasks)


def test_missing_response_is_restored_at_its_requested_position(fetch):
    paths = ["/campaign/a/relax", "/campaign/b/relax"]

    tasks = fetch(paths, [_healthy_row(paths[1])])

    assert [task["source_workdir"] for task in tasks] == paths
    _assert_isolated(tasks)
    assert tasks[0]["remote_error"] == "remote_summary_missing_row"


@pytest.mark.parametrize("missing", [False, True])
def test_duplicate_requests_read_once_and_return_each_original_item(fetch, missing):
    paths = ["/campaign/a/relax", "/campaign/b/relax", "/campaign/a/relax"]
    rows = [_healthy_row(paths[1])]
    if not missing:
        rows.append(_healthy_row(paths[0]))

    tasks = fetch(paths, rows)

    assert fetch.builds == [[paths[0], paths[1]]]
    assert [task["source_workdir"] for task in tasks] == paths
    assert tasks[0]["state"] == tasks[2]["state"] == ("blocked" if missing else "finished")
    assert tasks[1]["state"] == "finished"


@pytest.mark.parametrize("scheduler_state", ["RUNNING", "PENDING"])
@pytest.mark.parametrize("failure", ["remote-input", "remote-missing", "local-input"])
def test_scheduler_activity_does_not_hide_blocked_input_evidence(
    tmp_path, scheduler_state, failure
):
    path = str(tmp_path / "relax")
    if failure == "local-input":
        workdir = Path(path)
        workdir.mkdir()
        (workdir / "INCAR").mkdir()
        task = vasp.classify_vasp_task_dir(workdir, {})
        assert "campaign_family_input_failed" in task["stderr_markers"]
    elif failure == "remote-input":
        task = vasp.classify_remote_campaign_summary(
            {"workdir": path, "family_error": "campaign_family_input_unreadable:INCAR"}, {}
        )
    else:
        task = vasp.remote_campaign_summary_error_task(path, "remote_summary_missing_row")
    before = copy.deepcopy(task)

    vasp.apply_scheduler_state_to_campaign_tasks(
        [task], [{"workdir": path, "state": scheduler_state, "job_id": "123", "name": "job"}]
    )

    assert task["state"] == "blocked"
    assert task["stderr_markers"] == before["stderr_markers"]
    assert task.get("remote_error") == before.get("remote_error")
    assert task["scheduler_state"] == scheduler_state
    assert task["scheduler_job_id"] == "123"
    assert task["scheduler_job_name"] == "job"


@pytest.mark.parametrize("scheduler_state", ["RUNNING", "PENDING"])
@pytest.mark.parametrize("initial", ["finished", "continuable"])
def test_scheduler_activity_still_overrides_healthy_task_state(scheduler_state, initial):
    path = "/campaign/a/relax"
    row = _healthy_row(path)
    if initial == "continuable":
        row["outcar_summary"]["completed"] = False
    task = vasp.classify_remote_campaign_summary(row, {})
    assert task["state"] == initial

    vasp.apply_scheduler_state_to_campaign_tasks(
        [task], [{"workdir": path, "state": scheduler_state, "job_id": "123", "name": "job"}]
    )

    assert task["state"] == scheduler_state.lower()
    assert task["scheduler_state"] == scheduler_state
    assert task["scheduler_job_id"] == "123"
