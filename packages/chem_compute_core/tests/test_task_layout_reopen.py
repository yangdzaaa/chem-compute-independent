"""Public layout moves must preserve task identity across program restarts."""

import hashlib
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module
from chem_compute_ops.project_task_store import latest_task, save_task_event

pytest_plugins = ["test_project_execution_flow"]


def _tasks(project, **kwargs):
    server, args, _ = project
    response = server.invoke_mcp_tool(
        "compute", "chem_compute_project_tasks", server.build_tools("compute"),
        {"project_root": args["project_root"], **kwargs}, execution_mode="assist",
    )
    assert response["call_status"] == "ok", response.get("error")
    return response["payload"]


def test_move_relative_run_named_after_task_family_then_resume(project, monkeypatch):
    root = Path(project[1]["project_root"])
    source = root / "relax"
    source.mkdir()
    payload = b"NSW=8\n"
    (source / "INCAR").write_bytes(payload)
    args = dict(project_root=str(root), task_id="relax", engine="vasp", backend="local",
                task_family="relax", display_name="relax", workdir=str(source),
                input_path="relax/INCAR", input_paths=["relax/INCAR"])
    receipt = dict(status="prepared", input_identity={"INCAR": {
        "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload),
    }})
    reference = save_task_event(args, action="prepare", result=receipt)
    other = {**args, "task_id": "other", "workdir": str(root / "02_模型"),
             "input_path": "02_模型/INCAR", "input_paths": ["02_模型/INCAR"]}
    save_task_event(other, action="prepare", result=receipt)
    prior = latest_task(other)
    destination = "03_计算/Cu111_结构优化_01"
    move = dict(view="organize", layout_moves=[dict(source="relax", destination=destination, reason="flatten")])
    preview = _tasks(project, **move)
    assert preview["status"] == "planned" and (source / "INCAR").read_bytes() == payload
    with monkeypatch.context() as patch:
        def interrupt(*_):
            raise ValueError("migration_state_conflict")
        patch.setattr(load_mcp_module("project_layout_migration"), "rebind_records", interrupt)
        assert _tasks(project, **move, execute=True)["status"] == "blocked"
    moved = root / destination
    assert (moved / "INCAR").read_bytes() == payload
    finished = _tasks(project, **move, execute=True)
    assert finished["status"] == "organized", finished
    assert finished["moves"][0]["destination"] == preview["moves"][0]["destination"]
    original = _tasks(project, view="full", record_ref=reference)["task"]
    current = _tasks(project, view="full", task_id="relax")["task"]
    assert original["context"]["input_path"] == "relax/INCAR"
    assert current["calculation_id"] == original["calculation_id"]
    assert current["context"]["task_family"] == current["context"]["display_name"] == "relax"
    assert current["context"]["input_paths"] == [destination + "/INCAR"]
    assert current["context"]["input_path"] == destination + "/INCAR"
    assert current["context"]["workdir"] == str(moved)
    assert latest_task(other) == prior
    assert _tasks(project, **move, execute=True)["status"] == "organized"
    assert latest_task(args)["event_id"] == current["event_id"]


def test_prepared_relative_sources_move_without_losing_identity_or_archiving_live_inputs(project):
    from chem_compute_campaign.project_workbench import build_project_engines
    from chem_compute_ops.project_application import ProjectApplication
    from chem_compute_ops.project_execution import ProjectExecutionRuntime, source_inputs_current

    root = Path(project[1]["project_root"])
    source = root / "inputs" / "water.gjf"
    source.parent.mkdir()
    data = b"%nprocshared=1\n%mem=1GB\n#p hf/sto-3g sp\n\nwater\n\n0 1\nO 0.0 0.0 0.0\nH 0.0 0.0 0.95\nH 0.0 0.9 -0.3\n\n"
    source.write_bytes(data)
    config = dict(backend="remote", target="fixture", remote_root="/fixture/project",
                  resources=dict(nodes=1, ntasks=1, mem="1GB", partition="test", walltime="00:01:00"))

    def reopen():
        return ProjectApplication(root, configuration=config, engines=build_project_engines(ProjectExecutionRuntime()))

    first = reopen().call("prepare", dict(task_id="water", engine="gaussian", input_file="inputs/water.gjf",
                                          display_name="水分子_单点", remote_name="water_sp", execute=True))
    assert first["status"] == "prepared", first.get("blockers")
    archive = dict(view="organize", layout_moves=[dict(
        source="inputs", destination="回收站/retired/inputs.tar.gz", reason="remove old files", archive=True,
    )])
    for execute in (False, True):
        assert _tasks(project, **archive, execute=execute)["moves"][0]["state"] == "pending_reference"
        assert source.read_bytes() == data
    dest = "02_模型/Water"
    result = _tasks(project, view="organize", execute=True, layout_moves=[
        dict(source="inputs", destination=dest, reason="organize inputs"),
    ])
    assert result["status"] == "organized"
    app = reopen()
    record = app.task("water")
    original = _tasks(project, view="full", record_ref=first["task_record_ref"])["task"]
    path = dest + "/water.gjf"
    for key in ("source_input_identity", "source_input_observations"):
        assert record["preparation_plan"][key] == {path: original["preparation_plan"][key]["inputs/water.gjf"]}
    assert (root / path).read_bytes() == data
    assert source_inputs_current(root, record["preparation_plan"]["source_input_identity"])
    assert not app.call("tasks", {"view": "summary"})["tasks"][0]["check_stale"]
    (root / path).write_bytes(data.replace(b"0.95", b"0.96"))
    assert app.call("tasks", {"view": "summary"})["tasks"][0]["check_stale"]
    assert not source_inputs_current(root, record["preparation_plan"]["source_input_identity"])


def _legacy_task(directory, task_id, index):
    return dict(project_root=str(directory.parent), version="chem.compute.task.v1",
                task_id=task_id, event_id=str(index) * 32, recorded_at_ns=index,
                action="status", status="completed", context=dict(engine="vasp", workdir=str(directory)),
                job_ids=[str(index)], scheduler_terminal_confirmed=True)


def test_organize_imports_each_task_by_verified_record_identity(project):
    import json

    root = Path(project[1]["project_root"])
    legacy = root / "legacy"
    legacy.mkdir()
    expected = {}
    for index, task_id in enumerate(["alpha", "beta"], 1):
        expected[task_id] = _legacy_task(legacy, task_id, index)
        # File stems are deliberately unrelated to task IDs.
        (legacy / f"source-{index}.json").write_text(json.dumps(expected[task_id]))
    dest = "03_计算/Cu111_结构优化_01"
    request = dict(view="organize", legacy_record_paths=["legacy"],
                   layout_moves=[dict(source="legacy", destination=dest, reason="reopen")])
    assert _tasks(project, **request)["status"] == "planned"
    assert not _tasks(project)["tasks"]
    done = _tasks(project, **request, execute=True)
    assert done["status"] == "organized", done
    assert _tasks(project, **request, execute=True)["imported_records"] == done["imported_records"]
    assert _tasks(project)["total"] == 2
    for receipt in done["imported_records"]:
        (task_id,) = receipt["task_ids"]
        original = expected[task_id]
        current = _tasks(project, view="full", task_id=task_id)
        assert current["task"]["job_ids"] == original["job_ids"]
        assert current["task"]["context"]["workdir"] == str(root / dest)
        (document,) = current["related_records"]
        assert document["record_ref"] == receipt["record_ref"]
        assert Path(document["path"]).parent == root / dest
        assert _tasks(project, record_ref=document["record_ref"])["record"] == original
        event = current["task_record_ref"] + "/" + original["event_id"]
        history = _tasks(project, view="results", record_ref=event)["task"]
        assert history["task_record_ref"] == event and history["job_ids"] == original["job_ids"]
        assert history["historical"]


def test_legacy_batch_conflict_preflight_does_not_publish_partial_records(project):
    import json

    from chem_compute_ops.task_record_migration import read_imported_document

    _, args, _ = project
    original = save_task_event(args, action="status", result={"status": "running", "job_id": "991"})
    root = Path(args["project_root"])
    legacy = root / "legacy"
    legacy.mkdir()
    first = _legacy_task(legacy, "alpha", 1)
    path = legacy / "a.json"
    path.write_text(json.dumps(first))
    request = dict(view="organize", legacy_record_paths=["legacy"],
                   layout_moves=[dict(source="legacy", destination="04_分析/reopened", reason="review")])
    for invalid in (dict(first, job_ids=["999"]), dict(first, task_id=""), dict(first, project_root="/other")):
        (legacy / "b.json").write_text(json.dumps(invalid))
        for execute in (False, True):
            assert _tasks(project, **request, execute=execute)["status"] == "blocked"
        assert path.read_text() == json.dumps(first)
        assert _tasks(project)["total"] == 1
        assert _tasks(project, record_ref=original)["task"]["job_ids"] == ["991"]
        with pytest.raises(ValueError, match="legacy_document_missing"):
            read_imported_document(args, str(path))


def test_import_only_checkpoint_follows_selected_files_and_new_directory_entries(project):
    import json

    root = Path(project[1]["project_root"])
    directory = root / "01_资料"
    directory.mkdir()
    for index, task_id in enumerate(("alpha", "beta"), 1):
        path = directory / (task_id + ".json")
        path.write_text(json.dumps(_legacy_task(directory, task_id, index)))
    query = dict(view="organize", execute=True)
    first = _tasks(project, **query, legacy_record_paths=["01_资料/alpha.json"])
    second = _tasks(project, **query, legacy_record_paths=["01_资料/beta.json"])
    assert first["status"] == second["status"] == "organized"
    assert first["migration_ref"] != second["migration_ref"]
    assert second["imported_records"][0]["task_ids"] == ["beta"]
    assert _tasks(project)["total"] == 2
    selection = dict(query, legacy_record_paths=["01_资料"])
    both = _tasks(project, **selection)
    (directory / "third.json").write_text(json.dumps(_legacy_task(directory, "gamma", 3)))
    more = _tasks(project, **selection)
    assert more["migration_ref"] != both["migration_ref"]
    assert _tasks(project, **selection)["imported_records"] == more["imported_records"]
    assert _tasks(project)["total"] == 3


def test_record_paths_follow_project_not_process_directory_after_move(project, monkeypatch, tmp_path):
    import json

    from chem_compute_ops.task_record_migration import read_imported_document

    _, args, _ = project
    root = Path(args["project_root"])
    old = "legacy/result.json"
    new = "04_分析/reopened/result.json"
    source = root / old
    source.parent.mkdir()
    expected = _legacy_task(source.parent, "alpha", 1)
    raw = json.dumps(expected).encode()
    source.write_bytes(raw)
    done = _tasks(project, view="organize", execute=True, legacy_record_paths=[old],
                  layout_moves=[dict(source="legacy", destination="04_分析/reopened", reason="review")])
    assert done["status"] == "organized"
    ref = done["imported_records"][0]["record_ref"]
    other = tmp_path / "different-cwd"
    other.mkdir()
    monkeypatch.chdir(other)
    for name in (old, new):
        decoy = other / name
        decoy.parent.mkdir(parents=True)
        decoy.write_text(json.dumps(_legacy_task(source.parent, "beta", 2)))
        assert _tasks(project, view="full", record_ref=name)["record"] == expected
    # Neither the old nor current path is available on disk now.
    (root / new).unlink()
    for name in (old, new, str(root / old), str(root / new), ref):
        assert _tasks(project, view="full", record_ref=name)["record"] == expected
        assert read_imported_document(args, name) == raw


def test_dated_import_cannot_shadow_issued_native_history(project):
    import json

    from chem_compute_ops.project_task_store import read_task_record
    from chem_compute_ops.task_record_migration import read_imported_document

    _, args, _ = project
    root = Path(args["project_root"])
    directory = root / "01_资料"
    directory.mkdir(exist_ok=True)
    refs = []
    for status, filename in (("pending", "z"), ("running", "y"), ("completed", "x")):
        ref = save_task_event(args, action="status", result=dict(status=status, job_id="777"))
        if status != "completed":
            refs.append(ref)
            (directory / f"{filename}.json").write_text(json.dumps(latest_task(args)))
    current = latest_task(args)
    events = {ref: read_task_record(ref, args) for ref in refs}
    assert len(events) == 2
    untouched = directory / "a.json"
    untouched.write_text(json.dumps(_legacy_task(directory, "other", 1)))
    path = directory / "z.json"
    original = json.loads(path.read_text())
    path.write_text(json.dumps(dict(original, job_ids=["111"])))
    query = dict(view="organize", legacy_record_paths=["01_资料"])
    for execute in (False, True):
        result = _tasks(project, **query, execute=execute)
        assert "legacy_import_revision_conflict" in result["blockers"]
        assert _tasks(project)["total"] == 1
        with pytest.raises(ValueError, match="legacy_document_missing"):
            read_imported_document(args, str(untouched))
        assert all(read_task_record(ref, args) == record for ref, record in events.items())
    path.write_text(json.dumps(original))
    done = _tasks(project, **query, execute=True)
    assert done["status"] == "organized", done
    assert _tasks(project)["total"] == 2
    # Reverse chronological export order cannot change the latest event.
    assert latest_task(args) == current
    assert all(read_task_record(ref, args) == record for ref, record in events.items())
    docs = _tasks(project, view="full", task_id=args["task_id"])["related_records"]
    assert len(docs) == 2
    for doc in docs:
        record = _tasks(project, record_ref=doc["record_ref"])["record"]
        assert record == json.loads(Path(doc["path"]).read_text())


def test_import_can_restore_predecessor_missing_from_native_deltas(project, monkeypatch):
    import json

    from chem_compute_ops.project_task_store import _task_authority_store, read_task_record

    _, args, _ = project
    folder = Path(args["project_root"]) / "01_资料"
    folder.mkdir(exist_ok=True)
    ref = save_task_event(args, action="status", result=dict(status="running", job_id="777"))
    original = latest_task(args)
    (folder / "prior.json").write_text(json.dumps(original))
    save_task_event(args, action="status", result=dict(status="completed", job_id="777"))
    current = latest_task(args)
    backend = type(_task_authority_store(args, read_only=True))
    history = backend.read_history

    def retained(store, key, **kwargs):
        rows = history(store, key, **kwargs)
        return rows[1:] if key.scope == "daily_task" else rows

    monkeypatch.setattr(backend, "read_history", retained)
    with pytest.raises(ValueError, match="task_record_missing"):
        read_task_record(ref, args)
    query = dict(view="organize", legacy_record_paths=["01_资料/prior.json"])
    assert _tasks(project, **query)["status"] == "planned"
    assert _tasks(project, **query, execute=True)["status"] == "organized"
    assert read_task_record(ref, args) == original
    assert latest_task(args) == current


def test_saved_file_projection_versions_unselected_content_and_preserves_row_order(project):
    import json

    root = Path(project[1]["project_root"])
    directory = root / "01_资料"
    directory.mkdir()
    records = [
        dict(_legacy_task(directory, name, index), logs={"text": "A" * 16000})
        for index, name in enumerate(("beta", "alpha"), 1)
    ]
    query = dict(view="full", fields=["context.engine", "context.remote_workdir"])
    path = directory / "single.json"
    path.write_text(json.dumps(records[0]))
    for ref in (str(path), str(path.relative_to(root))):
        first = _tasks(project, **query, record_ref=ref)
        assert first["record"] == {
            "task_id": "beta", "status": "completed", "job_ids": ["1"],
            "context": {"engine": "vasp"}, "missing_fields": ["context.remote_workdir"],
        }
        previous = dict(query, record_ref=ref, if_task_version=first["task_version"])
        same = _tasks(project, **previous)
        assert same["not_modified"] and "record" not in same
        records[0]["logs"]["text"] = "B" * 16000 if ref == str(path) else "C" * 16000
        path.write_text(json.dumps(records[0]))
        changed = _tasks(project, **previous)
        assert changed["record"] == first["record"]
        assert changed["task_version"] != first["task_version"]
        assert _tasks(project, record_ref=ref)["record"] == records[0]

    batch = directory / "batch.jsonl"
    batch.write_text("".join(json.dumps(row) + "\n" for row in records))
    receipt = _tasks(project, view="organize", execute=True, legacy_record_paths=["01_资料/batch.jsonl"])
    ref = receipt["imported_records"][0]["record_ref"]
    batch.unlink()
    compact = _tasks(project, **query, record_ref=ref)
    assert [row["task_id"] for row in compact["record"]] == ["beta", "alpha"]
    assert all("logs" not in row for row in compact["record"])
    retained = _tasks(project, **query, record_ref=ref, if_task_version=compact["task_version"])
    assert retained["not_modified"] and "record" not in retained
    full = _tasks(project, record_ref=ref, if_task_version=compact["task_version"])
    assert full["record"] == records


def test_conflicting_handoff_does_not_annotate_or_export_another_task(project):
    import json

    root = Path(project[1]["project_root"])
    directory = root / "01_资料"
    directory.mkdir()
    for index, name in enumerate(("alpha", "beta"), 1):
        (directory / f"{name}.json").write_text(json.dumps(_legacy_task(directory, name, index)))
    batch = _tasks(project, view="organize", execute=True, legacy_record_paths=["01_资料"])
    receipt = next(row for row in batch["imported_records"] if row["task_ids"] == ["alpha"])
    ref = _tasks(project, task_id="alpha")["task_record_ref"]
    query = dict(task_id="beta", record_ref=ref)
    prior = _tasks(project, view="full", task_ids=["alpha", "beta"])
    export = root / "copy.json"
    for request in (
        dict(query, view="annotate", note="beta geometry"),
        dict(query, view="export", export_path=str(export)),
        dict(query, view="full", fields=["context.engine"]),
        dict(query, record_ref="01_资料/alpha.json"),
        dict(query, record_ref=receipt["record_ref"]),
    ):
        result = _tasks(project, **request)
        assert result["status"] == "blocked" and "task_record_task_id_mismatch" in result["blockers"]
    assert not export.exists()
    assert _tasks(project, view="full", task_ids=["alpha", "beta"]) == prior
    for i, selector in enumerate((
        dict(task_id="alpha", record_ref=ref), dict(record_ref=ref), dict(task_id="alpha"),
    )):
        correct = _tasks(project, view="annotate", **selector, note=f"alpha geometry {i}")
        assert correct["status"] == "recorded" and correct["task_id"] == "alpha"
    alpha = _tasks(project, view="full", task_id="alpha")["task"]
    assert {item["note"] for item in alpha["supplements"].values()} == {
        f"alpha geometry {i}" for i in range(3)
    }
    assert _tasks(project, view="full", task_id="beta")["task"] == prior["tasks"][1]
