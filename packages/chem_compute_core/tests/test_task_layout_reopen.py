"""Public layout moves must preserve task identity across program restarts."""

import hashlib
from pathlib import Path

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
