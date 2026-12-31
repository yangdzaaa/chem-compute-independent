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
