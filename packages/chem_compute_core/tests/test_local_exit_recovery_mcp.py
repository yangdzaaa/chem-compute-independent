"""Read damaged and recovered exit evidence over the same-source MCP protocol."""

import json

from _mcp_test_helpers import call_mcp_tool, skill_example
from chem_compute_ops.project_task_store import task_directory
from jsonschema import validate
from test_project_local_native import (
    ANALYZE,
    COLLECT,
    PREPARE,
    RECONCILE,
    STATUS,
    SUBMIT,
    _discover,
    _server,
    _wait_for,
)
from test_project_local_native import (
    native_case as native_case,
)


def test_local_worker_reconciles_only_the_exact_receipt(native_case, monkeypatch):
    directory, project, env = native_case
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", env["CHEM_COMPUTE_EVIDENCE_ROOT"])
    submit = skill_example("chem-real-compute-orchestration", SUBMIT, case="local_orca_checked_input")
    reconcile = skill_example("chem-real-compute-orchestration", RECONCILE, case="local_orca_lost_reply")
    context = dict(task_id=submit["task_id"], engine="orca", backend="local", execute=True, receipt_detail="full")
    prepare = dict(context, input_path="water.inp", task_family="single_point",
                   resources=dict(nodes=1, ntasks=1, mem="256M", partition="local", walltime="00:00:10"))
    collect = dict(context, artifact_names=["water.out"])
    with _server(env) as process:
        schema = _discover(process, [PREPARE, SUBMIT, RECONCILE, STATUS, COLLECT, ANALYZE])
        for name, request in ((PREPARE, prepare), (SUBMIT, submit), (RECONCILE, reconcile), (COLLECT, collect)):
            validate(request, schema[name])
        assert call_mcp_tool(process, PREPARE, prepare, 4)["status"] == "prepared"
        accepted = call_mcp_tool(process, SUBMIT, dict(submit, receipt_detail="full"), 5)
        assert accepted["status"] == "submitted" and not accepted.get("job_id")
    task, _ = task_directory(dict(context, project_root=str(project)))
    _wait_for((directory / "running").exists)
    (directory / "release").touch()
    path = task / "local-run-exit.json"
    _wait_for(path.exists)
    original = path.read_bytes()
    exit_receipt = json.loads(original)
    assert exit_receipt["id"] == accepted["local_run_id"]
    assert json.loads((task / "local-run.json").read_text())["task_id"] == context["task_id"]
    with _server(env) as process:
        try:
            for seq, corruption in enumerate(({"exit_code": False}, {"id": "b" * 32}), 1):
                path.write_text(json.dumps({**exit_receipt, **corruption}))
                decision = call_mcp_tool(process, RECONCILE, reconcile, seq * 10)
                assert decision["status"] == "uncertain" and decision["next_action"] == "reconcile"
                assert not decision["retry_permitted"] and not decision.get("local_terminal_confirmed")
                blocked = call_mcp_tool(process, COLLECT, collect, seq * 10 + 1)
                assert "completed_local_run_required" in blocked["blockers"]
        finally:
            path.write_bytes(original)
        restored = call_mcp_tool(process, RECONCILE, reconcile, 31)
        assert restored["status"] == "completed" and restored["persistence_status"] == "saved"
        checked = call_mcp_tool(process, COLLECT, collect, 32)
        assert checked["integrity_passed"] and checked["output_identity"]["water.out"] == exit_receipt["outputs"]["water.out"]
        assert not checked.get("scientific_qualification_passed")
        assert len((directory / "invocations").read_text().splitlines()) == 1
