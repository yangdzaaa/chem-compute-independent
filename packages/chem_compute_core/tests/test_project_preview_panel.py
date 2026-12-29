"""A proposal must not replace the workbench's last committed task."""
from __future__ import annotations

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from chem_compute_ops.project_task_tracking import project_task_call


def test_prepare_and_invalid_input_preview_leave_no_workbench_task(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    panel = project / ".chem-compute" / "workbench" / "projection.json"
    env = {"CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
           "CHEM_COMPUTE_PROJECT_ROOT": str(project), "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
           "CHEM_COMPUTE_TASK_AUTHORITY_SCHEMA": ""}
    tool = "chem_compute_project_prepare"
    args = skill_example("chem-gaussian-real-compute-runbook", tool, case="gaussian_input_review")
    args.update(project_root=str(project), execute=False)
    with start_mcp_server("compute", env_overrides=env) as p:
        initialize_mcp(p)
        for i, (prefix, expected) in enumerate([
            ("%nprocshared=1\n%mem=1024MB\n", "planned"), ("", "blocked")
        ]):
            (project / args["input_path"]).write_text(
                prefix + "# HF/STO-3G\n\nwater\n\n0 1\nO 0.0 0.0 0.0\nH 0.0 0.0 1.0\nH 1.0 0.0 0.0\n\n"
            )
            result = call_mcp_tool(p, tool, args, i + 2)
            assert result["status"] == expected and result["source_mode"] == "preview"
            assert not result["execution_performed"]
            assert not panel.exists() and not result.get("workbench_projection_updated")


@pytest.mark.parametrize("flags", [{"execute": False}, {"execute": True, "dry_run": True}, {}])
@pytest.mark.parametrize("action", ["prepare", "submit", "recover", "collect", "analyze"])
def test_preview_never_overwrites_a_current_result(tmp_path, monkeypatch, flags, action):
    from chem_compute_ops import project_task_store, workbench_projection

    monkeypatch.setattr(project_task_store, "hydrate_task", lambda args: (args, {"status": "completed"}))
    monkeypatch.setattr(project_task_store, "_task_authority_dsn", lambda: "")
    writes = []
    monkeypatch.setattr(workbench_projection, "record_project_operation_result", lambda **kw: writes.append(kw))

    def handler(args):
        return {"status": "planned", "source_mode": "preview", "execution_performed": False}

    result = project_task_call(handler, action_name=action)(
        dict(project_root=str(tmp_path), task_id="old", engine="vasp", **flags)
    )
    assert result["status"] == "planned" and result["context_restored"] is True
    assert not writes and not result.get("workbench_projection_updated")
