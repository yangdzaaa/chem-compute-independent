from __future__ import annotations

import os
from pathlib import Path

from _mcp_router_helpers import load_mcp_module
from chem_compute_ops.research_plan_store import ResearchPlanStore

pytest_plugins = ["test_project_execution_flow"]


def test_local_batch_reopens_only_changed_outputs_and_descendants(project, monkeypatch):
    server, args, _ = project
    root = Path(args["project_root"])
    run = server.chem_compute_research_orchestrate
    executor = load_mcp_module("mcp_research_execution")
    invoke = executor.invoke_mcp_tool
    calls = []

    def track(*positional, **kwargs):
        assert positional[1] == "chem_compute_project_analyze"
        calls.append(positional[3]["task_id"])
        return invoke(*positional, **kwargs)

    monkeypatch.setattr(executor, "invoke_mcp_tool", track)
    steps = [
        {
            "step_id": key, "stage_kind": "analyze", "tool_name": "chem_compute_project_analyze",
            "arguments": {
                "task_id": key, "engine": "orca", "backend": "local",
                "execute": True, "log_path": key + ".out",
            },
        }
        for key in ("isomer-a", "isomer-b", "dependent")
    ]
    steps[-1]["depends_on"] = ["isomer-a"]
    params = {
        "research_question": "Analyze existing ORCA output",
        "available_resources": {"project_root": str(root)},
        "steps": steps, "execute": True,
    }

    def write(name, energy):
        (root / (name + ".out")).write_text(
            f"FINAL SINGLE POINT ENERGY {energy}\n****ORCA TERMINATED NORMALLY****\n"
        )

    write("isomer-a", -11.5)
    write("dependent", -17.5)
    original = run(params)
    assert original["status"] == "partial_failed" and original["failed_steps"] == ["isomer-b"]
    assert calls == ["isomer-a", "isomer-b", "dependent"]
    store = ResearchPlanStore(root)
    history = store.read(original["plan_id"])
    calls.clear()
    assert run(params)["plan_id"] == original["plan_id"]
    assert not calls
    write("isomer-b", -12.5)
    repaired = run(params)
    assert repaired["status"] == "completed" and calls == ["isomer-b"]
    assert store.read(repaired["plan_id"])["parent_plan_id"] == original["plan_id"]
    calls.clear()
    log = root / "isomer-a.out"
    before = log.stat()
    write("isomer-a", -13.5)
    os.utime(log, ns=(before.st_atime_ns, before.st_mtime_ns))
    updated = run(params)
    assert calls == ["isomer-a", "dependent"]
    assert updated["status"] == "completed" and updated["objective_ref"] == original["objective_ref"]
    assert [s["result"]["analysis_result"]["energy_hartree"] for s in updated["completed_steps"]] == [
        -13.5, -12.5, -17.5
    ]
    calls.clear()
    assert run(params)["plan_id"] == updated["plan_id"]
    assert not calls
    log.unlink()
    unavailable = run(params)
    assert unavailable["status"] == "partial_failed" and calls == ["isomer-a"]
    assert unavailable["skipped_steps"] == ["dependent"]
    assert store.read(original["plan_id"]) == history
    calls.clear()
    write("isomer-a", -13.5)
    assert run({**params, "execute": False})["status"] == "planned"
    assert run(params)["plan_id"] == updated["plan_id"]
    assert not calls

    # A second process replaces B between the batch fingerprint and its parser call.
    def replace_before_read(*positional, **kwargs):
        write("isomer-b", -15.5)
        return track(*positional, **kwargs)

    write("isomer-b", -14.5)
    with monkeypatch.context() as changes:
        changes.setattr(executor, "invoke_mcp_tool", replace_before_read)
        raced = run(params)
    assert raced["completed_steps"][1]["result"]["analysis_result"]["energy_hartree"] == -15.5
    write("isomer-b", -14.5)
    restored = run(params)
    assert restored["status"] == "completed" and restored["plan_id"] != raced["plan_id"]
    assert restored["completed_steps"][1]["result"]["analysis_result"]["energy_hartree"] == -14.5
    assert run(params)["plan_id"] == restored["plan_id"]
    assert calls == ["isomer-b", "isomer-b"]
