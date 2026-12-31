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


def test_append_local_isomers_reuses_only_unchanged_parent_results(project, monkeypatch):
    server, args, _ = project
    root = Path(args["project_root"])
    executor = load_mcp_module("mcp_research_execution")
    invoke = executor.invoke_mcp_tool
    calls = []

    def track(*positional, **kwargs):
        assert positional[1] == "chem_compute_project_analyze"
        calls.append(positional[3]["task_id"])
        return invoke(*positional, **kwargs)

    monkeypatch.setattr(executor, "invoke_mcp_tool", track)

    def write(key, energy):
        (root / (key + ".out")).write_text(
            f"FINAL SINGLE POINT ENERGY {energy}\n****ORCA TERMINATED NORMALLY****\n"
        )

    def step(key):
        return {
            "step_id": key, "stage_kind": "analyze", "tool_name": "chem_compute_project_analyze",
            "arguments": {
                "task_id": key, "engine": "orca", "backend": "local",
                "execute": True, "log_path": key + ".out",
            },
        }

    steps = [step("alpha"), step("unrun"), dict(step("related"), depends_on=["alpha"])]

    def run(execute=True):
        calls.clear()
        return server.chem_compute_research_orchestrate({
            "research_question": "Analyze existing ORCA output",
            "available_resources": {"project_root": str(root)}, "steps": steps, "execute": execute,
        })

    write("alpha", -21.5)
    write("related", -20.5)
    first = run()
    assert first["failed_steps"] == ["unrun"]
    store = ResearchPlanStore(root)
    history = store.read(first["plan_id"])
    steps.append(step("beta"))
    write("beta", -22.5)
    assert run(False)["status"] == "planned" and not calls
    extended = run()
    assert calls == ["unrun", "beta"]
    assert extended["failed_steps"] == ["unrun"]
    assert extended["reused_analysis_steps"] == ["alpha", "related"]
    assert extended["completed_steps"][0] == first["completed_steps"][0]
    assert store.read(extended["plan_id"])["parent_plan_id"] == first["plan_id"]
    assert run()["reused_analysis_steps"] == ["alpha", "related", "beta"] and not calls

    # Append with upstream same-name content replaced and formerly absent data restored.
    steps.append(step("gamma"))
    write("gamma", -23.5)
    write("unrun", -25.5)
    write("alpha", -24.5)
    changed = run()
    assert changed["status"] == "completed" and changed["reused_analysis_steps"] == ["beta"]
    assert sorted(calls) == ["alpha", "gamma", "related", "unrun"]
    assert {r["step_id"]: r["result"]["analysis_result"]["energy_hartree"]
            for r in changed["completed_steps"]} == {
        "alpha": -24.5, "related": -20.5, "beta": -22.5, "gamma": -23.5, "unrun": -25.5,
    }

    # Same bytes are insufficient when the analyst changes the upstream definition.
    steps[0]["arguments"]["analysis_kind"] = "log"
    altered = run()
    assert altered["status"] == "completed" and calls == ["alpha", "related"]
    steps.append(step("delta"))
    write("delta", -26.5)
    (root / "alpha.out").unlink()
    deleted = run()
    assert calls == ["alpha", "delta"]
    assert deleted["failed_steps"] == ["alpha"] and deleted["skipped_steps"] == ["related"]
    write("alpha", -24.5)
    assert run()["status"] == "completed" and calls == ["alpha", "related"]
    assert store.read(first["plan_id"]) == history

    # A saved cancellation is not a source even if it still contains earlier successful rows.
    current = run()
    store.write_receipt(current["plan_id"], dict(store.read(current["plan_id"])["latest_receipt"], status="cancelled"))
    steps[:] = [step("beta"), step("gamma"), step("epsilon")]
    write("epsilon", -27.5)
    separate = run()
    assert separate["plan"]["parent_plan_id"] == current["plan_id"]
    assert calls == ["beta", "gamma", "epsilon"] and not separate.get("reused_analysis_steps")
    assert store.read(current["plan_id"])["latest_receipt"]["status"] == "cancelled"
