"""Explicit upstream waits survive offline candidate expansion and ledger replay."""

import json

from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from chem_compute_core.recovery_receipts import build_completion_output_receipt


def test_offline_seed_dependencies_survive_expansion_and_reopen(tmp_path):
    name = "chem_compute_campaign_plan_candidate_structures"
    args = skill_example(
        "chem-real-compute-orchestration", name, case="distinct-sites", reference="methods.md"
    )
    root = tmp_path.resolve()
    source = root / "CONTCAR"
    source.write_text("synthetic structure reference")
    with start_mcp_server("compute") as process:
        initialize_mcp(process)

        def call(action, **kwargs):
            return call_mcp_tool(process, "chem_compute_campaign_" + action, kwargs, next(ids))

        ids = iter(range(1, 30))
        artifacts = call("discover_artifacts", engine="vasp", workdir=str(root))
        path = artifacts["artifacts"]["contcar"]["path"]
        assert artifacts["missing_core_roles"] and not artifacts["can_promote_to_success"]
        seed = args["seeds"][0]
        seed.update(parent_task_id="archive", structure_source=path)
        args["seeds"].append(dict(seed_id="control", engine="vasp", parent_task_id="archive"))
        manifest = call("plan_candidate_structures", **args)
        rows = manifest["candidate_manifest"]
        assert len(rows) == 3
        assert all(row["deps"] == ["relax", "gas"] and row["structure_source"] == path for row in rows[:2])
        assert "deps" not in rows[-1]
        saved = root / "candidates.json"
        saved.write_text(json.dumps(rows))
        candidates = [
            dict(row, state="PREPARED", workdir=str(root / row["task_id"]))
            for row in json.loads(saved.read_text())
        ]
        relax = dict(task_id="relax", engine="vasp", state="FAILED", workdir=str(root / "relax"))
        gas = dict(task_id="gas", engine="vasp", state="READY", workdir=str(root / "gas"))

        def review(tasks, expected):
            dag = call("plan_dag", tasks=tasks)
            ledger = call("validate_ledger", ledger=dict(tasks=tasks))
            assert dag["ready_task_ids"] == ledger["ready_task_ids"] == expected
            return dag["dependency_blockers"]

        blocked = review([relax, gas, *candidates], ["gas", "control"])
        for row in candidates[:2]:
            assert set(blocked[row["task_id"]]) == set(seed["deps"])
        for parent in (relax, gas):
            key = parent["task_id"]
            parent.update(state="COMPLETED", run_id=f"run-{key}", attempt_id=f"attempt-{key}")
            parent["completion_receipt"] = build_completion_output_receipt(
                task_id=key, run_id=parent["run_id"], attempt_id=parent["attempt_id"],
                output_refs=[path if key == "relax" else str(root / "gas" / "OUTCAR")],
            ).model_dump(mode="json")
        missing = review([relax, *candidates], ["control"])
        assert missing[candidates[0]["task_id"]]["gas"] == ["dependency_missing"]
        assert review([relax, gas, *candidates], [row["task_id"] for row in rows]) == {}
        seed["deps"] = "relax"
        malformed = call("plan_candidate_structures", **args)["candidate_manifest"][0]
        malformed.update(state="PREPARED", workdir=str(root / "malformed"))
        review([malformed, candidates[-1]], ["control"])


def test_reopen_candidate_lineage_distinguishes_source_and_selected_site(tmp_path):
    from _mcp_router_helpers import load_mcp_module

    tools = load_mcp_module("mcp_campaign_tools")
    plan = tools.chem_compute_campaign_plan_candidate_structures
    record = tools.chem_compute_campaign_record_recovery_lineage
    args = skill_example(
        "chem-real-compute-orchestration", "chem_compute_campaign_plan_candidate_structures",
        case="distinct-sites", reference="methods.md",
    )
    seed = args["seeds"][0]
    source = tmp_path / "CONTCAR"

    def expand(label, distance):
        source.write_text(
            f"fixture\n1.0\n10 0 0\n0 10 0\n0 0 10\nPt\n2\nCartesian\n0 0 0\n{distance} 0 0\n"
        )
        result = tools.chem_compute_campaign_hash_manifest(
            dict(source_root=str(tmp_path), paths=[source.name])
        )
        entry = result["files"][0]
        seed.update(seed_id=label, structure_source=entry["path"], structure_sha256=entry["sha256"])
        return plan(args)["candidate_manifest"]

    archive = tmp_path / "old.json"
    archive.write_text(json.dumps(expand("old", 1.0)))
    current = expand("retry", 1.5)[0]
    original, bridge = json.loads(archive.read_text())
    assert original["structure_source"] == current["structure_source"]
    assert "structure_sha256" not in original
    field = "declared_source_structure_sha256"

    def compare(other):
        return record(dict(parent_task=original, recovery_task=other))

    assert compare(current)["changed_scientific_fields"] == [field]
    assert compare(bridge)["changed_scientific_fields"] == ["site"]
    moved = dict(original, task_id="renamed", structure_source="/new/CONTCAR", workdir="/new")
    assert compare(moved)["scientific_system_changed"] is False
    del moved[field]
    assert compare(moved)["scientific_system_changed"] is None
    assert compare(moved)["unpaired_scientific_fields"] == [field]
    assert json.loads(archive.read_text())[0] == original
