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
