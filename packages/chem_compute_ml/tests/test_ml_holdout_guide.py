"""Follow the first Skill search result through the live grouped-regression route."""

import csv
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import jsonschema
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    start_mcp_server,
)

GUIDE = Path(__file__).resolve().parents[3] / ".codex/skills/chem-knowledge/guide.py"


def _guide(*args):
    return json.loads(subprocess.check_output([sys.executable, GUIDE, "--json", *args]))


def _first(query):
    return _guide("--examples", query, "--limit", "1")[0]["id"]


def test_ml_holdout_guide(tmp_path):
    metal = _first("怎么评估模型在没见过的金属上的效果")
    assert metal == _first("新金属泛化能力") == _first("留一元素交叉验证")
    facet = _first("评估模型在同一金属新晶面上的效果")
    assert facet != metal
    assert facet == _first("对同种金属换个晶面测试模型的泛化能力")
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(process)
        for i, (key, axis, groups) in enumerate([
            (metal, "element", ["Cu", "Ni", "Ag"]),
            (facet, "material_class", ["fcc-111", "fcc-100", "fcc-110"]),
        ]):
            example = _guide("--example", key)
            call = example["template"]
            assert call["server"] == "ml-train" and call["tool"] == "ml_train_evaluate_predictions"
            args = call["arguments"]
            assert args["request"]["leave_out_by"] == axis
            table = tmp_path / f"{axis}.csv"
            rows = [
                dict(sample_id=f"s{j}", material_id=f"m{j}", parent_id=f"p{j}",
                     rotation_group=f"r{j}", source_sha256=sha256(f"source-{j}".encode()).hexdigest(),
                     element="Cu", width=j + 1, delta_E=j / 4) | {axis: groups[j // 2]}
                for j in range(6)
            ]
            with table.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            args["project_root"] = str(tmp_path)
            args["request"]["rows"].update(
                csv_path=str(table), expected_file_sha256=sha256(table.read_bytes()).hexdigest(),
            )
            lookup = example["next_call"]
            assert lookup["tool"] == "chem_compute_list_tools"
            schema = call_mcp_tool(process, lookup["tool"], lookup["arguments"], 2 * i + 2)
            jsonschema.Draft202012Validator(schema["tools"][0]["inputSchema"]).validate(args)
            response = call_mcp_tool(process, "chem_compute_call_tool", call, 2 * i + 3)
            assert response["result_status"] == "ok", str(response)[:1000]
            assert response["result"]["independent_validation"] is False
            receipt = response["result"]["receipt"]
            assert receipt["leave_out_by"] == axis
            assert {f["held_out"] for f in receipt["folds"]} == set(groups)
            assert {p["sample_id"]: p["held_out"] for p in receipt["predictions"]} == {
                row["sample_id"]: row[axis] for row in rows
            }
        # The facet table contains only Cu: switching to an element holdout must fail.
        args["request"]["leave_out_by"] = "element"
        blocked = call_mcp_tool(process, "chem_compute_call_tool", call, 6)
        assert "insufficient_element_categories" in str(blocked)
    finally:
        process.terminate()
        process.wait(timeout=10)
