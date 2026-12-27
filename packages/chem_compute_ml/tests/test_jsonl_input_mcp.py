"""Replay the row audit and hash manifest through source MCP."""

import hashlib
import json

from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)

from mcp import ClientSession


async def _check(root):
    dataset = root / "dataset"
    dataset.mkdir()
    path = dataset / "cp2k.jsonl"
    target = root / "labels.json"
    check = "ml_data_inspect_jsonl_dataset"
    freeze = "ml_data_freeze_manifest"
    skill = "chem-ml-real-compute-runbook"
    rows = skill_example(skill, check, case="frame_labels")
    rows["path"] = str(path)
    args = skill_example(skill, freeze, case="frame_labels")
    args.update(dataset_path=str(dataset), output_path=str(target))
    async with stdio_client(router_stdio_parameters(root)) as stream, ClientSession(*stream) as client:
        await client.initialize()

        async def call(tool, request):
            response = await client.call_tool("chem_compute_call_tool", {
                "server": "ml-data", "tool": tool, "arguments": request,
            })
            assert response.structuredContent["handler_executed"], response
            return response.structuredContent["result"]

        invalid = await call(freeze, args)
        assert "dataset_glob_empty" in invalid["blockers"] and not target.exists()
        path.write_bytes(
            b'{"e":NaN}\n42\n{"e":1,"e":3}\n{"other":"X"}\n{"e":1e400}\n{"e":"\xff"}\n'
        )
        report = await call(check, rows)
        assert report["status"] == "invalid" and report["row_count"] == 1
        assert report["invalid_lines"] == [1, 2, 3, 5, 6]
        assert report["missing_required"] == dict.fromkeys(rows["required_keys"], 1)
        path.write_text("{}\n", encoding="utf-8")
        assert (await call(check, rows))["status"] == "invalid"
        path.write_text("\n", encoding="utf-8")
        assert (await call(check, rows))["status"] == "invalid"
        row = dict(
            parent_id="sample", energy=-1, energy_unit="eV", force_unit="eV/angstrom",
            forces=[[0, 0, 0]], source_receipt="fixture",
        )
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        report = await call(check, rows)
        assert report["status"] == "ok" and report["row_count"] == 1
        assert (await call(freeze, args))["status"] == "ok"
        assert json.loads(target.read_bytes())["files"] == [{
            "path": path.name, "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }]


def test_label_audit_and_freeze_through_mcp(tmp_path):
    import asyncio

    asyncio.run(_check(tmp_path))
