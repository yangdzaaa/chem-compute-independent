from __future__ import annotations

import asyncio
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

import pytest
from chem_compute_ml.mlip_availability import local_mlip_availability
from chem_compute_ml.mlip_runtime import mlip_runtime_profile, tools


@pytest.fixture
def availability_catalog(tmp_path, monkeypatch):
    facts = tmp_path / "handoff.json"
    facts.write_text(json.dumps({
        "environments": [
            {"id": "test", "python": str(Path(sys.executable).absolute())},
            {"id": "missing", "python": str(tmp_path / "missing-python")},
        ],
        "models": [],
        "native_tools": [],
    }), encoding="utf-8")
    config = tmp_path / "catalog.json"
    config.write_text(json.dumps({"handoff_path": str(facts)}), encoding="utf-8")
    monkeypatch.setenv("CHEM_LOCAL_MODELS_CONFIG", str(config))
    weight = tmp_path / "models" / "nep" / "examples" / "nep-PbTe.txt"
    weight.parent.mkdir(parents=True)
    weight.write_text("nep4 2 Te Pb\n", encoding="utf-8")
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps({"baseline": {str(weight): hashlib.sha256(weight.read_bytes()).hexdigest()}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("CHEM_MLIP_REGISTRY_PATH", str(registry))
    return weight


def test_availability_receipt_reports_supported_and_unregistered_families(availability_catalog):
    receipt = local_mlip_availability(
        {"families": ["mace", "nep", "deepmd", "nequip", "allegro"], "verify_weights": True}
    )
    assert receipt["status"] == "ok"
    assert receipt["execution_site"] == "local"
    assert receipt["families"]["nep"]["weight_count"] == 1
    assert receipt["families"]["nep"]["weights"][0]["hash_status"] == "match"
    assert receipt["families"]["nep"]["package"]["missing"]["status"] == "runtime_missing"
    assert receipt["families"]["deepmd"]["worker_support"] == "package_only_unregistered_worker"
    assert receipt["families"]["nequip"]["worker_support"] == "local_worker_score_relax_deployed_only"
    assert receipt["families"]["allegro"]["worker_support"] == "local_worker_score_relax_deployed_only"
    assert receipt["publication_ready"] is False
    canonical = dict(receipt)
    digest = canonical.pop("receipt_sha256")
    expected = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    assert digest == expected
    availability_catalog.write_text("corrupt fixture", encoding="utf-8")
    changed = local_mlip_availability({"families": ["nep"], "verify_weights": True})
    assert changed["families"]["nep"]["weights"][0]["hash_status"] == "mismatch"
    assert changed["families"]["nep"]["weight_and_package_count"] == 0


def test_unknown_availability_family_is_rejected():
    result = local_mlip_availability({"families": ["unknown"]})
    assert result["status"] == "blocked"
    assert result["code"] == "mlip_availability_unknown_family"


def test_availability_requires_the_worker_dependencies_in_the_same_python(tmp_path, monkeypatch):
    from chem_compute_ml import mlip_availability

    weight = tmp_path / "checkpoint"
    weight.write_bytes(b"fixture")
    recipe = {
        "model_id": "mattersim", "weight_ref": "fixture", "python_environment": "bound",
        "weights_path": str(weight), "weights_sha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
    }
    catalog = {
        "models": {"fixture": recipe},
        "environments": {key: {"python": key} for key in ("bound", "other")},
    }

    def probe(python, distributions):
        return {
            name: {"status": "package_missing" if python == "bound" and name == "torch" else "installed"}
            for name in distributions
        }

    monkeypatch.setattr(mlip_availability, "read_catalog", lambda: catalog)
    monkeypatch.setattr(mlip_availability, "_probe_packages", probe)
    request = {"families": ["mattersim"], "verify_weights": True}
    family = local_mlip_availability(request)["families"]["mattersim"]
    assert family["package"]["bound"] == {"status": "dependency_missing", "missing": ["torch"]}
    assert family["weight_and_package_count"] == 0
    recipe["python_environment"] = "other"
    assert local_mlip_availability(request)["families"]["mattersim"]["weight_and_package_count"] == 1


def test_runtime_profile_exposes_availability_receipt_mode(availability_catalog):
    schema = next(item.input_schema for item in tools() if item.name == "mlip_runtime_profile")
    assert schema["properties"]["availability_only"]["type"] == "boolean"
    result = mlip_runtime_profile(
        {"execution_site": "local", "availability_only": True, "families": ["nep"]}
    )
    assert result["status"] == "ok"
    assert set(result["families"]) == {"nep"}


def test_source_stdio_mcp_exposes_availability_receipt(tmp_path, availability_catalog):
    asyncio.run(_source_stdio_mcp_exposes_availability_receipt(tmp_path))


async def _source_stdio_mcp_exposes_availability_receipt(tmp_path):
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession, StdioServerParameters

    root = Path(__file__).resolve().parents[3]
    helpers = runpy.run_path(str(root / "packages/chem_compute_core/tests/_mcp_test_helpers.py"))
    sample = helpers["skill_example"](
        "chem-ml-real-compute-runbook", "mlip_runtime_profile", case="local_family_availability"
    )
    server = StdioServerParameters(
        command=sys.executable,
        args=[str(root / "tools/mcp/chem_mcp_server.py")],
        cwd=root,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(map(str, sorted((root / "packages").glob("*/src")))),
            "CHEM_COMPUTE_REPO_ROOT": str(root),
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        },
    )
    async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        inventory = await client.call_tool("chem_compute_list_servers", {"compact": True})
        assert "mlip" in inventory.structuredContent["servers"]
        catalog = await client.call_tool("chem_compute_list_tools", {"server": "mlip", "detail": "full"})
        row = next(item for item in catalog.structuredContent["tools"] if item["name"] == "mlip_runtime_profile")
        assert row["inputSchema"]["properties"]["availability_only"]["type"] == "boolean"
        response = await client.call_tool(
            "chem_compute_call_tool",
            {
                "server": "mlip",
                "tool": "mlip_runtime_profile",
                "arguments": sample,
            },
        )
        assert not response.isError
        result = response.structuredContent["result"]
        assert result["status"] == "ok" and set(result["families"]) == set(sample["families"])
        invalid = await client.call_tool(
            "chem_compute_call_tool",
            {
                "server": "mlip", "tool": "mlip_runtime_profile",
                "arguments": {**sample, "execution_site": "remote"},
            },
        )
        assert invalid.structuredContent["result"]["code"] == "mlip_availability_requires_local_metadata_mode"
