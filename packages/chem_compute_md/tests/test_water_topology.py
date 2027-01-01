"""Standalone water TOP handoff, including a periodic boundary crossing."""

import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from chem_compute_md.gromacs_runtime import md_engine_water_topology
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router

pytest.importorskip("openmm")
TOOL = "md_engine_water_topology"
GRO = """snapshot
3
    1HOH      O    1   1.950   0.200   0.100
    1HOH     H1    2   0.050   0.200   0.100
    1HOH     H2    3   1.917   0.294   0.100
2.0 2.0 2.0
"""


def test_water_topology_stdio(tmp_path):
    args = skill_example("chem-md-real-compute-runbook", TOOL)
    path = tmp_path / args["coordinate"]
    lines = GRO.splitlines()
    for i in range(2, 5):
        lines[i] += "  0.0123  0.0000  0.0000"
    original = ("\n".join(lines) + "\n").encode()
    path.write_bytes(original)
    args["coordinate"] = str(path)
    dest = tmp_path / args["destination"]

    async def run():
        async with _router(tmp_path) as client:
            servers = await client.call_tool("chem_compute_list_servers", {})
            assert "md-engine" in servers.structuredContent["servers"]
            target = dict(server="md-engine", tool=TOOL)
            schema = await client.call_tool("chem_compute_list_tools", dict(target, detail="full"))
            fields = schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            assert fields["execute"]["default"] is False
            assert "spce.xml" in fields["model"]["enum"]

            async def call(arguments, tool=TOOL):
                reply = await client.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-engine", tool=tool, arguments=arguments),
                )
                return reply.structuredContent["result"]

            assert (await call(args))["status"] == "PREVIEW"
            request = dict(args, execute=True)
            for mismatch in (dict(discard_velocities=False), dict(model="tip3p.xml")):
                assert (await call(request | mismatch))["status"] == "BLOCK"
            assert not dest.exists()
            result = await call(request)
            assert result["status"] == "PASS"
            assert not result["can_promote_to_claim_evidence"]
            assert result["velocities_discarded"]
            assert result["coordinate_sha256"] == hashlib.sha256(original).hexdigest()
            manifest = json.loads(Path(result["manifest_path"]).read_text())
            assert manifest["xml_sha256"] == result["xml_sha256"]
            assert manifest["molecules"] == 1
            top = dest / "water.top"
            assert "1 OW 1 SOL OW 1 -0.8476" in top.read_text()
            assert result["hh_nm"] == pytest.approx(0.16330, abs=0.00001)
            assert len((dest / "water.gro").read_text().splitlines()[2]) == 44
            check = await call(result["preflight_inputs"], "md_system_preflight")
            assert check["status"] == "PASS"
            assert check["openmm"]["topology_sha256"] == manifest["file_sha256"]["water.top"]
            assert check["openmm"]["coordinate_sha256"] == manifest["file_sha256"]["water.gro"]
            top.write_text("preserve")
            assert (await call(request))["status"] == "BLOCK"
            assert top.read_text() == "preserve"
            assert path.read_bytes() == original

    asyncio.run(run())


@pytest.mark.parametrize(
    "bad",
    [
        GRO.replace("HOH", "NA ", 1),
        GRO.replace("H1", "H2"),
        GRO + GRO,
        GRO.replace("2.0 2.0 2.0", "2.0 2.0 2.0 0 0 0.1 0 0 0"),
        GRO.replace("0.050", "0.350"),
        GRO.replace("1HOH", "2HOH", 1),
    ],
)
def test_water_rejects_incompatible_inputs(tmp_path, monkeypatch, bad):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    path = tmp_path / "source.gro"
    path.write_text(bad)
    result = md_engine_water_topology(
        dict(model="spce.xml", coordinate=str(path), destination="out", execute=True)
    )
    assert result["status"] == "BLOCK"
    assert not (tmp_path / "out").exists()


def test_water_destination_and_tip3p(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    path = tmp_path / "source.gro"
    path.write_text(
        GRO.replace("0.050", "0.046").replace("1.917", "1.926").replace("0.294", "0.293")
    )
    args = dict(model="tip3p.xml", coordinate=str(path), execute=True)
    (tmp_path / "alias").symlink_to(tmp_path, target_is_directory=True)
    for name in ("alias", "../escape", "/absolute"):
        assert md_engine_water_topology(dict(args, destination=name))["status"] == "BLOCK"
    result = md_engine_water_topology(dict(args, destination="out"))
    assert result["status"] == "PASS"
    assert result["oh_nm"] == pytest.approx(0.09572)
    assert not result["velocities_discarded"]
