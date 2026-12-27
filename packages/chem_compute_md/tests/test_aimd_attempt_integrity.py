"""Attempt and cached control-parameter integrity with isolated CP2K fixtures."""

import asyncio
import json
import sqlite3
from pathlib import Path

from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import router_stdio_parameters
from packages.chem_compute_md.tests.test_aimd_local_run import (
    CP_LOG,
    TOOL,
    _cp2k_protocol,
    _engine,
    _example,
    _stub,
)
from packages.chem_compute_md.tests.test_aimd_mcp import _call, _cp2k, _ok, _router, _segment

from mcp import ClientSession


def test_attempt_rejects_incomplete_or_crossed_records_and_keeps_real_input(tmp_path):
    project = tmp_path.resolve()
    args = _example("local-aimd-prepare")
    args["project_root"] = str(project)
    _cp2k_protocol(project, args)
    binary = project / "bin"
    binary.mkdir()
    _stub(binary, "cp2k", "CP2K version 2025.1", CP_LOG)

    async def run():
        params = router_stdio_parameters(project, PATH=str(binary))
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            await client.call_tool("chem_compute_list_servers", {})
            meta = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-engine", tool=TOOL, detail="input")
            )
            assert meta.structuredContent["tool_count"] == 1
            command = args | dict(
                operation="run",
                execute=True,
                run_id="fixed",
                expected_input_sha256=_ok(await _engine(client, args))["input_sha256"],
            )
            result = _ok(await _engine(client, command))
            root = Path(result["attempt_path"])
            status = dict(project_root=str(project), operation="status", run_id="fixed")
            receipt, started = root / "receipt.json", root / "started.json"
            raw = receipt.read_bytes()
            observed = json.loads(raw)
            artifacts = observed["output_artifacts"].copy()
            del artifacts[observed["ingest_segment"]["path"]]
            for altered in [
                observed | dict(output_artifacts=artifacts),
                observed | dict(output_artifacts={}),
                observed | dict(output_artifacts=None),
                observed
                | dict(output_artifacts={"../external": {}} | observed["output_artifacts"]),
                observed | dict(inspect_request=None),
                observed | dict(inspect_request={"artifacts": []}),
                observed | dict(ingest_segment={"path": ["initial.xyz"]}),
                observed | dict(run_id="other"),
                observed | dict(attempt=2),
                observed | dict(request_sha256="0" * 64),
            ]:
                receipt.write_text(json.dumps(altered))
                response = (await _engine(client, status))["result"]
                assert response["status"] in {"partial", "blocked"}
                assert "ingest_segment" not in response and "inspect_request" not in response
                assert "trajectory_ingest" not in response
                assert not response.get("checkpoint")
            receipt.write_bytes(raw)
            trajectory = root / observed["ingest_segment"]["path"]
            held = trajectory.with_name("held.xyz")
            trajectory.rename(held)
            missing = (await _engine(client, status))["result"]
            assert missing["state"] == "evidence_changed" and not missing.get("ingest_segment")
            assert "trajectory_ingest" not in missing
            held.rename(trajectory)
            source = started.read_bytes()
            started.write_text(json.dumps(json.loads(source) | {"engine": []}))
            assert (await _engine(client, status))["result"]["status"] == "blocked"
            started.write_text("{}")
            incomplete = (await _engine(client, status))["result"]
            assert incomplete["status"] == "blocked"
            assert "start" in incomplete["diagnostic"]
            started.write_bytes(source)
            restored = _ok(await _engine(client, command))
            assert restored["reused"] and restored["receipt_sha256"] == result["receipt_sha256"]

    asyncio.run(run())


def test_old_cp2k_thermostat_cache_can_be_refreshed_without_source_edits(tmp_path):
    project = tmp_path.resolve()
    xyz = project / "frames.xyz"
    _cp2k(xyz, [0, 1])
    path = project / "md.in"
    path.write_text(
        "&MOTION\n&MD\nENSEMBLE NVT\nTIMESTEP 1\n&THERMOSTAT\nTYPE CSVR\n"
        "&CSVR\nTIMECON 100\n&END CSVR\n&END THERMOSTAT\n&END MD\n&END MOTION\n"
    )
    args = dict(
        store_path="md.db",
        segments=[_segment(xyz, last=1, input_path=path.name, timestep_fs=1)],
        execute=True,
    )

    async def run():
        async with _router(project) as client:
            await client.call_tool("chem_compute_list_servers", {})
            await client.call_tool(
                "chem_compute_list_tools",
                dict(server="md-analysis", tool="md_analysis_aimd", detail="input"),
            )
            _ok(await _call(client, project, "ingest", **args))
            db = sqlite3.connect(project / "md.db")
            with db:
                audit = json.loads(db.execute("SELECT audit FROM segments").fetchone()[0])
                settings = audit["companions"]["cp2k_input"]["sampling_declarations"]
                settings["thermostat"] = dict(kind="THERMOSTAT", TIMECON=["100"])
                db.execute("UPDATE segments SET audit=?", (json.dumps(audit),))
            db.close()
            old = _ok(await _call(client, project, "inspect", store_path="md.db"))
            assert old["parser_refresh_from_segment"] == 0
            updated = _ok(
                await _call(client, project, "ingest", **args, replace_changed_suffix=True)
            )
            assert updated["replayed_segments"] == [{"segment": 0, "source_frames": 2}]
            fresh = _ok(await _call(client, project, "inspect", store_path="md.db"))
            assert fresh.get("parser_refresh_from_segment") is None
            source = fresh["segments"]["items"][0]["companions"]["cp2k_input"]
            assert source["sampling_declarations"]["thermostat"]["kind"] == "CSVR"

    asyncio.run(run())
