"""Revalidate approved protocol content and native CP2K step evidence."""

import asyncio
import json
from pathlib import Path

import pytest
from chem_compute_md.protocol_materialize import (
    MaterializeMdProtocolRequest,
    materialize_md_protocol,
)
from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import router_stdio_parameters
from packages.chem_compute_md.tests.test_aimd_local_run import (
    TOOL,
    _cp2k_protocol,
    _cp_motion,
    _engine,
    _example,
    _ok,
    _stub,
)
from packages.chem_compute_md.tests.test_domain_chain_preview import (
    _final_input_approval,
    _protocol_preview_with_manifest,
)
from packages.chem_compute_md.tests.test_protocol_materialize import (
    _minimal_approval_decision,
    _minimal_protocol_preview,
    _minimal_system_preview,
)

from mcp import ClientSession


def test_materialization_must_bind_actual_temperature_and_coordinates():
    system, protocol = _minimal_system_preview(), _minimal_protocol_preview()
    approved = _minimal_approval_decision(system, protocol)
    request = MaterializeMdProtocolRequest(
        request_id="approved",
        protocol_preview=protocol,
        system_preview=system,
        final_input_approval_decision=approved,
        sampling_strategy_ref="uniform",
        equilibration_steps=5000,
        production_steps=50000,
        output_interval_steps=1000,
    )
    assert materialize_md_protocol(request).temperature_k == 300
    for change in (
        dict(protocol_preview=protocol.model_copy(update={"temperature_k": 600.0})),
        dict(system_preview=system.model_copy(update={"coordinate_set_ref": "another-cell"})),
    ):
        with pytest.raises(ValueError, match="final_input_approval_candidate_content_mismatch"):
            materialize_md_protocol(request.model_copy(update=change))


def test_compiled_protocol_must_still_match_its_manifest():
    system, protocol = _protocol_preview_with_manifest()
    request = MaterializeMdProtocolRequest(
        request_id="bound",
        protocol_preview=protocol,
        system_preview=system,
        final_input_approval_decision=_final_input_approval(system, protocol),
        sampling_strategy_ref="uniform",
        equilibration_steps=5000,
        production_steps=25000,
        output_interval_steps=100,
    )
    assert materialize_md_protocol(request).temperature_k == 298.15
    changed = protocol.model_copy(update={"temperature_k": 275})
    with pytest.raises(ValueError, match="md_compiled_input_manifest_content_mismatch"):
        materialize_md_protocol(request.model_copy(update={"protocol_preview": changed}))


@pytest.mark.parametrize("first", [10, 11])
def test_cp2k_old_receipt_only_accepts_adjacent_segments(first):
    from chem_compute_md.aimd_local_run import _complete_cp2k_clock

    record = dict(
        continuation={"native_step": 10},
        parsed_trajectory=dict(
            first_native_step=first, last_native_step=13, frame_count=14 - first
        ),
        ingest_segment={"expected_last_step": 13},
    )
    assert _complete_cp2k_clock(record)
    assert not _complete_cp2k_clock(record | dict(continuation=None))
    assert not _complete_cp2k_clock(record | dict(continuation={"native_step": first - 2}))
    assert not _complete_cp2k_clock(record | dict(ingest_segment={"expected_last_step": 14}))
    assert not _complete_cp2k_clock(record | dict(parsed_trajectory=None))
    assert not _complete_cp2k_clock(
        record | dict(parsed_trajectory=record["parsed_trajectory"] | dict(last_native_step=9))
    )


def test_cp2k_missing_middle_or_displaced_time_cannot_offer_continuation(tmp_path):
    project = tmp_path.resolve()
    binaries = project / "bin"
    binaries.mkdir()
    request = _example("local-aimd-prepare")
    request["project_root"] = str(project)
    protocol = _cp2k_protocol(project, request)
    protocol.update(task="md", steps=2, timestep_fs=0.5, temperature_k=100)

    async def run():
        params = router_stdio_parameters(project, PATH=str(binaries))
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            await client.call_tool("chem_compute_list_servers", {})
            schema = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-engine", tool=TOOL, detail="full")
            )
            assert schema.structuredContent["tools"][0]["name"] == TOOL
            log, program = _cp_motion("md", 0, 2)
            for case in ("clock", "gap", "duplicate", "incomplete", "normal"):
                stdout, producer = log, program
                if case == "clock":
                    stdout = log.replace("Time [fs] 0.5", "Time [fs] 0.7")
                    producer = program.replace("time = 0.5", "time = 0.7")
                if case == "gap":
                    stdout = (
                        log[: log.index(" MD| Step number 1")]
                        + log[log.index(" MD| Step number 2") :]
                    )
                    producer = program + (
                        "for path in Path('.').glob('aimd-*.xyz'):\n"
                        "    rows = path.read_text().splitlines(keepends=True)\n"
                        "    path.write_text(''.join(rows[:4] + rows[8:]))\n"
                    )
                if case == "duplicate":
                    producer = program + (
                        "with Path('aimd-1.restart').open('a') as out:\n"
                        "    out.write('&VELOCITY\\n1 0 0\\n-1 0 0\\n&END VELOCITY\\n')\n"
                    )
                if case == "incomplete":
                    producer = program + (
                        "state = Path('aimd-1.restart')\n"
                        "state.write_text(state.read_text().replace('&VELOCITY', '&INCOMPLETE'))\n"
                    )
                _stub(binaries, "cp2k", "CP2K version 2025.1", stdout, code=producer)
                planned = _ok(await _engine(client, request))
                command = request | dict(
                    operation="run",
                    execute=True,
                    run_id=case,
                    expected_input_sha256=planned["input_sha256"],
                )
                receipt = (await _engine(client, command))["result"]
                if case in ("clock", "gap"):
                    assert receipt["state"] == "output_unverified", receipt.get("parsed_trajectory")
                    assert ("time" if case == "clock" else "clock") in receipt["diagnostic"]
                    assert not receipt.get("checkpoint") and "ingest_segment" not in receipt
                elif case in ("duplicate", "incomplete"):
                    assert receipt["parsed_trajectory"]["frame_count"] == 3
                    assert not receipt["checkpoint"]
                    assert case in receipt["checkpoint_diagnostic"]
                else:
                    assert receipt["state"] == "finished"
                    assert receipt["checkpoint"]["native_step"] == 2
                    # Older attempts could reach the requested end despite missing step 1.
                    path = Path(receipt["attempt_path"]) / "receipt.json"
                    saved = json.loads(path.read_bytes())
                    saved["parsed_trajectory"].update(frame_count=2)
                    path.write_text(json.dumps(saved))
                    replay = (await _engine(client, command))["result"]
                    assert replay["state"] == "output_unverified"
                    assert "clock" in replay["diagnostic"]
                    assert not replay["checkpoint"] and "ingest_segment" not in replay
                    assert replay["reused"] and replay["attempt_path"] == receipt["attempt_path"]
                    assert json.loads(path.read_bytes()) == saved

    asyncio.run(run())
