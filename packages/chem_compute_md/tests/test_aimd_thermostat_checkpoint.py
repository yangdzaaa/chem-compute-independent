"""CP2K local NVT must identify the thermostat and native state being resumed."""

import asyncio
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from chem_compute_md.aimd_cp2k_input import input_evidence
from chem_compute_md.aimd_engine_run import inspect_engine_run
from chem_compute_md.aimd_local_input import Protocol, render
from chem_compute_md.aimd_local_run import _checkpoint
from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)
from packages.chem_compute_md.tests.test_aimd_local_run import (
    TOOL,
    _cp2k_protocol,
    _cp_motion,
    _engine,
    _example,
    _stub,
)
from packages.chem_compute_md.tests.test_aimd_mcp import _ok

from mcp import ClientSession


def _protocol(kind="nose_hoover", tau=25):
    example = skill_example(
        "chem-md-real-compute-runbook",
        "md_engine_aimd_run",
        case="local-aimd-prepare",
        reference="cases.md",
    )
    return Protocol.model_validate(
        example["protocol"]
        | dict(
            task="md",
            ensemble="NVT",
            thermostat=kind,
            thermostat_tau_fs=tau,
            temperature_k=100,
            timestep_fs=0.5,
            steps=2,
        )
    )


@pytest.mark.parametrize(("kind", "name"), [("csvr", "CSVR"), ("nose_hoover", "NOSE")])
def test_explicit_cp2k_thermostat_type(tmp_path, kind, name):
    deck, _ = render(_protocol(kind))
    assert f"TYPE {name}\n" in deck
    assert f"&{name}\n" in deck
    assert "TIMECON [fs] 25" in deck
    path = tmp_path / "aimd.in"
    path.write_text(deck)
    declared = input_evidence(path)["sampling_declarations"]["thermostat"]
    assert declared["kind"] == name
    assert declared["kind_source"] == "explicit"
    assert declared["TIMECON"] == ["[fs]", "25.0"]


def test_cp2k_inactive_csvr_subsection_does_not_select_csvr(tmp_path):
    path = tmp_path / "aimd.in"
    deck, _ = render(_protocol("csvr"))
    path.write_text(deck.replace("TYPE CSVR", ""))
    declared = input_evidence(path)["sampling_declarations"]["thermostat"]
    assert declared["kind"] == "NOSE" and declared["kind_source"] == "cp2k_default"
    assert "TIMECON" not in declared
    assert declared["inactive_parameter_sections"] == ["CSVR"]
    path.write_text(deck)
    log = tmp_path / "run.log"
    log.write_text(" THERMOSTAT| Type of thermostat    Nose-Hoover-Chains\n")
    result = inspect_engine_run("cp2k", path, log, {}, None, log_mode="full")
    assert "cp2k_input_output_thermostat_conflict" in result["blockers"]
    path.write_text(deck.replace("&END THERMOSTAT", "&END THERMOSTAT\n&THERMOSTAT\n&END"))
    with pytest.raises(ValueError, match="THERMOSTAT"):
        input_evidence(path)


_NOSE = """&MD
 ENSEMBLE NVT
 STEP_START_VAL 2
 TIME_START_VAL 1.0
 TEMPERATURE 100
 &THERMOSTAT
   TYPE NOSE
   &NOSE
     TIMECON 25.0
     &COORD
     .001 .002 -.003
     &END COORD
     &VELOCITY
     .002 .003 .004
     &END VELOCITY
     &MASS
     1.0 2.0 3.0
     &END MASS
     &FORCE
     0.0 0.0 0.0
     &END FORCE
   &END NOSE
 &END THERMOSTAT
 &AVERAGES T
   &RESTART_AVERAGES
   &END RESTART_AVERAGES
 &END AVERAGES
&END MD
&COORD
H 0 0 0
H 0.74 0 0
&END COORD
&VELOCITY
0 0 0
0 0 0
&END VELOCITY
&EXT_RESTART
 RESTART_THERMOSTAT T
&END EXT_RESTART
"""


def _read_state(tmp_path, text, protocol):
    restart = tmp_path / "aimd-1.restart"
    restart.write_text(text)
    last = SimpleNamespace(
        native_step=2,
        time_fs=1,
        scf_status="converged",
        thermo={"potential_ev": -30},
        symbols=("H", "H"),
        positions=np.array([[0, 0, 0], [0.74, 0, 0]]),
        cell=np.eye(3) * 6,
    )
    return _checkpoint(restart, protocol, last)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("TEMPERATURE 100", "TEMPERATURE 300"),
        ("TIMECON 25.0", "TIMECON 50.0"),
        ("TIMECON 25.0", "TIMECON [ps] 25.0"),
        ("TYPE NOSE", "TYPE CSVR"),
        ("1.0 2.0 3.0", "1.0 2.0"),
        ("1.0 2.0 3.0", "1.0 2.0 -3.0"),
        ("0.0 0.0 0.0", "0.0 nan 0.0"),
        ("&END FORCE", ""),
        ("&END THERMOSTAT", ""),
    ],
)
def test_restart_input_flag_is_not_thermostat_state(tmp_path, old, new):
    protocol = _protocol()
    assert _read_state(tmp_path, _NOSE, protocol)["thermostat_state"] == "exact"
    with pytest.raises(ValueError, match="thermostat restart fields"):
        _read_state(tmp_path, _NOSE.replace(old, new), protocol)


def test_csvr_requires_matching_stream_and_thermostat_energy(tmp_path):
    protocol = _protocol("csvr", tau=None)
    with pytest.raises(ValueError, match="thermostat restart fields"):
        _read_state(tmp_path, _NOSE, protocol)
    before, _, rest = _NOSE.partition("   TYPE NOSE")
    rng = "Wiener process for Thermostat # 1 1 F T F 0.1 " + " ".join(["12345.0"] * 18)
    section = f"""   TYPE CSVR
   &CSVR
     TIMECON [fs] 100
     &THERMOSTAT_ENERGY
       1.23D-04
     &END THERMOSTAT_ENERGY
     &RNG_INIT
{rng}
     &END RNG_INIT
   &END CSVR
 """
    text = before + section + "&END THERMOSTAT" + rest.split("&END THERMOSTAT")[1]
    assert _read_state(tmp_path, text, protocol)["thermostat_state"] == "exact"
    for damaged in (rng, rng.split(" ", 1)[0], "1.23D-04", "100\n     &THERMOSTAT_ENERGY"):
        with pytest.raises(ValueError, match="thermostat restart fields"):
            _read_state(tmp_path, text.replace(damaged, ""), protocol)


def test_simulated_nvt_preserves_evaluated_frames_but_requires_restore_confirmation(tmp_path):
    project = tmp_path.resolve()
    template = _example("local-aimd-prepare")
    template["project_root"] = str(project)
    template["protocol"] = _protocol().model_dump(mode="json")
    _cp2k_protocol(project, template)
    binary = project / "bin"
    binary.mkdir()
    first, first_files = _cp_motion("md", 0, 2)
    second, second_files = _cp_motion("md", 2, 4)
    checkpoint = _NOSE.replace("H 0.74", "H 0.76")
    # Both segments report a thermostat type. The second omits the native
    # confirmation that the particle thermostat was restored.
    code = (
        "print(' THERMOSTAT| Type of thermostat    Nose-Hoover-Chains')\n"
        "if Path('parent.restart').exists():\n"
        + "".join(f"    {line}\n" for line in second_files.splitlines())
        + f"    print({second!r})\n"
        "    raise SystemExit(0)\n"
        + first_files
        + "if Path.cwd().parent.name == 'parent':\n"
        + f"    Path('aimd-1.restart').write_text({checkpoint!r})\n"
    )
    _stub(binary, "cp2k", "CP2K version 2025.1", first, code=code)

    async def run():
        params = router_stdio_parameters(project, PATH=str(binary))
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            await client.call_tool("chem_compute_list_servers", {})
            await client.call_tool(
                "chem_compute_list_tools", dict(server="md-engine", tool=TOOL, detail="input")
            )

            async def start(name, args):
                prepared = _ok(await _engine(client, args))
                cmd = args | dict(
                    operation="run",
                    execute=True,
                    run_id=name,
                    expected_input_sha256=prepared["input_sha256"],
                )
                return (await _engine(client, cmd))["result"]

            short = await start(
                "short", template | {"protocol": template["protocol"] | {"steps": 3}}
            )
            assert short["exit_code"] == 0 and short["state"] == "output_unverified"
            assert not short.get("ingest_segment") and not short.get("checkpoint")
            partial = await start("missing-state", template)
            assert partial["parsed_trajectory"]["frame_count"] == 3
            assert partial["ingest_segment"] and partial["checkpoint"] is None
            assert "thermostat restart fields" in partial["checkpoint_diagnostic"]
            parent = await start("parent", template)
            assert parent["checkpoint"]["thermostat_state"] == "exact"
            continuation = dict(run_id="parent", receipt_sha256=parent["receipt_sha256"])
            child = await start("child", template | {"continuation": continuation})
            assert child["exit_code"] == 0 and child["state"] == "output_unverified"
            assert "did not confirm restoring" in child["diagnostic"]
            assert not child.get("ingest_segment") and not child.get("checkpoint")

    asyncio.run(run())


def test_native_cp2k_csvr_restart_keeps_temperature_and_matches_continuous(tmp_path):
    binary = os.environ.get("CHEM_COMPUTE_TEST_CP2K")
    data = os.environ.get("CHEM_COMPUTE_TEST_CP2K_DATA")
    if not binary or not data:
        pytest.skip("set native CP2K and its public data directory")
    project = tmp_path.resolve()
    template = _example("local-aimd-prepare")
    template["project_root"] = str(project)
    protocol = template["protocol"]
    protocol["geometry"]["positions_angstrom"][1][0] = 0.95
    protocol.update(
        expected_version=os.environ.get("CHEM_COMPUTE_TEST_CP2K_VERSION", "7.1"),
        task="md",
        steps=2,
        ensemble="NVT",
        thermostat="csvr",
        thermostat_tau_fs=25,
        timestep_fs=0.5,
        temperature_k=100,
    )
    for role in ("basis", "potential"):
        spec = protocol["method"][role]
        raw = (Path(data) / spec["path"]).read_bytes()
        (project / spec["path"]).write_bytes(raw)
        spec["sha256"] = hashlib.sha256(raw).hexdigest()

    async def run():
        params = router_stdio_parameters(
            project, PATH=str(Path(binary).parent) + os.pathsep + os.defpath
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            await client.call_tool("chem_compute_list_servers", {})
            schema = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-engine", tool=TOOL, detail="input")
            )
            assert schema.structuredContent["tool_count"] == 1

            async def calculate(name, options):
                plan = _ok(await _engine(client, options))
                assert "TYPE CSVR" in plan["input_text"]
                command = options | dict(
                    operation="run",
                    run_id=name,
                    expected_input_sha256=plan["input_sha256"],
                    execute=True,
                )
                result = _ok(await _engine(client, command))
                assert result["checkpoint"]["thermostat_state"] == "exact"
                declared = result["inspection"]["input"]["sampling_declarations"]
                assert declared["thermostat"]["kind"] == "CSVR"
                return result

            parent = await calculate("first", template)
            continuation = template | dict(
                continuation=dict(run_id="first", receipt_sha256=parent["receipt_sha256"])
            )
            changed = continuation | {"protocol": protocol | {"temperature_k": 300}}
            rejected = (await _engine(client, changed))["result"]
            assert rejected["status"] == "blocked" and "temperature" in rejected["diagnostic"]
            child = await calculate("second", continuation)
            reference = await calculate("control", template | {"protocol": protocol | {"steps": 4}})
            assert child["checkpoint"]["native_step"] == 4
            np.testing.assert_allclose(
                child["checkpoint"]["positions_angstrom"],
                reference["checkpoint"]["positions_angstrom"],
                atol=3e-5,
                rtol=0,
            )
            assert child["checkpoint"]["potential_ev"] == pytest.approx(
                reference["checkpoint"]["potential_ev"], abs=3e-5
            )

            def stream(result):
                path = Path(result["attempt_path"]) / result["checkpoint"]["filename"]
                return path.read_text().split("&RNG_INIT")[1].split("&END RNG_INIT")[0].strip()

            assert stream(child) == stream(reference) != stream(parent)

    asyncio.run(run())
