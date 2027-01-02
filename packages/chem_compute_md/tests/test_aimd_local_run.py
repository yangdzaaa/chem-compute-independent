"""Verify the local AIMD wire interface and idempotent execution with isolated engine stubs."""

import asyncio
import hashlib
import json
import os
import re
import sys
import time
from copy import deepcopy
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from ase.io import read
from ase.units import GPa, Hartree
from mcp.client.stdio import stdio_client
from packages.chem_compute_core.tests._mcp_test_helpers import (
    router_stdio_parameters,
    skill_example,
)
from packages.chem_compute_md.tests.test_aimd_mcp import _call, _ok
from packages.chem_compute_md.tests.test_aimd_pwscf_mcp import _HEADER, _RESULTS

from mcp import ClientSession

TOOL = "md_engine_aimd_run"
CP_LOG = """
 CP2K| version string: CP2K version 2025.1
 GLOBAL| Run type ENERGY_FORCE
 *** SCF run converged ***
 ENERGY| Total FORCE_EVAL ( QS ) energy (a.u.): -1.12
 ATOMIC FORCES in [a.u.]
   1    1 H   0.001 0.0 0.0
   2    1 H  -0.001 0.0 0.0
 SUM OF ATOMIC FORCES
 STRESS| Analytical stress tensor [GPa]
 STRESS| x 1 0 0
 STRESS| y 0 2 0
 STRESS| z 0 0 3
 **** **** ******  **  PROGRAM ENDED AT 00:00
"""


def _file(path, text):
    path.write_text(text)
    return dict(path=path.name, sha256=hashlib.sha256(text.encode()).hexdigest())


def _example(case, tool=TOOL):
    return skill_example("chem-md-real-compute-runbook", tool, case=case, reference="cases.md")


async def _engine(client, parameters):
    response = await client.call_tool(
        "chem_compute_call_tool", dict(server="md-engine", tool=TOOL, arguments=parameters)
    )
    return response.structuredContent


def _stub(directory, engine, version, stdout, *, code=""):
    filename = "cp2k" if engine == "cp2k" else "pw.x"
    target = directory / filename
    target.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "if sys.argv[1] in {'--version', '-help'}:\n"
        f"    print({version!r})\n"
        "    raise SystemExit(0)\n"
        "assert sys.argv[2] == 'aimd.in' and os.environ['OMP_NUM_THREADS'] == '1'\n"
        f"{code}\n"
        f"print({stdout!r}, flush=True)\n"
    )
    target.chmod(0o700)
    return target


def _cp2k_protocol(project, payload):
    protocol = payload["protocol"]
    protocol["method"].update(
        basis=_file(project / "basis", "H DZVP-MOLOPT-GTH\n"),
        potential=_file(project / "potential", "H GTH-PBE-q1\n"),
    )
    return protocol


@pytest.mark.parametrize("engine", ["cp2k", "qe"])
@pytest.mark.parametrize("task", ["single_point", "md", "optimization"])
def test_local_aimd_stdio_prepare_execute_and_import(tmp_path, engine, task):
    root = tmp_path.resolve()
    project = root / "project"
    project.mkdir()
    binaries = root / "bin"
    binaries.mkdir()
    prepare = _example("local-aimd-prepare")
    observe = _example("local-aimd-status")
    prepare["project_root"] = observe["project_root"] = str(project)
    protocol = prepare["protocol"]
    if engine == "cp2k":
        _cp2k_protocol(project, prepare)
        log = CP_LOG
        version = "CP2K version 2025.1"
    else:
        protocol.update(
            expected_version="7.4.1",
            method_ref="qe-pbe-oh",
            geometry=dict(
                symbols=["O", "H"],
                positions_angstrom=[[0, 0, 0], [1.587531625, 0, 0]],
                cell_angstrom=[[5.291772083, 0, 0], [0, 5.291772083, 0], [0, 0, 5.291772083]],
            ),
            method=dict(
                engine="qe",
                cutoff_ry=30,
                density_cutoff_ry=120,
                kinds={
                    symbol: dict(
                        potential=_file(
                            project / f"{symbol}.upf",
                            f'<PP_HEADER element="{symbol}" functional="PBE"/>\n',
                        ),
                        mass_amu=mass,
                    )
                    for symbol, mass in [("O", 16), ("H", 1)]
                },
            ),
        )
        log = (
            _HEADER
            + (
                "PseudoPot. # 1 for O read from file:\n./O.upf\n"
                "PseudoPot. # 2 for H read from file:\n./H.upf\n"
            )
            + _RESULTS
            + "\n JOB DONE.\n"
        )
        version = "Program PWSCF v.7.4.1"
    protocol["task"] = task
    steps = 1
    program = ""
    if task != "single_point":
        protocol["steps"] = steps
        if task == "md":
            protocol.update(timestep_fs=0.5, temperature_k=100)
        if engine == "cp2k":
            log, program = _cp_motion(task, 0, steps)
        else:
            marker = " Entering Dynamics: iteration = 1\n" if task == "md" else ""
            updated = "\nATOMIC_POSITIONS (crystal)\nO 0 0 0\nH .29 0 0\n\n"
            log = log.replace(" JOB DONE.", marker + updated + _RESULTS + "\n JOB DONE.")

    async def exercise(client):
        servers = (await client.call_tool("chem_compute_list_servers", {})).structuredContent
        assert "md-engine" in servers["servers"]
        catalog = (
            await client.call_tool(
                "chem_compute_list_tools",
                dict(
                    selections={"md-engine": [TOOL], "md-analysis": ["md_analysis_aimd"]},
                    detail="full",
                ),
            )
        ).structuredContent
        native = next(item for item in catalog["tools"] if item["name"] == TOOL)
        assert native["annotations"]["readOnlyHint"] is False
        assert set(native["inputSchema"]["discriminator"]["mapping"]) == {
            "prepare",
            "run",
            "status",
            "stop",
        }
        outside = root / "outside"
        outside.write_text("outside")
        bad = deepcopy(prepare)
        if engine == "cp2k":
            bad_artifact = bad["protocol"]["method"]["basis"]
        else:
            bad_artifact = bad["protocol"]["method"]["kinds"]["O"]["potential"]
        bad_artifact["path"] = str(outside)
        assert "source_path_outside_project" in (await _engine(client, bad))["result"]["diagnostic"]
        bad_artifact["path"] = os.path.relpath(outside, project)
        assert "traversal" in (await _engine(client, bad))["result"]["diagnostic"]
        plan = _ok(await _engine(client, prepare))
        assert not plan["executable_available"]
        run = prepare | dict(
            operation="run",
            run_id=observe["run_id"],
            execute=True,
            expected_input_sha256=plan["input_sha256"],
        )
        assert (await _engine(client, run))["result"]["blockers"] == [
            "local_aimd_executable_not_found"
        ]
        _stub(binaries, engine, "Engine with wrong version", log)
        wrong_version = (await _engine(client, run))["result"]
        assert wrong_version["failure"] == "engine_version_unverified_or_conflicting"
        assert not wrong_version["execution_performed"]
        assert (
            wrong_version["output_artifacts"]["version.log"]["sha256"]
            == hashlib.sha256(b"Engine with wrong version\n").hexdigest()
        )
        assert (await _engine(client, run))["result"]["reused"]
        _stub(binaries, engine, version, log, code=program)
        retry = run | dict(attempt=2, previous_receipt_sha256=wrong_version["receipt_sha256"])
        wrong = await _engine(client, retry | {"previous_receipt_sha256": "0" * 64})
        assert "verified failed attempt receipt" in wrong["result"]["diagnostic"]
        result = _ok(await _engine(client, retry))
        assert result["state"] == "finished" and result["exit_code"] == 0 and not result["reused"]
        observed = _ok(await _engine(client, observe | {"attempt": 2}))
        assert observed["receipt_sha256"] == result["receipt_sha256"]
        assert _ok(await _engine(client, retry))["reused"]
        if engine == "qe" and task == "single_point":
            # A one-point axis does not identify vacuum. Keep the default and
            # explicit masks distinct even when both use the same 1x1x1 grid.
            assert "pbc" not in result["ingest_segment"]
            slab = deepcopy(prepare)
            flags = [True, False, True]
            slab["protocol"]["geometry"]["periodic_boundary_flags"] = flags
            slab["protocol"]["method"]["kpoints"] = [1, 1, 1]
            prepared = _ok(await _engine(client, slab))
            surface = _ok(await _engine(client, slab | dict(
                operation="run", run_id="slab", execute=True, expected_input_sha256=prepared["input_sha256"],
            )))
            receipt = Path(surface["attempt_path"]) / "receipt.json"
            sealed = json.loads(receipt.read_text())
            assert sealed["ingest_segment"]["pbc"] == flags
            assert surface["qe_boundary_review"]["pwscf_supercell_pbc"] == [True] * 3
            status = _ok(await _engine(client, observe | dict(run_id="slab")))
            assert status["trajectory_ingest"]["segment"]["pbc"] == flags
            # Replay a pre-mask receipt without rewriting it or its input identities.
            del sealed["ingest_segment"]["pbc"]
            legacy = json.dumps(sealed).encode()
            receipt.write_bytes(legacy)
            restored = _ok(await _engine(client, observe | dict(run_id="slab")))
            assert receipt.read_bytes() == legacy
            assert restored["receipt_sha256"] == hashlib.sha256(legacy).hexdigest()
            assert restored["physics_sha256"] == status["physics_sha256"]
            assert restored["qe_boundary_review"]["status"] == "restored_for_ingest"
            assert restored["trajectory_ingest"] == status["trajectory_ingest"]
            folder = Path(surface["attempt_path"])
            analysis = _ok(await _call(client, folder, "ingest", execute=True, store_path="slab.db",
                                       segments=[restored["ingest_segment"]]))
            assert analysis["pbc"] == flags
        if engine == "qe" and task == "optimization":
            # Reuse a surface mesh without inferring any frozen layer from PBC.
            slab = deepcopy(prepare)
            slab["protocol"]["geometry"]["periodic_boundary_flags"] = [True, False, True]
            method = slab["protocol"]["method"]
            method.update(kpoints=[2, 1, 3], kpoints_strategy="monkhorst-pack")
            mobile = _ok(await _engine(client, slab))
            assert not read(StringIO(mobile["input_text"]), format="espresso-in").constraints
            method["fixed_atom_indices_1based"] = [1]
            frozen = _ok(await _engine(client, slab))
            assert not frozen["execution_performed"] and frozen["input_sha256"] != mobile["input_sha256"]
            deck = frozen["input_text"]
            assert "K_POINTS automatic\n2 1 3  1 0 0" in deck and "'relax'" in deck
            atoms = read(StringIO(deck), format="espresso-in")
            assert list(atoms.symbols) == ["O", "H"]
            assert atoms.constraints[0].get_indices().tolist() == [0]
            for indices in ([1, 1], [3], [1, 2]):
                method["fixed_atom_indices_1based"] = indices
                assert "mobile atom" in (await _engine(client, slab))["result"]["diagnostic"]
            method["fixed_atom_indices_1based"] = [1]
            slab["protocol"].pop("steps")
            slab["protocol"]["task"] = "single_point"
            assert "fixed atoms require QE optimization" in (await _engine(client, slab))["result"]["diagnostic"]

            # With nstep=1 the trailing card is an unevaluated proposal.
            first = log.partition("ATOMIC_POSITIONS")[0]
            limit = "     The maximum number of steps has been reached.\n"
            for name, output in (
                ("limit", first + limit + updated + " JOB DONE.\n"),
                ("open", first + limit + updated),
                ("unexplained", first + updated + " JOB DONE.\n"),
            ):
                _stub(binaries, engine, version, "", code=f"print({output!r}); sys.exit(3)")
                failed = (await _engine(client, run | {"run_id": name}))["result"]
                assert failed["state"] == "failed" and failed["exit_code"] == 3
                if name != "limit":
                    assert "ingest_segment" not in failed
                    continue
                limited = (await _engine(client, observe | {"run_id": name}))["result"]
                assert limited["inspection"]["log"]["optimization_termination"] == "step_limit"
                assert limited["parsed_trajectory"]["last_native_step"] == 0
                folder = Path(limited["attempt_path"])
                _ok(await _call(client, folder, "ingest", execute=True, store_path="limit.db",
                                segments=[limited["ingest_segment"]]))
                start = _ok(await _call(client, folder, "frame", store_path="limit.db", step=0))
                assert start["positions_angstrom"][1][0] == pytest.approx(1.587531625)
                assert start["scf"] == "converged" and start["forces_ev_per_angstrom"]
            _stub(binaries, engine, version, log, code=program)
        staged = project / ("basis" if engine == "cp2k" else "O.upf")
        staged.unlink()
        replay = _ok(await _engine(client, retry))
        assert replay["reused"] and replay["receipt_sha256"] == result["receipt_sha256"]
        altered = deepcopy(retry)
        altered["protocol"]["method_ref"] += "-changed"
        assert "binds different input" in (await _engine(client, altered))["result"]["diagnostic"]
        attempt = Path(result["attempt_path"])
        inspection = result["inspect_request"].copy()
        operation = inspection.pop("operation")
        assert (
            _ok(await _call(client, attempt, operation, **inspection))["log"]["state"]
            == "termination_seen"
        )
        segment = result["ingest_segment"]
        handoff = result["trajectory_ingest"]
        assert replay["trajectory_ingest"] == observed["trajectory_ingest"] == handoff
        namespace = Path(handoff["project_root"])
        assert namespace == attempt.parent.parent
        assert handoff["segment"]["expected_last_step"] == result["parsed_trajectory"]["last_native_step"]
        for key, value in segment.items():
            if key == "qe_upf_paths":
                assert value == result["inspect_request"]["artifacts"]
                for name, copy in value.items():
                    assert namespace / handoff["segment"][key][name] == attempt / copy
            elif key == "path" or key.endswith("_path"):
                assert namespace / handoff["segment"][key] == attempt / value
            else:
                assert handoff["segment"][key] == value
        shared = _ok(
            await _call(
                client, namespace, "ingest", execute=True, store_path="chain.db",
                segments=[handoff["segment"]],
            )
        )
        ingest = _ok(
            await _call(
                client, attempt, "ingest", execute=True, store_path="test.db", segments=[segment]
            )
        )
        expected_count = 1 if task == "single_point" else 2
        assert ingest["frame_count"] == result["parsed_trajectory"]["frame_count"] == expected_count
        assert shared["frame_count"] == expected_count
        frame = _ok(await _call(client, attempt, "frame", store_path="test.db", step=0))
        assert frame["scf"] == "converged"
        assert frame["forces_ev_per_angstrom"] is not None
        assert frame["stress_ev_per_angstrom3"] is not None
        if engine == "cp2k":
            assert frame["thermo"]["potential_ev"] == pytest.approx(-1.12 * Hartree)
        static = _example("local-aimd-static-step", tool="md_analysis_aimd")
        static_request = static["request"]
        static_request.update(store_path="test.db", destination="static")
        static_request["options"].update(static_steps=[0], static_geometry_format=engine)
        static_operation = static_request.pop("operation")
        proposed = _ok(
            await _call(
                client, attempt, static_operation, execute=static["execute"], **static_request
            )
        )
        assert proposed["frames"][0]["static_geometry"]["engine"] == engine
        assert proposed["selection_basis"] == "explicit_static_steps"
        missing = await _call(
            client,
            attempt,
            "select",
            store_path="test.db",
            execute=True,
            destination="invalid-static",
            options=dict(static_steps=[123], static_geometry_format=engine, converged_only=True),
        )
        assert "not committed" in missing["result"]["message"]
        assert not (attempt / "invalid-static").exists()
        if engine == "qe" and task == "single_point":
            pins = segment["qe_expected_sha256"]
            assert pins.keys() == {"path", "input_path", "time_path", "qe_upf:O.upf", "qe_upf:H.upf"}
            assert frame["qe_upf_review"]["check"] == "unverified"  # no native MD5 in this stub
            label = _ok(await _call(
                client, namespace, "label", store_path="chain.db", label_step=0,
                frame_id="a" * 64, source_to_label_atom_index=[0, 1], energy_kind="potential_ev",
            ))
            assert {role: ref["sha256"] for role, ref in label["artifact_refs"].items()} == pins
            for role, name in (("qe_upf:O.upf", "O.upf"), ("input_path", "aimd.in"), ("path", "stdout.log")):
                target = attempt / name
                original = target.read_bytes()
                target.write_bytes(original + b"\n")
                changed = await _call(
                    client, namespace, "ingest", execute=True, store_path="changed.db",
                    segments=[handoff["segment"]],
                )
                error = changed["result"]["error"]
                assert error["code"] == "qe_handoff_artifact_changed" and role in error["message"]
                target.write_bytes(original)
        else:
            assert "qe_expected_sha256" not in segment and "qe_upf_paths" not in segment
        if engine == "qe" and task in ("single_point", "optimization"):
            inventory = observed["qe_retention"]
            assert inventory["integrity"] == "verified"
            assert set(inventory["required"]) == {"started.json", "receipt.json", *observed["output_artifacts"]}
            assert set(inventory["matched"]) == set(observed["output_artifacts"])
            assert {"version.err", "version.log"} <= set(inventory["matched"])
            # Do not drop an empty diagnostic attachment. Also detect same-size replacements.
            (attempt / "version.err").rename(attempt / "removed")
            version_log = attempt / "version.log"
            version_log.write_bytes(b"x" * version_log.stat().st_size)
        else:
            assert "qe_retention" not in observed
        stdout = attempt / "stdout.log"
        stdout.write_text(stdout.read_text() + "\nchanged\n")
        stale = (await _engine(client, observe | {"attempt": 2}))["result"]
        assert stale["state"] == "evidence_changed" and "ingest_segment" not in stale
        if engine == "qe" and task in ("single_point", "optimization"):
            review = stale["qe_retention"]
            assert review["integrity"] == review["attempt_state"] == "evidence_changed"
            assert review["recorded_state"] == "finished"
            assert review["missing"] == ["version.err"]
            assert set(review["changed"]) == {"version.log", "stdout.log"}
            assert "aimd.in" in review["matched"] and not review["unverified"]
            assert "trajectory_ingest" not in stale

    async def run():
        settings = router_stdio_parameters(
            project, PATH=str(binaries), CHEM_COMPUTE_EVIDENCE_ROOT=str(root)
        )
        async with stdio_client(settings) as stream, ClientSession(*stream) as client:
            await client.initialize()
            await exercise(client)

    asyncio.run(run())


def test_native_qe_small_molecule_through_stdio(tmp_path):
    pw = os.environ.get("CHEM_COMPUTE_TEST_PW_X")
    pseudo = os.environ.get("CHEM_COMPUTE_TEST_H_UPF")
    if not pw or not pseudo:
        pytest.skip("set the native pw.x and public H UPF paths for an isolated integration check")
    project = tmp_path.resolve()
    target = project / "H.upf"
    target.write_bytes(Path(pseudo).read_bytes())
    template = _example("local-aimd-prepare")
    template["project_root"] = str(project)
    template["protocol"].update(
        expected_version=os.environ.get("CHEM_COMPUTE_TEST_QE_VERSION", "7.6"),
        method_ref="qe-public-h2-" + hashlib.sha256(target.read_bytes()).hexdigest(),
        geometry=dict(
            symbols=["H", "H"],
            positions_angstrom=[[2.5, 3, 3], [3.45, 3, 3]],
            cell_angstrom=[[6, 0, 0], [0, 6, 0], [0, 0, 6]],
        ),
        method=dict(
            engine="qe",
            cutoff_ry=35,
            density_cutoff_ry=280,
            kinds={
                "H": dict(
                    mass_amu=1.008,
                    potential=dict(
                        path=target.name, sha256=hashlib.sha256(target.read_bytes()).hexdigest()
                    ),
                )
            },
        ),
    )

    async def run():
        settings = router_stdio_parameters(
            project, PATH=str(Path(pw).parent) + os.pathsep + os.defpath
        )
        async with stdio_client(settings) as stream, ClientSession(*stream) as client:
            await client.initialize()
            await client.call_tool("chem_compute_list_servers", {})
            catalog = await client.call_tool(
                "chem_compute_list_tools",
                dict(
                    selections={"md-engine": [TOOL], "md-analysis": ["md_analysis_aimd"]},
                    detail="full",
                ),
            )
            assert len(catalog.structuredContent["tools"]) == 2
            for task in ("single_point", "md", "optimization"):
                prepare = deepcopy(template)
                prepare["protocol"]["task"] = task
                if task == "md":
                    prepare["protocol"].update(steps=2, timestep_fs=0.5, temperature_k=100)
                elif task == "optimization":
                    prepare["protocol"]["steps"] = 15
                plan = _ok(await _engine(client, prepare))
                assert plan["executable_available"]
                call = prepare | dict(
                    operation="run",
                    run_id=task,
                    execute=True,
                    expected_input_sha256=plan["input_sha256"],
                )
                reply = await _engine(client, call)
                result = reply["result"]
                assert result["state"] == "finished", _native_diagnostic(result)
                assert result["exit_code"] == 0
                attempt = Path(result["attempt_path"])
                segment = result["ingest_segment"]
                ingested = _ok(
                    await _call(
                        client,
                        attempt,
                        "ingest",
                        execute=True,
                        store_path="qe.db",
                        segments=[segment],
                    )
                )
                assert ingested["frame_count"] >= (1 if task == "single_point" else 2)
                frame = _ok(await _call(client, attempt, "frame", store_path="qe.db", step=0))
                atoms = read(attempt / "stdout.log", format="espresso-out", index=0)
                assert frame["scf"] == "converged"
                np.testing.assert_allclose(
                    frame["forces_ev_per_angstrom"], atoms.get_forces(), atol=1e-10
                )
                np.testing.assert_allclose(
                    frame["stress_ev_per_angstrom3"], atoms.get_stress(), atol=1e-10
                )
                pressure = float(
                    re.search(
                        r"total\s+stress .*?P=\s+([+-]?[\d.]+)",
                        (attempt / "stdout.log").read_text(),
                    )[1]
                )
                assert -np.mean(frame["stress_ev_per_angstrom3"][:3]) == pytest.approx(
                    pressure * GPa / 10, abs=GPa * 0.0006
                )
                assert frame["thermo"]["potential_ev"] == pytest.approx(
                    atoms.get_potential_energy()
                )
                if task == "optimization":
                    assert result["inspection"]["log"]["optimization_termination"] == "converged"
                    await _native_static_label(client, template, result, step=1)

    asyncio.run(run())


def test_native_qe_stop_resume_and_geometry_only_recovery(tmp_path):
    pw = os.environ.get("CHEM_COMPUTE_TEST_PW_X")
    pseudo = os.environ.get("CHEM_COMPUTE_TEST_H_UPF")
    if not pw or not pseudo:
        pytest.skip("set the native pw.x and public H UPF paths for an isolated integration check")
    project = tmp_path.resolve()
    prepare = _example("local-qe-md-prepare")
    stop = _example("local-qe-md-stop")
    prepare["project_root"] = stop["project_root"] = str(project)
    protocol = prepare["protocol"]
    pseudo_bytes = Path(pseudo).read_bytes()
    (project / "H.upf").write_bytes(pseudo_bytes)
    potential = protocol["method"]["kinds"]["H"]["potential"]
    potential["sha256"] = hashlib.sha256(pseudo_bytes).hexdigest()
    protocol["method_ref"] += "-" + potential["sha256"]
    protocol["expected_version"] = os.environ.get("CHEM_COMPUTE_TEST_QE_VERSION", "7.6")
    protocol["steps"] = 12

    async def exercise(first, second):
        async def launch(ready, run_id):
            plan = _ok(await _engine(first, ready))
            return ready | dict(
                operation="run",
                execute=True,
                run_id=run_id,
                expected_input_sha256=plan["input_sha256"],
            )

        schema = (
            await first.call_tool(
                "chem_compute_list_tools",
                dict(
                    selections={"md-engine": [TOOL], "md-analysis": ["md_analysis_aimd"]},
                    detail="full",
                ),
            )
        ).structuredContent
        assert len(schema["tools"]) == 2
        parent_call = await launch(prepare, stop["run_id"])
        start = time.perf_counter()
        running = asyncio.create_task(_engine(first, parent_call))
        observe = dict(operation="status", project_root=str(project), run_id=stop["run_id"])
        stop_sent = False
        try:
            while not running.done():
                status = (await _engine(second, observe))["result"]
                if (status.get("last_reported_tail_step") or 0) >= 1:
                    wrong = (await _engine(second, stop))["result"]
                    assert "binds different input" in wrong["diagnostic"]
                    stop["expected_input_sha256"] = parent_call["expected_input_sha256"]
                    stop_sent = (await _engine(second, stop))["result"]["stop_requested"]
                    break
                await asyncio.sleep(0.01)
        finally:
            parent = (await running)["result"]
        stopped_seconds = time.perf_counter() - start
        assert stop_sent
        assert parent["state"] == "stopped", _native_diagnostic(parent)
        assert parent["native_exit_status"] == 255 and parent["exit_code"] in {0, 255}
        checkpoint = parent["checkpoint"]
        assert checkpoint is not None, parent["checkpoint_diagnostic"]
        step = checkpoint["native_step"]
        assert 1 <= step < protocol["steps"]
        assert checkpoint["time_fs"] == step * 0.5
        assert parent["parsed_trajectory"]["last_native_step"] == step - 1
        assert checkpoint["velocity_state"] == "two_native_position_verlet_levels"
        assert (await _engine(first, parent_call))["result"]["reused"]
        assert not (await _engine(second, stop))["result"]["stop_requested"]

        continuation = deepcopy(prepare) | {
            "continuation": dict(run_id=stop["run_id"], receipt_sha256=parent["receipt_sha256"])
        }
        continuation["protocol"]["steps"] -= step
        changed = deepcopy(continuation)
        changed["protocol"]["timestep_fs"] = 0.4
        assert "same physical protocol" in (await _engine(first, changed))["result"]["diagnostic"]

        attempt = Path(parent["attempt_path"])
        wfc = attempt / "scratch/aimd.wfc1"
        staged = wfc.with_name("test-withheld.wfc1")
        wfc.rename(staged)
        try:
            observed = (await _engine(second, observe))["result"]
            assert observed["checkpoint"] is None and observed["ingest_segment"]
            rejected = (await _engine(first, continuation))["result"]
            assert "checkpoint file missing" in rejected["diagnostic"]
        finally:
            staged.rename(wfc)

        resume_call = await launch(continuation, "resumed")
        charge_name = next(name for name in checkpoint["files"] if "/charge-density." in name)
        charge = attempt / charge_name
        charge_contents = charge.read_bytes()
        try:
            charge.write_bytes(charge_contents[:-1] + bytes([charge_contents[-1] ^ 1]))
            denied = (await _engine(first, resume_call))["result"]
            assert f"checkpoint file changed: {charge_name}" in denied["diagnostic"]
            assert not (attempt.parent.parent / "resumed").exists()
        finally:
            charge.write_bytes(charge_contents)

        start = time.perf_counter()
        replay = await asyncio.gather(_engine(first, resume_call), _engine(second, resume_call))
        children = [response["result"] for response in replay]
        assert sorted(item["reused"] for item in children) == [False, True]
        child = next(item for item in children if not item["reused"])
        child_seconds = time.perf_counter() - start
        assert child["state"] == "finished", _native_diagnostic(child)
        assert child["checkpoint"] is not None, child["checkpoint_diagnostic"]
        assert child["parsed_trajectory"]["first_native_step"] == step
        assert child["checkpoint"]["native_step"] == protocol["steps"]
        tail = deepcopy(prepare) | {
            "continuation": dict(run_id="resumed", receipt_sha256=child["receipt_sha256"])
        }
        tail["protocol"]["steps"] = 2
        final = _ok(await _engine(first, await launch(tail, "from-clean-segment")))
        assert final["parsed_trajectory"]["first_native_step"] == protocol["steps"]
        assert (await _engine(second, observe))["result"]["checkpoint"] == checkpoint
        uninterrupted = deepcopy(prepare)
        uninterrupted["protocol"]["steps"] += 2
        full_call = await launch(uninterrupted, "uninterrupted")
        start = time.perf_counter()
        full = _ok(await _engine(first, full_call))
        full_seconds = time.perf_counter() - start

        analysis_root = attempt.parent.parent
        observed_frames = {}
        for store, source_runs in (("stitched.db", [parent, child, final]), ("full.db", [full])):
            details = _ok(
                await _call(
                    first,
                    analysis_root,
                    "ingest",
                    execute=True,
                    store_path=store,
                    segments=[_absolute_segment(result) for result in source_runs],
                )
            )
            assert details["frame_count"] == uninterrupted["protocol"]["steps"]
            observed_frames[store] = [
                _ok(await _call(first, analysis_root, "frame", store_path=store, step=index))
                for index in range(details["frame_count"])
            ]
        stitched, full_frames = observed_frames.values()
        for lhs, rhs in zip(stitched, full_frames, strict=True):
            assert lhs["time_fs"] == rhs["time_fs"]
            assert lhs["scf"] == rhs["scf"] == "converged"
            np.testing.assert_allclose(
                lhs["positions_angstrom"], rhs["positions_angstrom"], atol=8e-6
            )
            np.testing.assert_allclose(
                lhs["forces_ev_per_angstrom"], rhs["forces_ev_per_angstrom"], atol=5e-4
            )
            np.testing.assert_allclose(
                lhs["stress_ev_per_angstrom3"], rhs["stress_ev_per_angstrom3"], atol=5e-6
            )
            assert lhs["thermo"]["potential_ev"] == pytest.approx(
                rhs["thermo"]["potential_ev"], abs=6e-5
            )
        np.testing.assert_allclose(
            stitched[step]["positions_angstrom"], checkpoint["positions_angstrom"], atol=3e-5
        )
        np.testing.assert_allclose(
            np.asarray(stitched[1]["positions_angstrom"])[:, 1]
            - np.asarray(stitched[0]["positions_angstrom"])[:, 1],
            np.asarray(protocol["initial_velocities_angstrom_fs"])[:, 1] * 0.5,
            atol=2e-6,
        )
        distance = [
            np.linalg.norm(np.diff(stitched[i]["positions_angstrom"], axis=0))
            for i in (step - 1, step)
        ]
        enter = float((min(distance) * 2 + max(distance)) / 3)
        leave = float((max(distance) * 2 + min(distance)) / 3)
        direction = "enter" if distance[1] < distance[0] else "leave"
        selected = _ok(
            await _call(
                first,
                analysis_root,
                "select",
                store_path="stitched.db",
                options=dict(
                    minimum_spacing_fs=0.5,
                    converged_only=True,
                    pair_event=dict(
                        atoms=[0, 1],
                        direction=direction,
                        enter_angstrom=enter,
                        leave_angstrom=leave,
                        before_fs=0.5,
                        after_fs=0.5,
                    ),
                ),
            )
        )
        crossing = next(
            row["pair_event"]
            for row in selected["frames"]
            if row.get("pair_event") and row["pair_event"]["step"] == step
        )
        assert crossing["before_source"]["segment"] != crossing["entry_source"]["segment"]
        assert crossing["before_source"]["step"] == step - 1

        fresh = deepcopy(prepare)
        fresh["protocol"]["steps"] = 2
        fresh["protocol"]["geometry"]["positions_angstrom"] = stitched[step - 1][
            "positions_angstrom"
        ]
        fresh_run = _ok(await _engine(first, await launch(fresh, "geometry-only")))
        assert (
            fresh_run["ingest_segment"]["trajectory_id"]
            != parent["ingest_segment"]["trajectory_id"]
        )
        assert fresh_run["parsed_trajectory"]["first_native_step"] == 0
        assert fresh_run["continuation"] is None
        mixed = await _call(
            first,
            analysis_root,
            "ingest",
            execute=True,
            store_path="mixed.db",
            segments=[_absolute_segment(parent), _absolute_segment(fresh_run)],
        )
        assert mixed["result"]["error"]["code"] == "method_changed"

        structure = stitched[step]["positions_angstrom"]
        forces = stitched[step]["forces_ev_per_angstrom"]
        energies = []
        for label, displacement in (("minus", -0.001), ("plus", 0.001)):
            sp = deepcopy(prepare)
            for key in ("steps", "timestep_fs", "temperature_k", "initial_velocities_angstrom_fs"):
                del sp["protocol"][key]
            sp["protocol"]["task"] = "single_point"
            sp["protocol"]["geometry"]["positions_angstrom"] = deepcopy(structure)
            sp["protocol"]["geometry"]["positions_angstrom"][1][0] += displacement
            result = _ok(await _engine(first, await launch(sp, "qe-force-" + label)))
            atoms = read(Path(result["attempt_path"]) / "stdout.log", format="espresso-out")
            energies.append(atoms.get_potential_energy())
        assert forces[1][0] == pytest.approx(-(energies[1] - energies[0]) / 0.002, abs=0.02)
        sp["protocol"]["geometry"] = deepcopy(protocol["geometry"])
        await _native_static_label(first, sp, child, step=step)
        print(
            f"QE stopped at {step}: stop/resume/full {stopped_seconds:.3f}/"
            f"{child_seconds:.3f}/{full_seconds:.3f}s; "
            f"checkpoint bytes {sum(item['bytes'] for item in checkpoint['files'].values())}; "
            f"parent receipt bytes {(attempt / 'receipt.json').stat().st_size}"
        )

    async def run():
        settings = router_stdio_parameters(
            project, PATH=str(Path(pw).parent) + os.pathsep + os.defpath
        )
        async with (
            stdio_client(settings) as left,
            ClientSession(*left) as first,
            stdio_client(settings) as right,
            ClientSession(*right) as second,
        ):
            await first.initialize()
            await second.initialize()
            servers = (await first.call_tool("chem_compute_list_servers", {})).structuredContent
            assert "md-engine" in servers["servers"]
            await exercise(first, second)

    asyncio.run(run())


def test_native_cp2k_small_molecule_through_stdio(tmp_path):
    cp2k = os.environ.get("CHEM_COMPUTE_TEST_CP2K")
    data = os.environ.get("CHEM_COMPUTE_TEST_CP2K_DATA")
    if not cp2k or not data:
        pytest.skip("set the native CP2K and its data directory for an isolated integration check")
    project = tmp_path.resolve()
    template = _example("local-aimd-prepare")
    template["project_root"] = str(project)
    protocol = template["protocol"]
    protocol["expected_version"] = os.environ.get("CHEM_COMPUTE_TEST_CP2K_VERSION", "7.1")
    protocol["geometry"]["positions_angstrom"][1][0] = 0.95
    for field, name in [("basis", "BASIS_MOLOPT"), ("potential", "GTH_POTENTIALS")]:
        sample = (Path(data) / name).read_bytes()
        (project / name).write_bytes(sample)
        protocol["method"][field] = dict(path=name, sha256=hashlib.sha256(sample).hexdigest())

    async def run():
        settings = router_stdio_parameters(
            project, PATH=str(Path(cp2k).parent) + os.pathsep + os.defpath
        )
        async with stdio_client(settings) as stream, ClientSession(*stream) as client:
            await client.initialize()
            await client.call_tool("chem_compute_list_servers", {})
            await client.call_tool(
                "chem_compute_list_tools",
                dict(
                    selections={"md-engine": [TOOL], "md-analysis": ["md_analysis_aimd"]},
                    detail="full",
                ),
            )

            async def calculate(run_id, task, continuation=None, **adjustments):
                ready = deepcopy(template)
                if continuation is not None:
                    ready["continuation"] = continuation
                ready["protocol"].update(task=task, **adjustments)
                plan = _ok(await _engine(client, ready))
                assert plan["executable_available"]
                response = await _engine(
                    client,
                    ready
                    | dict(
                        operation="run",
                        run_id=run_id,
                        execute=True,
                        expected_input_sha256=plan["input_sha256"],
                    ),
                )
                result = response["result"]
                assert result["state"] == "finished", _native_diagnostic(result)
                return result

            result = await calculate("cp2k-sp", "single_point")
            attempt = Path(result["attempt_path"])
            _ok(
                await _call(
                    client,
                    attempt,
                    "ingest",
                    execute=True,
                    store_path="cp2k.db",
                    segments=[result["ingest_segment"]],
                )
            )
            frame = _ok(await _call(client, attempt, "frame", store_path="cp2k.db", step=0))
            assert frame["scf"] == "converged"
            assert np.isfinite(frame["stress_ev_per_angstrom3"]).all()
            trace = float(
                re.search(
                    r"1/3 Trace\(stress tensor\):\s+(\S+)", (attempt / "stdout.log").read_text()
                )[1]
            )
            assert -np.mean(frame["stress_ev_per_angstrom3"][:3]) == pytest.approx(
                trace * GPa, abs=1e-8
            )
            assert np.linalg.norm(frame["forces_ev_per_angstrom"]) > 1e-3
            forces = np.asarray(frame["forces_ev_per_angstrom"])
            np.testing.assert_allclose(forces.sum(axis=0), 0, atol=0.002)

            energies = []
            for suffix, offset in [("minus", -0.001), ("plus", 0.001)]:
                geometry = deepcopy(protocol["geometry"])
                geometry["positions_angstrom"][1][0] += offset
                perturbed = await calculate("cp2k-" + suffix, "single_point", geometry=geometry)
                attempt = Path(perturbed["attempt_path"])
                _ok(
                    await _call(
                        client,
                        attempt,
                        "ingest",
                        execute=True,
                        store_path="check.db",
                        segments=[perturbed["ingest_segment"]],
                    )
                )
                value = _ok(await _call(client, attempt, "frame", store_path="check.db", step=0))
                energies.append(value["thermo"]["potential_ev"])
            assert forces[1, 0] == pytest.approx(-(energies[1] - energies[0]) / 0.002, abs=0.12)
            for task, options in [
                ("md", dict(steps=2, timestep_fs=0.5, temperature_k=100)),
                ("optimization", dict(steps=10)),
            ]:
                moved = await calculate("cp2k-" + task, task, **options)
                assert moved["parsed_trajectory"]["frame_count"] >= 2
                attempt = Path(moved["attempt_path"])
                ingest = _ok(
                    await _call(
                        client,
                        attempt,
                        "ingest",
                        execute=True,
                        store_path="cp2k.db",
                        segments=[moved["ingest_segment"]],
                    )
                )
                assert ingest["frame_count"] == moved["parsed_trajectory"]["frame_count"]
                tail = _ok(
                    await _call(
                        client,
                        attempt,
                        "frame",
                        store_path="cp2k.db",
                        step=moved["parsed_trajectory"]["last_native_step"],
                    )
                )
                atoms = read(attempt / moved["ingest_segment"]["path"], format="xyz", index=-1)
                np.testing.assert_allclose(tail["positions_angstrom"], atoms.positions, atol=1e-10)
                if task == "md":
                    assert moved["checkpoint"]["native_step"] == 2
                    assert moved["ingest_segment"]["expected_last_step"] == 2
                    assert moved["ingest_segment"]["thermo_path"] == "aimd-1.ener"
                    assert "aimd-1.ener" in moved["output_artifacts"]
                    thermo = np.loadtxt(attempt / "aimd-1.ener")
                    assert tail["thermo"]["temperature_k"] == pytest.approx(thermo[-1, 3])
                    assert tail["thermo"]["kinetic_ev"] == pytest.approx(thermo[-1, 2] * Hartree)
                    assert tail["thermo"]["cp2k_conserved_ev"] == pytest.approx(thermo[-1, 5] * Hartree)
                    child = await calculate(
                        "cp2k-md-resume",
                        "md",
                        continuation=dict(run_id="cp2k-md", receipt_sha256=moved["receipt_sha256"]),
                        **options,
                    )
                    assert child["parsed_trajectory"]["first_native_step"] in (2, 3)
                    assert child["parsed_trajectory"]["last_native_step"] == 4
                    assert child["checkpoint"]["time_fs"] == 2
                    combined = _ok(
                        await _call(
                            client,
                            attempt.parent.parent,
                            "ingest",
                            execute=True,
                            store_path="stitched.db",
                            segments=[_absolute_segment(moved), _absolute_segment(child)],
                        )
                    )
                    assert combined["frame_count"] == 5
                    restarted = _ok(await _call(
                        client, attempt.parent.parent, "frame", store_path="stitched.db", step=4
                    ))
                    last = np.loadtxt(Path(child["attempt_path"]) / "aimd-1.ener", ndmin=2)[-1]
                    assert restarted["thermo"]["temperature_k"] == pytest.approx(last[3])
                    assert restarted["thermo"]["cp2k_conserved_ev"] == pytest.approx(last[5] * Hartree)
                else:
                    assert moved["inspection"]["log"]["optimization_termination"] == "converged"
                    assert moved["parsed_trajectory"]["scf"]["converged"] >= 1
                    await _native_static_label(client, template, moved, step=1)

            nvt = await calculate(
                "cp2k-nvt",
                "md",
                ensemble="NVT",
                thermostat="nose_hoover",
                thermostat_tau_fs=25,
                steps=2,
                timestep_fs=0.5,
                temperature_k=100,
            )
            assert nvt["checkpoint"]["thermostat_state"] == "exact"
            resumed = await calculate(
                "cp2k-nvt-resume",
                "md",
                continuation=dict(run_id="cp2k-nvt", receipt_sha256=nvt["receipt_sha256"]),
                ensemble="NVT",
                thermostat="nose_hoover",
                thermostat_tau_fs=25,
                steps=1,
                timestep_fs=0.5,
                temperature_k=100,
            )
            assert resumed["checkpoint"]["thermostat_state"] == "exact"

    asyncio.run(run())


def _native_diagnostic(result):
    path = Path(result["attempt_path"])
    logs = {
        name: (path / name).read_text(errors="replace")[-2000:]
        for name in ("version.log", "version.err", "stdout.log", "stdout.err")
        if (path / name).is_file()
    }
    return {
        "diagnostic": result.get("diagnostic"),
        "failure": result.get("failure"),
        "inspection": result.get("inspection", {}).get("log"),
        "logs": logs,
    }


def _absolute_segment(run):
    path = Path(run["attempt_path"])
    return {
        key: str(path / value) if key == "path" or key.endswith("_path") else value
        for key, value in run["ingest_segment"].items()
    }


async def _native_static_label(client, template, run, *, step):
    from chem_compute_ml.mlp_fitting_data import labeled_frames_from_extxyz

    attempt = Path(run["attempt_path"])
    analysis_root = attempt.parent.parent
    source_store = "reference.db"
    _ok(
        await _call(
            client,
            analysis_root,
            "ingest",
            execute=True,
            store_path=source_store,
            segments=[_absolute_segment(run)],
        )
    )
    protocol = deepcopy(template["protocol"])
    engine = protocol["method"]["engine"]
    chosen = _ok(
        await _call(
            client,
            analysis_root,
            "select",
            store_path=source_store,
            execute=True,
            destination="selected",
            options=dict(static_steps=[step], static_geometry_format=engine, converged_only=True),
        )
    )
    frame = _ok(await _call(client, analysis_root, "frame", store_path=source_store, step=step))
    row = chosen["frames"][0]
    static = row["static_geometry"]
    exported = analysis_root / "selected" / static["filename"]
    if engine == "qe":
        species = "".join(
            f"{symbol} {kind['mass_amu']} {symbol}.upf\n"
            for symbol, kind in protocol["method"]["kinds"].items()
        )
        prefix = (
            f"&SYSTEM\nibrav=0,nat={len(frame['symbols'])},ntyp={len(protocol['method']['kinds'])}\n"
            f"/\nATOMIC_SPECIES\n{species}"
        )
        atoms = read(
            StringIO(prefix + exported.read_text() + "K_POINTS gamma\n"), format="espresso-in"
        )
        np.testing.assert_allclose(atoms.cell, frame["cell_angstrom"], atol=1e-12)
    else:
        atoms = read(exported, format="xyz")
    assert atoms.get_chemical_symbols() == frame["symbols"]
    np.testing.assert_allclose(atoms.positions, frame["positions_angstrom"], atol=1e-8)
    geometry = dict(
        symbols=atoms.get_chemical_symbols(),
        cell_angstrom=static["cell_angstrom"],
        positions_angstrom=atoms.positions.tolist(),
    )
    protocol.update(task="single_point", geometry=geometry)
    ready = template | {"protocol": protocol}
    plan = _ok(await _engine(client, ready))
    label = _ok(
        await _engine(
            client,
            ready
            | dict(
                operation="run",
                run_id=engine + "-static-label",
                execute=True,
                expected_input_sha256=plan["input_sha256"],
            ),
        )
    )
    _ok(
        await _call(
            client,
            analysis_root,
            "ingest",
            execute=True,
            store_path="label.db",
            segments=[_absolute_segment(label)],
        )
    )
    args = dict(
        store_path=source_store,
        execute=True,
        destination="labels",
        method_ref=protocol["method_ref"],
        energy_kind="potential_ev",
        selection_manifest_path=chosen["manifest_path"],
        selection_manifest_sha256=chosen["manifest_sha256"],
        labels=[
            dict(
                frame_id=row["frame_id"],
                label_step=0,
                label_store_path="label.db",
                source_to_label_atom_index=list(range(len(geometry["symbols"]))),
            )
        ],
        mlp_backfill=dict(split="train", energy_reference=protocol["method_ref"]),
    )
    bound = _ok(await _call(client, analysis_root, "bind", **args))
    binding = bound["mlp_bindings"][row["filename"]]
    frames = labeled_frames_from_extxyz(
        (analysis_root / "labels" / row["filename"]).read_text(),
        binding["source"]["source_sha256"],
        [binding],
    )
    assert frames[0]["trajectory_id"] == run["ingest_segment"]["trajectory_id"]
    assert frames[0]["source"]["evidence_kind"] == "native"


def _cp_motion(task, first, last):
    header = CP_LOG.split(" *** SCF run", 1)[0]
    evaluation = " *** SCF run" + CP_LOG.split(" *** SCF run", 1)[1].split(" ****", 1)[0]
    xyz, forces, log = [], [], [header.replace("ENERGY_FORCE", "MD" if task == "md" else "GEO_OPT")]
    for step in range(first, last + 1):
        time = step / 2
        title = f"2\ni = {step}, time = {time}, E = -1.12\n"
        xyz.append(title + f"H 0 0 0\nH {0.74 + step * 0.01} 0 0\n")
        forces.append(title + "H 0.001 0 0\nH -0.001 0 0\n")
        if task == "optimization":
            log.append(f" OPTIMIZATION STEP: {step}\n")
        log.append(evaluation)
        if task == "md":
            log.append(
                f" MD| Step number {step}\n MD| Time [fs] {time}\n MD| Potential energy [hartree] -1.12\n"
            )
    checkpoint = (
        f"STEP_START_VAL {last}\nTIME_START_VAL [fs] {last / 2}\n&COORD\n"
        f"H 0 0 0\nH {0.74 + last * 0.01} 0 0\n&END COORD\n"
        "&VELOCITY\n0.001 0 0\n-0.001 0 0\n&END VELOCITY\n"
    )
    program = (
        f"Path('aimd-pos-1.xyz').write_text({''.join(xyz)!r})\n"
        f"Path('aimd-frc-1.xyz').write_text({''.join(forces)!r})\n"
        f"Path('aimd-1.restart').write_text({checkpoint!r})\n"
    )
    if task == "optimization":
        log.append(" *** GEOMETRY OPTIMIZATION COMPLETED ***\n")
    return "".join(log) + " PROGRAM ENDED AT 00:00\n", program


def test_cp2k_checkpoint_lineage_and_concurrent_recovery(tmp_path):
    project = tmp_path.resolve()
    binaries = project / "bin"
    binaries.mkdir()
    prepare = _example("local-aimd-prepare")
    prepare["project_root"] = str(project)
    protocol = _cp2k_protocol(project, prepare)
    protocol.update(task="md", steps=1, timestep_fs=0.5, temperature_k=100, timeout_seconds=4)
    first_log, first_outputs = _cp_motion("md", 0, 1)
    second_log, second_outputs = _cp_motion("md", 1, 2)
    binary = _stub(
        binaries,
        "cp2k",
        "CP2K version 2025.1",
        "",
        code=(
            "import time\n"
            "if Path('parent.restart').exists():\n"
            "    assert 'RESTART_COUNTERS .TRUE.' in Path('aimd.in').read_text()\n"
            + "".join(f"    {line}\n" for line in second_outputs.splitlines())
            + f"    print({second_log!r})\n"
            "else:\n"
            + "".join(f"    {line}\n" for line in first_outputs.splitlines())
            + f"    print({first_log!r}, flush=True)\n"
            "    time.sleep(0.25)\n"
        ),
    )
    settings = router_stdio_parameters(project, PATH=str(binaries))

    async def run():
        async with (
            stdio_client(settings) as left,
            ClientSession(*left) as first,
            stdio_client(settings) as right,
            ClientSession(*right) as second,
        ):
            await first.initialize()
            await second.initialize()
            await first.call_tool(
                "chem_compute_list_tools", dict(server="md-engine", tool=TOOL, detail="full")
            )
            plan = _ok(await _engine(first, prepare))
            start = prepare | dict(
                operation="run",
                run_id="parent",
                execute=True,
                expected_input_sha256=plan["input_sha256"],
            )
            pair = await asyncio.gather(_engine(first, start), _engine(second, start))
            assert sorted(item["result"]["reused"] for item in pair) == [False, True]
            parent = next(item["result"] for item in pair if not item["result"]["reused"])
            assert parent["state"] == "finished"
            assert parent["checkpoint"]["native_step"] == 1
            assert parent["checkpoint"]["time_fs"] == 0.5
            ref = dict(run_id="parent", receipt_sha256=parent["receipt_sha256"])
            continuation = prepare | {"continuation": ref}
            plan = _ok(await _engine(first, continuation))
            assert plan["continuation"]["native_step"] == 1
            resume = continuation | dict(
                operation="run",
                run_id="child",
                execute=True,
                expected_input_sha256=plan["input_sha256"],
            )
            changed = deepcopy(continuation)
            changed["protocol"]["timestep_fs"] = 1
            assert (
                "same physical protocol" in (await _engine(first, changed))["result"]["diagnostic"]
            )
            child = _ok(await _engine(first, resume))
            assert child["parsed_trajectory"]["first_native_step"] == 1
            assert child["parsed_trajectory"]["last_native_step"] == 2
            assert child["checkpoint"]["native_step"] == 2
            assert (
                child["ingest_segment"]["trajectory_id"]
                == parent["ingest_segment"]["trajectory_id"]
            )
            assert child["ingest_segment"]["trajectory_id"].endswith("/parent")
            original = binary.read_bytes()
            binary.write_bytes(original + b"\n# Executable replaced\n")
            different_engine = (await _engine(first, resume | {"run_id": "different"}))["result"]
            assert different_engine["failure"] == "checkpoint_executable_changed"
            binary.write_bytes(original)
            checkpoint = Path(parent["attempt_path"]) / parent["checkpoint"]["filename"]
            checkpoint.write_text(checkpoint.read_text().replace("0.75", "0.79"))
            denied = (await _engine(first, continuation))["result"]
            assert "pinned checkpoint" in denied["diagnostic"]

    asyncio.run(run())


def test_cp2k_thermostat_requires_native_restart_state(tmp_path):
    project = tmp_path.resolve()
    binaries = project / "bin"
    binaries.mkdir()
    prepare = _example("local-aimd-prepare")
    prepare["project_root"] = str(project)
    protocol = _cp2k_protocol(project, prepare)
    protocol.update(
        task="md",
        ensemble="NVT",
        thermostat="csvr",
        thermostat_tau_fs=25,
        steps=1,
        timestep_fs=0.5,
        temperature_k=100,
        timeout_seconds=4,
    )
    log, outputs = _cp_motion("md", 0, 1)
    log = " THERMOSTAT| Type of thermostat                               Nose-Hoover-Chains\n" + log
    code = "".join(f"{line}\n" for line in outputs.splitlines())
    _stub(binaries, "cp2k", "CP2K version 2025.1", "", code=code + f"print({log!r})\n")

    async def run():
        settings = router_stdio_parameters(project, PATH=str(binaries))
        async with stdio_client(settings) as stream, ClientSession(*stream) as client:
            await client.initialize()
            plan = _ok(await _engine(client, prepare))
            assert "ENSEMBLE NVT" in plan["input_text"]
            assert "&CSVR" in plan["input_text"]
            response = await _engine(
                client,
                prepare | dict(
                    operation="run", run_id="nvt", execute=True,
                    expected_input_sha256=plan["input_sha256"],
                ),
            )
            assert response["status"] == "partial"
            result = response["result"]
            assert "requested csvr" in result["diagnostic"]
            continuation = prepare | {
                "continuation": dict(run_id="nvt", receipt_sha256=result["receipt_sha256"])
            }
            blocked = (await _engine(client, continuation))["result"]
            assert "pinned checkpoint" in blocked["diagnostic"]

    asyncio.run(run())


def test_qe_native_berendsen_short_track_marks_restart_state_unavailable(tmp_path):
    pw = os.environ.get("CHEM_COMPUTE_TEST_PW_X")
    pseudo = os.environ.get("CHEM_COMPUTE_TEST_H_UPF")
    if not pw or not pseudo:
        pytest.skip("set the native pw.x and public H UPF paths for an isolated integration check")
    project = tmp_path.resolve()
    template = _example("local-qe-nvt-prepare")
    template["project_root"] = str(project)
    protocol = template["protocol"]
    data = Path(pseudo).read_bytes()
    target = project / "H.upf"
    target.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    protocol.update(
        expected_version=os.environ.get("CHEM_COMPUTE_TEST_QE_VERSION", "7.6"),
        method_ref="qe-berendsen-h2-" + digest,
        task="md",
        ensemble="NVT",
        thermostat="berendsen",
        steps=2,
        timestep_fs=0.5,
        temperature_k=100,
        geometry=dict(
            symbols=["H", "H"],
            positions_angstrom=[[2.5, 3, 3], [3.45, 3, 3]],
            cell_angstrom=[[6, 0, 0], [0, 6, 0], [0, 0, 6]],
        ),
        method=dict(
            engine="qe",
            cutoff_ry=35,
            density_cutoff_ry=280,
            kinds={"H": dict(mass_amu=1.008, potential=dict(path="H.upf", sha256=digest))},
        ),
    )

    async def run():
        settings = router_stdio_parameters(
            project, PATH=str(Path(pw).parent) + os.pathsep + os.defpath
        )
        async with stdio_client(settings) as stream, ClientSession(*stream) as client:
            await client.initialize()
            plan = _ok(await _engine(client, template))
            assert "ion_temperature  = 'berendsen'" in plan["input_text"]
            result = _ok(await _engine(
                client,
                template | dict(
                    operation="run", run_id="qe-nvt", execute=True,
                    expected_input_sha256=plan["input_sha256"],
                ),
            ))
            assert result["state"] == "finished", _native_diagnostic(result)
            assert result["checkpoint"]["thermostat_state"] == "unavailable"
            continuation = template | {
                "continuation": dict(run_id="qe-nvt", receipt_sha256=result["receipt_sha256"])
            }
            blocked = (await _engine(client, continuation))["result"]
            assert "thermostat state is unavailable" in blocked["diagnostic"]

    asyncio.run(run())


def test_local_aimd_timeout_retains_receipt_and_requires_explicit_retry(tmp_path):
    project = tmp_path.resolve()
    binaries = project / "bin"
    binaries.mkdir()
    prepare = _example("local-aimd-prepare")
    prepare["project_root"] = str(project)
    _cp2k_protocol(project, prepare)["timeout_seconds"] = 1
    _stub(binaries, "cp2k", "CP2K version 2025.1", CP_LOG, code="import time\ntime.sleep(20)")

    async def run():
        settings = router_stdio_parameters(project, PATH=str(binaries))
        async with stdio_client(settings) as stream, ClientSession(*stream) as client:
            await client.initialize()
            await client.call_tool(
                "chem_compute_list_tools", dict(server="md-engine", tool=TOOL, detail="full")
            )
            ready = _ok(await _engine(client, prepare))
            start = prepare | dict(
                operation="run",
                run_id="timeout",
                execute=True,
                expected_input_sha256=ready["input_sha256"],
            )
            failed = (await _engine(client, start))["result"]
            assert failed["state"] == "failed" and failed["failure"] == "timeout"
            assert (await _engine(client, start))["result"]["reused"]
            _stub(
                binaries,
                "cp2k",
                "CP2K version 2025.1",
                CP_LOG,
                code="with open('overflow', 'wb') as stream: stream.write(b'x' * (17 << 20))",
            )
            bounded = (await _engine(client, start | {"run_id": "file-limit"}))["result"]
            assert bounded["state"] == "failed"
            assert (Path(bounded["attempt_path"]) / "overflow").stat().st_size <= 16 << 20
            _stub(binaries, "cp2k", "CP2K version 2025.1", CP_LOG)
            retry = start | dict(attempt=2, previous_receipt_sha256=failed["receipt_sha256"])
            assert _ok(await _engine(client, retry))["state"] == "finished"

    asyncio.run(run())
