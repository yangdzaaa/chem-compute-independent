"""Preflight and live-log readback without claiming engine execution."""

import asyncio
import hashlib

from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import TOOL, _call, _ok, _router
from packages.chem_compute_md.tests.test_aimd_pwscf_mcp import _INPUT, _discover, _example


def test_qe_inspection_bounded_tail_and_staged_pseudo_recovery(tmp_path):
    project = tmp_path.resolve()
    pseudo = project / "pseudos"
    pseudo.mkdir()
    (pseudo / "O.upf").write_text("constructed O pseudopotential stand-in\n")
    (pseudo / "H.upf").write_text("constructed H pseudopotential stand-in\n")
    (project / "md.pwi").write_text(
        _INPUT.replace(
            "calculation = 'MODE'", "calculation = 'md', prefix = 'restart-md', restart_mode = 'restart'"
        )
    )
    output = project / "md.pwo"
    start = (
        "     Program PWSCF v.7.4.1\n"
        "     PseudoPot. # 1 for O read from file:\n"
        "     /recorded/pseudos/O.upf\n"
        "     PseudoPot. # 2 for H read from file: /recorded/pseudos/H.upf\n"
    )
    prefix = start + "     iterative diagonalization\n" * 180000
    output.write_text(prefix + "     Entering Dynamics: iteration = 17\n     JOB DONE.")
    payload = skill_example("chem-md-real-compute-runbook", TOOL, case="inspect-qe-run")
    payload["project_root"] = str(project)
    request = payload["request"]

    async def run():
        async with _router(project) as client:
            schemas = await _discover(client)
            properties = schemas[TOOL]["$defs"]["EngineRunInspection"]["properties"]
            assert properties["engine"]["enum"] == ["cp2k", "qe"]
            assert properties["log_mode"]["default"] == "excerpt"
            assert properties["log_mode"]["enum"] == ["excerpt", "full"]
            artifacts = request.pop("artifacts")
            missing = (await _example(client, payload))["result"]
            assert missing["blockers"] == [
                "declared_input_artifacts_missing",
                "engine_log_middle_not_inspected",
            ]
            assert missing["missing_artifact_references"] == ["H.upf", "O.upf"]
            request["artifacts"] = artifacts
            excerpt = (await _example(client, payload))["result"]
            assert excerpt["status"] == "blocked"
            assert "engine_log_middle_not_inspected" in excerpt["blockers"]
            assert excerpt["log"]["bytes_read"] == 512 * 1024
            assert excerpt["log"]["file_bytes"] > excerpt["log"]["bytes_read"]
            assert excerpt["log"]["state"] == "termination_unknown"
            assert excerpt["log"]["last_reported_tail_step"] == 17
            assert excerpt["log"]["version"] == "7.4.1"
            assert excerpt["input"]["restart_mode"] == "restart"
            assert excerpt["input"]["prefix"] == "restart-md"
            digest = hashlib.sha256((pseudo / "H.upf").read_bytes()).hexdigest()
            assert excerpt["mapped_artifacts"]["H.upf"]["sha256"] == digest
            assert not excerpt["files_written"]
            assert excerpt["log"]["exit_code"] is None

            request["log_mode"] = "full"
            split = len(prefix) // 2
            split = prefix.index("\n", split) + 1
            fatal = prefix[:split] + "Error in routine electrons:\n" + prefix[split:]
            output.write_text(fatal + "     JOB DONE.\n")
            rejected = (await _example(client, payload))["result"]
            assert rejected["blockers"] == ["engine_log_error_seen"]
            assert rejected["log"]["state"] == "error_seen"
            assert rejected["log"]["whole_file_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
            duplicate = "     PseudoPot. # 1 for O read from file: /wrong/O-v2.upf\n"
            output.write_text(prefix[:split] + duplicate + prefix[split:] + "     JOB DONE.\n")
            rejected = (await _example(client, payload))["result"]
            assert rejected["blockers"] == ["qe_input_output_pseudopotential_name_conflict"]
            assert rejected["log"]["conflicting_pseudopotential_labels"] == ["O"]
            output.write_text(prefix + "     Entering Dynamics: iteration = 17\n     JOB DONE.\n")
            checked = _ok(await _example(client, payload))
            assert checked["log"]["last_reported_tail_step"] == 17
            assert checked["log"]["bytes_read"] == checked["log"]["file_bytes"]
            assert checked["log"]["state"] == "termination_seen"

            request.pop("log_mode")
            output.write_text(start + "     JOB DONE.\n")
            checked = _ok(await _example(client, payload))
            assert checked["log"]["state"] == "termination_seen"
            assert checked["status"] == "ok"

            output.write_text(prefix.replace("/O.upf", "/O-wrong.upf") + "\n     JOB DONE.\n")
            rejected = (await _example(client, payload))["result"]
            assert rejected["blockers"] == [
                "engine_log_middle_not_inspected",
                "qe_input_output_pseudopotential_name_conflict",
            ]
            output.write_text(start + "     JOB DONE.\n")
            assert _ok(await _example(client, payload))["log"]["state"] == "termination_seen"

    asyncio.run(run())


def test_cp2k_restart_dependency_and_version_are_explicit(tmp_path):
    project = tmp_path.resolve()
    (project / "run.inp").write_text(
        "&GLOBAL\nRUN_TYPE MD\n&END GLOBAL\n"
        "&EXT_RESTART\nRESTART_FILE_NAME md-1.restart\n&END EXT_RESTART\n"
        "&FORCE_EVAL\n&DFT\nPOTENTIAL_FILE_NAME GTH_POTENTIALS\n&END DFT\n&END FORCE_EVAL\n"
    )
    (project / "restart").write_text("constructed restart bytes\n")
    (project / "potential").write_text("constructed potential bytes\n")
    stdout = project / "run.out"
    head = " CP2K| version string: CP2K version 2025.1\n GLOBAL| Run type MD\n"
    stdout.write_text(head + " MD| Step number 12\n [ABORT]\n PROGRAM ENDED AT 00:00\n")
    args = dict(
        engine="cp2k", input_path="run.inp", output_path="run.out", expected_version="2025.1",
        artifacts={"md-1.restart": "restart", "GTH_POTENTIALS": "potential"},
    )

    async def run():
        async with _router(project) as client:
            await _discover(client)
            denied = await _call(client, project, "inspect_engine_run", **args)
            assert denied["result"]["blockers"] == ["engine_log_error_seen"]
            stdout.write_text(head + " MD| Step number 12\n PROGRAM ENDED AT 00:00\n")
            mismatched = await _call(client, project, "inspect_engine_run", **(args | {"expected_version": "2024.2"}))
            assert mismatched["result"]["blockers"] == ["engine_version_unverified_or_conflicting"]
            result = _ok(await _call(client, project, "inspect_engine_run", **args))
            assert result["log"]["last_reported_tail_step"] == 12
            assert result["log"]["state"] == "termination_seen"
            assert result["input"]["declared_dependencies"]["md-1.restart"] == "restart_file_name"
            stdout.write_text("GLOBAL| Run type MD\n PROGRAM ENDED AT 00:00\n")
            unversioned = await _call(client, project, "inspect_engine_run", **args)
            assert unversioned["result"]["blockers"] == [
                "engine_version_unverified_or_conflicting"
            ]

    asyncio.run(run())
