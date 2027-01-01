"""Reopen native ORCA tasks by task ID without confusing sidecars with outputs."""

from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    start_mcp_server,
)
from packages.chem_compute_ops.tests.test_project_application import collect_fixture_outputs

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


def test_orca_scientific_log_with_native_attachments(application, monkeypatch, mcp_modules):
    import chem_mcp_server as server
    import mcp_project_adapters as adapters

    app, runtime, root, evidence = application
    sources = []
    digests = {}
    monkeypatch.setattr(adapters, "run_remote_process", lambda **kw: runtime.executor(**kw))
    monkeypatch.setattr(adapters, "run_process", lambda **kw: runtime.transfer(**kw))
    for job in ("finished", "limit", "stopped"):
        subdir = root / "inputs" / job
        subdir.mkdir()
        inp = "! HF STO-3G Opt\n%maxcore 256\n* xyz 0 1\nH 0 0 0\nH 0 0 0.8\n*\n"
        (subdir / "h2.inp").write_text(inp)
        prepared = app.call(
            "prepare",
            dict(task_id=job, engine="orca", input_path=f"inputs/{job}/h2.inp", execute=True),
        )
        assert prepared["status"] == "prepared", prepared.get("blockers")
        body = (
            "INPUT FILE\n=========\nNAME = h2.inp\n"
            + "".join(
                f"| {i:2d}> {line}\n"
                for i, line in enumerate([*inp.splitlines(), "****END OF INPUT****"], 1)
            )
            + "===================\n Total Charge Charge .... 0\n Multiplicity Mult .... 1\n"
        )

        def frame(r):
            return (
                f"CARTESIAN COORDINATES (ANGSTROEM)\n------------------\n H 0 0 0\n H 0 0 {r}\n\n"
            )

        def calc(E):
            return f" *** SCF CONVERGED AFTER 5 CYCLES ***\nTotal Energy       : {E} Eh\nLast Energy change : 0.0 Tolerance : 0.001\n\nFINAL SINGLE POINT ENERGY {E}\n"

        body += frame(0.8) + calc(-1.07)
        end = "****ORCA TERMINATED NORMALLY****\n"
        body += {
            "finished": "THE OPTIMIZATION HAS CONVERGED\nFINAL ENERGY EVALUATION AT THE STATIONARY POINT\n"
            + frame(0.74)
            + calc(-1.08)
            + "OPTIMIZATION RUN DONE\n"
            + end,
            "limit": frame(0.76)
            + calc(-1.079)
            + "*** MAXIMUM NUMBER OF OPTIMIZATION CYCLES REACHED ***\n"
            + end,
            "stopped": frame(1.5)
            + "SCF DID NOT CONVERGE\nORCA finished by error termination in SCF\n",
        }[job]
        collect_fixture_outputs(
            app,
            runtime,
            {
                "h2.out": body.encode(),
                "h2.xyz": b"2\nother\nH 0 0 0\nH 0 0 2.0\n",
                "h2.gbw": b"synthetic",
                "stderr": b"\n",
            },
            job,
            collect=False,
        )
        receipt = server.chem_compute_project_collect(
            dict(
                project_root=str(root), task_id=job, parse=True, execute=True, receipt_detail="full"
            )
        )

        assert receipt["status"] == "analyzed", receipt.get("blockers")
        assert set(receipt["output_identity"]) == {"h2.out", "h2.xyz", "h2.gbw", "stderr"}
        digests[job] = receipt["output_identity"]["h2.out"]["sha256"]
        sources.append(
            dict(
                task_id=job,
                analysis_id=receipt["analysis_id"],
                level="FINAL",
                include_evidence=True,
            )
        )

    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(root),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)

        def review(index):
            wrapper = call_mcp_tool(
                process,
                "chem_compute_call_tool",
                dict(
                    server="visualization",
                    tool="visualization_molecular_analysis",
                    arguments=dict(
                        project_root=str(root),
                        operation="output_summaries",
                        parameters=dict(sources=sources, workers=1),
                    ),
                ),
                index,
            )
            assert wrapper["call_status"] == "ok"
            return wrapper["result"]["result"]

        report = review(2)
        assert report["source_counts"] == {"available": 1, "blocked": 2}
        good, limit, stopped = report["rows"]
        assert len({row["path"] for row in report["rows"]}) == 3
        for row in report["rows"]:
            assert row["sha256"] == digests[row["task_id"]]
            assert row["path"].endswith("/h2.out")
        assert good["energy_hartree"] == -1.08 and good["progress"]["optimization_converged"]
        assert good["evidence"]["geometry"]["coordinates_angstrom"][-1][-1] == 0.74
        assert limit["reason"] == "orca_optimization_not_converged"
        assert limit["failure_evidence"]["termination"] == "normal"
        assert stopped["failure_evidence"]["reported_module"] == "SCF"
        for row in (limit, stopped):
            assert "energy_hartree" not in row and not row["scientifically_qualified"]
        preview = call_mcp_tool(
            process,
            "chem_compute_project_recover",
            dict(
                project_root=str(root),
                task_id="stopped",
                new_task_id="restart",
                recovery_mode="final_geometry",
                execute=False,
            ),
            3,
        )
        assert preview["status"] == "planned", preview.get("blockers")
        trial = preview["recovery_report"]
        assert trial["source_sha256"] == digests["stopped"]
        assert trial["frame_index"] == 0 and trial["energy_hartree"] == -1.07
        assert not trial["optimization_converged"]
        assert trial["excluded_last_frame"] == dict(frame_index=1, reason="scf_not_converged")
        assert app.task("restart") is None

        sources[0]["path"] = limit["path"]
        assert review(4)["rows"][0]["reason"] == "task_output_identity_mismatch"
        sources[0]["path"] = good["path"]
        file = root / good["path"]
        file.write_bytes(file.read_bytes().replace(b"-1.08", b"-1.09"))
        assert review(5)["rows"][0]["reason"] == "task_output_identity_mismatch"
