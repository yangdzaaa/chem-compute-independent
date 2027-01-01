"""Reopen the Gaussian scientific log in a native multi-artifact collection."""

import hashlib

import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    start_mcp_server,
)
from packages.chem_compute_ops.tests.test_project_application import (
    collect_fixture_outputs,
    prepare_gaussian,
)

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


def test_gaussian_sp_from_pending_to_collected_history(application, monkeypatch, mcp_modules):
    import chem_mcp_server as server
    import mcp_project_adapters as adapters

    app, runtime, root, evidence = application
    assert prepare_gaussian(app)["status"] == "prepared"
    log = b""" #p hf/sto-3g sp

 water

 Charge =  0 Multiplicity = 1
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          8           0        0.000000    0.000000    0.000000
      2          1           0        0.000000    0.000000    0.950000
      3          1           0        0.900000    0.000000   -0.300000
 ---------------------------------------------------------------------
 SCF Done:  E(RHF) =  -74.9600123456     A.U. after   10 cycles
 Normal termination of Gaussian 16
"""
    # Slurm output can even contain a different SCF line. It isn't the parsed log.
    outputs = {
        "water.log": log,
        "water.123.out": b"SCF Done:  E(RHF) =  -73.0\n",
        "water.123.err": b"\n",
    }
    collect_fixture_outputs(app, runtime, outputs, "water", collect=False)
    pending = True

    def executor(**kw):
        result = runtime.executor(**kw)
        if pending:
            result["stdout"] = result["stdout"].replace("COMPLETED", "PENDING")
        return result

    monkeypatch.setattr(adapters, "run_remote_process", executor)
    monkeypatch.setattr(adapters, "run_process", runtime.transfer)
    args = dict(project_root=str(root), task_id="water", execute=True, receipt_detail="full")
    assert server.chem_compute_project_status(args)["status"] == "pending"
    assert not app.task("water").get("analysis_id")
    pending = False
    receipt = server.chem_compute_project_collect({**args, "parse": True})
    assert receipt["status"] == "analyzed"
    assert set(receipt["output_identity"]) == set(outputs)
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(root),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        listing = call_mcp_tool(
            process,
            "chem_compute_project_tasks",
            dict(project_root=str(root), view="results", task_ids=["water"]),
            2,
        )
        (card,) = listing["tasks"]
        assert card["analysis_id"] == receipt["analysis_id"]
        assert card["metrics"]["normal_termination"]
        assert card["metrics"]["last_scf_energy_hartree"] == -74.9600123456

        def invoke(index, **params):
            request = dict(
                server="visualization",
                tool="visualization_molecular_analysis",
                arguments=dict(project_root=str(root), **params),
            )
            wrapper = call_mcp_tool(process, "chem_compute_call_tool", request, index)
            assert wrapper["call_status"] == "ok", wrapper
            return wrapper["result"].get("result", wrapper["result"])

        def summary(index, **changes):
            spec = dict(
                task_id=card["task_id"],
                analysis_id=card["analysis_id"],
                level="SCF",
                include_evidence=True,
            )
            report = invoke(
                index, operation="output_summaries", parameters=dict(sources=[{**spec, **changes}])
            )
            return report["rows"][0]

        doc = invoke(3, operation="from_task", task_id="water")
        row = summary(4)
        assert row["status"] == "available", row
        assert row["energy_hartree"] == card["metrics"]["last_scf_energy_hartree"]
        assert row["energy_selection"] == dict(
            kind="scf_reference", label="SCF Done", unit="hartree"
        )
        assert doc["units"]["scfenergies"] == "eV"
        assert doc["data"]["scfenergies"] == pytest.approx([row["energy_hartree"] * 27.211386])
        assert row["sha256"] == doc["source"]["sha256"] == hashlib.sha256(log).hexdigest()
        assert row["task_analysis_id"] == doc["source"]["task_analysis_id"] == card["analysis_id"]
        assert row["progress"]["termination"] == "normal"
        assert not row["scientifically_qualified"] and not row["optimization_converged"]
        geometry = row["evidence"]["geometry"]
        assert geometry["atomnos"] == [8, 1, 1] and geometry["state"] == [0, 1]
        assert geometry["coordinates_angstrom"] == doc["data"]["atomcoords"][0]
        assert geometry["coordinates_angstrom"][2] == [0.9, 0.0, -0.3]
        assert doc["units"]["atomcoords"] == "angstrom"
        file = root / row["path"]
        assert file.name == "water.log"
        assert (
            summary(5, analysis_id="analysis.stale")["reason"] == "task_analysis_identity_mismatch"
        )
        assert summary(6, path="water.123.out")["reason"] == "task_output_identity_mismatch"
        reopen = dict(operation="from_task", task_id="water")
        assert invoke(7, **reopen, source_path=row["path"]) == doc
        wrong = invoke(8, **reopen, source_path="inputs/water.gjf")
        assert wrong.get("blockers") == ["task_output_identity_mismatch"]
        file.rename(root / file.name)
        assert summary(9)["status"] == "blocked"
        assert invoke(10, **reopen) == doc  # Stored arrays remain usable without the log.
        file.write_bytes(log.replace(b"74.96", b"72.96"))
        assert summary(11)["reason"] == "task_output_identity_mismatch"
        stale = invoke(12, **reopen, source_path=row["path"])
        assert stale.get("blockers") == ["task_output_identity_mismatch"]

    # Cross-check both the parser's cache identity and the public task
    # identity. A path from a different bundle cannot stand in for this log.
    from types import SimpleNamespace

    from chem_compute_ops.molecular_summaries import registered_log

    record = app.task("water")
    analysis = record["operation_results"]["analyze"]
    original = analysis["analysis_result"]["source"]
    task = dict(engine="gaussian", task_analysis_id=card["analysis_id"])
    service = SimpleNamespace(files=SimpleNamespace(root=root))
    analysis["analysis_result"]["source"] = str(root / file.name)
    with pytest.raises(ValueError, match="task_output_identity_mismatch"):
        registered_log(service, {}, task, record, analysis)
    analysis["analysis_result"]["source"] = original
    analysis["analysis_id"] = card["analysis_id"]
    with pytest.raises(ValueError, match="task_analysis_identity_mismatch"):
        registered_log(service, {}, task, record, analysis)
