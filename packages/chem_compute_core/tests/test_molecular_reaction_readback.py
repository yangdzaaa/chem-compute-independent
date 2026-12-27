"""Read back source thermochemistry, including the typed charge, spin and IRC inventory."""

import math
from copy import deepcopy
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from packages.chem_compute_ops.tests.test_molecular_reactions import batch
from scipy.constants import Boltzmann, Planck, R


@pytest.fixture(params=["orca", "gaussian"])
def analysis(tmp_path, request):
    project = tmp_path / "project"
    project.mkdir()
    p = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(project), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
    })
    try:
        initialize_mcp(p)
        ids = count(1)
        analyze = "visualization_molecular_analysis"
        predict = "chem_compute_campaign_plan_followups"

        def call(name, args):
            return call_mcp_tool(p, name, args, next(ids))

        assert call("chem_compute_list_servers", {"compact": True})["status"] == "ok"
        for name, server in ((analyze, "visualization"), (predict, "compute")):
            tool = call("chem_compute_list_tools", {
                "server": server, "tool": name, "detail": "full",
            })["tools"][0]
            assert tool["inputSchema"]["properties"]

        def produce(args):
            envelope = call("chem_compute_call_tool", {
                "server": "visualization", "tool": analyze,
                "arguments": dict(args, project_root=str(project)),
            })
            assert envelope["call_status"] == "ok", envelope.get("error")
            return envelope["result"]["result"]

        def solve(report):
            return call(predict, {"task": {
                "task_family": "microkinetics", "task_id": "isomerization", "gate_status": "PASS",
                "handoff": {"molecular": report, "initial": {"reactant": 1, "product": 0}, "time_s": 0.1},
            }})

        yield batch(project, request.param), produce, solve
    finally:
        p.terminate()
        p.wait(timeout=10)


def test_ensemble_to_directional_eyring_rate_and_reversible_master_equation(analysis):
    args, produce, solve = analysis
    report = produce(args)
    assert report["status"] == "complete", report.get("reactions")
    result = solve(report)
    assert result["status"] == "ok", result["caveats"]
    prediction = result["required_followups"][0]
    reaction = report["reactions"][0]
    temp = report["conditions"]["temperature_k"]
    row = prediction["rates"][0]
    coefficients = []
    for side in ("forward", "reverse"):
        barrier = reaction[side + "_barrier_kj_mol"]
        k = Boltzmann * temp / Planck * math.exp(-1000 * barrier / (R * temp))
        assert row[side + "_s_inv"] == pytest.approx(k, rel=1e-9)
        coefficients.append(k)
    total = sum(coefficients)
    expected = -math.expm1(-total * 0.1) * coefficients[0] / total
    assert prediction["fractions"]["product"] == pytest.approx(expected, abs=1e-10)
    assert math.fsum(prediction["fractions"].values()) == pytest.approx(1, abs=1e-12)
    for change in ({"charge": False}, {"atomnos": [6, 8, True]}, {"multiplicity": 2.0}):
        edited = deepcopy(args)
        edited["parameters"]["species"]["product"].update(change)
        invalid = produce(edited)
        assert invalid["status"] == "blocked", change
        assert solve(invalid)["status"] == "BLOCK"
    assert produce(args)["analysis_id"] == report["analysis_id"]


def test_molecular_consumer_rejects_inconsistent_or_ambiguous_conformer_evidence(analysis):
    args, produce, solve = analysis
    report = produce(args)
    for change in (
        {"state": [False, 2]}, {"state": [0, 0]}, {"state": [0, True]},
        {"observed_pressure_atm": True}, {"sha256": "not-a-digest"},
        {"bsse_hartree": False}, {"state": [0, 4]},
    ):
        edited = deepcopy(report)
        edited["conformers"][1].update(change)
        assert solve(edited)["status"] == "BLOCK", change
    duplicate = deepcopy(report)
    duplicate["conformers"].append(dict(duplicate["conformers"][0], species="other"))
    assert solve(duplicate)["status"] == "BLOCK"
    bad_count = deepcopy(report)
    bad_count["ensembles"]["product"]["used"] = True
    assert solve(bad_count)["status"] == "BLOCK"
    bad_step = deepcopy(report)
    bad_step["reactions"][0]["products"]["product"] = 1.0
    assert solve(bad_step)["status"] == "BLOCK"
    assert solve(report)["status"] == "ok"


def test_separate_optimization_and_frequency_restore_after_wrong_geometry(analysis, tmp_path):
    args, produce, solve = analysis
    project = tmp_path / "project"
    source = (project / "second.out").read_text()
    if args["engine"] == "orca":
        optimized = source.split("VIBRATIONAL FREQUENCIES")[0].replace("SVP", "SVP Opt")
        optimized += "FINAL SINGLE POINT ENERGY -112.5\n****ORCA TERMINATED NORMALLY****\n"
        frequencies = source.replace("THE OPTIMIZATION HAS CONVERGED\n", "")
    else:
        optimized = source.split(" Frequencies --")[0].replace("SVP", "SVP Opt")
        optimized += "SCF Done: E(UHF) = -112.5\nNormal termination of Gaussian\n"
        frequencies = source.replace("Optimization completed.\nStationary point found.\n", "")
    opt = project / "optimization.out"
    opt.write_text(optimized)
    (project / "freq.out").write_text(frequencies.replace("SVP", "SVP Freq"))
    ref = {"path": opt.name, "max_rmsd_angstrom": 0.001, "segment_index": 0}
    args["parameters"]["species"]["reactant"]["conformers"][1].update(
        path="freq.out", optimization=ref
    )
    report = produce(args)
    assert report["status"] == "complete", report["conformers"][1].get("reason")
    assert report["conformers"][1]["optimization"]["max_rmsd_angstrom"] < 1e-10
    assert solve(report)["status"] == "ok"
    for change, reason in (
        ({"atom_map": [0, 0, 2]}, "optimization_atom_map_not_bijective"),
        ({"max_rmsd_angstrom": 0}, "positive_optimization_frequency_rmsd_limit_required"),
    ):
        edited = deepcopy(args)
        edited["parameters"]["species"]["reactant"]["conformers"][1]["optimization"].update(change)
        partial = produce(edited)
        assert partial["conformers"][1]["reason"] == reason
        assert solve(partial)["status"] == "BLOCK"
    opt.write_text(optimized.replace("1.07", "1.20"))
    wrong = produce(args)
    assert wrong["conformers"][1]["reason"] == "optimization_frequency_geometry_mismatch"
    assert solve(wrong)["status"] == "BLOCK"
    opt.write_text(optimized)
    restored = produce(args)
    assert restored["analysis_id"] == report["analysis_id"]
    assert solve(restored)["status"] == "ok"
