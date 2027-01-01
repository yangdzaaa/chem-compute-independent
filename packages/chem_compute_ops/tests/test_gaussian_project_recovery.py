"""Exercise captured Gaussian output through project recovery; never submit."""

from pathlib import Path

import pytest

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


def _interruption(outcome: str) -> bytes:
    example = (
        Path(__file__).resolve().parents[2]
        / "chem_compute_core/tests/fixtures/reference_state_calibration/h2_thermo_41472.log"
    )
    opt = example.read_text().replace(" Freq=ReadIsotopes", "")
    if outcome == "gradient":
        prefix, marker, _ = opt.partition("Quartic linear search produced a step of -0.00075")
        assert marker
        return (prefix + "Job stopped by time limit\n").encode()
    if outcome == "limit":
        prefix = opt.split("Input orientation:")[0] + "Input orientation:".join(
            ["", *opt.split("Input orientation:")[1:3]]
        )
        return (
            prefix + "\n Optimization stopped.\n Number of steps exceeded.\n"
            " Error termination via Lnk1e in /g16/l9999.exe\n"
        ).encode()
    energy = "SCF Done:  E(RHF) =  " + (
        "-1.11675930751" if outcome == "first" else "-1.11750588511"
    )
    prefix, found, _ = opt.partition(energy)
    assert found
    if outcome == "route":
        prefix = prefix.replace("SCF=Tight", "SCF=Loose")
    if outcome == "early":
        return prefix.encode()
    return (
        prefix
        + "Convergence failure -- run terminated.\n Error termination via Lnk1e in /g16/l502.exe\n"
    ).encode()


@pytest.mark.parametrize("outcome", ["scf", "early", "gradient", "limit", "first", "route"])
def test_interrupted_gaussian_trial_requires_completed_optimizer_step(application, outcome):
    from packages.chem_compute_ops.tests.test_project_application import (
        collect_fixture_outputs,
        prepare_gaussian,
    )

    app, runtime, root, _ = application
    source = root / "inputs/water.gjf"
    inp = (
        "%nprocshared=1\n%mem=1GB\n#p HF/STO-3G Opt SCF=Tight NoSymm\n\nH2 original title\n\n"
        "0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n"
    )
    source.write_text(inp)
    prepared = prepare_gaussian(app, task_id="parent")
    assert prepared["status"] == "prepared", prepared
    raw = _interruption(outcome)
    receipt = collect_fixture_outputs(app, runtime, {"water.log": raw}, "parent")
    args = dict(task_id="parent", new_task_id="child", recovery_mode="final_geometry")
    preview = app.call("recover", dict(args, execute=False))
    assert app.task("child") is None
    if outcome in ("first", "route"):
        expected = (
            "no_complete_optimization_step" if outcome == "first" else "optimization_route_mismatch"
        )
        assert preview["blockers"] == ["gaussian_recovery_" + expected], preview
        return
    assert preview["status"] == "planned" and not preview["submission_performed"], preview
    report = preview["recovery_report"]
    assert report["step_number"] == 2 and not report["optimization_converged"]
    assert report["scf_energy_hartree"] == pytest.approx(-1.11741240166)
    lines = raw.decode().splitlines()
    assert "SCF Done" in lines[report["energy_line"] - 1]
    assert "Input orientation:" in lines[report["geometry_line"] - 1]
    assert report["optimizer_table"]["status"] == "some_reported_no"
    assert report["source_sha256"] == receipt["output_identity"]["water.log"]["sha256"]
    if outcome == "limit":
        assert report["excluded_last_frame"] is None
    else:
        excluded = report["excluded_last_frame"]
        assert excluded["geometry_line"] > report["step_line"]
        assert excluded["reason"] == (
            "scf_not_converged" if outcome == "scf" else "optimizer_step_not_completed"
        )
    if outcome == "gradient":
        excluded = report["excluded_last_frame"]
        assert excluded["cclib_readback_matched"]
        assert excluded["scf_energy_hartree"] == pytest.approx(-1.11750588511)
        assert excluded["scf_energy_hartree"] < report["scf_energy_hartree"]
        assert "SCF Done" in lines[excluded["energy_line"] - 1]
    if outcome not in ("scf", "gradient"):
        return
    assert app.call("recover", dict(args, frame_index=2))["status"] == "blocked"
    child = app.call("recover", dict(args, execute=True))
    assert child["status"] == "prepared" and not child["submission_performed"], child
    written = (Path(child["preparation_plan"]["local_bundle_dir"]) / "water.gjf").read_text()
    assert written.splitlines()[:7] == inp.splitlines()[:7]
    assert "0.018619" in written and "0.721381" in written and "0.726118" not in written
    assert source.read_text() == inp
    assert child["lineage"]["recovery_report"] == {**report, "readback_verified": True}
    assert app.call("recover", dict(args, execute=True))["recovery_reused"]


@pytest.mark.parametrize("field", ["geometry_xyz", "optimizer_xyz"])
def test_interrupted_gaussian_needs_both_geometries_to_bind_the_trial(tmp_path, monkeypatch, field):
    import sys

    from chem_compute_gaussian.project_engine import GaussianProjectEngine

    from chem_compute_gaussian import toolkit

    log = tmp_path / "h2.log"
    log.write_bytes(_interruption("gradient"))
    ordinary = toolkit.parse_gaussian_file(dict(path=str(log), python=sys.executable))["parsed"]
    assert "optimizer_xyz" not in ordinary["cclib"]
    original = toolkit.parse_with_cclib_bridge

    def disagree(*args, **kwargs):
        payload = original(*args, **kwargs)
        xyz = payload["data"][field]
        payload["data"][field] = xyz.rsplit(" ", 1)[0] + " 2.5000000000\n"
        return payload

    monkeypatch.setattr(toolkit, "parse_with_cclib_bridge", disagree)
    inp = b"#p HF/STO-3G Opt SCF=Tight NoSymm\n\nH2\n\n0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n"
    with pytest.raises(ValueError, match="geometry_readback_mismatch"):
        GaussianProjectEngine(None).final_geometry_inputs(
            {"h2.gjf": inp}, log, {"input_file": "h2.gjf"}
        )
