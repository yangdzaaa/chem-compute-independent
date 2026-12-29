"""Printed and binary identity, bounded recovery, and downstream input selection."""

import hashlib
from pathlib import Path

import pytest
from chem_compute_gaussian.checkpoint_binding import inspect_binding
from chem_compute_gaussian.toolkit import recovery_plan
from packages.chem_compute_gaussian.tests.test_state_comparison import hydrogen, orca, setup


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files(root):
    chk, fchk, log = (root / name for name in ("job.chk", "job.fchk", "job.log"))
    chk.write_bytes(b"test binary for file identity only")
    log.write_text("%chk=job.chk\n" + hydrogen())
    fchk.write_text("""H2 control
SP UHF STO-3G
Number of atoms      I   2
Charge               I   0
Multiplicity         I   1
Number of electrons  I   2
Number of alpha electrons  I   1
Number of beta electrons   I   1
Number of basis functions  I   2
Number of independent functions  I   2
Atomic numbers       I   N=    2
 1 1
Current cartesian coordinates  R   N=  6
 0 0 0 0 0 1.39839733
SCF Energy       R    -1.1000000000D+00
S**2             R     0.00000000
S**2 after annihilation       R     0.00000000
Alpha Orbital Energies   R   N=  2
 -0.5 0.25
Beta Orbital Energies   R   N=  2
 -0.5 0.25
Alpha MO coefficients   R   N=  4
 1 0 0 1
Beta MO coefficients    R   N=  4
 1 0 0 1
""")
    return chk, fchk, log


def pins(paths):
    chk, fchk, log = paths
    return dict(chk_sha256=digest(chk), fchk_sha256=digest(fchk), log_sha256=digest(log),
                charge=0, multiplicity=1, reference="UHF", basis="STO-3G", energy_tolerance_hartree=1e-7,
                spin_tolerance=0.01, max_rmsd_angstrom=0.00001)


def proof(paths):
    chk, fchk, log = paths
    return dict(chk_path=str(chk), fchk_path=str(fchk), log_path=str(log), expected=pins(paths))


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from servers import gaussian_checkpoint_tools as checkpoint
    from servers import gaussian_state_tools as states

    return checkpoint, states


@pytest.mark.parametrize(("before", "after", "block"), [
    ("0 1.39839733", "0 2.4", "checkpoint_geometry_mismatch"),
    (" 1 1\n", " 1 8\n", "checkpoint_atoms_mismatch"),
    ("I   0", "I  -1", "checkpoint_state_mismatch"),
    ("-1.1000000000D", "-1.1001000000D", "checkpoint_scf_energy_mismatch"),
    ("0.00000000\nS", "0.50000000\nS", "checkpoint_spin_missing_or_outside_tolerance"),
    ("STO-3G", "other", "checkpoint_model_mismatch"),
    (" 1 0 0 1", " 1 NaN 0 1", "checkpoint_wavefunction_invalid"),
    ("1.39839733", "NaN", "checkpoint_geometry_invalid"),
    ("N=  4", "N=  3", "checkpoint_orbitals_incomplete"),
])
def test_even_rehashed_inconsistent_printed_evidence_is_not_the_same_state(tmp_path, before, after, block):
    paths = files(tmp_path)
    fchk = paths[1]
    raw = fchk.read_text()
    assert before in raw
    fchk.write_text(raw.replace(before, after))
    receipt, _ = inspect_binding(*paths, segment_index=0, expected=pins(paths))
    assert block in receipt["blockers"]
    assert not receipt["verified"]


def test_old_segment_cannot_claim_overwritten_checkpoint(tmp_path):
    paths = files(tmp_path)
    log = paths[2]
    log.write_text(log.read_text() + "--Link1--\n" + log.read_text())
    receipt, _ = inspect_binding(*paths, segment_index=0, expected=pins(paths))
    assert "checkpoint_overwritten_by_later_segment" in receipt["blockers"]
    assert inspect_binding(*paths, segment_index=1, expected=pins(paths))[0]["verified"]


def test_physical_evidence_read_again_before_each_write(tmp_path, adapter):
    cp, _ = adapter
    paths = files(tmp_path)
    evidence = proof(paths)
    out = tmp_path / "child.gjf"
    args = dict(output_path=str(out), old_checkpoint="job.chk", checkpoint="child.chk",
                method="UHF", basis="STO-3G", checkpoint_evidence=evidence)
    assert cp.gaussian_check_chk(evidence)["binding"]["verified"]
    assert not cp.gaussian_check_chk({k: v for k, v in evidence.items() if k != "expected"})["binding"]["verified"]
    assert cp._checkpoint_render(dict(args, method="RHF"), "freq")["status"] == "BLOCK"
    assert cp._checkpoint_render(dict(args, old_checkpoint="other.chk"), "freq")["status"] == "BLOCK"
    assert not out.exists()
    assert cp._checkpoint_render(args, "freq")["status"] == "ok"
    assert "%oldchk=job.chk\n%chk=child.chk\n" in out.read_text()
    chk = paths[0]
    chk.write_bytes(b"Y" * chk.stat().st_size)
    other = tmp_path / "wrong.gjf"
    result = cp._checkpoint_render(dict(args, output_path=str(other)), "pop=full")
    assert "chk_sha256_mismatch" in result["issues"] and not other.exists()


def interrupted(scan=True):
    header = "%chk=job.chk\n"
    opt = hydrogen(route="Opt=ModRedundant" if scan else "Opt")
    stop = " Optimization stopped.\n Number of steps exceeded\n Error termination via Lnk1e in /g16/l9999.exe\n"
    raw = opt[:opt.index(" Normal termination")]
    if scan:
        body = raw[raw.index(" Standard orientation"):]
        raw = raw.replace(body, " on scan point 1 out of 3\n" + body
                          + " Optimization completed.\n on scan point 2 out of 3\n" + body)
    return header + raw + stop


@pytest.mark.parametrize("scan", [True, False])
def test_interrupted_opt_can_only_render_a_restart_with_matching_last_scf(tmp_path, adapter, scan):
    cp, _ = adapter
    paths = files(tmp_path)
    paths[2].write_text(interrupted(scan))
    evidence = proof(paths)
    args = dict(old_checkpoint="job.chk", checkpoint="continued.chk", output_path=str(tmp_path / "child.gjf"),
                checkpoint_evidence=evidence)
    assert not cp.gaussian_check_chk(evidence)["binding"]["verified"]
    evidence["expected"]["purpose"] = "interrupted_optimization"
    receipt = cp.gaussian_check_chk(evidence)["binding"]
    assert receipt["restart_identity_verified"] and not receipt["verified"]
    assert receipt["normal_termination"] is False and receipt["optimization_converged"] is False
    if scan:
        info = recovery_plan({"path": str(paths[2])})
        assert info["scan_progress"]["completed_prefix"] == 1
        assert info["scan_progress"]["current_point"] == 2
        assert info["scan_progress"]["expected_points"] == 3
        assert info["options"][0]["route_patch"] == ""
    assert cp._checkpoint_render(dict(args, method="UHF", basis="STO-3G"), "freq")["status"] == "BLOCK"
    assert not Path(args["output_path"]).exists()
    assert cp.gaussian_restart_from_chk(args)["status"] == "ok"
    route = "#p Opt=(ModRedundant,Restart)" if scan else "#p Opt=Restart"
    assert Path(args["output_path"]).read_text() == f"%oldchk=job.chk\n%chk=continued.chk\n{route}\n\n"


@pytest.mark.parametrize("mutation", [
    lambda s: s.split(" Error termination")[0],
    lambda s: s.replace("point 2", "point 3"),
    lambda s: s.replace(" Optimization completed.\n", ""),
    lambda s: s.replace(" Optimization stopped.", " Convergence failure\n Optimization stopped."),
    lambda s: s.replace("point 2 out of 3", "point 2 out of 4"),
    lambda s: s.replace("l9999", "l101"),
])
def test_truncation_or_invalid_scan_prohibits_restart(tmp_path, adapter, mutation):
    cp, _ = adapter
    paths = files(tmp_path)
    paths[2].write_text(mutation(interrupted()))
    evidence = proof(paths)
    evidence["expected"]["purpose"] = "interrupted_optimization"
    rec = cp.gaussian_check_chk(evidence)
    assert rec["status"] == "BLOCK"
    assert not rec["binding"]["restart_identity_verified"]


@pytest.mark.parametrize("reader", [hydrogen, orca])
def test_restart_parent_filename_crosscheck(tmp_path, adapter, reader):
    _, states = adapter
    args = setup(tmp_path, reader)
    row = args["candidates"][0]
    row["parent"] = row["source"]
    row["source"] = dict(row["parent"], path="child.log")
    if reader is hydrogen:
        parent = "%chk=parent.chk\n" + reader()
        child = "%oldchk=wrong.chk\n%chk=new.chk\n" + reader(route="SP Geom=(AllCheck) Guess=(Mix,Read)")
    else:
        parent = '%base "parent"\n' + reader()
        child = '%moinp "wrong.gbw"\n' + reader(route="SP MOREAD")
    (tmp_path / "state0.log").write_text(parent)
    (tmp_path / "child.log").write_text(child)
    result = states.compare_states(args)["candidates"][0]
    assert "restart_parent_filename_mismatch" in result["blockers"]
    (tmp_path / "child.log").write_text(child.replace("wrong.", "parent."))
    assert states.compare_states(args)["candidates"][0]["restart_filename_matches"]


def test_source_can_require_its_printed_checkpoint_pair(tmp_path, adapter):
    _, states = adapter
    args = setup(tmp_path, hydrogen)
    paths = files(tmp_path)
    step = args["candidates"][0]["source"]
    step.update(path=paths[2].name, sha256=digest(paths[2]), checkpoint_evidence={
        "chk_path": "job.chk", "fchk_path": "job.fchk",
        "chk_sha256": digest(paths[0]), "fchk_sha256": digest(paths[1]),
        "energy_tolerance_hartree": 1e-7,
    })
    good = states.compare_states(args)
    assert good["comparable_pairs"] == 1
    assert good["candidates"][0]["source"]["binding"]["verified"]
    paths[0].write_bytes(b"X" * paths[0].stat().st_size)
    bad = states.compare_states(args)
    assert bad["comparable_pairs"] == 0
    assert "chk_sha256_mismatch" in bad["candidates"][0]["blockers"]
    assert bad["candidates"][0]["source"]["energy_hartree"] == -1.1
    assert bad["candidates"][1]["status"] == "verified"


def test_orca_interrupted_scan_reports_only_converged_prefix(tmp_path, adapter):
    from packages.chem_compute_gaussian.tests.test_state_comparison import orca_scan

    _, states = adapter
    args = setup(tmp_path, orca)
    step = args["candidates"][0]["source"]
    step.update(role="scan_endpoint", scan_points=2)
    p = tmp_path / step["path"]
    raw = orca_scan()
    tail = raw.rindex("THE OPTIMIZATION HAS CONVERGED")
    p.write_text(raw[:tail] + "THE OPTIMIZATION DID NOT CONVERGE\n")
    z = states.compare_states(args)
    assert not z["comparable_pairs"]
    row = z["candidates"][0]
    assert row["status"] == "unconverged"
    assert row["source"]["scan_progress"]["completed_prefix"] == 1
    assert row["source"]["scan_progress"]["current_point"] == 2
    assert "scan_endpoint" not in row["source"]
    p.write_text(raw.replace("STEP 2", "STEP 4"))
    row = states.compare_states(args)["candidates"][0]
    assert not row["source"]["scan_progress"]["sequence_consistent"]
    assert "scan_sequence_incomplete" in row["blockers"]


@pytest.mark.parametrize("bad", ["STEP 2.5", "STEP 2\n * Bond ( 0, 1) : **** *", "STEP *****\nSTEP 2"])
def test_bad_orca_point_record_never_becomes_a_restart_parent(tmp_path, adapter, bad):
    from packages.chem_compute_gaussian.tests.test_state_comparison import orca_scan

    _, states = adapter
    args = setup(tmp_path, orca)
    step = args["candidates"][0]["source"]
    step.update(role="scan_endpoint", scan_points=2)
    path = tmp_path / step["path"]
    path.write_text(orca_scan().replace("STEP 2", bad))
    z = states.compare_states(args)
    assert not z["comparable_pairs"]
    record = z["candidates"][0]["source"]
    assert record["scan_progress"]["completed_prefix"] == 1
    assert "scan_endpoint" not in record
    path.write_text(orca_scan())
    assert states.compare_states(args)["comparable_pairs"] == 1


def test_empty_binary_never_becomes_verified_even_if_digest_matches(tmp_path, adapter):
    _, states = adapter
    args = setup(tmp_path, hydrogen)
    paths = files(tmp_path)
    paths[0].write_bytes(b"")
    args["candidates"][0]["source"].update(path="job.log", sha256=digest(paths[2]), checkpoint_evidence={
        "chk_path": "job.chk", "fchk_path": "job.fchk", "energy_tolerance_hartree": 1e-7,
        "chk_sha256": digest(paths[0]), "fchk_sha256": digest(paths[1]),
    })
    z = states.compare_states(args)
    assert not z["comparable_pairs"]
    assert "checkpoint_empty_file" in z["candidates"][0]["blockers"]


def test_all_relative_sidecars_use_explicit_local_workdir(tmp_path, adapter):
    cp, _ = adapter
    paths = files(tmp_path)
    args = dict(workdir=str(tmp_path), chk_path="job.chk", fchk_path="job.fchk", log_path="job.log",
                expected=pins(paths))
    assert cp.gaussian_check_chk(args)["binding"]["verified"]


@pytest.mark.parametrize("header", [
    "%chk=job.chk\n%oldchk=./job.chk\n",
    "%oldchk=job.chk\n%chk=sub/../job.chk\n",
])
def test_restart_output_alias_is_not_an_independent_checkpoint(tmp_path, adapter, header):
    cp, _ = adapter
    paths = files(tmp_path)
    paths[2].write_text(header + hydrogen(route="SP Guess=Read"))
    receipt = cp.gaussian_check_chk(proof(paths))
    assert receipt["status"] == "BLOCK" and not receipt["binding"]["verified"]


@pytest.mark.parametrize("change", [
    {"route": "#p UHF/STO-3G Freq Geom=AllCheck Guess=Read EmpiricalDispersion=GD3"},
    {"route": "#p UHF/STO-3G Freq Geom=AllCheck Guess=Mix"},
    {"route": "#p UHF/STO-3G Freq Geom=AllCheck Guess=Read", "method": "RHF"},
    {"route": "#p UHF/STO-3G Freq Geom=AllCheck Guess=Read SCRF=(SMD,Solvent=Water)"},
    {"checkpoint": "occupied.chk"},
])
def test_bound_continuation_preserves_model_guess_and_existing_outputs(tmp_path, adapter, change):
    cp, _ = adapter
    evidence = proof(files(tmp_path))
    child = tmp_path / "child.gjf"
    occupied = tmp_path / "occupied.chk"
    occupied.write_bytes(b"other job")
    args = dict(output_path=str(child), old_checkpoint="job.chk", checkpoint="child.chk",
                method="UHF", basis="STO-3G", checkpoint_evidence=evidence)
    result = cp._checkpoint_render({**args, **change}, "freq")
    assert result["status"] == "BLOCK"
    assert not child.exists() and occupied.read_bytes() == b"other job"


def test_implicit_read_also_checks_checkpoint_name(tmp_path, adapter):
    _, states = adapter
    args = setup(tmp_path, hydrogen)
    row = args["candidates"][0]
    row["parent"] = row["source"]
    row["source"] = dict(row["parent"], path="child.log")
    (tmp_path / "state0.log").write_text("%chk=parent.chk\n" + hydrogen())
    child = "%chk=wrong.chk\n" + hydrogen(route="SP Geom=AllCheck Guess=Read")
    (tmp_path / "child.log").write_text(child)
    assert "restart_parent_filename_mismatch" in states.compare_states(args)["candidates"][0]["blockers"]


def test_orca_malformed_moinp_cannot_hide_an_unverified_parent(tmp_path, adapter):
    _, states = adapter
    args = setup(tmp_path, orca)
    row = args["candidates"][0]
    row["parent"] = row["source"]
    row["source"] = dict(row["parent"], path="child.log")
    (tmp_path / "state0.log").write_text('%base "parent"\n' + orca())
    (tmp_path / "child.log").write_text('%moinp wrong.gbw\n' + orca(route="SP MOREAD"))
    assert "orca_ambiguous_orbital_source" in states.compare_states(args)["candidates"][0]["blockers"]


def test_opt_restart_repeats_only_original_opt_options(tmp_path, adapter):
    from chem_compute_gaussian.input_validation import _input_checks

    cp, _ = adapter
    paths = files(tmp_path)
    paths[2].write_text(interrupted(False).replace(" Opt\n", " Opt=(TS,CalcFC,MaxCycles=12) NoSymm\n"))
    evidence = proof(paths)
    evidence["expected"]["purpose"] = "interrupted_optimization"
    child = tmp_path / "restart.gjf"
    args = dict(old_checkpoint="job.chk", checkpoint="continued.chk", output_path=str(child),
                checkpoint_evidence=evidence, nprocshared=1, memory="512MB")
    for extra in ({"method": "B3LYP"}, {"route": "#p Opt=Restart"},
                  {"route": "#p Opt=Restart Geom=AllCheck Guess=Read"}):
        assert cp.gaussian_restart_from_chk({**args, **extra})["status"] == "BLOCK"
        assert not child.exists()
    assert cp.gaussian_restart_from_chk(args)["status"] == "ok"
    text = child.read_text()
    assert text.endswith("#p Opt=(TS,CalcFC,MaxCycles=12,Restart)\n\n")
    audit, issues, _ = _input_checks(text, {"ntasks": 1, "mem": "512MB"}, allow_checkpoint_input=True)
    assert not issues
    assert audit["checkpoint_state_evidence"] == "requires_output_verification"


def test_only_final_scf_stability_can_support_a_checkpoint_or_pair(tmp_path, adapter):
    cp, states = adapter
    paths = files(tmp_path)
    stable = " The wavefunction is stable under the perturbations considered."
    unstable = " The wavefunction has an internal instability."
    prefix = "%chk=job.chk\n"
    args = setup(tmp_path, hydrogen)
    args["candidates"][0]["source"]["path"] = paths[-1].name
    for tail, expected in [(stable + "\n" + unstable, False), (unstable + "\n" + stable, True),
                           (stable + "\n SCF Done: E(UHF) = -1.1\n S**2 before annihilation 0.0, after 0.0", None)]:
        paths[-1].write_text(prefix + hydrogen(extra=tail))
        receipt = cp.gaussian_check_chk(proof(paths))["binding"]
        assert receipt["wavefunction_stability"] is expected
        assert receipt["verified"] == (expected is not False)
        z = states.compare_states(args)
        assert z["comparable_pairs"] == int(expected is not False)
        assert z["candidates"][0]["source"]["wavefunction_stability"] is expected


def test_stable_opt_reoptimizes_orbitals_not_cartesian_coordinates(tmp_path, adapter):
    from chem_compute_gaussian.toolkit import GaussianLogScanner

    _, states = adapter
    args = setup(tmp_path, hydrogen)
    for n, m in enumerate((1, 3)):
        path = tmp_path / f"state{n}.log"
        path.write_text(hydrogen(m, route="Stable=Opt", energy=("-1.1", "-0.8")[n],
                                 extra=" The wavefunction is stable under the perturbations considered."))
    z = states.compare_states(args)
    assert z["comparable_pairs"] == 1
    assert z["candidates"][0]["source"]["optimization_converged"] is None
    path.write_text(hydrogen(3, route="Stable=Opt", energy="-0.8"))
    row = states.compare_states(args)["candidates"][1]
    assert "stability_assessment_missing" in row["blockers"]
    scanner = GaussianLogScanner()
    scanner.consume(" SCF Done: E(UHF) = -1.0\n The wavefunction is stable under the perturbations considered.\n")
    scanner.consume(" SCF Done: E(UHF) = -1.1\n")
    assert scanner.result()["wavefunction_stability"]["stable"] is None


def test_invalid_mixed_opt_restart_is_not_accepted_by_input_audit():
    from chem_compute_gaussian.toolkit import audit_input_text, audit_route

    bad = "#p Opt=(Restart,TS) Guess=Read Geom=AllCheck"
    assert "optimization_restart_requires_only_original_opt_options" in audit_route({"route": bad})["blockers"]
    assert "optimization_restart_requires_only_original_opt_options" in audit_input_text({"text": bad + "\n\n"})["blockers"]


def test_out_of_order_relaxed_scan_cannot_be_repaired_by_a_complete_summary(tmp_path, adapter):
    from packages.chem_compute_gaussian.tests.test_state_comparison import gaussian_scan

    _, states = adapter
    args = setup(tmp_path, hydrogen)
    args["candidates"][0]["source"].update(role="scan_endpoint", scan_points=2)
    scan = gaussian_scan().replace("point 1", "point tmp").replace("point 2", "point 1").replace("point tmp", "point 2")
    (tmp_path / "state0.log").write_text(scan)
    z = states.compare_states(args)
    assert "scan_table_incomplete" in z["candidates"][0]["blockers"]
    assert not z["comparable_pairs"]


def test_state_binding_reuses_only_a_live_same_segment_snapshot(tmp_path, adapter, monkeypatch):
    from chem_compute_gaussian import checkpoint_binding

    _, states = adapter
    args = setup(tmp_path, hydrogen)
    paths = files(tmp_path)
    args["candidates"][0]["source"].update(path="job.log", sha256=digest(paths[2]), checkpoint_evidence={
        "chk_path": "job.chk", "fchk_path": "job.fchk", "energy_tolerance_hartree": 1e-7,
        "chk_sha256": digest(paths[0]), "fchk_sha256": digest(paths[1]),
    })

    def forbid_second_parse(*args, **kwargs):
        pytest.fail("a pinned state log was parsed twice")

    monkeypatch.setattr(checkpoint_binding, "read_state", forbid_second_parse)
    assert states.compare_states(args)["comparable_pairs"] == 1
    original = states._bind_checkpoint

    def replace_log(*args, **kwargs):
        paths[2].write_text(paths[2].read_text().replace("-1.1", "-2.1"))
        return original(*args, **kwargs)

    monkeypatch.setattr(states, "_bind_checkpoint", replace_log)
    changed = states.compare_states(args)
    assert "log_sha256_mismatch" in changed["candidates"][0]["blockers"]
    assert not changed["comparable_pairs"]


def test_large_log_retains_streamed_summary_without_identity_claim(tmp_path, adapter, monkeypatch):
    from chem_compute_gaussian import checkpoint_binding

    cp, _ = adapter
    args = proof(files(tmp_path))
    monkeypatch.setattr(checkpoint_binding, "_LIMIT", 100)
    strict = cp.gaussian_check_chk(args)
    assert strict["status"] == "BLOCK" and "checkpoint_log_size_limit" in strict["blockers"]
    args.pop("expected")
    summary = cp.gaussian_check_chk(args)
    assert summary["status"] == "ok"
    assert summary["log"]["normal_termination"] and summary["final_geometry"]["coordinate_count_matches_atoms"]
    assert not summary["binding"]["verified"]
    assert "checkpoint_log_size_limit" in summary["binding"]["blockers"]


@pytest.mark.parametrize(("hidden", "replacement"), [
    ("SCF CONVERGED AFTER", "unavailable"),
    ("CARTESIAN COORDINATES (ANGSTROEM)", "unavailable"),
    ("H 0 0 0.6", "H 0 NaN 0.6"),
    ("H 0 0 0.6", "O 0 0 0.6"),
])
def test_orca_complete_last_scan_point_cannot_validate_earlier_gaps(tmp_path, adapter, hidden, replacement):
    from packages.chem_compute_gaussian.tests.test_state_comparison import orca_scan

    _, states = adapter
    args = setup(tmp_path, orca)
    row = args["candidates"][0]
    row["source"].update(role="scan_endpoint", scan_points=2)
    (tmp_path / "state0.log").write_text(orca_scan().replace(hidden, replacement, 1))
    result = states.compare_states(args)
    first = result["candidates"][0]
    assert not result["comparable_pairs"]
    assert "scan_point_convergence_unverified" in first["blockers"]
    assert first["source"]["scan_progress"]["completed_prefix"] == 0
    assert "scan_endpoint" not in first["source"]


def test_internal_frequency_may_replace_checkpoint_without_a_second_chk_directive(tmp_path):
    paths = files(tmp_path)
    previous = "%chk=job.chk\n" + hydrogen(
        route="Opt Freq", extra=" Optimization completed.\n Stationary point found.",
    )
    following = " Link1:  Proceeding to internal job step number  2.\n" + hydrogen(
        route="Freq", extra=" Frequencies -- 1100",
    ).replace("#p UHF", "#p Geom=AllCheck Guess=TCheck SCRF=Check GenChk UHF")
    paths[2].write_text(previous + following)
    earlier, _ = inspect_binding(*paths, segment_index=0, expected=pins(paths))
    assert not earlier["verified"]
    assert "checkpoint_overwritten_by_later_segment" in earlier["blockers"]
    current, _ = inspect_binding(*paths, segment_index=1, expected=pins(paths))
    assert current["verified"] and current["role"] == "frequency"


def test_format_copy_is_not_an_independent_chk_receipt(tmp_path):
    paths = files(tmp_path)
    paths[0].write_bytes(paths[1].read_bytes())
    result, _ = inspect_binding(*paths, segment_index=0, expected=pins(paths))
    assert not result["verified"] and "checkpoint_identical_sources" in result["blockers"]
