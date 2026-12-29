"""Model path with distinct endpoints and a printed transfer mode, no thermal claim."""

import hashlib

import pytest
from chem_compute_gaussian.toolkit import gate_gaussian_result
from packages.chem_compute_gaussian.tests.test_geometry_convergence import TABLE

END = " Normal termination of Gaussian 16\n"
STATE = " Charge = 0 Multiplicity = 1\n"
ENERGY = " SCF Done: E(RHF) = -91.5 A.U.\n"
STATIONARY = " Optimization completed.\n Stationary point found.\n"
MODES = """ Harmonic frequencies (cm**-1), IR intensities (KM/Mole), Raman scattering
 activities (A**4/AMU), depolarization ratios for plane and unpolarized
 incident light, reduced masses (AMU), force constants (mDyne/A),
 and normal coordinates:
                      1                      2                      3
                      A                      A                      A
 Frequencies --    -100.00                 200.00                300.00
  Atom  AN      X      Y      Z        X      Y      Z        X      Y      Z
     1   6     0.00   0.00   0.00     0.70   0.00   0.00     0.00   0.10   0.00
     2   7     0.00   0.00   0.00    -0.60   0.00   0.00     0.00   0.10   0.00
     3   1     1.00   0.00   0.00     0.30   0.00   0.00     0.00   1.00   0.00

"""


def frame(x):
    return f""" Standard orientation:
 -----
 Center Atomic Atomic Coordinates (Angstroms)
 Number Number Type X Y Z
 -----
 1 6 0 0 0 0
 2 7 0 2.8 0 0
 3 1 0 {x} 0.2 0
 -----
"""


@pytest.fixture
def linked(tmp_path):
    ts = (" #p HF/STO-3G Opt=(TS,CalcFC) Freq\n -----\n" + STATE + frame(1.4) + ENERGY
          + " Step number 1\n" + TABLE + STATIONARY + MODES + END)
    path = " Initial command:\n Entering Link 1 = /opt/g16/l1.exe\n #p HF/STO-3G IRC=CalcFC\n -----\n" + STATE
    minima = {}
    for role, name, step, last in (("FORWARD", "reactant", 1.39, 1.08), ("REVERSE", "product", 1.41, 1.85)):
        path += (frame(1.4) + f" Point Number 1 in {role} path direction.\n" + frame(step)
                 + f" Point Number 2 in {role} path direction.\n" + frame(last)
                 + f" Calculation of {role} path complete.\n")
        log = tmp_path / f"{name}.log"
        log.write_text(" #p HF/STO-3G Opt Freq\n -----\n" + STATE + frame(last) + ENERGY
                       + STATIONARY + " Frequencies -- 100 200 300\n" + END)
        minima[name] = dict(path=str(log), atom_map=[0, 1, 2], expected_sha256=hashlib.sha256(log.read_bytes()).hexdigest())
    primary = tmp_path / "path.log"
    primary.write_text(ts + path + ENERGY + END)
    return dict(path=str(primary), irc=dict(
        minima=minima, expected_assignment=dict(forward="reactant", reverse="product"),
        electronic_model=dict(method="HF", basis="STO-3G", environment="gas"),
        expected_bonds=dict(reactant=[[0, 2]], product=[[1, 2]]),
        min_imaginary_cm1=50, irc_min_abs_mode_overlap=0.9, max_rmsd_angstrom=0.1, bond_scale=1.2,
    ))


def test_irc_rejects_an_explicitly_different_checkpoint_even_with_identical_frames(linked, tmp_path):
    primary = tmp_path / "path.log"
    raw = " %chk=ts.chk\n" + primary.read_text()
    raw = raw.replace(" #p HF/STO-3G IRC", " %oldchk=wrong.chk\n %chk=path.chk\n #p HF/STO-3G Guess=Read IRC")
    primary.write_text(raw)
    result = gate_gaussian_result("irc", linked)
    assert "gaussian_irc_parent_checkpoint_mismatch" in result["blockers"]
    primary.write_text(raw.replace("wrong.chk", "ts.chk"))
    result = gate_gaussian_result("irc", linked)
    assert result["status"] == "PASS"
    assert result["irc"]["parent_checkpoint"] == "ts.chk"


@pytest.mark.parametrize(("header", "echo", "problem"), [
    ("", "", "gaussian_irc_parent_checkpoint_unconfirmed"),
    ("", "stale.chk", "gaussian_irc_parent_checkpoint_mismatch"),
    ("%oldchk=ts.chk\n %chk=path.chk\n ", "other.chk", "checkpoint_geometry_source_mismatch"),
    ("%oldchk=ts.chk\n %chk=path.chk\n ", "path.chk", None),
    ("", "ts.chk", None),
])
def test_irc_checkpoint_readback_is_not_just_a_requested_filename(linked, tmp_path, header, echo, problem):
    primary = tmp_path / "path.log"
    raw = " %chk=ts.chk\n" + primary.read_text()
    banner = f' Structure from the checkpoint file:  "{echo}"\n' if echo else ""
    raw = raw.replace(" #p HF/STO-3G IRC=CalcFC\n -----\n",
                      f" {header}#p HF/STO-3G IRC=CalcFC Geom=AllCheck Guess=Read\n -----\n{banner}")
    primary.write_text(raw)
    result = gate_gaussian_result("irc", linked)
    if problem:
        assert problem in result["blockers"]
    else:
        assert result["status"] == "PASS" and result["irc"]["parent_checkpoint"] == "ts.chk"


def test_mode_and_both_endpoints_are_bound_to_original_logs(linked):
    gate = gate_gaussian_result("irc", linked)
    assert gate["status"] == "PASS", gate["blockers"]
    assert gate["irc"]["mode_alignment"]["signed_overlap"] == pytest.approx(
        {"forward": -1, "reverse": 1}, abs=1e-4,
    )
    assert gate["irc"]["assignment"] == linked["irc"]["expected_assignment"]
    assert len(gate["input_refs"]) == 3
    assert not gate["can_promote_to_success"] and not gate["irc"]["scientifically_qualified"]
    replay = gate_gaussian_result("irc", dict(linked, parsed=gate["parsed"]))
    assert replay["blockers"] == ["gaussian_irc_original_log_required"]


@pytest.mark.parametrize("change,reason", [
    ("direction", "irc_initial_displacements_off_imaginary_mode"),
    ("assignment", "irc_endpoint_assignment_mismatch"),
    ("hash", "reactant_source_revision_mismatch"),
    ("no_mode", "irc_seed_requires_one_confirmed_imaginary_frequency"),
    ("different_model", "method_or_basis_not_confirmed"),
    ("old_path", "gaussian_irc_source_changed"),
    ("incomplete_opt", "printed_imaginary_displacement_unavailable"),
    ("bad_map", "product_atom_map_mismatch"),
    ("spin", "spin_missing_or_outside_tolerance"),
    ("different_origin", "ts_irc_origin_mismatch"),
    ("one_way", "gaussian_irc_both_directions_required"),
    ("reused", "independent_sources_required"),
    ("wrong_route", "gaussian_irc_route_required"),
    ("constrained", "gaussian_irc_seed_constraints_require_review"),
    ("no_ts", "gaussian_irc_stationary_role_mismatch"),
])
def test_inconsistent_linked_evidence_blocks(linked, tmp_path, change, reason):
    primary = tmp_path / "path.log"
    settings = linked["irc"]
    if change == "direction":
        primary.write_text(primary.read_text().replace("1.39 0.2", "1.41 0.2"))
    elif change == "assignment":
        settings["expected_assignment"] = dict(forward="product", reverse="reactant")
    elif change == "hash":
        settings["minima"]["reactant"]["expected_sha256"] = "0" * 64
    elif change == "different_model":
        settings["electronic_model"]["method"] = "PBE0"
    elif change == "no_mode":
        primary.write_text(primary.read_text().replace("-100.00", " 100.00"))
    elif change == "incomplete_opt":
        primary.write_text(primary.read_text().replace(" Step number 1\n", ""))
    elif change == "bad_map":
        settings["minima"]["product"]["atom_map"] = [2, 1, 0]
    elif change == "spin":
        linked["spin_tolerance"] = 0.1
    elif change == "different_origin":
        primary.write_text(primary.read_text().replace("1.4 0.2", "1.8 0.2", 1))
    elif change == "one_way":
        linked["irc_directions"] = ["forward"]
    elif change == "reused":
        settings["minima"]["product"] = settings["minima"]["reactant"]
    elif change == "wrong_route":
        primary.write_text(primary.read_text().replace("IRC=CalcFC", "SP"))
    elif change == "constrained":
        primary.write_text(primary.read_text().replace("TS,CalcFC", "TS,CalcFC,ModRedundant"))
    elif change == "no_ts":
        primary.write_text(primary.read_text().replace("TS,CalcFC", "CalcFC"))
    else:
        settings["expected_sha256"] = "0" * 64
    report = gate_gaussian_result("irc", linked)
    assert report["status"] == "BLOCK"
    assert reason in report["blockers"]
