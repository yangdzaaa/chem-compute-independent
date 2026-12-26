from __future__ import annotations

import ast
import json
import subprocess
import sys

import pytest
from chem_compute_vasp.monitor_convergence import (
    _read_convergence,
    assess_monitor_convergence,
    remote_convergence_program,
)

POSCAR = """H2 fixed-atom fixture
1.0
10 0 0
0 10 0
0 0 10
H
2
Selective dynamics
Cartesian
0 0 0 F F F
0 0 1 T T T
"""
OUTCAR = """Iteration 1( 1)
aborting loop because EDIFF is reached
POSITION                                       TOTAL-FORCE (eV/Angst)
--------------------------------------------------------------
0 0 0 3 0 0
0 0 1 0.01 0 0
--------------------------------------------------------------
reached required accuracy - stopping structural energy minimisation
General timing and accounting informations for this job:
"""


def write_run(tmp_path):
    (tmp_path / "INCAR").write_text("EDIFF=1e-5\nEDIFFG=-0.03\nIBRION=2\nNSW=100\nISIF=2\n")
    (tmp_path / "POSCAR").write_text(POSCAR)
    (tmp_path / "CONTCAR").write_text(POSCAR)
    (tmp_path / "OUTCAR").write_text(OUTCAR)


def test_remote_stdlib_scanner_reuses_active_force_and_electronic_parsers(tmp_path):
    write_run(tmp_path)
    execution = subprocess.run(
        [sys.executable, "-S", "-c", remote_convergence_program(), str(tmp_path)],
        check=True, capture_output=True, text=True, timeout=30,
    )
    evidence = json.loads(execution.stdout)
    result = assess_monitor_convergence(evidence)
    assert result["status"] == "converged"
    assert result["active_max_force_ev_per_ang"] == 0.01
    assert evidence["forces"]["max_force_ev_per_ang"] == 3
    assert len(evidence["outcar_sha256"]) == 64
    assert len(execution.stdout) < 4096
    assert {p.name for p in tmp_path.iterdir()} == {"INCAR", "POSCAR", "CONTCAR", "OUTCAR"}


@pytest.mark.parametrize(("flags", "force", "expected"), [
    ("T F F", "0.12 -0.08 0.4", 0.04 / 2**0.5),
    ("T F T", "0.12 -0.08 0.01", 0.03),
])
def test_mixed_direct_flags_match_in_stream_and_stdlib_monitor(tmp_path, flags, force, expected):
    from chem_compute_vasp.text_output import stream_outcar_summary

    write_run(tmp_path)
    (tmp_path / "INCAR").write_text("EDIFF=1e-5\nEDIFFG=-0.04\nIBRION=2\nNSW=100\nISIF=2\n")
    cell = POSCAR.replace("10 0 0\n0 10 0", "6 6 0\n-6 6 0").replace("T T T", flags)
    for name in ("POSCAR", "CONTCAR"):
        (tmp_path / name).write_text(cell)
    log = tmp_path / "OUTCAR"
    log.write_text(OUTCAR.replace("0.01 0 0", force))
    summary = stream_outcar_summary(log)
    assert summary["active_max_force_ev_per_ang"] == pytest.approx(expected)
    execution = subprocess.run(
        [sys.executable, "-S", "-c", remote_convergence_program(), str(tmp_path)],
        check=True, capture_output=True, text=True, timeout=30,
    )
    evidence = json.loads(execution.stdout)
    assert evidence["forces"]["active_max_force_ev_per_ang"] == pytest.approx(expected)
    assert evidence["forces"]["active_max_force_atom_1based"] == 2
    assert evidence["forces"]["max_force_ev_per_ang"] == 3
    result = assess_monitor_convergence(evidence)
    assert result["status"] == "converged"


def test_live_window_preserves_per_step_basis_for_mixed_direct_constraints(tmp_path):
    from chem_compute_vasp.run_inspection import _live_metrics

    write_run(tmp_path)
    (tmp_path / "POSCAR").write_text(POSCAR.replace("T T T", "T F F"))
    (tmp_path / "OUTCAR").write_text(
        "NIONS = 2\n"
        "direct lattice vectors   reciprocal lattice vectors\n"
        "6 6 0 0 0 0\n-6 6 0 0 0 0\n0 0 10 0 0 0\n" + OUTCAR
    )
    live = _read_convergence(str(tmp_path), [], live=True)
    full = _read_convergence(str(tmp_path), [])
    observed = _live_metrics(live["input_texts"], live["window"])
    assert observed["active_max_force_ev_per_ang"] == pytest.approx(0.01 / 2**0.5)
    assert observed["active_max_force_ev_per_ang"] == full["forces"]["active_max_force_ev_per_ang"]


def test_numeric_tables_preserve_hash_force_blocks_and_errors(tmp_path):
    import hashlib

    write_run(tmp_path)
    payload = ("   0.3  -1.0E+02  3.4  3 4 5\n" * 2000 + "ERROR EDDDAV\n" + OUTCAR).encode()
    (tmp_path / "OUTCAR").write_bytes(payload)
    data = _read_convergence(str(tmp_path), [("edddav", "ERROR EDDDAV", 0)])
    assert data["outcar_sha256"] == hashlib.sha256(payload).hexdigest()
    assert data["forces"]["active_max_force_ev_per_ang"] == 0.01
    assert data["error_markers"] == ["edddav"]
    assert data["electronic"]["cycles"] == 1


def test_remote_scanner_supports_cluster_python36_syntax_and_stdlib(tmp_path):
    write_run(tmp_path)
    program = remote_convergence_program()
    tree = ast.parse(program, feature_version=(3, 6))
    assert not any(isinstance(node, (ast.AnnAssign, ast.arg)) and getattr(node, "annotation", None)
                   for node in ast.walk(tree))
    assert "from __future__ import annotations" not in program
    # Model the older runtime APIs as well as its grammar. The real cluster
    # readback validates the same program with its actual Python 3.6 interpreter.
    legacy_runtime = """
import builtins, math
original_zip, original_hypot = builtins.zip, math.hypot
def legacy_zip(*values):
    return original_zip(*values)
def legacy_hypot(x, y):
    return original_hypot(x, y)
builtins.zip, math.hypot = legacy_zip, legacy_hypot
"""
    execution = subprocess.run(
        [sys.executable, "-S", "-c", legacy_runtime + program, str(tmp_path)],
        check=True, capture_output=True, text=True, timeout=30,
    )
    evidence = json.loads(execution.stdout)
    assert assess_monitor_convergence(evidence)["status"] == "converged"
    assert evidence["forces"]["active_max_force_ev_per_ang"] == 0.01
    assert evidence["forces"]["max_force_ev_per_ang"] == 3


def test_prior_unconverged_cycle_and_final_force_failure_are_not_convergence(tmp_path):
    write_run(tmp_path)
    (tmp_path / "OUTCAR").write_text("Iteration 1( 1)\nIteration 2( 1)\n" + OUTCAR.replace("Iteration 1( 1)\n", ""))
    evidence = _read_convergence(str(tmp_path), [])
    assert assess_monitor_convergence(evidence)["status"] == "not_converged"
    (tmp_path / "OUTCAR").write_text(OUTCAR.replace("0.01", "0.05"))
    evidence = _read_convergence(str(tmp_path), [])
    assert "active_force_not_converged" in assess_monitor_convergence(evidence)["blockers"]


def test_frozen_atom_drift_or_identity_failure_blocks_convergence(tmp_path):
    write_run(tmp_path)
    evidence = _read_convergence(str(tmp_path), [])
    result = assess_monitor_convergence(evidence, require_identity=True, identity={"status": "criterion_violated"})
    assert "scientific_identity_not_confirmed" in result["blockers"]
    (tmp_path / "CONTCAR").write_text(POSCAR.replace("0 0 0 F", "0.1 0 0 F"))
    evidence = _read_convergence(str(tmp_path), [])
    assert "frozen_parent_coordinates_changed" in assess_monitor_convergence(evidence)["blockers"]


def test_ordinary_progress_skips_scan_and_missing_python_evidence_is_unknown(tmp_path):
    write_run(tmp_path)
    (tmp_path / "OUTCAR").write_text("Iteration 1( 2)\nDAV: 2\n")
    evidence = _read_convergence(str(tmp_path), [])
    assert evidence["status"] == "not_ready"
    assert "outcar_sha256" not in evidence
    assert assess_monitor_convergence(evidence)["status"] == "unknown"


def test_static_monitor_rejects_an_old_relaxation_even_after_one_step(tmp_path):
    write_run(tmp_path)
    (tmp_path / "INCAR").write_text("IBRION=-1\nNSW=0\nEDIFF=1e-6\n")
    log = tmp_path / "OUTCAR"
    original = "NSW = 10 number of steps for IOM\nIBRION = 2 ionic relax\n" + OUTCAR
    log.write_text(original)
    program = remote_convergence_program()
    ast.parse(program, feature_version=(3, 6))
    remote = subprocess.run(
        [sys.executable, "-S", "-c", program, str(tmp_path)],
        check=True, capture_output=True, text=True, timeout=30,
    )
    evidence = json.loads(remote.stdout)
    assert evidence["ionic_settings"] == {"NSW": 10, "IBRION": 2}
    assert "static_outcar_setting_mismatch:IBRION" in assess_monitor_convergence(evidence)["blockers"]
    log.write_text("Iteration 1( 1)\nEDIFF is reached\n" + OUTCAR.replace("Iteration 1", "Iteration 2"))
    assert "static_outcar_step_count_mismatch" in assess_monitor_convergence(
        _read_convergence(str(tmp_path), [])
    )["blockers"]
    log.write_text(original.replace("= 10", "= 0").replace("= 2 ionic", "= -1 ionic"))
    assert assess_monitor_convergence(_read_convergence(str(tmp_path), []))["status"] == "converged"


def test_neb_and_md_need_their_own_qualification(tmp_path):
    write_run(tmp_path)
    (tmp_path / "INCAR").write_text("EDIFF=1e-5\nIBRION=0\nNSW=100\n")
    result = assess_monitor_convergence(_read_convergence(str(tmp_path), []))
    assert result["status"] == "unknown"
    assert "task_family_requires_separate_qualification" in result["blockers"]


def test_zero_ediffg_does_not_certify_relaxation_at_step_limit(tmp_path):
    # VASP Wiki EDIFFG, revision 32794. NSW alone provides no force or energy test.
    write_run(tmp_path)
    (tmp_path / "INCAR").write_text("EDIFF=1e-5\nEDIFFG=0\nIBRION=2\nNSW=1\n")
    (tmp_path / "OUTCAR").write_text(
        OUTCAR.replace("reached required accuracy - stopping structural energy minimisation\n", "")
    )
    evidence = _read_convergence(str(tmp_path), [])
    assert evidence["normal_termination"]
    assert evidence["electronic"]["last_cycle_converged"]
    result = assess_monitor_convergence(evidence)
    assert result["status"] == "unknown"
    assert "explicit_nonzero_ediffg_required" in result["blockers"]


def test_positive_ediffg_needs_adjacent_ionic_summaries(tmp_path):
    write_run(tmp_path)
    (tmp_path / "INCAR").write_text("EDIFF=1e-5\nEDIFFG=0.001\nIBRION=2\nNSW=100\n")
    block = OUTCAR.split("reached required")[0]
    footer = "FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\nfree energy TOTEN = "
    initial = block + footer + "-1.0 eV\n"
    last = block.replace("Iteration 1", "Iteration 2") + footer + "-1.0005 eV\n"
    def assess(body):
        (tmp_path / "OUTCAR").write_text(body + "reached required accuracy\n")
        return assess_monitor_convergence(_read_convergence(str(tmp_path), []))
    assert assess(initial + last)["status"] == "converged"
    assert assess(initial + last.replace("-1.0005", "-1.01"))["status"] == "not_converged"
    assert assess(initial + footer + "-1.0005 eV\n")["status"] != "converged"
    assert assess(initial + last.replace("Iteration 2", "Iteration 3"))["status"] != "converged"


def test_previous_force_is_not_the_final_force(tmp_path):
    write_run(tmp_path)
    (tmp_path / "OUTCAR").write_text(OUTCAR + "Iteration 2( 1)\naborting loop because EDIFF is reached\n")
    assert assess_monitor_convergence(_read_convergence(str(tmp_path), []))["status"] != "converged"
