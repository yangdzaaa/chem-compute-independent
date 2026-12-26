"""Prevent stale or contradictory Gaussian evidence from recommending a restart."""

import pytest
from chem_compute_gaussian.toolkit import (
    diagnose_failure,
    gate_gaussian_result,
    parse_gaussian_file,
    recovery_plan,
    render_recovery_input,
)

DONE = "SCF Done: E(RHF) = -75.0 A.U.\nNormal termination of Gaussian 16\n"


@pytest.mark.parametrize("tail", ["", "  \n", "#p hf/sto-3g\n", " --Link1--\n", "Frequencies -- 55.0\n"])
def test_missing_termination_never_yields_a_clean_recovery(tail, tmp_path):
    log = tmp_path / "water.log"
    text = DONE + tail if tail.lstrip().startswith(("--", "#")) else tail
    log.write_text(text)
    for args in ({"path": str(log)}, {"log_text": text}, {"text": text}):
        assert diagnose_failure(args)["failure_class"] == "partial_log"
        plan = recovery_plan(args)
        assert plan["options"][0]["action"] == "check_scheduler_and_log_completeness"
        assert not plan["gaussian_normal_termination"]
        assert not any(row["route_patch"] for row in plan["options"])
    assert gate_gaussian_result("single_point", {"log_text": text})["status"] == "BLOCK"


def test_failure_class_cannot_override_source_even_when_the_log_is_empty(tmp_path):
    log = tmp_path / "failed.log"
    log.write_text("Entering Gaussian System\n(Enter /g16/l101.exe)\n Symbolic Z-matrix:\n")
    path = tmp_path / "scf.gjf"
    recovery = dict(output_path=str(path), charge=0, multiplicity=2,
                    coordinates="H 0.0 0.0 0.0", route="#p HF/STO-3G")
    for source in (dict(path=str(log)), dict(log_text="")):
        args = dict(source, failure_class="scf_convergence")
        plan = recovery_plan(args)
        assert plan["status"] == "BLOCK" and plan["options"] == []
        assert plan["failure_class"] == "partial_log"
        assert plan["requested_failure_class"] == "scf_convergence"
        assert "gaussian_recovery_failure_class_conflict" in plan["blockers"]
        assert render_recovery_input({**args, **recovery})["status"] == "BLOCK"
        assert not path.exists()
    assert recovery_plan(dict(failure_class="scf_convergence"))["options"][0]["action"] == "add_scf_xqc"
    for args in (dict(path=str(log), log_text="Convergence failure"), dict(log_text="", text=DONE)):
        plan = recovery_plan(args)
        assert plan["status"] == "BLOCK" and plan["options"] == []
        assert "gaussian_recovery_ambiguous_log" in plan["blockers"]
        assert diagnose_failure(args)["status"] == "BLOCK"


@pytest.mark.parametrize("trailing", ["SCF Done: E(RHF) = -70.0 A.U.\n", "Error termination\n"])
def test_invalidated_termination_marker_not_reported_as_clean_termination(tmp_path, trailing):
    log = tmp_path / "water.log"
    log.write_text(DONE + trailing)
    arg = dict(path=str(log), use_cclib=False, max_bytes=128)
    parsed = parse_gaussian_file(arg)
    assert parsed["parsed"]["normal_termination"] is True
    assert parsed["gaussian_normal_termination"] is False
    gate = gate_gaussian_result("single_point", arg)
    assert gate["status"] == "BLOCK" and gate["gaussian_normal_termination"] is False


@pytest.mark.parametrize("bad", [
    dict(normal_termination="false"), dict(last_scf_energy_hartree=True),
    dict(last_scf_energy_hartree="unknown"), dict(last_scf_energy_hartree=float("nan")),
    dict(source_unchanged=False), dict(failure_class="partial_log"),
])
def test_untrusted_incomplete_parsed_summary_is_blocked(bad):
    parsed = {"normal_termination": True, "last_scf_energy_hartree": -75.0, **bad}
    assert gate_gaussian_result("single_point", {"parsed": parsed})["status"] == "BLOCK"


@pytest.mark.parametrize("bad", [
    dict(frequency_count=-1), dict(imaginary_frequency_count=None),
    dict(imaginary_frequency_count=False), dict(imaginary_frequency_count=0.1),
    dict(stationary_point_found="false"), dict(optimization_completed=1),
])
def test_unknown_imaginary_mode_count_is_not_zero(bad):
    parsed = {"normal_termination": True, "last_scf_energy_hartree": -75.0,
              "optimization_completed": True, "stationary_point_found": True,
              "frequency_count": 3, "imaginary_frequency_count": 0, **bad}
    assert gate_gaussian_result("minimum", {"parsed": parsed})["status"] == "BLOCK"
