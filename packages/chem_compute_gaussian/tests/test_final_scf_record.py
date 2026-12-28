from hashlib import sha256

import pytest
from chem_compute_core.contracts import ArtifactReceipt, ArtifactRole, GateStatus
from chem_compute_gaussian.parse import parse_gaussian_log_fixture
from chem_compute_gaussian.toolkit import (
    GaussianLogScanner,
    audit_input_text,
    gate_gaussian_result,
    parse_gaussian_file,
    parse_gaussian_text,
)

PREFIX = "#p HF/STO-3G SP\n-----\n SCF Done: E(RHF) = -1.1 A.U.\n"
NORMAL = " Normal termination of Gaussian 16\n"
INVALID = ["NaN", "Infinity", "*****", "", "-1.2junk", "-1.2D+03junk"]


def _scf(token):
    return f" SCF Done: E(RHF) = {token} A.U.\n"


@pytest.mark.parametrize(("label", "level"), [
    ("EUMP2", "MP2"), ("E3 = -0.1 EROMP3", "MP3"),
    ("E4(SDTQ) = -0.1 UMP4(SDTQ)", "MP4(SDTQ)"), ("CCSD(T)", "CCSD(T)"),
])
@pytest.mark.parametrize("bad", ["********", "-1.4D+999", "-1.4junk", ""])
def test_damaged_final_correlated_total_cannot_reuse_an_earlier_value(label, level, bad):
    base = PREFIX + f" CCSD = -1.2\n {label} = -1.3\n {label} = {bad}\n"
    parsed = parse_gaussian_text(base + NORMAL)
    assert parsed["last_scf_energy_hartree"] == -1.1
    evidence = parsed["printed_electronic"]
    assert evidence["correlated_total_hartree"] == {"CCSD": -1.2}
    assert level not in evidence["correlated_total_labels"]
    repaired = parse_gaussian_text(base + f" {label} = -1.5D+00\n" + NORMAL)
    assert repaired["printed_electronic"]["correlated_total_hartree"][level] == -1.5


def test_gaussian_title_cannot_select_checkpoint_geometry_or_skip_charge():
    text = "#p HF/STO-3G\n SP\n\n# Geom=AllCheck CCSD(T)\n\nH 0.0 0.0 0.0\n\n"
    audit = audit_input_text({"text": text})
    assert not audit["checkpoint_geometry"]
    assert len(audit["route_lines"]) == 1
    assert "charge_multiplicity_missing" in audit["blockers"]


def test_streamed_energy_invalidates_the_same_level_across_blocks():
    from chem_compute_gaussian.log_progress import advance
    from chem_compute_gaussian.scientific_reader import read_scientific

    first = (PREFIX.replace("HF", "MP2") + " EUMP2 = -1.3\n").encode()
    last = (" EUMP2 = *****\n" + NORMAL).encode()
    assert advance(advance({}, first), last)["progress"]["correlated_total_hartree"] == {}
    with pytest.raises(ValueError, match="requested_gaussian_total_unavailable"):
        read_scientific("sample.log", b"", summary_level="MP2", review_blocks=[first, last])
    assert read_scientific("sample.log", b"", summary_level="SCF",
                           review_blocks=[first, last])["energy_hartree"] == -1.1
    with pytest.raises(ValueError, match="summary_level_required"):
        read_scientific("sample.log", b"", review_stream=True)


@pytest.mark.parametrize("line", [" G4(0 K)= ****", " G4(0 K)= -1D+999",
                                  " G4 Enthalpy= **** G4 Free Energy= -1.4"])
def test_partial_composite_repeat_does_not_inherit_old_thermochemistry(line):
    block = (" Temperature= 298.15 Pressure= 1.0\n G4(0 K)= -1.2 G4 Energy= -1.3\n"
             " G4 Enthalpy= -1.3 G4 Free Energy= -1.4\n")
    parsed = parse_gaussian_text(PREFIX + block + NORMAL)
    assert parsed["printed_electronic"]["composite_totals"]["G4"]["gibbs_hartree"] == -1.4
    parsed = parse_gaussian_text(PREFIX + block + line + "\n" + NORMAL)
    assert parsed["printed_electronic"]["composite_totals"] == {}
    assert parsed["last_scf_energy_hartree"] == -1.1


@pytest.mark.parametrize("trailing", [
    _scf("-2.0"), " Frequencies --  200.0\n", " EUMP2 = -1.3\n",
    " Standard orientation:\n", " Input orientation:\n", " Optimization completed.\n",
    " Center     Atomic                   Forces (Hartrees/Bohr)\n",
])
def test_appended_results_need_a_new_completed_step(trailing):
    from chem_compute_gaussian.log_progress import advance

    text = PREFIX + NORMAL + trailing
    live = advance(advance({}, (PREFIX + NORMAL).encode()), trailing.encode())
    assert live["progress"]["reason"] == "ambiguous_restart_after_termination"
    scanner = GaussianLogScanner()
    scanner.consume(PREFIX + NORMAL)
    scanner.consume(trailing)
    for parsed in (parse_gaussian_text(text), scanner.result()):
        result = gate_gaussian_result("single_point", {"parsed": parsed})
        assert "ambiguous_restart_after_termination" in result["blockers"]
    assert _fixture_parse(text).parser_quality_gate.status == GateStatus.BLOCKED
    assert gate_gaussian_result("single_point", {"log_text": text + PREFIX + NORMAL})["status"] == "PASS"


def test_hpmodes_precision_repeat_does_not_duplicate_vibrations_across_buffers(tmp_path):
    # Gaussian 16 A.03 prints the high-precision displacements before its standard table.
    from chem_compute_gaussian.log_progress import advance

    hp = "       Frequencies ---  2169.8418 4141.3174 4392.4494\n"
    standard = " Frequencies --   2169.8418   4141.3174   4392.4494\n"
    log = tmp_path / "hp.log"
    log.write_text(PREFIX + hp + " padding\n" * 20 + standard + NORMAL)
    result = parse_gaussian_file({"path": str(log), "use_cclib": False, "max_bytes": 128})["parsed"]
    assert result["invalid_frequency_count"] == 0
    assert result["frequencies_cm1"] == [2169.8418, 4141.3174, 4392.4494]
    assert advance(advance({}, hp.encode()), standard.encode())["progress"]["frequency_count"] == 3
    assert parse_gaussian_text(PREFIX + hp + NORMAL)["frequency_count"] == 0


def _fixture_parse(text):
    artifact = ArtifactReceipt(
        artifact_id="artifact.final-scf",
        uri="fixture://final-scf.log",
        sha256=sha256(text.encode()).hexdigest(),
        byte_size=len(text.encode()),
        media_type="text/plain",
        role=ArtifactRole.RAW_OUTPUT,
        producing_run_id="run.final-scf",
    )
    return parse_gaussian_log_fixture(task_id="task.final-scf", artifact=artifact, text=text)


@pytest.mark.parametrize("token", INVALID)
def test_invalid_final_scf_cannot_borrow_previous_energy_in_public_parser_or_project_gate(token):
    text = PREFIX + _scf(token) + NORMAL
    parsed = parse_gaussian_text(text)
    fixture = _fixture_parse(text)

    for data in (parsed, fixture.parsed_result.data):
        assert data["normal_termination"] is True
        assert data["last_scf_energy_hartree"] is None
        gate = gate_gaussian_result("single_point", {"parsed": data})
        assert gate["status"] == "BLOCK"
        assert "scf_energy_missing" in gate["blockers"]
    assert fixture.parser_quality_gate.status == GateStatus.BLOCKED
    assert "scf_energy_missing" in fixture.parser_quality_gate.blockers


@pytest.mark.parametrize("token", INVALID)
def test_invalid_final_scf_clears_energy_from_previous_consume_buffer(token):
    scanner = GaussianLogScanner()
    scanner.consume(PREFIX)
    assert scanner.result()["last_scf_energy_hartree"] == -1.1
    scanner.consume(_scf(token) + NORMAL)

    parsed = scanner.result()
    assert parsed["last_scf_energy_hartree"] is None
    assert gate_gaussian_result("single_point", {"parsed": parsed})["status"] == "BLOCK"


@pytest.mark.parametrize("token", INVALID)
@pytest.mark.parametrize("buffer", [128, 257, 4_000_000])
def test_file_parser_does_not_fall_back_across_buffer_sizes(tmp_path, token, buffer):
    path = tmp_path / "final-scf.log"
    path.write_text(PREFIX + " padding\n" * 100 + _scf(token) + NORMAL)
    payload = parse_gaussian_file({"path": str(path), "max_bytes": buffer, "use_cclib": False})

    assert payload["parsed"]["source_unchanged"] is True
    assert payload["parsed"]["truncated"] is False
    assert payload["parsed"]["last_scf_energy_hartree"] is None
    assert gate_gaussian_result("single_point", payload)["status"] == "BLOCK"


@pytest.mark.parametrize("token", INVALID)
def test_later_valid_scf_restores_final_energy_after_invalid_record(token):
    text = PREFIX + _scf(token) + _scf("-2.5D+00") + NORMAL
    scanner = GaussianLogScanner()
    scanner.consume(PREFIX)
    scanner.consume(_scf(token))
    scanner.consume(_scf("-2.5D+00") + NORMAL)
    fixture = _fixture_parse(text)

    for parsed in (parse_gaussian_text(text), scanner.result(), fixture.parsed_result.data):
        assert parsed["last_scf_energy_hartree"] == -2.5
        assert gate_gaussian_result("single_point", {"parsed": parsed})["status"] == "PASS"
    assert fixture.parser_quality_gate.status == GateStatus.PASS


@pytest.mark.parametrize("token", ["0.0", "-1.234567D+02", "-1.234567d+02", "+1.2E-03"])
def test_normal_scf_formats_keep_finite_final_values(token):
    text = PREFIX + _scf(token) + NORMAL
    expected = float(token.replace("D", "E").replace("d", "e"))
    parsed = parse_gaussian_text(text)
    fixture = _fixture_parse(text)

    assert parsed["last_scf_energy_hartree"] == expected
    assert fixture.parsed_result.data["last_scf_energy_hartree"] == expected
    assert fixture.parser_quality_gate.status == GateStatus.PASS


@pytest.mark.parametrize("entry", ["text", "fixture", "consume"])
def test_numeric_overflow_keeps_existing_exception_contract(entry):
    text = PREFIX + _scf("-1.0D+999") + NORMAL
    with pytest.raises(ValueError, match="gaussian_nonfinite_number"):
        if entry == "text":
            parse_gaussian_text(text)
        elif entry == "fixture":
            _fixture_parse(text)
        else:
            scanner = GaussianLogScanner()
            scanner.consume(PREFIX)
            scanner.consume(_scf("-1.0D+999") + NORMAL)
