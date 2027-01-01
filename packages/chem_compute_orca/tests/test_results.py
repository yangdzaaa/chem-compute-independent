from __future__ import annotations

import io
import json
from datetime import timedelta
from hashlib import sha256
from types import SimpleNamespace

import pytest
from chem_compute_orca.inputs import audit_input
from chem_compute_orca.results import assess_output, current_segment, input_binding, parse_output
from chem_compute_orca.scientific_reader import read_scientific


def test_rotational_symmetry_uses_printed_choice_and_not_alternative_entropy_rows():
    def summary(*rows):
        blocks = [
            b"FINAL SINGLE POINT ENERGY -74.965901192193\n"
            b"Point Group:  Cs, Symmetry Number:   1\nTHERMOCHEMISTRY AT 298.15K\n",
            b"Temperature ... 298.15 K\nPressure ... 1.00 atm\n",
            *(f"Point Group:  C2v, Symmetry Number:   {value}  \n".encode() for value in rows),
            b"| sn= 1 | S(rot)= 0.00572558 Eh |\n| sn=12 | S(rot)= 0.00338 Eh |\n",
            b"Total Enthalpy ... -74.93774765 Eh\nFinal Gibbs free energy ... -74.95926288 Eh\n",
            b"****ORCA TERMINATED NORMALLY****\n",
        ]
        result = read_scientific(
            "water.out", b"", summary_level="FINAL", summary_evidence=True, review_blocks=blocks
        )
        return result["evidence"]["thermochemistry"]

    assert summary(2)["rotational_symmetry_number"] == 2
    assert "rotational_symmetry_number" not in summary()
    for invalid in ("?", "0", "1", "2.5"):
        result = summary(2, invalid)
        assert result["status"] == "partial"
        assert "rotational_symmetry_number" not in result
        assert result["sum_electronic_thermal_gibbs_hartree"] == -74.95926288

# Synthetic format witnesses, not real software execution evidence.
OUTPUT = """Program Version 6.1.0
FINAL SINGLE POINT ENERGY -75.123456
THE OPTIMIZATION HAS CONVERGED
VIBRATIONAL FREQUENCIES
-----------------------

Scaling factor for frequencies = 1.000000000

 0: 0.00 cm**-1
 1: 0.00 cm**-1
 2: 0.00 cm**-1
 3: 0.00 cm**-1
 4: 0.00 cm**-1
 5: 0.00 cm**-1
 6: 1000.00 cm**-1
 7: 2000.00 cm**-1
 8: 3000.00 cm**-1
NORMAL MODES
IR SPECTRUM
-----------

Mode   freq       eps      Int      T**2         TX        TY        TZ
      cm**-1   L/(mol*cm) km/mol    a.u.
---------------------------------------------------------------------
 6: 1000.00 0.0001 42.0 0.1 ( 0.0 0.0 0.0 )
 7: 2000.00 0.0000 0.0 0.0 ( 0.0 0.0 0.0 )
 8: 3000.00 0.0002 84.0 0.2 ( 0.0 0.0 0.0 )

****ORCA TERMINATED NORMALLY****
"""


def parse(tmp_path, text):
    path = tmp_path / "water.out"
    path.write_text(text)
    return parse_output(path, use_cclib=False)


def test_printed_scale_is_local_to_last_frequency_table_and_not_assumed():
    from chem_compute_orca.results import printed_vibrations

    header = "Scaling factor for frequencies = 1.000000000"
    for replacement in ("", header + "\nScaling factor for frequencies = 0.97", header + "?"):
        tables = OUTPUT + OUTPUT.replace(header, replacement)
        assert "printed_frequency_scale_factor" not in printed_vibrations(tables)


def test_cclib_missing_convergence_and_excitation_values_are_not_json_nan(tmp_path, monkeypatch):
    from chem_compute_orca import results

    def missing_first_change(_segment):
        return {"status": "ok", "data": {
            "geovalues": [[float("nan"), 0.0002]],
            "etenergies": [float("inf")],
        }}

    monkeypatch.setattr(results, "_cclib", missing_first_change)
    path = tmp_path / "ts.out"
    path.write_text(OUTPUT)
    parsed = parse_output(path)
    assert parsed["cclib"]["data"]["geovalues"] == [[None, 0.0002]]
    json.dumps(parsed, allow_nan=False)
    check = assess_output(parsed, {"excited_states_requested": True})
    assert "orca_excitation_energy_invalid" in check["blockers"]


@pytest.mark.parametrize("bad", ["NaN", "*****", "1.2junk", "1D+999", ""])
def test_bad_final_energy_cannot_reuse_earlier_step(tmp_path, bad):
    from chem_compute_orca.results import single_point_reference

    text = OUTPUT.replace("THE OPTIMIZATION", f"FINAL SINGLE POINT ENERGY {bad}\nTHE OPTIMIZATION")
    parsed = parse(tmp_path, text)
    assert parsed["last_scf_energy_hartree"] is None
    assert "orca_final_energy_missing" in assess_output(parsed, {})["blockers"]
    with pytest.raises(ValueError):
        single_point_reference(text)


@pytest.mark.parametrize("tail", [
    "FINAL SINGLE POINT ENERGY -60.0", "CARTESIAN COORDINATES (ANGSTROEM)",
    "CARTESIAN GRADIENT", "THE OPTIMIZATION HAS CONVERGED",
])
def test_native_qualification_and_progress_reject_ambiguous_appended_results(tmp_path, tail):
    from chem_compute_orca.log_progress import advance
    from chem_compute_orca.project_engine import OrcaProjectEngine

    text = OUTPUT + tail + "\n"
    live = advance(advance({}, OUTPUT.encode()), (tail + "\n").encode())
    assert live["progress"]["reason"] == "ambiguous_restart_after_termination"
    assert "ambiguous_restart_after_termination" in assess_output(parse(tmp_path, text), {})["blockers"]
    assert assess_output(parse(tmp_path, text + OUTPUT), {})["status"] == "pass"
    progress = OrcaProjectEngine(None).progress(
        [{"name": "input.out", "status": "observed", "text": text}], {}
    )
    assert progress["phase"] == "error"


def test_fortran_exponents_in_progress_and_printed_quantities(tmp_path):
    from chem_compute_orca.log_progress import advance

    text = OUTPUT.replace("1000.00", "-1d3").replace("42.0", "4.2D1")
    text = text.replace("FINAL SINGLE", "Expectation value of <S**2> : 7.5d-1\nFINAL SINGLE")
    parsed = parse(tmp_path, text)
    assert parsed["printed_electronic"]["s2"] == 0.75
    assert parsed["vibrations"]["vibirs"] == [42, 0, 84]
    geometry = "Geometry convergence\n" + "".join(
        f"{key} 1d-3 2d-3 YES\n" for key in ("RMS gradient", "MAX gradient", "RMS step", "MAX step")
    )
    progress = advance({}, (geometry + text).encode())["progress"]
    assert progress["imaginary_count"] == 1
    assert progress["max_gradient_ratio_trend"] == [0.5]


def test_duplicate_final_frequency_tables_do_not_qualify_a_minimum(tmp_path):
    expected = {"frequency_requested": True}
    initial = "VIBRATIONAL FREQUENCIES\n0: -120.00 cm**-1\nNORMAL MODES\n"
    assert assess_output(parse(tmp_path, initial + OUTPUT), expected)["status"] == "pass"
    duplicate = OUTPUT.replace("VIBRATIONAL FREQUENCIES", initial + "VIBRATIONAL FREQUENCIES")
    assert "ambiguous_orca_vibration_blocks" in assess_output(parse(tmp_path, duplicate), expected)["blockers"]


def test_ts_mode_identity_and_follow_up(tmp_path):
    expected = audit_input("! OptTS Freq\n* xyz 0 1\nHe 0 0 0\n*")
    assert expected["optimization_requested"]
    for n in range(3):
        text = OUTPUT
        for i in range(n):
            text = text.replace(f"{6 + i}: {1 + i}000", f"{6 + i}: -{1 + i}000")
        result = assess_output(parse(tmp_path, text), expected)
        assert (result["status"] == "pass") == (n == 1)
        assert result["follow_up"] and not result["scientifically_qualified"]


def test_spin_and_mayer_are_local_to_last_job(tmp_path):
    text = OUTPUT.replace(
        "FINAL SINGLE",
        "Expectation value of <S**2> : 0.80\n"
        "Mayer bond orders larger than 0.1\n B( 0-Fe, 1-N ) : 0.35 B( 0-Fe, 2-O ) : 0.5\nFINAL SINGLE",
    )
    parsed = parse(tmp_path, text)
    assert parsed["printed_electronic"]["mayer"]["pairs"][1] == {"atoms": [0, 2], "order": 0.5}
    spin = assess_output(parsed, {"multiplicity": 2})["spin_diagnostics"]
    assert spin["expected_s2"] == 0.75 and spin["observed_s2"] == 0.80
    assert not parse(tmp_path, text + OUTPUT)["printed_electronic"]


def test_requested_results_cannot_pass_on_final_energy_alone(tmp_path):
    expected = audit_input(
        "! NMR IRC Opt\n%geom Scan B 0 1 = 1, 2, 3 end end\n"
        "%tddft nroots 2 end\n* xyz 0 1\nH 0 0 0\nH 0 0 1\n*"
    )
    parsed = parse(tmp_path, OUTPUT)
    assert set(assess_output(parsed, expected)["blockers"]) == {
        "orca_excited_states_incomplete",
        "orca_nmr_shielding_missing",
        "orca_scan_point_convergence_unverified",
        "orca_irc_convergence_unverified",
    }
    parsed["cclib"]["data"] = {"etenergies": [12345, 14000], "nmrtensors": {"0": {"isotropic": 1}}}
    assert assess_output(parsed, expected)["blockers"] == [
        "orca_irc_convergence_unverified",
        "orca_scan_point_convergence_unverified",
    ]


def test_printed_ir_mode_identity_units_and_explicit_zero(tmp_path):
    parsed = parse(tmp_path, OUTPUT)
    assert parsed["vibrations"]["vibirs"] == [42.0, 0.0, 84.0]
    assert parsed["last_scf_energy_hartree"] == -75.123456

    assert parsed["scan_points"] == []
    assert len(parsed["ir_spectrum"]["points"]) == 1001
    assert [stick["mode_index"] for stick in parsed["ir_spectrum"]["sticks"]] == [6, 7, 8]
    assert (
        assess_output(parsed, {"optimization_requested": True, "frequency_requested": True})[
            "status"
        ]
        == "pass"
    )


def test_missing_ir_rows_do_not_become_zero_or_a_complete_spectrum(tmp_path):
    parsed = parse(tmp_path, OUTPUT.replace(" 7: 2000.00 0.0000 0.0 0.0 ( 0.0 0.0 0.0 )\n", ""))
    assert "vibirs" not in parsed["vibrations"]
    assert parsed["ir_spectrum"]["status"] == "unavailable"
    assert (
        "orca_paired_ir_intensities_missing"
        in assess_output(parsed, {"frequency_requested": True})["blockers"]
    )


@pytest.mark.parametrize("bad", ["*****", "NaN", "1d999"])
def test_broken_frequency_does_not_silently_reduce_mode_count(tmp_path, bad):
    parsed = parse(tmp_path, OUTPUT.replace("2000.00 cm**-1", bad + " cm**-1"))
    assert assess_output(parsed, {"frequency_requested": True})["status"] == "blocked"
    assert parsed["ir_spectrum"]["status"] == "unavailable"


@pytest.mark.parametrize("bad", ["0.35D+***", "0.35abc", "1e999", "****", ""])
def test_mayer_table_does_not_return_partial_or_truncated_pairs(tmp_path, bad):
    text = OUTPUT.replace(
        "FINAL SINGLE",
        "Expectation value of <S**2> : 0.80\nMayer bond orders larger than 0.1\n"
        f" B( 0-Fe, 1-N ) : {bad} B( 0-Fe, 2-O ) : 0.5\nFINAL SINGLE",
    )
    electronic = parse(tmp_path, text)["printed_electronic"]
    assert electronic["s2"] == 0.8
    assert "mayer" not in electronic
    assert electronic["mayer_reason"] == "orca_invalid_mayer_row"


@pytest.mark.parametrize("substitution, extra", [
    ("9-H", ""), ("2-O", ""), ("2-H", "2 H  ..."), ("2-H", "***"), ("2-H", "")
])
def test_mayer_bonds_match_the_current_population_table(tmp_path, substitution, extra):
    population = (
        "  ATOM       NA         ZA         QA         VA         BVA        FA\n"
        "  0 O      8.3305     8.0000    -0.3305     1.9284     1.9284     0.0000\n"
        "  1 H      0.8347     1.0000     0.1653     0.9727     0.9727     0.0000\n"
        "  2 H      0.8347     1.0000     0.1653     0.9727     0.9727     0.0000\n\n"
        "  Mayer bond orders larger than 0.100000\n"
    )
    text = (
        population.replace("2 H", "2 O") + "B( 0-O, 2-O ) : 0.1\n\n"
        + population.replace("\n\n", f"\n{extra}\n")
        + f"B( 0-O, 1-H ) : 0.9642 B( 0-O, {substitution} ) : 0.9642\n"
        "FINAL SINGLE POINT ENERGY -75.0\n****ORCA TERMINATED NORMALLY****\n"
    )
    parsed = parse(tmp_path, text)
    summary = read_scientific("water.out", text.encode(), summary_level="FINAL")
    streamed = read_scientific("water.out", b"", summary_level="FINAL", review_blocks=text.encode().splitlines(True))
    assert summary["energy_hartree"] == streamed["energy_hartree"] == -75.0
    electronic = parsed["printed_electronic"]
    assert electronic == summary["printed_electronic"] == streamed["printed_electronic"]
    if substitution == "2-H" and not extra:
        assert electronic["mayer"]["pairs"] == [
            {"atoms": [0, 1], "order": 0.9642}, {"atoms": [0, 2], "order": 0.9642}
        ]
    else:
        assert electronic == {"mayer_reason": "orca_invalid_mayer_row"}


def test_mayer_without_population_table_still_requires_consistent_labels(tmp_path):
    text = "Mayer bond orders larger than 0.1\n B( 0-Fe, 1-N ) : 0.4 B( 0-Co, 2-N ) : 0.5\n"
    assert parse(tmp_path, text)["printed_electronic"] == {"mayer_reason": "orca_invalid_mayer_row"}


@pytest.mark.parametrize("row", [" 6: na 0.0001 7.29\n 6: 1000.00 0.0001 42.0",
                                 " 6: 1000.00 0.0001 4_2.0", " 6: 1000.00 0.0001 4e999"])
def test_invalid_ir_row_keeps_frequencies_without_a_spectrum(tmp_path, row):
    parsed = parse(tmp_path, OUTPUT.replace(" 6: 1000.00 0.0001 42.0", row))
    assert parsed["vibrations"]["vibfreqs"] == [1000, 2000, 3000]
    assert parsed["ir_spectrum"]["status"] == "unavailable"
    assert "vibirs" not in parsed["vibrations"]


@pytest.mark.parametrize("bad", ["-75.2D+***", "*****", "-75.2 eV", ""])
def test_correlated_summary_rejects_broken_repeated_total_but_keeps_final(bad):
    from chem_compute_orca.scientific_reader import _accepted_energy

    segment = ("MP2 TOTAL ENERGY ... -75.2 Eh\n"
               f"MP2 TOTAL ENERGY ... {bad}\n"
               "FINAL SINGLE POINT ENERGY -75.2\n****ORCA TERMINATED NORMALLY****\n")
    assert _accepted_energy(segment, "FINAL", "MP2")[0] == -75.2
    with pytest.raises(ValueError, match="orca_correlated_energy_evidence_invalid"):
        _accepted_energy(segment, "MP2", "MP2")


def test_orca_result_preserves_final_energy_scope_and_stationary_mode_counts(tmp_path):
    parsed = parse(tmp_path, OUTPUT.replace("6: 1000.00", "6: -1000.00"))
    assert parsed["energy_selection"] == {
        "kind": "final_electronic", "unit": "hartree", "label": "FINAL SINGLE POINT ENERGY",
    }
    assert (parsed["frequency_count"], parsed["imaginary_frequency_count"]) == (3, 1)
    missing = parse(tmp_path, "Program Version 6.1.0\n")
    for key in ("energy_selection", "frequency_count", "imaginary_frequency_count"):
        assert key not in missing
    initial = parse(tmp_path, OUTPUT.replace("****ORCA", "THE OPTIMIZATION HAS CONVERGED\n****ORCA"))
    assert initial["initial_frequencies_only"]
    assert "frequency_count" not in initial


@pytest.mark.parametrize(("replacement", "cclib_freqs", "expected"), [
    ("4_2.0", [1000, 2000, 3000], None),
    ("42.0", [3000, 2000, 1000], None),
    ("42.0", [1000, 2000, 3000], [42.0, 0, 84.0]),
])
def test_cclib_cannot_reintroduce_unverified_ir_sticks(
    tmp_path, monkeypatch, replacement, cclib_freqs, expected,
):
    from chem_compute_orca import results, scientific_reader

    def read(_segment):
        return {"status": "ok", "data": {
            "vibfreqs": cclib_freqs, "vibirs": [0.0] * 3, "atomnos": [8, 1, 1],
        }}

    monkeypatch.setattr(results, "_cclib", read)
    monkeypatch.setattr(scientific_reader, "_cclib", read)
    path = tmp_path / "water.out"
    path.write_text(OUTPUT.replace("42.0 0.1", replacement + " 0.1"))
    project = parse_output(path)["cclib"]["data"]
    imported = scientific_reader.read_scientific(path.name, path.read_bytes())["data"]
    for data in (project, imported):
        assert data.get("vibirs") == expected
        assert data["vibfreqs"] == cclib_freqs
        assert data["atomnos"] == [8, 1, 1]
        if expected is None:
            assert data["ir_intensity_unavailable_reason"] in {
                "ir_intensity_row_incomplete", "ir_frequency_mode_mapping_mismatch",
            }


def test_duplicate_ir_rows_do_not_overwrite_modes(tmp_path):
    text = OUTPUT.replace("****ORCA", " 6: 1000.00 0.0001 135.0 0.1 ( 0.0 0.0 0.0 )\n****ORCA")
    parsed = parse(tmp_path, text)
    assert parsed["vibrations"]["vibfreqs"] == [1000, 2000, 3000]
    assert parsed["ir_spectrum"]["status"] == "unavailable"


def test_chunked_review_does_not_erase_malformed_ir_duplicates():
    with pytest.raises(ValueError, match="summary_level_required"):
        read_scientific("test.out", b"", review_stream=True)
    single_point = OUTPUT.replace("THE OPTIMIZATION HAS CONVERGED\n", "")
    text = single_point.replace(" 6: 1000.00 0.0001", " 6: ***\n 6: 1000.00 0.0001")
    result = read_scientific("test.out", b"", review_blocks=text.encode().splitlines(keepends=True),
                             summary_level="FINAL", summary_evidence=True)
    vibr = result["evidence"]["vibrations"]
    assert vibr["ir_reason"] == "orca_duplicate_ir_mode"
    assert "ir_intensities_km_mol" not in vibr


def test_frequency_index_gap_cannot_hide_a_missing_mode(tmp_path):
    text = "\n".join(line for line in OUTPUT.splitlines() if not line.startswith(" 7:"))
    parsed = parse(tmp_path, text)
    assert assess_output(parsed, {"frequency_requested": True})["status"] == "blocked"
    assert parsed["ir_spectrum"]["status"] == "unavailable"


def test_ir_mode_after_truncated_frequency_list_cannot_complete_the_spectrum(tmp_path):
    parsed = parse(tmp_path, OUTPUT.replace(" 8: 3000.00 cm**-1\n", ""))
    assert parsed["vibrations"]["vibfreqs"] == [1000, 2000]
    assert parsed["vibrations"]["reason"] == "ir_frequency_mode_mapping_mismatch"
    assert parsed["ir_spectrum"]["status"] == "unavailable"
    assert assess_output(parsed, {"frequency_requested": True})["status"] == "blocked"


@pytest.mark.parametrize("bad", ["NaN", "1.23junk", "", "*****", "1D999"])
def test_invalid_endpoint_spin_never_selects_an_earlier_geometry(tmp_path, bad):
    text = f"Expectation value of <S**2> : 0.75\nExpectation value of <S**2> : {bad}\n" + OUTPUT
    parsed = parse(tmp_path, text)
    spin = assess_output(parsed, {"multiplicity": 2})["spin_diagnostics"]
    assert spin == {"expected_s2": 0.75, "observed_s2": None, "deviation": None}


@pytest.mark.parametrize("prior", ["", "THE OPTIMIZATION HAS CONVERGED\n"])
def test_maxiter_is_normal_termination_but_never_an_independent_total(tmp_path, prior):
    from chem_compute_orca.log_progress import advance
    from chem_compute_orca.project_engine import OrcaProjectEngine
    from chem_compute_orca.results import single_point_reference
    from chem_compute_orca.scientific_reader import read_scientific

    # ORCA 6.1 can still return 0 after %geom MaxIter 1.
    text = (
        prior + "FINAL SINGLE POINT ENERGY -74.355082762473\n"
        "       The optimization did not converge but reached the maximum number of\n"
        "       optimization cycles.\n****ORCA TERMINATED NORMALLY****\n"
    )
    parsed = parse(tmp_path, text)
    assert parsed["normal_termination"] and parsed["last_scf_energy_hartree"] == -74.355082762473
    assert not parsed["optimization_converged"]
    assert assess_output(parsed, {})["blockers"] == ["orca_optimization_not_converged"]
    progress = advance({}, text.encode())["progress"]
    assert progress["termination"] == "normal" and progress["optimization_converged"] is False
    observed = OrcaProjectEngine(None).progress(
        [{"name": "input.out", "status": "observed", "text": text}], {}
    )
    assert observed["phase"] == "terminated" and not observed["optimization_convergence_observed"]
    with pytest.raises(ValueError, match="orca_optimization_not_converged"):
        single_point_reference(text)
    for blocks in (None, text.encode().splitlines(keepends=True)):
        with pytest.raises(ValueError, match="orca_optimization_not_converged"):
            read_scientific("oh.out", text.encode(), summary_level="FINAL", review_blocks=blocks)


def test_starting_hessian_is_not_stationary_point_evidence(tmp_path):
    from chem_compute_orca.scientific_reader import read_scientific

    text = OUTPUT.replace("THE OPTIMIZATION HAS CONVERGED\n", "").replace(
        "****ORCA", "THE OPTIMIZATION HAS CONVERGED\n"
        "FINAL ENERGY EVALUATION AT THE STATIONARY POINT\nFINAL SINGLE POINT ENERGY -76\n"
        "OPTIMIZATION RUN DONE\n****ORCA",
    )
    parsed = parse(tmp_path, text)
    assert parsed["vibrations"]["vibfreqs"] == [1000, 2000, 3000]
    expected = {"optimization_requested": True, "frequency_requested": True}
    assert "orca_stationary_frequencies_missing" in assess_output(parsed, expected)["blockers"]
    for blocks in (None, text.encode().splitlines(keepends=True)):
        summary = read_scientific(
            "water.out", text.encode(), summary_level="FINAL", review_blocks=blocks, summary_evidence=True,
        )
        assert summary["energy_hartree"] == -76
        assert summary["evidence"]["vibrations"]["reason"] == "orca_stationary_frequencies_missing"


@pytest.mark.parametrize("failure", ["ORCA TERMINATED ABNORMALLY", "SCF HAS NOT CONVERGED"])
def test_error_markers_apply_to_spectral_and_streaming_results(tmp_path, failure):
    from chem_compute_orca.scientific_reader import read_scientific

    text = OUTPUT.replace("THE OPTIMIZATION HAS CONVERGED", failure)
    assert "orca_error_termination" in assess_output(parse(tmp_path, text), {})["blockers"]
    with pytest.raises(ValueError, match="complete_orca_output_required"):
        read_scientific("water.out", text.encode(), spectral=True)
    with pytest.raises(ValueError, match="orca_unambiguous_uncorrected_single_point_required"):
        read_scientific("water.out", b"", review_blocks=[text.encode()], summary_level="FINAL")


def test_invalid_scan_total_cannot_be_confirmed_by_progress(tmp_path):
    from chem_compute_orca.log_progress import advance

    text = (
        "RELAXED SURFACE SCAN STEP 1\nFINAL SINGLE POINT ENERGY -10.0\n"
        "THE OPTIMIZATION HAS CONVERGED\nFINAL SINGLE POINT ENERGY *****\n"
        "****ORCA TERMINATED NORMALLY****\n"
    )
    assert parse(tmp_path, text)["scan_points"][0]["energy_hartree"] is None
    progress = advance({}, text.encode())["progress"]
    assert progress["scan_energy_count"] == 0 and "last_confirmed_scan_point" not in progress


def test_transition_dipole_square_is_not_km_per_mole(tmp_path):
    parsed = parse(tmp_path, OUTPUT.replace("Int", "T2").replace("km/mol", "a.u."))
    assert parsed["ir_spectrum"]["status"] == "unavailable"


def test_current_job_never_borrows_earlier_frequencies_or_termination(tmp_path):
    for marker in ("Program Version 6.1.0", "JOB NUMBER 2"):
        parsed = parse(tmp_path, OUTPUT + "\n" + marker + "\nFINAL SINGLE POINT ENERGY -75.0\n")
        assert parsed["current_segment"]["segment_index"] == 1
        assert not parsed["normal_termination"]
        assert not parsed["optimization_converged"]
        assert parsed["ir_spectrum"]["points"] == []


def test_current_segment_keeps_line_spans_and_digest_after_restart():
    first = "Program Version 6.1.0\r\nenergy\r\n****ORCA TERMINATED NORMALLY****\r\n"
    second = "JOB NUMBER 2\r\nenergy\r\npartial"
    for index, expected in enumerate((first, second)):
        segment, evidence = current_segment(first + second, index)
        assert segment == expected
        assert (evidence["start_line"], evidence["end_line"]) == (1 + index * 3, 3 + index * 3)
        assert evidence["segment_sha256"] == sha256(expected.encode()).hexdigest()


def test_output_integrity_and_minimum_checks_are_separate(tmp_path):
    parsed = parse(tmp_path, OUTPUT.replace("6: 1000.00", "6: -1000.00"))
    assert parsed["normal_termination"]
    quality = assess_output(parsed, {"frequency_requested": True})
    assert "orca_imaginary_frequencies_for_minimum" in quality["blockers"]
    assert not quality["scientifically_qualified"]


def test_cclib_elapsed_times_can_be_persisted_with_explicit_units(tmp_path, monkeypatch):
    import cclib.parser.orcaparser

    attributes = {
        "metadata": {
            "package_version": "5.0.1",
            "wall_time": [timedelta(seconds=3.5)],
            "cpu_time": [timedelta(seconds=7)],
        },
        "atomnos": [1, 1],
    }
    monkeypatch.setattr(
        cclib.parser.orcaparser,
        "ORCA",
        lambda *args, **kwargs: SimpleNamespace(
            parse=lambda: SimpleNamespace(getattributes=lambda **kwargs: attributes)
        ),
    )
    path = tmp_path / "h2.out"
    path.write_text(OUTPUT)
    parsed = parse_output(path)
    json.dumps(parsed, allow_nan=False)
    assert parsed["cclib"]["metadata"]["wall_time_seconds"] == [3.5]
    assert parsed["cclib"]["metadata"]["cpu_time_seconds"] == [7.0]


def test_orca611_lean_scf_final_convergence_does_not_require_legacy_banner():
    from chem_compute_orca.cclib_reader import Orca611Reader

    parser = Orca611Reader(io.StringIO(""))
    parser.before_parsing()
    parser.extract(iter(()), "                                      ORCA LEAN-SCF\n")
    final = iter(
        [
            "  Last Energy change         ...    2.0281e-09  Tolerance :   1.0000e-08\n",
            "  Last MAX-Density change    ...    1.5600e-05  Tolerance :   1.0000e-07\n",
            "  Last RMS-Density change    ...    6.7674e-06  Tolerance :   5.0000e-09\n",
        ]
    )
    parser.scftargets = []
    parser._append_scfvalues_scftargets(final, "SCF CONVERGENCE")
    assert parser.scfvalues == [[[2.0281e-9, 1.56e-5, 6.7674e-6]]]
    assert parser.scftargets == [[1.0e-8, 1.0e-7, 5.0e-9]]


def test_orca611_orbital_footnote_is_not_parsed_as_an_orbital():
    from chem_compute_orca.cclib_reader import reader_text

    rows = "  0   2.0000  -20.0  -544.2\n  1   0.0000  0.5  13.6\n"
    text = rows + "*Only the first 10 virtual orbitals were printed.\n"
    assert reader_text(text) == rows + "\n"


def test_orca611_dipole_metadata_keeps_the_complete_cartesian_table():
    from chem_compute_orca.cclib_reader import reader_text

    table = "  X    Y    Z\nElectronic contribution: 0 0 0\nNuclear contribution: 1 0 0\n---\nTotal Dipole Moment : 1 0 0\n"
    banner = "DIPOLE MOMENT\n-------------\n"
    source = (
        banner
        + "\nMethod : SCF\nType of density : Electron Density\nMultiplicity : 1\nIrrep : 0\nEnergy : -74.9 Eh\nBasis : AO\n"
        + table
    )
    assert reader_text(source) == banner + table


def test_orca611_enthalpy_sentinel_alias_preserves_all_printed_numbers():
    from chem_compute_orca.cclib_reader import reader_text

    text = "Total thermal energy ... -74.93869190 Eh\nThermal Enthalpy correction ... 0.00094421 Eh\nTotal Enthalpy ... -74.93774769 Eh\n"
    assert reader_text(text) == text.replace("Total thermal energy", "Total free energy")


@pytest.mark.parametrize(("number", "row"), [
    (True, [0, 0, 0]), (-118, [0, 0, 0]), (999, [0, 0, 0]),
    (1, None), (1, [False, 0, 0]), (1, ["bad", 0, 0]),
])
def test_printed_input_binding_rejects_invalid_reader_data(number, row):
    expected = {"keywords": "HF", "charge": 0, "multiplicity": 2}
    geometry = {"symbols": ["H"], "positions": [[0, 0, 0]]}
    data = {"atomnos": [number], "atomcoords": [[row]], "charge": 0, "mult": 2}
    parsed = {"cclib": {"status": "ok", "metadata": {"keywords": ["HF"]}, "data": data}}
    binding = input_binding(parsed, expected, geometry)
    assert binding["status"] == "blocked"
    assert binding["blockers"]


def test_printed_input_binding_detects_a_different_basis_charge_or_geometry():
    expected = {"keywords": "HF STO-3G Opt Freq", "charge": 0, "multiplicity": 1}
    geometry = {
        "symbols": ["H", "H"],
        "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.8]],
        "blockers": [],
    }
    parsed = {
        "cclib": {
            "status": "ok",
            "metadata": {"keywords": ["HF", "STO-3G", "Opt", "Freq"]},
            "data": {
                "charge": 0,
                "mult": 1,
                "atomnos": [1, 1],
                "atomcoords": [geometry["positions"]],
            },
        }
    }
    assert input_binding(parsed, expected, geometry)["status"] == "verified"
    parsed["cclib"]["metadata"]["keywords"][1] = "def2-SVP"
    assert (
        "orca_printed_keywords_input_mismatch"
        in input_binding(parsed, expected, geometry)["blockers"]
    )
    parsed["cclib"]["data"]["charge"] = 1
    assert (
        "orca_printed_charge_input_mismatch"
        in input_binding(parsed, expected, geometry)["blockers"]
    )
    geometry["positions"] = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8]]
    assert (
        "orca_initial_coordinates_input_mismatch"
        in input_binding(parsed, expected, geometry)["blockers"]
    )


def test_crlf_geometry_enrichment_preserves_exact_file_and_segment_identity(tmp_path):
    text = (
        "INPUT FILE\n=================\nNAME = hydrogen.inp\n"
        "| 1> ! HF STO-3G Opt\n| 2> * xyz 0 1\n| 3> H 0 0 0\n| 4> H 0 0 .8\n"
        "| 5> *\n| 6> ****END OF INPUT****\n===================\n"
        " Total Charge Charge .... 0\n Multiplicity Mult .... 1\n"
    )
    for distance in (".8", ".74"):
        text += (
            "CARTESIAN COORDINATES (ANGSTROEM)\n------------------\n H 0 0 0\n"
            f" H 0 0 {distance}\n\n *** SCF CONVERGED AFTER 5 CYCLES ***\n"
            "Total Energy       : -1.08 Eh\nLast Energy change : 0.0 Tolerance : 0.001\n\n"
            "FINAL SINGLE POINT ENERGY -1.08\n"
        )
    text += "THE OPTIMIZATION HAS CONVERGED\n****ORCA TERMINATED NORMALLY****\n"
    path = tmp_path / "hydrogen.out"
    summaries = []
    for newline in ("\n", "\r\n"):
        raw = text.replace("\n", newline).encode()
        path.write_bytes(raw)
        result = parse_output(path)
        assert result["normal_termination"] and result["optimization_converged"]
        assert result["cclib"]["status"] == "ok"
        doc = read_scientific(path.name, raw)
        assert doc["data"]["atomcoords"] == result["cclib"]["data"]["atomcoords"]
        assert doc["data"]["atomcoords"][-1][1][2] == .74
        assert doc["source"]["segment_sha256"] == result["source_sha256"] == sha256(raw).hexdigest()
        assert path.read_bytes() == raw
        summaries.append(doc["source"])
    assert summaries[0]["segment_sha256"] != summaries[1]["segment_sha256"]
    assert summaries[0]["end_line"] == summaries[1]["end_line"] == len(text.splitlines())


@pytest.mark.parametrize("message", ["SCF DID NOT CONVERGE", "*** SCF FAILED TO CONVERGE ***"])
def test_unresolved_orca_scf_preserves_observation_but_not_independent_total(tmp_path, message):
    prefix = "! HF STO-3G SP\nTotal Charge Charge .... 0\nMultiplicity Mult .... 1\n"
    prefix += "CARTESIAN COORDINATES (ANGSTROEM)\n---------\n H 0 0 0\n H 0 0 0.74\n\n"
    success = "*** SCF CONVERGED AFTER 5 CYCLES ***\n"
    energy, end = "FINAL SINGLE POINT ENERGY -1.12\n", "****ORCA TERMINATED NORMALLY****\n"
    for steps, unresolved in (
        (message + "\n" + energy, True),
        (success + message + "\n" + energy, True),
        (message + "\n" + energy + success, True),
        (message + "\n" + success + energy, False),
        (energy, False),
    ):
        text = prefix + steps + end + message + "\n"
        parsed = parse(tmp_path, text)
        assert parsed["normal_termination"] and parsed["last_scf_energy_hartree"] == -1.12
        blockers = assess_output(parsed, {})["blockers"]
        assert blockers == (["orca_scf_not_converged"] if unresolved else [])
        raw = text.encode()
        for options in (
            {"review_blocks": raw.splitlines(keepends=True)},
            {},
            {"irc_role": "single_point"},
        ):
            if unresolved:
                with pytest.raises(ValueError, match="orca_scf_not_converged"):
                    read_scientific("h2.out", raw, summary_level="FINAL", **options)
            else:
                result = read_scientific("h2.out", raw, summary_level="FINAL", **options)
                assert result["energy_hartree"] == -1.12
