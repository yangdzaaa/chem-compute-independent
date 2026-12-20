from __future__ import annotations

import pytest
from chem_compute_gaussian.family_evidence import FamilyEvidenceScanner
from chem_compute_gaussian.toolkit import gate_gaussian_result, parse_gaussian_file

END = "\nSCF Done: E(UHF) = -1.2\nNormal termination of Gaussian\n"
EVIDENCE = {
    "irc": "Point Number 1 in FORWARD path direction.\nPoint Number 2 in FORWARD path direction.\nReaction path calculation complete.\nPoint Number 1 in REVERSE path direction.\nPoint Number 2 in REVERSE path direction.\nReaction path calculation complete.",
    "scan": "on scan point 1 out of 2\nOptimization completed.\non scan point 2 out of 2\nOptimization completed.\nSummary of Optimized Potential Surface Scan\n 1 2\n Eigenvalues -- -1.2 -1.3",
    "tddft": "Excited State 1: Singlet-A 3.20 eV 387.4 nm f=0.1",
    "nmr": "SCF GIAO Magnetic shielding tensor (ppm):\n 1 H Isotropic = 30.0 Anisotropy = 1.0\n XX= 30.0 YX= 0 ZX= 0\n XY= 0 YY= 30.0 ZY= 0\n XZ= 0 YZ= 0 ZZ= 30.0",
    "counterpoise": "Counterpoise corrected energy = -1.2\n BSSE energy = 0.001",
    "oniom": "ONIOM: gridpoint 1 method: low system: model energy: -2.0\nONIOM: gridpoint 2 method: high system: model energy: -3.0\nONIOM: gridpoint 3 method: low system: real energy: -5.0\nONIOM: extrapolated energy = -6.0",
    "open_shell": "Charge = 0 Multiplicity = 2\nS**2 before annihilation 0.760, after 0.750",
}


def test_tddft_fortran_lowercase_exponents_and_overflow_are_serializable():
    import json

    text = "Excited State 1: Singlet-A 3.20d+00 eV 387.4 nm f=1.0d-01"
    result = gate_gaussian_result("tddft", {"log_text": text + END})
    assert result["status"] == "PASS"
    assert result["parsed"]["family_evidence"]["excited_state_preview"][0]["oscillator_strength"] == 0.1
    bad = gate_gaussian_result("tddft", {"log_text": text.replace("d+00", "D+999") + END})
    assert bad["status"] == "BLOCK"
    json.dumps(bad, allow_nan=False)


@pytest.mark.parametrize("kind", EVIDENCE)
def test_specialized_gate_requires_actual_family_data(kind, tmp_path):
    path = tmp_path / "family.log"
    path.write_text(EVIDENCE[kind] + END)
    parsed = parse_gaussian_file({"path": str(path), "max_bytes": 128, "use_cclib": False})[
        "parsed"
    ]
    result = gate_gaussian_result(kind, {"parsed": parsed, "spin_tolerance": 0.05})
    if kind == "irc":
        assert result["status"] == "BLOCK"
        assert result["blockers"] == ["irc_endpoint_identity_requires_irc_endpoints"]
    else:
        assert result["status"] == "PASS", result["blockers"]
    assert not result["can_promote_to_claim_evidence"]
    assert (
        gate_gaussian_result(kind, {"log_text": END, "spin_tolerance": 0.05})["status"] == "BLOCK"
    )


def test_irc_distinct_points_and_completion_after_last_requested_direction():
    forward, reverse = EVIDENCE["irc"].split("Reaction path calculation complete.", 1)
    repeated = forward.replace("Number 2", "Number 1") + "Reaction path calculation complete."
    assert (
        gate_gaussian_result("irc", {"log_text": repeated + END, "irc_directions": ["forward"]})[
            "status"
        ]
        == "BLOCK"
    )
    partial = forward + "Reaction path calculation complete." + reverse.split("Reaction")[0] + END
    assert gate_gaussian_result("irc", {"log_text": partial})["status"] == "BLOCK"
    assert gate_gaussian_result("irc", {"log_text": partial, "irc_directions": ["forward"]})[
        "blockers"
    ] == ["irc_endpoint_identity_requires_irc_endpoints"]


def test_irc_path_number_format_tracks_forward_and_reverse_completion(tmp_path):
    log = (
        "Point Number: 0  Path Number: 1\n"
        "Point Number: 1\nPath Number: 1\nPoint Number: 2\nPath Number: 1\n"
        "Calculation of FORWARD path complete.\n"
        "Point Number: 0  Path Number: 2\n"
        "Point Number: 1  Path Number: 2\nPoint Number: 2  Path Number: 2\n"
        "Calculation of REVERSE path complete.\n"
    )
    path = tmp_path / "irc.log"
    path.write_text(log + END)
    parsed = parse_gaussian_file({"path": str(path), "use_cclib": False})[
        "parsed"
    ]
    evidence = parsed["family_evidence"]
    assert evidence["irc_forward_point_numbers"] == [1, 2]
    assert evidence["irc_reverse_point_numbers"] == [1, 2]
    assert evidence["irc_unfinished_directions"] == []
    assert gate_gaussian_result("irc", {"parsed": parsed})["status"] == "BLOCK"
    chunked = FamilyEvidenceScanner()
    for i in range(0, len(log), 7):
        chunked.consume(log[i : i + 7])
    assert chunked.result() == evidence
    log = log.removesuffix("Calculation of REVERSE path complete.\n")
    path.write_text(log + END)
    evidence = parse_gaussian_file({"path": str(path), "use_cclib": False})["parsed"][
        "family_evidence"
    ]
    assert evidence["irc_unfinished_directions"] == ["reverse"]


def test_irc_fixed_width_step_overflow_counts_three_digits():
    # Gaussian 09 leaves no padding between the label and point 100.
    scanner = FamilyEvidenceScanner()
    scanner.consume(
        "Point Number 99 in FORWARD path direction.\n"
        "Point Number: 99        Path Number: 1\n"
        "Point Number100 in FORWARD path direction.\n"
        "Point Number: 100       Path Number: 1\n"
        "Point Number101 in FORWARD path direction.\n",
    )
    evidence = scanner.result()
    assert evidence["irc_forward_point_numbers"] == [99, 100, 101]
    assert evidence["irc_unfinished_directions"] == ["forward"]


def test_repeated_oniom_gridpoint_does_not_supply_missing_layers():
    log = (EVIDENCE["oniom"].splitlines()[0] + "\n") * 3 + "ONIOM: extrapolated energy = -6.0"
    assert gate_gaussian_result("oniom", {"log_text": log + END})["status"] == "BLOCK"


def test_oniom_rejects_wrong_layer_roles_and_unfinished_cycle():
    for log in (
        EVIDENCE["oniom"].replace("high", "low"),
        EVIDENCE["oniom"].replace("= -6.0", "= -5.9"),
        EVIDENCE["oniom"] + "\n" + EVIDENCE["oniom"].splitlines()[0],
    ):
        assert gate_gaussian_result("oniom", {"log_text": log + END})["status"] == "BLOCK"


def test_counterpoise_interaction_and_incomplete_last_summary(tmp_path):
    log = EVIDENCE["counterpoise"] + "\n sum of fragments = -1.19\n"
    path = tmp_path / "cp.log"
    path.write_text(log + END)
    parsed = parse_gaussian_file({"path": str(path), "use_cclib": False})["parsed"]
    assert parsed["family_evidence"]["cp_interaction_energy_hartree"] == pytest.approx(-0.01)
    log += "Counterpoise corrected energy = -1.3"
    assert gate_gaussian_result("counterpoise", {"log_text": log + END})["status"] == "BLOCK"


def test_hidden_middle_error_is_not_lost(tmp_path):
    path = tmp_path / "middle.log"
    path.write_text("padding\n" * 1000 + "Error termination\n" + "padding\n" * 1000 + END)
    parsed = parse_gaussian_file({"path": str(path), "max_bytes": 128, "use_cclib": False})[
        "parsed"
    ]
    assert parsed["error_termination"]
    assert not parsed["truncated"]
    assert gate_gaussian_result("single_point", {"parsed": parsed})["status"] == "BLOCK"


def test_open_shell_checks_both_spin_values_and_keeps_last_invalid_record(tmp_path):
    base = "Charge = 0 Multiplicity = 2\n SCF Done: E(UHF) = -74.3\n"
    spin = " S**2 before annihilation .7544D+00, after 7.5d-1\n"
    text = base + spin + " Normal termination of Gaussian\n"
    assert gate_gaussian_result("open_shell", {"log_text": text, "spin_tolerance": 0.01})["status"] == "PASS"
    tight = gate_gaussian_result("open_shell", {"log_text": text, "spin_tolerance": 0.001})
    assert tight["blockers"] == ["spin_contamination_exceeds_tolerance"]
    stale = gate_gaussian_result("open_shell", {"log_text": base + spin + END, "spin_tolerance": 0.01})
    assert stale["blockers"] == ["open_shell_multiplicity_or_spin_missing"]
    path = tmp_path / "spin.log"
    for invalid in ("***", "7.5d999", "7.5d-1garbage"):
        path.write_text(base + spin + "\n" * 1024 + spin.replace("7.5d-1", invalid) + END)
        parsed = parse_gaussian_file({"path": str(path), "max_bytes": 128, "use_cclib": False})["parsed"]
        assert parsed["spin_diagnostics"]["available"] is False


def test_spin_tolerance_is_explicit_and_scan_header_alone_does_not_pass():
    assert (
        "spin_tolerance_required"
        in gate_gaussian_result("open_shell", {"log_text": EVIDENCE["open_shell"] + END})[
            "blockers"
        ]
    )


def test_earlier_invalid_excitation_cannot_be_hidden_by_preview(tmp_path):
    path = tmp_path / "excited.log"
    path.write_text(
        "Excited State 1: A -1.0 eV 1 nm f=0.1\n" + (EVIDENCE["tddft"] + "\n") * 20 + END
    )
    parsed = parse_gaussian_file({"path": str(path), "max_bytes": 128, "use_cclib": False})[
        "parsed"
    ]
    assert gate_gaussian_result("tddft", {"parsed": parsed})["status"] == "BLOCK"


def test_nmr_requires_each_tensor_not_just_total_component_count(tmp_path):
    path = tmp_path / "nmr.log"
    path.write_text(EVIDENCE["nmr"] + "\n1 H Isotropic = 2\n" + " XX=1 YY=1 ZZ=1\n" * 3 + END)
    parsed = parse_gaussian_file({"path": str(path), "max_bytes": 128, "use_cclib": False})[
        "parsed"
    ]
    assert gate_gaussian_result("nmr", {"parsed": parsed})["status"] == "BLOCK"


def test_scan_ignores_unrelated_eigenvalues_and_reads_unrelaxed_table(tmp_path):
    path = tmp_path / "scan.log"
    path.write_text(
        "Eigenvalues -- -1 -2\nSummary of the potential surface scan:\n N R1 Energy\n 1 0.7 -1.1\n 2 0.8 -1.2\n"
        + END
    )
    parsed = parse_gaussian_file({"path": str(path), "max_bytes": 128, "use_cclib": False})[
        "parsed"
    ]
    assert parsed["family_evidence"]["scan_energy_count"] == 2
    assert gate_gaussian_result("scan", {"parsed": parsed})["status"] == "PASS"
    assert (
        gate_gaussian_result(
            "scan", {"log_text": "Summary of Optimized Potential Surface Scan" + END}
        )["status"]
        == "BLOCK"
    )


def test_scan_columns_offset_convergence_and_multiple_segments(tmp_path):
    lines = [f"on scan point {i} out of 13\nOptimization completed." for i in range(1, 14)]
    lines += ["Summary of Optimized Potential Surface Scan (add -8221.0 to energies):"]
    for start in (1, 6, 11):
        points = list(range(start, min(start + 5, 14)))
        lines += [" ".join(map(str, points)), " Eigenvalues --" + "  -0.56020" * len(points)]
        lines.append("R1" + " 2.45678" * len(points))
    lines += [
        "Alpha occ. eigenvalues -- -1 -2",
        "Summary of the potential surface scan:",
        " N R1 Energy",
        "1 1.0 -3",
        "2 1.2 -2",
    ]
    path = tmp_path / "scan.log"
    path.write_text("\n".join(lines) + END)
    parsed = parse_gaussian_file({"path": str(path), "max_bytes": 128, "use_cclib": False})[
        "parsed"
    ]
    first, second = parsed["family_evidence"]["scan_segments"]
    assert len(first["points"]) == 13
    assert first["points"][-1] == {
        "point": 13,
        "coordinates": {"R1": 2.45678},
        "raw_hartree": -0.56020,
        "energy_hartree": pytest.approx(-8221.56020),
        "converged": True,
    }
    assert second["points"][0]["coordinates"] == [1.0]
    assert second["coordinate_labels"] == ["R1"]
    assert gate_gaussian_result("scan", {"parsed": parsed})["status"] == "PASS"
    for broken in ("\n".join(lines[1:]), "\n".join(lines[:21]), "\n".join(lines[:22])):
        assert gate_gaussian_result("scan", {"log_text": broken + END})["status"] == "BLOCK"


def test_previous_scan_does_not_qualify_an_unfinished_second_scan():
    finished = (
        "On scan point 1 out of 2\nOptimization completed.\n"
        "On scan point 2 out of 2\nOptimization completed.\n"
        "Summary of Optimized Potential Surface Scan (add -8221 to energies):\n"
        " 1 2\n Eigenvalues -- -0.25 -0.50\n R1 1.0 1.2\n A1 120.0 121.0\n\n"
    )
    pending = finished + "On scan point 1 out of 3\nOptimization completed.\n"
    assert gate_gaussian_result("scan", {"log_text": finished + END})["status"] == "PASS"
    blocked = gate_gaussian_result("scan", {"log_text": pending + END})
    assert "scan_table_incomplete" in blocked["blockers"]
    failed = finished.replace("Optimization completed.", "Optimization completed.\nOptimization stopped.", 1)
    assert "scan_point_convergence_unverified" in gate_gaussian_result("scan", {"log_text": failed + END})["blockers"]


def test_scan_duplicate_point_requires_its_own_convergence_and_consistent_count():
    prefix = "On scan point 1 out of 2\nOptimization completed.\nOn scan point 2 out of 2\nOptimization completed.\n"
    table = (
        "Summary of Optimized Potential Surface Scan (add -10.0 to energies):\n"
        " 1 2\n Eigenvalues -- -0.10 -0.20\n R1 1.0 1.1\n D2 -180.0 -170.0\n"
    )
    repeat = "On scan point 2 out of 2\n"
    request = {"log_text": prefix + repeat + table + END}
    assert "scan_point_convergence_unverified" in gate_gaussian_result("scan", request)["blockers"]
    request["log_text"] = prefix + repeat + "Optimization completed.\n" + table + END
    assert gate_gaussian_result("scan", request)["status"] == "PASS"
    request["log_text"] = (prefix + table + END).replace("point 1 out of 2", "point 1 out of 3")
    assert "scan_table_incomplete" in gate_gaussian_result("scan", request)["blockers"]


@pytest.mark.parametrize("row", ["2.0 0.8 -1.2", "2 0.8 0.9 -1.2", "2 1e999 0.8 -1.2"])
def test_unrelaxed_scan_rejects_invalid_point_or_coordinate(row):
    source = f"Summary of the potential surface scan:\n N R1 Energy\n 1 0.7 -1.1\n {row}\n" + END
    assert gate_gaussian_result("scan", {"log_text": source})["status"] == "BLOCK"


def test_eof_in_open_scan_segment_is_not_complete():
    from chem_compute_gaussian.family_evidence import FamilyEvidenceScanner

    scanner = FamilyEvidenceScanner()
    for char in EVIDENCE["scan"]:
        scanner.consume(char)
    assert not scanner.result()["scan_segments"][0]["complete"]
