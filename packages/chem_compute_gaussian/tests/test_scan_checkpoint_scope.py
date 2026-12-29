"""Model of a three-block Gaussian table. Only the count and final offset match the historical case."""

import pytest
from chem_compute_gaussian.family_evidence import FamilyEvidenceScanner
from chem_compute_gaussian.toolkit import gate_gaussian_result, parse_gaussian_file


def scan13():
    rows = []
    for i in range(1, 14):
        rows.extend([f"On scan point {i} out of 13", "Optimization completed."])
    rows.append(" SCF Done: E(UHF) = -8221.560200 A.U.")
    rows.append("Summary of Optimized Potential Surface Scan (add -8221.0 to energies):")
    for start in (1, 6, 11):
        ids = range(start, min(14, start + 5))
        rows.extend([
            " ".join(map(str, ids)),
            " Eigenvalues -- " + "".join(f"{-0.54720 - i * .001:.5f}" for i in ids),
            " R1 " + " ".join(f"{i / 10:.2f}" for i in ids),
        ])
    return "\n".join([*rows, " Normal termination of Gaussian 16", ""])


@pytest.mark.parametrize("buffer", [1, 7, 83, 128, 512, 4096])
def test_three_blocks_keep_point_labels_out_of_energy_vector(tmp_path, buffer):
    text = scan13()
    path = tmp_path / "offset.log"
    path.write_text(text)
    scanner = FamilyEvidenceScanner()
    for i in range(0, len(text), buffer):
        scanner.consume(text[i:i + buffer])
    family = scanner.result()
    table, = family["scan_segments"]
    assert table["complete"] and family["scan_energy_count"] == 13
    assert [p["point"] for p in table["points"]] == list(range(1, 14))
    assert table["points"][-1]["raw_hartree"] == pytest.approx(-0.56020)
    assert table["points"][-1]["energy_hartree"] == pytest.approx(-8221.56020, abs=1e-10)
    assert table["points"][-1]["coordinates"] == {"R1": 1.3}
    parsed = parse_gaussian_file({"path": str(path), "max_bytes": max(buffer, 128), "use_cclib": False})
    assert parsed["parsed"]["family_evidence"]["scan_segments"] == [table]
    assert gate_gaussian_result("scan", {"parsed": parsed["parsed"]})["status"] == "PASS"


@pytest.mark.parametrize(("old", "new"), [
    ("-0.55820-0.55920", "-0.55820.55920"),
    ("-0.55820-0.55920", "-0.55820 -0.55920\n Eigenvalues -- 0.2 0.3 "),
    ("-0.56020", "-0.56D+"),
    (" 1.20 1.30", " 1.20"),
    (" 1.20 1.30", " 1.20.30"),
    ("R1 1.10 1.20 1.30", "R1 1.10 1.20 1.30\nR2"),
    ("R1 1.10 1.20 1.30", "R1 1.10 1.20 1.30\n Eigenvalues -- 1 2 3"),
    ("add -8221.0 to energies", "add -100 to energies, add -8221.0 to energies"),
    ("add -8221.0 to energies", "add -8221.0 to energies garbage"),
    ("-0.56020", "-0.56020E-999"),
    ("11 12 13", "11 12 11"),
    ("out of 13", "out of 13.5"),
])
def test_malformed_summary_cannot_certify_the_last_point(tmp_path, old, new):
    path = tmp_path / "damaged.log"
    assert old in scan13()
    path.write_text(scan13().replace(old, new))
    parsed = parse_gaussian_file({"path": str(path), "max_bytes": 128, "use_cclib": False})["parsed"]
    family = parsed["family_evidence"]
    assert not family["scan_segments"][0]["complete"]
    assert family["scan_segments"][0]["points"][0]["point"] == 1
    assert "scan_table_incomplete" in gate_gaussian_result("scan", {"parsed": parsed})["blockers"]


def test_new_invalid_scan_step_does_not_inherit_the_previous_table():
    from chem_compute_gaussian.toolkit import parse_gaussian_text

    parsed = parse_gaussian_text(scan13().replace(" Normal termination", " On scan point *** out of 2\n Normal termination"))
    assert parsed["family_evidence"]["scan_pending"]
    assert "scan_table_incomplete" in gate_gaussian_result("scan", {"parsed": parsed})["blockers"]
