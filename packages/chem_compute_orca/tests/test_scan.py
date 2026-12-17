from chem_compute_orca.inputs import audit_input
from chem_compute_orca.results import assess_output, parse_output


def test_relaxed_scan_requires_each_requested_point(tmp_path):
    request = audit_input(
        "! Opt\n%geom Scan B 0 1 = 1, 2, 3 end end\n* xyz 0 1\nH 0 0 0\nH 0 0 1\n*"
    )
    path = tmp_path / "scan.out"
    for ids in ([1, 2], [1, 1, 3], [1, 2, 3]):
        path.write_text(
            "".join(
                f"** RELAXED SURFACE SCAN STEP {i} **\n"
                f"FINAL SINGLE POINT ENERGY -{i}.2\nTHE OPTIMIZATION HAS CONVERGED\n"
                for i in ids
            )
            + "****ORCA TERMINATED NORMALLY****"
        )
        result = parse_output(path, use_cclib=False)
        assert result["scan_points"][0]["energy_hartree"] == -1.2
        assert (assess_output(result, request)["status"] == "pass") == (ids == [1, 2, 3])


def test_relaxed_scan_printed_coordinate_and_failed_point_agree_with_progress(tmp_path):
    from chem_compute_orca.log_progress import advance

    data = b""" * RELAXED SURFACE SCAN STEP 1 *
 *
 *   Dihedral ( 11, 10, 3, 4) : 1.80000000D+02 *
FINAL SINGLE POINT ENERGY -1.2D+00
THE OPTIMIZATION HAS CONVERGED
 * RELAXED SURFACE SCAN STEP 2 *
FINAL SINGLE POINT ENERGY -1.1D+00
THE OPTIMIZATION HAS CONVERGED
MAXIMUM NUMBER OF OPTIMIZATION CYCLES REACHED
****ORCA TERMINATED NORMALLY****
"""
    path = tmp_path / "scan.out"
    path.write_bytes(data)
    result = parse_output(path, use_cclib=False)
    first, second = result["scan_points"]
    assert first["coordinates"] == [{
        "kind": "dihedral", "printed_atom_indices": [11, 10, 3, 4], "value": 180, "unit": "degree",
    }]
    assert first["converged"] and not second["converged"]
    progress = advance({}, data)["progress"]
    assert progress["scan_energy_count"] == 1
    assert progress["last_confirmed_scan_point"] == {k: v for k, v in first.items() if k != "converged"}
    assert "MAXIMUM NUMBER" in progress["scan_failure"]


def test_irc_point_alias_is_accepted_as_a_complete_direction():
    from chem_compute_orca.irc import endpoint_record

    text = """Total Charge Charge .... 0
Multiplicity Mult .... 1
IRC DIRECTION: FORWARD
CARTESIAN COORDINATES (ANGSTROEM)
------------------
 C 0 0 0
 H 0 0 1

IRC POINT 1
CARTESIAN COORDINATES (ANGSTROEM)
------------------
 C 0 0 0
 H 0 0 1.1

IRC POINT 2
CARTESIAN COORDINATES (ANGSTROEM)
------------------
 C 0 0 0
 H 0 0 1.2

IRC HAS CONVERGED
FINAL SINGLE POINT ENERGY -1
****ORCA TERMINATED NORMALLY****
"""
    record = endpoint_record(text, "forward")
    assert record["points"] == [1, 2]
