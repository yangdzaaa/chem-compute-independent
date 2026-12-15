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
