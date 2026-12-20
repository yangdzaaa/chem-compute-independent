"""ORCA 6.1 prints one origin, then saves displaced IRC points separately."""

from hashlib import sha256

import pytest
from chem_compute_orca.irc import endpoint_record

OUTPUT = """! HF STO-3G TightSCF IRC NoAutoStart
Total Charge Charge .... 0
Multiplicity Mult .... 1
CARTESIAN COORDINATES (ANGSTROEM)
----
 He 0 0 0
 He 0 0 2

Storing forward trajectory in .... test_IRC_F_trj.xyz
* FORWARD IRC *
Iteration    E(Eh) dE(kcal/mol) max(|G|) RMS(G)
Convergence thresholds ...
 0 -5.112233 -0.001 0.01 0.001
 1 -5.112234 -0.002 0.001 0.0003
 *** THE IRC HAS CONVERGED ***
****ORCA TERMINATED NORMALLY****
"""

XYZ = """2
Coordinates from ORCA-job test_IRC_F E -5.1122334
He 0 0 0
He 0 0 2.1
2
Coordinates from ORCA-job test_IRC_F E -5.1122341
He 0 0 0
He 0 0 2.3
"""


def _read(out=OUTPUT, xyz=XYZ, role="forward"):
    def sibling(path):
        assert path == "job/test_IRC_" + ("F" if role == "forward" else "B") + "_trj.xyz"
        if xyz is None:
            raise FileNotFoundError(path)
        return xyz.encode(), sha256(xyz.encode()).hexdigest()

    return endpoint_record(out, role, path="job/test.out", irc_source=sibling)


def test_trajectory_keeps_ts_and_branches_separate():
    backward = OUTPUT[OUTPUT.index("Storing"):].replace("forward", "backward").replace(
        "FORWARD", "BACKWARD"
    ).replace("_F_", "_B_")
    out = OUTPUT[:OUTPUT.index("****ORCA")] + backward
    for role, xyz in (("forward", XYZ), ("reverse", XYZ.replace("_F ", "_B "))):
        row = _read(out, xyz, role)
        assert row["path_direction"] == role
        assert row["points"] == [0, 1]
        assert row["trajectory"]["frame_count"] == 2
        assert row["trajectory"]["sha256"] == sha256(xyz.encode()).hexdigest()
        assert [coords[1][2] for _, coords in row["frames"]] == [2, 2.1, 2.3]
    with pytest.raises(ValueError, match="reverse_incomplete"):
        _read(role="reverse")


@pytest.mark.parametrize(
    ("out", "xyz", "reason"),
    [
        (OUTPUT, None, "trajectory_evidence_required"),
        (OUTPUT.replace("test_IRC", "../test_IRC"), XYZ, "name_mismatch"),
        (OUTPUT.replace("HAS CONVERGED", "STOPPED"), XYZ, "incomplete"),
        (OUTPUT.replace("TERMINATED NORMALLY", "FAILED"), XYZ, "termination"),
        (OUTPUT.replace(" 1 -5", " 2 -5"), XYZ, "iteration_table"),
        (OUTPUT, XYZ.replace("_F ", "_B "), "source_mismatch"),
        (OUTPUT, XYZ.replace("1122334", "1112334"), "energy_mismatch"),
        (OUTPUT, XYZ.replace("He", "H"), "atom_order_mismatch"),
        (OUTPUT, XYZ.replace("2.1", "nan"), "invalid_frame"),
        (OUTPUT, XYZ + XYZ, "frame_count"),
        (OUTPUT, XYZ.split("2.1")[0] + "2.1\n", "frame_count"),
    ],
)
def test_incomplete_or_unrelated_trajectory_is_not_an_endpoint(out, xyz, reason):
    with pytest.raises(ValueError, match=reason):
        _read(out, xyz)


def test_optts_initial_hessian_is_separate_from_final_thermochemistry():
    from chem_compute_orca.scientific_reader import _summary_thermochemistry

    thermal = """VIBRATIONAL FREQUENCIES
0:  0.00 cm**-1
1:  300.00 cm**-1
NORMAL MODES
THERMOCHEMISTRY AT 298.15K
Temperature ... 298.15 K
Pressure ... 1.00 atm
Electronic energy ... -5.123 Eh
Total thermal energy     -5.113 Eh
Total thermal energy ... -5.113 Eh
Thermal Enthalpy correction ... 0.001 Eh
Total Enthalpy ... -5.112 Eh
Rotational entropy ... 0.007 Eh
Final Gibbs free energy ... -5.120 Eh
"""
    text = (
        OUTPUT.split("Storing")[0].replace("IRC", "OptTS Freq")
        + thermal.replace("-5.", "-4.") + "THE OPTIMIZATION HAS CONVERGED\n"
        + thermal + "FINAL SINGLE POINT ENERGY -5.123\n****ORCA TERMINATED NORMALLY****\n"
    )
    record = endpoint_record(text, "stationary")
    assert record["freeenergy"] == -5.120
    assert record["printed_enthalpy_correction_hartree"] == pytest.approx(0.011)
    assert _summary_thermochemistry(text)["sum_electronic_thermal_gibbs_hartree"] == record["freeenergy"]
    invalid = text.replace("0.007 Eh", "-0.001 Eh")
    assert _summary_thermochemistry(invalid)["reason"] == "orca_negative_rotational_entropy"
    with pytest.raises(ValueError, match="negative_rotational_entropy"):
        endpoint_record(invalid, "stationary")
    assert endpoint_record(invalid, "product")["frames"]
