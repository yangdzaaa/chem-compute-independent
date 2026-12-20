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
