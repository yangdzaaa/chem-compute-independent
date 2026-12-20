"""Gaussian 16's internally generated Opt/Freq continuation and its scope."""

import pytest
from chem_compute_gaussian.log_metadata import parse_log_metadata
from chem_compute_gaussian.scientific_reader import read_scientific

ROUTE = " #p HF/STO-3G Opt=(TS,CalcFC,Tight) Freq NoSymm temperature=298.15 pres\n sure=1\n"
FRAME = """ Charge = 0 Multiplicity = 1
 Input orientation:
 -----
 Center Atomic Atomic Coordinates (Angstroms)
 Number Number Type X Y Z
 -----
 1 7 0 0 0 0
 2 1 0 1 0 0
 3 1 0 -0.5 0.86 0
 4 1 0 -0.5 -0.86 0
 -----
 SCF Done: E(RHF) = -55.4376653155 A.U.
"""
END = " Optimization completed.\n -- Stationary point found.\n Normal termination of Gaussian 16\n"
FREQ = """ Link1:  Proceeding to internal job step number  2.
 #P Geom=AllCheck Guess=TCheck SCRF=Check GenChk RHF/STO-3G Freq
 -----
""" + FRAME + """ Frequencies -- -1081 1866 1866
 Frequencies -- 4024 4363 4363
 Temperature 298.150 Kelvin. Pressure 1.00000 Atm.
 Sum of electronic and thermal Free Energies= -55.409
""" + END
OPT = ROUTE + " -----\n" + FRAME + END


def test_internal_freq_uses_verified_parent_and_last_frequency_table():
    route = parse_log_metadata(OPT)["route"]
    assert route.endswith("temperature=298.15 pressure=1")
    record = read_scientific("ts.log", (OPT + FREQ).encode(), irc_role="stationary")
    assert record["route"] == route
    assert record["segment"]["segment_index"] == 1
    assert record["frequencies_cm1"] == [-1081, 1866, 1866, 4024, 4363, 4363]
    params = dict(
        electronic_model=dict(method="HF", basis="STO-3G", environment="gas"),
        stems={"forward": "path-forward"}, title="test", min_imaginary_cm1=50,
        max_steps=30, nprocshared=1, memory="1GB",
    )
    path = read_scientific("ts.log", (OPT + FREQ).encode(), irc_role="transition_state", irc_prepare=params)
    assert "IRC=(CalcFC,Forward,MaxPoints=30)" in path["inputs"]["forward"]
    assert "NoSymm" in path["inputs"]["forward"]
    params.update(gaussian_step_size=5, gaussian_recalc=8)
    retry = read_scientific("ts.log", (OPT + FREQ).encode(), irc_role="transition_state", irc_prepare=params)
    assert "StepSize=5,ReCalcFC=8)" in retry["inputs"]["forward"]
    with pytest.raises(ValueError, match="gaussian_step_size_nonzero_integer_required"):
        read_scientific("ts.log", (OPT + FREQ).encode(), irc_role="transition_state",
                        irc_prepare={**params, "gaussian_step_size": False})


@pytest.mark.parametrize("old,new", [
    ("RHF/STO-3G", "UHF/STO-3G"),
    ("0.86 0", "1.10 0"),
    ("Multiplicity = 1", "Multiplicity = 3"),
])
def test_internal_frequency_cannot_inherit_unrelated_optimization(old, new):
    with pytest.raises(ValueError, match="internal_frequency"):
        read_scientific("ts.log", (OPT + FREQ.replace(old, new)).encode(), irc_role="stationary")


def test_reverse_irc_uses_completed_corrected_points_and_not_the_failed_predictor():
    from chem_compute_gaussian.log_progress import advance
    from chem_compute_gaussian.toolkit import parse_gaussian_text

    text = " #p HF/STO-3G IRC=Reverse\n -----\n" + FRAME + " Point Number: 0 Path Number: 1\n"
    for i in (1, 2):
        text += f" Point Number {i} in REVERSE path direction.\n" + FRAME
        text += f""" Point Number: {i} Path Number: 1
 CURRENT STRUCTURE
 Cartesian Coordinates (Ang):
 -----
 Center Atomic Coordinates (Angstroms)
 Number Number X Y Z
 -----
 1 7 0 0 -0.0{i}
 2 1 1 0 0
 3 1 -0.5 0.86 0
 4 1 -0.5 -0.86 0
 -----
 # OF POINTS ALONG THE PATH = {i}
 # OF STEPS = 1
"""
    text += """ Point Number 3 in REVERSE path direction.
 PES minimum detected within a second-order step.
 Calculation of REVERSE path complete.
 Reaction path calculation complete.
 Normal termination of Gaussian 16
"""
    record = read_scientific("path.log", text.encode(), irc_role="reverse")
    assert record["points"] == [1, 2]
    assert record["frames"][-1][1][0][-1] == -0.02
    assert record["route"] == "#p HF/STO-3G IRC=Reverse"
    progress = advance({}, text.encode())["progress"]
    assert progress["irc_reverse_point"] == 2 and "irc_forward_point" not in progress
    parsed = parse_gaussian_text(text)
    assert parsed["family_evidence"]["irc_reverse_point_numbers"] == [1, 2]
    assert parsed["route_metadata"]["method"] == "HF"
    for broken in ("PES minimum detected", "Point Number: 2", "Cartesian Coordinates (Ang):"):
        with pytest.raises(ValueError):
            read_scientific("path.log", text.replace(broken, "damaged").encode(), irc_role="reverse")


def test_rotational_temperature_overflow_preserves_geometry_but_not_thermal_claim():
    from chem_compute_gaussian.toolkit import gate_gaussian_result

    output = OPT + FREQ.replace(
        " Sum of electronic",
        " Rotational temperatures (Kelvin) ************ 2.10 2.10\n"
        " Sum of electronic and thermal Enthalpies= -55.405\n Sum of electronic",
    )
    args = {"log_text": output}
    result = gate_gaussian_result("thermochemistry", args)
    assert "gaussian_rotational_temperature_overflow" in result["blockers"]
    assert result["parsed"]["thermochemistry_available"]
    with pytest.raises(ValueError, match="rotational_temperature_overflow"):
        read_scientific("ts.log", output.encode(), irc_role="stationary")
    assert read_scientific("ts.log", output.encode(), irc_role="transition_state")["frames"]
    assert not parse_log_metadata(output + FREQ)["rotational_temperature_overflow"]


def test_thermal_gate_protects_missing_and_unphysical_conditions():
    from chem_compute_gaussian.toolkit import gate_gaussian_result

    output = FREQ.replace("298.150", "-298.150").replace("1.00000 Atm", "0 Atm")
    result = gate_gaussian_result("thermochemistry", {"log_text": output})
    assert {"temperature_condition_invalid", "pressure_condition_invalid",
            "thermochemistry_data_incomplete"} <= set(result["blockers"])


def test_explicit_link1_frequency_can_repeat_stationarity_below_the_vibrations():
    text = FREQ.replace("Guess=TCheck SCRF=Check GenChk", "Guess=Read")
    row = read_scientific("ts.log", text.encode(), irc_role="frequency")
    assert row["frequencies_cm1"][0] == -1081
    with pytest.raises(ValueError, match="independent_gaussian_frequency_required"):
        read_scientific("ts.log", text.replace(" Freq", " Opt Freq", 1).encode(), irc_role="frequency")
