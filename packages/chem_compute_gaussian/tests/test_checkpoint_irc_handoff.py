"""Reduced G16 RCFC output, with one shared TS and two accepted paths."""

import pytest
from chem_compute_gaussian.irc import endpoint_record, render_continuation
from chem_compute_gaussian.postprocess import (
    GaussianPostprocessNodeRequest,
    build_gaussian_postprocess_node,
)
from packages.chem_compute_gaussian.tests.test_postprocess import _node_request


@pytest.mark.parametrize("row", ["N 1.18 0 0.0", "N 1.18 0.0 -2"])
def test_l101_validates_all_cartesian_components(row):
    from chem_compute_gaussian.input_validation import _input_checks
    from chem_compute_gaussian.toolkit import audit_input_text, render_gaussian_input

    src = f"%chk=n.chk\n%mem=512MB\n%nprocshared=1\n# HF/STO-3G\n\nN\n\n0 4\n{row}\n\n"
    reason = "gaussian_cartesian_trailing_coordinate_requires_float"
    assert reason in audit_input_text({"text": src})["warnings"]
    assert reason in _input_checks(src, {"ntasks": 1, "mem": "512MB"})[1]
    assert render_gaussian_input("sp", {"raw_text": src}).text == src
    rendered = render_gaussian_input("sp", {"coordinates": row, "multiplicity": 4, "route": "# HF/STO-3G"})
    assert "N 1.18 0.0 " + ("-2.0" if "-2" in row else "0.0") in rendered.text
    assert reason not in audit_input_text({"text": rendered.text})["warnings"]


@pytest.mark.parametrize("spelling", ["exceded", "exceeded"])
def test_irc_corrector_failure_requires_review(spelling):
    from chem_compute_gaussian.toolkit import diagnose_failure

    text = f"Maximum number of corrector steps {spelling}.\n Error termination via Lnk1e in /g16/l123.exe"
    report = diagnose_failure({"log_text": text})
    assert report["failure_class"] == "irc_corrector_convergence"
    assert not report["diagnosis"][0]["route_patch"]
    assert "irc" in report["diagnosis"][0]["action"]


def test_qst_gate_requires_the_actual_optimization_family():
    from chem_compute_gaussian.toolkit import gate_gaussian_result
    from packages.chem_compute_gaussian.tests.test_internal_frequency import FREQ, OPT

    def gate(text):
        return gate_gaussian_result("qst", {"log_text": text})

    qst = OPT.replace("TS,CalcFC", "QST2,CalcFC")
    assert "gaussian_qst_optimization_required" in gate(OPT + FREQ)["blockers"]
    assert gate(qst + FREQ)["status"] == "PASS"
    assert gate(qst + "\n (Enter /opt/g16/l1.exe)\n" + FREQ)["status"] == "PASS"
    assert gate(qst + "\n (Enter /opt/g16/l101.exe)\n" + FREQ)["status"] == "BLOCK"
    assert gate(qst + FREQ.replace("RHF/", "UHF/"))["status"] == "BLOCK"
    assert gate(qst + FREQ.replace("0.86 0", "1.1 0"))["status"] == "BLOCK"
    assert gate(qst + OPT + FREQ)["status"] == "BLOCK"
    assert gate(FREQ)["status"] == "BLOCK"


def test_qst_rejects_changed_source_and_ambiguous_route(tmp_path):
    from chem_compute_gaussian.toolkit import audit_route, gate_gaussian_result, parse_gaussian_file
    from packages.chem_compute_gaussian.tests.test_internal_frequency import FREQ, OPT

    log = tmp_path / "qst.log"
    log.write_text(OPT.replace("TS,CalcFC", "QST3,CalcFC") + FREQ)
    args = {"path": str(log), "use_cclib": False, "max_bytes": 256}
    parsed = parse_gaussian_file(args)["parsed"]
    assert gate_gaussian_result("qst", args)["status"] == "PASS"
    assert gate_gaussian_result("qst", {"parsed": parsed})["status"] == "BLOCK"
    log.write_text(OPT + FREQ)
    assert "gaussian_saddle_source_changed" in gate_gaussian_result("qst", dict(args, parsed=parsed))["blockers"]
    deck = "%chk=h.chk\n#p HF/STO-3G\n Opt Freq\n\nH\n\n0 2\nH 0.0 0.0 0.0\n\n"
    log.write_text(deck)
    assert audit_route({"path": str(log)})["route"] == "#p HF/STO-3G Opt Freq"
    assert audit_route({"text": deck + "--Link1--\n" + deck})["status"] == "BLOCK"


def test_postprocess_rejects_boolean_orbital():
    fields = _node_request("cube_generate").model_dump()
    with pytest.raises(ValueError):
        GaussianPostprocessNodeRequest.model_validate(dict(fields, cube_property="beta_orbital", molecular_orbital=True))


def test_a_frequency_is_not_a_transition_state_optimization():
    from chem_compute_gaussian.toolkit import gate_gaussian_result
    from packages.chem_compute_gaussian.tests.test_internal_frequency import FREQ

    report = gate_gaussian_result("transition_state", {"log_text": FREQ})
    assert report["status"] == "BLOCK"


@pytest.mark.parametrize("pressure", ["0.00000", "-1.00", "1D999", "NaN"])
def test_invalid_pressure_is_not_usable_thermochemistry(pressure):
    from chem_compute_gaussian.toolkit import parse_gaussian_text
    from packages.chem_compute_gaussian.tests.test_internal_frequency import FREQ

    result = parse_gaussian_text(FREQ.replace("Pressure 1.00000", "Pressure " + pressure))
    assert "conditions" in result["invalid_thermal_fields"]


def test_qst_preflight_checks_every_geometry_including_second_coordinates():
    from chem_compute_gaussian.input_validation import _input_checks

    header = "%chk=h.chk\n%mem=512MB\n%nprocshared=1\n# HF/STO-3G Opt=QST3\n\n"
    block = "H2\n\n0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.75\n\n"

    def issues(last):
        return _input_checks(header + block * 2 + last, {"ntasks": 1, "mem": "512MB"})[1]

    assert not issues(block)
    assert "qst_route_and_geometries_required" in issues("")
    assert "qst_electronic_state_incompatible" in issues(block.replace("0 1", "0 3"))
    assert "gaussian_cartesian_trailing_coordinate_requires_float" in issues(block.replace("0.75", "1"))


def test_qst_large_cartesian_residual_requires_stationary_point_review():
    from chem_compute_gaussian.scientific_reader import read_scientific
    from chem_compute_gaussian.toolkit import gate_gaussian_result, parse_gaussian_text
    from packages.chem_compute_gaussian.tests.test_geometry_convergence import TABLE
    from packages.chem_compute_gaussian.tests.test_internal_frequency import END, FREQ, OPT

    table = " Cartesian Forces:  Max     0.039391425 RMS     0.021915714\n" + TABLE
    text = OPT.replace("TS,CalcFC", "QST3,CalcFC") + FREQ.replace(END, table + END)
    latest = parse_gaussian_text(text)["geometry_convergence"]["latest"]
    assert latest["status"] == "all_reported_yes"
    assert latest["cartesian_forces"]["maximum_force"] == 0.039391425
    reason = "gaussian_saddle_cartesian_force_review"
    assert reason in gate_gaussian_result("qst", {"log_text": text})["blockers"]
    with pytest.raises(ValueError, match=reason):
        read_scientific("qst.log", text.encode(), irc_role="transition_state")
    ok = text.replace("0.039391425", "0.000011209").replace("0.021915714", "0.000005196")
    assert gate_gaussian_result("qst", {"log_text": ok})["status"] == "PASS"


def test_link1_initial_command_after_freq_belongs_to_the_next_job():
    from chem_compute_gaussian.scientific_reader import read_scientific
    from chem_compute_gaussian.toolkit import parse_gaussian_text
    from packages.chem_compute_gaussian.tests.test_internal_frequency import FREQ, OPT

    header = " Initial command:\n /opt/g16/l1.exe in\n Entering Link 1 = /opt/g16/l1.exe PID= 42.\n"
    log = OPT + FREQ + header + path_log()
    ts = read_scientific("path.log", log.encode(), segment_index=1, irc_role="transition_state")
    assert ts["frequencies_cm1"][0] == -1081
    assert ts["segment"]["segment_count"] == 3
    assert parse_gaussian_text(log)["log_scope"]["segment_index"] == 2
    partial = parse_gaussian_text(OPT + FREQ + header)
    assert not partial["normal_termination"] and not partial["frequency_count"]
    with pytest.raises(ValueError, match="termination_invalid"):
        read_scientific("path.log", log.replace(" Initial command:", "").encode(),
                        segment_index=1, irc_role="transition_state")


def path_log():
    lines = [
        "#p HF/STO-3G IRC=(RCFC,MaxPoints=24) Geom=AllCheck Guess=Read NoSymm",
        ' Structure from the checkpoint file:  "inv.chk"',
        " Charge =  0 Multiplicity = 1",
        " Redundant internal coordinates found in file.  (old form).",
        " N,0,0.,0.,0.", " H,0,1.,0.,0.", " H,0,-0.5,0.866,0.", " H,0,-0.5,-0.866,0.",
        " Recover connectivity data from disk.",
        " Point Number:   0          Path Number:   1",
    ]
    for branch, direction, sign in [(1, "FORWARD", 1), (2, "REVERSE", -1)]:
        if branch == 2:
            lines.append(" Beginning calculation of the REVERSE path.")
        for point in (1, 2):
            lines.extend([
                f" Point Number {point} in {direction} path direction.",
                " Input orientation:", " -----", " Center Atomic Coordinates (Angstroms)",
                " Number Number Type X Y Z", " -----", " 1 7 0 0 0 0", " 2 1 0 1 0 0",
                " 3 1 0 -0.5 0.866 0", " 4 1 0 -0.5 -0.866 0", " -----",
                f" Point Number:   {point}          Path Number:   {branch}",
                " CURRENT STRUCTURE", " Cartesian Coordinates (Ang):", " -----",
                " Center Atomic Coordinates (Angstroms)", " Number Number X Y Z", " -----",
                f" 1 7 0 0 {sign * point / 10}", " 2 1 1 0 0", " 3 1 -0.5 0.866 0",
                " 4 1 -0.5 -0.866 0", " -----",
            ])
        lines.extend([
            f" Point Number 3 in {direction} path direction.",
            " PES minimum detected within a second-order step.",
            f" Calculation of {direction} path complete.",
        ])
    return "\n".join([*lines, " Reaction path calculation complete.", " Normal termination of Gaussian 16"])


def test_only_next_link_one_can_precede_generated_frequency_banner():
    from chem_compute_gaussian.scientific_reader import read_scientific
    from packages.chem_compute_gaussian.tests.test_internal_frequency import FREQ, OPT

    def read(link):
        raw = (OPT + "\n (Enter /opt/g16/" + link + ".exe)\n" + FREQ).encode()
        return read_scientific("ts.log", raw, irc_role="transition_state")

    assert read("l1")["internal_frequency"]
    with pytest.raises(ValueError, match="optimization_gaussian_termination_invalid"):
        read("l101")


@pytest.mark.parametrize("role, sign", [("forward", 1), ("reverse", -1)])
def test_follows_both_directions_from_single_ts(role, sign):
    record = endpoint_record(path_log(), role)
    assert record["points"] == [1, 2] and record["checkpoint_origin"]
    assert [frame[1][0][2] for frame in record["frames"]] == [0, sign * 0.1, sign * 0.2]
    decks = render_continuation(record, role, dict(
        electronic_model=dict(method="HF", basis="STO-3G", environment="gas"), title="endpoint",
        stems={role: "endpoint"}, memory="512MB", nprocshared=1,
    ))
    assert "NoSymm Opt Freq" in decks[role]
    assert "AllCheck" not in decks[role] and "Guess=Read" not in decks[role]


@pytest.mark.parametrize(("before", "after"), [
    ("Beginning calculation of the REVERSE path.", ""),
    ("0          Path Number:   1", "1          Path Number:   1"),
    ("1          Path Number:   2", "1          Path Number:   1"),
    ("N,0,0.", "C,0,0."),
    ("N,0,0.", "N,-1,0."),
    ("N,0,0.", "N,0,NaN"),
    ("N,0,0.", "N,0,1D999"),
    ("Recover connectivity", "Missing connectivity"),
    ("Point Number 2 in REVERSE", "Point Number 4 in REVERSE"),
    ("Normal termination", "Error termination"),
])
def test_requires_verified_start_and_consecutive_accepted_points(before, after):
    with pytest.raises(ValueError):
        endpoint_record(path_log().replace(before, after), "reverse")


@pytest.mark.parametrize("prop,mo,token", [
    ("density", None, "density=scf"), ("full_density", None, "fdensity=scf"),
    ("alpha_orbital", 5, "amo=5"), ("beta_orbital", 4, "bmo=4"),
])
def test_postprocess_preserves_density_and_spin_selector(prop, mo, token):
    fields = _node_request("cube_generate").model_dump()
    request = GaussianPostprocessNodeRequest.model_validate(dict(fields, cube_property=prop, molecular_orbital=mo))
    plan = build_gaussian_postprocess_node(request)
    assert token in plan.script_text and not plan.scientific_success
    with pytest.raises(ValueError):
        GaussianPostprocessNodeRequest.model_validate(dict(fields, cube_property=prop, molecular_orbital=None if mo else 3))
