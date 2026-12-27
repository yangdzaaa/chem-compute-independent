"""Checkpoint data must follow the selected Gaussian step and charge state."""

import pytest
from chem_compute_gaussian.input_validation import _input_checks
from chem_compute_gaussian.toolkit import (
    audit_charge_multiplicity,
    audit_input_text,
    candidate_length_factor,
    render_gaussian_input,
    render_recovery_input,
    write_gaussian_input,
)
from chem_compute_gaussian.workbench_adapter import GaussianWorkbenchAdapter

BASE = {"old_checkpoint": "opt.chk", "checkpoint": "freq.chk", "memory": "1GB", "nprocshared": 1}
RESOURCES = {"ntasks": 1, "mem": "1GB"}
OPT = "%chk=opt.chk\n%mem=1GB\n%nprocshared=1\n#p HF/STO-3G Opt\n\nWater\n\n0 1\nO 0. 0. 0.\nH 0. 0. 1.\nH 0. 1. 0.\n\n"


@pytest.mark.parametrize(("kind", "route"), [
    ("freq", "SP Geom=AllCheck"),
    ("freq", "Pop=Full Geom=AllCheck ! Freq"),
    ("population", "Freq Geom=AllCheck"),
    ("population", "NPop Geom=AllCheck"),
])
def test_checkpoint_task_keyword_must_match_before_write(tmp_path, kind, route):
    path = tmp_path / "freq.gjf"
    with pytest.raises(ValueError, match=r"checkpoint_.*_keyword_required"):
        write_gaussian_input("checkpoint_" + kind, dict(BASE, route="#P HF/STO-3G " + route, output_path=path))
    assert not path.exists()


@pytest.mark.parametrize(("option", "state"), [
    ("Geom=(NoCrowd,AllCheck)", {}),
    ("Geom (NoCrowd,Checkpoint)", {"charge": 1, "multiplicity": 2}),
    ("Geom = (Check,NoCrowd)", {"charge": 1, "multiplicity": 2}),
])
def test_checkpoint_option_list_inherits_only_requested_state(option, state):
    route = "#p HF/STO-3G Freq=(NoRaman) " + option + " Guess=(Mix,Read)"
    job = render_gaussian_input("checkpoint_freq", dict(BASE, route=route, **state))
    assert job.text.endswith("1 2\n\n" if state else route + "\n\n")
    audit, issues, files = _input_checks(job.text, RESOURCES, allow_checkpoint_input=True)
    assert not issues and files == ["freq.chk"]
    assert audit["checkpoint_geometry"]
    assert audit["checkpoint_charge_multiplicity"] == (not state)
    with pytest.raises(ValueError, match="cartesian_route_required"):
        candidate_length_factor("# HF/STO-3G SP " + option)


@pytest.mark.parametrize("option", ["Geom=(Check,AllCheck)", "Geom=AllCheck Geom=Checkpoint"])
def test_contradictory_geometry_is_blocked_everywhere(option):
    route = "# HF/STO-3G Freq " + option
    with pytest.raises(ValueError, match="conflicting_checkpoint_geometry"):
        render_gaussian_input("checkpoint_freq", dict(BASE, route=route))
    text = "%oldchk=opt.chk\n%chk=freq.chk\n%mem=1GB\n%nprocshared=1\n" + route + "\n\n"
    _, issues, _ = _input_checks(text, RESOURCES, allow_checkpoint_input=True)
    assert "gaussian_conflicting_checkpoint_geometry" in issues


@pytest.mark.parametrize("units", [
    "Units=(NM,Deg)", "Units=Bohr Units=nm", "Units=(AU,Ang)", "Units=(AU", "Units=Bohr2",
])
def test_unknown_length_options_never_fall_back_to_a_known_unit(tmp_path, units):
    route = "#p HF/STO-3G Opt " + units
    destination = tmp_path / "opt.gjf"
    with pytest.raises(ValueError, match="coordinate_units"):
        write_gaussian_input("opt", {"output_path": destination, "route": route, "coordinates": "O 0. 0. 1."})
    assert not destination.exists()
    with pytest.raises(ValueError, match="coordinate_units"):
        candidate_length_factor(route)
    text = OPT.replace("#p HF/STO-3G Opt", route)
    _, issues, _ = _input_checks(text, RESOURCES)
    assert any("coordinate_units" in issue for issue in issues)
    assert GaussianWorkbenchAdapter().read_structure("opt.gjf", text.encode())["blockers"]


@pytest.mark.parametrize("units", ["Units=(AU,Deg)", "Units=Bohr", "Units=(Angstroms,Rad)", "Units=Deg"])
def test_candidate_length_conversion_round_trip(units):
    text = render_gaussian_input("opt", {
        "candidate_id": "water", "coordinates": "O 0 0 0\nH 0 0 0.97\nH 0.938 0 -0.244",
        "route": "#p HF/STO-3G Opt " + units,
    }).text
    geometry = GaussianWorkbenchAdapter().read_structure("water.gjf", text.encode())
    assert not geometry["blockers"]
    assert geometry["positions"][1][2] == pytest.approx(0.97, abs=1e-10)
    assert geometry["positions"][2] == pytest.approx([0.938, 0, -0.244], abs=1e-10)


def test_link1_guess_read_cannot_use_unrelated_file():
    text = OPT + "--Link1--\n" + OPT.replace("opt.chk", "foreign.chk").replace(" Opt\n", " Guess=(Mix,Read)\n")
    assert "gaussian_link1_checkpoint_not_produced_by_previous_step" in audit_input_text(
        {"text": text}, kind="link1",
    )["blockers"]
    _, issues, _ = _input_checks(text, RESOURCES, allow_checkpoint_input=True)
    assert "gaussian_link1_checkpoint_not_produced_by_previous_step" in issues


def test_link1_geometry_scope_is_per_step():
    first = OPT.replace("Water", "Water without Geom=AllCheck")
    assert not audit_input_text({"text": first})["checkpoint_geometry"]
    link = "%chk=opt.chk\n%mem=1GB\n%nprocshared=1\n# HF/STO-3G "
    text = first + "--Link1--\n" + link + "Freq\n Geom=(NoCrowd,AllCheck)\n\n--Link1--\n" + link + (
        "Pop=Full Geom=Check\n\nCation\n\n1 2\n\n"
    )
    assert not audit_input_text({"text": text}, kind="link1")["blockers"]
    _, issues, checks = _input_checks(text, RESOURCES, allow_checkpoint_input=True)
    assert not issues and checks == ["opt.chk"]


def test_route_comments_end_before_next_line_in_linked_geometry(tmp_path):
    route = "# HF/STO-3G ! Units=nm Geom=Check\n Geom=AllCheck Guess=Read Freq"
    step = "%chk=opt.chk\n%mem=1GB\n%nprocshared=1\n" + route + "\n\n"
    path = tmp_path / "opt.gjf"
    output = write_gaussian_input("link1", {"sections": [OPT, step], "output_path": path})
    assert output["status"] == "ok" and route in path.read_text()
    audit, issues, _ = _input_checks(path.read_text(), RESOURCES, allow_checkpoint_input=True)
    assert not issues and audit["route_lines"][-1] == "# HF/STO-3G Geom=AllCheck Guess=Read Freq"


@pytest.mark.parametrize(("option", "reason"), [
    ("Guess=(Mix,Read)", "gaussian_link1_checkpoint_not_produced_by_previous_step"),
    ("Units=(NM,Deg)", "gaussian_coordinate_units_not_supported"),
])
def test_continued_keywords_after_comment_are_checked(option, reason):
    second = OPT.replace("opt.chk", "other.chk").replace(" Opt\n", " SP ! comment\n " + option + "\n")
    text = OPT + "--Link1--\n" + second
    assert reason in audit_input_text({"text": text}, kind="link1")["blockers"]
    _, issues, _ = _input_checks(text, RESOURCES, allow_checkpoint_input=True)
    assert reason in issues


@pytest.mark.parametrize(("option", "reason"), [
    ("AllCheck", "geom_allcheck_requires_empty_molecule_section"),
    ("Check", "geom_check_requires_title_charge_and_multiplicity"),
])
def test_link1_cannot_silently_override_inherited_geometry(tmp_path, option, reason):
    output = tmp_path / "opt.gjf"
    second = OPT.replace(" Opt\n", f" Freq Geom={option}\n")
    result = write_gaussian_input("link1", {"sections": [OPT, second], "output_path": output})
    assert reason in result["blockers"] and not output.exists()


def test_ionic_electron_count_is_already_charge_adjusted():
    ion = audit_charge_multiplicity({"charge": 1, "multiplicity": 2, "electron_count": 9})
    assert ion["status"] == "PASS" and not ion["warnings"]
    for count in (0, 10):
        result = audit_charge_multiplicity({"charge": 1, "multiplicity": 2, "electron_count": count})
        assert "charge_multiplicity_electron_parity_mismatch" in result["blockers"]
    assert audit_charge_multiplicity({"electron_count": 1, "multiplicity": 4})["status"] == "BLOCK"


@pytest.mark.parametrize(("line", "issue"), [
    ("B 1 4 1.0 S 3 0.1", "modredundant_atom_index_invalid"),
    ("B 1 1 F", "modredundant_atom_index_invalid"),
    ("A 1 2 0 F", "modredundant_atom_index_invalid"),
    ("B 1 2 1.0 S 0 0.1", "modredundant_scan_grid_invalid"),
    ("B 1 2 1.0 S 2 1e999", "modredundant_scan_grid_invalid"),
    ("B 1 2 1.0 S 2", "modredundant_scan_grid_invalid"),
    ("A 2 1 3 100.0 S 3 -2.0", None),
])
def test_modredundant_grid_and_freeze_use_current_atom_count(line, issue):
    text = OPT.replace(" Opt\n", " Opt=ModRedundant\n") + line + "\n\n"
    audit, issues, _ = _input_checks(text, RESOURCES, allow_checkpoint_input=True)
    if issue is None:
        assert not issues
    else:
        assert issue in issues and audit["modredundant_findings"][0]["finding"] == issue


def test_link1_modredundant_does_not_use_first_step_atom_count():
    first = OPT.replace("O 0. 0. 0.\n", "")
    second = OPT.replace(" Opt\n", " Opt=ModRedundant\n") + "B 1 3 1.0 S 3 0.1\n\n"
    assert not audit_input_text({"text": first + "--Link1--\n" + second}, kind="link1")["blockers"]
    invalid = second.replace("B 1 3", "B 1 4")
    result = audit_input_text({"text": first + "--Link1--\n" + invalid}, kind="link1")
    assert result["modredundant_findings"][0]["atom_count"] == 3
    assert result["link1_steps"][1]["blockers"] == ["modredundant_atom_index_invalid"]


@pytest.mark.parametrize("field", ["coordinates", "title", "checkpoint"])
def test_recovery_does_not_write_another_job(tmp_path, field):
    path = tmp_path / "recover.gjf"
    request = dict(output_path=path, failure_class="scf_convergence", route="# HF/STO-3G Opt",
                   coordinates="H 0. 0. 0.\nH 0. 0. 0.7", charge=0, multiplicity=1)
    request[field] = str(request.get(field, "H2")) + "\n\n--Link1--\n" + OPT
    result = render_recovery_input(request)
    assert result["status"] == "BLOCK" and not path.exists()
    assert "gaussian_recovery_requires_single_explicit_model" in result["blockers"]
