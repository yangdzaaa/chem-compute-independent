"""Static collinear comparisons bind the last printed projection, not just E0."""

from __future__ import annotations

from pathlib import Path

import pytest
from chem_compute_vasp.magnetic_seeds import compare_spin_seeds, read_collinear_site_moments

_STRUCTURE = "cell\n1\n6 0 0\n0 6 0\n0 0 6\nNi H\n1 1\nCartesian\n0 0 0\n0 0 1\n"
_EDIFF = "aborting loop because EDIFF is reached\n"


def _table(a: float, b: float) -> str:
    return (
        " magnetization (x)\n\n# of ion s p d tot\n-----\n"
        f" 1 0 0 {a} {a}\n 2 {b} 0 0 {b}\n-----\ntot {b} 0 {a} {a + b}\n"
    )


def _static(
    path: Path, seed: str, moments: tuple[float, float], energy: str = "-10.500", *, identity: bool = True,
) -> Path:
    path.mkdir()
    (path / "POSCAR").write_text(_STRUCTURE)
    (path / "CONTCAR").write_text(_STRUCTURE)
    if identity:
        (path / "POTCAR").write_text("synthetic identity")
    (path / "KPOINTS").write_text("mesh\n0\nGamma\n1 1 1\n0 0 0\n")
    (path / "INCAR").write_text(f"NSW=0\nISTART=0\nICHARG=2\nISPIN=2\nMAGMOM={seed}\n")
    (path / "OUTCAR").write_text(
        "vasp.6.2.1\nVRHFIN = Ni:\nVRHFIN = H:\nions per type = 1 1\nNIONS = 2\n"
        f"ISPIN = 2\nMAGMOM = {seed}\nNELECT = 11\nIteration 1( 1)\n"
        f"number of electron 11 magnetization 0\n{_EDIFF}{_table(*moments)}"
        "POSITION TOTAL-FORCE (eV/Angst)\n---\n0 0 0 0 0 0\n0 0 1 0 0 0\n---\n"
        f"energy(sigma->0) = {energy}\nGeneral timing and accounting informations\n"
    )
    return path


@pytest.fixture
def pair(tmp_path: Path) -> list[Path]:
    return [
        _static(tmp_path / "up", "1 -1", (0.4, -0.4)),
        _static(tmp_path / "down", "-1 1", (-0.4, 0.4), "-10.498"),
    ]


def test_cell_zero_does_not_erase_opposite_sites_or_near_degenerate_solutions(pair: list[Path]) -> None:
    result = compare_spin_seeds(pair, [2], .002)
    assert result["status"] == "compared"
    assert result["wavefunction_stability"] == result["ground_state"] == "not_evaluated"
    assert result["sites_in_run_order"] == {
        "2": {"seed_mu_b": [-1, 1], "final_projected_mu_b": [-.4, .4]}
    }
    assert [row["fragment_moment_mu_b"] for row in result["runs"]] == [-.4, .4]
    assert [row["printed_projection_group"] for row in result["runs"]] == [1, 2]
    assert result["runs"][1]["delta_energy_ev"] == .002
    for row in result["runs"]:
        assert row["state_change"] == "retained" and row["opposite_site_signs"]
        assert row["cell_moment_mu_b"] == 0 and row["near_degenerate"]
        assert row["species"] == ["Ni", "H"] and row["species_check"] == "matched"
    reverse = compare_spin_seeds(pair[::-1], [2, 1], .001)
    assert reverse["indices_1based"] == [2, 1]
    assert reverse["sites_in_run_order"]["2"]["final_projected_mu_b"] == [.4, -.4]
    assert reverse["runs"][0]["near_degenerate"] is False
    assert reverse["runs"][0]["fragment_moment_mu_b"] == 0


@pytest.mark.parametrize(("seed", "moments", "change", "lost", "flipped", "polarized"), [
    ("-1 1", (0, 0), "collapsed", [1, 2], [], []),
    ("-1 1", (0, .4), "partial_collapse", [1], [], []),
    ("2*1", (.4, -.4), "reordered", [], [2], []),
    ("-1 1", (.4, -.4), "global_reversal", [], [1, 2], []),
    ("0 0", (.4, -.4), "polarized_from_zero", [], [], [1, 2]),
    ("2*0", (0, 0), "zero_at_print_precision", [], [], []),
    (".5 0", (.4, -.4), "induced_moments", [], [], [2]),
    ("-1D+00 1D+00", (-.001, .001), "retained", [], [], []),
])
def test_printed_signs_not_magnitudes_or_selected_fragment_alone(
    tmp_path: Path, pair: list[Path], seed: str, moments: tuple[float, float], change: str,
    lost: list[int], flipped: list[int], polarized: list[int],
) -> None:
    other = _static(tmp_path / "trial", seed, moments)
    result = compare_spin_seeds([pair[0], other], [2], 0)
    assert result["status"] == "compared"
    row = result["runs"][1]
    assert row["state_change"] == change
    assert row["zeroed_sites_1based"] == lost
    assert row["sign_reversed_sites_1based"] == flipped
    assert row["polarized_sites_1based"] == polarized
    assert row["final_projected_mu_b"] == list(moments)
    assert row["printed_projection_group"] == (1 if moments == (.4, -.4) else 2)
    assert row["near_degenerate"]


@pytest.mark.parametrize("position", ["after", "both"])
def test_same_final_projection_after_force_and_optional_repeat(pair: list[Path], position: str) -> None:
    out = pair[1] / "OUTCAR"
    table = _table(-.4, .4)
    body = out.read_text()
    if position == "after":
        body = body.replace(table, "")
    out.write_text(body.replace("General timing", table + "General timing"))
    result = compare_spin_seeds(pair, [1], .002)
    assert result["status"] == "compared"
    single = read_collinear_site_moments(pair[1])
    assert single["moments_mu_b"] == result["runs"][1]["final_projected_mu_b"] == [-.4, .4]
    assert single["table_count_final_iteration"] == (2 if position == "both" else 1)


@pytest.mark.parametrize(("name", "before", "after"), [
    ("OUTCAR", "General timing", _table(.4, -.4) + "General timing"),
    ("OUTCAR", "General timing", _table(-.4, .4).split(" 2 ")[0] + "General timing"),
    ("OUTCAR", "General timing", "magnetization (x\nGeneral timing"),
    ("OUTCAR", "General timing", "Iteration 1( 2)\n" + _EDIFF + "General timing"),
    ("OUTCAR", _EDIFF, _table(-.4, .4) + _EDIFF),
    ("OUTCAR", "tot 0.4 0 -0.4 0.0", "tot 0.4 0 -0.4 1.0"),
    ("OUTCAR", "2 0.4 0 0 0.4", "2 0.4 0 0.4"),
    ("OUTCAR", "2 0.4 0 0 0.4", "1 0.4 0 0 0.4"),
    ("OUTCAR", "VRHFIN = H:", "VRHFIN = O:"),
    ("OUTCAR", "0 0 1 0 0 0", "0 0 2 0 0 0"),
    ("OUTCAR", "MAGMOM = -1 1", "MAGMOM = 1 -1"),
    ("OUTCAR", "ISPIN = 2", "ISPIN = 2\nICHARG = 1"),
    ("CONTCAR", "0 0 0\n0 0 1\n", "0 0 1\n0 0 0\n"),
])
def test_wrong_or_incomplete_endpoint_cannot_bind_to_requested_fragment(
    pair: list[Path], name: str, before: str, after: str,
) -> None:
    path = pair[1] / name
    body = path.read_text()
    assert before in body
    path.write_text(body.replace(before, after))
    result = compare_spin_seeds(pair, [2], .002)
    assert result["status"] == "not_evaluated"
    assert result["runs"][1]["state_change"] == "unknown"
    assert result["sites_in_run_order"]["2"]["final_projected_mu_b"] == [-.4, None]
    assert all(row["delta_energy_ev"] is None for row in result["runs"])
    path.write_text(body)
    assert compare_spin_seeds(pair, [2], .002)["status"] == "compared"


@pytest.mark.parametrize(("marker", "status"), [("", "unknown"), ("EDIFF was not reached\n", "unconverged")])
def test_scf_uncertainty_is_not_a_collapsed_state(pair: list[Path], marker: str, status: str) -> None:
    output = pair[1] / "OUTCAR"
    output.write_text(output.read_text().replace(_EDIFF, marker))
    result = compare_spin_seeds(pair, [2], .002)
    assert result["status"] == "not_evaluated"
    row = result["runs"][1]
    assert row["scf_status"] == status and row["state_change"] == "unknown"
    assert row["energy_sigma0_ev"] == -10.498
    assert row["near_degenerate"] is None


def test_defaults_and_duplicate_outputs_cannot_stand_in_for_a_seed_pair(pair: list[Path]) -> None:
    output = pair[1] / "OUTCAR"
    body = output.read_text()
    output.write_text(body.replace("NELECT = 11", "NELECT = 10"))
    result = compare_spin_seeds(pair, [1], .002)
    assert result["status"] == "not_evaluated"
    assert result["differences_in_run_order"]["executed_method.NELECT"] == ["11", "10"]
    assert all(row["delta_energy_ev"] is None for row in result["runs"])
    output.write_text((pair[0] / "OUTCAR").read_text())
    result = compare_spin_seeds(pair, [1], .002)
    assert "duplicate_spin_output" in result["blockers"]
    assert all(row["state_change"] == "unknown" for row in result["runs"])
    assert result["sites_in_run_order"]["1"]["final_projected_mu_b"] == [None, None]


def test_fragment_identity_is_one_based_unique_and_complete(pair: list[Path]) -> None:
    for indices in ([0], [1, 1], [True], []):
        with pytest.raises(ValueError, match="unique_one_based"):
            compare_spin_seeds(pair, indices, .002)
    result = compare_spin_seeds(pair, [1, 3], .002)
    assert result["status"] == "not_evaluated"
    assert all(row["reason"] == "fragment_or_magnetization_size_mismatch" for row in result["runs"])


def test_echo_conflict_prevents_inheritance_of_unrelated_moments(pair: list[Path]) -> None:
    source = pair[1]
    incar = source / "INCAR"
    initial = incar.read_text()
    incar.write_text(initial.replace("-1 1", "1 -1"))
    with pytest.raises(ValueError, match="magnetic_source_seed_mismatch"):
        read_collinear_site_moments(source)
    incar.write_text(initial.replace("-1 1", "-1D+00 1D+00"))
    observed = read_collinear_site_moments(source)
    assert observed["initial_magmom"] == [-1, 1]
    assert observed["seed_evidence"] == "outcar_matched"


def test_no_executed_seed_keeps_readings_without_assigning_a_transition(pair: list[Path]) -> None:
    out = pair[1] / "OUTCAR"
    out.write_text(out.read_text().replace("MAGMOM = -1 1\n", ""))
    row = compare_spin_seeds(pair, [2], .002)["runs"][1]
    assert row["seed_evidence"] == "incar_only" and row["state_change"] == "unknown"
    assert row["opposite_site_signs"] and row["fragment_moment_mu_b"] == .4


def test_restart_is_not_a_magnetic_seed_control_even_if_identical(pair: list[Path]) -> None:
    for path in pair:
        incar = path / "INCAR"
        incar.write_text(incar.read_text().replace("ISTART=0", "ISTART=1"))
    result = compare_spin_seeds(pair, [1], .002)
    assert result["status"] == "not_evaluated"
    assert all(row["reason"] == "spin_fresh_start_required" for row in result["runs"])


def test_no_distinct_control_for_positive_and_negative_zero(tmp_path: Path) -> None:
    a = _static(tmp_path / "a", "-0 0", (0, 0))
    b = _static(tmp_path / "b", "0 0", (0, 0))
    result = compare_spin_seeds([a, b], [1], .002)
    assert result["blockers"] == ["distinct_seeds_required"]


def test_effective_electron_count_cannot_be_overwritten_by_optional_xml(pair: list[Path]) -> None:
    # Both INCARs leave NELECT unset. Only one run's XML contradicts the OUTCAR.
    xml = pair[1] / "vasprun.xml"
    xml.write_text(
        '<modeling><generator><i name="version">6.2.1</i></generator>'
        '<parameters><i name="NELECT">10</i></parameters><calculation>'
        '<energy><i name="e_fr_energy">-10.5</i><i name="e_wo_entrp">-10.496</i>'
        '<i name="e_0_energy">-10.498</i></energy></calculation></modeling>'
    )
    result = compare_spin_seeds(pair, [1], .002)
    assert result["status"] == "not_evaluated"
    assert result["runs"][1]["reason"] == "spin_output_method_conflict:NELECT"
    xml.write_text(xml.read_text().replace(">10<", ">11.0000<"))
    assert compare_spin_seeds(pair, [1], .002)["status"] == "compared"


def _write_method_xml(directory: Path, key: str, value: str, energy: str) -> None:
    tag = "v" if key == "DIPOL" else "i"
    (directory / "vasprun.xml").write_text(
        '<modeling><generator><i name="version">6.2.1</i></generator>'
        f'<parameters><{tag} name="{key}">{value}</{tag}></parameters><calculation>'
        f'<energy><i name="e_fr_energy">{energy}</i><i name="e_wo_entrp">{energy}</i>'
        f'<i name="e_0_energy">{energy}</i></energy></calculation></modeling>'
    )


@pytest.mark.parametrize(("key", "first", "other"), [
    ("IVDW", "0", "12"),
    ("ENCUT", "400", "500"),
    ("ADDGRID", "F", "T"),
    ("DIPOL", "0 0 0", "0 0 0.5"),
    ("EDIFF", "1e-6", "1e-4"),
])
def test_implicit_settings_in_xml_are_part_of_seed_control(pair: list[Path], key, first, other) -> None:
    _write_method_xml(pair[0], key, first, "-10.5")
    _write_method_xml(pair[1], key, other, "-10.498")
    result = compare_spin_seeds(pair, [1], .002)
    assert result["status"] == "not_evaluated"
    assert result["differences_in_run_order"][f"executed_method.{key}"] == [first, other]
    for row in result["runs"]:
        assert row["near_degenerate"] is row["delta_energy_ev"] is None
        assert row["scf_status"] == "converged" and row["opposite_site_signs"]


@pytest.mark.parametrize(("key", "bad", "last"), [
    ("NELECT", "10", "11"),
    ("IVDW", "12", "0"),
    ("ICHARG", "1", "2"),
])
def test_last_effective_value_cannot_hide_conflict(pair: list[Path], key, bad, last) -> None:
    for directory in pair:
        out = directory / "OUTCAR"
        out.write_text(out.read_text().replace("Iteration", f"{key} = {last}\nIteration"))
        if key == "ICHARG":
            incar = directory / "INCAR"
            incar.write_text(incar.read_text().replace("ICHARG=2\n", ""))
    out = pair[1] / "OUTCAR"
    original = out.read_text()
    for prior, status in [(bad, "not_evaluated"), (last + ".00", "compared")]:
        out.write_text(original.replace("Iteration", f"{key} = {prior}\n{key} = {last}\nIteration"))
        result = compare_spin_seeds(pair, [1], .002)
        assert result["status"] == status
        if status == "not_evaluated":
            assert result["runs"][1]["reason"] == f"spin_output_method_conflict:{key}"
            assert result["runs"][1]["state_change"] == "unknown"


def test_xml_cutoff_aliases_allow_numeric_equivalence_but_not_conflicts(pair: list[Path]) -> None:
    _write_method_xml(pair[0], "ENCUT", "400", "-10.5")
    _write_method_xml(pair[1], "ENMAX", "400.0", "-10.498")
    assert compare_spin_seeds(pair, [1], .002)["status"] == "compared"
    xml = pair[1] / "vasprun.xml"
    original = xml.read_text()
    for tag in ("ENCUT", "ENMAX"):
        xml.write_text(original.replace("<parameters>", f'<parameters><i name="{tag}">500</i>'))
        result = compare_spin_seeds(pair, [1], .002)
        assert result["status"] == "not_evaluated"
        assert result["runs"][1]["reason"] == "spin_output_method_conflict:ENCUT"


@pytest.mark.parametrize(("moments", "relation", "sign_change", "changed"), [
    ((-.4, .4), "opposite_printed_projections", "global_reversal", []),
    ((-.5, .4), "different_printed_projections", "global_reversal", [1]),
    ((.4, .4), "different_printed_projections", "reordered", []),
    ((.4, -.4), "identical_printed_projections", "retained", []),
    ((0, 0), "different_printed_projections", "collapsed", [1, 2]),
])
def test_printed_endpoints_are_not_seed_transitions_or_energy_ranks(
    tmp_path, moments, relation, sign_change, changed,
):
    a = _static(tmp_path / "a", "2 1", (.4, -.4), identity=False)
    b = _static(tmp_path / "b", "2 -1", moments, identity=False)
    result = compare_spin_seeds([a, b], [2], 0)
    assert result["status"] == "not_evaluated"
    assert result["blockers"] == ["input_identity_incomplete"]
    assert all(row["delta_energy_ev"] is None for row in result["runs"])
    review = result["runs"][1]["projection_vs_first"]
    assert review["relation"] == relation
    assert review["sign_change"] == sign_change
    assert review["changed_magnitudes_1based"] == changed


def test_zero_and_unbound_endpoints_do_not_imply_reversal(tmp_path):
    a = _static(tmp_path / "a", "2 1", (0, 0), identity=False)
    b = _static(tmp_path / "b", "2 -1", (0, 0), identity=False)

    def read():
        return compare_spin_seeds([a, b], [1], 0)["runs"][1]["projection_vs_first"]

    assert read()["relation"] == "both_zero_at_print_precision"
    poscar = b / "POSCAR"
    poscar.write_text(_STRUCTURE.replace("cell", "other"))
    assert read()["reason"] == "different_poscar_identity"
    poscar.write_text(_STRUCTURE)
    output = a / "OUTCAR"
    output.write_text(output.read_text().replace(_table(0, 0), ""))
    assert read()["relation"] == "unknown" and read()["source"] == "first"
