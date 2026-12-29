"""FCHK observations, coefficient use, and pinned same-state reuse have different scopes."""

import pytest
from chem_compute_core._ester.orbitals import OrbitalError, inspect_wavefunction
from chem_compute_gaussian.checkpoint import checkpoint_geometry
from chem_compute_gaussian.checkpoint_binding import inspect_binding
from packages.chem_compute_core.tests.test_ester_fchk_reference import FCHK
from packages.chem_compute_gaussian.tests.test_checkpoint_state_binding import files, pins


def test_geometry_excerpt_has_no_method_and_a_count_like_title_is_not_a_field(tmp_path):
    path = tmp_path / "geometry.fchk"
    excerpt = f"Number of atoms{' ' * 95}I 2\nCurrent cartesian coordinates R N= 6\n0 0 0 0 0 1.4\n"
    path.write_text(excerpt)
    geometry = checkpoint_geometry(path, buffer_bytes=128, include_state=True)
    assert geometry["coordinate_count_matches_atoms"] and geometry["atom_count"] == 2
    assert not geometry["wavefunction"]["method"] and not geometry["wavefunction"]["basis"]
    path.write_text("Number of atoms I 8\nSP RHF STO-3G\n" + excerpt)
    titled = checkpoint_geometry(path, include_state=True)
    assert titled["coordinate_count_matches_atoms"] and titled["atom_count"] == 2
    assert titled["wavefunction"]["method"] == "RHF"
    path.write_text("Number of atoms I 8\n" + excerpt)
    assert not checkpoint_geometry(path)["coordinate_count_matches_atoms"]


def bind(paths):
    return inspect_binding(*paths, expected=pins(paths), segment_index=0)[0]


@pytest.mark.parametrize(("source", "replacement", "issue"), [
    ("1 0 0 1", "0 0 0 0", "fchk_zero_mo_vector"),
    ("1 0 0 1", "1 0 0 0", "fchk_zero_mo_vector"),
    ("1 0 0 1", "1 0 -2 0", "fchk_dependent_mo_vectors"),
    ("1 0 0 1", "1E-999 0 0 1", "checkpoint_wavefunction_invalid"),
    ("-0.5 0.25", "0 0", "fchk_zero_orbital_energy_axis"),
    ("I   2\nCharge", "I   2\nNumber of atoms I 2\nCharge", "checkpoint_geometry_invalid"),
    ("Number of electrons  I   2", "Number of electrons I 99\nNumber of electrons I 2",
     "fchk_duplicate_electronic_field"),
    ("Number of basis functions  I   2", "Number of basis functions I 2\nNumber of basis functions I 2",
     "fchk_duplicate_electronic_field"),
    ("independent functions  I   2", "independent functions I 1\nNumber of independant functions I 2",
     "fchk_duplicate_electronic_field"),
    ("SCF Energy", "SCF Energy I N= 1\n 0\nSCF Energy", "checkpoint_wavefunction_invalid"),
    ("Alpha MO coefficients", "Alpha MO coefficients I 1\nAlpha MO coefficients", "checkpoint_wavefunction_invalid"),
    ("Beta MO coefficients", "Beta MO coefficients R N= 2\n 1 2\nBeta MO coefficients", "checkpoint_wavefunction_invalid"),
])
def test_rehash_cannot_repair_malformed_state(tmp_path, source, replacement, issue):
    paths = files(tmp_path)
    path = paths[1]
    text = path.read_text()
    assert source in text
    path.write_text(text.replace(source, replacement, 1))
    outcome = bind(paths)
    assert issue in outcome["blockers"] and not outcome["verified"]
    assert outcome["digests_matched"] and outcome["energy_hartree"] == -1.1
    if issue != "checkpoint_geometry_invalid":
        assert checkpoint_geometry(path, buffer_bytes=128)["coordinate_count_matches_atoms"]
    path.write_text(text)
    assert bind(paths)["verified"]


@pytest.mark.parametrize(("append", "issue"), [
    ("Nuclear charges R N= 2\n 0.0 0.0", "fchk_nuclear_charges_inconsistent"),
    ("Nuclear charges R N= 2\n 1.0 2.0", "fchk_nuclear_charges_inconsistent"),
    ("Total SCF Density R N= 3\n 0 0 0", "fchk_scf_density_mismatch"),
    ("Total SCF Density R N= 3\n 2 0 1", "fchk_scf_density_mismatch"),
    ("Spin SCF Density R N= 3\n 1 0 0", "fchk_spin_density_mismatch"),
    ("Total SCF Density R N= 3\n 2 0", "checkpoint_wavefunction_invalid"),
    ("Total SCF Density R N= 3\n 2 0 0\nTotal SCF Density R N= 3\n 2 0 0", "checkpoint_wavefunction_invalid"),
    ("Overlap Matrix R N= 3\n 1 0.2 1", "fchk_mo_overlap_mismatch"),
    ("Overlap Matrix R N= 3\n 1 0", "checkpoint_wavefunction_invalid"),
    ("Overlap Matrix R N= 3\n 1 2 1", "fchk_overlap_invalid"),
    ("Alpha Orbital Occupation Numbers R N= 2\n 1 1", "fchk_occupations_inconsistent"),
    ("Alpha Orbital Occupation Numbers R N= 2\n 0 1", "fchk_occupations_inconsistent"),
])
def test_overlap_and_density_do_not_blindly_trust_dimensions(tmp_path, append, issue):
    paths = files(tmp_path)
    path = paths[1]
    path.write_text(path.read_text() + append + "\n")
    evidence = bind(paths)
    assert not evidence["verified"] and issue in evidence["blockers"]
    assert checkpoint_geometry(path)["coordinate_count_matches_atoms"]


def test_metric_orthogonality_and_scf_density_with_nonunit_euclidean_norm(tmp_path):
    paths = files(tmp_path)
    path = paths[1]
    raw = path.read_text().replace("1 0 0 1", "1 0 -0.75 1.25")
    path.write_text(raw)
    report = bind(paths)
    assert report["verified"]
    assert report["formatted_state"]["orbital_checks"]["overlap"] == "not_present"
    path.write_text(raw + """Overlap Matrix R N= 3
 1 .6 1
Total SCF Density R N= 3
 2 0 0
Spin SCF Density R N= 3
 0 0 0
Nuclear charges R N= 2
 1 1
""")
    report = bind(paths)
    assert report["verified"], report["blockers"]
    checks = report["formatted_state"]["orbital_checks"]
    assert checks["overlap"] == checks["scf_density"] == checks["spin_density"] == "consistent"


def test_two_complete_spin_axes_must_allow_a_common_ao_metric(tmp_path):
    paths = files(tmp_path)
    path = paths[1]
    raw = path.read_text() + "Total SCF Density R N= 3\n 2 0 0\n"
    path.write_text(raw.replace("1 0 0 1", "1 0 0 2", 1))
    receipt = bind(paths)
    assert "fchk_inconsistent_spin_metric" in receipt["blockers"]
    checks = receipt["formatted_state"]["orbital_checks"]
    assert checks["scf_density"] == "consistent" and checks["overlap"] == "not_present"
    assert checks["spin_metric"] == "mismatch"
    # Changing an orbital's phase is physically irrelevant.
    path.write_text(raw.replace("1 0 0 1", "1 0 0 -1", 1))
    restored = bind(paths)
    assert restored["verified"]
    assert restored["formatted_state"]["orbital_checks"]["spin_metric"] == "compatible"


def test_partial_frontier_is_not_an_implicit_mo_matrix(tmp_path):
    chk, path, log = files(tmp_path)
    path.write_text(path.read_text().split("Alpha MO coefficients")[0])
    result = checkpoint_geometry(path)
    assert not result["orbital_error"] and result["coordinate_count_matches_atoms"]
    assert not bind((chk, path, log))["verified"]


@pytest.mark.parametrize("replacement", ["0 0 0 0", "1 0 0 0", "1 0 -1 0"])
def test_multiwfn_metadata_also_rejects_unusable_orbital_vectors(tmp_path, replacement):
    path = tmp_path / "h.fchk"
    path.write_text(FCHK)
    assert inspect_wavefunction(path)["basisCount"] == 2
    line = FCHK.split("Alpha MO coefficients")[1].splitlines()[1]
    path.write_text(FCHK.replace(line, " " + replacement))
    with pytest.raises(OrbitalError, match="coefficient"):
        inspect_wavefunction(path)


def test_duplicate_scf_energy_is_not_reported_as_an_observation(tmp_path):
    paths = files(tmp_path)
    path = paths[1]
    path.write_text(path.read_text() + "SCF Energy R -1.1\n")
    record = checkpoint_geometry(path, buffer_bytes=128)
    assert record["coordinate_count_matches_atoms"]
    assert record["scf_energy_hartree"] is None
    assert not bind(paths)["verified"]


def test_reduced_basis_uses_the_independent_orbital_count(tmp_path):
    paths = files(tmp_path)
    path = paths[1]
    path.write_text(path.read_text().replace("basis functions  I   2", "basis functions  I   3")
                    .replace("N=  4\n 1 0 0 1", "N=  6\n 1 0 0 0 1 0")
                    + "Overlap Matrix R N= 6\n 1 0 1 0 0 0\n")
    evidence = bind(paths)
    assert evidence["verified"]
    assert evidence["formatted_state"]["orbital_checks"]["overlap"] == "consistent"


def test_larger_than_dense_budget_still_checks_every_mo_vector(tmp_path):
    paths = files(tmp_path)
    path = paths[1]
    row = "1 " + "0 " * 256
    other = "0 1 " + "0 " * 255
    raw = path.read_text().replace("basis functions  I   2", "basis functions  I   257")
    raw = raw.replace("N=  4\n 1 0 0 1", "N=  514\n " + row + "\n " + other)
    path.write_text(raw)
    receipt = bind(paths)
    assert receipt["verified"]
    assert receipt["formatted_state"]["orbital_checks"]["rank"] == "not_checked"
    path.write_text(raw.replace(other, "0 " * 257))
    assert "fchk_zero_mo_vector" in bind(paths)["blockers"]


def test_post_hf_does_not_reinterpret_total_as_scf_or_demand_scf_occupations(tmp_path):
    paths = files(tmp_path)
    path = paths[1]
    text = path.read_text().replace("SP UHF", "SP UMP2")
    path.write_text(text + "Total Energy R -1.25\nTotal SCF Density R N= 3\n 1 0 1\n"
                    "Alpha Orbital Occupation Numbers R N= 2\n 0.9 0.1\n")
    result = checkpoint_geometry(path)
    assert result["coordinate_count_matches_atoms"]
    assert result["scf_energy_hartree"] == -1.1 and result["total_energy_hartree"] == -1.25
    assert result["orbital_checks"]["scf_density"] == "not_checked"
    assert result["orbital_error"] == "fchk_noncanonical_occupations"
    assert not bind(paths)["verified"]


def test_unrestricted_header_needs_two_channels_before_native_use(tmp_path):
    path = tmp_path / "missing.fchk"
    path.write_text(FCHK.replace("RHF", "UHF"))
    with pytest.raises(OrbitalError, match="beta"):
        inspect_wavefunction(path)


@pytest.mark.parametrize("bad", [
    "1 0 0 1\n 1 2", "1 0 0 1\n -0.1", "1 0 0 1\n 1E-900", "1 0 0 1\n NaN",
])
def test_native_rejects_trailing_undeclared_coefficients(tmp_path, bad):
    path = tmp_path / "broken.fchk"
    line = FCHK.split("Alpha MO coefficients")[1].splitlines()[1]
    path.write_text(FCHK.replace(line, " " + bad))
    with pytest.raises(OrbitalError):
        inspect_wavefunction(path)


def test_wrong_occupations_are_not_masked_by_a_matching_total(tmp_path):
    path = tmp_path / "overfilled.fchk"
    raw = FCHK.replace("Number of alpha electrons          I 1", "Number of alpha electrons I 0")
    raw = raw.replace("Number of beta electrons           I 1", "Number of beta electrons I 2")
    path.write_text(raw)
    assert checkpoint_geometry(path)["orbital_error"] == "fchk_spin_counts_inconsistent"
    with pytest.raises(OrbitalError):
        inspect_wavefunction(path)


@pytest.mark.parametrize(("bad", "issue"), [
    ("Current cartesian coordinates R N= *****", "checkpoint_geometry_invalid"),
    ("Total Energy R -1.2", "checkpoint_hf_total_energy_mismatch"),
    ("Alpha MO coefficients R N=", "checkpoint_wavefunction_invalid"),
    ("Number of electrons I", "checkpoint_wavefunction_invalid"),
    ("Current cartesian coordinates I 6", "checkpoint_geometry_invalid"),
])
def test_scoped_bad_field_does_not_change_printed_scf(tmp_path, bad, issue):
    paths = files(tmp_path)
    path = paths[1]
    path.write_text(path.read_text() + bad + "\n")
    receipt = bind(paths)
    assert not receipt["verified"] and issue in receipt["blockers"]
    assert receipt["formatted_state"]["scf_energy_hartree"] == -1.1
    assert checkpoint_geometry(path)["coordinate_count_matches_atoms"] == ("coordinates" not in bad)


@pytest.mark.parametrize("bad", [
    "Alpha MO coefficients R N= *****", "Beta MO coefficients R N=",
    "Number of independent functions I 2\nNumber of independant functions I 2",
    "Number of electrons R 2", "Number of electrons I",
])
def test_native_rejects_invalid_or_second_declaration_even_if_dimensions_match(tmp_path, bad):
    path = tmp_path / "duplicate.fchk"
    path.write_text(FCHK + bad + "\n")
    with pytest.raises(OrbitalError):
        inspect_wavefunction(path)


@pytest.mark.parametrize("bad", [
    " 0 0 0", " 0.8 0.8 0.8", " 0.727108216 0.727108216",
])
def test_native_canonical_hf_must_agree_with_scf_density(tmp_path, bad):
    path = tmp_path / "hf.fchk"
    path.write_text(FCHK.rsplit("\n", 2)[0] + "\n" + bad + "\n")
    with pytest.raises(OrbitalError):
        inspect_wavefunction(path)


def test_native_can_read_molecular_orbitals_without_assuming_a_post_hf_density(tmp_path):
    path = tmp_path / "mp2.fchk"
    path.write_text(FCHK.replace("RHF", "RMP2").replace("7.27108216E-01", "0.45"))
    assert inspect_wavefunction(path)["basisCount"] == 2


def test_native_beta_energy_axis_cannot_be_shortened_along_with_coefficients(tmp_path):
    path = tmp_path / "shorter.fchk"
    text = FCHK.replace("RHF", "UHF") + "Beta Orbital Energies R N= 1\n -0.4\nBeta MO coefficients R N= 2\n 0.6 0.6\n"
    path.write_text(text)
    with pytest.raises(OrbitalError):
        inspect_wavefunction(path)


@pytest.mark.parametrize("nuclei", ["0 0", "1 0", "0 2", "2 -1", "1 1 1"])
def test_native_checks_explicit_nuclei_against_atoms_and_represented_electrons(tmp_path, nuclei):
    path = tmp_path / "nuclei.fchk"
    path.write_text(FCHK + f"Nuclear charges R N= 2\n {nuclei}\n")
    with pytest.raises(OrbitalError):
        inspect_wavefunction(path)


def test_effective_nuclei_need_not_equal_atomic_numbers_for_native_analysis(tmp_path):
    path = tmp_path / "core.fchk"
    raw = FCHK.replace("Atomic numbers                     I N= 2\n 1 1", "Atomic numbers I N= 2\n 3 1")
    path.write_text(raw + "Nuclear charges R N= 2\n 1 1\nECP-RNFroz R N= 2\n 2 0\n")
    assert inspect_wavefunction(path)["atoms"][0]["atomicNumber"] == 3


def test_failed_alignment_is_local_to_the_checkpoint_geometry(tmp_path, monkeypatch):
    from numpy.linalg import LinAlgError

    from chem_compute_core import molecular_irc

    paths = files(tmp_path)

    def failed(*args):
        raise LinAlgError("alignment failed")

    with monkeypatch.context() as scoped:
        scoped.setattr(molecular_irc, "_rmsd", failed)
        outcome = bind(paths)
        assert not outcome["verified"] and "checkpoint_geometry_invalid" in outcome["blockers"]
        assert outcome["energy_hartree"] == -1.1 and outcome["energy_residual_hartree"] == 0.0
    assert bind(paths)["verified"]
