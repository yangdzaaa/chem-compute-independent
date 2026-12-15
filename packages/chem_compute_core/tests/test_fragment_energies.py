import pytest
from chem_compute_core.molecular_fragments import fragment_energies


def example():
    xyz = [[0, 0, 0], [0, 0, 0.74], [3, 0, 0], [3, 0, 0.74]]

    def record(ids, energy, label, ghosts=()):
        return dict(
            source=label,
            energy=energy,
            unit="hartree",
            method="HF",
            basis="def2-SVP",
            environment="gas",
            charge=0,
            multiplicity=1,
            atom_indices=ids,
            ghost_indices=list(ghosts),
            atomnos=[1] * len(ids),
            xyz_angstrom=[xyz[i].copy() for i in ids],
        )

    fragments = []
    for label, ids, other in [("A", [0, 1], [2, 3]), ("B", [2, 3], [0, 1])]:
        relaxed = record(ids, -1.002, label + "-relaxed")
        relaxed["xyz_angstrom"][1][2] = 0.75
        relaxed["optimized"] = True
        fragments.append(
            dict(
                label=label,
                frozen=record(ids, -1, label + "-frozen"),
                ghost=record(ids, -1.005, label + "-ghost", other),
                relaxed=relaxed,
            )
        )
    return dict(
        complex_energy_kind="uncorrected_electronic",
        complex=record([0, 1, 2, 3], -2.05, "dimer"),
        fragments=fragments,
    )


def test_declared_units_and_raw_energy_only():
    args = example()
    args["complex"].update(energy=-2.05 * 27.211386246, unit="eV")
    assert fragment_energies(args)["binding_cp"]["hartree"] == pytest.approx(-0.036)
    args["complex_energy_kind"] = "corrected"
    with pytest.raises(ValueError):
        fragment_energies(args)


def test_counterpoise_and_deformation():
    args = example()
    result = fragment_energies(args)
    assert result["interaction_raw"]["hartree"] == pytest.approx(-0.05)
    assert result["bsse"]["hartree"] == pytest.approx(0.01)
    assert result["interaction_cp"]["hartree"] == pytest.approx(-0.04)
    assert result["binding_cp"]["hartree"] == pytest.approx(-0.036)
    assert result["binding_raw"]["hartree"] == pytest.approx(-0.046)
    assert result["deformation"]["hartree"] == pytest.approx(0.004)
    assert result["interaction_cp"]["kcal_mol"] == pytest.approx(-25.10038, rel=1e-5)
    for f in args["fragments"]:
        del f["relaxed"]
    assert "binding_cp" not in fragment_energies(args)
    for f in args["fragments"]:
        del f["ghost"]
    assert "interaction_cp" not in fragment_energies(args)


@pytest.mark.parametrize(
    ("role", "key", "bad"),
    [
        ("ghost", "ghost_indices", []),
        ("ghost", "atom_indices", [2, 3]),
        ("frozen", "atomnos", [8, 8]),
        ("relaxed", "method", "MP2"),
        ("relaxed", "charge", 1),
        ("relaxed", "optimized", False),
        ("ghost", "basis", "def2-TZVP"),
        ("ghost", "multiplicity", 3),
        ("ghost", "unit", "kcal"),
        ("frozen", "xyz_angstrom", [[0, 0, 0], [0, 0, 1]]),
        ("frozen", "energy", float("nan")),
        ("ghost", "source", "A-frozen"),
        ("ghost", "environment", "water"),
    ],
)
def test_incompatible_fragments(role, key, bad):
    args = example()
    args["fragments"][0][role][key] = bad
    with pytest.raises(ValueError):
        fragment_energies(args)


def test_summaries_are_cross_checks_not_an_extra_correction():
    args = example()
    summary = dict(
        counterpoise_corrected_energy_hartree=-2.04,
        bsse_energy_hartree=0.01,
        fragment_sum_hartree=-2,
    )
    assert fragment_energies(args, summary)["binding_cp"]["hartree"] == pytest.approx(-0.036)
    args["complex"]["energy"] = -2.04
    with pytest.raises(ValueError):
        fragment_energies(args, summary)
    args = example()
    args["complex"]["corrected"] = True
    with pytest.raises(ValueError):
        fragment_energies(args)
    args = example()
    del args["fragments"][0]["ghost"]
    with pytest.raises(ValueError):
        fragment_energies(args)
