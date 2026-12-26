"""Conservation and source identity for native postprocessing, with no external executables."""

from __future__ import annotations

import hashlib
import io
import math

import numpy as np
import pytest
from chem_compute_core._ester import gxtb_molden, multiwfn_resources
from chem_compute_core._ester import orbitals as mo
from chem_compute_core._ester import wavefunction_analysis as wf
from chem_compute_core._ester.multiwfn_progress import NativeProgressScanner, native_output_lines
from chem_compute_core._ester.surface_analysis import read_scalar_cube

HE = """[Molden Format]
[Title]
He test: normalized primitive s, exponent 1 bohr^-2
[Atoms] AU
He 1 2 0.0 0.0 0.0
[GTO]
1 0
s 1 1.00
  1.000000 1.000000

[MO]
 Sym= A
 Ene= -0.50000000
 Spin= Alpha
 Occup= 2.000000
 1 1.00000000
"""
GRID = dict(originBohr=[-1.0] * 3, axesBohr=np.eye(3).tolist(), dimensions=[2] * 3)


@pytest.mark.parametrize("units, origin", [("AU", 1.0), ("Angs", 0.529177210903)])
def test_cartesian_valence_normalization_preserves_effective_nuclei(tmp_path, units, origin):
    # An analytic, doubly occupied normalized exp(-r²) on a two-electron
    # effective nucleus. Include unoccupied p, d and f basis functions.
    raw = (
        f"[Molden Format]\n[Title]\ntblite output\n[Atoms] {units}\nBe 1 2 {origin} 0 0\n"
        "[GTO]\n1 0\n" + "".join(f"{shell} 1 1.0\n1.0 2.5\n" for shell in "spdf")
        + "[MO]\nSym= A\nEne= -0.5\nSpin= Alpha\nOccup= 2\n"
        + f"1 {(2 / math.pi) ** 0.75 / 2.5:.16g}\n" + "".join(f"{i} 0\n" for i in range(2, 21))
    ).encode()
    atoms = [dict(element="Be", x=0.529177210903, y=0, z=0)]
    derived, proof = gxtb_molden.convert(raw, atoms, charge=0, uhf=0)
    assert proof["originalSha256"] == hashlib.sha256(raw).hexdigest()
    assert proof["derivedSha256"] == hashlib.sha256(derived).hexdigest()
    assert proof["basisCount"] == 20 and proof["representedElectrons"] == 2
    assert proof["overlapCovarianceMaxError"] < 1e-12
    assert proof["relativeOrbitalValueDifference"] < 1e-12
    path = tmp_path / "converted.molden"
    path.write_bytes(derived)
    inspected = mo.inspect_wavefunction(path)
    atom, = inspected["atoms"]
    assert atom["atomicNumber"] == 4 and atom["effectiveNuclearCharge"] == 2
    np.testing.assert_allclose(atom["positionBohr"], [1, 0, 0], atol=1e-12)
    original = b"isupplyEDF= 1 // local\n"
    settings, model = multiwfn_resources.gxtb_valence_settings(original, inspected)
    assert model["nativeDensityRepresentation"] == "valence-only" and model["effectiveNuclearCharges"] == [2]
    assert b"isupplyEDF= 0" in settings
    assert multiwfn_resources.gxtb_valence_settings(original, {"format": "fchk"}) == (original, None)
    for altered, charge, uhf in [(raw, 1, 0), (raw, 0, 2), (raw.replace(b"2.5", b"2.0"), 0, 0),
                                 (raw.replace(b"[MO]", b"[5D]\n[MO]"), 0, 0)]:
        with pytest.raises(ValueError):
            gxtb_molden.convert(altered, atoms, charge=charge, uhf=uhf)


def test_native_percent_observation_never_replaces_scientific_output():
    events = []
    scanner = NativeProgressScanner(events.append)
    scanner.feed("Atom contribution 25%\nProgress: [#--] 3")
    scanner.feed("3%\rProgress: [#--] 33%\rProgress: [###] 100%\n")
    scanner.feed("Threshold: 12%\nProgress: [---] 0%\r")
    assert [(e["stageId"], e["measure"]["value"]) for e in events] == [
        ("native-grid:0", 33), ("native-grid:0", 100), ("native-grid:1", 0)]
    raw = b"Progress: [#--] 33%\r" * 300 + b"\nIntegral = 2.0"

    def broken_observer(_):
        raise RuntimeError("progress consumer disconnected")

    assert b"".join(native_output_lines(io.BytesIO(raw), broken_observer)) == raw


CUBE = """psi
z fast
1 -1 -1 -1
2 1 0 0
2 0 1 0
2 0 0 1
2 2.0 0.000000 0.000000 0.000000
1.0D-1 2 3 4
5 6 7 8
"""


def helium(tmp_path, text=HE):
    path = tmp_path / "he.molden"
    path.write_text(text, encoding="utf-8")
    return mo.inspect_wavefunction(path)


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ("[GTO]", "[Cell] Angs\n5 5 5 90 90 90\n[GTO]"),
        (" Spin= Alpha", " Spin= Beta\n Spin= Alpha"),
        (" Occup= 2", " Occup= 0\n Occup= 2"),
        ("-0.50000000", "-0.5_1"),
        ("He 1 2", "He 1 3"),
        ("1 1.00000000", "2 1.00000000"),
        ("[Atoms] AU", "[Atoms]"),
        ("[MO]", "[5D]\n[6D]\n[MO]"),
        ("1.000000 1.000000", "0.000000 1.000000"),
        ("-0.50000000", "1.0D+309"),
        ("[MO]", "[MO]\n[MO]"),
    ],
)
def test_invalid_or_ambiguous_molden_rejected_before_evaluation(tmp_path, original, replacement):
    with pytest.raises(mo.OrbitalError):
        helium(tmp_path, HE.replace(original, replacement))


def test_origin_units_electron_occupation_and_estimate(tmp_path):
    metadata = helium(tmp_path, HE.replace("AU", "Angs").replace("He 1 2 0.0", "He 1 2 0.529177210903"))
    assert metadata["atoms"][0]["positionBohr"] == pytest.approx([1, 0, 0])
    orbital, = metadata["orbitals"]
    assert (orbital["id"], orbital["occupation"], orbital["energyHartree"]) == ("restricted:1", 2, -0.5)
    plan = mo.plan_grid(metadata, GRID, 1000)
    assert plan["requiresMemoryConfirmation"]
    assert (plan["cacheBytes"], plan["valueUnit"]) == (64, "bohr^-3/2")
    with pytest.raises(mo.OrbitalError):
        mo.validate_grid({**GRID, "originBohr": [1, math.nan, 2]})
    with pytest.raises(mo.OrbitalError):
        mo.validate_grid({**GRID, "axesBohr": [[1, 0, 1], [0, 1, 0], [0, 0, 1]]})


def test_scalar_cube_and_orbital_grid_match(tmp_path):
    path = tmp_path / "test.cube"
    path.write_text(CUBE)
    values, header = mo.read_cube(path, GRID, return_header=True)
    assert header == CUBE.splitlines()[:7]
    np.testing.assert_array_equal(values, read_scalar_cube(path)["values"])
    assert values.reshape((2, 2, 2))[1, 0, 1] == 6
    assert values[0] == 0.1


@pytest.mark.parametrize("row", ["1 1.0 0 0 0", "2 2.0 1 0 0", "2 nan 0 0 0", "2 2.0 0 0"])
def test_wrong_or_missing_source_atom_rejected_on_grid_match(tmp_path, row):
    path = tmp_path / "test.cube"
    path.write_text(CUBE.replace(CUBE.splitlines()[6], row))
    with pytest.raises(mo.OrbitalError):
        mo.read_cube(path, GRID, expected_atoms=helium(tmp_path)["atoms"])


@pytest.mark.parametrize("tail", ["5 6 7", "5 6 7 8 9", "5 6 nan 8", "5 6 * 8", "5 6 7_1 8"])
def test_cube_never_fills_missing_or_bad_data(tmp_path, tail):
    path = tmp_path / "test.cube"
    path.write_text(CUBE.replace("5 6 7 8", tail))
    with pytest.raises(mo.OrbitalError):
        mo.read_cube(path, GRID)


DIMER = {"atoms": [{"atomicNumber": 1}, {"atomicNumber": 1}]}


def test_duplicate_matrix_rows_are_not_last_wins(tmp_path):
    table = tmp_path / "bndmat.txt"
    table.write_text("1 2\n1 0.0 0.4\n2 0.4 0.0\n")
    result = wf.parse_bonds(tmp_path, DIMER)
    assert result["unit"] == "dimensionless"
    assert result["bonds"][0]["value"] == 0.4
    table.write_text("1 2\n1 0.0 0.9\n1 0.0 0.4\n2 0.4 0.0\n")
    with pytest.raises(mo.OrbitalError, match="Duplicate"):
        wf.parse_bonds(tmp_path, DIMER)


def test_orbital_percent_total_cannot_replace_missing_atom_or_shell_table():
    output = """Printing threshold of absolute value: > 0.00000 %
Composition of different types of shells (%):
 s: 100.000 p: 0.000
Composition of each atom:
 Atom 1(H ) : 100.00000 %
 Atom 2(H ) : 0.00000 %
Orbital delocalization index: 100
"""
    key = "restricted:1"
    result = wf.parse_composition(DIMER, output, key)
    assert result["atoms"][1]["value"] == 0.0
    for missing in [" Atom 2(H ) : 0.00000 %", " s: 100.000 p: 0.000"]:
        with pytest.raises(mo.OrbitalError):
            wf.parse_composition(DIMER, output.replace(missing, ""), key)


def test_charge_coordinates_and_total_are_both_checked(tmp_path):
    metadata = {**helium(tmp_path), "charge": 0}
    path = tmp_path / "source.chg"
    path.write_text("He 0.0 0.0 0.0 0.0\n")
    parsed = wf.parse_charge(tmp_path, metadata, "")
    assert parsed["unit"] == "e" and not parsed["spinAvailable"]
    for row in ["He 0 0 1 0", "He 0 0 0 -1", "He 0 0 0 nan", "H 0 0 0 0"]:
        path.write_text(row)
        with pytest.raises(mo.OrbitalError):
            wf.parse_charge(tmp_path, metadata, "")
