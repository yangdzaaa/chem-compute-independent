"""Keep the printed rotational convention separate from conformer degeneracy."""

import hashlib
import importlib

import pytest
from chem_compute_core.molecular_reactions import reaction_batch
from packages.chem_compute_ops.tests.test_molecular_reactions import batch


def _reaction(root, engine, rows, **options):
    reader = importlib.import_module(f"chem_compute_{engine}.scientific_reader")
    p = batch(root, engine)["parameters"]
    p["species"].pop("ts")
    p["reactions"][0].pop("ts")
    p["species"]["reactant"]["conformers"] = [dict(path="reactant.out", degeneracy=2, **options)]
    file = root / "reactant.out"
    if engine == "orca":
        lines = "Point Group: Cs, Symmetry Number: 1\nTHERMOCHEMISTRY AT 298.15K\n"
        lines += "".join(f"Point Group: C2v, Symmetry Number: {n}\n" for n in rows)
        lines += "| sn=12 | S(rot)= 0.00338 Eh |\n"
        file.write_text(file.read_text().replace("Temperature", lines + "Temperature"))
    else:
        lines = "".join(f"Rotational symmetry number {n}.\n" for n in rows)
        file.write_text(file.read_text().replace("Sum of electronic", lines + "Sum of electronic"))

    def source(name):
        raw = (root / name).read_bytes()
        return raw, hashlib.sha256(raw).hexdigest()

    return reaction_batch(engine, reader.VERSION, p, source, reader.read_scientific)


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_printed_rotational_symmetry_does_not_multiply_conformer_degeneracy(tmp_path, engine):
    result = _reaction(tmp_path, engine, [2], expected_rotational_symmetry_number=2)
    reactant, product = result["conformers"]
    assert result["status"] == "complete" and not result["scientifically_qualified"]
    assert reactant["rotational_symmetry_number"] == reactant["degeneracy"] == 2
    assert reactant["printed_g_hartree"] == -112.46
    assert product["rotational_symmetry_number"] is None
    reference = _reaction(tmp_path, engine, [])
    assert reference["reactions"] == result["reactions"]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
@pytest.mark.parametrize(("rows", "expected", "reason"), [
    ([], 2, "printed_rotational_symmetry_number_missing"),
    ([1], 2, "rotational_symmetry_number_mismatch"),
    ([1], True, "positive_integer_rotational_symmetry_number_required"),
    ([1], 0, "positive_integer_rotational_symmetry_number_required"),
    ([1, 2], None, None),
    (["?"], None, None),
])
def test_uncertain_conventions_isolate_the_affected_species(tmp_path, engine, rows, expected, reason):
    kwargs = {} if expected is None else dict(expected_rotational_symmetry_number=expected)
    result = _reaction(tmp_path, engine, rows, **kwargs)
    reactant, product = result["conformers"]
    assert result["status"] == "blocked" and product["status"] == "used"
    if reason is None:
        reason = ("gaussian_invalid_thermal_record" if engine == "gaussian"
                  else "orca_invalid_rotational_symmetry_number")
    assert reactant["reason"] == reason
    if reason == "rotational_symmetry_number_mismatch":
        assert reactant["rotational_symmetry_number"] == 1
        assert reactant["printed_g_hartree"] == -112.46
