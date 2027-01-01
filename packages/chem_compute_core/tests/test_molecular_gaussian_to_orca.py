"""Offline engine boundary: use a separately reviewed Gaussian SP as ORCA coordinates."""

from hashlib import sha256

import numpy as np
import pytest
from ase.data import chemical_symbols
from ase.units import Bohr
from chem_compute_gaussian.scientific_reader import read_scientific
from chem_compute_orca.inputs import audit_input, conformer_input, inspect_input

FRAME = """ Standard orientation:
 -----
 Center Atomic Atomic Coordinates (Angstroms)
 Number Number Type X Y Z
 -----
 1 8 0 0 0 0
 2 1 0 0 0 0.95
 3 1 0 0.9 0 -0.3
 -----
"""
SETTINGS = dict(keywords="UHF def2-SVP SP", nprocs=1, maxcore_mb=512)


def _water(charge, mult, tail=""):
    return (
        f"#p UHF/STO-3G SP\n\n Charge = {charge} Multiplicity = {mult}\n"
        + FRAME
        + " SCF Done: E(UHF) = -74.96 A.U. after 10 cycles\n"
        + tail
        + " Normal termination of Gaussian 16\n"
    ).encode()


def _point(raw, segment=0, level="SCF"):
    return read_scientific(
        "water.log", raw, segment_index=segment, summary_level=level, irc_role="single_point"
    )


@pytest.mark.parametrize("charge,mult", [(0, 1), (1, 2), (-1, 2)])
def test_gaussian_sp_to_orca_roundtrip(charge, mult):
    raw = _water(charge, mult)
    point = _point(raw)
    numbers, positions = point["frames"][-1]
    candidate = dict(
        candidate_id=sha256(raw).hexdigest(),
        charge=point["state"][0],
        multiplicity=point["state"][1],
        coordinates="\n".join(
            f"{chemical_symbols[n]} {x} {y} {z}"
            for n, (x, y, z) in zip(numbers, positions, strict=True)
        ),
    )
    for units, factor in (("", 1), (" Bohrs", Bohr)):
        deck = conformer_input(candidate, {**SETTINGS, "keywords": SETTINGS["keywords"] + units})
        audit = audit_input(deck)
        assert not audit["blockers"] and not audit["optimization_requested"]
        assert (audit["charge"], audit["multiplicity"]) == (charge, mult)
        rows = inspect_input(deck)["atoms"]
        assert [atom for atom, _ in rows] == ["O", "H", "H"]
        np.testing.assert_allclose(
            np.array([xyz for _, xyz in rows]) * factor, positions, rtol=0, atol=1e-12
        )
    with pytest.raises(ValueError, match="candidate_orca_internal_coordinate_opt_required"):
        conformer_input(
            dict(candidate, frozen_coordinates=[dict(kind="B", deck_atom_indices=[0, 1])]), SETTINGS
        )


def test_gaussian_sp_checks_only_selected_steps_last_evaluated_geometry():
    rotated = FRAME.replace("0 0 0.95", "0.95 0 0").replace("0.9 0 -0.3", "-0.3 0 -0.9")
    valid = _water(0, 1, rotated)
    changed = _water(1, 2, FRAME.replace("0.95", "2.95"))
    raw = valid + b"--Link1--\n" + changed
    assert _point(raw)["frames"][-1][1][1] == [0.95, 0.0, 0.0]
    with pytest.raises(ValueError, match="single_point_geometry_mismatch"):
        _point(raw, 1)
    evaluated = changed.replace(
        b" Normal termination", b" SCF Done: E(UHF) = -74.21\n Normal termination"
    )
    assert _point(evaluated)["energy_hartree"] == -74.21
    assert _point(evaluated)["frames"][-1][1][1] == [0.0, 0.0, 2.95]
    with pytest.raises(ValueError, match="gaussian_scf_not_converged"):
        _point(_water(0, 1, " SCF has not converged\n"))
    correlated = (
        _water(0, 1)
        .replace(b"UHF/STO", b"MP2/STO")
        .replace(b" SCF Done: E(UHF) = -74.96 A.U. after 10 cycles", b" EUMP2 = -75.02")
    )
    assert _point(correlated, level="MP2")["energy_hartree"] == -75.02
