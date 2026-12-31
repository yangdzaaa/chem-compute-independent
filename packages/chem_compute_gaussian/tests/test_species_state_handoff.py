"""Mapped molecular identity and local electronic evidence before reuse."""

from pathlib import Path

import pytest
from packages.chem_compute_gaussian.tests.test_state_comparison import (
    hydrogen,
    mulliken,
    orca,
    setup,
)


@pytest.fixture
def compare(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from servers.gaussian_state_tools import compare_states

    return compare_states


@pytest.mark.parametrize("reader", [hydrogen, orca])
@pytest.mark.parametrize("mutation", ["nan", "wrong_charge", "sum", "extra_row", "bad_number", "duplicate_sum", "overflow"])
def test_spin_claim_requires_an_intact_population_table(tmp_path, compare, reader, mutation):
    args = setup(tmp_path, reader)
    args["local_spin_threshold"] = 0.1
    args["candidates"][0]["local_spins"] = [dict(atom=0, sign=1), dict(atom=1, sign=-1)]
    table = mulliken(0.9, -0.9) if reader is hydrogen else """MULLIKEN ATOMIC CHARGES AND SPIN POPULATIONS
--------------------
 0 H : 0.0 0.9
 1 H : 0.0 -0.9
Sum of atomic charges = 0.0
Sum of spin populations = 0.0"""
    path = tmp_path / "state0.log"
    path.write_text(reader(extra=table))
    assert compare(args)["comparable_pairs"] == 1
    bad = {
        "nan": table.replace("0.0 0.9", "NaN 0.9"),
        "wrong_charge": table.replace("0.0 0.9", "2.0 0.9"),
        "sum": table[:-3] + "1.0",
        "extra_row": table.replace("Sum of", "garbled\n Sum of", 1),
        "bad_number": table.replace("0.0 0.9", "0.0 0.9_0"),
        "overflow": table.replace("-0.9", "1e308").replace("0.9", "1e308"),
        "duplicate_sum": table + "\n" + table.splitlines()[-1][:-3] + "3.0",
    }[mutation]
    path.write_text(reader(extra=bad))
    result = compare(args)
    assert result["comparable_pairs"] == 0
    assert result["candidates"][0]["source"]["local_state"] == "unknown"
    assert result["candidates"][1]["status"] == "verified"
    del args["candidates"][0]["local_spins"]
    unrequested = compare(args)
    assert unrequested["comparable_pairs"] == 0
    assert "local_population_inconsistent" in unrequested["candidates"][0]["blockers"]
    assert unrequested["candidates"][0]["source"]["energy_hartree"] is not None
    path.write_text(reader())
    assert compare(args)["comparable_pairs"] == 1
    path.write_text(reader(extra=table))
    assert compare(args)["comparable_pairs"] == 1


def test_missing_particle_ids_cannot_be_copied_from_the_reference(tmp_path, compare):
    args = setup(tmp_path, hydrogen)
    labeled = "2\nProperties=species:S:1:pos:R:3:atom_id:I:1\nH 0 0 0 10\nH 0 0 0.74 20\n"
    ref = tmp_path / "h2.xyz"
    (tmp_path / "copy.xyz").write_bytes(ref.read_bytes())
    ref.write_text(labeled)
    args["candidates"][0]["geometry_path"] = "copy.xyz"
    result = compare(args)
    assert result["comparable_pairs"] == 0
    assert result["candidates"][0]["blockers"] == ["ordered_atom_id_missing"]
    (tmp_path / "copy.xyz").write_text(labeled)
    assert compare(args)["comparable_pairs"] == 1
