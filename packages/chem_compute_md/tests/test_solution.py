import shutil
import subprocess

import pytest
from chem_compute_md.daily_runtime import md_system_preflight


def check(**extras):
    return md_system_preflight(
        dict(
            system_asset_ref="cell",
            topology_ref="system.top",
            coordinate_ref="input.gro",
            force_field_ref="ff",
            backend_profile_ref="gmx",
            box_ref="box",
            parameters=extras,
        )
    )


@pytest.mark.skipif(not shutil.which("packmol"), reason="Packmol unavailable")
def test_native_packmol(tmp_path):
    spec = dict(
        box_nm=[2, 2, 2],
        seed=34,
        tolerance_angstrom=2,
        components=[dict(name="AR", count=3, charge_e=0)],
    )
    (tmp_path / "AR.pdb").write_text(
        "HETATM    1 AR   ARG A   1       0.000   0.000   0.000  1.00  0.00          AR\nEND\n"
    )
    deck = tmp_path / "packmol.inp"
    deck.write_text(check(packmol=spec)["packing"]["input"])
    with deck.open() as source:
        subprocess.run(["packmol"], stdin=source, cwd=tmp_path, timeout=15, check=True)
    assert (tmp_path / "packed.pdb").read_text().count("HETATM") == 3


def test_packing():
    spec = dict(
        box_nm=[2, 2, 3],
        seed=34,
        tolerance_angstrom=2,
        components=[
            dict(name="SOL", count=220, charge_e=0),
            dict(name="NA", count=1, charge_e=1),
            dict(name="CL", count=1, charge_e=-1),
        ],
    )
    plan = check(packmol=spec)["packing"]
    assert "inside box 1 1 1 19 19 29" in plan["input"]
    assert "SOL 220" in plan["molecules"]
    spec["components"].pop()
    assert check(packmol=spec)["status"] == "BLOCK"


def test_forcefield(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    monkeypatch.chdir(tmp_path)
    top = tmp_path / "system.top"
    top.write_text("""[ defaults ]
1 2 yes 0.5 0.5
[ atomtypes ]
AR 18 39.95 0.0 A 0.34 0.99
[ moleculetype ]
ARG 1
[ atoms ]
1 AR 1 ARG AR 1 0 39.95
[ system ]
test
[ molecules ]
ARG 2
""")
    (tmp_path / "input.gro").write_text(
        "test\n2\n    1ARG     AR    1   0.100   0.100   0.100\n    2ARG     AR    2   0.800   0.800   0.800\n 2 2 2\n"
    )
    result = check(openmm_check=True)
    assert result["openmm"]["particles"] == 2
    assert result["openmm"]["net_charge_e"] == 0
    top.write_text(top.read_text().replace("ARG 2", "ARG 1"))
    assert check(openmm_check=True)["status"] == "BLOCK"
