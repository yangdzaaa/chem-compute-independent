from hashlib import sha256

import pytest
from test_campaign_handoffs import interface as interface
from test_campaign_handoffs import plan


@pytest.mark.parametrize(
    "engine,text,energy",
    [
        ("qe", "!    total energy              =   -2.0 Ry\nJOB DONE.\n", -27.211386),
        (
            "cp2k",
            "ENERGY| Total FORCE_EVAL ( QS ) energy [a.u.]: -1.0\nPROGRAM ENDED AT 00:00\n",
            -27.211386,
        ),
        (
            "lammps",
            "units metal\nStep Temp PotEng TotEng\n1 300 -1.0 -0.5\nLoop time of 1 on 1 procs\n",
            -0.5,
        ),
        ("plumed", "#! FIELDS time d1\n0.0 1.0\n1.0 1.1\n", None),
        ("pyscf", "converged SCF energy = -1.0\n", -27.211386),
    ],
)
def test_local_output(interface, tmp_path, engine, text, energy):
    data = dict(interface, exports=[engine])
    if engine == "pyscf":
        data.update(pbc=[False] * 3, charge=0, spin=0)
    path = tmp_path / "result.log"
    path.write_text(text)
    entry = plan(data)["required_followups"][0]
    data["output_files"] = {
        engine: dict(
            path=str(path),
            sha256=sha256(path.read_bytes()).hexdigest(),
            fragment_sha256=entry["fragment_sha256"][engine],
            exit_code=0,
        )
    }
    out = plan(data)
    assert out["status"] == "ok", out
    result = out["required_followups"][0]["observations"][engine]
    if energy is None:
        assert result["last_angstrom"] == [1.1]
    else:
        assert result["energy_ev"] == pytest.approx(energy)
    path.write_text("truncated")
    assert plan(data)["status"] == "BLOCK"
    data["output_files"][engine]["sha256"] = sha256(path.read_bytes()).hexdigest()
    assert plan(data)["status"] == "BLOCK"
    if engine in {"cp2k", "qe"}:
        energy_line, terminator = text.splitlines()
        path.write_text(f"{terminator}\n{energy_line}\n")
        data["output_files"][engine]["sha256"] = sha256(path.read_bytes()).hexdigest()
        result = plan(data)
        assert result["status"] == "BLOCK"
        assert "energy_after_backend_termination" in result["caveats"]
