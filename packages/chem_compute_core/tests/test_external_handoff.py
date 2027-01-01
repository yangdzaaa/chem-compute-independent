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
    if engine == "pyscf":
        assert result["printed_input_check"] == "unavailable"
        assert not result["scientific_qualification"]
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


def test_pyscf_real_dft_fragment_and_output_through_mcp(interface, tmp_path):
    """Optional integration: only the external Python process runs the calculation."""
    import json
    import os
    import subprocess
    import sys

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    pytest.importorskip("pyscf")
    sample = dict(
        interface, source="synthetic-hydrogen-scan", topology="H2", target="dft",
        exports=["pyscf"], charge=0, spin=0, pbc=[False] * 3,
    )
    for i, frame in enumerate(sample["frames"]):
        frame["symbols"] = ["H", "H"]
        frame["positions"][1][0] = 0.073 + i * 0.001  # nm
    process = start_mcp_server("compute")

    def request(index, **extra):
        return call_mcp_tool(
            process, "chem_compute_campaign_plan_followups",
            {"task": dict(task_id="isolated-h2", task_family="md_interface", gate_status="PASS",
                          handoff=dict(sample, **extra))}, index,
        )

    try:
        initialize_mcp(process)
        first = request(2)["required_followups"][0]
        fragment = first["fragments"]["pyscf"]
        assert fragment["atom"][1][1][0] == pytest.approx(0.74)
        run = subprocess.run(
            [sys.executable, "-c", """
import json, sys
from pyscf import dft, gto
molecule = gto.M(**json.load(sys.stdin), basis="def2-svp", verbose=4)
solver = dft.RKS(molecule)
solver.xc = "pbe"
solver.conv_tol = 1e-10
energy = solver.kernel()
if not solver.converged:
    sys.exit(1)
print(energy, file=sys.stderr)
"""],
            input=json.dumps(fragment).encode(), capture_output=True, check=True, timeout=120,
            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
            cwd=tmp_path,
        )
        energy = float(run.stderr.splitlines()[-1])
        path = tmp_path / "h2.log"
        path.write_bytes(run.stdout)

        def read(index, entry):
            receipt = dict(path=str(path), sha256=sha256(run.stdout).hexdigest(),
                           fragment_sha256=entry["fragment_sha256"]["pyscf"], exit_code=run.returncode)
            return request(index, output_files={"pyscf": receipt})

        result = read(3, first)
        assert result["status"] == "ok", result["caveats"]
        row = result["required_followups"][0]["observations"]["pyscf"]
        assert row["source_value"] == pytest.approx(energy, abs=1e-12)
        assert row["source_unit"] == "Ha" and row["printed_input_check"] == "matched"
        assert row["printed_model"] == {"method": "RKS", "basis": "def2-svp", "xc": "pbe"}
        assert not row["scientific_qualification"] and not result["can_promote_to_success"]
        # Both caller-supplied hashes are current, but the log belongs to the original state.
        sample["spin"] = 2
        wrong_state = read(5, request(4)["required_followups"][0])
        assert "pyscf_input_state_mismatch" in wrong_state["caveats"]
        sample["spin"] = 0
        sample["frames"][1]["positions"][1][0] = 0.12
        wrong_geometry = read(7, request(6)["required_followups"][0])
        assert wrong_geometry["status"] == "BLOCK" and not wrong_geometry["required_followups"]
        assert "pyscf_input_geometry_mismatch" in wrong_geometry["caveats"]
    finally:
        process.communicate(timeout=20)
