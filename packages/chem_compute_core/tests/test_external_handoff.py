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
    """Optional integration: export, run and read back through one MCP session."""
    import json
    from importlib.util import find_spec

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    if find_spec("pyscf") is None:
        pytest.skip("Requires PySCF in main-python")
    sample = dict(
        interface, source="synthetic-hydrogen-scan", topology="H2", target="dft",
        exports=["pyscf"], charge=0, spin=0, pbc=[False] * 3,
    )
    for i, frame in enumerate(sample["frames"]):
        frame["symbols"] = ["H", "H"]
        frame["positions"][1][0] = 0.073 + i * 0.001  # nm
    process = start_mcp_server("compute", env_overrides={
        "HOME": str(tmp_path), "PYSCF_CONFIG_FILE": "", "PYSCF_EXT_PATH": "",
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path), "PYSCF_DISABLE_EVAL": "1",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    })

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
        catalog = call_mcp_tool(process, "chem_compute_list_tools", {"query": "分子单点能"}, 3)
        candidate = next(tool for tool in catalog["tools"] if "PySCF" in tool["description"])
        route = dict(server=candidate["server"], tool=candidate["name"])
        assert route == dict(server="local-runtime", tool="local_run_python_env")
        # Pass the exported molecule and explicit model as data, never interpolated code.
        args = dict(env_id="main-python", workdir=str(tmp_path), timeout_seconds=120,
                    args=[json.dumps(fragment), "pbe", "def2-svp"], expected_outputs=["h2.log"],
                    code="""
import hashlib, json, sys
from pathlib import Path
from pyscf import __version__, dft, gto
_, fragment, xc, basis = sys.argv
with open("h2.log", "x", encoding="utf-8") as log:
    molecule = gto.Mole()
    molecule.stdout = log
    data = json.loads(fragment)
    molecule.build(parse_arg=False, atom=data["atom"], unit=data["unit"],
                   charge=data["charge"], spin=data["spin"], basis=basis, verbose=4)
    solver = dft.RKS(molecule)
    solver.xc = xc
    solver.conv_tol = 1e-10
    energy = solver.kernel()
if not solver.converged:
    sys.exit(1)
print(json.dumps(dict(energy=energy, version=__version__,
                      sha256=hashlib.sha256(Path("h2.log").read_bytes()).hexdigest())))
""")
        run = call_mcp_tool(process, "chem_compute_call_tool", dict(route, arguments=args), 4)
        assert run["call_status"] == run["result_status"] == "ok", run
        output = run["result"]
        assert output["exit_code"] == 0 and output["artifacts"][0]["exists"]
        details = json.loads(output["stdout"])
        energy = details["energy"]
        assert details["version"] and energy == pytest.approx(-1.16002128, abs=1e-6)
        path = output["artifacts"][0]["path"]

        def read(index, entry):
            receipt = dict(path=path, sha256=details["sha256"],
                           fragment_sha256=entry["fragment_sha256"]["pyscf"], exit_code=output["exit_code"])
            return request(index, output_files={"pyscf": receipt})

        result = read(5, first)
        assert result["status"] == "ok", result["caveats"]
        row = result["required_followups"][0]["observations"]["pyscf"]
        assert row["source_value"] == pytest.approx(energy, abs=1e-12)
        assert row["source_unit"] == "Ha" and row["printed_input_check"] == "matched"
        assert row["printed_model"] == {"method": "RKS", "basis": "def2-svp", "xc": "pbe"}
        assert not row["scientific_qualification"] and not result["can_promote_to_success"]
        # Both caller-supplied hashes are current, but the log belongs to the original state.
        sample["spin"] = 2
        wrong_state = read(7, request(6)["required_followups"][0])
        assert "pyscf_input_state_mismatch" in wrong_state["caveats"]
        sample["spin"] = 0
        sample["frames"][1]["positions"][1][0] = 0.12
        wrong_geometry = read(9, request(8)["required_followups"][0])
        assert wrong_geometry["status"] == "BLOCK" and not wrong_geometry["required_followups"]
        assert "pyscf_input_geometry_mismatch" in wrong_geometry["caveats"]
    finally:
        process.communicate(timeout=20)
