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


@pytest.fixture
def pyscf_mcp(tmp_path, tmp_path_factory):
    from importlib.util import find_spec

    from _mcp_test_helpers import initialize_mcp, start_mcp_server

    if find_spec("pyscf") is None:
        pytest.skip("Requires PySCF in main-python")
    process = start_mcp_server("compute", env_overrides={
        "HOME": str(tmp_path), "PYSCF_CONFIG_FILE": "", "PYSCF_EXT_PATH": "",
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path_factory.mktemp("evidence")), "PYSCF_DISABLE_EVAL": "1",
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    })

    try:
        initialize_mcp(process)
        yield process
    finally:
        process.communicate(timeout=20)


def test_pyscf_real_dft_fragment_and_output_through_mcp(interface, tmp_path, pyscf_mcp):
    """Optional integration: export, run and read back through one MCP session."""
    import json

    from _mcp_test_helpers import call_mcp_tool

    process = pyscf_mcp
    sample = dict(
        interface, source="synthetic-hydrogen-scan", topology="H2", target="dft",
        exports=["pyscf"], charge=0, spin=0, pbc=[False] * 3,
    )
    for i, frame in enumerate(sample["frames"]):
        frame["symbols"] = ["H", "H"]
        frame["positions"][1][0] = 0.073 + i * 0.001  # nm

    def request(index, **extra):
        return call_mcp_tool(
            process, "chem_compute_campaign_plan_followups",
            {"task": dict(task_id="isolated-h2", task_family="md_interface", gate_status="PASS",
                          handoff=dict(sample, **extra))}, index,
        )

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


def test_pyscf_water_optimization_to_frequency_preview_via_mcp(tmp_path, pyscf_mcp):
    """A nonstationary water molecule must not acquire a minimum or IR intensities by default."""
    import json

    from _mcp_test_helpers import call_mcp_tool

    process = pyscf_mcp

    def invoke(request_id, server, tool, **arguments):
        reply = call_mcp_tool(process, "chem_compute_call_tool",
                              dict(server=server, tool=tool, arguments=arguments), request_id)
        assert reply["call_status"] == reply["result_status"] == "ok", reply
        return reply["result"]

    found = call_mcp_tool(process, "chem_compute_list_tools", {"query": "分子优化 频率"}, 6)
    candidate = next(row for row in found["tools"] if row["name"] == "local_run_python_env")
    assert "PySCF" in candidate["description"]

    def calculate(request_id, limit):
        run = invoke(request_id, candidate["server"], candidate["name"],
                     env_id="main-python", workdir=str(tmp_path), timeout_seconds=120,
                     args=[str(limit)], code="""
import json, sys
import numpy as np
from scipy.optimize import minimize
from pyscf import __version__, gto, scf
from pyscf.hessian.thermo import harmonic_analysis

water = gto.M(atom=[("O",(0,0,0)), ("H",(1.1,0,0)), ("H",(-0.2,0.95,0))],
          unit="Angstrom", basis="def2-svp", charge=0, spin=0, parse_arg=False, verbose=0)
def solve(x):
    mol = water.set_geom_(x.reshape(-1,3), unit="Bohr", inplace=False)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF not converged")
    return mf

def evaluate(x):
    mf = solve(x)
    return mf, mf.nuc_grad_method().kernel().ravel()

def value_gradient(x):
    mf, grad = evaluate(x)
    return mf.e_tot, grad

x0 = water.atom_coords(unit="Bohr").ravel()
gtol = 1e-6
opt = minimize(value_gradient, x0, method="BFGS", jac=True,
           options=dict(gtol=gtol, maxiter=int(sys.argv[1])))
mf, grad = evaluate(opt.x)
row = dict(version=__version__, model="RHF", basis=mf.mol.basis, spin=mf.mol.spin,
       charge=mf.mol.charge, energy_ha=mf.e_tot, iterations=opt.nit,
       optimizer_converged=bool(opt.success), max_gradient_ha_bohr=abs(grad).max(),
       positions_angstrom=mf.mol.atom_coords(unit="Angstrom").tolist())
if opt.success and abs(grad).max() <= gtol:
    modes = harmonic_analysis(mf.mol, mf.Hessian().kernel(), imaginary_freq=False)
    row.update(frequencies_cm1=modes["freq_wavenumber"].tolist(),
               masses_u=mf.mol.atom_mass_list(isotope_avg=True).tolist())
    if len(row["frequencies_cm1"]) == 3 and min(row["frequencies_cm1"]) > 0:
        from ase import Atoms, units
        from ase.calculators.calculator import Calculator
        from ase.vibrations import Infrared
        from pyscf.data.nist import BOHR

        # Projected Cartesian displacements already include 1/sqrt(mass_u).
        # h in bohr sqrt(u), dipoles in D; compare two central-difference steps.
        def strengths(h):
            out = []
            for mode in modes["norm_mode"]:
                d = h * mode.ravel()
                plus = solve(opt.x + d).dip_moment(unit="Debye", verbose=0)
                minus = solve(opt.x - d).dip_moment(unit="Debye", verbose=0)
                derivative = (plus - minus) / (2 * h * BOHR)
                out.append(derivative @ derivative)
            return out

        # Independent Cartesian force and dipole differences. ASE builds its
        # own numerical Hessian and modes; only the underlying RHF model is shared.
        class Water(Calculator):
            implemented_properties = ["forces", "dipole"]
            def calculate(self, atoms, properties, system_changes):
                super().calculate(atoms, properties, system_changes)
                state, grad = evaluate(atoms.positions.ravel() / units.Bohr)
                self.results["forces"] = -grad.reshape(-1,3) * units.Hartree / units.Bohr
                self.results["dipole"] = state.dip_moment(unit="AU", verbose=0) * units.Bohr

        atoms = Atoms("OH2", positions=row["positions_angstrom"], masses=row["masses_u"],
                      calculator=Water())
        ir = Infrared(atoms, delta=0.001)
        ir.run()
        ir.read()
        row.update(ir_d2_a2_u=strengths(0.001), coarse=strengths(0.002),
                   ase_d2_a2_u=ir.intensities[-3:].tolist(),
                   ase_cm1=(ir.hnu[-3:].real / units.invcm).tolist(),
                   km_mol_factor=ir.intensity_prefactor("km/mol")[0])
print(json.dumps(row, allow_nan=False))
""")
        assert run["exit_code"] == 0 and not run["stdout_truncated"]
        return json.loads(run["stdout"])

    partial = calculate(2, 1)
    assert not partial["optimizer_converged"] and "frequencies_cm1" not in partial
    assert "ir_d2_a2_u" not in partial
    final = calculate(3, 40)
    assert final["optimizer_converged"] and final["max_gradient_ha_bohr"] <= 1e-6
    assert final["energy_ha"] < partial["energy_ha"]
    assert final["version"] and (final["model"], final["basis"]) == ("RHF", "def2-svp")
    assert final["charge"] == final["spin"] == 0
    modes = final["frequencies_cm1"]
    assert len(modes) == 3 and min(modes) > 0
    assert modes == pytest.approx([1750.37, 4148.58, 4244.72], abs=1)
    peaks = [dict(frequency=f) for f in modes]
    clipped = invoke(4, "spectroscopy", "spectroscopy_broaden_ir", peaks=peaks, step=20, fwhm=50)
    assert clipped["peak_center_outside_sampled_grid"]["first_indices_zero_based"] == [1, 2]
    preview = invoke(5, "spectroscopy", "spectroscopy_broaden_ir",
                     peaks=peaks, x_min=1000, x_max=5000, step=20, fwhm=50)
    assert preview["point_count"] == 201
    assert preview["missing_intensity_unit_height_preview"]["count"] == 3
    assert "peak_center_outside_sampled_grid" not in preview["warnings"]
    assert "missing_intensity_unit_height_preview" in preview["warnings"]

    strength = final["ir_d2_a2_u"]
    integrated = [s * final["km_mol_factor"] for s in strength]
    assert integrated == pytest.approx([82.69, 26.80, 74.48], abs=0.1)
    assert strength == pytest.approx(final["coarse"], rel=0.001)
    assert strength == pytest.approx(final["ase_d2_a2_u"], rel=0.001)
    assert modes == pytest.approx(final["ase_cm1"], abs=0.2)
    # A common width preserves integrated ratios for relative-height broadening.
    weighted = [dict(frequency=f, intensity=s / max(strength))
                for f, s in zip(modes, strength, strict=True)]
    curve = invoke(7, "spectroscopy", "spectroscopy_broaden_ir",
                   peaks=weighted, x_min=1200, x_max=4600, step=10, fwhm=40)
    assert curve["warnings"] == []
    for peak in weighted:
        _, y = min(curve["xy"], key=lambda pair: abs(pair[0] - peak["frequency"]))
        assert y == pytest.approx(peak["intensity"], rel=0.05)
    path = tmp_path / "water-relative-ir.csv"
    exported = invoke(8, "spectroscopy", "spectroscopy_export_xy", xy=curve["xy"], output_path=str(path))
    assert exported["output_path"] == str(path.resolve())
    assert len(path.read_text().splitlines()) == 1 + len(curve["xy"])


def test_pyscf_ddcosmo_selected_pair_through_mcp(tmp_path, pyscf_mcp):
    """Real fixed-geometry solvent single points on two archived formic acid geometries."""
    import itertools
    import json
    from pathlib import Path

    from _mcp_test_helpers import call_mcp_tool

    ids = itertools.count(2)
    xyz = tmp_path / "formic.xyz"
    with xyz.open("x") as stream:
        for label in ("trans", "cis"):
            log = Path(__file__).parent / "fixtures" / "pyscf" / (label + ".txt")
            print(5, label, sep="\n", file=stream)
            for line in log.read_text().splitlines():
                if " AA " in line and " Bohr " in line:
                    print(*line.split()[2:6], file=stream)
    settings = dict(smiles="C(O)=O", charge=0, multiplicity=1, rmsd_angstrom=.1, review_only=True,
                    symmetry_aware=True, expected_sha256=sha256(xyz.read_bytes()).hexdigest())

    def review():
        response = call_mcp_tool(pyscf_mcp, "chem_compute_call_tool", dict(
            server="visualization", tool="visualization_molecular_analysis",
            arguments=dict(project_root=str(tmp_path), engine="pyscf", operation="conformer_inputs",
                           source_path=xyz.name, parameters=settings)), next(ids))
        receipt = response["result"]
        return receipt.get("result", receipt)

    model = dict(method="RHF", basis="6-31g*", solvation_model="ddCOSMO", epsilon=78.4)
    sources = {}
    settings["single_point_review"] = dict(selection=review()["selection"], electronic_model=model, sources=sources)
    assert review()["single_point_review"]["status"] == "awaiting_outputs"
    energies = []
    for i in range(2):
        pending = review()["single_point_review"]
        assert "second_minus_first_kj_mol" not in pending
        row = pending["observations"][i]
        folder = tmp_path / f"sp{i}"
        folder.mkdir()
        template = row["run_template"]
        assert (template["server"], template["tool"]) == ("local-runtime", "local_run_python_env")
        template["arguments"].update(env_id="main-python", workdir=str(folder), timeout_seconds=120)
        result = call_mcp_tool(pyscf_mcp, "chem_compute_call_tool", template, next(ids))["result"]
        assert result["exit_code"] == 0, result["stderr"]
        details = json.loads(result["stdout"])
        energies.append(details["energy_hartree"])
        sources[row["candidate_id"]] = dict(path=folder.name + "/ddcosmo.log", exit_code=result["exit_code"],
                                            expected_sha256=details["expected_sha256"])
    answer = review()["single_point_review"]
    assert answer["quantity"] == "fixed_geometry_electronic_energy_only" and not answer["scientifically_qualified"]
    assert [o["energy_hartree"] for o in answer["observations"]] == pytest.approx(energies, abs=1e-10)
    assert answer["second_minus_first_kj_mol"] == pytest.approx(9.81104, abs=.001)
    model["epsilon"] = 40
    assert review()["blockers"] == ["pyscf_ddcosmo_settings_unconfirmed"]
    model["epsilon"] = 78.4
    a, b = sources
    sources[a], sources[b] = sources[b], sources[a]
    assert review()["blockers"] == ["pyscf_input_geometry_mismatch"]
    sources[a], sources[b] = sources[b], sources[a]
    sources[b]["expected_sha256"] = "a"*64
    assert review()["blockers"] == ["pyscf_single_point_revision_mismatch"]
