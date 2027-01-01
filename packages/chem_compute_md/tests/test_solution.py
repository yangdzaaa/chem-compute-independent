import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from chem_compute_md.gromacs_runtime import md_system_preflight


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
@pytest.mark.parametrize("seed", [34, 57])
def test_native_packmol(tmp_path, monkeypatch, seed):
    spec = dict(
        box_nm=[2, 2, 2],
        seed=seed,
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
    mm = pytest.importorskip("openmm")
    md = pytest.importorskip("mdtraj")
    import numpy as np
    from chem_compute_md.interface import analyze_segments
    from openmm import app, unit

    monkeypatch.chdir(tmp_path)
    packed = md.load("packed.pdb")
    packed.unitcell_lengths = np.array([spec["box_nm"]])
    packed.unitcell_angles = np.full((1, 3), 90)
    packed.save("input.gro")
    (tmp_path / "system.top").write_text(
        ARGON_TOP.split("[ molecules ]")[0].replace("ARG 1\n[ atoms ]", "AR 1\n[ atoms ]")
        + check(packmol=spec)["packing"]["molecules"]
    )
    result = check(openmm_check=True, packmol=spec)
    assert result["status"] == "PASS", result.get("solution_diagnostic")
    assert result["openmm"]["molecule_counts"] == {"AR": 3}
    mismatch = spec | {"components": [dict(name="AR", count=2, charge_e=0)]}
    assert check(openmm_check=True, packmol=mismatch)["status"] == "BLOCK"
    gro = app.GromacsGroFile("input.gro")
    top = app.GromacsTopFile("system.top", periodicBoxVectors=gro.getPeriodicBoxVectors())
    system = top.createSystem(
        nonbondedMethod=app.CutoffPeriodic, nonbondedCutoff=0.8 * unit.nanometer
    )
    barostat = mm.MonteCarloBarostat(1, 300, 0)
    barostat.setRandomNumberSeed(seed)
    system.addForce(barostat)
    integrator = mm.LangevinMiddleIntegrator(300, 1, 0.001)
    integrator.setRandomNumberSeed(seed)
    sim = app.Simulation(
        top.topology, system, integrator, mm.Platform.getPlatformByName("Reference")
    )
    sim.context.setPositions(gro.positions)
    sim.minimizeEnergy(maxIterations=100)
    sim.context.setVelocitiesToTemperature(300, seed)
    sim.step(10)
    barostat.setFrequency(2)
    sim.context.reinitialize(preserveState=True)
    sim.step(10)
    assert sim.currentStep == 20
    barostat.setFrequency(0)
    sim.context.reinitialize(preserveState=True)
    sim.saveCheckpoint("production.chk")
    original = sim.context.getState(positions=True).getPositions(asNumpy=True)
    sim.step(2)
    sim.loadCheckpoint("production.chk")
    assert np.array_equal(original, sim.context.getState(positions=True).getPositions(asNumpy=True))
    assert sim.context.getTime().value_in_unit(unit.picosecond) == pytest.approx(0.020)
    assert sim.currentStep == 20
    xyz = []
    times = []
    cells = []
    sim.reporters.append(app.DCDReporter("production.dcd", 2, enforcePeriodicBox=True))
    temperature, pressure, energy = [], [], []
    for _ in range(6):
        sim.step(2)
        state = sim.context.getState(positions=True, energy=True)
        temperature.append(
            float(2 * state.getKineticEnergy() / (6 * unit.MOLAR_GAS_CONSTANT_R * unit.kelvin))
        )
        pressure.append(barostat.computeCurrentPressure(sim.context).value_in_unit(unit.bar))
        energy.append(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        assert np.isfinite(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        xyz.append(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        times.append(state.getTime().value_in_unit(unit.picosecond))
        cells.append(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
    trajectory = md.Trajectory(np.array(xyz), packed.topology, time=times)
    trajectory.unitcell_vectors = np.array(cells)
    trajectory.save("production.xtc")
    # Three Ar tracers exercise the indexing and unit conversions only.
    stats = analyze_segments(
        ["production.xtc"],
        "input.gro",
        0,
        1,
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[-0.9, 0, 0.9],
        block_frames=2,
        max_lag_frames=2,
    )
    assert stats["frames"] == 6 and stats["lag_ps"][-1] == pytest.approx(0.01)
    sim.reporters.clear()
    traces = dict(
        time_ps=times,
        temperature_k=temperature,
        pressure_bar=pressure,
        potential_kj_mol=energy,
        temperature_limits=[0, 5000, 5000],
        pressure_limits=[-1e6, 1e6, 1e6],
        potential_limits=[-1e6, 1e6, 1e6],
    )
    native = analyze_segments(
        ["production.dcd"],
        "input.gro",
        0,
        1,
        native=dict(engine="openmm", dt=0.001, step_interval=2, first_step=22, check_header=True),
        expected_last_step=32,
        thermo=traces,
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[-0.9, 0, 0.9],
        block_frames=2,
        max_lag_frames=2,
    )
    assert native["time_ps"] == pytest.approx(stats["time_ps"])
    assert native["equilibration"]["potential_kj_mol"]["mean"] == pytest.approx(np.mean(energy))
    assert not native["equilibration"]["sufficient_samples"]
    truncated = tmp_path / "truncated.dcd"
    truncated.write_bytes((tmp_path / "production.dcd").read_bytes()[:-8])
    with pytest.raises((ValueError, OSError), match=r"step|DCD|frame"):
        analyze_segments(
            [str(truncated)],
            "input.gro",
            0,
            1,
            expected_last_step=32,
            native=dict(engine="openmm", dt=0.001, step_interval=2, first_step=22),
            surface=[0],
            carbon=[1],
            nitrogen=[2],
            edges_nm=[-0.9, 0, 0.9],
            block_frames=2,
        )
    assert result["openmm"]["system_sha256"] == check(openmm_check=True)["openmm"]["system_sha256"]
    with pytest.raises(ValueError, match="DCD"):
        analyze_segments(
            ["production.dcd"],
            "input.gro",
            0,
            1,
            native=dict(
                engine="openmm", dt=0.01, step_interval=2, first_step=22, check_header=True
            ),
            surface=[0],
            carbon=[1],
            nitrogen=[2],
            edges_nm=[-0.9, 0, 0.9],
            block_frames=2,
        )
    assert native["mobile_msd_nm2"] == pytest.approx(stats["mobile_msd_nm2"], abs=1e-7)


def test_target_and_ionic_strength():
    spec = dict(
        box_nm=[3, 3, 3],
        seed=2,
        tolerance_angstrom=2,
        components=[
            dict(name="NA", target_mol_L=0.1, charge_e=1),
            dict(name="CL", target_mol_L=0.1, charge_e=-1),
        ],
    )
    plan = check(packmol=spec)["packing"]
    assert plan["ionic_strength_mol_L"] == pytest.approx(2 / (27 * 0.602214076))
    assert plan["counts"] == {"NA": 2, "CL": 2}
    spec["components"][1]["target_mol_L"] = 0.001
    assert check(packmol=spec)["status"] == "BLOCK"


@pytest.mark.skipif(not shutil.which("packmol"), reason="Packmol unavailable")
@pytest.mark.parametrize("mixed", [False, True])
def test_electrode_layers(tmp_path, mixed):
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession, StdioServerParameters

    spec = dict(
        box_nm=[2, 2, 4],
        seed=71,
        tolerance_angstrom=2,
        components=[
            dict(name="AU", count=1, charge_e=0, fixed=True),
            dict(name="NA", target_mol_L=0.4, charge_e=1, z_nm=[0.4, 1.4]),
            dict(name="CL", target_mol_L=0.4, charge_e=-1, z_nm=[2.6, 3.6]),
        ],
    )
    if mixed:
        spec["components"] = spec["components"][:1]
        sodium = dict(name="NA", charge_e=1, coefficient=1)
        magnesium = dict(name="MG", charge_e=2, coefficient=1)
        chloride = dict(name="CL", charge_e=-1, coefficient=1)
        spec["salts"] = [
            dict(name="NaCl", target_mol_L=0.4, z_nm=[0.4, 1.4], ions=[sodium, chloride]),
            dict(
                name="MgCl2",
                target_mol_L=0.4,
                z_nm=[2.6, 3.6],
                ions=[magnesium, chloride | {"coefficient": 2}],
            ),
        ]

    async def preflight():
        repo = Path(__file__).resolve().parents[3]
        server = StdioServerParameters(
            command=sys.executable,
            args=[str(repo / "tools/mcp/chem_mcp_server.py")],
            env={
                "PYTHONPATH": os.pathsep.join(map(str, (repo / "packages").glob("*/src"))),
                "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
            },
            cwd=str(tmp_path),
        )
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(server="md-engine", tool="md_system_preflight", detail="full"),
            )
            assert "inputSchema" in schema.structuredContent["tools"][0]
            reply = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-engine",
                    tool="md_system_preflight",
                    arguments=dict(
                        system_asset_ref="isolated-ion-box",
                        topology_ref="system.top",
                        coordinate_ref="input.gro",
                        force_field_ref="test",
                        backend_profile_ref="openmm",
                        box_ref="box",
                        parameters=dict(packmol=spec),
                    ),
                ),
            )
            return reply.structuredContent["result"]

    planned = asyncio.run(preflight())
    assert planned["status"] == "PASS"
    plan = planned["packing"]
    assert plan["counts"] == (
        {"AU": 1, "NA": 1, "CL": 3, "MG": 1} if mixed else {"AU": 1, "NA": 1, "CL": 1}
    )
    assert plan["region_mol_L"]["NA"] == pytest.approx(1 / 4 / 0.602214076)
    for name in plan["counts"]:
        (tmp_path / f"{name}.pdb").write_text(
            f"HETATM    1 {name}   ION A   1      10.000  10.000  20.000  1.00  0.00          {name}\nEND\n"
        )
    deck = tmp_path / "packmol.inp"
    deck.write_text(plan["input"])
    with deck.open() as source:
        # Packmol.jl 100.4.0 can start coincident ions with multiple threads
        # even for a fixed seed. Pin the fixture only, not the user's environment.
        subprocess.run(
            ["packmol"],
            stdin=source,
            cwd=tmp_path,
            timeout=15,
            check=True,
            env={**os.environ, "JULIA_NUM_THREADS": "1"},
        )
    packed = [
        (line[12:16].strip(), float(line[46:54]) / 10)
        for line in (tmp_path / "packed.pdb").read_text().splitlines()
        if line.startswith(("ATOM", "HETATM"))
    ]
    assert [name for name, _ in packed] == [
        name for name, count in plan["counts"].items() for _ in range(count)
    ]
    assert packed[0][1] == 2
    assert "-noc" in plan["conversion_argv"]
    if shutil.which("gmx"):
        subprocess.run(
            plan["conversion_argv"], cwd=tmp_path, timeout=15, check=True, capture_output=True
        )
        gro = (tmp_path / "input.gro").read_text().splitlines()
        assert [float(line[36:44]) for line in gro[2:-1]] == pytest.approx(
            [z for _, z in packed], abs=0.00051
        )
    ordered_regions = [
        row["z_nm"]
        for name in list(plan["counts"])[1:]
        for row in plan["packing_regions"][name]
        for _ in range(row["count"])
    ]
    assert all(lo <= z <= hi for (_, z), (lo, hi) in zip(packed[1:], ordered_regions, strict=True))
    regions = spec["salts"] if mixed else spec["components"][1:]
    regions[0]["z_nm"] = [1, 1.05]
    assert check(packmol=spec)["status"] == "BLOCK"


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
    assert "add_amber_ter" not in plan["input"]
    spec["components"][1]["fixed"] = True
    assert "add_amber_ter" in check(packmol=spec)["packing"]["input"]
    spec["components"][1].pop("fixed")
    spec["components"].pop()
    assert check(packmol=spec)["status"] == "BLOCK"


ARGON_TOP = """[ defaults ]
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
"""


def test_forcefield(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    monkeypatch.chdir(tmp_path)
    top = tmp_path / "system.top"
    top.write_text(ARGON_TOP)
    (tmp_path / "input.gro").write_text(
        "test\n2\n    1ARG     AR    1   0.100   0.100   0.100\n    2ARG     AR    2   0.800   0.800   0.800\n 2 2 2\n"
    )
    result = check(openmm_check=True)
    assert result["openmm"]["particles"] == 2
    assert result["openmm"]["net_charge_e"] == 0
    gro = tmp_path / "input.gro"
    gro.write_text(gro.read_text().replace(" 2 2 2", " 2 2 2 0 0 .9 0 0 0"))
    assert check(openmm_check=True, cutoff_nm=0.95)["status"] == "BLOCK"
    resolved = check(openmm_check=True, cutoff_nm=0.8)["openmm"]
    assert resolved["atom_blocks"][0]["force_field_types"] == ["AR"]
    assert resolved["volume_nm3"] == pytest.approx(8)
    top.write_text(top.read_text().replace("ARG 2", "ARG 1"))
    assert check(openmm_check=True)["status"] == "BLOCK"


def test_forcefield_rejects_swapped_residues_with_identical_atom_names(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    monkeypatch.chdir(tmp_path)
    top = ARGON_TOP.replace(
        "[ system ]", "[ moleculetype ]\nALT 1\n[ atoms ]\n1 AR 1 ALT AR 1 0 20.0\n[ system ]"
    ).replace("ARG 2", "ARG 1\nALT 1")
    (tmp_path / "system.top").write_text(top)
    gro = tmp_path / "input.gro"
    gro.write_text(
        "test\n2\n    1ARG     AR    1   0.100   0.100   0.100\n"
        "    2ALT     AR    2   0.800   0.800   0.800\n 2 2 2\n"
    )
    assert check(openmm_check=True)["status"] == "PASS"
    gro.write_text(gro.read_text().replace("1ARG", "1ALT").replace("2ALT", "2ARG"))
    result = check(openmm_check=True)
    assert result["status"] == "BLOCK"
    assert "residue identity at atom index 0" in result["solution_diagnostic"]


def test_forcefield_does_not_attest_an_include_changed_during_parse(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    from openmm.app import GromacsTopFile

    monkeypatch.chdir(tmp_path)
    include = tmp_path / "params.itp"
    contents = "[ atomtypes ]\nAR 18 39.95 0.0 A 0.34 0.99\n"
    include.write_text(contents)
    (tmp_path / "system.top").write_text(ARGON_TOP.replace(contents, '#include "params.itp"\n'))
    (tmp_path / "input.gro").write_text(
        "test\n2\n    1ARG     AR    1   0.100   0.100   0.100\n"
        "    2ARG     AR    2   0.800   0.800   0.800\n 2 2 2\n"
    )
    process_file = GromacsTopFile._processFile

    def parse_and_change(self, path):
        process_file(self, path)
        if Path(path).name == include.name:
            include.write_text(contents + "; modified during parse\n")

    with monkeypatch.context() as patch:
        patch.setattr(GromacsTopFile, "_processFile", parse_and_change)
        blocked = check(openmm_check=True)
    assert blocked["status"] == "BLOCK"
    assert "input changed during preparation: params.itp" in blocked["solution_diagnostic"]
    assert check(openmm_check=True)["status"] == "PASS"


def test_salt_rounds_formula_units_before_expanding_ions():
    from chem_compute_md.solution import packing

    salt = {
        "name": "MgCl2",
        "target_mol_L": 0.1,
        "ions": [
            {"name": "MG", "charge_e": 2, "coefficient": 1},
            {"name": "CL", "charge_e": -1, "coefficient": 2},
        ],
    }
    spec = dict(box_nm=[3.0, 3.0, 3.0], seed=13, tolerance_angstrom=2.0, salts=[salt])
    result = packing(spec, "test.gro")
    assert result["counts"] == {"MG": 2, "CL": 4}
    assert result["net_charge_e"] == 0
    assert result["salts"]["MgCl2"]["actual_mol_L"] == pytest.approx(2 / (27 * 0.602214076))
    assert result["ionic_strength_mol_L"] == pytest.approx(6 / (27 * 0.602214076))
    salt["ions"][1]["coefficient"] = 1
    with pytest.raises(ValueError, match="charge neutral"):
        packing(spec, "test.gro")


def test_mixed_salts_share_anion_in_distinct_slabs():
    from chem_compute_md.solution import packing

    spec = dict(
        box_nm=[3.0, 3.0, 4.0],
        seed=19,
        tolerance_angstrom=2.0,
        salts=[
            dict(
                name="NaCl",
                target_mol_L=0.3,
                z_nm=[0.0, 1.0],
                ions=[
                    dict(name="NA", charge_e=1, coefficient=1),
                    dict(name="CL", charge_e=-1, coefficient=1),
                ],
            ),
            dict(
                name="MgCl2",
                target_mol_L=0.2,
                z_nm=[2.0, 3.0],
                ions=[
                    dict(name="MG", charge_e=2, coefficient=1),
                    dict(name="CL", charge_e=-1, coefficient=2),
                ],
            ),
        ],
    )
    plan = packing(spec, "cell.gro")
    assert plan["counts"] == {"NA": 2, "CL": 4, "MG": 1}
    assert plan["molecules"].splitlines() == ["[ molecules ]", "NA 2", "CL 4", "MG 1"]
    assert plan["input"].count("structure CL.pdb") == 2
    assert plan["net_charge_e"] == 0
    assert plan["region_mol_L"]["CL"] == pytest.approx(4 / (18 * 0.602214076))
    assert [row["count"] for row in plan["packing_regions"]["CL"]] == [2, 2]


def test_packmol_periodic_contacts_in_preflight(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    top = tmp_path / "system.top"
    gro = tmp_path / "input.gro"
    top.write_text(ARGON_TOP)
    spec = dict(
        box_nm=[2, 2, 2],
        seed=53,
        tolerance_angstrom=2,
        components=[dict(name="ARG", count=2, charge_e=0)],
    )

    def review(x, box="2 2 2", enabled=True):
        gro.write_text(
            "test\n2\n    1ARG     AR    1   0.010   0.500   0.500\n"
            + f"    2ARG     AR    2{x:8.3f}   0.500   0.500\n {box}\n"
        )
        args = dict(
            system_asset_ref="cell",
            topology_ref=str(top),
            coordinate_ref=str(gro),
            force_field_ref="ff",
            backend_profile_ref="gmx",
            box_ref="box",
            parameters=dict(openmm_check=True, packmol=spec, verify_packmol_positions=enabled),
        )
        reply = chem_compute_call_tool(
            dict(server="md-engine", tool="md_system_preflight", arguments=args)
        )
        return reply["result"]

    # gmx editconf can return success with a NaN copied from a packed PDB.
    for enabled in (False, True):
        invalid = review(float("nan"), enabled=enabled)
        assert invalid["status"] == "BLOCK"
        assert "openmm" not in invalid and not invalid["runnable_system_verified"]
    for x, d in [(0.01, 0), (1.99, 0.02), (0.198, 0.188)]:
        result = review(x)
        assert result["status"] == "BLOCK"
        assert "atoms 0 and 1" in result["solution_diagnostic"]
        assert f"{d:g} nm" in result["solution_diagnostic"]
    assert review(1.99, enabled=False)["status"] == "PASS"
    assert review(0.5, box="2 2 2 0 0 0.1 0 0 0")["status"] == "BLOCK"
    assert review(0.5, box="0 0 0")["status"] == "BLOCK"
    allowed = review(0.199)
    assert allowed["status"] == "PASS"
    guard = allowed["openmm"]["packing_placement"]["periodic_contacts"]
    assert guard["target_nm"] == 0.2
    assert guard["minimum_allowed_nm"] == pytest.approx(0.19 - 3**0.5 * 0.0011)
    assert guard["mobile_molecules"] == 2
    spec["components"][0]["count"] = 3
    top.write_text(ARGON_TOP.replace("ARG 2", "ARG 3"))
    short = review(0.5)
    assert short["status"] == "BLOCK"
    assert "GRO has 2 atoms, expected 3" in short["solution_diagnostic"]
    assert "add_amber_ter" in short["solution_diagnostic"]


def test_packmol_water_ions_and_fixed_templates(tmp_path):
    pytest.importorskip("openmm")
    from chem_compute_md.solution import topology_check
    from packages.chem_compute_md.tests.test_openmm_msd import _inputs

    args = _inputs(tmp_path)
    gro = Path(args["coordinate"])
    top = Path(args["topology"])
    original = gro.read_text().replace("water\n6", "water\n10").replace("   2.050", "   0.050")
    extras = [("EL", 0, 18, 40), ("EL2", 0, 18, 40), ("NA", 1, 11, 23), ("CL", -1, 17, 35)]
    types = "".join(f"{name} {z} {mass} 0.0 A 0.3 0.1\n" for name, _, z, mass in extras)
    mols = "".join(
        f"[ moleculetype ]\n{name} 1\n[ atoms ]\n1 {name} 1 {name} {name} 1 {q} {mass}\n"
        for name, q, _, mass in extras
    )
    top.write_text(
        top.read_text()
        .replace("[ moleculetype ]", types + "[ moleculetype ]")
        .replace("[ system ]", mols + "[ system ]")
        + "".join(f"{name} 1\n" for name, *_ in extras)
    )
    spec = dict(
        box_nm=[2, 2, 2],
        seed=51,
        tolerance_angstrom=2,
        components=[
            dict(name="WATBOX", count=2, charge_e=0),
            dict(name="EL", fixed=True, count=1, charge_e=0),
            dict(name="EL2", fixed=True, count=1, charge_e=0),
        ],
        salts=[
            dict(
                name="NaCl",
                target_mol_L=0.2,
                ions=[dict(name=name, charge_e=q, coefficient=1) for name, q, *_ in extras[2:]],
            )
        ],
    )

    def inspect(x):
        added = "".join(
            f"{i:5d}{name:<5}{name:>5}{i + 4:5d}{coord:8.3f}{1.0:8.3f}{0.75:8.3f}\n"
            for i, ((name, *_), coord) in enumerate(
                zip(extras, [0.01, 0.03, x, 1.25], strict=True), 3
            )
        )
        gro.write_text(original.replace(" 2 2 2\n", added + " 2 2 2\n"))

        return topology_check(str(gro), str(top), spec, verify_packmol_positions=True)

    data = inspect(0.5)
    assert data["constraints"] == 6
    assert data["packing_placement"]["periodic_contacts"]["mobile_molecules"] == 4
    with pytest.raises(ValueError, match="periodic intermolecular"):
        inspect(1.99)


@pytest.mark.skipif(not shutil.which("packmol"), reason="Packmol unavailable")
def test_fixed_bound_water_and_mobile_water_keep_atom_order(tmp_path):
    pytest.importorskip("openmm")
    md = pytest.importorskip("mdtraj")
    from openmm.app import PDBFile

    # A fixed zinc plus its water already ends in HOH A 1, the same labels
    # Packmol assigns to the first bulk water. Do not renumber the complex.
    water = [
        "   O HOH A   1      10.000  10.000  10.000  1.00  0.00           O",
        "  H1 HOH A   1      10.957  10.000  10.000  1.00  0.00           H",
        "  H2 HOH A   1       9.760  10.927  10.000  1.00  0.00           H",
    ]
    zinc = "  ZN  ZN P  30      10.000  10.000   7.500  1.00  0.00          Zn"
    for name, rows in [("BND", [zinc, *water]), ("SOL", water)]:
        (tmp_path / f"{name}.pdb").write_text(
            "".join(f"HETATM{i:5d} {row}\n" for i, row in enumerate(rows, 1)) + "END\n"
        )
    spec = dict(
        box_nm=[3, 3, 3],
        seed=17,
        tolerance_angstrom=2.0,
        components=[
            dict(name="BND", fixed=True, count=1, charge_e=0),
            dict(name="SOL", count=3, charge_e=0),
        ],
    )
    deck = tmp_path / "packmol.inp"
    deck.write_text(check(packmol=spec)["packing"]["input"])
    with deck.open() as source:
        subprocess.run(
            ["packmol"], stdin=source, cwd=tmp_path, timeout=15, check=True, capture_output=True
        )
    packed = tmp_path / "packed.pdb"
    top = PDBFile(str(packed)).topology
    assert [atom.name for atom in top.atoms()] == ["ZN", *(["O", "H1", "H2"] * 4)]
    assert [(r.name, r.id, r.chain.id) for r in top.residues()][:2] == [
        ("ZN", "30", "P"),
        ("HOH", "1", "A"),
    ]
    assert md.load(str(packed)).n_atoms == 13


def test_editconf_absolute_placement():
    spec = dict(box_nm=[2, 2, 4], seed=71, tolerance_angstrom=2)
    ion = dict(name="AR", count=3, charge_e=0)
    fixed = dict(name="AU", count=1, charge_e=0, fixed=True)
    salt = dict(
        name="NaCl",
        target_mol_L=0.4,
        z_nm=[0.4, 1.4],
        ions=[
            dict(name="NA", charge_e=1, coefficient=1),
            dict(name="CL", charge_e=-1, coefficient=1),
        ],
    )
    for placement in (
        dict(components=[fixed, ion]),
        dict(components=[ion | dict(z_nm=[0.7, 1.1])]),
        dict(salts=[salt]),
    ):
        command = check(packmol=spec | placement)["packing"]["conversion_argv"]
        assert "-noc" in command
        assert command[-4:] == ["-box", "2", "2", "4"]
    assert "-noc" not in check(packmol=spec | dict(components=[ion]))["packing"]["conversion_argv"]
