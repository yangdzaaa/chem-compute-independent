"""Tiny ionic model to test indexing, charge accounting and trajectory replay only."""

import numpy as np
import pytest
from chem_compute_md.gromacs_runtime import md_system_preflight
from chem_compute_md.interface import analyze_segments

TOP = """[ defaults ]
1 2 yes 0.5 0.5
[ atomtypes ]
AU 79 197.0 0.0 A 0.3 0.1
CT 6 12.0 0.0 A 0.3 0.1
NT 7 14.0 0.0 A 0.3 0.1
NA 11 23.0 1.0 A 0.25 0.1
CL 17 35.0 -1.0 A 0.35 0.1
[ moleculetype ]
EL 1
[ atoms ]
1 AU 1 EL AU 1 0 197
[ moleculetype ]
CN 1
[ atoms ]
1 CT 1 CN C 1 0 12
2 NT 1 CN N 1 0 14
[ constraints ]
1 2 1 0.14
[ moleculetype ]
CAT 1
[ atoms ]
1 NA 1 CAT NA 1 1 23
[ moleculetype ]
ANI 1
[ atoms ]
1 CL 1 ANI CL 1 -1 35
[ system ]
small
[ molecules ]
EL 1
CN 1
CAT {pairs}
ANI {pairs}
"""


@pytest.mark.parametrize("pairs", [1, 2])
def test_native_solution(tmp_path, monkeypatch, pairs):
    mm = pytest.importorskip("openmm")
    md = pytest.importorskip("mdtraj")
    from openmm import app, unit

    monkeypatch.chdir(tmp_path)
    top = tmp_path / "cell.top"
    gro = tmp_path / "cell.gro"
    top.write_text(TOP.format(pairs=pairs))
    names = ["AU", "C", "N"] + ["NA"] * pairs + ["CL"] * pairs
    positions = [
        [1, 1, 1],
        [1, 1, 1.4],
        [1.14, 1, 1.4],
        *[[0.4, 0.4, 0.4], [1.6, 1.6, 1.6]][:pairs],
        *[[0.4, 0.4, 1.6], [1.6, 1.6, 0.4]][:pairs],
    ]
    residues = ["EL", "CN", "CN"] + ["CAT"] * pairs + ["ANI"] * pairs
    gro.write_text(
        f"model\n{len(names)}\n"
        + "".join(
            f"{i + 1 - (i > 1):5d}{res:<5}{atom:>5}{i + 1:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n"
            for i, (res, atom, (x, y, z)) in enumerate(zip(residues, names, positions, strict=True))
        )
        + "2 2 2\n"
    )
    refs = dict(
        system_asset_ref="cell",
        coordinate_ref=gro.name,
        topology_ref=top.name,
        force_field_ref="test",
        box_ref="cell",
        backend_profile_ref="openmm",
        parameters=dict(openmm_check=True, cutoff_nm=0.8),
    )
    pre = md_system_preflight(refs)
    assert pre["status"] == "PASS", pre.get("solution_diagnostic")
    assert pre["openmm"]["constraints"] == 1
    assert pre["openmm"]["molecule_charges_e"] == dict(EL=0, CN=0, CAT=1, ANI=-1)
    coordinates = app.GromacsGroFile(gro.name)
    ff = app.GromacsTopFile(top.name, periodicBoxVectors=coordinates.getPeriodicBoxVectors())
    paths = []
    for seed in (17, 29):
        system = ff.createSystem(
            nonbondedMethod=app.CutoffPeriodic, nonbondedCutoff=0.8 * unit.nanometer
        )
        system.setParticleMass(0, 0)
        barostat = mm.MonteCarloBarostat(1, 300, 0)
        barostat.setRandomNumberSeed(seed)
        system.addForce(barostat)
        integrator = mm.LangevinMiddleIntegrator(300, 1, 0.0005)
        integrator.setRandomNumberSeed(seed)
        sim = app.Simulation(
            ff.topology, system, integrator, mm.Platform.getPlatformByName("Reference")
        )
        sim.context.setPositions(coordinates.positions)
        sim.minimizeEnergy(maxIterations=30)
        sim.context.setVelocitiesToTemperature(300, seed)
        sim.step(8)
        barostat.setFrequency(4)
        sim.context.reinitialize(preserveState=True)
        sim.step(8)
        checkpoint = sim.context.createCheckpoint()
        sim.step(4)
        sim.context.loadCheckpoint(checkpoint)
        assert sim.currentStep == 16
        paths.append(f"{seed}.trr")
        xyz, box = [], []
        for _ in range(32):
            sim.step(2)
            state = sim.context.getState(positions=True, energy=True)
            assert np.isfinite(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
            xyz.append(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
            box.append(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
        steps = np.arange(18, 81, 2, dtype=np.int32)
        with md.open(paths[-1], "w") as f:
            f.write(np.array(xyz), time=steps * 0.0005, step=steps, box=np.array(box))
    selections = dict(
        step_interval=2,
        expected_last_step=80,
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[-0.85, 0, 0.85],
        block_frames=8,
        species=[dict(name="cation", sites=list(range(3, 3 + pairs)))],
        molecules=[dict(bonds=[[1, 2]], masses_da=[12, 14])]
        + [
            dict(atom_index=i, masses_da=[23 if name == "NA" else 35])
            for i, name in enumerate(names)
            if i >= 3
        ],
        shell=dict(center=0, radius_nm=0.7),
    )
    result = analyze_segments(
        [paths[0]], gro.name, 0, 1, seed=17, replicas=[dict(seed=29, paths=paths[1:])], **selections
    )
    for path, run in zip(paths, result["replicas"], strict=True):
        with md.open(path) as f:
            xyz, _, _, box, *_ = f.read()
        dist = np.linalg.norm(xyz[:, 1] - xyz[:, 2], axis=1)
        assert dist == pytest.approx([0.14] * 32, abs=1e-5)
        dz = xyz[:, 3 : 3 + pairs, 2] - xyz[:, 0:1, 2]
        h = box[:, 2, 2, None]
        dz -= np.rint(dz / h) * h
        count = (abs(dz) <= 0.85).sum(1)
        expected = np.mean(count / (box[:, 0, 0] * box[:, 1, 1] * 0.85 * 0.602214076))
        assert sum(run["species"][0]["profile"]["mol_L"]) == pytest.approx(expected)
        assert run["shell"]["representative"]["atom_indices"] == [0, 1, 2]
        crop = run["shell"]["representative"]
        assert crop["atom_names"] == ["AU", "C", "N"]
        assert crop["source_path"] == path
        assert crop["step"] == 18 + 2 * crop["frame"]
        assert crop["molecule_map"] == [dict(source_molecule=0, crop_indices=[1, 2])]
        assert crop["atom_serials"] == [1, 2, 3]
        # Re-encode the same coordinates, without claiming a LAMMPS integration.
        dump = tmp_path / (path + ".dump")
        with dump.open("w") as out:
            for step, coords, cell in zip(steps, xyz, box, strict=True):
                out.write(
                    f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n{len(names)}\nITEM: BOX BOUNDS pp pp pp\n"
                )
                for length in np.diag(cell):
                    out.write(f"0 {10 * float(length):.12g}\n")
                out.write("ITEM: ATOMS id element x y z\n")
                for j in reversed(range(len(names))):
                    pos = " ".join(f"{10 * float(v):.12g}" for v in coords[j])
                    out.write(f"{101 + j} {names[j].capitalize()} {pos}\n")
        for engine, dt in (("lammps_real", 0.5), ("lammps_metal", 0.0005)):
            native = dict(
                engine=engine,
                dt=dt,
                first_step=18,
                step_interval=2,
                topology_symbols=[v.capitalize() for v in names],
            )
            wrong = native["topology_symbols"].copy()
            wrong[3] = "N"
            with pytest.raises(ValueError, match="ID 104"):
                analyze_segments(
                    [str(dump)],
                    gro.name,
                    0,
                    1,
                    native=native | dict(topology_symbols=wrong),
                    **selections,
                )
            replay = analyze_segments(
                [str(dump)],
                gro.name,
                0,
                1,
                seed=run["seed"],
                native=native,
                **selections,
            )
            assert replay["time_ps"] == pytest.approx(run["time_ps"])
            assert replay["shell"]["representative"]["lammps_ids"] == [101, 102, 103]
            np.testing.assert_allclose([f["xyz_nm"] for f in replay["snapshots"]], xyz, atol=1e-7)
            assert replay["species"][0]["profile"]["mol_L"] == pytest.approx(
                run["species"][0]["profile"]["mol_L"]
            )
