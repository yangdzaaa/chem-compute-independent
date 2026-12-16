import numpy as np
import pytest
from test_campaign_handoffs import plan


@pytest.fixture
def profile():
    frames = []
    for i in range(8):
        z = 0.1 if i in (0, 1, 2, 4, 5, 6) else 0.4
        frames.append(
            dict(
                time_ps=float(i),
                box_nm=[4.0, 4.0, 4.0],
                xyz_nm=[[0.0, 0.0, 0.0], [0.0, 0.0, z], [0.0, 0.0, 0.15 if i != 1 else 0.45]],
            )
        )
    result = dict(
        status="ok",
        time_ps=list(range(8)),
        frames=8,
        blocks=4,
        edges_nm=[0.0, 0.25, 0.5],
        snapshots=frames,
    )
    for key, i in [("C", 1), ("N", 2)]:
        arr = (
            np.array([np.histogram([f["xyz_nm"][i][2]], result["edges_nm"])[0] for f in frames])
            / 4.0
        )
        b = arr.reshape(4, 2, 2).mean(axis=1) / 0.602214076
        result[key] = dict(
            number_nm3=arr.mean(axis=0).tolist(),
            mol_L=b.mean(axis=0).tolist(),
            block_means_mol_L=b.tolist(),
            block_sem_mol_L=(b.std(axis=0, ddof=1) / 2).tolist(),
        )
    return dict(
        result=result,
        paths=["test.xtc"],
        topology="test.pdb",
        sampling_ref="sample1",
        symbols=["Pt", "C", "N"],
        particle_ids=[91, 2, 37],
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        temperature_k=300.0,
    )


def snapshot(profile):
    return plan(dict(md_analysis=profile, center=91, cutoff_angstrom=2.0, target="dft"))


def test_nonideal_local_activity(profile):
    data = coupled(profile)
    config = data["local_activity"]
    config.update(
        model="constant_activity_coefficient",
        max_mol_L=1.0,
        activity_coefficients={
            "C": dict(gamma=2.0, range_mol_L=[0.0, 1.0], evidence="C-fit"),
            "N": dict(gamma=0.5, range_mol_L=[0.0, 1.0], evidence="N-fit"),
        },
    )
    out = plan(data, "microkinetics")
    assert out["status"] == "ok", out.get("caveats")
    result = out["required_followups"][0]
    assert result["reservoir_activities"]["CO"] == pytest.approx(
        2 * profile["result"]["C"]["mol_L"][0]
    )
    assert result["reservoir_activities"]["NH3"] == pytest.approx(
        profile["result"]["N"]["mol_L"][0] / 2
    )
    config["activity_coefficients"]["C"]["range_mol_L"][1] = 0.39
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def test_input_files(profile, tmp_path):
    import hashlib

    paths = [tmp_path / name for name in ("top.gro", "run.xtc")]
    profile.update(topology=str(paths[0]), paths=[str(paths[1])], input_sha256={})
    for path in paths:
        path.write_bytes(path.name.encode())
        profile["input_sha256"][str(path)] = hashlib.sha256(path.name.encode()).hexdigest()
    out = snapshot(profile)["required_followups"][0]
    assert out["md_source"]["input_identity_checked"]
    paths[1].write_bytes(b"changed")
    assert snapshot(profile)["status"] == "BLOCK"
    paths[1].write_bytes(b"run.xtc")
    assert snapshot(profile)["status"] == "ok"
    profile["result"]["snapshots"][0]["xyz_nm"].pop()
    assert snapshot(profile)["status"] == "BLOCK"


def test_md_receipt(profile):
    out = snapshot(profile)["required_followups"][0]
    assert out["particle_ids"] == [91, 2, 37]
    assert out["contact_ids"] == [2, 37]
    assert out["joint_counts"][0]["frames"] == 5
    assert out["md_source"]["sampling_ref"] == "sample1"


def test_xtc_to_snapshot_and_kinetics(tmp_path, profile):
    from io import StringIO

    from _mcp_router_helpers import load_chem_mcp_server
    from ase.io import read

    md = pytest.importorskip("mdtraj")
    top = tmp_path / "test.pdb"
    xtc = tmp_path / "test.xtc"
    topology = md.Topology()
    residue = topology.add_residue("MOL", topology.add_chain())
    for symbol, serial in zip(profile["symbols"], profile["particle_ids"], strict=True):
        topology.add_atom(symbol, md.element.get_by_symbol(symbol), residue, serial=serial)
    frames = profile["result"]["snapshots"]
    xyz = np.array([f["xyz_nm"] for f in frames], dtype=np.float32)
    md.Trajectory(xyz[:1], topology).save_pdb(str(top))
    cell = np.array([[4, 0, 0], [0.4, 4, 0], [0.15, 0, 4]], dtype=np.float32)
    with md.open(str(xtc), "w") as stream:
        stream.write(
            xyz,
            time=np.arange(8, dtype=np.float32),
            step=np.arange(8, dtype=np.int32) * 100,
            box=np.repeat(cell[None], 8, axis=0),
        )
    profile.update(paths=[str(xtc)], topology=str(top))
    args = {k: profile[k] for k in ("paths", "topology", "surface", "carbon", "nitrogen")}
    args.update(
        edges_nm=profile["result"]["edges_nm"],
        discard_ps=0,
        stride=1,
        block_frames=2,
        extract=list(range(8)),
    )
    response = load_chem_mcp_server().chem_compute_call_tool(
        dict(server="md-analysis", tool="md_analysis_interface", arguments=args)
    )
    assert response["result_status"] == "ok", response
    profile["result"] = response["result"]
    result = snapshot(profile)
    assert result["status"] == "ok", result
    entry = result["required_followups"][0]
    assert entry["particle_ids"] == [91, 2, 37]
    assert entry["joint_counts"][0]["frames"] == 5
    atoms = read(StringIO(entry["poscar"]), format="vasp")
    np.testing.assert_allclose(atoms.cell.array, cell * 10)
    out = plan(coupled(profile), "microkinetics")["required_followups"][0]
    assert out["pool_totals"] == pytest.approx({"M": 1})
    assert out["selectivity"]["COout"] == pytest.approx(6 / 13)
    profile["result"]["snapshots"][0]["normal"] = [0, 1, 0]
    assert snapshot(profile)["status"] == "BLOCK"


@pytest.mark.parametrize(
    "field",
    ["time_ps", "edges_nm", "symbols", "particle_ids", "snapshots", "mol_L", "block_sem_mol_L"],
)
def test_bad_profile(profile, field):
    result = profile["result"]
    if field in ("symbols", "particle_ids"):
        profile[field][1] = profile[field][2]
    elif field == "snapshots":
        result[field].pop()
    elif field in ("time_ps", "edges_nm"):
        result[field][1] += 0.01
    else:
        result["C"][field][0] += 0.01
    assert snapshot(profile)["status"] == "BLOCK"


@pytest.fixture
def tilted(profile):
    from copy import deepcopy

    r = profile["result"]
    areas = np.array([16.0, 20.0] * 4)
    r.update(
        normals=[[0.0, -1.0, 0.0]] * 8,
        area_nm2=areas.tolist(),
        height_nm=[4.0] * 8,
        bin_volumes_nm3=(areas[:, None] * np.diff(r["edges_nm"])).tolist(),
        seed=42,
    )
    for label, index in [("C", 1), ("N", 2)]:
        y = np.array(
            [np.histogram([f["xyz_nm"][index][2]], r["edges_nm"])[0] for f in r["snapshots"]]
        )
        b = (y / (areas[:, None] * 0.25 * 0.602214076)).reshape(4, 2, 2).mean(1)
        r[label].update(
            mol_L=b.mean(0).tolist(),
            number_nm3=(b.mean(0) * 0.602214076).tolist(),
            block_means_mol_L=b.tolist(),
            block_sem_mol_L=(b.std(0, ddof=1) / 2).tolist(),
        )
    for i, f in enumerate(r["snapshots"]):
        cell = [[4.0, 0.0, 0.0], [0.4, 0.0, areas[i] / 4], [0.1, -4.0, 0.0]]
        whole = [[0.0, -z, 0.0] for _, _, z in f["xyz_nm"]]
        wrapped = deepcopy(whole)
        wrapped[2][0] += 4.0
        f.update(
            frame=i,
            xyz_nm=wrapped,
            whole_xyz_nm=whole,
            cell_nm=cell,
            box_nm=np.linalg.norm(cell, axis=1).tolist(),
            normal=[0.0, -1.0, 0.0],
            atom_indices=[0, 1, 2],
            nm_to_angstrom=10,
            edges_nm=r["edges_nm"].copy(),
            concentration_block_sem_mol_L={k: r[k]["block_sem_mol_L"].copy() for k in ("C", "N")},
            concentration_replica_sem_mol_L={"C": [0.0, 0.0], "N": [0.0, 0.0]},
            source_path="test.xtc",
            source_frame=2 * i + 1,
            joined_frame=2 * i + 1,
            step=200 * i + 100,
            topology="test.pdb",
            atom_names=["PT", "C", "N"],
            atom_serials=[91, 2, 37],
            seed=42,
        )
    return profile


def test_tilted(tilted):
    from io import StringIO

    from ase.io import read

    result = snapshot(tilted)
    assert result["status"] == "ok", result
    entry = result["required_followups"][0]
    selected = entry["md_source"]["selected_frame"]
    assert selected["step"] == 100 and selected["atom_serials"] == [91, 2, 37]
    atoms = read(StringIO(entry["poscar"]), format="vasp")
    np.testing.assert_allclose(atoms.cell.array, [[40, 0, 0], [4, 0, 40], [1, -40, 0]])
    assert atoms.positions[2, 0] == pytest.approx(0.0)
    out = plan(coupled(tilted), "microkinetics")["required_followups"][0]
    assert out["uncertainty"]["production_sem"]["COout"] > 0
    assert out["reservoir_activities"]["CO"] == pytest.approx(tilted["result"]["C"]["mol_L"][0])


@pytest.mark.parametrize(
    "field",
    [
        "normal",
        "cell_nm",
        "atom_indices",
        "frame",
        "atom_serials",
        "atom_names",
        "source_path",
        "whole_xyz_nm",
        "edges_nm",
        "nm_to_angstrom",
        "area_nm2",
        "block_sem",
    ],
)
def test_tilted_mismatch(tilted, field):
    r = tilted["result"]
    f = r["snapshots"][2]
    if field == "area_nm2":
        r[field][2] += 1
    elif field == "block_sem":
        f["concentration_block_sem_mol_L"]["C"][0] += 0.1
    elif field == "whole_xyz_nm":
        f[field][0][0] += 0.1
    elif field == "cell_nm":
        del f[field]
    else:
        f[field] = dict(
            normal=[0, 0, 1],
            atom_indices=[1, 0, 2],
            frame=3,
            atom_names=["Pt", "N", "C"],
            atom_serials=[91, 37, 2],
            source_path="other.xtc",
            edges_nm=[0, 0.3, 0.5],
            nm_to_angstrom=1,
        )[field]
    assert snapshot(tilted)["status"] == "BLOCK"


def coupled(profile):
    from test_open_kinetics import competition

    net = competition.__wrapped__()
    for suffix in ("", "*"):
        net["species"]["NH3" + suffix] = dict(net["species"].pop("N2" + suffix), formula="NH3")
    net["initial"]["NH3*"] = net["initial"].pop("N2*")
    net["steps"][1].update(reactants={"NH3": 1, "*": 1}, products={"NH3*": 1})
    for key in ("CO", "NH3"):
        s = net["species"][key]
        for field in ("pressure_bar", "standard_pressure_bar", "activity"):
            s.pop(field, None)
        net["species"][key + "out"] = dict(s, activity=0.0)
        net["steps"].append(
            dict(
                net["steps"][0],
                reactants={key + "*": 1},
                products={key + "out": 1, "*": 1},
                ts=key + "out",
                connectivity_evidence=key + "out.irc",
            )
        )
    for row in [*net["species"].values(), *net["steps"]]:
        row["reference_state"] = "solution-1M"
    net.update(
        md_analysis=profile,
        local_activity=dict(
            model="ideal_dilute",
            standard_mol_L=1.0,
            max_mol_L=0.5,
            applicability="synthetic dilute marker test",
            reference_state="solution-1M",
            bin_nm=[0.0, 0.25],
            markers={"C": "CO", "N": "NH3"},
            identity_ref="top.map",
            independent_blocks_ref="fixture",
            products=["COout", "NH3out"],
        ),
    )
    return net


def test_propagate(profile):
    data = coupled(profile)
    out = plan(data, "microkinetics")["required_followups"][0]
    assert out["reservoir_activities"]["CO"] == pytest.approx(0.75 / 4 / 0.602214076)
    assert out["pool_totals"] == pytest.approx({"M": 1})
    assert out["selectivity"]["COout"] == pytest.approx(6 / 13)
    assert out["uncertainty"]["selectivity_sem"]["COout"] > 0
    assert out["uncertainty"]["production_sem"]["COout"] > 0


@pytest.mark.parametrize(
    "field", ["model", "reference_state", "identity_ref", "standard_mol_L", "applicability"]
)
def test_missing_model(profile, field):
    data = coupled(profile)
    del data["local_activity"][field]
    assert plan(data, "microkinetics")["status"] == "BLOCK"


def test_unresolved_sampling(profile):
    data = coupled(profile)
    del data["local_activity"]["independent_blocks_ref"]
    result = plan(data, "microkinetics")["required_followups"][0]
    assert result["uncertainty"]["status"] == "insufficient_evidence"
    assert "selectivity_sem" not in result["uncertainty"]


def test_two_blocks(profile):
    r = profile["result"]
    r["blocks"] = 2
    for label in ("C", "N"):
        b = np.array(r[label]["block_means_mol_L"]).reshape(2, 2, 2).mean(axis=1)
        r[label].update(
            block_means_mol_L=b.tolist(), block_sem_mol_L=(b.std(0, ddof=1) / np.sqrt(2)).tolist()
        )
    out = plan(coupled(profile), "microkinetics")["required_followups"][0]
    assert out["uncertainty"]["status"] == "insufficient_evidence"


@pytest.mark.parametrize(
    "change", [dict(bin_nm=[0.0, 0.5]), dict(max_mol_L=0.01), dict(reference_state="1bar")]
)
def test_invalid_mapping(profile, change):
    data = coupled(profile)
    data["local_activity"].update(change)
    assert plan(data, "microkinetics")["status"] == "BLOCK"
