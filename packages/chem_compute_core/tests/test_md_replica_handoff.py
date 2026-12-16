import numpy as np
import pytest
from test_campaign_handoffs import plan
from test_md_profile_handoff import coupled, snapshot


@pytest.fixture
def multi():
    runs = []
    for seed, n, inside in [(1, 12, 0), (2, 4, 4), (3, 4, 3)]:
        frames = []
        for i in range(n):
            xyz = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1 if i < inside else 0.4], [0.01 * seed, 0.0, 0.1]]
            frames.append(
                dict(
                    frame=i,
                    time_ps=float(i),
                    xyz_nm=xyz,
                    whole_xyz_nm=xyz,
                    box_nm=[4.0] * 3,
                    cell_nm=(np.eye(3) * 4).tolist(),
                    normal=[0.0, 0.0, 1.0],
                    atom_indices=[0, 1, 2],
                    nm_to_angstrom=10,
                    edges_nm=[0.0, 0.25, 0.5],
                    source_path=f"{seed}.xtc",
                    source_frame=i + 1,
                    joined_frame=i + 1,
                    step=100 + i,
                    topology="top.pdb",
                    atom_names=["Pt", "C", "N"],
                    atom_serials=[91, 2, 37],
                    seed=seed,
                )
            )
        r = dict(
            seed=seed,
            frames=n,
            time_ps=list(range(n)),
            edges_nm=[0.0, 0.25, 0.5],
            blocks=2,
            snapshots=frames,
        )
        for label, k in [("C", 1), ("N", 2)]:
            a = np.array([np.histogram([s["xyz_nm"][k][2]], r["edges_nm"])[0] for s in frames]) / 4
            b = a.reshape(2, -1, 2).mean(1) / 0.602214076
            r[label] = dict(
                mol_L=b.mean(0).tolist(),
                number_nm3=a.mean(0).tolist(),
                block_means_mol_L=b.tolist(),
                block_sem_mol_L=(b.std(0, ddof=1) / np.sqrt(2)).tolist(),
            )
        runs.append(r)
    ensemble = {}
    for label in ("C", "N"):
        a = np.array([r[label]["mol_L"] for r in runs])
        ensemble[label] = dict(
            mol_L=a.mean(0).tolist(), replica_sem_mol_L=(a.std(0, ddof=1) / np.sqrt(3)).tolist()
        )
    for r in runs:
        for f in r["snapshots"]:
            f.update(
                concentration_block_sem_mol_L={k: r[k]["block_sem_mol_L"] for k in ensemble},
                concentration_replica_sem_mol_L={
                    k: ensemble[k]["replica_sem_mol_L"] for k in ensemble
                },
            )
    return dict(
        result=dict(
            status="ok",
            replicas=runs,
            edges_nm=runs[0]["edges_nm"],
            ensemble=ensemble,
            weighting="equal per replica; independent seeds declared, independence not verified",
        ),
        topology="top.pdb",
        sampling_ref="study",
        temperature_k=300.0,
        symbols=["Pt", "C", "N"],
        particle_ids=[91, 2, 37],
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        independent_replicas_ref="design",
    )


def test_equal_weight_mode(multi):
    out = snapshot(multi)
    assert out["status"] == "ok", out
    entry = out["required_followups"][0]
    source = entry["md_source"]
    assert source["selected_frame"]["source_path"] == "2.xtc"
    assert source["selected_frame"]["seed"] == 2
    assert entry["contact_ids"] == [2, 37]
    assert source["ensemble"]["C"]["mol_L"][0] == pytest.approx(7 / 12 / 4 / 0.602214076)
    assert entry["joint_probabilities"][1]["probability"] == pytest.approx(7 / 12)


def test_no_independence(multi):
    del multi["independent_replicas_ref"]
    source = snapshot(multi)["required_followups"][0]["md_source"]
    assert "replica_sem_mol_L" not in source["ensemble"]["C"]
    assert "concentration_replica_sem_mol_L" not in source["selected_frame"]
    assert (
        plan(coupled(multi), "microkinetics")["required_followups"][0]["uncertainty"]["status"]
        == "insufficient_evidence"
    )


@pytest.mark.parametrize(
    "change", ["path", "seed", "topology", "summary", "edges", "missing", "serial"]
)
def test_incompatible(multi, change):
    raw = multi["result"]
    run = raw["replicas"][1]
    if change == "summary":
        raw["ensemble"]["C"]["mol_L"][0] += 0.1
    elif change == "edges":
        run["edges_nm"] = [0.0, 0.24, 0.5]
    elif change == "missing":
        del run["N"]
    else:
        if change == "seed":
            run["seed"] = 1
        for f in run["snapshots"]:
            f.update(
                {
                    "path": dict(source_path="1.xtc"),
                    "seed": dict(seed=1),
                    "topology": dict(topology="other"),
                    "serial": dict(atom_serials=[91, 37, 2]),
                }[change]
            )
    assert snapshot(multi)["status"] == "BLOCK"


def test_kinetic_replicas(multi):
    entry = plan(coupled(multi), "microkinetics")["required_followups"][0]
    assert entry["uncertainty"]["status"] == "paired_delete_one_replica"
    assert entry["uncertainty"]["selectivity_sem"]["COout"] > 0
    assert entry["selectivity"]["COout"] == pytest.approx(7 / 19)


def test_yield_sensitivity(multi):
    data = coupled(multi)
    data["sensitivity_ev"] = {"tsC": 0.001}
    out = plan(data, "microkinetics")["required_followups"][0]
    assert out["kind"] == "prediction"
    assert out["yield_per_site"]["COout"] > 0
    assert out["uncertainty"]["yield_sem"]["COout"] > 0
    assert out["sensitivity"]["tsC"]["yield_per_site_per_ev"]["COout"] < 0
    assert abs(sum(out["sensitivity"]["tsC"]["selectivity_per_ev"].values())) < 1e-9


def test_solvent_shell(multi):
    for r in multi["result"]["replicas"]:
        r["molecules"] = [{"atom_indices": [1, 2]}]
    data = dict(
        md_analysis=multi, center=91, cutoff_angstrom=2.0, target="dft", shell_radius_angstrom=1.01
    )
    result = plan(data)["required_followups"][0]
    assert result["shell"]["particle_ids"] == [91, 2, 37]
    assert result["unique_geometry_count"] == 4
    assert result["md_source"]["replicas"][0]["correlation"]["C"][0]["effective_frames"] is None
    multi["result"]["replicas"][1]["molecules"] = []
    assert plan(data)["status"] == "BLOCK"
