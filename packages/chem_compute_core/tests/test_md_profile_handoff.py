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


def test_md_receipt(profile):
    out = snapshot(profile)["required_followups"][0]
    assert out["particle_ids"] == [91, 2, 37]
    assert out["contact_ids"] == [2, 37]
    assert out["joint_counts"][0]["frames"] == 5
    assert out["md_source"]["sampling_ref"] == "sample1"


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
