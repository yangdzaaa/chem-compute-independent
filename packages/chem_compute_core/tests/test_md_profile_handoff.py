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
