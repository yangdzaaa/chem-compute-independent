import pytest
from test_campaign_handoffs import plan
from test_md_profile_handoff import coupled
from test_md_replica_handoff import multi as multi


def example(multi):
    data = coupled(multi)
    for step in data["steps"]:
        step["forward_barrier_ev"] = 0.08
    data["time_s"] = 3e-12
    data["local_activity"].update(
        max_mol_L=2.0,
        exposure=dict(
            site_particle_ids=[91],
            radius_nm=1.5,
            boundaries_ps=[0.0, 1.0, 3.0],
            interpolation="left_hold",
            sampling_ref="common-clock",
        ),
    )
    return data


def test_joint(multi):
    out = plan(example(multi), "microkinetics")
    assert out["status"] == "ok", out
    r = out["required_followups"][0]
    assert len(r["strata"]) == 2
    row = r["strata"][1]
    assert row["joint_fraction"] == pytest.approx(2 / 3)
    assert row["selectivity_sem"]["COout"] > 0
    assert row["flux_sem_per_site_s"]["tsC"] > 0
    assert sum(row["selectivity"].values()) == pytest.approx(1)
    assert row["duration_s"] == pytest.approx(2e-12, abs=1e-22)
    assert row["concentration_sem_mol_L"]["C"] > 0
    assert row["uncertainty"] == "paired_delete_one_group"


def test_cluster(multi):
    data = example(multi)
    del multi["independent_replicas_ref"]
    data["local_activity"]["exposure"].update(groups=[[1, 2], [3]], independent_groups_ref="design")
    row = plan(data, "microkinetics")["required_followups"][0]["strata"][0]
    assert row["uncertainty"] == "insufficient_evidence" and "selectivity_sem" not in row
    assert row["joint_fraction"] == pytest.approx(0.75)


@pytest.mark.parametrize("field", ["clock", "range", "missing", "sites", "groups", "standard"])
def test_block(multi, field):
    data = example(multi)
    cfg = data["local_activity"]
    if field == "clock":
        cfg["exposure"]["boundaries_ps"][-1] = 4.0
    if field == "range":
        cfg["max_mol_L"] = 0.5
    if field == "missing":
        del data["steps"][0]["forward_barrier_ev"]
    if field == "sites":
        cfg["exposure"]["site_particle_ids"] = [2]
    if field == "groups":
        cfg["exposure"]["groups"] = [[1, 2], [2, 3]]
    if field == "standard":
        cfg["standard_mol_L"] = 2.0
    assert plan(data, "microkinetics")["status"] == "BLOCK"
