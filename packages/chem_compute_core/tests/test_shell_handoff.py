import pytest
from test_campaign_handoffs import plan
from test_campaign_periodic_handoff import request
from test_md_replica_handoff import multi as multi


def setup_shell(md):
    for r in md["result"]["replicas"]:
        n = r["frames"]
        f = r["snapshots"][(n - 1) // 2]
        r["molecules"] = [dict(atom_indices=[1, 2])]
        r["shell"] = dict(
            center=0,
            radius_nm=0.2,
            entries=0,
            exits=0,
            coordination=[1] * n,
            joint_counts=[[1, 1]] * n,
            residence=[
                dict(
                    atom_indices=[1, 2],
                    events=1,
                    rebindings=0,
                    complete_events=0,
                    left_censored=True,
                    right_censored=True,
                    mean_complete_residence_ps=None,
                    longest_observed_span_ps=n - 1,
                )
            ],
            representative=dict(
                seed=r["seed"],
                frame=f["frame"],
                time_ps=f["time_ps"],
                atom_indices=[0, 1, 2],
                xyz_nm=f["xyz_nm"],
                cell_nm=f["cell_nm"],
            ),
        )
    return dict(request(md), shell_seed=2, cutoff_angstrom=2.0)


def test_shell(multi):
    data = setup_shell(multi)
    r = plan(data)
    assert r["status"] == "ok", r
    out = r["required_followups"][0]
    assert out["vasp"]["particle_ids"] == [91, 2, 37]
    assert out["md_source"]["selected_frame"]["seed"] == 2
    assert out["md_source"]["shell"][1]["residence"][0]["mean_complete_residence_ps"] is None


@pytest.mark.parametrize("bad", ["frame", "residence", "restart", "equilibrium", "missing"])
def test_invalid(multi, bad):
    data = setup_shell(multi)
    r = multi["result"]["replicas"][1]
    if bad == "frame":
        r["shell"]["representative"]["frame"] = 0
    if bad == "residence":
        r["shell"]["residence"][0]["mean_complete_residence_ps"] = 0
    if bad == "restart":
        r["snapshots"][2]["step"] = 0
    if bad == "equilibrium":
        r["equilibration"] = {"within_limits": False}
    if bad == "missing":
        r["snapshots"].pop()
    assert plan(data)["status"] == "BLOCK"


def test_stride(multi):
    data = setup_shell(multi)
    data["target"] = "aimd"
    data["vasp"]["incar_tags"].update(NSW=4, NBLOCK=2, POTIM=1.0, IBRION=0, TEBEG=300.0)
    v = plan(data)["required_followups"][0]["vasp"]
    data["vasp_result"] = dict(
        frame_ref=v["frame_ref"],
        input_sha256=v["input_sha256"],
        workdir="fixture",
        status="ok",
        trajectory_broken=False,
        xdatcar_steps=2,
        oszicar_steps=4,
        temperature_last=300.0,
        conditions={"NBLOCK": "2"},
    )
    assert plan(data)["required_followups"][0]["vasp"]["observation"]["trajectory_frames"] == 2
    data["vasp_result"]["conditions"]["NBLOCK"] = "3"
    assert plan(data)["status"] == "BLOCK"
