from hashlib import sha256

from test_campaign_handoffs import plan
from test_md_replica_handoff import multi as multi


def request(md, target="dft"):
    symbols = md["symbols"]
    tags = {"ENCUT": 400, "NSW": 0}
    if target == "aimd":
        tags.update(NSW=2, IBRION=0, TEBEG=300.0, POTIM=1.0)
    return dict(
        md_analysis=md,
        center=md["particle_ids"][0],
        cutoff_angstrom=3.0,
        target=target,
        vasp=dict(
            charge=0,
            spin_multiplicity=1,
            render_id="test",
            selective_dynamics_flags=[[True] * 3 for _ in symbols],
            method_profile=dict(
                profile_id="test",
                version="1",
                engine_family="vasp",
                software_versions=["fixture"],
                parameters={"basis": "caller"},
                convergence={"basis": "caller"},
                validator_gate_ids=["test"],
                citation_refs=["test"],
                known_limitations=["fixture"],
            ),
            incar_tags=tags,
            kpoints=dict(mode="gamma", mesh=[1, 1, 1], shift=[0, 0, 0]),
            potcar_policy=dict(
                policy_ref="fixture",
                element_order=symbols,
                potential_refs=["potential." + s for s in symbols],
                content_hashes=["sha256:" + sha256(s.encode()).hexdigest() for s in symbols],
            ),
            potcar_content_sha256="a" * 64,
            potcar_byte_length=100,
        ),
    )


def rendered(data):
    out = plan(data)
    assert out["status"] == "ok", out
    return out["required_followups"][0]["vasp"]


def assessment(v):
    return dict(
        status="accepted",
        stage="static",
        blockers=[],
        method_profile="test",
        method_version="1",
        input_sha256={"/run/" + k: x for k, x in v["input_sha256"].items()},
        summary=dict(completed=True, error_markers=[], source_sha256="c" * 64),
        electronic=dict(last_cycle_converged=True, energy_sigma0_ev=-11.0),
    )


def test_static(multi):
    data = request(multi)
    v = rendered(data)
    assert v["kind"] == "plan" and v["particle_ids"] == [91, 2, 37]
    data["vasp_result"] = assessment(v)
    assert rendered(data)["observation"]["energy_sigma0_ev"] == -11.0
    data["vasp_result"]["input_sha256"]["/run/POSCAR"] = "a" * 64
    assert plan(data)["status"] == "BLOCK"


def test_aimd(multi):
    data = request(multi, "aimd")
    v = rendered(data)
    data["vasp_result"] = dict(
        status="ok",
        trajectory_broken=False,
        oszicar_steps=2,
        xdatcar_steps=2,
        temperature_last=304.0,
        input_sha256=v["input_sha256"],
        workdir="/run",
    )
    assert rendered(data)["observation"]["temperature_last_k"] == 304.0
    data["vasp_result"]["trajectory_broken"] = True
    assert plan(data)["status"] == "BLOCK"
