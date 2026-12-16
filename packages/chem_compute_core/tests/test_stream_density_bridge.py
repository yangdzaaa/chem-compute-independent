import hashlib
import json

import pytest
from test_campaign_handoffs import plan
from test_md_profile_handoff import coupled


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def identity(path):
    s = path.stat()
    return [
        str(path.resolve()),
        s.st_size,
        str(s.st_mtime_ns),
        str(s.st_ctime_ns),
        str(s.st_dev),
        str(s.st_ino),
    ]


@pytest.fixture
def online(tmp_path):
    top = tmp_path / "top"
    xtc = tmp_path / "stream"
    top.write_bytes(b"top")
    xtc.write_bytes(b"fixture")
    args = dict(surface=[0], carbon=[1], nitrogen=[2], edges_nm=[0.0, 0.25], block_frames=2)
    cfg = digest([identity(top), 0, 1, 7, args])
    state = dict(
        config=cfg, files=[identity(xtc)], selected=4, mean=[[0.1], [0.2]], m2=[[0.0], [0.0]]
    )
    state["state_sha256"] = digest(state)

    def marker(c):
        return dict(mol_L=[c], number_nm3=[c * 0.602214076], block_sem_mol_L=[0.0])

    result = dict(
        status="ok",
        resume_state=state,
        frames=4,
        new_frames=0,
        blocks=2,
        pending_frames=0,
        seed=7,
        C=marker(0.1),
        N=marker(0.2),
        edges_nm=args["edges_nm"],
    )
    args.update(
        topology=str(top), paths=[str(xtc)], discard_ps=0, stride=1, detail="density", seed=7
    )
    data = coupled(
        dict(stream_request=args, result=result, temperature_k=300.0, sampling_ref="fixture")
    )
    del data["local_activity"]["independent_blocks_ref"]
    return data


def test_online(online):
    out = plan(online, "microkinetics")["required_followups"][0]
    assert out["selectivity"]["COout"] == pytest.approx(1 / 3)
    assert out["uncertainty"]["status"] == "insufficient_evidence"
    online["md_analysis"]["independent_replicas_ref"] = " "
    assert plan(online, "microkinetics")["status"] == "BLOCK"


def test_paired_prefixes(online):
    import numpy as np

    md = online["md_analysis"]
    result = md["result"]
    rows = np.array([[0.05, 0.25], [0.1, 0.2], [0.15, 0.15]])
    states = []
    for n in range(1, 4):
        state = dict(result["resume_state"])
        del state["state_sha256"]
        state.update(
            selected=n * 2,
            total=n * 2,
            first_time=0.0,
            interval=1.0,
            mean=rows[:n].mean(0)[:, None].tolist(),
            m2=(rows[:n].var(0) * n)[:, None].tolist(),
        )
        state["state_sha256"] = digest(state)
        states.append(state)
    result.update(frames=6, blocks=3, resume_state=states[-1])
    for label in "CN":
        result[label]["block_sem_mol_L"] = [0.05 / np.sqrt(3)]
    md["block_prefixes"] = states[:-1]
    out = plan(online, "microkinetics")["required_followups"][0]
    assert out["uncertainty"]["status"] == "insufficient_evidence"
    online["local_activity"]["independent_blocks_ref"] = "decorrelation-study"
    out = plan(online, "microkinetics")["required_followups"][0]
    assert out["uncertainty"]["selectivity_sem"]["COout"] == pytest.approx(1 / 6 / np.sqrt(3))
    assert out["uncertainty"]["mean_covariance_mol2_L2"][0][1] == pytest.approx(-(0.05**2) / 3)
    for key, bad in [("interval", 2.0), ("total", 3), ("m2", [[0.1], [0.1]]), ("config", "other")]:
        changed = dict(states[0])
        del changed["state_sha256"]
        changed[key] = bad
        changed["state_sha256"] = digest(changed)
        md["block_prefixes"] = [changed, states[1]]
        assert plan(online, "microkinetics")["status"] == "BLOCK"
    md["block_prefixes"] = states[:1]
    assert plan(online, "microkinetics")["status"] == "BLOCK"


@pytest.mark.parametrize("case", ["metadata", "replaced", "partial", "statistics", "topology"])
def test_bad_online(online, tmp_path, case):
    md = online["md_analysis"]
    if case == "metadata":
        md["stream_request"]["carbon"] = [2]
    if case == "replaced":
        (tmp_path / "stream").write_bytes(b"replacement")
    if case == "partial":
        md["result"]["pending_bytes"] = 3
    if case == "statistics":
        md["result"]["C"]["mol_L"][0] = 0.2
    if case == "topology":
        (tmp_path / "top").write_bytes(b"replaced")
    assert plan(online, "microkinetics")["status"] == "BLOCK"
