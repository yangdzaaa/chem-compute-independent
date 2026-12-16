import pytest
from _mcp_router_helpers import load_mcp_module


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    fn = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups

    def run(**kw):
        task = dict(
            task_family="bridge_batch",
            batch_ref="demo",
            project_id="test",
            source_ref="v1",
            changes_only=True,
        )
        return fn({"task": task | kw})

    return run


def item(i, e=1.0):
    return dict(
        task_id=i,
        task_family="periodic_review",
        gate_status="PASS",
        handoff=dict(completed=True, error_markers=[], source_sha256="a" * 64, energy_sigma0_ev=e),
    )


def test_cross_process(batch, tmp_path):
    a = batch(items=[item("a"), item("b")])
    token = a["snapshot_token"]
    same = batch(since_token=token, changes=[], detail_ids=["a"])
    assert same["reused"] == 2 and same["rows"] == []
    for k in ("batch_ref", "project_id", "source_ref"):
        assert batch(since_token=token, changes=[], **{k: "other"})["status"] == "BLOCK"
    b = batch(since_token=token, changes=[item("a", 3.0)], removed_ids=["b"])
    assert b["removed_ids"] == ["b"] and len(b["rows"]) == 1
    assert batch(since_token=token, changes=[], removed_ids=["x"])["status"] == "BLOCK"
    assert batch(changes=[])["status"] == "BLOCK"
    path = next(tmp_path.rglob(token + ".json"))
    path.write_bytes(b"{}")
    assert batch(since_token=token, changes=[])["status"] == "BLOCK"
    restored = batch(since_token=token, items=[item("a"), item("b")])
    assert restored["baseline"] == "unavailable" and len(restored["rows"]) == 2
    assert batch(since_token=token, changes=[])["reused"] == 2


def test_concurrent_branches(batch):
    from concurrent.futures import ThreadPoolExecutor

    token = batch(items=[item("a")])["snapshot_token"]

    def run(e):
        return batch(since_token=token, changes=[item("a", e)])["snapshot_token"]

    with ThreadPoolExecutor(4) as pool:
        tokens = list(pool.map(run, [2, 3, 2, 3]))
    assert tokens[:2] == tokens[2:] and tokens[0] != tokens[1]
    for n, t in enumerate(tokens[:2], 2):
        out = batch(since_token=t, changes=[], detail_ids=["a"])
        assert out["details"]["a"]["required_followups"][0]["energy_sigma0_ev"] == n


def test_reorder_and_deadline_recovery(batch):
    items = [item("a"), dict(item("b"), depends_on=["a"]), item("c")]
    baseline = batch(items=items)
    token = baseline["snapshot_token"]
    reordered = batch(since_token=token, items=items[::-1])
    assert reordered["snapshot_token"] == token
    assert reordered["rows"] == [] and reordered["reused"] == 3
    assert baseline["snapshot_io"]["written_bytes"] == reordered["snapshot_io"]["read_bytes"]
    assert reordered["snapshot_io"]["written_bytes"] == 0
    pending = batch(since_token=token, changes=[item("a", 2.0)], timeout_s=1e-12)
    assert pending["pending"] == 1 and pending["failed"] == 1
    assert pending["reused"] == 1 and pending["solver_invocations"] == 0
    assert {row["task_id"] for row in pending["rows"]} == {"a", "b"}
    fixed = batch(since_token=pending["snapshot_token"], changes=[], detail_ids=["a"])
    assert fixed["status"] == "ok" and fixed["solver_invocations"] == 2
    assert fixed["details"]["a"]["required_followups"][0]["energy_sigma0_ev"] == 2.0


def test_recheck_external(batch, tmp_path):
    import hashlib

    from test_campaign_handoffs import interface, plan

    data = dict(interface.__wrapped__(), exports=["qe"])
    path = tmp_path / "qe.log"
    path.write_text("!    total energy              =   -2.0 Ry\nJOB DONE.\n")
    fragment = plan(data)["required_followups"][0]["fragment_sha256"]["qe"]
    data["output_files"] = {
        "qe": dict(
            path=str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            fragment_sha256=fragment,
            exit_code=0,
        )
    }
    task = dict(task_id="file", gate_status="PASS", task_family="md_interface", handoff=data)
    a = batch(items=[task])
    assert a["status"] == "ok"
    path.write_text("changed")
    out = batch(since_token=a["snapshot_token"], changes=[])
    assert out["failed"] == 1 and out["reused"] == 0


def test_interrupted_publication_retains_baseline(batch, tmp_path, monkeypatch):
    import os

    token = batch(items=[item("a"), item("b")])["snapshot_token"]
    task = dict(since_token=token, changes=[item("a", 2.0)])

    def interrupted(*_):
        raise OSError("interrupted before publishing")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupted)
        assert batch(**task)["status"] == "BLOCK"
    assert [p.name for p in (tmp_path / "bridge-snapshots").iterdir()] == [token + ".json"]
    assert batch(since_token=token, changes=[])["reused"] == 2
    recovered = batch(**task)
    assert recovered["recomputed"] == recovered["reused"] == 1
    assert recovered["rows"][0]["energy_sigma0_ev"] == 2.0


def test_dependencies(batch):
    mid = dict(item("b"), depends_on=["a"])
    last = dict(item("c"), depends_on=["b"])
    a = batch(items=[last, mid, item("a"), item("d")])
    b = batch(since_token=a["snapshot_token"], changes=[item("a", 2.0)])
    assert b["recomputed"] == 3 and b["reused"] == 1
    assert {r["task_id"] for r in b["rows"]} == {"a", "b", "c"}
    c = batch(since_token=b["snapshot_token"], changes=[], removed_ids=["a"])
    assert c["failed"] == 2
    d = batch(since_token=c["snapshot_token"], changes=[item("a", 2.0)])
    assert d["failed"] == 0 and d["reused"] == 1
    assert batch(items=[mid, dict(item("a"), depends_on=["b"])])["status"] == "BLOCK"


def test_isolation(batch, tmp_path, monkeypatch):
    import os

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path / "one"))
    token = batch(items=[item("a")])["snapshot_token"]
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path / "two"))
    assert batch(since_token=token, changes=[])["status"] == "BLOCK"
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path / "one"))
    if hasattr(os, "geteuid"):
        with monkeypatch.context() as patch:
            patch.setattr(os, "geteuid", lambda: -1)
            assert batch(since_token=token, changes=[])["status"] == "BLOCK"
    next(tmp_path.rglob(token + ".json")).chmod(0o644)
    assert batch(since_token=token, changes=[])["status"] == "BLOCK"
