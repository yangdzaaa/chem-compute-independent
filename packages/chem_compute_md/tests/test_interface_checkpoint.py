"""Resume an archived stream without moving large moment/checkpoint objects through MCP."""

import hashlib
import json
from pathlib import Path

import pytest
from chem_compute_md.trajectory_state import MAX_RAW_BYTES, pack_state, unpack_state
from packages.chem_compute_md.tests.test_bulk_rdf import TOOL, _fixture


@pytest.fixture
def router(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    args = _fixture(tmp_path)
    args.update(project_root=str(tmp_path))

    def call(*, destination=None, error=None, **updates):
        if destination:
            updates.update(
                execute=True,
                profile_report=dict(label="water", destination=destination, save_resume_state=True),
            )
        reply = chem_compute_call_tool(
            dict(server="md-analysis", tool=TOOL, arguments=args | updates)
        )
        if error:
            assert reply["status"] != "ok" and error in str(reply), str(reply)[:700]
            return
        assert reply["status"] == "ok", str(reply)[:700]
        result = reply["result"]
        if destination or "resume_file" in updates:
            assert "resume_state" not in result and "resume_state_delta" not in result
            assert '"payload"' not in json.dumps(result)
        return result

    return call


def test_resume_report_checkpoint(tmp_path, router):
    one = ["first.trr"]
    prefix = router(paths=one, destination="prefix")
    source = prefix["profile_report"]["resume_file"]
    raw = Path(source["path"]).read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == source["sha256"]
        == prefix["profile_report"]["file_sha256"]["resume-state.json"]
    )
    unchanged = router(paths=one, resume_file=source)
    assert unchanged["checkpoint_status"] == "unchanged" and unchanged["new_frames"] == 0
    fresh = router(destination="fresh")
    for destination in (None, "joined"):
        result = router(resume_file=source, destination=destination)
        assert result["checkpoint_status"] == ("saved" if destination else "not_saved")
        assert (
            result["frames"] == 4
            and result["duplicates_removed"] == 1
            and result["new_frames"] == 1
        )
        assert result["rdf"] == fresh["rdf"]
        assert result["recovery"]["reused_selected_frames"] == 3
        assert result["recovery"]["processed_segments"] == [1]
        assert Path(source["path"]).read_bytes() == raw
    replay = router(resume_file=result["profile_report"]["resume_file"])
    assert replay["new_frames"] == 0 and replay["rdf"] == fresh["rdf"]
    router(paths=["other.trr"], resume_file=source, error="closed segments")
    router(discard_ps=0.25, resume_file=source, error="settings")
    router(resume_state={}, resume_file=source, error="competing")
    corrupt = tmp_path / "bad.json"

    def altered(data, reason):
        corrupt.write_bytes(data)
        bad = dict(path=corrupt.name, sha256=hashlib.sha256(data).hexdigest())
        router(resume_file=bad, destination="failed", error=reason)
        assert not (tmp_path / "failed").exists()

    router(resume_file=source | dict(sha256="0" * 64), error="SHA-256")
    packet = json.loads(raw)
    altered(json.dumps(packet | dict(bytes_uncompressed=MAX_RAW_BYTES + 1)).encode(), "oversized")
    altered(json.dumps(packet | dict(payload="broken")).encode(), "damaged")
    state = unpack_state(packet)
    state["selected"] += 1
    altered(json.dumps(pack_state(state)).encode(), "member digest")


def test_seed_checkpoint_increment(router):
    replicas = dict(seed=11, replicas=[dict(seed=19, paths=["other.trr"])])
    initial = router(**replicas, paths=["first.trr"], destination="two")
    source = initial["profile_report"]["resume_file"]
    appended = router(**replicas, resume_file=source, destination="updated")
    assert [run["new_frames"] for run in appended["replicas"]] == [1, 0]
    assert [run["recovery"]["reused_selected_frames"] for run in appended["replicas"]] == [3, 4]
    assert all("resume_state" not in run for run in appended["replicas"])
    replay = router(**replicas, resume_file=appended["profile_report"]["resume_file"])
    assert replay["checkpoint_status"] == "unchanged"
    assert all(run["new_frames"] == 0 for run in replay["replicas"])
    router(resume_file=source, error="single trajectory")
