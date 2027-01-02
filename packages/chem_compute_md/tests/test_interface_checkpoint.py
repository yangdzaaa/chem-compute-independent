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


def test_rdf_progress_offline_from_two_reports(tmp_path, router):
    import csv

    import numpy as np
    from chem_compute_md.rdf_progress import _series
    from mcp_router_call import chem_compute_call_tool
    from packages.chem_compute_md.tests.test_bulk_rdf import XYZ, _reference

    reports = []
    for label, paths in [("staged", ["first.trr", "second.trr"]), ("other", ["other.trr"])]:
        fresh = router(paths=paths, destination=label)
        report = fresh["profile_report"]
        reports.append(
            dict(label=label, path=f"{label}/manifest.json", sha256=report["manifest_sha256"])
        )
    for path in [*tmp_path.glob("*.trr"), tmp_path / "sites.gro"]:
        path.unlink()

    def review(*, error=None, **overrides):
        response = chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool=TOOL,
                arguments=dict(
                    project_root=str(tmp_path),
                    saved_profiles=reports,
                    profile_rdf_progress_nm=[0.25, 0.5],
                )
                | overrides,
            )
        )
        if error:
            assert response["status"] != "ok" and error in str(response), str(response)[:800]
            return
        assert response["status"] == "ok", str(response)[:800]
        return response["result"]["profile_report"]

    review(error="measured RDF edges", profile_rdf_progress_nm=[0.25, 0.45])
    for weighting, weights in (("frame", [1, 1, 1, 1]), ("elapsed", [0.25, 0.75, 0.5, 0])):
        result = review(profile_weighting=weighting)
        for i, row in enumerate(result["conditions"]):
            points = row["rdf_progress"]["runs"][0]["points"]
            xyz = XYZ if i == 0 else XYZ[::-1]
            assert [point["end_ps"] for point in points] == ([1.0, 1.5] if i == 0 else [1.5])

            def check(observation, measure, xyz=xyz):
                _, g, coordination = _reference(xyz, [0], [1, 2, 3], measure)
                assert observation["weight"] == pytest.approx(sum(measure))
                assert observation["g_r"] == pytest.approx(g[1])
                assert observation["coordination"] == pytest.approx(coordination[1])

            check(points[-1]["cumulative"], weights)
            if not i:
                assert points[-1]["overlap_removed"] == 1
                check(
                    points[0]["cumulative"],
                    [1, 1, 1, 0] if weighting == "frame" else [0.25, 0.75, 0, 0],
                )
                check(
                    points[1]["increment"], [0, 0, 0, 1] if weighting == "frame" else [0, 0, 0.5, 0]
                )

    overlay = review(
        profile_weighting="elapsed",
        execute=True,
        profile_report=dict(destination="overlay"),
        response_detail="compact",
    )
    assert overlay["conditions"][0]["rdf_progress"]["runs"][0]["segments_in_report"] == 2
    with (tmp_path / "overlay" / "rdf-progress.csv").open() as stream:
        data = list(csv.DictReader(stream))
    assert len(data) == 3
    for key in ("coordination", "g_r"):
        plot = json.loads((tmp_path / "overlay" / f"progress-{key}.plot.json").read_text())
        assert plot["kind"] == "scatter"
        points = plot["datasets"][0]["points"]
        np.testing.assert_allclose([p["x"] for p in points], [1.0, 1.5])
        np.testing.assert_allclose(
            [p["y"] for p in points], [float(r[f"cumulative_{key}"]) for r in data[:2]]
        )
    # Sparse checkpoints must not turn a two-segment total into the second increment.
    staged = tmp_path / "staged"
    state = unpack_state(json.loads((staged / "resume-state.json").read_bytes()))
    run = json.loads((staged / "profile-0.json").read_bytes())["replicas"][0]
    state["checkpoints"].clear()
    sparse = _series(run, state, [0.25, 0.5], "frame")["points"]
    assert sparse[0]["status"] == "checkpoint_unavailable"
    assert "increment" not in sparse[-1] and sparse[-1]["cumulative"]["weight"] == 4
    (tmp_path / "staged" / "resume-state.json").write_bytes(b"damaged")
    review(error="SHA-256")


def test_rdf_progress_common_geometry_prefix_not_source_proof(tmp_path, router):
    import csv

    import numpy as np
    from mcp_router_call import chem_compute_call_tool
    from packages.chem_compute_md.tests.test_bulk_rdf import CELLS, XYZ, T

    md = pytest.importorskip("mdtraj")
    reports = []
    for label in ("returns", "retained", "different_cell", "different_order"):
        cells, xyz = CELLS.copy(), XYZ.copy()
        if label == "retained":
            xyz[-1, 1, 0] += .2
        elif label == "different_cell":
            cells[1, 0, 0] += .25
        elif label == "different_order":
            xyz[[1, 2]] = xyz[[2, 1]]
        paths = []
        for i, sl in enumerate((slice(0, 1), slice(1, 3), slice(3, 4))):
            path = f"{label}-{i}.trr"
            with md.open(str(tmp_path / path), "w") as writer:
                writer.write(xyz[sl], time=T[sl], step=(4*T[sl]).astype(np.int32), box=cells[sl])
            paths.append(path)
        report = router(paths=paths, destination=label)["profile_report"]
        reports.append(
            dict(label=label, path=f"{label}/manifest.json", sha256=report["manifest_sha256"])
        )

    for path in tmp_path.glob("*.trr"):
        path.unlink()
    response = chem_compute_call_tool(dict(
        server="md-analysis", tool=TOOL, arguments=dict(
            project_root=str(tmp_path), saved_profiles=reports, profile_rdf_progress_nm=[0.25, 0.5],
            execute=True, profile_report=dict(destination="branches"), response_detail="compact",
        ),
    ))
    assert response["status"] == "ok", str(response)[:700]
    conditions = response["result"]["profile_report"]["conditions"]
    matches = {}
    seeds = {}
    for row in conditions:
        assert not row["shared_geometry"] and not row["shared_source_with"]
        run, = row["rdf_progress"]["runs"]
        seeds[row["label"]] = run["seed"]
        matches[row["label"]] = run.get("shared_geometry_prefixes", [])
    for current, other in (("returns", "retained"), ("retained", "returns")):
        assert matches[current] == [dict(label=other, seed=seeds[other], frames=3)]
    assert not matches["different_cell"] and not matches["different_order"]
    with (tmp_path / "branches" / "rdf-progress.csv").open() as stream:
        for point in csv.DictReader(stream):
            assert json.loads(point["shared_geometry_prefixes"]) == matches[point["condition"]]
