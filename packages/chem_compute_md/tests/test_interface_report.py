"""Read back project-local interface exports after removing the raw trajectories."""

import asyncio
import csv
import hashlib
import json

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router

TOOL = "md_analysis_interface"


def _example(root, case):
    return skill_example("chem-md-real-compute-runbook", TOOL, case=case) | dict(
        project_root=str(root)
    )


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _trajectory(path, z):
    frames = [
        Atoms(
            "PtCN", positions=[[1, 1, 10], [2, 2, 10 + h], [5, 5, 15]], cell=[10, 10, 20], pbc=True
        )
        for h in z
    ]
    write(path, frames)
    return frames


async def _session(client):
    await client.call_tool("chem_compute_list_servers", {"compact": True})
    target = dict(server="md-analysis", tool=TOOL)
    schema = await client.call_tool("chem_compute_list_tools", dict(target, detail="full"))
    assert "saved_profiles" in schema.structuredContent["tools"][0]["inputSchema"]["properties"]

    async def call(args, error=None):
        response = await client.call_tool("chem_compute_call_tool", dict(target, arguments=args))
        payload = response.structuredContent
        if error:
            assert payload["status"] == "error" and error in str(payload["error"]), payload
            return None
        assert payload["status"] == "ok", str(payload)
        return payload["result"]

    return call


def test_interface_profile_stdio(tmp_path):
    sample = tmp_path / "sample.extxyz"
    other = tmp_path / "other.extxyz"
    frames = _trajectory(sample, [-2, 2] * 4)
    _trajectory(other, [-2] * 6 + [2] * 2)

    async def invoke():
        async with _router(tmp_path) as client:
            call = await _session(client)
            args = _example(tmp_path, "profile_report")
            original = await call(args)
            report = original["profile_report"]
            first = report["conditions"][0]
            assert first["C"]["integrated_atoms_nm2"] == pytest.approx(1)
            assert first["C"]["number_nm3"] == pytest.approx([0.625, 0.625])
            assert [r["step"] for r in first["snapshot_index"]] == [12, 22]
            assert [r["source_frame"] for r in first["snapshot_index"]] == [1, 6]
            exported = read(tmp_path / "single" / first["snapshot_index"][0]["file"], index=":")
            for frame, i in zip(exported, (1, 6), strict=True):
                assert frame.get_chemical_symbols() == ["Pt", "C", "N"]
                assert frame.info["md_time_ps"] == pytest.approx(i * 0.002)
                assert frame.info["seed"] == 11
                np.testing.assert_allclose(frame.positions, frames[i].positions)
                np.testing.assert_allclose(frame.cell, frames[i].cell)
            await call(args, "destination_already_exists")
            second = await call(
                {
                    k: v
                    for k, v in dict(args, paths=[str(other)]).items()
                    if k not in ("execute", "profile_report", "project_root")
                }
            )
            archived = tmp_path / "second.json"
            archived.write_text(json.dumps({"result": second}))
            sample.unlink()
            other.unlink()
            request = _example(tmp_path, "compare_profiles")
            await call(request, "SHA-256")
            for item in request["saved_profiles"]:
                item["sha256"] = _digest(tmp_path / item["path"])
            review = (await call(request))["profile_report"]
            for path, sha in review["file_sha256"].items():
                assert _digest(tmp_path / "review" / path) == sha
            assert review["conditions"][1]["C"]["delta_mol_L"] == pytest.approx(
                np.array([0.25, -0.25]) / 0.8 / 0.602214076
            )
            for marker in ("C", "N"):
                plot = json.loads((tmp_path / "review" / f"{marker}.plot.json").read_text())
                assert [p["x"] for p in plot["datasets"][0]["points"]] == pytest.approx([-0.4, 0.4])
                assert (tmp_path / "review" / f"{marker}.png").read_bytes().startswith(b"\x89PNG")
            with (tmp_path / "review/density.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 8 and float(rows[0]["number_nm3"]) == pytest.approx(0.625)
            readonly = {k: v for k, v in request.items() if k not in ("execute", "profile_report")}
            await call(readonly | dict(profile_weighting="elapsed"), "time_mean_mol_L")
            await call(readonly | dict(profile_edges_nm=[-0.8, 0.1, 0.8]), "whole bins")
            await call(readonly | dict(paths=["dummy"]), "cannot be combined")
            merged = (await call(readonly | dict(profile_edges_nm=[-0.8, 0.8])))["profile_report"]
            assert merged["conditions"][1]["C"]["sem_mol_L"] == pytest.approx([0])
            await call(
                readonly
                | dict(
                    execute=True, profile_report=dict(destination="missing", export_snapshots=True)
                ),
                "extract",
            )
            assert not (tmp_path / "missing").exists()

    asyncio.run(invoke())


def test_correlated_and_replica_uncertainty(tmp_path):
    pytest.importorskip("statsmodels")
    pytest.importorskip("pymbar")
    sample = tmp_path / "sample.extxyz"
    other = tmp_path / "other.extxyz"
    z = np.repeat([-2, 2, -2, 2, -2, 2, -2, 2, -2], [10, 7, 4, 2, 10, 7, 10, 8, 6])
    _trajectory(sample, z)
    _trajectory(other, [2] * 64)
    y = (z < 0).astype(float) / 0.8 / 0.602214076
    centered = y - y.mean()
    g = 1.0
    for lag in range(1, len(y)):
        cov = centered[lag:] @ centered[:-lag]
        if lag > 3 and cov <= 0:
            break
        g += 2 * cov / (centered @ centered)
    ess = len(y) / max(1, g)
    correlated = y.std(ddof=1) / np.sqrt(ess)
    block = y.reshape(-1, 8).mean(axis=1).std(ddof=1) / np.sqrt(8)

    async def invoke():
        async with _router(tmp_path) as client:
            call = await _session(client)
            args = _example(tmp_path, "profile_report") | dict(
                extract=[0],
                block_frames=8,
                sampling_diagnostics=True,
                profile_report=dict(destination="single", label="Single"),
            )
            measured = await call(args)
            data = measured["profile_report"]["conditions"][0]["C"]
            assert data["sem_kind"] == "block" and data["sem_mol_L"][0] == pytest.approx(block)
            source = {
                k: v
                for k, v in args.items()
                if k not in ("execute", "profile_report", "project_root")
            }
            repeated = await call(
                source | dict(paths=[str(sample)], replicas=[dict(seed=19, paths=[str(other)])])
            )
            archived = tmp_path / "second.json"
            archived.write_text(json.dumps(repeated))
            sample.unlink()
            other.unlink()
            request = _example(tmp_path, "compare_profiles") | dict(
                single_run_sem="autocorrelation"
            )
            for item in request["saved_profiles"]:
                item["sha256"] = _digest(tmp_path / item["path"])
            single, multi = (await call(request))["profile_report"]["conditions"]
            assert single["shared_geometry"] == ["Second"]
            assert single["C"]["effective_sample_count"][0] == pytest.approx(ess)
            assert single["C"]["sem_mol_L"][0] == pytest.approx(correlated)
            assert single["N"]["sem_mol_L"][0] is None
            assert multi["C"]["sem_kind"] == "replica"
            assert multi["C"]["sem_mol_L"][0] == pytest.approx(y.mean() / 2)
            plot = json.loads((tmp_path / "review/C.plot.json").read_text())
            assert [s["points"][0]["error"] for s in plot["datasets"]] == pytest.approx(
                [correlated, y.mean() / 2]
            )
            readonly = {k: v for k, v in request.items() if k not in ("execute", "profile_report")}
            await call(readonly | dict(profile_edges_nm=[-0.8, 0.8]), "native frame")
            merged = await call(
                readonly | dict(profile_edges_nm=[-0.8, 0.8], single_run_sem="block")
            )
            for condition in merged["profile_report"]["conditions"]:
                assert condition["C"]["sem_mol_L"] == pytest.approx([0])
            repeated["replicas"][1] = dict(repeated["replicas"][0], seed=19)
            archived.write_text(json.dumps(repeated))
            readonly["saved_profiles"][1]["sha256"] = _digest(archived)
            await call(readonly, "repeated sampled geometry")

    asyncio.run(invoke())


def test_native_grid_elapsed_report():
    from chem_compute_md.interface import analyze_frames
    from chem_compute_md.interface_report import compare_profiles

    def profile(edges):
        return analyze_frames(
            times_ps=[0, 1, 3, 4],
            boxes_nm=[[1, 1, 2]] * 4,
            xyz_nm=[[[0, 0, 1], [0.1, 0.1, z], [0.5, 0.5, 0.5]] for z in (0.8, 1.2, 0.8, 0.8)],
            surface=[0],
            carbon=[1],
            nitrogen=[2],
            edges_nm=edges,
            block_frames=2,
            stride=1,
            sampling_tick_ps=1,
            max_interval_ps=2,
        )

    first, second = profile([-0.8, 0, 0.8]), profile([-0.8, -0.4, 0, 0.8])
    sources = [dict(label="a"), dict(label="b")]
    result = compare_profiles([first, second], sources, None, profile_weighting="elapsed")
    assert result["conditions"][0]["C"]["number_nm3"] == pytest.approx([0.625, 0.625])
    assert result["conditions"][1]["C"]["delta_mol_L"] is None
    assert result["conditions"][1]["C"]["delta_integrated_atoms_nm2"] == pytest.approx(0)
    result = compare_profiles(
        [first, second], sources, None, profile_weighting="elapsed", profile_edges_nm=[-0.8, 0, 0.8]
    )
    assert result["conditions"][1]["C"]["sem_mol_L"] == [None, None]
    assert result["conditions"][1]["C"]["delta_mol_L"] == pytest.approx([0, 0])


def test_streamed_summary_does_not_invent_layer_covariance():
    from chem_compute_md.interface_report import compare_profiles

    measured = dict(
        mol_L=[2.0, 1.0], number_nm3=[1.204428152, 0.602214076], block_sem_mol_L=[0.4, 0.7]
    )
    raw = dict(
        edges_nm=[-0.6, -0.2, 0.6], frames=17, blocks=4, pending_frames=1, C=measured, N=measured
    )
    result = compare_profiles([raw], [dict(label="streamed")], None, profile_edges_nm=[-0.6, 0.6])
    summary = result["conditions"][0]
    assert summary["runs"][0]["pending_frames"] == 1
    assert summary["C"]["mol_L"] == pytest.approx([4 / 3])
    assert summary["C"]["sem_mol_L"] == [None]
    measured["number_nm3"] = measured["mol_L"]
    with pytest.raises(ValueError, match="inconsistent"):
        compare_profiles([raw], [dict(label="streamed")], None)


def test_charge_uses_instantaneous_area_and_separates_reference_edges(tmp_path):
    from chem_compute_md.interface import analyze_frames
    from chem_compute_md.interface_report import compare_profiles

    times = [0, 1, 3, 4]
    area = np.array([1.0, 2.0, 1.5, 1.0])
    charge = np.array([0.5, 0.8, 0.4, 0.1])

    def profile(start):
        return analyze_frames(
            times_ps=times,
            boxes_nm=[[a, 1, 2] for a in area],
            xyz_nm=[[[0, 0, 1], [0.1, 0.1, 1.2], [0.5, 0.5, 0.5]]] * 4,
            surface=[0],
            carbon=[1],
            nitrogen=[2],
            edges_nm=[start, 0.1, 0.4],
            block_frames=2,
            stride=1,
            sampling_tick_ps=1,
            max_interval_ps=2,
            charge_profile=dict(
                charges_e=[0, 0, 0],
                source_ref="varying",
                electrode_atoms=[0],
                time_dependent=dict(
                    time_ps=times,
                    atom_indices=[0, 1],
                    charges_e=np.column_stack((-charge, charge)).tolist(),
                ),
            ),
        )

    first, second = profile(-0.1), profile(-0.2)
    dst = tmp_path / "comparison"
    sources = [dict(label="a"), dict(label="b")]
    result = compare_profiles([first, second], sources, dst, profile_weighting="elapsed")
    expected = -np.average((charge / area)[:-1], weights=np.diff(times))
    for i, row in enumerate(result["conditions"], 1):
        saved = row["runs"][0]["charge_profile"]
        assert saved["time_dependent_charge"]["frame_count"] == 4
        assert saved["cumulative_e_nm2"] == pytest.approx([0, expected, 0])
        figure = json.loads((dst / f"charge-cumulative-{i}.plot.json").read_text())
        assert len(figure["datasets"]) == 1
        assert figure["datasets"][0]["points"][0]["x"] == [-0.1, -0.2][i - 1]
    first["pending_frames"] = 1
    data = compare_profiles([first], sources[:1], None)["conditions"][0]["runs"][0][
        "charge_profile"
    ]
    assert data["density_block_sem_e_nm3"] is None
    first["charge_profile"]["cumulative_e_nm2"][1] += 0.1
    with pytest.raises(ValueError, match="inconsistent signed"):
        compare_profiles([first], sources[:1], None)


def test_saved_snapshot_inputs_released_between_conditions(tmp_path, monkeypatch):
    import weakref
    from pathlib import Path

    from chem_compute_md import interface_report

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    from mcp_router_call import chem_compute_call_tool

    def call(**options):
        return chem_compute_call_tool(dict(server="md-analysis", tool=TOOL, arguments=options))

    options = {
        k: v
        for k, v in _example(tmp_path, "profile_report").items()
        if k not in ("execute", "profile_report", "project_root", "paths")
    }
    sources = []
    for i in range(4):
        trajectory = tmp_path / "sample.extxyz"
        _trajectory(trajectory, [-2] * (i + 1) + [2] * (7 - i))
        result = call(paths=[str(trajectory)], **options)
        assert result["status"] == "ok", str(result)[:300]
        archive = tmp_path / f"input-{i}.json"
        archive.write_text(json.dumps(result))
        trajectory.unlink()
        sources.append(dict(label=f"case-{i}", path=archive.name, sha256=_digest(archive)))

    class Extracts(list):
        pass

    reads = []
    pending = []
    read_one = interface_report.read_saved_result

    def observed(spec, resolve):
        assert not any(ref() is not None for ref in pending)
        reads.append(spec["path"])
        data = read_one(spec, resolve)
        data["snapshots"] = Extracts(data["snapshots"])
        pending.append(weakref.ref(data["snapshots"]))
        return data

    monkeypatch.setattr(interface_report, "read_saved_result", observed)
    compare = dict(project_root=str(tmp_path), saved_profiles=sources, execute=True)
    published = call(**compare, profile_report=dict(destination="review", export_snapshots=True))
    assert published["status"] == "ok", str(published)[:500]
    assert reads == [item["path"] for item in sources]
    rows = published["result"]["profile_report"]["conditions"]
    for i, row in enumerate(rows):
        assert row["C"]["number_nm3"][0] == pytest.approx((i + 1) / 8 / 0.8)
        frames = read(tmp_path / "review" / row["snapshot_index"][0]["file"], index=":")
        assert len(frames) == 2
        assert frames[0].positions[1, 2] == pytest.approx(12 if i == 0 else 8)

    # A later call must recheck even the last file and publish nothing on mismatch.
    archive.write_text("{}")
    failed = call(**compare, profile_report=dict(destination="invalid", export_snapshots=True))
    assert failed["status"] == "error" and "SHA-256" in str(failed)
    assert reads == [item["path"] for item in sources] * 2
    assert not (tmp_path / "invalid").exists()
