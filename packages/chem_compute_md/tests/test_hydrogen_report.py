"""Use the stream's counted origins, not filled time grids, in hydrogen plots."""

import asyncio
import csv
import json

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments
from chem_compute_md.interface_report import compare_profiles
from packages.chem_compute_md.tests.test_aimd_mcp import _router
from packages.chem_compute_md.tests.test_bulk_hydrogen import OCCUPIED, TICKS, TOOL, _water


def test_hydrogen_archive_stdio(tmp_path):
    args = _water(tmp_path)
    args["hbonds"]["dynamics_max_lag_frames"] = 9

    async def invoke():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})

            async def call(triple=None, **updates):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(
                        server="md-analysis",
                        tool=TOOL,
                        arguments=dict(
                            project_root=str(tmp_path),
                            execute=True,
                            profile_hydrogen_triple=triple or [0, 1, 3],
                            **updates,
                        ),
                    ),
                )
                data = reply.structuredContent
                assert data["status"] == "ok", str(data)[:700]
                return data["result"]["profile_report"]

            sources = []
            for label, opts in [
                ("First", args),
                (
                    "Second",
                    args | dict(paths=[str(tmp_path / "other.trr")], sampling_tick_ps=0.125),
                ),
            ]:
                report = await call(**opts, profile_report=dict(destination=label, label=label))
                row = report["conditions"][0]
                archived = tmp_path / label / "profile-0.json"
                raw = json.loads(archived.read_text())
                assert (
                    "resume_state" not in raw and len(raw["replicas"][0]["hydrogen_residence"]) == 2
                )
                sources.append(
                    dict(label=label, path=f"{label}/profile-0.json", sha256=row["profile_sha256"])
                )
            for path in [*tmp_path.glob("*.trr"), tmp_path / "water.gro"]:
                path.unlink()
            report = await call(
                saved_profiles=sources,
                residence_horizon_ps=0.625,
                profile_report=dict(destination="comparison"),
            )
            assert report["detail"] == "hydrogen"
            dest = tmp_path / "comparison"
            with (dest / "hydrogen.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert [float(r["time_occupancy"]) for r in rows] == pytest.approx([5 / 9, 4 / 9])
            assert rows[0]["left_censored"] == rows[0]["right_censored"] == "1"
            assert float(rows[0]["mean_complete_residence_ps"]) == 0.75
            # First: one observed exit at .75 and an entry at the last frame;
            # second: complete durations .25 and .75. No partial initial spell.
            assert [float(r["restricted_mean_ps"]) for r in rows] == [0.625, 0.4375]
            assert [float(r["survival_at_horizon"]) for r in rows] == [1, 0.5]
            assert [int(r["known_entry_right_censored"]) for r in rows] == [1, 0]
            assert "entry_follow_up" not in json.dumps(report)
            refreshed = json.loads((dest / "profile-0.json").read_text())
            assert (
                refreshed["replicas"][0]["hydrogen_residence"][0]["residence_at_horizon"][
                    "horizon_ps"
                ]
                == 0.625
            )
            for row in report["conditions"]:
                assert (
                    row["runs"][0]["hydrogen_residence"]["residence_at_horizon"]["horizon_ps"]
                    == 0.625
                )
            with (dest / "hydrogen-lags.csv").open() as stream:
                table = list(csv.DictReader(stream))
            assert len(table) == 20
            for key in ("continuous_survival", "intermittent_correlation"):
                plot = json.loads((dest / f"{key}.plot.json").read_text())
                assert (dest / f"{key}.png").read_bytes().startswith(b"\x89PNG")
                for i, (occupied, tick) in enumerate([(OCCUPIED, 0.25), (~OCCUPIED, 0.125)]):
                    expected = []
                    for k in range(10):
                        lag = k * tick
                        values = [
                            occupied[a : b + 1].all()
                            if key == "continuous_survival"
                            else occupied[b]
                            for a in range(8)
                            for b in range(a, 8)
                            if occupied[a] and (TICKS[b] - TICKS[a]) * 0.25 == lag
                        ]
                        row = table[10 * i + k]
                        assert float(row["lag_ps"]) == lag and int(row["occupied_origins"]) == len(
                            values
                        )
                        if values:
                            expected.append((lag, np.mean(values)))
                            assert float(row[key]) == expected[-1][1]
                        else:
                            assert row[key] == ""
                    dataset = plot["datasets"][i]
                    assert dataset["style"]["width_pt"] == 0
                    assert [(pt["x"], pt["y"]) for pt in dataset["points"]] == expected
            other = await call(
                [0, 2, 3], saved_profiles=sources, profile_report=dict(destination="absent")
            )
            assert (
                other["conditions"][0]["hydrogen_dynamics"]["triples"][0]["continuous_survival"][0][
                    "mean"
                ]
                is None
            )
            assert not list((tmp_path / "absent").glob("*.png"))

    asyncio.run(invoke())


def test_archived_hydrogen_seeds(tmp_path):
    args = _water(tmp_path)
    result = analyze_segments(
        **args, seed=1, replicas=[dict(seed=3, paths=[str(tmp_path / "other.trr")])]
    )

    def review(**kwargs):
        return compare_profiles([result], [dict(label="Water")], None, **kwargs)["conditions"][0]

    with pytest.raises(ValueError, match="profile_hydrogen_triple"):
        review()
    with pytest.raises(ValueError, match="D-H-A"):
        review(profile_hydrogen_triple=[3, 1, 0])
    unsupported = review(profile_hydrogen_triple=[0, 1, 3], residence_horizon_ps=1.25)
    assert all(
        row["hydrogen_residence"]["residence_at_horizon"]["status"] == "insufficient_follow_up"
        for row in unsupported["runs"]
    )
    with pytest.raises(ValueError, match="hydrogen triple"):
        review(profile_hydrogen_pair=[0, 1], residence_horizon_ps=0.25)
    paired = review(profile_hydrogen_pair=[0, 1])
    for i, run in enumerate(paired["runs"]):
        original = result["replicas"][i]["hydrogen_residence"][0]["lag_correlations"]
        assert run["same_acceptor"]["occupied_origins"] == original["occupied_origins"]
    with pytest.raises(ValueError, match="without profile_hydrogen_triple"):
        review(profile_hydrogen_pair=[0, 1], profile_hydrogen_triple=[0, 1, 3])
    summary = review(profile_hydrogen_triple=[0, 1, 3])
    assert summary["hydrogen_dynamics"]["triples"][0] == result["hydrogen_dynamics"]["triples"][0]
    result["replicas"][1]["hydrogen_residence"][1]["lag_correlations"]["continuous_survival"][0] = 0
    with pytest.raises(ValueError, match="without occupied"):
        review(profile_hydrogen_triple=[0, 2, 3])


def test_old_or_inconsistent_entry_histogram(tmp_path):
    source = analyze_segments(**_water(tmp_path))
    source["hydrogen_entry_follow_up"]["0,1,3"]["counts"] = [2]

    def recut():
        return compare_profiles(
            [source],
            [dict(label="Water")],
            None,
            profile_hydrogen_triple=[0, 1, 3],
            residence_horizon_ps=0.75,
        )

    with pytest.raises(ValueError, match="inconsistent hydrogen entry"):
        recut()
    del source["hydrogen_entry_follow_up"]
    with pytest.raises(ValueError, match="lacks entry"):
        recut()


def test_single_bond_without_lag_request(tmp_path):
    args = _water(tmp_path)
    args["hbonds"]["triples"] = [[0, 1, 3]]
    del args["hbonds"]["dynamics_max_lag_frames"]
    source = analyze_segments(**args)
    dst = tmp_path / "dwell"
    result = compare_profiles([source], [dict(label="Water")], dst)
    assert result["conditions"][0]["triple"] == [0, 1, 3]
    assert (dst / "hydrogen.csv").is_file()
    assert not list(dst.glob("*.png")) and not (dst / "hydrogen-lags.csv").exists()
    with pytest.raises(ValueError, match="archived lag"):
        compare_profiles([source], [dict(label="Water")], None, profile_hydrogen_pair=[0, 1])
    source["hydrogen_residence"][0]["site_time_ps"] = 0
    with pytest.raises(ValueError, match="occupancy"):
        compare_profiles([source], [dict(label="Water")], None)


def test_original_acceptor_from_saved_triples(tmp_path, monkeypatch):
    from pathlib import Path

    md = pytest.importorskip("mdtraj")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def call(**args):
        reply = chem_compute_call_tool(
            dict(
                server="md-analysis", tool=TOOL, arguments=dict(project_root=str(tmp_path), **args)
            )
        )
        assert reply["status"] == "ok", str(reply)[:700]
        return reply["result"]["profile_report"]

    # D-H always has an acceptor, but its identity alternates on an irregular clock.
    args = _water(tmp_path)
    gro = tmp_path / "water.gro"
    lines = gro.read_text().splitlines()
    lines[1] = "9"
    lines[-1:-1] = [f"    3{line[5:15]}{i:5d}" + line[20:] for i, line in enumerate(lines[5:8], 7)]
    gro.write_text("\n".join(lines) + "\n")
    xyz = np.tile(md.load(str(gro)).xyz, (len(TICKS), 1, 1))
    xyz[~OCCUPIED, 3:6, 0] += 0.5
    xyz[OCCUPIED, 6:, 0] += 0.9
    path = tmp_path / "switch.trr"
    with md.open(str(path), "w") as writer:
        writer.write(
            xyz,
            time=TICKS * 0.25,
            step=TICKS.astype("i"),
            box=np.tile(np.eye(3) * 2, (len(xyz), 1, 1)),
        )
    args["paths"] = [str(path)]
    args["hbonds"].update(triples=[[0, 1, 6], [0, 2, 3], [0, 1, 3]], dynamics_max_lag_frames=10)
    first = call(
        **args,
        profile_hydrogen_triple=[0, 1, 3],
        execute=True,
        profile_report=dict(destination="switch", label="one"),
    )
    path.unlink()
    gro.unlink()
    saved = dict(
        label="one", path="switch/profile-0.json", sha256=first["conditions"][0]["profile_sha256"]
    )
    merged = call(
        saved_profiles=[saved],
        profile_hydrogen_pair=[0, 1],
        execute=True,
        profile_report=dict(destination="pairs"),
    )
    run = merged["conditions"][0]["runs"][0]
    assert run["measured_acceptors"] == [3, 6]
    lag = run["same_acceptor"]
    folder = tmp_path / "pairs"
    with (folder / "hydrogen.csv").open() as stream:
        assert sorted(int(row["acceptor"]) for row in csv.DictReader(stream)) == [3, 6]
    with (folder / "hydrogen-same-acceptor-lags.csv").open() as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == 11
    for key, count in [
        ("continuous_survival", "continuous_count"),
        ("intermittent_correlation", "intermittent_count"),
    ]:
        expected = []
        for k, row in enumerate(table):
            ends = [(i, j) for i, t in enumerate(TICKS) for j, u in enumerate(TICKS) if u - t == k]
            matched = sum(
                int(
                    OCCUPIED[i] == OCCUPIED[j]
                    if count == "intermittent_count"
                    else np.all(OCCUPIED[i : j + 1] == OCCUPIED[i])
                )
                for i, j in ends
            )
            assert int(row["occupied_origins"]) == lag["occupied_origins"][k] == len(ends)
            assert int(row[count]) == lag["numerator"][key][k] == matched
            if ends:
                expected.append((k * 0.25, matched / len(ends)))
                assert float(row[key]) == lag[key][k] == expected[-1][1]
            else:
                assert row[key] == "" and lag[key][k] is None
        plot = json.loads((folder / f"same_acceptor_{key}.plot.json").read_text())
        assert "pooled D-H-A origins" in plot["y_axis"]["label"]
        assert [(pt["x"], pt["y"]) for pt in plot["datasets"][0]["points"]] == expected
    assert lag["continuous_survival"][1] < 1
