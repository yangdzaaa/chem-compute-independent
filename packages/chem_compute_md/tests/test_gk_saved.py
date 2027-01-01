"""Replay measured single-run GK integrals without needing the original trajectory."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.gk_saved import review_archives
from chem_compute_md.lammps_current import current_inputs
from chem_compute_md.transport_properties import green_kubo
from packages.chem_compute_md.tests.test_lammps_current import _fixture
from packages.chem_compute_md.tests.test_shear_xvg import TOOL, _write
from scipy.constants import Boltzmann, elementary_charge


def _archive(tmp_path, label, seed, *, temperature=300, spacing=0.25, scale=1.0):
    values = np.random.default_rng(seed).normal(size=(64, 3)) * scale
    times = np.arange(64) * spacing
    params = dict(
        property="viscosity",
        temperature_k=temperature,
        volume_nm3=8,
        time_ps=times,
        observable=values,
        observable_unit="bar",
        max_lag=8,
        blocks=2,
        plateau_window_ps=[spacing, 3 * spacing],
        curve_page={"limit": 1025},
    )
    result = green_kubo(params)
    result["shear_source"] = dict(
        source_sha256=hashlib.sha256(label.encode()).hexdigest(),
        shear_history_sha256=hashlib.sha256(values).hexdigest(),
        selected_rows=len(values),
        observed_window_ps=[0, times[-1]],
    )
    return _save(tmp_path, label, result)


def _save(tmp_path, label, result):
    data = json.dumps(dict(readiness={}, result=result)).encode()
    path = tmp_path / f"{label}.json"
    path.write_bytes(data)
    return dict(
        path=path.name,
        sha256=hashlib.sha256(data).hexdigest(),
        replica_id=label,
        trajectory_ref=f"source-{label}",
    )


def test_saved_statistics_do_not_become_replicates(tmp_path):
    first = _archive(tmp_path, "A", 4)

    def review(second, **options):
        return review_archives(
            tmp_path.joinpath,
            dict(runs=[first, second], independent_replicas=True),
            dict(property="viscosity", **options),
        )

    for second, reason in (
        (_archive(tmp_path, "B", 4), "reused_signal"),
        (_archive(tmp_path, "C", 5, temperature=310), "different_recorded_conditions"),
        (_archive(tmp_path, "D", 6, spacing=0.5), "different_lag_support_or_components"),
        (_archive(tmp_path, "E", 7) | dict(trajectory_ref="SOURCE-A"), "reused_trajectory_ref"),
    ):
        compared = review(second)
        assert compared["replica_summary_status"] == reason
        assert "replica_summary" not in compared
        assert len(compared["replicas"]) == 2
    second = _archive(tmp_path, "F", 8)
    with pytest.raises(ValueError, match="SHA-256"):
        review(second | dict(sha256=first["sha256"]))
    with pytest.raises(ValueError, match="at least three"):
        review(second, plateau_window_ps=[0, 0.25])
    with pytest.raises(ValueError, match="outside"):
        review(second, plateau_window_ps=[1, 3])
    changed = json.loads((tmp_path / "F.json").read_text())["result"]
    changed["replica_id"] = "a"
    aliased = review(_save(tmp_path, "F", changed))
    assert aliased["replica_summary_status"] == "reused_replica_id"
    assert "replica_summary" not in aliased
    changed["correlation"][2][0] += 0.1
    with pytest.raises(ValueError, match="disagree"):
        review(_save(tmp_path, "F", changed))


def test_current_source_history_is_bound_before_discard(tmp_path):
    source = _fixture(tmp_path)
    runs = []
    for label, start in (("first", 0.0), ("cut", 0.08)):
        series, info = current_inputs(tmp_path.joinpath, source | dict(production_start_ps=start))
        result = green_kubo(dict(**series, temperature_k=300, property="conductivity", max_lag=8))
        # Reordered text or file names do not provide new current observations.
        for i, segment in enumerate(info["segments"]):
            segment["source_sha256"] = hashlib.sha256(f"{label}-{i}".encode()).hexdigest()
        result["current_source"] = info
        runs.append(_save(tmp_path, label, result))
    review = review_archives(
        tmp_path.joinpath,
        dict(runs=runs, independent_replicas=True),
        dict(property="conductivity", plateau_window_ps=[0.02, 0.07]),
    )
    assert review["replica_summary_status"] == "reused_signal"
    for row in review["replicas"]:
        assert row["result"]["plateau"]["lag_point_count"] == 6
        assert "current_decomposition" not in row["result"]
        assert row["recorded_statistics"]["current_decomposition"]["statistic"] == "endpoint"


def test_reopen_gk_router(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def call(**options):
        response = chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool=TOOL,
                arguments=dict(
                    method="green_kubo", property="viscosity", project_root=str(tmp_path), **options
                ),
            )
        )
        assert response["status"] == "ok", str(response)[:760]
        return response["result"]

    runs = []
    expected = []
    for i in range(2):
        name = f"pressure-{i}"
        path = tmp_path / (name + ".xvg")
        values = np.random.default_rng(i).normal(size=(64, 3))
        _write(path, np.arange(64) * 0.25, values, [0, 1, 2], "ps")
        measured = call(
            temperature_k=300,
            volume_nm3=8,
            shear_xvg=dict(path=path.name),
            blocks=2,
            max_lag=8,
            plateau_window_ps=[0.25, 0.75],
            curve_page=dict(limit=0),
            execute=True,
            gk_report=dict(destination=name),
        )
        assert measured["lag_ps"] == []
        runs.append(
            dict(
                path=f"{name}/analysis.json",
                sha256=measured["report"]["file_sha256"]["analysis.json"],
                replica_id=name,
                trajectory_ref=f"parent-{i}",
            )
        )
        path.unlink()
        values -= values.mean(axis=0)
        acf = np.array([(values[k:] * values[: 64 - k]).mean(axis=0) for k in range(9)])
        integrated = np.cumsum((acf[1:] + acf[:-1]) * 0.125, axis=0)
        expected.append(integrated[2:6].mean(axis=0) * 8e-26 / (300 * Boltzmann))
    original = call(gk_saved=dict(runs=runs))
    assert original["replica_summary_status"] == "independence_not_declared"
    assert "replica_summary" not in original
    result = call(
        gk_saved=dict(runs=runs, independent_replicas=True),
        plateau_window_ps=[0.75, 1.5],
        execute=True,
        gk_report=dict(destination="review"),
        curve_page=dict(limit=1),
    )
    assert result["samples_appended"] == 0
    summary = result["replica_summary"]
    assert summary["running"]["lag_ps"] == [0]
    np.testing.assert_allclose(summary["mean"], np.mean(expected, axis=0))
    np.testing.assert_allclose(summary["sem"], np.abs(expected[1] - expected[0]) / 2)
    again = call(
        gk_saved=result["report"]["gk_saved"] | dict(independent_replicas=True),
        plateau_window_ps=[0.75, 1.5],
    )
    np.testing.assert_allclose(again["replica_summary"]["mean"], summary["mean"])
    assert again["samples_appended"] == 0
    bundle = tmp_path / "review"
    saved = json.loads((bundle / "analysis.json").read_text())["result"]
    row = saved["replicas"][0]
    assert row["recorded_statistics"]["plateau"]["lag_bounds_ps"] == [0.25, 0.75]
    assert row["result"]["plateau"]["lag_bounds_ps"] == [0.75, 1.5]
    assert "block_uncertainty" not in row["result"]["plateau"]
    assert len(row["result"]["lag_ps"]) == 9
    graph = json.loads((bundle / "gk-xy.plot.json").read_text())
    assert len(graph["datasets"]) == 3
    with (bundle / "green-kubo.csv").open() as handle:
        rows = [
            r
            for r in csv.DictReader(handle)
            if r["run"] == "mean" and r["component"] == "xy" and r["in_plateau"] == "True"
        ]
    assert len(rows) == 4
    assert np.mean([float(r["coefficient"]) for r in rows]) == pytest.approx(summary["mean"][0])


def test_reopen_segmented_pressure_ensemble_without_files(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def call(*, error=False, **options):
        reply = chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool=TOOL,
                arguments=dict(
                    method="green_kubo", property="viscosity", project_root=str(tmp_path), **options
                ),
            )
        )
        assert reply["status"] == ("error" if error else "ok"), str(reply)[:600]
        return reply.get("result")

    raw = []
    expected = []
    for i in range(2):
        values = np.random.default_rng(46 + i).normal(size=(64, 3))
        time = np.arange(64) * 0.25
        files = []
        for j, span in enumerate((slice(None, 32), slice(31, None))):
            path = tmp_path / f"{i}-{j}.xvg"
            _write(path, time[span], values[span], [2, 0, 1], "ps")
            files.append(dict(path=path.name))
        raw.append(dict(replica_id=f"run-{i}", trajectory_ref=f"parent-{i}", segments=files))
        y = values - values.mean(axis=0)
        corr = np.array([(y[k:] * y[: 64 - k]).mean(axis=0) for k in range(9)])
        integral = np.cumsum((corr[:-1] + corr[1:]) * 0.125, axis=0)
        expected.append(integral[2:6].mean(axis=0) * 8e-26 / (300 * Boltzmann))
    common = dict(
        temperature_k=300,
        volume_nm3=8,
        max_lag=8,
        execute=True,
        curve_page=dict(limit=0),
        plateau_window_ps=[0.25, 0.75],
    )
    first = call(**common, shear_xvg=dict(runs=raw), gk_report=dict(destination="runs"))
    single = call(**common, shear_xvg=dict(runs=raw[:1]), gk_report=dict(destination="one"))
    # Distinct pressure recordings can be disjoint cuts of the same parent.
    later = call(
        **common,
        shear_xvg=dict(runs=[dict(raw[1], trajectory_ref=raw[0]["trajectory_ref"])]),
        gk_report=dict(destination="later"),
    )
    assert first["replicas"][0]["result"]["lag_ps"] == []
    for path in tmp_path.glob("*.xvg"):
        path.unlink()

    new = dict(plateau_window_ps=[0.75, 1.5])
    single_ref = dict(
        path="one/analysis.json",
        replica_id="first",
        sha256=single["report"]["file_sha256"]["analysis.json"],
    )
    later_ref = dict(
        path="later/analysis.json",
        replica_id="later",
        sha256=later["report"]["file_sha256"]["analysis.json"],
    )
    mislabeled = [dict(single_ref, trajectory_ref="x"), dict(later_ref, trajectory_ref="y")]
    call(**new, gk_saved=dict(runs=mislabeled, independent_replicas=True), error=True)
    for entries in (
        [single_ref, later_ref],
        single["report"]["gk_saved"]["runs"] + later["report"]["gk_saved"]["runs"],
    ):
        blocks = call(**new, gk_saved=dict(runs=entries, independent_replicas=True))
        assert blocks["replica_summary_status"] == "reused_trajectory_ref"
        assert "replica_summary" not in blocks
        for row, reference in zip(blocks["replicas"], expected, strict=True):
            assert row["trajectory_ref"] == "parent-0"
            np.testing.assert_allclose(row["result"]["plateau"]["mean"], reference)
    replay = call(**new, gk_saved=dict(runs=[single_ref]))
    np.testing.assert_allclose(replay["replicas"][0]["result"]["plateau"]["mean"], expected[0])
    ref = dict(path="runs/analysis.json", sha256=first["report"]["file_sha256"]["analysis.json"])
    assert first["report"]["gk_saved"] == dict(ensemble=ref)
    replay = call(**new, gk_saved=first["report"]["gk_saved"])
    assert replay["replica_summary_status"] == "independence_not_declared"
    replay = call(**new, gk_saved=dict(ensemble=ref, independent_replicas=True))
    assert replay["samples_appended"] == 0
    np.testing.assert_allclose(replay["replica_summary"]["mean"], np.mean(expected, axis=0))
    np.testing.assert_allclose(replay["replica_summary"]["sem"], abs(expected[0] - expected[1]) / 2)
    row = replay["replicas"][1]
    assert row["id"] == "run-1" and row["trajectory_ref"] == "parent-1"
    assert row["recorded_statistics"]["plateau"]["lag_bounds_ps"] == [0.25, 0.75]
    assert row["result"]["shear_source"]["selected_rows"] == 64
    assert row["result"]["shear_source"]["segments"][1]["boundary_duplicates"] == 1
    original = json.loads((tmp_path / ref["path"]).read_text())
    rows = original["result"]["replicas"]
    rows[1]["segments"][0]["shear_history_sha256"] = rows[0]["segments"][0]["shear_history_sha256"]

    def checked():
        data = json.dumps(original).encode()
        (tmp_path / "modified.json").write_bytes(data)
        return dict(
            ensemble=dict(path="modified.json", sha256=hashlib.sha256(data).hexdigest()),
            independent_replicas=True,
        )

    assert call(**new, gk_saved=checked())["replica_summary_status"] == "reused_signal"
    rows[1]["result"]["trajectory_ref"] = "parent-0"
    call(**new, gk_saved=checked(), error=True)
    del rows[1]["result"]["trajectory_ref"]
    rows[1]["segments"][0]["total"] += 1
    call(**new, gk_saved=checked(), error=True)


def test_compare_saved_current_conditions(tmp_path, monkeypatch):
    from chem_compute_md.gk_saved import summarize_runs
    from chem_compute_md.transport_properties import paired_helfand

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    specs = []
    signals = []
    for index, (label, dt) in enumerate((("dilute", 0.01), ("dense", 0.02))):
        rows = []
        for seed in (11, 19):
            current = np.random.default_rng(seed + index).normal(size=(64, 3))
            params = dict(
                property="conductivity",
                observable=current,
                time_ps=np.arange(64) * dt,
                observable_unit="e_nm_ps",
                temperature_k=300,
                volume_nm3=8,
                plateau_window_ps=[0.02, 0.08],
                max_lag=12,
            )
            curve = green_kubo(params)
            curve["paired_helfand"] = paired_helfand(params, curve)
            curve["current_source"] = dict(
                seed=seed,
                current_history_sha256=hashlib.sha256(current).hexdigest(),
                selected_rows=len(current),
                observed_window_ps=[0, 63 * dt],
                friction_per_ps=1 + index,
            )
            rows.append(
                dict(
                    id=f"seed-{seed}",
                    status="ok",
                    trajectory_ref=f"{label}-{seed}",
                    result=curve,
                    recorded_references={},
                )
            )
            signals.append((dt, current))
        bundle = summarize_runs("conductivity", rows, False, archived=False)
        receipt = _save(tmp_path, label, bundle)
        specs.append(dict(path=receipt["path"], sha256=receipt["sha256"], label=label))

    def call(saved, **extra):
        return chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool=TOOL,
                arguments=dict(
                    project_root=str(tmp_path),
                    property="conductivity",
                    method="green_kubo",
                    gk_saved=saved,
                    paired_helfand=True,
                    plateau_window_ps=[0.04, 0.10],
                    **extra,
                ),
            )
        )

    assert call(dict(ensembles=specs, independent_replicas=True))["status"] != "ok"
    assert call(dict(ensembles=[specs[0], specs[1] | dict(label="Dilute")]))["status"] != "ok"
    reply = call(dict(ensembles=specs), execute=True, gk_report=dict(destination="comparison"))
    assert reply["status"] == "ok", str(reply)[:800]
    result = reply["result"]
    assert (
        result["replica_summary_status"] == "condition_comparison_only"
        and "replica_summary" not in result
    )
    assert result["replica_count"] == 4
    for group in result["condition_summaries"].values():
        assert group["replica_summary_status"] == "independence_not_declared"
        assert "replica_summary" not in group
    for i, (row, (dt, current)) in enumerate(zip(result["replicas"], signals, strict=True)):
        assert row["condition_label"] == specs[i // 2]["label"]
        assert row["member_id"] == f"seed-{(11, 19)[i % 2]}"
        assert row["archive_sha256"] == specs[i // 2]["sha256"]
        pair = row["result"]["paired_helfand"]
        indices = np.arange(round(0.04 / dt), round(0.1 / dt) + 1)
        pos = np.vstack((np.zeros(3), np.cumsum((current[1:] + current[:-1]) * dt / 2, axis=0)))
        y = np.array([((pos[k:] - pos[:-k]) ** 2).mean(axis=0) for k in indices])
        assert pair["fit_lag_point_count"] == len(indices)
        np.testing.assert_allclose(
            np.polyfit(dt * indices, y, 1)[0]
            * ((elementary_charge * 1e-9) ** 2 / (2 * 1e-12 * 8e-27 * Boltzmann * 300)),
            pair["estimate"],
        )
    component = result["replicas"][0]["result"]["components"][0]
    for prefix in ("gk", "helfand"):
        plot = json.loads((tmp_path / "comparison" / f"{prefix}-{component}.plot.json").read_text())
        assert len(plot["datasets"]) == 4
        for row, curve in zip(result["replicas"], plot["datasets"], strict=True):
            assert row["id"] in curve["label"]
            assert [p["x"] for p in curve["points"]] == pytest.approx(row["result"]["lag_ps"])
    for spec in specs:
        (tmp_path / spec["path"]).unlink()
    reopened = call(result["report"]["gk_saved"] | dict(independent_replicas=True))
    assert reopened["result"]["replica_summary_status"] == "condition_comparison_only"


def test_saved_condition_native_means_and_sem(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def call(name, window, **kw):
        reply = chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool=TOOL,
                arguments=dict(
                    project_root=str(tmp_path),
                    method="green_kubo",
                    property="viscosity",
                    execute=True,
                    gk_report={"destination": name},
                    plateau_window_ps=window,
                    **kw,
                ),
            )
        )
        assert reply["status"] == "ok", str(reply)[:400]
        return reply["result"]

    refs = []
    expected = {}
    for ix, dt in enumerate([0.125, 0.25]):
        runs = []
        label = f"C{ix}"
        channels = []
        for j in range(2):
            t = 10 * j + np.arange(60 - j * 8) * dt
            y = np.random.default_rng(ix * 3 + j).normal(size=(len(t), 3))
            seg = []
            for k, s in enumerate([slice(None, 21), slice(20, None)]):
                path = tmp_path / f"{ix}-{j}-{k}.xvg"
                _write(path, t[s] * (1000 if k else 1), y[s], [1, 2, 0], "fs" if k else "ps")
                seg.append(dict(path=path.name))
            runs.append(dict(replica_id=f"seed-{j}", trajectory_ref=f"src-{ix}-{j}", segments=seg))
            centered = y - y.mean(axis=0)
            acf = np.array(
                [(centered[: len(t) - k] * centered[k:]).mean(axis=0) for k in range(11)]
            )
            cumulative = np.vstack([np.zeros(3), np.cumsum((acf[1:] + acf[:-1]) * dt / 2, axis=0)])
            channels.append(cumulative * 8e-27 * 1e10 * 1e-12 * 1e3 / (300 * Boltzmann))
        native = call(
            label,
            [0.25, 0.75],
            shear_xvg=dict(runs=runs),
            max_lag=10,
            volume_nm3=8,
            temperature_k=300,
        )
        refs.append(dict(native["report"]["gk_saved"]["ensemble"], label=label))
        expected[label] = (np.arange(11) * dt, np.asarray(channels))
        np.testing.assert_allclose(
            native["replica_summary"]["running"]["mean"], np.mean(channels, axis=0), atol=1e-16
        )
    for x in tmp_path.glob("*.xvg"):
        x.unlink()
    first = call("combined", [0.5, 1.0], gk_saved=dict(ensembles=refs), curve_page={"limit": 0})
    for group in first["condition_summaries"].values():
        assert group["replica_summary"]["running"] == dict(status="no_display_points")
    for ref in refs:
        (tmp_path / ref["path"]).unlink()
    replay = call("reopened", [0.25, 1.0], gk_saved=first["report"]["gk_saved"])
    for name, window in (("combined", [0.5, 1.0]), ("reopened", [0.25, 1.0])):
        root = tmp_path / name
        result = json.loads((root / "analysis.json").read_text())["result"]
        assert "replica_summary" not in result
        with (root / "green-kubo.csv").open() as file:
            data = list(csv.DictReader(file))
        plot = json.loads((root / "gk-xy.plot.json").read_text())
        assert plot["y_axis"]["unit"] == "mPa*s" and plot["x_axis"]["unit"] == "ps"
        assert len(plot["datasets"]) == 6
        for label, (lag, curves) in expected.items():
            group = result["condition_summaries"][label]
            assert group["member_ids"] == ["seed-0", "seed-1"] and group["replica_count"] == 2
            summary = group["replica_summary"]
            mask = (lag >= window[0]) & (lag <= window[1])
            assert summary["plateau_lag_point_count"] == sum(mask)
            avg = curves[:, mask].mean(axis=1)
            np.testing.assert_allclose(summary["mean"], avg.mean(axis=0))
            np.testing.assert_allclose(summary["sem"], abs(avg[0] - avg[1]) / 2)
            err = abs(curves[0] - curves[1]) / 2
            np.testing.assert_allclose(summary["running"]["sem"], err)
            np.testing.assert_allclose(
                replay["condition_summaries"][label]["replica_summary"]["running"]["sem"], err
            )
            pts = next(
                d["points"] for d in plot["datasets"] if d["dataset_id"] == f"run-mean-{label}"
            )
            rows = [
                row
                for row in data
                if row["condition"] == label
                and row["component"] == "xy"
                and row["sem_replicas"] == "2"
            ]
            assert len(rows) == len(pts) == len(lag)
            for i, (point, row) in enumerate(zip(pts, rows, strict=True)):
                assert point["x"] == float(row["lag_ps"]) == lag[i]
                assert (
                    point["y"]
                    == float(row["coefficient"])
                    == pytest.approx(curves[:, i, 0].mean(), abs=1e-16)
                )
                assert (
                    point["error"]
                    == float(row["replica_sem"])
                    == pytest.approx(err[i, 0], abs=1e-16)
                )
                assert row["in_plateau"] == str(mask[i])
