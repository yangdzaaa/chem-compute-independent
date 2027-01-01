"""Reuse engine-native selected means, without aligning clocks or pooling samples."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.gromacs_thermo import summarize
from chem_compute_md.lammps_thermo import summarize as summarize_log
from packages.chem_compute_md.tests.test_lammps_thermo import _pressure, _project, _read


def test_pressure_across_archived_engines(tmp_path, monkeypatch):
    pytest.importorskip("pymbar")
    pytest.importorskip("pymatgen")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    log = _project(tmp_path / "real")
    first = _read(log, destination=tmp_path / "a")
    subset = summarize_log(
        [(tmp_path / "real" / "log.lammps", log["lammps_production"])],
        log["column"],
        0.1,
        tmp_path / "d",
    )
    values = np.random.default_rng(23).normal(size=128) + 3
    raw = tmp_path / "pressure.xvg"
    np.savetxt(
        raw,
        np.column_stack((np.arange(128) * 0.25, values)),
        header='@ xaxis label "Time (ps)"\n@ yaxis label "(bar)"\n@ s0 legend "Pressure"',
        comments="",
    )
    second = summarize(tmp_path.joinpath, [dict(path=raw.name)], "Pressure", 1.0, tmp_path / "b")
    alias = raw.rename(tmp_path / "alias.xvg")
    trimmed = summarize(tmp_path.joinpath, [dict(path=alias.name)], "Pressure", 2.0, tmp_path / "c")
    alias.unlink()
    (tmp_path / "real" / "log.lammps").unlink()
    for item in tmp_path.glob("*/dynamics.csv"):
        item.unlink()
    saved = [
        dict(
            label=name,
            path=f"{name}/analysis.json",
            sha256=result["report"]["file_sha256"]["analysis.json"],
        )
        for name, result in zip(["a", "b"], [first, second], strict=True)
    ]

    def call(**updates):
        args = dict(path=str(tmp_path), column="pressure_bar", thermo_saved=saved) | updates
        return chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_energy_table", arguments=args)
        )

    labeled = call(
        thermo_saved=[
            *saved,
            dict(
                label="c",
                path="c/analysis.json",
                sha256=trimmed["report"]["file_sha256"]["analysis.json"],
            ),
            dict(
                label="d",
                path="d/analysis.json",
                sha256=subset["report"]["file_sha256"]["analysis.json"],
            ),
        ]
    )
    native = labeled["result"]["conditions"]
    assert [c["shared_source_with"] for c in native] == [["d"], ["c"], ["b"], ["a"]]
    assert native[2]["mean"] == pytest.approx(values[8:].mean())
    assert call(column="temperature_k")["status"] == "error"
    assert call(production_start_ps=0)["status"] == "error"
    assert call(thermo_saved=[saved[0], saved[1] | dict(sha256="1" * 64)])["status"] == "error"
    reply = call(execute=True, thermo_report=dict(destination="contrast"))
    assert reply["status"] == "ok", str(reply)[:500]
    data = reply["result"]
    a, b = data["series"]
    atm = _pressure(np.arange(20, 201, 10))
    assert a["row_count"] == 19 and a["mean"] == pytest.approx(atm.mean() * 1.01325)
    assert a["correlated_sem"] is None and a["unavailable_reason"] == "too_few_samples"
    assert b["start_ps"] == 1 and b["row_count"] == 124
    assert b["mean"] == pytest.approx(values[4:].mean())
    assert b["correlated_sem"] == pytest.approx(
        values[4:].std(ddof=1) / np.sqrt(b["effective_sample_count"])
    )
    assert data["conditions"][1]["difference_from_first"] == pytest.approx(b["mean"] - a["mean"])
    assert all(c["replica_sem"] is None for c in data["conditions"])
    folder = tmp_path / "contrast"
    plot = json.loads((folder / "thermo.plot.json").read_text())
    assert plot["kind"] == "scatter" and plot["y_axis"]["unit"] == "bar"
    points = plot["datasets"][0]["points"]
    assert plot["datasets"][0]["style"]["width_pt"] > 0
    assert points[0].get("error") is None and points[1]["error"] == b["correlated_sem"]
    with (folder / "means.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["correlated_sem"] == "" and float(rows[1]["mean"]) == b["mean"]
    assert (folder / "thermo.png").read_bytes().startswith(b"\x89PNG")


def test_common_thermo_window_from_three_native_grids(tmp_path, monkeypatch):
    pytest.importorskip("pymbar")
    pytest.importorskip("pymatgen")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    log = _project(tmp_path / "real")
    reports = {"atm": _read(log, destination=tmp_path / "atm")}
    (tmp_path / "real" / "log.lammps").unlink()
    vals = np.random.default_rng(63).normal(size=126) + 5
    vals[48] = 100  # Deliberately missing in one of the runs.
    for key in ["regular", "gap"]:
        raw = tmp_path / f"{key}.xvg"
        xy = np.column_stack((np.arange(126) * 2, vals))
        np.savetxt(
            raw,
            xy if key == "regular" else np.delete(xy, 48, axis=0),
            header='@ xaxis label "Time (fs)"\n@ yaxis label "(bar)"\n@ s0 legend "Pressure"',
            comments="",
        )
        reports[key] = summarize(
            tmp_path.joinpath,
            [
                dict(
                    path=raw.name,
                    expected_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                    source_edr_sha256="b" * 64,
                )
            ],
            "Pressure",
            0.05,
            tmp_path / key,
        )
        raw.unlink()
    saved = [
        dict(label=name, path=f"{name}/manifest.json", sha256=row["report"]["manifest_sha256"])
        for name, row in reports.items()
    ]

    def call(**updates):
        args = (
            dict(
                path=str(tmp_path),
                column="pressure_bar",
                thermo_saved=saved,
                thermo_window_ps=[0.051, 0.201],
            )
            | updates
        )
        return chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_energy_table", arguments=args)
        )

    assert call(thermo_window_ps=[0.04, 0.201])["status"] == "error"
    assert call(thermo_window_ps=[0.13, 0.131])["status"] == "error"
    reply = call(execute=True, thermo_report=dict(destination="comparison"))
    assert reply["status"] == "ok", str(reply)[:900]
    data = reply["result"]
    a, b, c = data["series"]
    assert [r["shared_source_with"] for r in data["conditions"]] == [[], ["gap"], ["regular"]]
    assert a["row_count"] == 12 and a["start_ps"] == 0.0625
    assert a["mean"] == pytest.approx(_pressure(np.arange(50, 161, 10)).mean() * 1.01325)
    assert a["correlated_sem"] is None
    observed = vals[26:101]
    assert b["row_count"] == 75 and b["start_ps"] == 0.052 and b["end_ps"] == 0.2
    assert [b["first_data_row"], b["last_data_row"]] == [26, 100]
    assert b["mean"] == pytest.approx(observed.mean())
    assert b["correlated_sem"] == pytest.approx(
        observed.std(ddof=1) / np.sqrt(b["effective_sample_count"])
    )
    assert c["mean"] == pytest.approx(np.delete(observed, 22).mean())
    assert c["row_count"] == 74 and c["correlated_sem"] is None
    assert c["unavailable_reason"] == "time_grid_not_uniform_increasing"
    plot = json.loads((tmp_path / "comparison/thermo.plot.json").read_text())
    assert [point["y"] for point in plot["datasets"][0]["points"]] == [r["mean"] for r in [a, b, c]]
    with (tmp_path / "gap/dynamics.csv").open("a") as stream:
        stream.write("\n")
    assert "SHA-256" in str(call()["error"])


def test_relative_recut_of_disjoint_archives(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    saved = []
    for label, base, stride in [("slow", 0, 100), ("fast", 5000, 40)]:
        path = tmp_path / f"{label}.xvg"
        ticks = base + np.arange(20) * stride
        np.savetxt(
            path,
            np.column_stack((ticks, np.arange(20) ** 2)),
            header='@ xaxis label "Time (fs)"\n@ yaxis label "(bar)"\n@ s0 legend "Pressure"',
            comments="",
        )
        report = summarize(
            tmp_path.joinpath, [dict(path=path.name)], "Pressure", ticks[1] / 1000, tmp_path / label
        )["report"]
        saved.append(
            dict(label=label, path=f"{label}/manifest.json", sha256=report["manifest_sha256"])
        )
        path.unlink()

    def call(**options):
        args = dict(path=str(tmp_path), column="pressure_bar", thermo_saved=saved, **options)
        return chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_energy_table", arguments=args)
        )

    window = [0.2, 0.51]
    assert call(thermo_window_ps=window)["status"] == "error"
    relative = dict(thermo_window_origin="first_retained")
    assert call(**relative)["status"] == "error"
    assert call(**relative, thermo_window_ps=[0, 1])["status"] == "error"
    reply = call(
        **relative, thermo_window_ps=window, execute=True, thermo_report=dict(destination="aligned")
    )
    assert reply["status"] == "ok", str(reply)[:500]
    a, b = reply["result"]["series"]
    assert a["first_retained_ps"] == 0.1 and b["first_retained_ps"] == 5.04
    assert a["requested_absolute_window_ps"] == [0.3, 0.61]
    assert b["requested_absolute_window_ps"] == [5.24, 5.55]
    assert [a["start_ps"], a["end_ps"]] == [0.3, 0.6]
    assert [b["start_ps"], b["end_ps"]] == [5.24, 5.52]
    assert a["observed_elapsed_ps"] == [0.2, 0.5]
    assert b["observed_elapsed_ps"] == [0.2, 0.48]
    assert a["mean"] == np.mean(np.arange(3, 7) ** 2)
    assert b["mean"] == np.mean(np.arange(6, 14) ** 2)
    folder = tmp_path / "aligned"
    assert "first retained sample" in json.loads((folder / "thermo.plot.json").read_text())["title"]
    with (folder / "means.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert json.loads(rows[1]["observed_elapsed_ps"]) == [0.2, 0.48]


def test_project_energy_receipt_checked_during_single_scan(tmp_path, monkeypatch):
    from chem_compute_md import local_output

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    from mcp_router_call import chem_compute_call_tool

    source = tmp_path / "pressure.xvg"
    data = (
        b'@ xaxis label "Time (ps)"\n@ yaxis label "(bar)"\n@ s0 legend "Pressure"\n0 1\n1 3\n2 5\n'
    )
    source.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    original = Path.open
    scans = []

    def watch(path, mode="r", *args, **kwargs):
        if path == source and "r" in mode:
            scans.append(path)
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", watch)

    def call(publish=False, **pin):
        request = dict(
            path=str(tmp_path),
            column="Pressure",
            gromacs_energy=[dict(path=source.name, **pin)],
        )
        if publish:
            request.update(execute=True, thermo_report=dict(destination="invalid"))
        return chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_energy_table", arguments=request)
        )

    for pin in ({}, dict(expected_sha256=digest)):
        result = call(**pin)["result"]
        assert result["mean"] == 3
        assert result["gromacs_energy"][0]["source_sha256"] == digest
    assert scans == [source, source]
    assert "hash_mismatch" in str(call(publish=True, expected_sha256="0" * 64)["error"])
    source.write_bytes(data[:-4])
    assert "hash_mismatch" in str(call(publish=True, expected_sha256=digest)["error"])
    source.write_bytes(data)
    scan = local_output.scan_text_log

    def interrupted(path, consume):
        def truncate(text):
            consume(text)
            path.write_bytes(data[:-4])

        return scan(path, truncate)

    monkeypatch.setattr(local_output, "scan_text_log", interrupted)
    assert "artifact_changed_during_parsing" in str(
        call(publish=True, expected_sha256=digest)["error"]
    )
    assert not (tmp_path / "invalid").exists()


def test_openmm_archived_replica_errors_are_not_inferred(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def save(label, values, **stats):
        runs = [
            dict(
                seed=seed,
                mean=value,
                time_range_ps=[2.0, 4.0],
                row_count=4,
                manifest_sha256=hashlib.sha256(f"run-{seed}".encode()).hexdigest(),
                sampling_diagnostics=dict(reason="too_few_samples"),
            )
            for seed, value in enumerate(values, 1)
        ]
        data = dict(
            status="ok",
            replicas=runs,
            column="temperature_k",
            unit="K",
            mean=float(np.mean(values)),
            **stats,
        )
        p = tmp_path / f"{label}.json"
        p.write_text(json.dumps(data))
        return dict(label=label, path=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())

    def publish(name, *reports):
        return chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_energy_table",
                arguments=dict(
                    path=str(tmp_path),
                    column="temperature_k",
                    thermo_saved=list(reports),
                    execute=True,
                    thermo_report=dict(destination=name),
                ),
            )
        )

    good = save("pair", [305, 315], replica_sem=5)
    old = save("single", [305])
    missing = save("legacy", [305, 315])
    reply = publish("mixed", good, old, missing)
    assert reply["status"] == "ok", str(reply)[:300]
    plot = json.loads((tmp_path / "mixed" / "replicas.plot.json").read_text())
    assert [point.get("error") for point in plot["datasets"][0]["points"]] == [5, None, None]
    with (tmp_path / "mixed" / "replicas.csv").open() as stream:
        lines = list(csv.DictReader(stream))
    assert [row["run_count"] for row in lines] == ["2", "1", "2"]
    assert [row["replica_sem"] for row in lines[1:]] == ["", ""]
    assert publish("omit", old, missing)["status"] == "ok"
    assert not (tmp_path / "omit" / "replicas.csv").exists()
    assert publish("invalid", old, save("bad", [305, 315], replica_sem=1))["status"] == "error"
    assert not (tmp_path / "invalid").exists()
