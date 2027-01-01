"""Test a documented file-to-PMF workflow via the stdio router."""

import asyncio
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import build_figure
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router

TOOL = "md_analysis_bias"
RT = 300 * 0.00831446261815324


def _windows(root):
    rng = np.random.default_rng(51)
    x = np.array([0.1, 0.3, 0.7, 0.9])
    left = np.concatenate(
        [rng.permutation(np.repeat(x, counts)) for counts in ([15, 35, 11, 3], [9, 37, 13, 5])]
    )
    right = 1 - left

    def write(name, values, start=0):
        (root / name).write_text(
            "#! FIELDS time z\n"
            + "".join(f"{i * 1000} {z:.1f}\n" for i, z in enumerate(values, start))
        )

    write("left.colvar", left[:65])
    write("left-next.colvar", left[64:], 64)
    write("right.colvar", right)
    # Equal window sizes and mirrored observations give equal offsets.
    weights = 1 / sum(np.exp(-10 * (x - center) ** 2 / RT) for center in (0.3, 0.7))
    mass = weights * [32, 96, 96, 32]
    return mass / mass.sum()


def _read(root, receipt):
    path = Path(receipt["manifest_path"])
    assert path.parent == root
    assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["manifest_sha256"]
    manifest = json.loads(path.read_bytes())
    for name, digest in manifest["file_sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    with (root / "pmf.csv").open(newline="") as table:
        rows = list(csv.DictReader(table))
    return rows, json.loads((root / "analysis.json").read_bytes())


def test_pmf_report_stdio(tmp_path):
    pytest.importorskip("pymbar")
    mass = _windows(tmp_path)
    pmf = -RT * np.log(mass / mass.max())
    args = skill_example("chem-md-real-compute-runbook", TOOL, case="pmf_report")
    args["project_root"] = str(tmp_path)
    root = tmp_path / "pmf-report"

    async def invoke():
        async with _router(tmp_path) as client:
            await client.call_tool("chem_compute_list_servers", {"compact": True})
            schema = await client.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=TOOL, detail="full")
            )
            assert "report" in schema.structuredContent["tools"][0]["inputSchema"]["properties"]

            async def call(options, error=None):
                reply = await client.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=TOOL, arguments=options),
                )
                data = reply.structuredContent
                if error:
                    assert data["status"] != "ok" and error in str(data), data
                    return None
                assert data["status"] == "ok", data
                return data["result"]

            await call(args | dict(execute=False), "execute=true")
            await call(args | dict(overlap_only=True), "one-dimensional")
            await call(args | dict(report={"destination": "../escape"}), "traversal")
            assert not root.exists()
            first = await call(args)
            assert "pmf_kj_mol" not in first and not first["publication_ready"]
            assert first["method"] == "unbinned_mbar"
            await call(args, "already_exists")
            wham = await call(
                args
                | dict(estimator="wham", report=dict(destination="wham"), colvar_segment_state={})
            )
            assert "colvar_segment_state" in wham
            return first["report"], wham["report"]

    receipt, wham = asyncio.run(invoke())
    rows, analysis = _read(root, receipt)
    assert receipt["empty_bin_count"] == 1 and receipt["reference_bin_for_differences"] == 0
    result = analysis["result"]
    assert result["state_overlap"] and result["neighbor_overlap"]
    assert result["weight_ess"] == pytest.approx(1 / np.sum(mass**2 / [32, 96, 96, 32]))
    for window, source in zip(analysis["inputs"]["colvar_windows"], result["sources"], strict=True):
        assert [
            hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in [window["path"], *window.get("continuations", [])]
        ] == source["segment_sha256"]
        assert source["time_range_ps"] == [0, 127] and source["samples"] == 128
        assert source["effective_samples"] > 0
    assert result["sources"][0]["duplicates_removed"] == 1
    wham_rows, alternate = _read(tmp_path / "wham", wham)
    assert "colvar_segment_state" not in alternate["result"]
    assert alternate["result"]["probability_mass"] == pytest.approx(np.insert(mass, 2, 0))
    assert [int(row["counts"]) for row in rows] == [32, 96, 0, 96, 32]
    assert rows[2]["pmf_kj_mol"] == rows[2]["relative_block_ci95_low_kj_mol"] == ""
    assert [float(row["center [nm]"]) for row in rows] == pytest.approx([0.1, 0.3, 0.5, 0.7, 0.9])
    supported = rows[:2] + rows[3:]
    assert [float(row["pmf_kj_mol"]) for row in supported] == pytest.approx(pmf, abs=1e-9)
    assert [float(row["relative_pmf_kj_mol"]) for row in supported] == pytest.approx(
        pmf - pmf[0], abs=1e-9
    )
    assert float(rows[0]["relative_block_ci95_high_kj_mol"]) == 0
    _check_relative(root, rows, "block")
    _check_relative(tmp_path / "wham", wham_rows, "block")
    plot = ScientificPlot.model_validate_json((root / "pmf.plot.json").read_bytes())
    assert plot.datasets[0].source.source_sha256 == receipt["file_sha256"]["analysis.json"]
    axis = build_figure(plot).axes[0]
    assert "(nm)" in axis.get_xlabel() and "(kJ/mol)" in axis.get_ylabel()
    np.testing.assert_allclose(axis.lines[0].get_ydata(), np.insert(pmf, 2, np.nan), atol=1e-9)
    from matplotlib.image import imread

    assert imread(root / "pmf.png").std() > 0.01


def test_rbias_uses_source_units_and_density(tmp_path):
    from chem_compute_md.bias import profile
    from chem_compute_md.bias_report import write_profile_report

    source = tmp_path / "meta.colvar"
    source.write_text(f"#! FIELDS time z metad.rbias\n0 0.1 0\n1 0.5 {RT * np.log(3) / 4.184}\n")
    options = dict(
        edges=[0, 0.2, 0.6, 0.7],
        temperature_k=300,
        colvar=dict(
            path=str(source),
            cv="z",
            cv_unit="nm",
            bias="metad.rbias",
            energy_unit="kcal/mol",
            time_unit="ps",
        ),
    )
    result = profile(**options)
    dest = tmp_path / "meta"
    with pytest.raises(ValueError, match="CV units"):
        write_profile_report(dest, options, result | {"cv_unit": None}, {}, False)
    assert not dest.exists()
    reply = write_profile_report(dest, options, result, {}, False)
    rows, analysis = _read(dest, reply["report"])
    assert reply["weight_ess"] == pytest.approx(1.6)
    assert not (dest / "pmf-relative.png").exists()
    assert reply["report"]["cv_unit"] == "nm"
    assert analysis["inputs"]["colvar"]["energy_unit"] == "kcal/mol"
    assert float(rows[0]["probability_mass"]) == pytest.approx(0.25)
    assert float(rows[0]["pmf_kj_mol"]) == pytest.approx(RT * np.log(1.5))
    assert rows[2]["pmf_kj_mol"] == ""


def test_replica_intervals_do_not_describe_pooled_pmf(tmp_path):
    from chem_compute_md.bias import profile
    from chem_compute_md.bias_report import write_profile_report

    opts = skill_example("chem-md-real-compute-runbook", TOOL, case="replica_counts")
    del opts["blocks"]
    # Opposite preferences and unequal replica sizes. Equal-replica mean
    # difference is zero even though the pooled PMF strongly favors bin 1.
    for w, (a, b) in zip(opts["windows"], [(6, 1), (3, 2), (10, 15), (5, 30)], strict=True):
        w.update(k=2 * RT * np.log(2), samples=[0.5] * a + [1.5] * b)
    dest = tmp_path / "replicas"
    result = profile(**opts)
    reply = write_profile_report(dest, opts, result, {}, False)
    rows, analysis = _read(dest, reply["report"])
    assert len(analysis["inputs"]["windows"]) == 4
    assert float(rows[0]["pmf_kj_mol"]) > 1
    assert float(rows[1]["relative_replica_mean_kj_mol"]) == pytest.approx(0, abs=1e-8)
    assert float(rows[1]["relative_replica_sem_kj_mol"]) == pytest.approx(RT * np.log(3))
    plot = ScientificPlot.model_validate_json((dest / "pmf.plot.json").read_bytes())
    assert all(p.error is None and p.error_low is None for p in plot.datasets[0].points)
    mean = _check_relative(dest, rows, "replica")
    assert mean[1].y == pytest.approx(0, abs=1e-8)
    assert mean[1].error_high == pytest.approx(12.706204736 * RT * np.log(3))


def _check_relative(root, rows, kind):
    plot = ScientificPlot.model_validate_json((root / "pmf-relative.plot.json").read_bytes())
    assert f"2 {kind}s" in plot.title and "95%" in plot.title
    assert "bin 0" in plot.y_axis.label and plot.y_axis.unit == "kJ/mol"
    dataset = plot.datasets[0]
    assert (
        dataset.source.source_sha256 == hashlib.sha256((root / "pmf.csv").read_bytes()).hexdigest()
    )
    assert (root / "pmf-relative.png").read_bytes().startswith(b"\x89PNG")
    axis = build_figure(plot).axes[0]
    bars = axis.collections[-1].get_segments()
    prefix = f"relative_{kind}"
    for point, row, bar in zip(dataset.points, rows, bars, strict=True):
        assert point.x == float(row[f"center [{dataset.x_unit}]"])
        if not row[f"{prefix}_mean_kj_mol"]:
            assert point.y is point.error_low is point.error_high is None and not len(bar)
            continue
        assert point.y == float(row[f"{prefix}_mean_kj_mol"])
        limits = [float(row[f"{prefix}_ci95_{key}_kj_mol"]) for key in ("low", "high")]
        np.testing.assert_allclose(bar, [[point.x, limits[0]], [point.x, limits[1]]], atol=1e-12)
    return dataset.points


def test_partial_replica_support_is_a_gap_only_in_relative_plot(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    windows = []
    for index, counts in enumerate(((15, 8, 3, 9), (5, 2, 7, 9), (4, 0, 18, 14), (12, 0, 1, 4))):
        values = np.repeat((-160, -70, 10, 129), counts)
        windows.append(dict(center=(-160, 129)[index % 2], k=0.0001, samples=values.tolist()))
    opts = dict(
        temperature_k=300,
        cv_unit="deg",
        period=360,
        windows=windows,
        reference_bin=0,
        edges=[-180, -110, -15, 45, 180],
        project_root=str(tmp_path),
        execute=True,
        report=dict(destination="pmf"),
    )
    response = chem_compute_call_tool(dict(server="md-analysis", tool=TOOL, arguments=opts))
    assert response["status"] == "ok", str(response)[:400]
    root = tmp_path / "pmf"
    rows, _ = _read(root, response["result"]["report"])
    assert rows[1]["contributing_replicas"] == "1"
    assert float(rows[1]["pmf_kj_mol"]) > 0
    points = _check_relative(root, rows, "replica")
    assert points[1].x == -62.5 and points[1].y is None
    assert points[2].y < 0 and float(rows[2]["pmf_kj_mol"]) == 0
