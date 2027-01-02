"""OpenMM thermostat and pressure checks across two restarted seeds using only TSVs."""

import asyncio
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from packages.chem_compute_md.tests.test_aimd_mcp import _router
from packages.chem_compute_md.tests.test_openmm_msd import ENGINE, _inputs


def test_thermo_receipt_stdio(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    pytest.importorskip("pymbar")
    pytest.importorskip("mdtraj")
    monkeypatch.setenv("OPENMM_CPU_THREADS", "1")
    args = _inputs(tmp_path)
    args["protocol"].update(production_steps=80, segment_steps=40)

    async def invoke():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})

            async def request(params, *, engine=False, error=None, blocked=None):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(
                        server="md-engine" if engine else "md-analysis",
                        tool=ENGINE if engine else "md_analysis_energy_table",
                        arguments=params,
                    ),
                )
                payload = reply.structuredContent
                if blocked:
                    assert payload["status"] == "blocked"
                    assert payload["result"]["blockers"] == ["md_openmm_" + blocked]
                    assert error in payload["result"]["reason"]
                    return
                if error:
                    assert payload["status"] == "error" and error in str(payload["error"]), str(
                        payload
                    )[:600]
                    return
                assert payload["status"] in ({"ok", "partial"} if engine else {"ok"}), str(payload)[
                    :600
                ]
                return payload["result"]

            partial = await request(args, engine=True)
            assert partial["status"] == "partial" and "thermo_inputs" not in partial
            complete = await request(args, engine=True)
            assert complete["status"] == "ok", str(complete)[:640]
            replay = await request(args | dict(max_segments=0), engine=True)
            receipt = replay["thermo_inputs"]
            assert receipt == complete["thermo_inputs"]
            assert receipt["column"] == "temperature_k"
            assert receipt["openmm_production"]["temperature"]["degrees_of_freedom"] == 9
            rows = []
            for run in complete["replicas"]:
                paths = [Path(s["thermo_path"]) for s in run["segments"]]
                rows.append(np.vstack([np.loadtxt(file, skiprows=1) for file in paths]))
            root = Path(args["output_dir"])
            for pattern in ["*.trr", "*.chk"]:
                for path in root.rglob(pattern):
                    path.unlink()
            measured = await request(receipt)
            assert measured["unit"] == "K" and not measured["scientific_qualification_passed"]
            means = []
            for data, run in zip(rows, measured["replicas"], strict=True):
                temperature = data[:, 3] * 2 / (9 * 0.00831446261815324)
                means.append(temperature.mean())
                assert run["row_count"] == 40 and run["segment_count"] == 2
                assert run["step_range"] == [10, 88]
                assert run["mean"] == pytest.approx(means[-1])
                assert run["means"]["pressure_bar"] == pytest.approx(data[:, 4].mean())
                assert run["means"]["volume_nm3"] == pytest.approx(data[:, 5].mean())
                assert run["means"]["potential_kj_mol"] == pytest.approx(data[:, 2].mean())
                assert run["second_minus_first_half"] == pytest.approx(
                    temperature[20:].mean() - temperature[:20].mean()
                )
                diagnostics = run["sampling_diagnostics"]
                assert diagnostics["status"] == "estimated", diagnostics
                series = diagnostics["series"][0]
                n = series["effective_sample_count"]
                assert 1 <= n <= 40
                assert series["correlated_sem"] == pytest.approx(
                    temperature.std(ddof=1) / np.sqrt(n)
                )
            assert measured["mean"] == pytest.approx(np.mean(means))
            assert measured["replica_sem"] == pytest.approx(abs(means[0] - means[1]) / 2)
            # The two HOH residues use heavy simulated hydrogen masses from the TOP.
            # Never infer water mass from the residue name.
            production = receipt["openmm_production"]
            assert production["total_mass_da"] == 40
            density = await request(
                receipt
                | dict(
                    column="density_kg_m3", execute=True, thermo_report=dict(destination="density")
                )
            )
            assert density["unit"] == "kg/m^3"
            expected = []
            for raw, run in zip(rows, density["replicas"], strict=True):
                rho = (40 / 6.02214076e23 * 1e-3) / (raw[:, 5] * 1e-27)
                expected.append(float(rho.mean()))
                assert run["mean"] == pytest.approx(rho.mean(), rel=1e-12)
                assert not np.isclose(
                    run["mean"], 40 / (0.602214076 * raw[:, 5].mean()), rtol=1e-10, atol=1e-12
                )
                with (root / "density" / f"seed-{run['seed']}.csv").open() as handle:
                    values = [float(row["density_kg_m3"]) for row in csv.DictReader(handle)]
                np.testing.assert_allclose(values, rho, rtol=1e-12)
            assert density["replica_sem"] == pytest.approx(abs(expected[0] - expected[1]) / 2)
            await request(
                receipt
                | dict(
                    column="density_kg_m3", openmm_production=production | dict(total_mass_da=36)
                ),
                error="manifest", blocked="production_manifest_mismatch",
            )
            legacy = dict(production)
            legacy.pop("total_mass_da")
            from chem_compute_md.openmm_thermo import _digest

            legacy["manifest_sha256"] = _digest(
                [legacy["temperature"], [r["manifest_sha256"] for r in measured["replicas"]]]
            )
            restored = await request(receipt | dict(openmm_production=legacy))
            assert restored["mean"] == measured["mean"]
            await request(
                receipt | dict(openmm_production=legacy, column="density_kg_m3"),
                error="total_mass_da",
            )
            xvg = root / "density.xvg"
            reference = np.arange(40) + 980
            np.savetxt(
                xvg,
                np.column_stack((np.arange(10, 90, 2), reference)),
                header='@ xaxis label "Time (fs)"\n@ yaxis label "(kg/m^3)"\n@ s0 legend "Density"',
                comments="",
            )
            gmx = await request(
                dict(
                    path=str(root),
                    column="Density",
                    gromacs_energy=[dict(path=xvg.name)],
                    execute=True,
                    thermo_report=dict(destination="gmx-density"),
                )
            )
            xvg.unlink()
            contrast = await request(
                dict(
                    path=str(root),
                    column="density_kg_m3",
                    thermo_saved=[
                        dict(
                            label=tag,
                            path=f"{tag}/manifest.json",
                            sha256=source["report"]["manifest_sha256"],
                        )
                        for tag, source in [("density", density), ("gmx-density", gmx)]
                    ],
                    thermo_window_ps=[0.024, 0.086],
                )
            )
            expected_means = [
                (40 / 6.02214076e23 * 1e-3 / (raw[7:39, 5] * 1e-27)).mean() for raw in rows
            ]
            expected_means.append(reference[7:39].mean())
            assert [s["mean"] for s in contrast["series"]] == pytest.approx(expected_means)
            clipped = await request(receipt | dict(column="pressure_bar", production_start_ps=0.05))
            assert clipped["unit"] == "bar"
            for data, run in zip(rows, clipped["replicas"], strict=True):
                assert run["discarded_rows"] == 20 and run["time_range_ps"] == pytest.approx(
                    [0.05, 0.088]
                )
                assert run["mean"] == pytest.approx(data[20:, 4].mean())
                assert run["segment_count"] == 2 and run["selected_segment_count"] == 1
                (last,) = run["selected_segments"]
                assert last["segment_index"] == 1 and last["row_count"] == 20
                assert last["step_range"] == [50, 88] and last["means"] == run["means"]
                assert run["sampling_diagnostics"]["reason"] == "too_few_samples"

            report = receipt | dict(
                production_start_ps=0.02, execute=True, thermo_report=dict(destination="review")
            )
            await request(report | dict(execute=False), error="execute=true")
            assert not (root / "review").exists()
            published = await request(report)
            destination = root / "review"
            manifest = published["report"]
            for name, digest in manifest["file_sha256"].items():
                assert hashlib.sha256((destination / name).read_bytes()).hexdigest() == digest
            assert (destination / "thermo.png").read_bytes().startswith(b"\x89PNG")
            plot = json.loads((destination / "thermo.plot.json").read_text())
            assert plot["x_axis"]["unit"] == "ps" and plot["y_axis"]["unit"] == "K"
            assert plot["guides"][0]["value"] == 300.0
            for raw, dataset, run in zip(
                rows, plot["datasets"], published["replicas"], strict=True
            ):
                name = f"seed-{run['seed']}.csv"
                assert dataset["source"]["source_sha256"] == manifest["file_sha256"][name]
                with (destination / name).open() as stream:
                    records = list(csv.DictReader(stream))
                assert (
                    len(records) == 40 and sum(row["selected"] == "True" for row in records) == 35
                )
                assert [int(row["segment_index"]) for row in records] == [0] * 20 + [1] * 20
                assert run["selected_segment_count"] == 2
                for i, (segment, part) in enumerate(
                    zip(run["selected_segments"], [raw[5:20], raw[20:]], strict=True)
                ):
                    assert segment["segment_index"] == i and segment["row_count"] == len(part)
                    assert segment["time_range_ps"] == pytest.approx(part[[0, -1], 1])
                    assert segment["means"]["temperature_k"] == pytest.approx(
                        part[:, 3].mean() * 2 / (9 * 0.00831446261815324)
                    )
                    assert segment["means"]["density_kg_m3"] == pytest.approx(
                        (40 / (0.602214076 * part[:, 5])).mean()
                    )
                    tsv = root / name[:-4] / f"production-{int(part[-1, 0]):09}" / "thermo.tsv"
                    assert segment["thermo_sha256"] == hashlib.sha256(tsv.read_bytes()).hexdigest()
                assert [float(row["recorded_time_ps"]) for row in records] == pytest.approx(
                    raw[:, 1]
                )
                assert [float(row["pressure_bar"]) for row in records] == pytest.approx(raw[:, 4])
                assert [p["x"] for p in dataset["points"]] == pytest.approx(raw[5:, 1])
                selected = raw[5:, 3] * 2 / (9 * 0.00831446261815324)
                assert [p["y"] for p in dataset["points"]] == pytest.approx(selected)
                assert run["mean"] == pytest.approx(selected.mean())
            full = await request(
                receipt | dict(execute=True, thermo_report=dict(destination="all"))
            )
            comparison = await request(
                dict(
                    path=str(root),
                    column="temperature_k",
                    thermo_saved=[
                        dict(
                            label=tag,
                            path=f"{tag}/analysis.json",
                            sha256=data["report"]["file_sha256"]["analysis.json"],
                        )
                        for tag, data in [("all", full), ("review", published)]
                    ],
                )
            )
            assert len(comparison["series"]) == 4 and "replica_sem" not in comparison
            assert comparison["conditions"][0]["replica_sem"] == measured["replica_sem"]
            for i, row in enumerate(comparison["series"]):
                assert row["row_count"] == (40 if i < 2 else 35)
                assert (
                    row["source_manifest_sha256"] == measured["replicas"][i % 2]["manifest_sha256"]
                )
                assert (
                    row["correlated_sem"]
                    == (full if i < 2 else published)["replicas"][i % 2]["sampling_diagnostics"][
                        "series"
                    ][0]["correlated_sem"]
                )
            # Same archived trajectories with different original discards are not
            # independent conditions. Recut both on a single absolute clock.
            archived = dict(
                path=str(root),
                column="temperature_k",
                thermo_window_ps=[0.024, 0.086],
                thermo_saved=[
                    dict(
                        label=tag,
                        path=f"{tag}/manifest.json",
                        sha256=data["report"]["manifest_sha256"],
                    )
                    for tag, data in [("all", full), ("review", published)]
                ],
            )
            recut = await request(archived)
            relative = await request(
                archived
                | dict(
                    thermo_window_origin="first_retained",
                    thermo_window_ps=[0, 0.062],
                    execute=True,
                    thermo_report=dict(destination="elapsed"),
                )
            )
            for i, item in enumerate(relative["series"]):
                offset = 0 if i < 2 else 5
                original = rows[i % 2][offset : offset + 32, 3] * 2 / (9 * 0.00831446261815324)
                assert item["row_count"] == 32
                assert item["first_retained_ps"] == item["start_ps"] == (0.01 if i < 2 else 0.02)
                assert item["observed_elapsed_ps"] == [0, 0.062]
                assert item["mean"] == pytest.approx(original.mean())
            elapsed = root / "elapsed"
            with (elapsed / "replicas.csv").open() as stream:
                seeds = list(csv.DictReader(stream))
            run_plot = json.loads((elapsed / "thermo.plot.json").read_text())
            assert [p["error"] for p in run_plot["datasets"][0]["points"]] == [
                s["correlated_sem"] for s in relative["series"]
            ]
            replica_plot = json.loads((elapsed / "replicas.plot.json").read_text())
            assert (elapsed / "replicas.png").read_bytes().startswith(b"\x89PNG")
            dataset = replica_plot["datasets"][0]
            assert (
                dataset["source"]["source_sha256"]
                == hashlib.sha256((elapsed / "replicas.csv").read_bytes()).hexdigest()
            )
            assert replica_plot["y_axis"]["unit"] == "K"
            assert len(seeds) == len(dataset["points"]) == 2
            for index, (line, point) in enumerate(zip(seeds, dataset["points"], strict=True)):
                subset = relative["series"][2 * index : 2 * index + 2]
                means = [r["mean"] for r in subset]
                assert int(line["run_count"]) == 2
                assert json.loads(line["seeds"]) == [r["seed"] for r in subset]
                assert json.loads(line["start_ps"]) == [r["start_ps"] for r in subset]
                assert json.loads(line["end_ps"]) == [r["end_ps"] for r in subset]
                assert json.loads(line["shared_source_with"]) == [seeds[1 - index]["label"]]
                assert point["y"] == float(line["mean"]) == pytest.approx(np.mean(means))
                assert (
                    point["error"]
                    == float(line["replica_sem"])
                    == pytest.approx(abs(means[0] - means[1]) / 2)
                )
            sample = [raw[7:39, 3] * 2 / (9 * 0.00831446261815324) for raw in rows]
            for index, series_row in enumerate(recut["series"]):
                original = sample[index % 2]
                assert series_row["mean"] == pytest.approx(original.mean())
                assert series_row["row_count"] == 32
                assert series_row["correlated_sem"] == pytest.approx(
                    original.std(ddof=1) / np.sqrt(series_row["effective_sample_count"])
                )
            for condition in recut["conditions"]:
                assert condition["replica_sem"] == pytest.approx(
                    abs(sample[0].mean() - sample[1].mean()) / 2
                )
                assert condition["difference_from_first"] == 0
                assert len(condition["shared_source_with"]) == 1
            await request(report, error="already_exists")
            await request(
                report | dict(thermo_report=dict(destination="seed-11/extra")), error="non-seed"
            )
            source = receipt["openmm_production"]
            altered = source | dict(temperature=source["temperature"] | dict(degrees_of_freedom=12))
            await request(
                receipt | dict(openmm_production=altered),
                error="manifest", blocked="production_manifest_mismatch",
            )
            last = paths[-1]
            original = last.read_text()
            last.write_text(original.replace("50\t", "51\t", 1))
            await request(receipt, error="digest mismatch", blocked="thermo_digest_mismatch")
            record_path = last.with_name("record.json")
            baseline = record_path.read_text()
            record = json.loads(baseline)
            record["files"]["thermo.tsv"] = hashlib.sha256(last.read_bytes()).hexdigest()
            record_path.write_text(json.dumps(record))
            await request(receipt, error="step 50")
            record["parent_checkpoint_sha256"] = "0" * 64
            record_path.write_text(json.dumps(record))
            await request(receipt, error="production record mismatch", blocked="production_record_mismatch")
            record_path.write_text(baseline)
            last.write_text(original)
            # The temperature report survives after raw production files go offline.
            for file in paths:
                file.unlink()
            alternate = dict(
                path=str(root),
                column="density_kg_m3",
                thermo_window_ps=[0.024, 0.086],
                thermo_saved=[
                    dict(
                        label=tag,
                        path=f"{tag}/manifest.json",
                        sha256=data["report"]["manifest_sha256"],
                    )
                    for tag, data in [("review", published), ("gmx-density", gmx)]
                ],
            )
            offline = await request(alternate)
            assert [s["mean"] for s in offline["series"]] == pytest.approx(expected_means)
            assert [c["original_column"] for c in offline["conditions"]] == [
                "temperature_k",
                "Density",
            ]
            for series, direct in zip(offline["series"], contrast["series"], strict=True):
                assert series["correlated_sem"] == direct["correlated_sem"]
            await request(alternate | dict(column="pressure_bar"), error="incompatible")
            await request(alternate | dict(thermo_window_ps=[0.010, 0.086]), error="outside")

    asyncio.run(invoke())


def test_long_thermo_extrema_preserve_original_step_order():
    from chem_compute_md.openmm_thermo_report import _display

    values = np.zeros(12345)
    values[[4097, 4098, 9905]] = [5000, -8000, 32000]
    indices = _display(values)
    assert indices == sorted(set(indices)) and len(indices) <= 1024
    assert {0, 4097, 4098, 9905, len(values) - 1}.issubset(indices)


def test_unresolved_fixed_particles_exclude_full_mass():
    mm = pytest.importorskip("openmm")
    from chem_compute_md.openmm_run import _total_mass_da

    system = mm.System()
    for mass in (16, 1, 1, 0):
        system.addParticle(mass)
    assert _total_mass_da(system) is None
    copy = mm.XmlSerializer.clone(system)
    copy.setParticleMass(3, 1)
    assert _total_mass_da(copy) is None  # A nonperiodic system also has default box vectors.
    force = mm.NonbondedForce()
    force.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    system.addForce(force)
    assert _total_mass_da(system) is None
    system.setVirtualSite(3, mm.ThreeParticleAverageSite(0, 1, 2, 0.8, 0.1, 0.1))
    assert _total_mass_da(system) == 18


def test_archived_production_temperature_receipt_and_rdf_clock(tmp_path, monkeypatch):
    """No engine binaries: an archive pin is not verification of TRR bytes."""
    from chem_compute_md.openmm_thermo import FIELDS, extension_parent, summarize, thermo_inputs

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    from mcp_delivery import _md_observations

    protocol = _inputs(tmp_path)["protocol"] | dict(
        temperature_k=287.0, nvt_steps=2, npt_steps=2, barostat_interval=1,
        dt_ps=0.001, production_steps=4, segment_steps=4, output_stride=2,
    )
    identity = dict(seed=8, protocol=protocol)
    start = dict(identity=identity, start_step=None, end_step=4, files={"state.chk": "1"*64})
    parent = tmp_path / "original"
    warm = parent / "seed-8/equilibrated"
    warm.mkdir(parents=True)
    (warm / "record.json").write_text(json.dumps(start))
    folder = warm.parent / "production-000000008"
    folder.mkdir()
    trace = ("\t".join(FIELDS) + "\n6\t0.006\t-2\t75\t1\t2\n8\t0.008\t-3\t80\t1\t2\n").encode()
    (folder / "thermo.tsv").write_bytes(trace)
    files = {"thermo.tsv": hashlib.sha256(trace).hexdigest(), "trajectory.trr": "2"*64, "state.chk": "3"*64}
    segment = dict(identity=identity, start_step=4, end_step=8, files=files, parent_checkpoint_sha256="1"*64)
    (folder / "record.json").write_text(json.dumps(segment))
    run = dict(
        seed=8, input_identity=identity, checkpoint_chain=dict(equilibrated_sha256="1"*64),
        segments=[segment], temperature=dict(degrees_of_freedom=2, kelvin_per_kinetic_kj_mol=2.0),
    )
    pin = thermo_inputs(parent, [run])["openmm_production"]
    result = summarize(parent.joinpath, pin, "potential_kj_mol", start_ps=0.008)
    short = _md_observations("md_analysis_energy_table", result)
    single, = short["replicas"]
    assert short["unit"] == "kJ/mol" and short["mean"] == -3
    assert single["means"]["temperature_k"] == 160 and single["target_temperature_k"] == 287
    assert single["mean_minus_target_k"] == -127 and single["observed_temperature_range_k"] == [160, 160]
    assert single["sampling_diagnostics"]["reason"] == "too_few_samples"
    assert result["replicas"][0]["sampling_diagnostics"]["source_engine"] == "openmm"
    assert single["time_range_ps"] == [0.008, 0.008] and single["step_range"] == [8, 8]
    assert single["selected_segments"][0]["recorded_trr_sha256"] == "2"*64
    assert not _md_observations("md_analysis_energy_table", result | dict(source_engine="other"))
    rdf = dict(rdf=dict(first_minimum=dict(status="empty_trough")), frames=1,
               rdf_sampling=dict(selected_step_range=[8, 8]))
    assert not _md_observations("md_analysis_interface", rdf)
    rdf["openmm_binding"] = dict(seed=8, status="verified", segments_sha256=["4"*64])
    out = _md_observations("md_analysis_interface", rdf)
    assert out["rdf_sampling"]["selected_step_range"] == single["step_range"]
    assert out["openmm_binding"]["segments_sha256"][0] != single["selected_segments"][0]["recorded_trr_sha256"]
    # The same seed extended once: evidence remains in two independent directories.
    child = tmp_path / "extra"
    tail = child / "seed-8/production-000000012"
    tail.mkdir(parents=True)
    extra = ("\t".join(FIELDS) + "\n10\t0.010\t-2\t90\t1\t2\n12\t0.012\t-3\t95\t1\t2\n").encode()
    (tail / "thermo.tsv").write_bytes(extra)
    appended = dict(
        identity=identity, start_step=8, end_step=12,
        files={"thermo.tsv": hashlib.sha256(extra).hexdigest(), "trajectory.trr": "5"*64, "state.chk": "6"*64},
        extension_parent=extension_parent(identity, "1"*64, [segment]),
        context_restarted=True, parent_checkpoint_sha256="3"*64,
    )
    (tail / "record.json").write_text(json.dumps(appended))
    branch = thermo_inputs(
        child, [run | dict(segments=[segment, appended])], parent_output=parent,
    )["openmm_production"]
    assert branch["manifest_sha256"] != pin["manifest_sha256"]

    def combined(start=0):
        return summarize(child.joinpath, branch, "temperature_k", start, parent_file=parent.joinpath)

    full = combined()
    assert full["mean"] == 170 and full["replica_sem"] is None
    assert full["replicas"][0]["step_range"] == [6, 12]
    new = combined(0.010)["replicas"][0]
    assert new["step_range"] == [10, 12] and new["mean"] == 185
    part, = new["selected_segments"]
    assert part["segment_index"] == 1 and part["recorded_trr_sha256"] == "5"*64
    with pytest.raises(ValueError, match="parent production"):
        summarize(child.joinpath, branch, "temperature_k")
    from types import SimpleNamespace

    from servers import md_analysis

    from chem_compute_md import openmm_thermo

    monkeypatch.setattr(md_analysis, "_project_paths", lambda path: SimpleNamespace(
        root=Path(path), file=Path(path).joinpath,
    ))
    monkeypatch.setattr(md_analysis, "md_analysis_readiness_gate", lambda _: {"status": "PASS"})

    def check_block(code, **fields):
        response = md_analysis.md_analysis_energy_table(dict(
            path=str(child), column="temperature_k", openmm_production=branch | fields,
        ))
        assert response["status"] == "blocked" and not response["can_promote_to_success"]
        assert response["blockers"] == ["md_openmm_extension_" + code]
        assert response["next_action"] and response["reason"] and not response["retry_permitted"]
        assert "mean" not in response and str(tmp_path) not in str(response)

    # Matching temperature and steps cannot identify a thermal trace or its parent.
    def original_block(code):
        response = md_analysis.md_analysis_energy_table(dict(
            path=str(parent), column="temperature_k", openmm_production=pin,
        ))
        assert response["status"] == "blocked" and not response["retry_permitted"]
        assert response["blockers"] == ["md_openmm_" + code]
        assert "mean" not in response and str(tmp_path) not in str(response)
        assert response["reason"] and response["next_action"]

    (folder / "thermo.tsv").write_bytes(trace.replace(b"75", b"79"))
    original_block("thermo_digest_mismatch")
    (folder / "thermo.tsv").write_bytes(trace)
    (folder / "record.json").write_text(json.dumps(segment | dict(parent_checkpoint_sha256="7"*64)))
    original_block("production_record_mismatch")
    (folder / "record.json").write_text(json.dumps(segment))

    # A further extension must preserve the intermediate receipt, even for a tail-only query.
    latest = tmp_path / "second"
    final = latest / "seed-8/production-000000016"
    final.mkdir(parents=True)
    trace2 = ("\t".join(FIELDS) + "\n14\t0.014\t-2\t100\t1\t2\n16\t0.016\t-3\t105\t1\t2\n").encode()
    (final / "thermo.tsv").write_bytes(trace2)
    second = dict(
        identity=identity, start_step=12, end_step=16,
        files={"thermo.tsv": hashlib.sha256(trace2).hexdigest(), "trajectory.trr": "8"*64, "state.chk": "9"*64},
        extension_parent=extension_parent(identity, "1"*64, [segment, appended]),
        context_restarted=True, parent_checkpoint_sha256="6"*64,
    )
    (final / "record.json").write_text(json.dumps(second))
    link = dict(output_dir=str(child), checkpoint_sha256="6"*64)
    request = thermo_inputs(
        latest, [run | dict(segments=[segment, appended, second])],
        parent_output=parent, history=[link],
    )
    response = md_analysis.md_analysis_energy_table(request)
    assert response["replicas"][0]["row_count"] == 6 and response["replica_sem"] is None
    response = md_analysis.md_analysis_energy_table(request | dict(production_start_ps=0.014))
    assert response["replicas"][0]["step_range"] == [14, 16] and response["mean"] == 205
    link["checkpoint_sha256"] = "0"*64
    rejected = md_analysis.md_analysis_energy_table(request | dict(production_start_ps=0.014))
    assert rejected["blockers"] == ["md_openmm_extension_lineage_mismatch"]
    directory = md_analysis.md_analysis_energy_table(dict(path=str(child), column="temperature_k"))
    assert directory["status"] == "blocked" and "thermo_inputs" in directory["next_action"]
    assert str(tmp_path) not in str(directory)
    check_block("seed_scope", seeds=[8, 10])
    check_block("directory_overlap", parent_output_dir=str(child))
    check_block("manifest_mismatch", manifest_sha256=pin["manifest_sha256"])
    (tail / "record.json").write_text(json.dumps(appended | dict(parent_checkpoint_sha256="7"*64)))
    check_block("parent_mismatch")
    (tail / "record.json").write_text(json.dumps(appended))
    # Altering only the original TRR pin must invalidate even a tail-only selection.
    files["trajectory.trr"] = "4"*64
    (folder / "record.json").write_text(json.dumps(segment))
    original_block("production_manifest_mismatch")
    with pytest.raises(ValueError, match="manifest"):
        summarize(parent.joinpath, pin, "temperature_k")
    with pytest.raises(ValueError, match="extension"):
        combined(0.010)
    check_block("lineage_mismatch")

    def unexpected(*args, **kwargs):
        raise ValueError("unexpected internal failure")

    monkeypatch.setattr(openmm_thermo, "summarize", unexpected)
    with pytest.raises(ValueError, match="unexpected internal failure"):
        check_block("lineage_mismatch")


def test_interim_temperature_windows_require_whole_pinned_prefix(tmp_path):
    from chem_compute_md.openmm_thermo import FIELDS, OpenMMReceiptError, summarize, thermo_inputs

    protocol = _inputs(tmp_path)["protocol"] | dict(
        temperature_k=300.0, nvt_steps=2, npt_steps=2, barostat_interval=1,
        dt_ps=0.001, production_steps=12, segment_steps=4, output_stride=2,
    )
    identity = dict(seed=8, protocol=protocol)
    base = tmp_path / "seed-8"
    warm = base / "equilibrated"
    warm.mkdir(parents=True)
    parent = initial = "1"*64
    (warm / "record.json").write_text(json.dumps(dict(
        identity=identity, start_step=None, end_step=4, files={"state.chk": initial},
    )))
    segments = []
    for end in (8, 12):
        directory = base / f"production-{end:09}"
        directory.mkdir()
        trace = ("\t".join(FIELDS) + "\n" + "".join(
            f"{i}\t{i/1000}\t-2\t{i}\t1\t2\n" for i in (end-2, end)
        )).encode()
        (directory / "thermo.tsv").write_bytes(trace)
        files = {"thermo.tsv": hashlib.sha256(trace).hexdigest(),
                 "trajectory.trr": f"{end:064x}", "state.chk": f"{end+1:064x}"}
        segment = dict(identity=identity, start_step=end-4, end_step=end,
                       parent_checkpoint_sha256=parent, files=files)
        segments.append(segment)
        (directory / "record.json").write_text(json.dumps(segment))
        parent = files["state.chk"]
    run = dict(
        seed=8, input_identity=identity, checkpoint_chain=dict(equilibrated_sha256=initial),
        segments=segments, temperature=dict(degrees_of_freedom=2, kelvin_per_kinetic_kj_mol=2.0),
    )
    receipt = thermo_inputs(tmp_path, [run])["openmm_production"] | dict(progress_end_step=12)

    def read(start, stop, pin=receipt, **kwargs):
        return summarize(tmp_path.joinpath, pin, "temperature_k", window=[start, stop], **kwargs)

    result = read(.008, .010)
    assert not result["production_complete"] and result["target_end_step"] == 16
    row, = result["replicas"]
    assert row["target_temperature_k"] == 300 and row["mean"] == 18
    assert row["step_range"] == [8, 10] and row["row_count"] == 2
    assert [s["step_range"] for s in row["selected_segments"]] == [[8, 8], [10, 10]]
    assert row["sampling_diagnostics"]["reason"] == "too_few_samples"
    late, = read(.010, .012)["replicas"]
    assert late["mean"] == 22 and late["selected_segments"][0]["segment_index"] == 1
    with pytest.raises(OpenMMReceiptError, match="read-only"):
        read(.006, .008, destination=tmp_path / "report")
    for times in ((.014, .016), (.007, .010), (.008, .014)):
        with pytest.raises(OpenMMReceiptError, match="saved samples"):
            read(*times)
    with pytest.raises(OpenMMReceiptError, match="manifest"):
        read(.006, .008, receipt | dict(progress_end_step=8))
    for end in (8, 12):
        path = base / f"production-{end:09}" / "thermo.tsv"
        data = path.read_bytes()
        path.unlink()
        with pytest.raises(OpenMMReceiptError, match="Missing production"):
            read(.010, .012)
        path.write_bytes(data.replace(b"-2", b"-3"))
        with pytest.raises(OpenMMReceiptError, match="digest mismatch"):
            read(.006, .008)
        path.write_bytes(data)
