"""Two physical sampling rates and one oscillator, archived without paging artifacts."""

import asyncio
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import TOOL, _call, _ok, _router, _segment


def test_vibration_archive_stdio(tmp_path):
    async def invoke():
        async with _router(tmp_path) as client:
            await client.call_tool("chem_compute_list_servers", {"compact": True})
            receipts = []
            expectations = []
            for dt in (1, 2):
                xyz = tmp_path / f"coords-{dt}.xyz"
                vel = tmp_path / f"velocity-{dt}.xyz"
                with xyz.open("w") as pos, vel.open("w") as velocity:
                    for step in range(194):
                        time = step * dt
                        phase = 2 * np.pi * time / 16
                        header = f"2\ni={step}, time={time}\n"
                        pos.write(
                            header
                            + f"H {1 + 0.04 * np.sin(phase)} 0 0\nO {2 + 0.005 * np.sin(2 * phase)} 0 0\n"
                        )
                        velocity.write(
                            header + f"H {40 * np.cos(phase)} 0 0\nO {5 * np.cos(2 * phase)} 0 0\n"
                        )
                spec = skill_example(
                    "chem-md-real-compute-runbook", TOOL, case="velocity-spectrum"
                )["request"]
                spec.update(
                    store_path=f"traj-{dt}.db",
                    group_offset=1,
                    group_limit=1,
                    bin_offset=3,
                    bin_limit=4,
                )
                segment = _segment(xyz, last=193)
                if dt == 2:
                    segment.update(velocity_path=vel.name, velocity_unit="angstrom/ps")
                    spec["options"].pop("displacement_bound_angstrom")
                    spec["options"].update(
                        velocity_source="reported",
                        sampling_interval_fs=dt,
                        mass_weighted=False,
                        kinetic_degrees_of_freedom=6,
                    )
                _ok(
                    await _call(
                        client,
                        tmp_path,
                        "ingest",
                        execute=True,
                        store_path=spec["store_path"],
                        segments=[segment],
                    )
                )
                preview = _ok(await _call(client, tmp_path, **spec))
                spec.update(destination=f"report-{dt}")
                dest = tmp_path / spec["destination"]
                if dt == 1:
                    assert (await _call(client, tmp_path, **spec))["status"] != "ok"
                    for changed in (
                        dict(expected_evidence_sha256="0" * 64),
                        dict(options=spec["options"] | dict(sampling_interval_fs=2)),
                    ):
                        assert (await _call(client, tmp_path, execute=True, **(spec | changed)))[
                            "status"
                        ] != "ok"
                    assert not dest.exists()
                result = _ok(
                    await _call(
                        client,
                        tmp_path,
                        execute=True,
                        expected_evidence_sha256=preview["evidence_sha256"],
                        **spec,
                    )
                )
                assert (
                    result["spectrum"] == preview["spectrum"] and "complete_spectrum" not in result
                )
                assert result["files_written"] and result["access"] == "write"
                assert (await _call(client, tmp_path, execute=True, **spec))["status"] != "ok"
                manifest = Path(result["manifest_path"]).read_bytes()
                assert hashlib.sha256(manifest).hexdigest() == result["manifest_sha256"]
                receipts.append(
                    dict(
                        label=f"dt-{dt}",
                        manifest_path=result["manifest_path"],
                        manifest_sha256=result["manifest_sha256"],
                    )
                )
                metadata = json.loads(manifest)
                assert metadata["group_labels"] == ["H", "O"]
                assert metadata["frequency_bins"] == 33 and metadata["lag_bins"] == 64
                for name, digest in metadata["file_sha256"].items():
                    assert hashlib.sha256((dest / name).read_bytes()).hexdigest() == digest
                archive = json.loads((dest / "analysis.json").read_bytes())["result"]
                spectrum = archive["spectrum"]
                assert spectrum["complete_blocks"] == 3
                assert spectrum["nyquist_thz"] == 500 / dt
                assert spectrum["frequency_bin_width_thz"] == 1000 / (64 * dt)
                if dt == 2:
                    assert spectrum["power_integral_unit"] == "(angstrom/fs)^2"
                    assert spectrum["unnormalized_power_integral"] == pytest.approx(
                        (0.04**2 + 0.005**2) / 2
                    )
                else:
                    assert spectrum["power_integral_unit"].startswith("amu")
                with (dest / "velocity-power.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                density = np.array([float(row["density_per_thz"]) for row in rows])
                np.testing.assert_allclose(
                    density,
                    [float(row["group_0_per_thz"]) + float(row["group_1_per_thz"]) for row in rows],
                    atol=1e-14,
                )
                grid = np.array(spectrum["frequencies_thz"])
                expectations.append(
                    (grid, density, density[(grid >= 44) & (grid < 100)].sum() * grid[1])
                )
                peak = rows[int(np.argmax(density))]
                assert float(peak["frequency_thz"]) == 62.5
                assert float(peak["wavenumber_cm_inverse"]) == pytest.approx(62.5e12 / 29979245800)
                width = float(rows[1]["wavenumber_cm_inverse"])
                assert sum(
                    float(row["density_per_cm_inverse"]) for row in rows
                ) * width == pytest.approx(1)
                assert result["spectrum"]["density_per_thz"]["items"] == pytest.approx(density[3:7])
                assert result["spectrum"]["groups"]["items"][0]["label"] == "O"
                for stem, x, y in (
                    ("velocity-power", "frequencies_thz", "density_per_thz"),
                    ("vacf", "lags_fs", "normalized_vacf"),
                ):
                    plot = json.loads((dest / f"{stem}.plot.json").read_bytes())
                    pts = plot["datasets"][0]["points"]
                    np.testing.assert_allclose([p["x"] for p in pts], spectrum[x])
                    np.testing.assert_allclose([p["y"] for p in pts], spectrum[y])
                    assert (dest / f"{stem}.png").read_bytes().startswith(b"\x89PNG")

            for pattern in ("*.xyz", "*.db"):
                for file in tmp_path.glob(pattern):
                    file.unlink()
            settings = dict(reports=receipts, frequency_edges_thz=[0, 40, 44, 100, 250, 300])
            preview = _ok(await _call(client, tmp_path, "compare_vibrations", **settings))
            assert preview["access"] == "read_only" and "store_path" not in preview
            assert preview["jointly_observed_bands"] == [True, False, True, True, False]
            assert preview["common_upper_bound_thz"] == 250
            assert preview["reports"][0]["kinetic_temperature_k"] is None
            assert preview["reports"][1]["kinetic_temperature_k"] == pytest.approx(
                archive["kinetic_temperature_k"]
            )
            assert preview["reports"][1]["kinetic_temperature_k"] > 0
            assert {"velocity_source", "mass_weighted", "frequency_bin_width_thz"} <= set(
                preview["varying_settings"]
            )
            saved = _ok(
                await _call(
                    client,
                    tmp_path,
                    "compare_vibrations",
                    execute=True,
                    destination="overlay",
                    **settings,
                )
            )
            assert saved["reports"] == preview["reports"]
            overlay = json.loads((tmp_path / "overlay" / "velocity-power.plot.json").read_bytes())
            for i, (row, dataset, expected) in enumerate(
                zip(saved["reports"], overlay["datasets"], expectations, strict=True)
            ):
                assert row["normalization_bin_range_thz"] == [0, 500 / (i + 1)]
                assert (
                    row["bands"][1]["status"] == "no_bin_centers"
                    and row["bands"][1]["power_fraction"] is None
                )
                assert row["bands"][2]["power_fraction"] == pytest.approx(expected[2])
                np.testing.assert_allclose([p["x"] for p in dataset["points"]], expected[0])
                np.testing.assert_allclose([p["y"] for p in dataset["points"]], expected[1])
            assert saved["reports"][1]["bands"][-1]["power_fraction"] is None
            (tmp_path / "report-1" / "analysis.json").write_text("{}")
            refused = await _call(
                client,
                tmp_path,
                "compare_vibrations",
                execute=True,
                destination="changed",
                **settings,
            )
            assert refused["status"] != "ok" and not (tmp_path / "changed").exists()

    asyncio.run(invoke())


def test_velocity_archive_reads_measured_bytes_and_honors_combined_limit(tmp_path, monkeypatch):
    from chem_compute_md.aimd_vibration_compare import _read

    file = tmp_path / "analysis.json"
    data = b'{"x": 1}'
    file.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    requested = []
    original = Path.open

    def watch(path, mode):
        handle = original(path, mode)
        read = handle.read

        def measured(count):
            requested.append(count)
            return read(count)

        handle.read = measured
        return handle

    monkeypatch.setattr(Path, "open", watch)
    _, remaining = _read(file, digest, 64 * 1024**2)
    assert requested == [len(data) + 1]
    assert remaining == 64 * 1024**2 - len(data)
    assert _read(file, digest, len(data)) == ({"x": 1}, 0)
    with pytest.raises(ValueError, match="size limit"):
        _read(file, digest, len(data) - 1)
    assert requested == [len(data) + 1] * 2
    with pytest.raises(ValueError, match="digest mismatch"):
        _read(file, "0" * 64, len(data))
