"""One alchemical window may span several complete, partially overlapping XVG files."""

import asyncio
import hashlib
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.free_energy import R_KJ_MOL_K, estimate_gromacs_dhdl
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router
from packages.chem_compute_md.tests.test_gromacs_dhdl import _write

TOOL = "md_analysis_free_energy"


def _fixture(tmp_path):
    args = skill_example("chem-md-real-compute-runbook", TOOL, case="gromacs_dhdl_restart")
    states = args["gromacs_lambda_states"]
    potentials = []
    for window in args["gromacs_dhdl_windows"]:
        index = window["state_index"]
        x = np.random.default_rng(index).normal(index / 2, 1, 8)
        values = (x - np.array(states)) ** 2 / 2 + np.arange(3)[:, None]
        potentials.append(values)
        pieces = [window, *window.get("continuations", [])]
        spans = [(0, 4), (2, 5), (1, 8)] if not index else [(0, 8)]
        for part, (a, b) in zip(pieces, spans, strict=True):
            path = tmp_path / part["path"]
            part["path"] = str(path)
            _write(path, index, states, values[:, a:b], times=range(a, b))
            lines = []
            for line in path.read_text().splitlines():
                if not line.startswith("@"):
                    fields = line.split()
                    t = int(fields[0])
                    fields[2] = str(index + 1 + t)
                    if part.get("time_unit") == "fs":
                        fields[0] = str(t * 1000)
                    line = " ".join(fields)
                elif part.get("time_unit") == "fs":
                    line = line.replace("Time (ps)", "Time (fs)")
                lines.append(line)
            path.write_text("\n".join(lines) + "\n")
    return args, potentials


def test_dhdl_native_restart_stdio(tmp_path):
    pymbar = pytest.importorskip("pymbar")
    args, values = _fixture(tmp_path)
    first = args["gromacs_dhdl_windows"][0]
    pieces = [first, *first["continuations"]]
    for item in pieces:
        item["expected_sha256"] = hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()

    async def invoke():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})

            async def call(options, expected_status="ok"):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=TOOL, arguments=options),
                )
                payload = reply.structuredContent
                assert payload["status"] == expected_status, str(payload)[:1300]
                return payload["result"]

            result = await call(args)
            bar = await call(args | dict(method="bar"))
            ti = await call(
                {
                    k: v
                    for k, v in (args | dict(method="ti")).items()
                    if k != "include_sample_indices"
                }
            )
            pieces[1]["expected_sha256"] = "b" * 64
            bad = await call(args, "blocked")
            assert "SHA-256 differs" in bad["diagnostic"]
            return result, bar, ti

    result, bar, ti = asyncio.run(invoke())
    source = result["gromacs_dhdl"]["windows"][0]
    assert len(result["gromacs_dhdl"]["windows"]) == 3
    assert source["joined_rows"] == 8 and source["sample_count"] == 6
    assert source["overlap_rows_removed"] == 6 and source["checkpoint_chain_verified"] is False
    parts = source["segments"]
    assert [r["time_unit"] for r in parts] == ["ps", "fs", "ps"]
    assert [r["selected_xvg_rows"] for r in parts] == [[1, 2, 3], [2], [4, 5]]
    assert [r["first_joined_row"] for r in parts] == [0, 4, 5]
    for row in parts:
        assert "file_identity" not in row
        assert row["sha256"] == hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest()
    # Compare to the original unsegmented potential tables, not to parsed XVGs.
    scale = 300 * R_KJ_MOL_K
    samples = [x[:, 1:7] for x in values]
    expected = pymbar.MBAR(
        np.concatenate(samples, axis=1) / scale, [6, 6, 6]
    ).compute_free_energy_differences()
    np.testing.assert_allclose(
        result["free_energy_differences_kj_mol"], expected["Delta_f"] * scale, atol=1e-8
    )
    np.testing.assert_allclose(
        result["uncertainty_kj_mol"], expected["dDelta_f"] * scale, atol=1e-8
    )
    for i, pair in enumerate(bar["pairs"]):
        ref = pymbar.other_estimators.bar(
            (samples[i][i + 1] - samples[i][i]) / scale,
            (samples[i + 1][i] - samples[i + 1][i + 1]) / scale,
        )
        assert pair["delta_kj_mol"] == pytest.approx(ref["Delta_f"] * scale)
    assert ti["delta_kj_mol"] == pytest.approx(5.5)


@pytest.mark.parametrize(
    "case,why",
    [
        ("gap", "max_sample_gap_ps"),
        ("overlap", "conflicting"),
        ("layout", "legends"),
        ("reset", "no new"),
        ("units", "time axis"),
        ("window", "subtitle"),
        ("limit", "max_sample_gap_ps"),
    ],
)
def test_segment_integrity_before_time_crop(tmp_path, case, why):
    args, _ = _fixture(tmp_path)
    first = args["gromacs_dhdl_windows"][0]
    first["time_range_ps"] = [1, 2]
    middle, last = first["continuations"]
    path = Path(last["path"])
    lines = path.read_text().splitlines()
    if case == "gap":
        del lines[-2]
    elif case == "overlap":
        lines[-4] = lines[-4].rsplit(" ", 1)[0] + " 888"
    elif case == "layout":
        lines = [line.replace("Potential Energy", "Total Energy") for line in lines]
    elif case == "reset":
        lines = lines[:-3]
    elif case == "units":
        middle["time_unit"] = "ps"
    elif case == "window":
        last["path"] = args["gromacs_dhdl_windows"][1]["path"]
    else:
        first.pop("max_sample_gap_ps")
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match=why):
        estimate_gromacs_dhdl(args)


def test_continuation_cannot_be_repackaged_as_replica(tmp_path):
    args, values = _fixture(tmp_path)
    windows = args["gromacs_dhdl_windows"]
    windows[0]["replica_id"] = "first"
    windows.append(
        dict(state_index=0, replica_id="other", path=windows[0]["continuations"][1]["path"])
    )
    with pytest.raises(ValueError, match="distinct source"):
        estimate_gromacs_dhdl(args)
    copy = tmp_path / "copy.xvg"
    _write(
        copy,
        0,
        args["gromacs_lambda_states"],
        values[0][:, 2:5],
        targets=[2, 0, 1],
        times=[11, 12, 13],
    )
    windows[-1]["path"] = str(copy)
    with pytest.raises(ValueError, match="reused nonconstant"):
        estimate_gromacs_dhdl(args)
