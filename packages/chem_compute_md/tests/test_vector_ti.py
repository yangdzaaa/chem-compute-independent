"""Conservative two-coordinate free energy on different native lambda paths."""

import asyncio
import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.free_energy import estimate_gromacs_dhdl
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router

TOOL = "md_analysis_free_energy"


def _potential(c, v):
    return c * c + 3 * c * v + 2 * v * v + 4 * c - v


def _fixture(root, path=None, sign=-1):
    req = skill_example("chem-md-real-compute-runbook", TOOL, case="gromacs_vector_ti")
    if path is not None:
        req["gromacs_lambda_states"] = path
        req["gromacs_dhdl_windows"] = [
            dict(path=f"s{i}.xvg", state_index=i) for i in reversed(range(len(path)))
        ]
    for row in req["gromacs_dhdl_windows"]:
        state = row["state_index"]
        c, v = req["gromacs_lambda_states"][state]
        labels = [f"coul-lambda = {c}", f"vdw-lambda = {v}"]
        if state % 2:
            labels.reverse()
        lines = [
            '@ xaxis label "Time (ps)"',
            r'@ yaxis label "dH/d\xl\f{} (kJ/mol)"',
            f'@ subtitle "T = 300 (K) state {state}: (coul-lambda, vdw-lambda) = ({c}, {v})"',
            '@ s0 legend "Potential Energy (kJ/mol)"',
            *(rf'@ s{i} legend "dH/d\xl\f{{}} {label}"' for i, label in enumerate(labels, 1)),
        ]
        # Piecewise linear, paired perturbations of zero time mean.
        # Each component's block means differ from the true gradient by +/-2.
        for t in range(9):
            noise = (t - 4) * (-1) ** state
            values = [2 * c + 3 * v + 4 + noise, 3 * c + 4 * v - 1 + sign * noise]
            if state % 2:
                values.reverse()
            lines.append(" ".join(map(str, [t, 100 + t, *values])))
        row["path"] = str(root / row["path"])
        Path(row["path"]).write_text("\n".join(lines) + "\n")
    return req


@pytest.mark.parametrize(
    "path",
    [
        [(0, 0), (1, 0), (1, 1)],
        [(1, 1), (1, 0), (0, 0)],
        [(0, 0), (0, 1), (1, 1)],
        [(0, 0), (0.5, 0.5), (1, 1)],
        [(0, 0), (0.75, 0.25), (0.25, 0.75), (1, 1)],
    ],
)
def test_vector_integral_follows_native_order(tmp_path, path):
    req = _fixture(tmp_path, path)
    result = estimate_gromacs_dhdl(req)
    assert result["delta_kj_mol"] == pytest.approx(_potential(*path[-1]) - _potential(*path[0]))
    stats = result["uncertainty"]
    assert stats["active_components"] == ["coul-lambda", "vdw-lambda"]
    expected = np.diff([_potential(*pair) for pair in path])
    assert [s["delta_kj_mol"] for s in stats["segments"]] == pytest.approx(expected)
    assert result["gromacs_dhdl"]["windows"][1]["derivative_columns"] == {
        "coul-lambda": 3,
        "vdw-lambda": 2,
    }
    req.pop("blocks")
    raw = estimate_gromacs_dhdl(req)
    assert raw["delta_kj_mol"] == result["delta_kj_mol"]
    assert raw["uncertainty"]["ci95_kj_mol"] is None


def test_constant_coordinate_needs_no_invented_derivative(tmp_path):
    args = _fixture(tmp_path, [(0, 0), (1, 0)])
    for w in args["gromacs_dhdl_windows"]:
        file = Path(w["path"])
        file.write_text(file.read_text().replace(r"dH/d\xl\f{} vdw-lambda = 0", "Pressure"))
    result = estimate_gromacs_dhdl(args)
    assert result["delta_kj_mol"] == 5
    assert result["uncertainty"]["active_components"] == ["coul-lambda"]


def test_paired_corner_gradient_blocks(tmp_path):
    anti = estimate_gromacs_dhdl(_fixture(tmp_path))["uncertainty"]
    # Endpoints each contribute SEM 1. Opposite gradient fluctuations
    # at the corner cancel before computing the two block estimates.
    corner = anti["windows"][1]
    assert [c["sem_kj_mol"] for c in corner["components"].values()] == [2, 2]
    assert corner["weighted_block_contributions_kj_mol"] == [4, 4]
    assert anti["sem_kj_mol"] == pytest.approx(math.sqrt(2))
    same = estimate_gromacs_dhdl(_fixture(tmp_path, sign=1))["uncertainty"]
    assert same["sem_kj_mol"] == pytest.approx(math.sqrt(6))


@pytest.mark.parametrize("change", ["missing", "wrong", "duplicate", "manual"])
def test_no_vector_gradient_guess(tmp_path, change):
    req = _fixture(tmp_path)
    row = req["gromacs_dhdl_windows"][0]
    file = Path(row["path"])
    text = file.read_text()
    if change == "missing":
        text = text.replace("vdw-lambda = 1", "fep-lambda = 1")
    elif change == "wrong":
        text = text.replace("vdw-lambda = 1", "vdw-lambda = 0")
    elif change == "duplicate":
        text = text.replace("Potential Energy (kJ/mol)", "dH/dlambda vdw-lambda = 1")
    else:
        row["dudlambda_column"] = 2
    file.write_text(text)
    with pytest.raises(ValueError, match=r"derivative|dudlambda_column"):
        estimate_gromacs_dhdl(req)


def test_vector_ti_stdio(tmp_path):
    args = _fixture(tmp_path)

    async def run():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})
            reply = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool=TOOL,
                    arguments=dict(
                        **args,
                        execute=True,
                        project_root=str(tmp_path),
                        dhdl_report=dict(destination="review", compact=True),
                    ),
                ),
            )
            payload = reply.structuredContent
            assert payload["status"] == "ok", str(payload)[:900]
            return payload["result"]

    result = asyncio.run(run())
    assert result["delta_kj_mol"] == 9
    output = tmp_path / "review"
    with (output / "path-segments.csv").open() as stream:
        edges = list(csv.DictReader(stream))
    assert [float(row["delta_coul-lambda_kj_mol"]) for row in edges] == [5, 0]
    assert [float(row["delta_vdw-lambda_kj_mol"]) for row in edges] == [0, 4]
    plot = json.loads((output / "dhdl.plot.json").read_text())
    series = {
        s["label"]: [(p["x"], p["y"], p["error"]) for p in s["points"]] for s in plot["datasets"]
    }
    assert series["coul-lambda"] == [(0, 4, 2), (1, 6, 2), (2, 9, 2)]
    assert series["vdw-lambda"] == [(0, -1, 2), (1, 2, 2), (2, 6, 2)]
