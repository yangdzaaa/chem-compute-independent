"""One H-centered periodic triangle must satisfy all D-H-A criteria together."""

import asyncio
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from chem_compute_md.aimd_sampling_events import _contact_geometry
from chem_compute_md.hbond_dynamics import bond_present
from chem_compute_md.interface import _vectors, analyze_segments
from chem_compute_md.trajectory_state import json_state_numbers
from chem_compute_md.trajectory_stream import _identity
from packages.chem_compute_md.tests.test_aimd_mcp import _router

HB = dict(
    triples=[[3, 4, 5]],
    min_angle_deg=150,
    max_da_nm=0.32,
    max_dh_nm=0.12,
    dynamics_max_lag_frames=2,
)
OCCUPIED = np.array([False, True, True, False, True, False, True, False])
CELL = np.diag([0.74, 1.2, 1.2])


def _fixture(root):
    md = pytest.importorskip("mdtraj")
    top = root / "ions.gro"
    top.write_text(
        "contacts\n6\n    1ELE     AU    1   0.000   0.000   0.000\n"
        "    2MOL      C    2   0.100   0.100   0.100\n"
        "    2MOL      N    3   0.200   0.100   0.100\n"
        "    3DNR      O    4   0.100   0.500   0.300\n"
        "    3DNR      H    5   0.000   0.500   0.300\n"
        "    4ACC      O    6   0.395   0.500   0.300\n 0.74 1.2 1.2\n"
    )
    xyz = np.tile(md.load(str(top)).xyz, (len(OCCUPIED), 1, 1))
    xyz[OCCUPIED, 5, 0] = 0.56
    paths = []
    for i, indices in enumerate([np.arange(4), np.arange(3, 8)]):
        path = str(root / f"segment-{i}.trr")
        with md.open(path, "w") as writer:
            writer.write(
                xyz[indices],
                time=indices * 0.25,
                step=indices.astype(np.int32),
                box=np.tile(CELL, (len(indices), 1, 1)),
            )
        paths.append(path)
    return dict(
        paths=paths,
        topology=str(top),
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0, 0.25, 0.5],
        discard_ps=0,
        stride=1,
        block_frames=2,
        sampling_tick_ps=0.25,
        max_interval_ps=0.25,
        hbonds=HB,
    )


@pytest.mark.parametrize("shift", [-1, 0, 1])
def test_aimd_and_classical_use_same_images(shift):
    # With A at 0.395, H sees it at -0.345. D sees a different A image
    # just 0.295 away, but that image has angle zero rather than 180.
    event = SimpleNamespace(kind="hydrogen_bond", atoms=[0, 1, 2], minimum_dha_angle_deg=150)
    cell = CELL.copy()
    cell[1, 0] = 0.3
    for x, distance in [(0.395, 0.445), (0.56, 0.28)]:
        points = np.array([[0.1, 0, 0], [0, 0, 0], [x, 0, 0]])
        points[2] += shift * cell[1]
        source = dict(positions_angstrom=10 * points, cell_angstrom=10 * cell)
        length, angle_pass, _ = _contact_geometry(source, event, [True] * 3)
        assert length == pytest.approx(distance * 10) and angle_pass
        actual = bond_present(points[None], cell[None], event.atoms, HB, _vectors)
        assert actual[0] == (angle_pass and length <= 10 * HB["max_da_nm"])


def test_legacy_hydrogen_state_replayed_once(tmp_path):
    args = _fixture(tmp_path)
    result = analyze_segments(**args, detail="density")
    state = result["resume_state"]
    settings = {
        k: v for k, v in args.items() if k not in ("topology", "paths", "stride", "discard_ps")
    }
    before = [_identity(args["topology"]), 0, 1, None, settings, "hydrogen_residence_bounds_v2"]
    encoded = json.dumps(json_state_numbers(before), sort_keys=True).encode()
    state["config"] = hashlib.sha256(b"reduced_mic_v4:" + encoded).hexdigest()
    state.pop("state_sha256")
    state["state_sha256"] = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
    fresh = analyze_segments(**args, detail="density", resume_state=state)
    assert fresh["recovery"]["reason"] == "hydrogen_images_changed"
    assert fresh["new_frames"] == 8 and fresh["hydrogen_network"]["mean_edges"] == 0.5
    warm = analyze_segments(**args, detail="density", resume_state=fresh["resume_state"])
    assert warm["new_frames"] == 0


def test_hydrogen_network_stdio(tmp_path):
    args = _fixture(tmp_path)

    async def invoke():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})

            async def call(**updates):
                response = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(
                        server="md-analysis", tool="md_analysis_interface", arguments=args | updates
                    ),
                )
                data = response.structuredContent
                assert data["status"] == "ok", str(data)[:640]
                return data["result"]

            full = await call()
            assert full["hydrogen_network"]["edges_per_frame"] == OCCUPIED.astype(int).tolist()
            assert full["hydrogen_bonds"][0]["occupancy"] == 0.5
            prefix = await call(paths=args["paths"][:1], detail="density", chunk_frames=1)
            resumed = await call(
                detail="density", chunk_frames=2, resume_state=prefix["resume_state"]
            )
            assert resumed["duplicates_removed"] == 1
            network = resumed["hydrogen_network"]
            assert network["mean_edges"] == 0.5
            assert network["elapsed"]["mean_edges"] == pytest.approx(4 / 7)
            assert network["geometry"]["image_reference"] == "hydrogen"
            stream = resumed["hydrogen_residence"][0]
            assert stream["time_occupancy"] == pytest.approx(4 / 7)
            for field in ["continuous_survival", "intermittent_correlation", "occupied_origins"]:
                assert (
                    stream["lag_correlations"][field]
                    == full["hydrogen_bonds"][0]["dynamics"][field]
                )

    asyncio.run(invoke())
