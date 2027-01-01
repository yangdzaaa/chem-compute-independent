"""Use named tracer and drift groups without confusing atom motion and COM."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments
from packages.chem_compute_md.tests.test_bulk_msd import TOOL, _water
from packages.chem_compute_md.tests.test_lammps_images import _tilted
from packages.chem_compute_md.tests.test_native_msd import _bulk


def test_lammps_tracer_relative_to_slab(tmp_path):
    frames, _, lab, _ = _tilted("xsu ysu zsu")
    args = _bulk(tmp_path, frames)
    args["msd_directional"] = dict(
        mobile_atoms=dict(element="C", residue_name="MOL"),
        drift_atoms=dict(residue_name="MET", atom_name="AU"),
    )
    result = analyze_segments(**args)
    block = result["block_msd"]
    assert block["lammps_ids"] == [2]
    assert block["drift_site_summary"][0]["residue_name"] == "MET"
    delta = (lab[:, 1] - lab[:, 0]).reshape(2, 4, 3)
    expected = [np.mean(np.sum((delta[:, k:] - delta[:, :-k]) ** 2, axis=2)) for k in range(1, 4)]
    np.testing.assert_allclose(block["directional"]["lab"]["total"]["msd_nm2"], expected)
    args["msd_directional"]["drift_atoms"] = dict(element="C")
    with pytest.raises(ValueError, match="disjoint"):
        analyze_segments(**args)


def test_router_motion_selector_roundtrip(tmp_path, monkeypatch):
    _water(tmp_path, 0.0625, ["a.trr", "b.trr"])
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    def invoke(**options):
        response = chem_compute_call_tool(dict(server="md-analysis", tool=TOOL, arguments=options))
        assert response["status"] == "ok", str(response)[:700]
        return response["result"]

    base = dict(
        detail="msd",
        topology=str(tmp_path / "water.gro"),
        paths=[str(tmp_path / x) for x in ["a.trr", "b.trr"]],
        discard_ps=0,
        stride=2,
        block_frames=5,
        msd_block_max_lag_frames=3,
        chunk_frames=7,
    )
    h = dict(element="H", residue_name="HOH", expected_count=2)
    o = dict(atom_name="O", residue_name="HOH", expected_count=1)
    selection = dict(mobile_atoms=h, drift_atoms=o)
    compact = invoke(
        **base,
        msd_directional=selection,
        response_detail="compact",
        project_root=str(tmp_path),
        execute=True,
        profile_report=dict(destination="motion", label="Rotation"),
    )
    block = compact["block_msd"]
    assert "mobile_atom_indices" not in block
    assert "drift_reference_atom_indices" not in block["directional"]
    assert block["resolved_groups"]["mobile_atoms"]["first_indices"] == [1, 2]
    assert block["resolved_groups"]["drift_atoms"]["first_indices"] == [0]
    saved = compact["profile_report"]["conditions"][0]
    assert "do not subtract drift" in compact["limitations"]
    assert saved["msd_comparison"]["observable"] == "atom_relative_msd"
    assert saved["msd_comparison"]["drift_reference_count"] == 1
    title = json.loads((tmp_path / "motion/msd-0.plot.json").read_text())["title"]
    assert "relative to atom 0" in title
    with (tmp_path / "motion/msd.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows and all(row["drift_reference_first_indices"] == "0" for row in rows)
    member = saved["msd_comparison"]["replicas"][0]
    assert "mobile_atom_indices" not in member
    # H1 flips in x; H2 flips in both x and y relative to the translating oxygen.
    expected = 0.5 * (2 * (2 * 0.09375) ** 2 + (2 * 0.0234375) ** 2)
    assert member["msd_nm2"] == pytest.approx([expected, 0, expected])
    full = invoke(
        **base,
        msd_directional=dict(mobile_atoms=[1, 2], drift_atoms=[0]),
        resume_state=compact["resume_state"],
    )
    assert full["new_frames"] == 0
    assert full["msd_comparison"]["msd_nm2"] == pytest.approx(member["msd_nm2"])
    for path in [*tmp_path.glob("*.trr"), tmp_path / "water.gro"]:
        path.unlink()
    replay = invoke(
        project_root=str(tmp_path),
        response_detail="full",
        saved_profiles=[
            dict(label="Rotation", path="motion/profile-0.json", sha256=saved["profile_sha256"])
        ],
    )
    motion = replay["profile_report"]["conditions"][0]["msd_comparison"]
    assert motion["mobile_atom_indices"] == [1, 2]
    assert motion["replicas"][0]["drift_reference_atom_indices"] == [0]
    assert motion["msd_nm2"] == pytest.approx(member["msd_nm2"])


def test_missing_xdr_topology_is_actionable_without_requiring_one_for_embedded_data(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    from mcp_schemas import validate_mcp_arguments
    from servers.md_analysis import tools

    schema = next(tool.input_schema for tool in tools() if tool.name == TOOL)
    args = dict(
        detail="msd", paths=["production.xtc"], discard_ps=0, stride=1, block_frames=5,
        msd_block_max_lag_frames=3, msd_directional=dict(mobile_atoms=[0, 3]),
    )
    assert validate_mcp_arguments(schema, args) == ["arguments.topology is required"]
    assert validate_mcp_arguments(schema, args | dict(topology_symbols=["O", "H", "H"] * 2)) == [
        "arguments.topology is required"
    ]
    assert not validate_mcp_arguments(schema, args | dict(topology="input.gro"))
    assert not validate_mcp_arguments(schema, args | dict(
        paths=["sample.xyz"], aimd=dict(first_step=0, step_interval=1, frame_interval_fs=1),
    ))
    assert not validate_mcp_arguments(schema, args | dict(
        paths=["sample.dump"], native=dict(
            engine="lammps_real", order_from_dump=True, dt=1, step_interval=1, first_step=0,
        ),
    ))
