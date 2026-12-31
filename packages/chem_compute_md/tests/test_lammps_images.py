"""Known image counters and unwrapped positions are measurements, not MIC estimates."""

import asyncio
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments
from packages.chem_compute_md.tests.test_aimd_mcp import _router
from packages.chem_compute_md.tests.test_lammps_periodic_restart import dump


def _args(root, frames):
    pytest.importorskip("mdtraj")
    top = root / "top.gro"
    top.write_text(
        "test\n3\n    1MET     AU    1   0.100   0.200   0.900\n    2MOL      C    2   0.200   0.200   1.100\n    3MOL      N    3   0.300   0.500   1.100\n2 2 2\n"
    )
    first, last = root / "a.dump", root / "b.dump"
    first.write_text("".join(frames[:5]))
    last.write_text("".join(frames[4:]))
    return dict(
        paths=[str(first), str(last)],
        topology=str(top),
        discard_ps=0,
        stride=1,
        block_frames=4,
        surface=[0],
        carbon=[1],
        nitrogen=[2],
        edges_nm=[0, 0.5],
        transport_fit_ps=[0.01, 0.03],
        expected_last_step=70,
        native=dict(
            engine="lammps_real",
            first_step=0,
            step_interval=10,
            dt=1,
            type_symbols=["Au", "C", "N"],
        ),
    )


def _tilted(columns):
    frames = []
    cells = []
    coords = []
    fractions = []
    for i in range(8):
        origin = np.array([-0.8 + 0.02 * i, 0.1, -0.4])
        cell = np.array([[2 + 0.05 * i, 0, 0], [0.6, 2, 0], [-0.2, 0.4, 2]])
        frac = np.array(
            [
                [0.1, 0.4, 0.45],
                [0.95 + 1.1 * i, 0.4 - 0.85 * i, 0.55],
                [1.01 + 1.1 * i, 0.4 - 0.85 * i, 0.55],
            ]
        )
        xyz = origin + frac @ cell
        images = np.floor(frac).astype(int)
        wrapped = origin + (frac - images) @ cell
        fields = dict(zip(["x", "y", "z"], (wrapped * 10).T, strict=True))
        fields.update(zip(["xs", "ys", "zs"], (frac - images).T, strict=True))
        fields.update(zip(["xu", "yu", "zu"], (xyz * 10).T, strict=True))
        fields.update(zip(["xsu", "ysu", "zsu"], frac.T, strict=True))
        fields.update(zip(["ix", "iy", "iz"], images.T, strict=True))
        rows = "".join(
            f"{j + 1} {j + 1} " + " ".join(str(fields[k][j]) for k in columns.split()) + "\n"
            for j in [2, 0, 1]
        )
        frames.append(
            f"ITEM: TIMESTEP\n{i * 10}\nITEM: NUMBER OF ATOMS\n3\n"
            "ITEM: BOX BOUNDS xy xz yz pp pp pp\n"
            f"{(origin[0] - 0.2) * 10} {(origin[0] + cell[0, 0] + 0.6) * 10} 6\n"
            "1 25 -2\n-4 16 4\n"
            f"ITEM: ATOMS id type {columns}\n" + rows
        )
        cells.append(cell)
        coords.append(xyz)
        fractions.append(frac)
    return frames, np.array(cells), np.array(coords), np.array(fractions)


@pytest.mark.parametrize(
    "columns",
    ["xu yu zu", "xsu ysu zsu", "x y z ix iy iz", "xs ys zs ix iy iz", "x y z xu yu zu ix iy iz"],
)
def test_variable_tilted_cell_and_molecule(tmp_path, columns):
    frames, cells, lab, frac = _tilted(columns)
    args = _args(tmp_path, frames)
    result = analyze_segments(
        **args, molecules=[dict(bonds=[[1, 2]], masses_da=[12, 14])], extract=list(range(8))
    )
    assert result["duplicates_removed"] == 1
    assert result["lammps_coordinates"]["displacement"] == "explicit"
    np.testing.assert_allclose([f["whole_xyz_nm"] for f in result["snapshots"]], lab, atol=1e-12)
    centers = np.average(lab[:, 1:], axis=1, weights=[12, 14])
    np.testing.assert_allclose(result["molecules"][0]["com_nm"], centers, atol=1e-12)
    step = np.diff(frac, axis=0) @ cells[1:]
    nonaffine = np.concatenate([np.zeros_like(lab[:1]), np.cumsum(step, axis=0)])
    for key, delta in (("lab", lab - lab[0]), ("nonaffine", nonaffine)):
        expected = (delta[:, 1:] ** 2).sum(axis=2).mean(axis=1)
        np.testing.assert_allclose(result[key + "_msd_nm2"], expected, atol=1e-12)
        center = np.average(delta[:, 1:], axis=1, weights=[12, 14])
        np.testing.assert_allclose(
            result["molecules"][0][key + "_msd_nm2"], (center**2).sum(axis=1), atol=1e-12
        )


def test_ordinary_wrap_and_conflicting_image_overlap(tmp_path):
    args = _args(tmp_path, [dump(i * 10, (19 + 2 * i) % 20) for i in range(8)])
    result = analyze_segments(**args)
    assert result["lammps_coordinates"]["displacement"] == "minimum_image"
    assert result["lab_msd_nm2"][-1] == pytest.approx(1.4**2 / 2)
    frames = _tilted("x y z ix iy iz")[0]
    args = _args(tmp_path, frames)
    rows = frames[4].splitlines()
    fields = rows[-1].split()
    fields[-3] = str(int(fields[-3]) + 1)
    rows[-1] = " ".join(fields)
    Path(args["paths"][-1]).write_text("\n".join(rows) + "\n" + "".join(frames[5:]))
    with pytest.raises(ValueError, match="conflicting LAMMPS restart unwrapped"):
        analyze_segments(**args)


def test_explicit_path_and_legacy_profile_stdio(tmp_path):
    args = _args(tmp_path, [dump(i * 10, 2 + i * 19, columns="xu yu zu") for i in range(8)])
    legacy = tmp_path / "legacy.json"
    legacy.write_bytes(
        (Path(__file__).parent / "fixtures/legacy_lammps_xu_profile.json").read_bytes()
    )
    old = json.loads(legacy.read_text())["replicas"][0]["transport"]["C"][0]
    assert old["lateral_msd_nm2"][3] == pytest.approx(0.09)
    selection = dict(marker="C", layer_nm=[0, 0.5], cohort="survivors")

    async def invoke():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})

            async def call(options, error=False):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(
                        server="md-analysis",
                        tool="md_analysis_interface",
                        arguments=dict(project_root=str(tmp_path), **options),
                    ),
                )
                data = reply.structuredContent
                if error:
                    assert data["status"] == "error" and "legacy LAMMPS MSD" in str(data), str(
                        data
                    )[:800]
                    return None
                assert data["status"] == "ok", str(data)[:800]
                return data["result"]

            result = await call(
                dict(
                    **args,
                    msd_comparison=selection,
                    execute=True,
                    profile_report=dict(label="Current", destination="report"),
                )
            )
            assert result["lab_msd_nm2"][3] == pytest.approx(16.245)
            assert result["nonaffine_msd_nm2"][3] == pytest.approx(16.245)
            layer = result["transport"]["C"][0]
            assert layer["lateral_msd_nm2"][3] == pytest.approx(32.49)
            assert result["duplicates_removed"] == 1
            current = result["profile_report"]["conditions"][0]
            for path in [*args["paths"], args["topology"]]:
                Path(path).unlink()
            entry = dict(
                label="Reopened", path="report/profile-0.json", sha256=current["profile_sha256"]
            )
            replay = await call(dict(saved_profiles=[entry], msd_comparison=selection))
            curve = replay["profile_report"]["conditions"][0]["msd_comparison"]["replicas"][0]
            assert curve["msd_nm2"] == pytest.approx([0, 3.61, 14.44, 32.49])
            prior = dict(
                label="Legacy",
                path=legacy.name,
                sha256=hashlib.sha256(legacy.read_bytes()).hexdigest(),
            )
            await call(dict(saved_profiles=[prior], msd_comparison=selection), error=True)
            densities = await call(dict(saved_profiles=[prior]))
            assert (
                densities["profile_report"]["conditions"][0]["C"]["mol_L"] == current["C"]["mol_L"]
            )

    asyncio.run(invoke())


def test_images_preserve_multiple_crossings_across_selection_and_stride(tmp_path):
    args = _args(tmp_path, [dump(i * 10, 2 + 19 * i, columns="xu yu zu") for i in range(8)])
    args.update(stride=2, block_frames=2, discard_ps=0.01, extract=list(range(4)))
    args.pop("transport_fit_ps")
    result = analyze_segments(**args)
    assert [f["step"] for f in result["snapshots"]] == [10, 30, 50, 70]
    assert result["lab_msd_nm2"] == pytest.approx([(3.8 * i) ** 2 / 2 for i in range(4)])


def test_mixed_image_conflict_not_reconciled_by_mic(tmp_path):
    frames = _tilted("x y z xu yu zu ix iy iz")[0]
    lines = frames[1].splitlines()
    fields = lines[-1].split()
    fields[-3] = str(int(fields[-3]) + 1)
    lines[-1] = " ".join(fields)
    frames[1] = "\n".join(lines) + "\n"
    with pytest.raises(ValueError, match="disagree with explicit"):
        analyze_segments(**_args(tmp_path, frames))
