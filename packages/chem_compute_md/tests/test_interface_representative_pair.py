"""Use observed, identity-preserving pairs rather than a mean atomic structure."""

import numpy as np
import pytest
from ase import Atoms
from ase.io import write
from chem_compute_md.interface import analyze_segments


def example(tmp_path):
    path = tmp_path / "mixture.extxyz"
    frames = []
    for i, z in enumerate([3.0, 2.8, 4.0, 3.1, 8.0, 8.5]):
        # Both the bridge and first guest cross the a boundary.
        a = Atoms(
            "MgOMgCNCOK",
            positions=[
                [9.5, 3, 1],
                [0.5, 3, 1],
                [9.5, 4, 1],
                [9.9, 3, z],
                [0.9, 3, z],
                [2, 4, z],
                [3, 4, z],
                [7, 3, 4],
            ],
            cell=[10.0, 12.0, 18.0],
            pbc=True,
            info={"aimd_step": 5 * i},
        )
        a.set_array("atom_id", np.arange(101, 109))
        frames.append(a)
    write(path, frames)
    pair = dict(
        site_id="ledge",
        max_distance_nm=0.4,
        substrate_indices=[0, 1, 2],
        adsorbate_molecules=[0, 1],
        environment_molecules=[2],
        elements=frames[0].get_chemical_symbols(),
    )
    return dict(
        paths=[str(path)],
        topology=str(path),
        discard_ps=0,
        stride=1,
        surface=[0, 1, 2],
        carbon=[3, 5],
        nitrogen=[4],
        block_frames=2,
        edges_nm=[0, 0.8],
        aimd=dict(first_step=0, step_interval=5, frame_interval_fs=2),
        molecules=[
            dict(bonds=[[3, 4]], masses_da=[12, 14]),
            dict(bonds=[[5, 6]], masses_da=[12, 16]),
            dict(atom_index=7, masses_da=[39]),
        ],
        seed=73,
        extract=[5, 3, 2, 1, 0, 4],
        site_tracking=dict(
            expected_atom_names=pair["elements"].copy(),
            expected_ids=list(range(101, 109)),
            binding_index=3,
            axis_index=4,
            sites=[
                dict(
                    site_id="ledge",
                    binding_indices=[0, 1],
                    frame_indices=[0, 1, 2],
                    outward_hint=[0, 0, 1],
                )
            ],
            representative_pair=pair,
        ),
    )


def test_uses_real_frame_preserves_coadsorbate_and_identical_environment(tmp_path):
    args = example(tmp_path)
    pair = analyze_segments(**args)["representative_pair"]
    assert pair["status"] == "selected"
    assert pair["seed"] == 73
    assert pair["step"] == 15 and pair["time_ps"] == pytest.approx(0.006)
    assert pair["source_frame"] == pair["joined_frame"] == 3
    assert pair["eligible_frame_count"] == 4 and pair["selected_frame_count"] == 6
    assert pair["element_evidence"] == "embedded_elements"
    assert pair["guest_rmsd_to_mean_nm"] == pytest.approx(0.0125)
    assert not pair["scientific_qualification_passed"] and not pair["omitted_source_indices"]
    a, b = pair["bare"], pair["adsorbed"]
    assert a["source_indices"] == [0, 1, 2, 7]
    assert a["positions_angstrom"] == b["positions_angstrom"][:4]
    assert a["cell_angstrom"] == b["cell_angstrom"]
    assert b["source_ids"] == [101, 102, 103, 108, 104, 105, 106, 107]
    assert b["symbols"] == ["Mg", "O", "Mg", "K", "C", "N", "C", "O"]
    np.testing.assert_allclose(b["positions_angstrom"][4:6], [[9.9, 3, 3.1], [10.9, 3, 3.1]])
    assert b["source_indices"][pair["binding_output_index"]] == 3
    assert analyze_segments(**(args | dict(extract=list(range(6)))))["representative_pair"] == pair


def test_no_qualifying_site_does_not_substitute_a_frame(tmp_path):
    args = example(tmp_path)
    args["site_tracking"]["representative_pair"]["max_distance_nm"] = 0.01
    result = analyze_segments(**args)
    pair = result["representative_pair"]
    assert pair["status"] == "no_matching_frame" and "adsorbed" not in pair
    assert len(result["snapshots"]) == 6


def test_pose_screen_distinguishes_image_clashes_from_intact_bonds(tmp_path):
    from ase.io import read

    args = example(tmp_path)
    path = args["paths"][0]
    frames = read(path, index=":")
    for atoms in frames:
        # C is near the right edge. An environment atom in its next image
        # is closer than even the wrapped C-N bond (which must be excluded).
        atoms.positions[7] = atoms.positions[3] - [9.8, 0, 0]
    write(path, frames)
    assert analyze_segments(**args)["representative_pair"]["status"] == "selected"
    spec = args["site_tracking"]["representative_pair"]
    spec["min_contact_nm"] = 0.11
    screened = analyze_segments(**args)
    assert screened["representative_pair"]["status"] == "no_matching_frame"
    screen = next(s for s in screened["snapshots"] if s["joined_frame"] == 3)
    clash = screen["site_tracking"]["pair_screen"]
    assert clash["reason"] == "contact"
    assert clash["source_indices"] == [3, 7] and clash["source_ids"] == [104, 108]
    assert clash["periodic_shift"] == [1, 0, 0]
    assert clash["distance_nm"] == pytest.approx(0.02)
    spec["environment_molecules"] = []
    clean = analyze_segments(**args)["representative_pair"]
    assert clean["eligible_frame_count"] == 4 and clean["omitted_source_indices"] == [7]


def test_contact_uses_original_cell_shift_in_skew_boxes_including_self_images():
    from chem_compute_md.site_tracking import _pose_contact

    cell = np.array([[1.0, 0, 0], [3.0, 0.6, 0], [0, 0, 1.0]])
    xyz = np.array([[0.0, 0.58, 0.0], [0.0, 0.01, 0.0]])
    frame = dict(cell_nm=cell, xyz_nm=xyz, whole_xyz_nm=xyz)
    witness = _pose_contact(frame, [0], {1: 0}, [7, 11], 0.1)
    assert witness["periodic_shift"] == [3, -1, 0]
    assert witness["distance_nm"] == pytest.approx(0.03)
    assert _pose_contact(frame, [], {1: 0}, [7, 11], 0.58) is None
    image = _pose_contact(frame, [], {1: 0}, [7, 11], 0.62)
    assert image["source_ids"] == [11, 11]
    assert np.linalg.norm(image["periodic_shift"] @ cell) == pytest.approx(0.6)


def test_pose_screen_localizes_wrong_site_tie_and_repeated_local_pose(tmp_path):
    from ase.io import read

    args = example(tmp_path)
    path = args["paths"][0]
    frames = read(path, index=":")
    frames[1].positions[:] = frames[0].positions
    frames[1].translate([2.0, 1.0, 0])
    frames[1].rotate(50, "z", rotate_cell=True)
    frames[2].positions[3, 0] = 0.5
    frames[3].positions[3, 0] = 0.25
    write(path, frames)
    request = args["site_tracking"]
    request["sites"].append(dict(site_id="other", binding_indices=[1]))
    request["representative_pair"]["duplicate_rmsd_nm"] = 1e-6
    run = analyze_segments(**args)
    pair = run["representative_pair"]
    assert pair["eligible_frame_count"] == 1 and pair["joined_frame"] == 0
    rows = {s["joined_frame"]: s["site_tracking"]["pair_screen"] for s in run["snapshots"]}
    assert rows[1]["reason"] == "duplicate_pose" and rows[1]["duplicate_of"] == 0
    assert rows[2]["reason"] == "wrong_site"
    assert rows[3]["reason"] == "tied_sites"
    assert rows[4]["reason"] == "outside_distance"
    assert rows[0]["eligible"] is True
    del request["representative_pair"]["duplicate_rmsd_nm"]
    assert analyze_segments(**args)["representative_pair"]["eligible_frame_count"] == 2


def test_long_axis_follows_bonded_path_and_ambiguous_bond_is_rejected(tmp_path):
    from ase.io import read

    args = example(tmp_path)
    path = args["paths"][0]
    frames = read(path, index=":")
    # Each link is shorter than half the box, even though the end-to-end
    # displacement exceeds it. The direct minimum image would reverse z.
    for frame in frames:
        frame.positions[3:7] = frame.positions[3] + np.arange(4)[:, None] * [0, 0, 3.5]
        frame.wrap()
    write(path, frames)
    args["molecules"][:2] = [dict(bonds=[[3, 4], [4, 5], [5, 6]], masses_da=[12, 14, 12, 16])]
    tracking = args["site_tracking"]
    tracking["axis_index"] = 6
    tracking["representative_pair"].update(adsorbate_molecules=[0], environment_molecules=[1])
    r = analyze_segments(**args)
    pair = r["representative_pair"]
    assert pair["axis_cosine"] == pytest.approx(1)
    assert all(row["site_tracking"]["axis_source"] == "bonded_path" for row in r["snapshots"])
    assert all(row["site_tracking"]["axis_unit_vector"][2] > 0.999 for row in r["snapshots"])
    assert pair["guest_local_nm"][3][2] - pair["guest_local_nm"][0][2] == pytest.approx(1.05)
    frames[3].positions[4, 2] = frames[3].positions[3, 2] + 9
    write(path, frames)
    with pytest.raises(ValueError, match=r"bond.*step 15"):
        analyze_segments(**args)


def test_local_pose_invariant_to_tangential_motion_and_rotation(tmp_path):
    from ase.io import read

    args = example(tmp_path)
    ref = analyze_segments(**args)["representative_pair"]
    path = args["paths"][0]
    frames = read(path, index=":")
    for i, frame in enumerate(frames):
        frame.translate([i * 0.2, -i * 0.1, 0])
        frame.rotate(i * 60, "z", rotate_cell=True)
    write(path, frames)
    pair = analyze_segments(**args)["representative_pair"]
    assert pair["joined_frame"] == ref["joined_frame"]
    np.testing.assert_allclose(pair["guest_local_nm"], ref["guest_local_nm"], atol=2e-8)
    assert pair["guest_source_indices"] == [3, 4, 5, 6]
    assert pair["binding_distance_nm"] == pytest.approx(np.hypot(0.01, 0.21))
    assert pair["axis_cosine"] == pytest.approx(0)
    basis = np.array(pair["local_axes"])
    assert np.linalg.det(basis) == pytest.approx(1)
    restored = np.array(pair["guest_local_nm"]) @ basis + np.array(pair["anchor_nm"])
    np.testing.assert_allclose(restored * 10, pair["adsorbed"]["positions_angstrom"][4:], atol=1e-8)


def test_unbound_pair_cannot_count_copied_aimd_file(tmp_path):
    args = example(tmp_path)
    copied = tmp_path / "copy.extxyz"
    copied.write_bytes((tmp_path / "mixture.extxyz").read_bytes())
    args.update(replicas=[dict(seed=74, paths=[str(copied)])])
    with pytest.raises(ValueError, match="trajectory reused"):
        analyze_segments(**args)


@pytest.mark.parametrize("detail", ["density", "full"])
def test_unbound_replica_must_not_be_a_renamed_copy(tmp_path, detail):
    md = pytest.importorskip("mdtraj")
    from ase.io import read

    args = example(tmp_path)
    frames = read(args["paths"][0], index=":")
    top = tmp_path / "mix.gro"
    write(top, frames[0], format="gromacs")
    paths = [tmp_path / name for name in ("one.trr", "two.trr")]
    # Identical file size, header and tail, but one frame differs in the middle.
    x = np.array([a.positions for a in frames] * 20, dtype="f") / 10
    for i, path in enumerate(paths):
        x[60, 3, 0] += 0.05 * i
        with md.open(str(path), "w") as stream:
            stream.write(
                x,
                np.arange(120, dtype="f"),
                np.arange(120, dtype="i"),
                np.tile(np.diag([1, 1.2, 1.8]), (120, 1, 1)).astype("f"),
            )
    for key in ("aimd", "extract", "site_tracking", "molecules"):
        args.pop(key)
    args.update(
        paths=[str(paths[0])],
        topology=str(top),
        detail=detail,
        replicas=[dict(paths=[str(paths[1])], seed=74)],
        isolate_failures=True,
    )
    assert "ensemble" in analyze_segments(**args)
    paths[1].write_bytes(paths[0].read_bytes())
    partial = analyze_segments(**args)
    assert partial["status"] == "partial" and "ensemble" not in partial
    assert partial["failed_replicas"][0]["seed"] == 74


def lammps_example(tmp_path):
    from ase.io import read

    args = example(tmp_path)
    frames = read(args["paths"][0], index=":")
    topology = tmp_path / "mix.gro"
    write(topology, frames[0], format="gromacs")
    tags = [1, 2, 1, 3, 4, 5, 6, 7]
    # The two C atoms have different types. File rows do not follow ID order.
    paths = []
    for j, indices in enumerate((range(4), range(3, 6))):
        path = tmp_path / f"part{j}.lammpstrj"
        records = []
        for i in indices:
            records.append(
                f"ITEM: TIMESTEP\n{5 * i}\nITEM: NUMBER OF ATOMS\n8\n"
                "ITEM: BOX BOUNDS pp pp pp\n0 10\n0 12\n0 18\nITEM: ATOMS id type x y z\n"
            )
            for a in reversed(range(8)):
                x, y, z = frames[i].positions[a]
                records.append(f"{101 + a} {tags[a]} {x} {y} {z}\n")
        path.write_text("".join(records))
        paths.append(str(path))
    del args["aimd"]
    args.update(
        paths=paths,
        topology=str(topology),
        native=dict(
            engine="lammps_real",
            first_step=0,
            step_interval=5,
            dt=0.4,
            type_symbols=["Mg", "O", "C", "N", "C", "O", "K"],
            topology_symbols=frames[0].get_chemical_symbols(),
        ),
    )
    return args


def test_lammps_pair_retains_types_and_refuses_inconsistent_elements(tmp_path):
    pytest.importorskip("mdtraj")
    args = lammps_example(tmp_path)
    r = analyze_segments(**args)
    pair = r["representative_pair"]
    assert r["duplicates_removed"] == 1
    assert pair["step"] == 15 and pair["source_frame"] == 3
    assert pair["adsorbed"]["source_types"] == [1, 2, 1, 7, 3, 4, 5, 6]
    assert pair["bare"]["source_types"] == [1, 2, 1, 7]
    assert pair["element_evidence"] == "lammps_symbols"
    args["site_tracking"]["representative_pair"]["elements"][3] = "N"
    with pytest.raises(ValueError, match="LAMMPS elements"):
        analyze_segments(**args)


def test_no_force_field_types_inferred_from_element_only_dump(tmp_path):
    from pathlib import Path

    pytest.importorskip("mdtraj")
    args = lammps_example(tmp_path)
    # One segment has only element labels, so type continuity is unproven.
    path = Path(args["paths"][1])
    labels = args["native"]["type_symbols"]
    rows = path.read_text().splitlines()
    for i, row in enumerate(rows):
        if row.startswith("ITEM: ATOMS"):
            rows[i] = row.replace("type", "element")
            for j in range(i + 1, i + 9):
                key, atom_type, xyz = rows[j].split(maxsplit=2)
                rows[j] = f"{key} {labels[int(atom_type) - 1]} {xyz}"
    path.write_text("\n".join(rows) + "\n")
    result = analyze_segments(**args)
    assert result["lammps_type_evidence"]["status"] == "partial"
    assert "source_types" not in result["representative_pair"]["adsorbed"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"adsorbate_molecules": [1]}, "binding and axis"),
        ({"environment_molecules": [1]}, "disjoint"),
        ({"substrate_indices": [0, 1, 2, 5]}, "disjoint"),
        ({"site_id": "absent"}, "local frame"),
        ({"elements": ["C"] * 8}, "AIMD elements"),
        ({"adsorbate_molecules": [0, 3]}, "valid molecule"),
    ],
)
def test_role_and_site_mismatch_is_rejected(tmp_path, change, message):
    args = example(tmp_path)
    args["site_tracking"]["representative_pair"].update(change)
    with pytest.raises(ValueError, match=message):
        analyze_segments(**args)


def test_repeated_extract_and_unproven_serials_cannot_weight_the_pair(tmp_path):
    args = example(tmp_path)
    with pytest.raises(ValueError, match="duplicate extract"):
        analyze_segments(**(args | dict(extract=[0, 2, 3, 2])))
    del args["site_tracking"]["expected_ids"]
    with pytest.raises(ValueError, match="expected_ids"):
        analyze_segments(**args)


def test_openmm_paired_snapshot_skill_and_replica_isolation(tmp_path):
    import asyncio
    from pathlib import Path

    from jsonschema import validate
    from mcp.client.stdio import stdio_client
    from packages.chem_compute_core.tests._mcp_test_helpers import (
        router_stdio_parameters,
        skill_example,
    )

    from mcp import ClientSession

    pytest.importorskip("openmm")
    md = pytest.importorskip("mdtraj")
    folder = (
        Path(__file__).resolve().parents[3]
        / ".codex/skills/chem-md-real-compute-runbook/references"
    )
    reference = "interface-pairs.md"
    text = (folder / reference).read_text()
    engine = "md_engine_openmm_run"
    analysis = "md_analysis_interface"

    def example_for(tool, case):
        return skill_example("chem-md-real-compute-runbook", tool, case=case, reference=reference)

    q = example_for(engine, "interface_restart")
    for field, lang in (("coordinate", "gro"), ("topology", "top")):
        path = tmp_path / q[field]
        path.write_text(text.split("```" + lang + "\n")[1].split("```")[0])
        q[field] = str(path)
    q["output_dir"] = str(tmp_path / q["output_dir"])

    async def invoke():
        p = router_stdio_parameters(tmp_path, OPENMM_CPU_THREADS="1")
        async with stdio_client(p) as streams, ClientSession(*streams) as m:
            await m.initialize()
            await m.call_tool("chem_compute_list_servers", {})
            choices = {"md-engine": [engine], "md-analysis": [analysis]}
            catalog = await m.call_tool(
                "chem_compute_list_tools", dict(selections=choices, detail="input")
            )
            schemas = {x["name"]: x["inputSchema"] for x in catalog.structuredContent["tools"]}

            async def call(tool, args, *, error=None):
                validate(args, schemas[tool])
                server = "md-engine" if tool == engine else "md-analysis"
                raw = await m.call_tool(
                    "chem_compute_call_tool", dict(server=server, tool=tool, arguments=args)
                )
                if error is not None:
                    assert raw.structuredContent["status"] == "error"
                    assert error in str(raw.structuredContent["error"])
                    return
                assert raw.structuredContent["handler_executed"]
                assert raw.structuredContent["result"] is not None, raw.structuredContent["error"]
                return raw.structuredContent["result"]

            assert (await call(engine, q | dict(execute=False)))["status"] == "planned"
            assert (await call(engine, q))["status"] == "partial"
            final = await call(engine, q)
            assert final["status"] == "ok"
            assert not (await call(engine, q))["execution_performed"]
            a, b = final["replicas"]
            args = example_for(analysis, "paired_snapshot") | a["interface_inputs"]
            observed = await call(analysis, args)
            assert observed["openmm_binding"]["status"] == "verified"
            pair = observed["representative_pair"]
            assert pair["status"] == "selected" and pair["seed"] == 11
            assert pair["element_evidence"] == "openmm_atomic_numbers"
            assert pair["adsorbed"]["symbols"] == ["Au", "Au", "Au", "Ar", "C", "N", "C", "O"]
            assert pair["bare"]["positions_angstrom"] == pair["adsorbed"]["positions_angstrom"][:4]
            with md.open(pair["source_path"]) as reader:
                reader.seek(pair["source_frame"])
                xyz, t, steps, cell = reader.read(n_frames=1)[:4]
            assert pair["step"] == int(steps[0]) and pair["time_ps"] == pytest.approx(t[0])
            np.testing.assert_allclose(
                pair["bare"]["positions_angstrom"][:3], xyz[0, :3].astype(float) * 10
            )
            np.testing.assert_allclose(pair["bare"]["cell_angstrom"], cell[0].astype(float) * 10)
            bad = b["interface_inputs"]
            await call(analysis, args | dict(seed=19), error="binding mismatch")
            await call(analysis, args | dict(paths=bad["paths"]), error="binding mismatch")
            top = tmp_path / "different.gro"
            top.write_text(Path(args["topology"]).read_text().replace("test", "other"))
            await call(analysis, args | dict(topology=str(top)), error="binding mismatch")
            wrong = args["site_tracking"]["representative_pair"] | dict(elements=["C"] * 8)
            await call(
                analysis,
                args | dict(site_tracking=args["site_tracking"] | dict(representative_pair=wrong)),
                error="OpenMM elements",
            )
            other = {k: bad[k] for k in ("seed", "paths", "openmm_binding")}
            two = await call(analysis, args | dict(replicas=[other]))
            assert [r["openmm_binding"]["seed"] for r in two["replicas"]] == [11, 19]
            for fault in (
                other | dict(openmm_binding=args["openmm_binding"]),
                dict(seed=19, paths=bad["paths"]),
            ):
                partial = await call(analysis, args | dict(replicas=[fault], isolate_failures=True))
                assert partial["status"] == "partial" and "ensemble" not in partial
                assert [r["seed"] for r in partial["replicas"]] == [11]
                assert partial["failed_replicas"][0]["seed"] == 19
            clocked = example_for(analysis, "clocked_resume") | a["interface_inputs"]
            density = {k: v for k, v in clocked.items() if k != "growing"}
            # A new pathname/inode must not count as an independent trajectory.
            copied = []
            for n, path in enumerate(args["paths"]):
                dst = tmp_path / f"renamed-{n}.trr"
                dst.write_bytes(Path(path).read_bytes())
                copied.append(str(dst))
            await call(
                analysis,
                density | dict(replicas=[dict(seed=19, paths=copied)]),
                error="trajectory reused",
            )
            # Joining the two runs of the same seed changes every file hash,
            # but does not create a second sample for the replica SEM.
            joined = tmp_path / "joined.trr"
            joined.write_bytes(b"".join(Path(path).read_bytes() for path in args["paths"]))
            repackaged = dict(seed=19, paths=[str(joined)])
            await call(
                analysis, density | dict(replicas=[repackaged]), error="trajectory reused",
            )
            isolated = await call(
                analysis, density | dict(replicas=[repackaged], isolate_failures=True)
            )
            assert isolated["status"] == "partial" and "ensemble" not in isolated
            assert [r["seed"] for r in isolated["replicas"]] == [11]
            legacy = await call(
                analysis, density | dict(replicas=[dict(seed=19, paths=bad["paths"])])
            )
            assert legacy["unverified_openmm_seeds"] == [19]
            assert (await call(analysis, density))["openmm_binding"]["status"] == "verified"
            await call(analysis, density | dict(seed=19), error="binding mismatch")
            growing = clocked.copy()
            del growing["expected_last_step"]
            prefix = await call(analysis, growing | dict(paths=args["paths"][:1]))
            # Dropping the binding used to let the other replica's tail
            # pass the same time and step checks as a valid continuation.
            mixed = growing | dict(
                paths=[args["paths"][0], bad["paths"][1]],
                resume_state=prefix["resume_state"],
            )
            del mixed["openmm_binding"]
            for rebuild in (False, True):
                await call(
                    analysis, mixed | dict(rebuild_changed=rebuild), error="restore openmm_binding"
                )
            await call(
                analysis,
                clocked | dict(replicas=[other], resume_state=prefix["resume_state"]),
                error="map keyed",
            )
            two_states = (await call(analysis, clocked | dict(replicas=[other])))["resume_state"]
            await call(analysis, mixed | dict(resume_state=two_states), error="its own seed")
            verified = await call(analysis, clocked | dict(resume_state=two_states["11"]))
            assert verified["new_frames"] == 0
            assert verified["openmm_binding"]["status"] == "verified"
            refs = dict(
                topology_ref="mixture", force_field_ref="example",
                method_profile_ref="npt", sampling_ref="production",
            )
            packed = await call(
                analysis, growing | refs | dict(
                    paths=args["paths"][:1], resume_encoding="gzip_base64"
                )
            )
            follow = clocked | refs | dict(resume_state=packed["resume_state"])
            for key in refs:
                await call(analysis, follow | {key: "other"}, error="analysis settings")
            resumed = await call(analysis, follow)
            assert resumed["new_frames"] == 100
            assert resumed["openmm_binding"]["status"] == "verified"
            assert (
                prefix["frames"] == 100 and prefix["openmm_binding"]["status"] == "verified_prefix"
            )
            continued = await call(
                analysis, clocked | dict(resume_state=prefix["resume_state"], extract=[99, 100])
            )
            assert (
                continued["new_frames"] == 100
                and continued["openmm_binding"]["status"] == "verified"
            )
            assert continued["block_msd"] == (await call(analysis, density))["block_msd"]
            assert continued["block_msd"]["diffusion_status"] == "unassessed"
            assert continued["block_msd"]["directional"]["fit_lag_ps"] == [
                i / 50 for i in range(5, 11)
            ]
            assert continued["recovery"]["replayed_time_ps"] == [2.32, 4.3]
            seam = continued["indexed_snapshots"]
            assert [f["step"] for f in seam] == [1150, 1160]
            assert [f["time_ps"] for f in seam] == [2.3, 2.32]
            full = {f["frame"]: f for f in observed["snapshots"]}
            for frame in seam:
                for key in ("step", "time_ps", "atom_indices", "xyz_nm", "cell_nm"):
                    assert frame[key] == full[frame["frame"]][key]
            await call(
                analysis,
                clocked
                | dict(
                    resume_state=prefix["resume_state"],
                    step_clock=clocked["step_clock"] | dict(origin_ps=0.02),
                ),
                error="does not match analysis settings",
            )
            await call(analysis, growing | dict(paths=bad["paths"][:1]), error="binding mismatch")
            await call(
                analysis,
                growing | dict(paths=[args["paths"][0], bad["paths"][1]]),
                error="binding mismatch",
            )
            await call(
                analysis,
                growing | dict(openmm_binding=args["openmm_binding"] | dict(last_step=2200)),
                error="binding mismatch",
            )
            edited = tmp_path / "edited.trr"
            with md.open(args["paths"][1]) as source:
                xyz, t, steps, cell = source.read()[:4]
            xyz[0, 3, 1] += 0.1
            with md.open(str(edited), "w") as sink:
                sink.write(xyz, t, steps, cell)
            derived = growing | dict(paths=[args["paths"][0], str(edited)])
            await call(
                analysis,
                derived | dict(rebuild_changed=True, resume_state=continued["resume_state"]),
                error="binding mismatch",
            )
            del derived["openmm_binding"]
            rebuilt = await call(
                analysis,
                derived | dict(rebuild_changed=True, resume_state=continued["resume_state"]),
            )
            assert "openmm_binding" not in rebuilt and rebuilt["new_frames"] == 100
            assert rebuilt["block_msd"] == (await call(analysis, derived))["block_msd"]
            different = q | dict(
                seeds=[23],
                output_dir=str(tmp_path / "other-ensemble"),
                max_segments=2,
                protocol=q["protocol"] | dict(temperature_k=330),
            )
            assert (await call(engine, different | dict(execute=False)))["status"] == "planned"
            hot = (await call(engine, different))["replicas"][0]["interface_inputs"]
            hot_group = {key: hot[key] for key in other}
            await call(
                analysis, density | dict(replicas=[hot_group]), error="inconsistent OpenMM ensemble"
            )
            isolated = await call(
                analysis, density | dict(replicas=[hot_group], isolate_failures=True)
            )
            assert isolated["status"] == "partial" and "ensemble" not in isolated
            assert isolated["failed_replicas"][0]["seed"] == 23

    asyncio.run(invoke())
