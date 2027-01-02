"""Bulk oxygen tracers, periodic rotation, chunk replay and no artificial interface."""

import asyncio
import csv
import json
from itertools import product

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router

TOOL = "md_analysis_interface"
WATER = dict(bonds=[[0, 1], [0, 2]], masses_da=[16, 1, 1])


def _water(tmp_path, step, segments, *, center=False):
    md = pytest.importorskip("mdtraj")
    top = tmp_path / "water.gro"
    if not top.exists():
        top.write_text(
            "water\n3\n    1HOH      O    1   1.875   0.100   0.125\n    1HOH     H1    2   1.971   0.100   0.125\n    1HOH     H2    3   1.851   0.193   0.125\n 2 2 2\n"
        )
    increments = np.asarray(list(product((-step, step), repeat=4)))
    x = np.column_stack([np.zeros(16), increments.cumsum(axis=1)]).ravel()
    ids = np.arange(2 * len(x) - 1, dtype=np.int32)
    xyz = np.tile([[1.875, 0.125, 0.125]] * 3, (len(ids), 1, 1))
    xyz[:, :, 0] += np.interp(ids / 2, np.arange(len(x)), x)[:, None]
    # Flip the molecule between sampled frames without translating its oxygen.
    signs = (-1.0) ** (ids // 2)
    xyz[:, 1, 0] += 0.09375 * signs
    xyz[:, 2, 0] -= 0.0234375 * signs
    xyz[:, 2, 1] += 0.09375 * signs
    if center:
        # Translate and rotate about the *mass* center. This puts a bonded
        # hydrogen across the boundary; a wrapped-coordinate mean is wrong.
        xyz[:, 2, 1] += (0.10546875 - 0.09375) * signs
        xyz[:, :, 0] += 0.125 - signs[:, None] / 256
        xyz[:, :, 1] -= 3 * signs[:, None] / 512
    parts = [ids[:61], ids[60:]] if len(segments) == 2 else [ids]
    for name, part in zip(segments, parts, strict=True):
        with md.open(str(tmp_path / name), "w") as writer:
            writer.write(
                xyz[part] % 2,
                time=part * 0.125,
                step=part,
                box=np.tile(np.eye(3) * 2, (len(part), 1, 1)),
            )


def test_bulk_water_restarts_and_rotation(tmp_path):
    files = ["a-1.trr", "a-2.trr"]
    _water(tmp_path, 0.0, files)
    args = dict(
        paths=[str(tmp_path / name) for name in files],
        topology=str(tmp_path / "water.gro"),
        detail="msd",
        discard_ps=0,
        stride=2,
        block_frames=5,
        msd_block_max_lag_frames=3,
        msd_directional=dict(mobile_atoms=[0]),
        chunk_frames=7,
    )
    first = analyze_segments(**(args | dict(paths=args["paths"][:1])))
    joined = analyze_segments(**args, resume_state=first["resume_state"])
    assert joined["duplicates_removed"] == 1 and joined["recovery"]["reused_selected_frames"] == 31
    assert joined["block_msd"] == analyze_segments(**(args | dict(chunk_frames=30)))["block_msd"]
    assert joined["block_msd"]["lab_msd_nm2"] == [0, 0, 0]
    assert joined["block_msd"]["mobile_site_summary"][0]["element"] == "O"
    moving = dict(msd_directional=dict(mobile_atoms=[1]))
    hydrogen = analyze_segments(**(args | moving))["block_msd"]
    assert hydrogen["lab_msd_nm2"] == pytest.approx([0.1875**2, 0, 0.1875**2])
    assert "vibrations" in hydrogen["interpretation"]
    assert hydrogen["mobile_site_summary"][0]["element"] == "H"
    with pytest.raises(ValueError, match="does not match"):
        analyze_segments(**(args | moving), resume_state=joined["resume_state"])
    with pytest.raises(ValueError, match="does not use"):
        analyze_segments(**args, surface=[2])
    _water(tmp_path, 0.0, ["copy.trr"])
    with pytest.raises(ValueError, match="trajectory reused between replicas"):
        analyze_segments(
            **args, seed=11, replicas=[dict(seed=19, paths=[str(tmp_path / "copy.trr")])]
        )


@pytest.mark.parametrize("stride", [1, 2])
def test_molecular_centers_across_boundary(tmp_path, stride):
    from chem_compute_md.msd_comparison import compare_msd

    files = ["a-1.trr", "a-2.trr"]
    _water(tmp_path, 0, files, center=True)
    args = dict(
        paths=[str(tmp_path / name) for name in files],
        topology=str(tmp_path / "water.gro"),
        detail="msd",
        discard_ps=0,
        stride=stride,
        block_frames=5,
        msd_block_max_lag_frames=3,
        chunk_frames=11,
    )
    first = analyze_segments(**(args | dict(paths=args["paths"][:1])), molecules=[WATER])
    run = analyze_segments(
        **args, molecules=[WATER], resume_state=first["resume_state"], extract=[0]
    )
    frame = run["indexed_snapshots"][0]
    (molecule,) = frame["whole_molecules"]
    assert molecule["particle_ids"] == [0, 1, 2] and "symbols" not in molecule
    assert frame["xyz_nm"][1][0] < 0.2
    o, h, _ = np.asarray(molecule["positions_nm"])
    assert h[0] > 2 and np.linalg.norm(h - o) == pytest.approx(0.09375)
    block = run["block_msd"]
    assert block == analyze_segments(**args, molecules=[WATER])["block_msd"]
    assert block["mobile_atom_indices"] == [0, 1, 2]
    assert block["lab_msd_nm2"] == pytest.approx([0, 0, 0], abs=1e-20)
    assert block["directional"]["origin_molecule_pairs_per_block"] == [4, 3, 2]
    assert "origin_atom_pairs_per_block" not in block["directional"]
    atomic = dict(msd_directional=dict(mobile_atoms=[0, 1, 2]))
    sites = analyze_segments(**args, **atomic)
    assert sites["block_msd"]["lab_msd_nm2"][0] > 0.001
    heavier = [WATER | dict(masses_da=[16, 2, 2])]
    with pytest.raises(ValueError, match="does not match"):
        analyze_segments(**args, molecules=heavier, resume_state=first["resume_state"])
    for other in [sites, analyze_segments(**args, molecules=heavier)]:
        comparison = compare_msd([run, other], basis="lab", component="total")
        assert comparison["status"] == "different_molecular_selection"
        assert "sem_nm2" not in comparison
    with pytest.raises(ValueError, match="not both"):
        analyze_segments(**args, **atomic, molecules=[WATER])
    with pytest.raises(ValueError, match="disjoint"):
        analyze_segments(**args, molecules=[WATER], msd_directional=dict(drift_atoms=[2]))


def test_batched_molecular_centers():
    from chem_compute_md.interface import _molecule_graphs, _vectors
    from chem_compute_md.msd_sites import MolecularCenters

    graph = dict(bonds=[[5, 3], [1, 3]], masses_da=[1, 2, 1])
    groups = [graph, dict(atom_index=2, masses_da=[6])]
    centers = MolecularCenters(_molecule_graphs(groups, 6))
    cell = np.array([[[2.0, 0.0, 0.0], [0.5, 2.0, 0.0], [0.0, 0.0, 2.0]]])
    # Columns are packed as atoms 1,3,5,2; atom 4 is a drift reference.
    sites = np.array(
        [[[0.0, 1.9, 0.0], [-0.5, 0.0, 0.0], [-0.5, 0.2, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.0]]]
    )
    expected = [[[0.0, 2.025, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.0]]]
    np.testing.assert_allclose(centers.sample(sites, cell, _vectors), expected, atol=1e-12)
    ring = [dict(bonds=[[0, 1], [1, 2], [2, 0]], masses_da=[1] * 3)]
    sites[0, :3] = [[0.0, 0.0, 0.0], [0.7, 0.0, 0.0], [1.4, 0.0, 0.0]]
    with pytest.raises(ValueError, match="periodic bond cycle"):
        MolecularCenters(_molecule_graphs(ring, 3)).sample(sites[:, :3], cell, _vectors)


def test_bulk_tracer_stdio(tmp_path):
    args = skill_example("chem-md-real-compute-runbook", TOOL, case="bulk_tracer_msd")
    args.update(project_root=str(tmp_path), resume_encoding="gzip_base64")
    _water(tmp_path, 0.125, args["paths"])
    _water(tmp_path, 0.25, args["replicas"][0]["paths"])

    async def run():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})
            target = dict(server="md-analysis", tool=TOOL)
            schema = await session.call_tool("chem_compute_list_tools", dict(target, detail="full"))
            assert (
                "msd"
                in schema.structuredContent["tools"][0]["inputSchema"]["properties"]["detail"][
                    "enum"
                ]
            )

            async def call(payload, tool=TOOL, error=False):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool=tool, arguments=payload),
                )
                content = reply.structuredContent
                assert content["status"] == ("error" if error else "ok"), str(content)[:960]
                return content.get("result")

            result = await call(args)
            assert result["detail"] == "msd" and result["resume_state"]["encoding"] == "gzip_base64"
            for row in result["replicas"]:
                assert not {"C", "N", "edges_nm"}.intersection(row)
                assert row["block_msd"]["mobile_atom_indices"] == [0]
                assert row["block_msd"]["mobile_site_summary"][0]["element"] == "O"
            report = result["profile_report"]["conditions"][0]
            motion = report["msd_comparison"]
            assert motion["observable"] == "atom_self_msd"
            assert motion["component"] == "total" and motion["dimensions"] == 3
            expected = np.arange(1, 4) * (0.125**2 + 0.25**2) / 2
            assert motion["msd_nm2"] == pytest.approx(expected)
            direct = {
                k: v
                for k, v in args.items()
                if k not in ("project_root", "profile_report", "execute")
            }
            direct.update(
                topology=str(tmp_path / args["topology"]),
                paths=[str(tmp_path / name) for name in args["paths"]],
                replicas=[dict(seed=19, paths=[str(tmp_path / "b.trr")])],
                resume_state=result["resume_state"],
                resume_response="delta",
            )
            resumed = await call(direct)
            assert resumed["msd_comparison"] == motion
            assert resumed["resume_state_delta"] == dict(upsert={}, removed_seeds=[])
            assert all(r["new_frames"] == 0 for r in resumed["replicas"])
            await call(direct | dict(msd_directional=dict(fit_ps=[0.25, 0.75])), error=True)
            handoff = motion["fit_handoff"]
            fit = await call(handoff["arguments"], handoff["tool"])
            candidate = expected[0] / 0.25 * 0.01 / 6
            assert fit["msd_fit_diagnostics"]["candidate_diffusion_cm2_s"] == pytest.approx(
                candidate
            )
            bundle = tmp_path / "water-review"
            assert not (bundle / "density.csv").exists() and not (bundle / "C.png").exists()
            plot = json.loads((bundle / "msd-0.plot.json").read_text())
            assert [p["y"] for p in plot["datasets"][-1]["points"]] == pytest.approx(expected)
            frozen = dict(
                project_root=str(tmp_path),
                saved_profiles=[
                    dict(
                        label="Water",
                        path=str(bundle / report["profile_file"]),
                        sha256=report["profile_sha256"],
                    )
                ],
            )
            _water(tmp_path, 0.125, args["paths"], center=True)
            _water(tmp_path, 0.25, args["replicas"][0]["paths"], center=True)
            molecular = args | dict(
                molecules=[WATER],
                msd_block_max_lag_frames=4,
                msd_directional=dict(fit_ps=[0.25, 0.75]),
                profile_report=dict(label="Water mass centers", destination="molecular"),
            )
            review = await call(molecular)
            molecular_row = review["profile_report"]["conditions"][0]
            com = molecular_row["msd_comparison"]
            assert com["observable"] == "molecular_com_self_msd" and com["molecules"] == [WATER]
            assert com["msd_nm2"] == pytest.approx([*expected, 4 * expected[0]])
            clocked = {
                k: v for k, v in direct.items() if k not in ("resume_state", "resume_response")
            } | dict(
                molecules=[WATER],
                msd_block_max_lag_frames=4,
                step_clock=dict(first_step=0, origin_ps=0, dt_ps=0.125, max_step_gap=1),
                step_interval=1,
            )
            for window, reason, measured in (
                ([0.25, 0.5], "fewer_than_three_measured_lags", [0.25, 0.5]),
                ([0.25, 1.5], "fit_window_exceeds_measured_lags", [0.25, 0.5, 0.75, 1.0]),
            ):
                request = clocked | dict(msd_directional=dict(fit_ps=window))
                diagnostic = await call(request)
                comparison = diagnostic["msd_comparison"]
                assert comparison["msd_nm2"] == com["msd_nm2"]
                assert comparison["fit_status"] == reason
                assert comparison["candidate_diffusion_cm2_s"] is None
                assert "fit_handoff" not in comparison and "slope_nm2_ps" not in comparison
                for row in diagnostic["replicas"]:
                    block = row["block_msd"]["directional"]
                    assert block["fit_unavailable"]["measured_lag_ps"] == measured
                    assert block["fit_unavailable"]["requested_fit_ps"] == window
                    assert "fit" not in block["lab"]["total"]
                resumed = await call(request | dict(resume_state=diagnostic["resume_state"]))
                assert resumed["msd_comparison"] == comparison
            await call(clocked | dict(msd_directional=dict(fit_ps=[0.5, 0.25])), error=True)
            com_fit = await call(com["fit_handoff"]["arguments"], handoff["tool"])
            assert com_fit["msd_fit_diagnostics"]["candidate_diffusion_cm2_s"] == pytest.approx(
                candidate
            )
            with (tmp_path / "molecular/msd.csv").open() as f:
                table = list(csv.DictReader(f))
            assert len(table) == 12
            assert {r["mobile_molecule_count"] for r in table} == {"1"}
            assert "molecular COMs" in (tmp_path / "molecular/msd-0.plot.json").read_text()
            await call(molecular | dict(msd_directional=args["msd_directional"]), error=True)
            for f in [*tmp_path.glob("*.trr"), tmp_path / "water.gro"]:
                f.unlink()
            archive = frozen | dict(
                saved_profiles=[
                    dict(
                        label="Water COM",
                        path="molecular/profile-0.json",
                        sha256=molecular_row["profile_sha256"],
                    )
                ],
            )
            selection = dict(basis="nonaffine", component="total", fit_ps=[0.47, 1.0])
            later = await call(
                archive
                | dict(
                    msd_comparison=selection, execute=True, profile_report=dict(destination="later")
                )
            )
            refit = later["profile_report"]["conditions"][0]["msd_comparison"]
            assert refit["fit_lag_ps"] == [0.5, 0.75, 1.0]
            assert refit["fit_status"] == "descriptive_slope_only"
            assert refit["mean_fit"]["measured_window_ps"] == [0.5, 1.0]
            assert refit["mean_fit"]["requested_fit_ps"] == [0.47, 1.0]
            assert refit["mean_fit"]["log_log_exponent"] == pytest.approx(1)
            assert refit["slope_nm2_ps"] == pytest.approx(expected[0] / 0.25)
            assert refit["slope_replica_sem_nm2_ps"] == pytest.approx(
                (0.25**2 - 0.125**2) / 2 / 0.25
            )
            assert refit["candidate_diffusion_cm2_s"] is None
            for member in refit["replicas"]:
                assert member["original_fit_lag_ps"] == [0.25, 0.5, 0.75]
                assert "slope_ci95_nm2_ps" not in member["fit"]
            chart = json.loads((tmp_path / "later/msd-0.plot.json").read_text())
            assert [g["value"] for g in chart["guides"]] == [0.5, 1.0]
            with (tmp_path / "later/msd.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert [r["log_log_point"] for r in rows[-4:]] == ["False", "True", "True", "True"]
            assert float(rows[-1]["log_log_exponent"]) == pytest.approx(1)
            short = await call(archive | dict(msd_comparison=selection | dict(fit_ps=[0.75, 1.0])))
            check = short["profile_report"]["conditions"][0]["msd_comparison"]
            assert check["fit_status"] == "fewer_than_three_measured_lags"
            assert check["mean_fit"]["measured_lag_ps"] == [0.75, 1.0]
            assert "slope_nm2_ps" not in check
            flat = await call(archive | dict(msd_comparison=selection | dict(component="normal")))
            info = flat["profile_report"]["conditions"][0]["msd_comparison"]["mean_fit"]
            assert info["exponent_unavailable"] == "fewer_than_three_positive_msd_points"
            assert info["log_log_exponent"] is None
            replay = await call(archive)
            assert replay["profile_report"]["conditions"][0]["msd_comparison"] == com
            saved = await call(frozen)
            assert saved["profile_report"]["conditions"][0]["msd_comparison"] == motion
            normal = await call(frozen | dict(msd_comparison=dict(basis="lab", component="normal")))
            assert normal["profile_report"]["conditions"][0]["msd_comparison"]["msd_nm2"] == [
                0,
                0,
                0,
            ]
            await call(frozen | dict(profile_edges_nm=[0, 0.5]), error=True)

    asyncio.run(run())


def test_snapshot_shell_keeps_complete_bonded_images_and_original_ids(tmp_path):
    md = pytest.importorskip("mdtraj")
    _water(tmp_path, 0, ["water.trr"], center=True)
    gro = tmp_path / "water.gro"
    lines = gro.read_text().splitlines()
    lines[1] = "4"
    lines.insert(-1, "    2NA      NA    4   0.250   0.125   0.125")
    gro.write_text("\n".join(lines) + "\n")
    with md.open(str(tmp_path / "water.trr")) as reader:
        xyz, times, steps, cell = reader.read()[:4]
    path = tmp_path / "cluster.xtc"
    with md.open(str(path), "w") as writer:
        ion = np.tile([0.25, 0.125, 0.125], (len(times), 1, 1))
        writer.write(np.concatenate([xyz, ion], axis=1), time=times, step=steps, box=cell)
    args = dict(
        paths=[str(path)],
        topology=str(gro),
        detail="msd",
        discard_ps=0,
        stride=1,
        block_frames=5,
        msd_block_max_lag_frames=3,
        extract=[0],
        molecules=[dict(atom_index=3, masses_da=[23]), WATER],
    )
    run = analyze_segments(**args, shell=dict(center=3, radius_nm=0.2))
    frame = run["indexed_snapshots"][0]
    crop = frame["shell"]
    assert [m["nearest_particle_id"] for m in crop["members"]] == [3, 1]
    assert crop["particle_ids"] == [0, 1, 2, 3] and "symbols" not in crop
    o, h1, h2, ion = np.array(crop["positions_nm"])
    assert np.linalg.norm(h1 - ion) < 0.2 < np.linalg.norm(h2 - ion)
    assert np.linalg.norm(h1 - o) == pytest.approx(0.09375)
    assert o[0] < 0 and frame["xyz_nm"][0][0] > 1.9
    empty = analyze_segments(
        **args, shell=dict(center=3, radius_nm=0.1), resume_state=run["resume_state"]
    )
    assert empty["indexed_snapshots"][0]["shell"]["particle_ids"] == [3]
    assert empty["block_msd"] == run["block_msd"]
    assert "nearest_water" not in crop
    assert run["block_msd"]["element_source"] == "parsed_unverified"
    corrected = analyze_segments(**args, topology_symbols=["O", "H", "H", "Na"])
    block = corrected["block_msd"]
    assert block["element_source"] == "caller_declared"
    assert {s["element"] for s in block["mobile_site_summary"]} == {"O", "H", "Na"}
    assert block["molecules"][0]["masses_da"] == [23]
    assert block["lab_msd_nm2"] == run["block_msd"]["lab_msd_nm2"]

    def select(radius, **options):
        selected = analyze_segments(
            **args,
            shell=dict(center=3, radius_nm=radius, nearest_water=options),
            resume_state=run["resume_state"],
        )
        return selected["indexed_snapshots"][0]["shell"]["nearest_water"]

    assert select(0.2)["missing"] == ["symbols"]
    elements = ["O", "H", "H", "Na"]
    assert select(0.1, symbols=elements)["status"] == "no_water_in_radius"
    pending = select(0.2, symbols=elements, equilibrated_after_ps=0)
    assert pending["missing"] == ["charge", "spin"] and "handoff" not in pending
    assert pending["frame"]["positions"] == crop["positions_nm"]
    done = select(0.2, symbols=elements, charge=1, spin=0, equilibrated_after_ps=0)
    assert done["handoff"]["frames"] == [pending["frame"]]
    assert done["element_source"] == "caller_declared"
    def compare(frames, radius=0.2, **options):
        selected = analyze_segments(
            **(args | dict(extract=frames)),
            shell=dict(center=3, radius_nm=radius, nearest_water=options),
            resume_state=run["resume_state"],
        )
        assert selected["new_frames"] == 0
        return selected["water_shell_change"]

    assert compare([0, 2])["status"] == "needs_symbols"
    assert compare([0, 0], symbols=elements)["status"] == "same_observation"
    # H enters/leaves the shell; oxygen stays outside it on both observations.
    change = compare([2, 0], symbols=elements)
    assert [f["source_frame"] for f in change["frames"]] == [0, 2]
    assert change["entered"] == change["retained"] == []
    left, = change["left"]
    assert left["oxygen_id"] == 0 and left["particle_ids"] == [0, 1, 2]
    assert left["before_nm"] == pytest.approx(np.linalg.norm(o - ion))
    assert left["before_nm"] > left["after_nm"] > 0.2
    assert left["delta_nm"] == left["after_nm"] - left["before_nm"]
    refs = change["turnover_frames"]
    assert all(ref["topology_sha256"] == change["topology_sha256"] and "step" not in ref for ref in refs)
    replay = analyze_segments(
        **{k: v for k, v in args.items() if k != "extract"},
        extract_turnover=refs, fixed_molecule=dict(center=left["oxygen_id"]),
        topology_symbols=elements,
    )["fixed_molecule"]
    assert replay["particle_ids"] == left["particle_ids"]
    assert [s["frame"]["joined_frame"] for s in replay["samples"]] == [0, 2]
    assert compare([2, 4], symbols=elements)["entered"][0]["particle_ids"] == [0, 1, 2]
    assert compare([0, 2], 0.3, symbols=elements)["retained"] == [left]

    with pytest.raises(ValueError, match="complete molecular partition"):
        analyze_segments(**(args | dict(molecules=[WATER])), shell=dict(center=0, radius_nm=0.2))
    with pytest.raises(ValueError, match="half the minimum"):
        analyze_segments(**args, shell=dict(center=3, radius_nm=1.1))


def test_nearest_water_uses_closest_site_and_topology_not_input_group_order():
    from chem_compute_md.interface import _vectors
    from chem_compute_md.solvent_shell import snapshot_shell, water_candidates

    # Center plus two waters and a closer oxygen-only group. The first water's
    # oxygen is farther away but its H crosses the boundary to tie the second O.
    groups = [
        dict(particle_ids=[6], positions_nm=[[0, 0, 0]], symbols=["Na"]),
        dict(
            particle_ids=[3, 4, 5],
            positions_nm=[[0.25, 0, 0], [0.35, 0, 0], [0.25, 0.1, 0]],
            symbols=["O", "H", "H"],
        ),
        dict(
            particle_ids=[0, 1, 2],
            positions_nm=[[1.65, 0, 0], [1.75, 0, 0], [1.65, 0.1, 0]],
            symbols=["O", "H", "H"],
        ),
        dict(particle_ids=[7], positions_nm=[[0, 0.125, 0]], symbols=["O"]),
    ]
    frame = dict(
        whole_molecules=groups,
        cell_nm=2 * np.eye(3),
        time_ps=0.5,
        step=250,
        joined_frame=5,
        source_segment=1,
        source_frame=0,
        seed=17,
        topology="box.gro",
    )
    crop = frame["shell"] = snapshot_shell(frame, dict(center=6, radius_nm=0.3), _vectors)
    options = dict(charge=1, spin=0, equilibrated_after_ps=0.4)
    sources = {0: "a" * 64, 2: "b" * 64}
    water_candidates([frame], options, sources, 8)
    result = crop["nearest_water"]
    assert result["element_source"] == "verified_openmm"
    assert result["water"]["nearest_particle_id"] == 1
    assert result["particle_ids"] == [0, 1, 2, 6] and len(crop["particle_ids"]) == 8
    h = result["handoff"]
    assert h["neighbors"] == [0, 1, 2] and h["length_unit"] == "nm" and h["cutoff_angstrom"] == 3
    assert h["source"] == "b" * 64 + ":seed=17:segment=1:frame=0:topology=" + "a" * 64
    assert h["frames"][0]["positions"][1][0] == -0.25
    assert h["frames"][0]["symbols"] == ["O", "H", "H", "Na"]
    # The cluster does not inherit a dimer charge or clip sites outside the
    # radius. Water oxygen 0 enters via H1 across the periodic boundary.
    targets = dict(oxygen_ids=[3, 0])
    water_candidates([frame], targets, sources, 8)
    cluster = crop["water_cluster"]
    assert cluster["source"] == h["source"]
    assert cluster["missing"] == ["charge", "spin", "equilibrated_after_ps"]
    assert "handoff" not in cluster and cluster["particle_ids"] == list(range(7))
    water_candidates([frame], targets | options, sources, 8)
    full = crop["water_cluster"]["handoff"]
    assert full["frames"] == [cluster["frame"]]
    assert full["frames"][0]["positions"][0][0] == pytest.approx(-0.35)
    assert full["neighbors"] == list(range(6)) and full["pbc"] == [False] * 3
    def compare(previous):
        request = targets | options | dict(compare_prior=dict(handoff=previous, tolerance_nm=1e-6))
        water_candidates([frame], request, sources, 8)
        assert crop["water_cluster"]["handoff"] == full
        return crop["water_cluster"]["prior_comparison"]

    assert compare(full)["max_residual_nm"] == 0
    shifted = np.asarray(full["frames"][0]["positions"]) + np.array([2, 0.25, 0])
    previous = full | dict(
        source="c"*64 + full["source"][64:],
        frames=[full["frames"][0] | dict(positions=shifted.tolist())],
        output_files={"pyscf": {"path": "not-read.log"}},
    )
    screen = compare(previous)
    assert not screen["same_source_frame"] and screen["status"] == "within_tolerance"
    assert "observations" not in screen
    # Same oxygen sites, but the two H atoms now point in different directions.
    shifted[1:3] = 2 * shifted[0] - shifted[1:3]
    previous["frames"][0]["positions"] = shifted.tolist()
    changed = compare(previous)
    assert changed["status"] == "different_geometry" and changed["max_hydrogen_residual_nm"] > 0.1
    assert changed["max_oxygen_residual_nm"] < 1e-12
    # Do not silently reimage one displaced atom of a prior isolated calculation.
    shifted = np.array(full["frames"][0]["positions"])
    shifted[1, 2] += 2
    previous["frames"][0]["positions"] = shifted.tolist()
    assert compare(previous)["max_residual_nm"] == 2
    assert compare(full | dict(charge=0))["status"] == "electronic_state_mismatch"
    assert compare(full | dict(spin=2))["status"] == "electronic_state_mismatch"
    assert compare(full | dict(source=h["source"][:-1]+"d"))["status"] == "different_atom_mapping"
    assert compare(full | dict(length_unit="angstrom"))["status"] == "invalid_prior_handoff"
    for invalid in (1, 6, 7, 8):
        water_candidates([frame], options | dict(oxygen_ids=[0, invalid]), sources, 8)
        assert crop["water_cluster"]["unmatched"] == [invalid]
        assert "handoff" not in crop["water_cluster"]
    with pytest.raises(ValueError, match="distinct oxygen"):
        water_candidates([frame], dict(oxygen_ids=[0, 0]), sources, 8)
    # Oxygen 0 is outside the oxygen cutoff even though H1 is close.
    water_candidates([frame], dict(nearest_oxygen_count=1), sources, 8)
    assert crop["water_cluster"]["oxygen_ids"] == [3]
    assert crop["water_cluster"]["missing"] == ["charge", "spin", "equilibrated_after_ps"]
    water_candidates([frame], options | dict(nearest_oxygen_count=2), sources, 8)
    short = crop["water_cluster"]
    assert short["status"] == "insufficient_waters" and short["eligible_count"] == 1
    assert short["search_radius_nm"] == 0.3 and "handoff" not in short
    with pytest.raises(ValueError, match="without fixed"):
        water_candidates([frame], dict(nearest_oxygen_count=1, oxygen_ids=[0]), sources, 8)
    water_candidates([frame], options | dict(fixed_oxygen_id=0), sources, 8)
    assert crop["nearest_water"]["handoff"] == h
    for not_water_oxygen in (1, 7):
        water_candidates([frame], options | dict(fixed_oxygen_id=not_water_oxygen), sources, 8)
        assert crop["nearest_water"]["status"] == "requested_water_not_in_shell"
        assert "handoff" not in crop["nearest_water"]
    water_candidates([frame], options | dict(equilibrated_after_ps=0.6), sources, 8)
    assert (
        crop["nearest_water"]["status"] == "before_window"
        and "handoff" not in crop["nearest_water"]
    )
    with pytest.raises(ValueError, match="conflict"):
        water_candidates([frame], options | dict(symbols=["O"] * 8), sources, 8)


def test_oxygen_rank_keeps_tie_and_reimages_whole_water_for_each_frame():
    from chem_compute_md.interface import _vectors
    from chem_compute_md.solvent_shell import snapshot_shell, water_candidates

    request = dict(nearest_oxygen_count=1)
    frames = []
    for step, x in enumerate((0.96875, 0.96874)):
        groups = [
            dict(particle_ids=[i, i+1, i+2], symbols=["O", "H", "H"],
                 positions_nm=[[o, 0, 0], [o+0.09375, 0, 0], [o, 0.09375, 0]])
            for i, o in [(6, 0), (3, x), (0, 1.03125)]
        ]
        frame = dict(
            whole_molecules=groups, cell_nm=2*np.eye(3), time_ps=float(step), step=step,
            source_segment=0, source_frame=step, seed=11, joined_frame=step,
        )
        frame["shell"] = snapshot_shell(frame, dict(center=6, water_cluster=request), _vectors)
        frames.append(frame)
    water_candidates(frames, request, {0: "a"*64, 1: "b"*64}, 9)
    first, second = [f["shell"]["water_cluster"] for f in frames]
    assert first["oxygen_ids"] == [0] and first["boundary_gap_nm"] == 0
    assert [r["oxygen_id"] for r in first["ranking"]] == [0, 3]
    assert first["radius_source"] == "half_minimum_cell_height"
    assert second["oxygen_ids"] == [3] and second["boundary_gap_nm"] == pytest.approx(0.00001)
    # Nearest hydrogen images this group in the negative cell, but the
    # oxygen and its two hydrogens belong together in the positive cell.
    assert frames[1]["shell"]["positions_nm"][3][0] < 0
    np.testing.assert_allclose(
        second["frame"]["positions"][:3], frames[1]["whole_molecules"][1]["positions_nm"], atol=1e-14
    )


def test_frozen_monomers_keep_dimer_images_and_noncontiguous_ids():
    from chem_compute_md.interface import _vectors
    from chem_compute_md.solvent_shell import snapshot_shell, water_candidates

    groups = [
        dict(particle_ids=[1, 3, 5], positions_nm=[[0.1, 0, 0], [0.2, 0, 0], [0.1, 0.1, 0]],
             symbols=["O", "H", "H"]),
        dict(particle_ids=[0, 2, 4], positions_nm=[[1.9, 0, 0], [1.8, 0, 0], [1.8, 0.1, 0]],
             symbols=["H", "O", "H"]),
    ]
    frame = dict(
        whole_molecules=groups, cell_nm=2*np.eye(3), time_ps=0.5, step=250, joined_frame=5,
        source_segment=0, source_frame=5, seed=17, topology="box.gro",
    )
    crop = frame["shell"] = snapshot_shell(frame, dict(center=1, radius_nm=0.3), _vectors)
    states = dict(center=dict(charge=0, spin=0), water=dict(charge=0, spin=0))
    options = dict(charge=0, spin=0, equilibrated_after_ps=0.4)
    def select(**extra):
        water_candidates([frame], options | extra, {0: "a"*64, 1: "b"*64}, 6)
        return crop["nearest_water"]

    original = select()
    assert "frozen_monomers" not in original
    pair = select(frozen_monomers=states)
    assert pair["handoff"] == original["handoff"]
    ab = pair["handoff"]["frames"][0]
    fragments = pair["frozen_monomers"]["handoffs"]
    for role, ids, center in [("center", [1,3,5], 1), ("water", [0,2,4], 2)]:
        hand = fragments[role]
        assert hand["center"] == center
        assert hand["source"] == original["handoff"]["source"]
        sample = hand["frames"][0]
        assert sample["particle_ids"] == ids
        assert sample["positions"] == [ab["positions"][i] for i in ids]
    assert fragments["water"]["frames"][0]["positions"][1][0] < 0
    bad = select(frozen_monomers=states | dict(water=dict(charge=1, spin=1)))
    assert bad["frozen_monomers"] == dict(status="fragment_charge_mismatch")
    assert bad["handoff"] == original["handoff"]


def test_water_change_requires_common_source_for_particle_identity():
    from chem_compute_md.interface import _vectors
    from chem_compute_md.solvent_shell import water_shell_change, water_shell_events

    frames = [
        dict(
            seed=17, time_ps=i * 0.02, step=i * 10, source_segment=i, source_frame=0,
            joined_frame=i, shell=dict(center=3, radius_nm=0.25),
            xyz_nm=[[1.9, 0, 0], [1.8, 0, 0], [1.9, 0.1, 0], [0.1, 0, 0]],
            cell_nm=np.eye(3) * 2,
        )
        for i in range(2)
    ]
    pair = [{(0, 1, 2): 0}] * 2
    sources = {0: "a" * 64, 1: "b" * 64, 2: "c" * 64}
    result = water_shell_change(frames, pair, sources, None, _vectors)
    assert result["status"] == "unverified_continuity" and "retained" not in result
    events = water_shell_events(frames, pair, sources, None, _vectors)
    assert events["status"] == "incomplete" and not events["changes"]
    assert events["skipped"][0]["reason"] == "unverified_continuity"
    assert events["sampling"]["adjacent_saved_frames"] == 0
    assert "max_interval_ps" not in events["sampling"]
    binding = dict(trajectory_sha256="d" * 64, status="verified")
    linked = water_shell_change(frames, pair, sources, binding, _vectors)
    assert linked["retained"][0]["before_nm"] == pytest.approx(0.2)
    assert linked["trajectory_sha256"] == binding["trajectory_sha256"]
    frames[1]["seed"] += 1
    assert water_shell_change(frames, pair, sources, binding, _vectors)["status"] == "unverified_continuity"


def test_scan_separates_oxygen_rank_from_nearest_site_membership():
    from chem_compute_md.interface import _vectors
    from chem_compute_md.solvent_shell import snapshot_shell, water_candidates, water_shell_events

    def frame(i, x, h):
        # O1 and O4 are both near the center; O1 can approach through a periodic image.
        groups = [dict(particle_ids=[0], positions_nm=[[0, 0, 0]], symbols=["Na"])]
        for start, oxygen, hydrogen in [(1, x, h), (4, .21, .15)]:
            groups.append(dict(
                particle_ids=[start, start+1, start+2], symbols=["O", "H", "H"],
                positions_nm=[[oxygen, 0, 0], [hydrogen, 0, 0], [oxygen, .1, 0]],
            ))
        row = dict(
            seed=5, step=i, joined_frame=i, time_ps=i*.02, source_segment=0, source_frame=i,
            cell_nm=2*np.eye(3), whole_molecules=groups,
            xyz_nm=[p for g in groups for p in g["positions_nm"]],
        )
        row["shell"] = snapshot_shell(row, dict(center=0, radius_nm=.25), _vectors)
        return row

    a, b, c = frame(0, 1.80, 1.90), frame(1, 1.77, 1.87), frame(2, 1.73, 1.83)
    frames = [c, a, b, a]
    sources = {0: "a"*64, 1: "b"*64}
    groups = water_candidates(frames, dict(scan_changes=True, fixed_oxygen_id=4), sources, 7)
    result = water_shell_events(frames, groups, sources, None, _vectors)
    assert result["observations"] == 3
    one, two = result["changes"]
    assert [s["joined_frame"] for s in one["turnover_frames"]] == [0, 1]
    assert one["oxygen"]["rank_changed"] and not one["any_atom"]["rank_changed"]
    assert one["any_atom"]["nearest_after"]["particle_ids"] == [1, 2, 3]
    assert two["any_atom"]["rank_changed"] and not two["any_atom"]["left"]
    assert two["oxygen"]["left"] == [1] and not two["oxygen"]["rank_changed"]
    assert result["sampling"]["adjacent_saved_frames"] == 2
    assert two["interval"]["resolution"] == "adjacent_saved_frames"
    # Changing only the extraction can hide a departure and return.
    last = frame(3, 1.77, 1.87)
    sparse = [last, a, b]
    groups = water_candidates(sparse, dict(scan_changes=True), sources, 7)
    review = water_shell_events(sparse, groups, sources, None, _vectors)
    assert len(review["changes"]) == 1  # rank change only
    sampling = review["sampling"]
    assert sampling["adjacent_saved_frames"] == sampling["endpoints_only"] == 1
    assert sampling["first_endpoints_only"]["before_ps"] == .02
    assert sampling["first_endpoints_only"]["after_ps"] == .06
    assert sampling["unselected_frames"] == 1
    assert sampling["max_interval_ps"] == pytest.approx(.04)
    coarse = water_shell_events(
        [a, c], water_candidates([a, c], dict(scan_changes=True), sources, 7), sources, None, _vectors
    )
    assert coarse["changes"][0]["interval"]["resolution"] == "endpoints_only"


def test_shell_bonds_match_indexed_endpoints_not_water_rank(tmp_path):
    md = pytest.importorskip("mdtraj")
    gro = tmp_path / "waters.gro"
    names = ["O", "H1", "H2"] * 2 + ["CL"]
    lines = [
        f"{1 + i//3:5d}{'HOH' if i < 6 else 'CL':<5}{name:>5}{i+1:5d}   0.000   0.000   0.000"
        for i, name in enumerate(names)
    ]
    gro.write_text("shell\n7\n" + "\n".join(lines) + "\n2 2 2\n")
    xyz = np.tile([
        [1.9, 0, 0], [0, 0, 0], [1.9, 0.1, 0],
        [0.18, 0, 0], [0.28, 0, 0], [0.18, 0.1, 0], [0.04, 0.15, 0],
    ], (8, 1, 1))
    xyz[:3, 3:6, 0] += 0.28
    path = tmp_path / "pair.xtc"
    with md.open(str(path), "w") as f:
        f.write(xyz, time=np.arange(8) * 0.125, step=np.arange(8), box=np.tile(2*np.eye(3), (8, 1, 1)))
    args = dict(
        paths=[str(path)], topology=str(gro), discard_ps=0.125, stride=1,
        detail="msd", block_frames=5, msd_block_max_lag_frames=3, extract=[2, 1],
        molecules=[WATER, dict(bonds=[[3, 4], [3, 5]], masses_da=[16, 1, 1]), dict(atom_index=6, masses_da=[35.45])],
        shell=dict(center=6, radius_nm=0.25, nearest_water=dict(symbols=["O", "H", "H"]*2+["Cl"])),
    )
    spec = dict(triples=[[0, 1, 3], [0, 2, 3]], max_da_nm=0.32, min_angle_deg=150)
    prior = analyze_segments(**args)
    result = analyze_segments(**args, hbonds=spec, resume_state=prior["resume_state"])
    assert result["new_frames"] == 0
    change = result["water_shell_change"]
    assert [f["source_frame"] for f in change["frames"]] == [2, 3]
    net = change["hydrogen_network"]
    assert net["edges_per_frame"] == [0, 1]
    assert net["triples"][0] == dict(triple=[0, 1, 3], present=[False, True])
    assert net["triples"][1]["present"] == [False, False]
    for key, oxygen in (("entered", 3), ("retained", 0)):
        water = change[key][0]
        assert water["oxygen_id"] == oxygen and water["hbond_edges"] == dict(before=0, after=1, delta=1)
    # Keep the entering water, not the always-closer O0. Never substitute O0
    # on the earlier frame where the specified partner is outside the shell.
    args["shell"]["nearest_water"].update(fixed_oxygen_id=3)
    pinned = analyze_segments(**args, hbonds=spec, resume_state=prior["resume_state"])
    assert pinned["water_shell_change"] == change
    inside, outside = [s["shell"]["nearest_water"] for s in pinned["indexed_snapshots"]]
    assert inside["selection"] == "fixed_water" and inside["fixed_oxygen_id"] == 3
    assert inside["water"]["particle_ids"] == [3, 4, 5]
    assert outside["status"] == "requested_water_not_in_shell" and "water" not in outside
    args["shell"]["nearest_water"].pop("fixed_oxygen_id")
    unknown = analyze_segments(**args, hbonds=spec | dict(triples=[[0, 1, 6]]))
    assert unknown["water_shell_change"]["entered"][0]["hbond_edges"] is None
    with pytest.raises(ValueError, match="donor molecule"):
        analyze_segments(**args, hbonds=spec | dict(triples=[[0, 4, 3]]))
    with pytest.raises(ValueError, match="detail=hydrogen"):
        analyze_segments(**args, hbonds=spec | dict(dynamics_max_lag_frames=2))

    # The scan keeps the same H-centered D-A image even before O3 enters the shell.
    args["extract"] = [3, 1, 2, 1]
    with pytest.raises(ValueError, match="two extracted"):
        analyze_segments(**args, hbonds=spec)
    args["shell"]["nearest_water"].update(scan_changes=True)
    scan = analyze_segments(**args, hbonds=spec, resume_state=prior["resume_state"])
    trace = scan["water_shell_events"]["hydrogen_geometry"]
    assert [f["step"] for f in trace["frames"]] == [2, 3, 4]
    assert [f["time_ps"] for f in trace["frames"]] == [.25, .375, .5]
    assert trace["frames"][:2] == change["frames"]
    assert trace["topology_sha256"] == change["topology_sha256"]
    first, second = trace["triples"]
    assert first["triple"] == [0, 1, 3] and first["present"] == [False, True, True]
    assert first["da_nm"] == pytest.approx([.56, .28, .28], abs=1e-6)
    assert first["angle_deg"] == pytest.approx([180] * 3)
    assert second["present"] == [False] * 3
    with pytest.raises(ValueError, match="4096"):
        analyze_segments(**(args | dict(extract=[1] * 2049)), hbonds=spec)


def test_fixed_molecule_from_extract_is_not_a_nearest_water_request(tmp_path):
    _water(tmp_path, 0, ["water.trr"], center=True)
    args = dict(
        paths=[str(tmp_path / "water.trr")], topology=str(tmp_path / "water.gro"),
        detail="msd", discard_ps=0, stride=1, block_frames=5, msd_block_max_lag_frames=3,
        molecules=[WATER], extract=[4, 0, 2],
    )
    initial = analyze_segments(**args, fixed_molecule=dict(center=0))
    geometry = initial["fixed_molecule"]
    assert geometry["particle_ids"] == [0, 1, 2]
    assert "batch" not in geometry and "topology_symbols" in geometry["missing"]
    assert [s["frame"]["step"] for s in geometry["samples"]] == [4, 0, 2]
    for sample, snapshot in zip(geometry["samples"], initial["indexed_snapshots"], strict=True):
        assert sample["frame"]["positions"] == snapshot["whole_molecules"][0]["positions_nm"]
        assert "symbols" not in sample["frame"]
    options = dict(center=0, charge=0, spin=0, cutoff_angstrom=1.25, equilibrated_after_ps=0)
    args.update(
        topology_symbols=["O", "H", "H"], fixed_molecule=options,
    )
    selected = analyze_segments(**args)["fixed_molecule"]
    items = selected["batch"]["items"]
    assert [item["task_id"] for item in items] == selected["batch"]["detail_ids"]
    assert [i["handoff"]["frame_time_ps"] for i in items] == [0.5, 0, 0.25]
    for item, sample in zip(items, selected["samples"], strict=True):
        assert "gate_status" not in item and item["task_family"] == "md_interface"
        handoff = item["handoff"]
        assert handoff["frames"] == [sample["frame"]]
        assert sample["frame"]["symbols"] == ["O", "H", "H"]
        assert handoff["source"] == sample["source"]
        assert handoff["pbc"] == [False] * 3 and handoff["length_unit"] == "nm"
    options["equilibrated_after_ps"] = 0.1
    early = analyze_segments(**args)["fixed_molecule"]
    assert early["status"] == "before_window" and "batch" not in early


def test_msd_incomplete_block_reports_retained_frames(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    _water(tmp_path, 0, ["source.trr"])
    args = dict(
        paths=[str(tmp_path / "source.trr")], topology=str(tmp_path / "water.gro"),
        detail="msd", discard_ps=19.625, stride=2, block_frames=4,
        msd_block_max_lag_frames=3, molecules=[WATER],
    )

    def call(**updates):
        return chem_compute_call_tool(dict(server="md-analysis", tool=TOOL, arguments=args | updates))

    with pytest.raises(ValueError, match="at least one complete MSD block required"):
        analyze_segments(**args)
    blocked = call()
    assert blocked["status"] == "blocked"
    result = blocked["result"]
    assert result["blockers"] == ["md_msd_incomplete_block"]
    assert result["sampling"] == dict(
        joined_frames=159, retained_frames=1, block_frames=4, complete_blocks=0,
        additional_retained_frames_required=3,
    )
    assert not result["retry_permitted"] and "block_msd" not in result
    assert "discard_ps" in result["next_action"] and str(tmp_path) not in str(result)
    assert call(discard_ps=0)["result"]["block_msd"]
    assert call(msd_block_max_lag_frames=4)["status"] == "error"


def test_rdf_rejects_wrong_trajectory_binding_without_paths(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    _water(tmp_path, 0, ["other.trr"])
    digest = "0" * 64
    args = dict(
        paths=[str(tmp_path / "other.trr")], topology=str(tmp_path / "water.gro"), seed=11,
        detail="rdf", discard_ps=0, stride=1, step_interval=1, expected_last_step=158,
        step_clock=dict(first_step=0, dt_ps=0.125, origin_ps=0, max_step_gap=1),
        rdf_edges_nm=[0, 0.2, 0.4], rdf_sites=dict(reference=[0], neighbors=[1, 2]),
        openmm_binding=dict(
            ensemble_sha256=digest, trajectory_sha256=digest,
            segments_sha256=[digest], last_step=158,
        ),
    )
    reply = chem_compute_call_tool(dict(server="md-analysis", tool=TOOL, arguments=args))
    assert reply["status"] == "blocked", str(reply)[:800]
    result = reply["result"]
    assert result["blockers"] == ["md_trajectory_binding_mismatch"]
    assert "segment index 0" in result["reason"] and "per seed" in result["next_action"]
    assert not result["retry_permitted"] and "rdf" not in result and str(tmp_path) not in str(result)


def test_shell_scan_reports_discontinuities_without_paths(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    _water(tmp_path, 0, ["source.trr"])
    args = dict(
        paths=[str(tmp_path / "source.trr")], topology=str(tmp_path / "water.gro"), seed=11,
        detail="msd", discard_ps=0, stride=1, block_frames=5, msd_block_max_lag_frames=3,
        molecules=[WATER], extract=[0, 1], topology_symbols=["O", "H", "H"],
        shell=dict(center=0, radius_nm=0.3, nearest_water=dict(scan_changes=True)),
        step_clock=dict(first_step=0, dt_ps=0.125, origin_ps=0, max_step_gap=1),
    )

    def blocked(**updates):
        reply = chem_compute_call_tool(dict(
            server="md-analysis", tool=TOOL, arguments=args | updates, fields=["water_shell_events"],
        ))
        assert reply["status"] == "blocked", str(reply)[:900]
        result = reply["result"]
        assert not result["retry_permitted"] and "water_shell_events" not in result
        assert str(tmp_path) not in str(result) and "source.trr" not in str(result)
        return result

    for mismatch, numbers in (
        (dict(step_clock=args["step_clock"] | dict(first_step=1)), "observed 0, expected 1"),
        (dict(expected_last_step=159), "observed 158, expected 159"),
    ):
        endpoint = blocked(**mismatch)
        assert endpoint["blockers"] == ["md_trajectory_endpoint_mismatch"]
        assert numbers in endpoint["reason"] and "Restore missing segments" in endpoint["next_action"]
    gap = blocked(step_interval=2)
    assert gap["blockers"] == ["md_trajectory_step_discontinuity"]
    assert "steps 0 -> 1" in gap["reason"] and "cadence" in gap["next_action"]
    digest = "0" * 64
    splice = blocked(
        step_interval=1, expected_last_step=158,
        openmm_binding=dict(
            ensemble_sha256=digest, trajectory_sha256=digest,
            segments_sha256=[digest], last_step=158,
        ),
    )
    assert splice["blockers"] == ["md_trajectory_binding_mismatch"]
    assert "segment index 0" in splice["reason"] and "per seed" in splice["next_action"]

    # Keep the absolute clock and reapply discard and stride per file, even
    # when the second file no longer has room for the original MSD block.
    md = pytest.importorskip("mdtraj")
    with md.open(args["paths"][0]) as source:
        xyz, times, steps, cells = source.read()[:4]
    paths = [str(tmp_path / f"part{i}.xtc") for i in range(2)]
    for path, sl in zip(paths, (slice(10), slice(12, 19)), strict=True):
        with md.open(path, "w") as writer:
            writer.write(xyz[sl], time=times[sl], step=steps[sl], box=cells[sl])
    scan = dict(paths=paths, step_interval=1, discard_ps=0.125, stride=2, expected_last_step=18)
    scan["shell"] = dict(center=0, radius_nm=0.3, nearest_water=dict(scan_changes=True))
    ranges = blocked(**scan)["segment_ranges"]
    assert [row["saved_frames"] for row in ranges] == [10, 7]
    assert [row["selected_frames"] for row in ranges] == [5, 4]
    assert [row["selected_time_ps"] for row in ranges] == [[0.125, 1.125], [1.5, 2.25]]
    for row in ranges:
        patch = row["shell_scan_overrides"]
        local = args | scan | patch | dict(paths=[paths[row["source_segment"]]])
        run = analyze_segments(**local)
        assert run["frames"] == row["selected_frames"]
        assert run["water_shell_events"]["status"] == "observed"
    # A contiguous step sequence cannot override a shifted XDR time column.
    shifted = str(tmp_path / "shifted.xtc")
    with md.open(shifted, "w") as writer:
        writer.write(xyz[10:19], time=times[10:19]+.125, step=steps[10:19], box=cells[10:19])
    offset = blocked(**(scan | dict(paths=[paths[0], shifted])))
    assert offset["blockers"] == ["md_trajectory_clock_mismatch"]
    assert "step 10: stored 1.375 ps, expected 1.25 ps" in offset["reason"]
    assert "origin_ps" in offset["next_action"]
    good, bad = offset["segment_ranges"]
    assert good["last_step"] == 9 and "shell_scan_overrides" in good
    assert bad["status"] == "unverified" and "shell_scan_overrides" not in bad
    single = blocked(paths=[shifted], step_clock=args["step_clock"] | dict(first_step=10))
    assert single["reason"] == offset["reason"] and "segment_ranges" not in single
    assert "dt_ps" in single["next_action"] and "shifted.xtc" not in str(single)
    # A readable clock does not authorize stripping a mismatched manifest.
    binding = dict(
        ensemble_sha256=digest, trajectory_sha256=digest,
        segments_sha256=[ranges[0]["segment_sha256"], digest], last_step=18,
    )
    pinned = blocked(**scan, openmm_binding=binding)["segment_ranges"]
    assert [row["matches_segment_hash"] for row in pinned] == [True, False]
    assert all("shell_scan_overrides" not in row for row in pinned)


def test_water_neighbor_scan_replays_membership_not_rank(tmp_path):
    md = pytest.importorskip("mdtraj")
    pytest.importorskip("scipy")
    gro = tmp_path / "waters.gro"
    lines = [
        f"{1 + i//3:5d}{'HOH':<5}{name:>5}{i+1:5d}   0.000   0.000   0.000"
        for i, name in enumerate(["O", "H1", "H2"] * 3)
    ]
    gro.write_text("shell\n9\n" + "\n".join(lines) + "\n2 2 2\n")
    path = tmp_path / "waters.trr"
    xyz = np.tile([[0., 0., 0.], [.08, 0., 0.], [0., .08, 0.]], (6, 3, 1))
    xyz[:, 3:6, 0] += np.array([1.8, 1.77, 1.77, 1.74, 1.77, 1.77])[:, None]
    xyz[:, 6:, 0] += .21
    with md.open(str(path), "w") as f:
        f.write(xyz, time=np.arange(6)*.125, step=np.arange(6), box=np.tile(2*np.eye(3), (6, 1, 1)))
    args = dict(
        paths=[str(path)], topology=str(gro), discard_ps=0, stride=1, detail="msd",
        block_frames=4, msd_block_max_lag_frames=2,
        molecules=[dict(bonds=[[i, i+1], [i, i+2]], masses_da=[16, 1, 1]) for i in (0, 3, 6)],
    )
    query = dict(radius_nm=.25, limit=1)
    with pytest.raises(ValueError, match="topology_symbols"):
        analyze_segments(**args, water_neighbor_scan=query)
    args["topology_symbols"] = ["O", "H", "H"]*3
    result = analyze_segments(**args, water_neighbor_scan=query)
    assert "indexed_snapshots" not in result
    scan = result["water_neighbor_scan"]
    assert scan["changed_centers"] == 2 and scan["waters"] == 3
    candidate, = scan["candidates"]
    assert candidate["center"] == 0 and candidate["changed_intervals"] == 2
    exit_event, entry = candidate["examples"]
    assert exit_event["oxygen"]["left"] == entry["oxygen"]["entered"] == [3]
    for event in candidate["examples"]:
        replay = analyze_segments(
            **args, extract_turnover=event["turnover_frames"],
            shell=dict(center=0, radius_nm=.25, nearest_water=dict(scan_changes=True)),
        )
        change, = replay["water_shell_events"]["changes"]
        assert change["oxygen"] == event["oxygen"]
    wide = analyze_segments(**args, water_neighbor_scan=dict(radius_nm=.30))["water_neighbor_scan"]
    assert wide["rank_only_centers"] == 1 and wide["candidates"] == []
    with pytest.raises(ValueError, match="bound continuity"):
        analyze_segments(**(args | dict(paths=[str(path)]*2)), water_neighbor_scan=query)


def test_msd_conflicting_overlap_reports_separate_run_recovery(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    _water(tmp_path, .125, ["a.trr", "b.trr"])
    _water(tmp_path, .25, ["other.xtc"])

    def run(*names):
        args = dict(
            paths=[str(tmp_path / n) for n in names], topology=str(tmp_path / "water.gro"),
            detail="msd", molecules=[WATER], discard_ps=0, stride=1, block_frames=5,
            msd_block_max_lag_frames=3,
        )
        return chem_compute_call_tool(dict(server="md-analysis", tool=TOOL, arguments=args))

    assert run("a.trr", "b.trr")["result"]["duplicates_removed"] == 1
    assert run("other.xtc")["status"] == "ok"
    for paths in (("other.xtc", "a.trr"), ("a.trr", "other.xtc")):
        reply = run(*paths)
        assert reply["status"] == "blocked"
        result = reply["result"]
        assert result["blockers"] == ["md_trajectory_overlap_conflict"]
        assert "saved_profiles" in result["next_action"]
        assert not result["retry_permitted"] and "block_msd" not in result
        assert str(tmp_path) not in str(result)


def test_molecular_extract_times_follow_selected_clock(tmp_path):
    from chem_compute_md.online import TrajectoryContinuityError

    _water(tmp_path, 0, ["water.trr"], center=True)
    options = dict(
        paths=[str(tmp_path / "water.trr")], topology=str(tmp_path / "water.gro"),
        detail="msd", molecules=[WATER], discard_ps=0.375, stride=2,
        block_frames=5, msd_block_max_lag_frames=3, step_interval=1,
        step_clock=dict(dt_ps=0.125, origin_ps=0, max_step_gap=1),
        shell=dict(center=0, radius_nm=0.2),
    )
    base = analyze_segments(**options, extract=[2, 0, 2])
    timed = analyze_segments(
        **options, extract_times_ps=[0.875, 0.375, 0.875], resume_state=base["resume_state"]
    )
    assert timed["new_frames"] == 0
    assert timed["indexed_snapshots"] == base["indexed_snapshots"]
    assert [s["source_frame"] for s in timed["indexed_snapshots"]] == [7, 3, 7]
    for target in (0.125, 0.5, 0.7, np.nextafter(0.875, 1), 20):
        with pytest.raises(TrajectoryContinuityError, match="No unique retained frame"):
            analyze_segments(**options, extract_times_ps=[0.375, target])
    for patch in (dict(extract=[0]), dict(step_clock=None), dict(paths=options["paths"] * 2)):
        with pytest.raises(TrajectoryContinuityError, match="replaces extract"):
            analyze_segments(**(options | patch), extract_times_ps=[0.375])

    md = pytest.importorskip("mdtraj")
    with md.open(options["paths"][0]) as stream:
        xyz, time, step, box = stream.read()[:4]
    keep = step != 5
    gap = tmp_path / "gap.trr"
    with md.open(str(gap), "w") as stream:
        stream.write(xyz[keep], time=time[keep], step=step[keep], box=box[keep])
    with pytest.raises(TrajectoryContinuityError) as failure:
        analyze_segments(**(options | dict(paths=[str(gap)])), extract_times_ps=[0.375, 0.875])
    assert failure.value.code == "md_trajectory_step_discontinuity"
