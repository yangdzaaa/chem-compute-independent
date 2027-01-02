"""Resolve repeated water masses and constraints once; replay existing TRRs by seed."""

import asyncio
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import _router

ENGINE = "md_engine_openmm_run"


def _inputs(root):
    args = skill_example("chem-md-real-compute-runbook", ENGINE, case="local_checkpoint")
    args.pop("export_final_frame")
    for key in ("coordinate", "topology", "output_dir"):
        args[key] = str(root / args[key])
    # Molecule type deliberately differs from residue. Edges are constraints
    # only, and hydrogen masses are different from default elemental masses.
    Path(args["coordinate"]).write_text(
        "water\n6\n"
        "    1HOH      O    1   1.950   0.230   0.500\n"
        "    1HOH     H1    2   2.050   0.230   0.500\n"
        "    1HOH     H2    3   1.917   0.324   0.500\n"
        "    2HOH      O    4   0.900   1.220   1.500\n"
        "    2HOH     H1    5   1.000   1.220   1.500\n"
        "    2HOH     H2    6   0.867   1.314   1.500\n 2 2 2\n"
    )
    Path(args["topology"]).write_text(
        "[ defaults ]\n1 2 yes 0.5 0.5\n[ atomtypes ]\n"
        "OW 8 16 0.0 A 0.3166 0.65\nHW 1 1 0.0 A 0 0\n"
        "[ moleculetype ]\nWATBOX 2\n[ atoms ]\n"
        "1 OW 1 HOH O 1 -0.8476 16\n2 HW 1 HOH H1 1 0.4238 2\n3 HW 1 HOH H2 1 0.4238 2\n"
        "[ constraints ]\n1 2 1 0.1\n1 3 1 0.1\n2 3 1 0.1633\n"
        "[ system ]\nfixture\n[ molecules ]\nWATBOX 2\n"
    )
    return args


def _reference(md, paths):
    parts = []
    for path in paths:
        with md.open(path) as reader:
            xyz, _, _, cell = reader.read()[:4]
        # Orthorhombic control: MIC each bond in fractional coordinates,
        # then compute changes in fractional COM times the arrival lengths.
        lengths = np.diagonal(cell.astype(float), axis1=1, axis2=2)
        frac = xyz.astype(float).reshape(-1, 2, 3, 3) / lengths[:, None, None]
        origin = frac[:, :, 0]
        bonds = frac[:, :, 1:] - origin[:, :, None]
        com = origin + (bonds - np.rint(bonds)).sum(axis=2) / 10
        delta = np.diff(com, axis=0)
        displacement = (delta - np.rint(delta)) * lengths[1:, None]
        path_xyz = np.cumsum(np.concatenate([np.zeros_like(com[:1]), displacement]), axis=0)
        parts.append([((path_xyz[i:] - path_xyz[:-i]) ** 2).sum(axis=-1).mean() for i in (1, 2, 3)])
    return np.mean(parts, axis=0)


def test_openmm_msd_stdio(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    md = pytest.importorskip("mdtraj")
    monkeypatch.setenv("OPENMM_CPU_THREADS", "1")
    args = _inputs(tmp_path)
    plan = dict(
        molecule_type="WATBOX", block_frames=4, msd_block_max_lag_frames=3, fit_ps=[0.002, 0.006]
    )

    async def invoke():
        async with _router(tmp_path) as session:
            await session.call_tool("chem_compute_list_servers", {"compact": True})

            async def engine(**updates):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-engine", tool=ENGINE, arguments=args | updates),
                )
                result = reply.structuredContent
                assert result.get("result"), str(result)[:600]
                return result["result"]

            preview = await engine(execute=False, msd_handoff=plan)
            template = dict(
                name="WATBOX",
                start_index=0,
                count=2,
                masses_da=[16, 2, 2],
                bonds=[[0, 1], [0, 2], [1, 2]],
            )
            assert preview.get("msd_plan", {}).get("molecule_blocks") == [template], str(preview)[
                :600
            ]
            for overrides in [
                dict(molecule_type="HOH"),
                dict(block_frames=10),
                dict(fit_ps=[0.002, 0.005]),
            ]:
                invalid = await engine(msd_handoff=plan | overrides)
                assert invalid["status"] == "BLOCK"
            biased = await engine(
                msd_handoff=plan, distance_umbrella=dict(distance_pair=[0, 3], center=0.7, k=50)
            )
            assert "unbiased" in biased["diagnostic"]
            output = Path(args["output_dir"])
            assert not output.exists()
            partial = await engine(msd_handoff=plan)
            assert partial["status"] == "partial" and "analysis_inputs" not in partial, str(
                partial
            )[:600]

            def snapshot():
                return {p: p.stat().st_mtime_ns for p in output.rglob("*")}

            async def analyze(options):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-analysis", tool="md_analysis_interface", arguments=options),
                )
                data = reply.structuredContent
                assert data["status"] == "ok", str(data)[:600]
                return data["result"]

            frozen = snapshot()
            assert "progress_msd_inputs" not in await engine(max_segments=0)
            larger = await engine(max_segments=0, msd_handoff=plan | dict(block_frames=5))
            assert larger["status"] == "partial" and "progress_msd_inputs" not in larger
            checked = await engine(max_segments=0, msd_handoff=plan)
            assert "msd_block_review" not in checked
            assert "4 of 8" in checked["progress_msd_note"]
            assert checked["progress_msd_inputs"] == partial["progress_msd_inputs"]
            early = await analyze(checked["progress_msd_inputs"])
            assert snapshot() == frozen
            assert early["msd_comparison"]["candidate_diffusion_cm2_s"] is None
            assert all(run["frames"] == 4 for run in early["replicas"])
            record = Path(checked["replicas"][1]["segments"][0]["path"]).with_name("record.json")
            raw = record.read_bytes()
            legacy = json.loads(raw)
            del legacy["parent_checkpoint_sha256"]
            try:
                record.write_text(json.dumps(legacy))
                unverified = await engine(max_segments=0, msd_handoff=plan)
                assert (
                    unverified["replicas"][1]["checkpoint_chain"]["status"] == "unrecorded_parents"
                )
                assert "progress_msd_inputs" not in unverified
            finally:
                record.write_bytes(raw)
            staggered = await engine(advance_seeds=[11], msd_handoff=plan)
            assert [r["last_step"] for r in staggered["replicas"]] == [24, 16]
            assert "progress_msd_inputs" not in staggered and "analysis_inputs" not in staggered
            done = await engine()
            assert done["status"] == "ok" and "progress_msd_inputs" not in done, str(done)[:600]

            before = snapshot()
            replay = await engine(max_segments=0, msd_handoff=plan)
            assert (
                replay["verification_only"]
                and not replay["execution_performed"]
                and not replay["files_written"]
            )
            assert snapshot() == before
            inputs = replay["analysis_inputs"]
            assert (
                inputs["molecule_blocks"] == [template]
                and "molecule_blocks" not in inputs["replicas"][0]
            )
            assert (
                inputs["replicas"][0]["openmm_binding"]
                == done["replicas"][1]["interface_inputs"]["openmm_binding"]
            )
            review = replay["msd_block_review"]
            assert review["complete_blocks_per_seed"] == 2
            assert review["block_interval_support"] == "conditional_on_independence"
            assert "paths" not in review["overrides"]
            assert "msd_block_review" not in done
            one = await engine(max_segments=0, msd_handoff=plan | dict(block_frames=6))
            assert one["msd_block_review"]["block_interval_support"] == "insufficient_blocks"
            assert one["msd_block_review"]["pending_frames_per_seed"] == 2
            single = await analyze(one["analysis_inputs"] | one["msd_block_review"]["overrides"])
            for row in single["msd_comparison"]["replicas"]:
                assert row["fit"]["slope_ci95_nm2_ps"] is None
            reviewed = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server=review["server"],
                    tool=review["tool"],
                    arguments=replay[review["base_arguments"]] | review["overrides"],
                ),
            )
            diagnostic = reviewed.structuredContent["result"]
            assert not diagnostic["scientific_qualification_passed"]
            ref = diagnostic["msd_comparison"]
            assert all(row["fit"]["slope_ci95_nm2_ps"] for row in ref["replicas"])
            handoff = ref["fit_handoff"]
            fitted = await session.call_tool(
                "chem_compute_call_tool", dict(server="md-analysis", **handoff)
            )
            estimate = fitted.structuredContent["result"]
            assert estimate["estimate_only"] and not estimate["can_promote_to_claim_evidence"]
            assert estimate["msd_fit_diagnostics"]["candidate_diffusion_cm2_s"] == pytest.approx(
                ref["slope_nm2_ps"] * 0.01 / 6
            )
            result = await analyze(inputs)
            assert ref["msd_nm2"] == result["msd_comparison"]["msd_nm2"]
            resumed = await analyze(inputs | dict(resume_state=early["resume_state"]))
            assert resumed["msd_comparison"] == result["msd_comparison"]
            for run in resumed["replicas"]:
                assert run["recovery"]["reused_selected_frames"] == 4
                assert run["recovery"]["processed_segments"] == [1]
                assert run["recovery"]["replayed_time_ps"] == pytest.approx([0.018, 0.024])
            # Reuse the same clock, ensemble, trajectory and compact constraint graph.
            fit_inputs = {
                k: v
                for k, v in inputs.items()
                if k not in ("msd_block_max_lag_frames", "block_frames", "msd_comparison")
            } | dict(detail="alignment", alignment=[5, 3, 4], chunk_frames=2)

            # Revisit the same water oxygens, without MSD-specific options or new MD.
            from chem_compute_md.interface_profile_statistics import capture_profile
            from chem_compute_md.interface_report import compare_profiles

            radial = {
                k: v
                for k, v in fit_inputs.items()
                if k not in ("molecule_blocks", "molecule_blocks_sha256", "alignment")
            } | dict(
                detail="rdf",
                rdf_sites=dict(reference=[0, 3], neighbors=[0, 3]),
                rdf_edges_nm=[0, 0.4, 0.8],
            )
            full = await analyze(radial)
            tail = await analyze(radial | dict(discard_ps=0.014, stride=3))
            a, b = compare_profiles(
                [capture_profile(full), capture_profile(tail)],
                [dict(label="full"), dict(label="tail")],
                None,
            )["conditions"]
            assert a["shared_source_with"] == ["tail"] and b["shared_source_with"] == ["full"]
            assert not a["shared_geometry"]
            for motion_run, structure, cut in zip(
                result["replicas"], a["runs"], b["runs"], strict=True
            ):
                assert structure["sampled_geometry_sha256"] == motion_run["sampled_geometry_sha256"]
                assert cut["trajectory_source"]["verified_segments"] == 2
                assert cut["rdf_sampling"] == dict(
                    saved_interval_steps=2,
                    selected_interval_steps=6,
                    selected_interval_ps=0.006,
                    selected_step_range=[14, 20],
                    selected_time_range_ps=[0.014, 0.020],
                )

            async def fit(**updates):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(
                        server="md-analysis",
                        tool="md_analysis_interface",
                        arguments=fit_inputs | updates,
                    ),
                )
                return reply.structuredContent

            response = await fit()
            assert response["status"] == "ok", str(response)[:850]
            for row in response["result"]["replicas"]:
                assert row["openmm_binding"]["status"] == "verified"
                assert row["molecule_blocks_sha256"] == inputs["molecule_blocks_sha256"]
                assert row["aligned"]["image_policy"] == "bond_graph"
                assert row["aligned"]["indices"] == [5, 3, 4]
                # Three constrained lengths make a rigid triangle even though the
                # water translates and rotates in each production trajectory.
                assert max(row["aligned"]["rmsd_nm"]) < 1e-5
                assert max(row["aligned"]["rmsf_nm"]) < 1e-5
            assert "one resolved TOP" in str(await fit(alignment=[1, 3, 4]))
            other = dict(template, name="OTHER")
            assert "template" in str(await fit(molecule_blocks=[other]))
            assert "every seed" in str(
                await fit(
                    replicas=[
                        {k: v for k, v in inputs["replicas"][0].items() if k != "openmm_binding"}
                    ]
                )
            )
            assert snapshot() == before
            estimates = []
            for segment, row in zip([inputs, *inputs["replicas"]], result["replicas"], strict=True):
                assert row["openmm_binding"]["status"] == "verified"
                block = row["block_msd"]
                assert "mobile_atom_indices" not in block and "molecules" not in block
                assert block["directional"]["origin_molecule_pairs_per_block"] == [6, 4, 2]
                reference = _reference(md, segment["paths"])
                np.testing.assert_allclose(block["nonaffine_msd_nm2"], reference, atol=1e-14)
                estimates.append(reference)
            motion = result["msd_comparison"]
            assert motion["observable"] == "molecular_com_self_msd"
            assert motion["fit_status"] == "descriptive_slope_only"
            assert motion["candidate_diffusion_cm2_s"] is None and "fit_handoff" not in motion
            assert "fit" not in block["directional"]["nonaffine"]["total"]
            assert motion["fit_lag_ps"] == pytest.approx([0.002, 0.004, 0.006])
            np.testing.assert_allclose(motion["msd_nm2"], np.mean(estimates, axis=0), atol=1e-14)
            np.testing.assert_allclose(
                motion["sem_nm2"], abs(estimates[0] - estimates[1]) / 2, atol=1e-14
            )
            assert not result["scientific_qualification_passed"]
            report = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool="md_analysis_interface",
                    arguments=inputs
                    | dict(
                        project_root=str(tmp_path),
                        execute=True,
                        profile_report=dict(label="Water", destination="review"),
                    ),
                ),
            )
            reviewed = report.structuredContent
            assert reviewed["status"] == "ok", str(reviewed)[:600]
            condition = reviewed["result"]["profile_report"]["conditions"][0]
            assert condition["msd_comparison"] == motion
            with (tmp_path / "review/msd.csv").open() as stream:
                table = list(csv.DictReader(stream))
            assert len(table) == 9
            assert {(r["mobile_atom_count"], r["mobile_molecule_count"]) for r in table} == {
                ("6", "2")
            }
            assert "2 molecular COMs" in (tmp_path / "review/msd-0.plot.json").read_text()

            # The early trajectory and complete trajectory have different overall
            # digests but reuse the same first production segment for each seed.
            prefix = json.dumps(early).encode()
            (tmp_path / "prefix.json").write_bytes(prefix)
            diagnosis = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool="md_analysis_interface",
                    arguments=dict(
                        project_root=str(tmp_path),
                        saved_profiles=[
                            dict(
                                label="Water",
                                path="review/profile-0.json",
                                sha256=condition["profile_sha256"],
                            ),
                            dict(
                                label="First segment",
                                path="prefix.json",
                                sha256=hashlib.sha256(prefix).hexdigest(),
                            ),
                        ],
                        msd_comparison=dict(
                            basis="nonaffine", component="total", fit_ps=[0, 0.006]
                        ),
                    ),
                ),
            )
            complete, initial = diagnosis.structuredContent["result"]["profile_report"]["conditions"]
            assert complete["shared_geometry"] == initial["shared_geometry"] == []
            assert complete["shared_source_with"] == ["First segment"]
            assert initial["shared_source_with"] == ["Water"]
            for row in complete["runs"]:
                assert row["trajectory_source"]["verified_segments"] == 2
                assert "verified_segments_sha256" not in row
            refit = complete["msd_comparison"]
            # The very short run is a ballistic control, not a D measurement.
            expected = np.polyfit(
                np.log([0.002, 0.004, 0.006]), np.log(np.mean(estimates, axis=0)), 1
            )[0]
            assert expected > 1.8
            assert motion["mean_fit"]["log_log_exponent"] == pytest.approx(expected)
            assert refit["mean_fit"]["log_log_exponent"] == pytest.approx(expected)
            assert refit["candidate_diffusion_cm2_s"] is None and "fit_handoff" not in refit

    asyncio.run(invoke())


@pytest.mark.parametrize("export", [True, False])
def test_molecular_snapshot_symbols(tmp_path, monkeypatch, export):
    pytest.importorskip("openmm")
    pytest.importorskip("mdtraj")
    monkeypatch.setenv("OPENMM_CPU_THREADS", "1")
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    from mcp_router_call import chem_compute_call_tool

    args = _inputs(tmp_path)
    args.update(
        max_segments=2,
        seeds=[7],
        export_final_frame=export,
        msd_handoff=dict(molecule_type="WATBOX", block_frames=4, msd_block_max_lag_frames=3),
    )
    run = chem_compute_call_tool(dict(server="md-engine", tool=ENGINE, arguments=args))["result"]
    assert ("final_frame" in run["replicas"][0]) is export
    replay = chem_compute_call_tool(
        dict(
            server="md-engine",
            tool=ENGINE,
            arguments=args | dict(max_segments=0, export_final_frame=False),
        )
    )["result"]
    assert replay["verification_only"] and not replay["files_written"]
    assert replay["analysis_inputs"] == run["analysis_inputs"]
    result = chem_compute_call_tool(
        dict(
            server="md-analysis",
            tool="md_analysis_interface",
            arguments=replay["analysis_inputs"]
            | dict(discard_ps=0.014, extract=[2, 1], shell=dict(center=0, radius_nm=0.25)),
        )
    )["result"]
    assert result["openmm_binding"]["status"] == "verified"
    assert result["block_msd"]["element_source"] == "verified_openmm"
    mismatch = chem_compute_call_tool(
        dict(
            server="md-analysis",
            tool="md_analysis_interface",
            arguments=replay["analysis_inputs"] | dict(topology_symbols=["N", "H", "H", "O", "H", "H"]),
        )
    )
    assert "conflict with OpenMM TOP" in str(mismatch)
    assert [
        (s["source_segment"], s["source_frame"], s["joined_frame"], s["step"], s["time_ps"])
        for s in result["indexed_snapshots"]
    ] == [(1, 0, 4, 18, 0.018), (0, 3, 3, 16, 0.016)]
    for frame in result["indexed_snapshots"]:
        a, b = frame["whole_molecules"]
        assert a["particle_ids"] == [0, 1, 2] and b["particle_ids"] == [3, 4, 5]
        assert a["symbols"] == b["symbols"] == ["O", "H", "H"]
        assert frame["shell"]["symbols"] == a["symbols"]
        assert frame["shell"]["particle_ids"] == a["particle_ids"]
        o, h, _ = np.asarray(a["positions_nm"])
        assert o[0] < frame["cell_nm"][0][0] < h[0]
        assert np.linalg.norm(o - h) * frame["nm_to_angstrom"] == pytest.approx(1, abs=1e-3)


def test_disjoint_repeated_templates():
    from chem_compute_md.msd_sites import expand_blocks

    ion = dict(name="ion", count=1, start_index=0, masses_da=[7], bonds=[])
    water = dict(name="water", count=2, start_index=1, masses_da=[16, 2, 2], bonds=[[0, 1], [0, 2]])
    resolved = list(expand_blocks([ion, water], 7))
    assert resolved[0]["atom_index"] == 0
    assert resolved[1]["bonds"] == [[1, 2], [1, 3]]
    assert resolved[2]["bonds"] == [[4, 5], [4, 6]]
    assert list(expand_blocks([ion, water], 7, anchor=6)) == [resolved[2]]
    assert list(expand_blocks([dict(water, count=100000)], 300001, anchor=300000)) == [
        dict(bonds=[[299998, 299999], [299998, 300000]], masses_da=[16, 2, 2])
    ]
    for changes in [
        dict(start_index=0),
        dict(start_index=2),
        dict(bonds=[[0, 1], [0, 3]]),
        dict(bonds=[]),
    ]:
        with pytest.raises(ValueError):
            list(expand_blocks([ion, water | changes], 7))


def test_water_with_virtual_site_msd(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    md = pytest.importorskip("mdtraj")
    monkeypatch.setenv("OPENMM_CPU_THREADS", "1")
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    from mcp_router_call import chem_compute_call_tool

    args = _inputs(tmp_path)
    args.update(max_segments=2, seeds=[11])
    args["protocol"].update(production_ensemble="nvt")
    args["msd_handoff"] = dict(molecule_type="WATBOX", block_frames=4, msd_block_max_lag_frames=3)
    gro, top = Path(args["coordinate"]), Path(args["topology"])
    rows = gro.read_text().splitlines()
    rows[1] = "8"
    for i in (5, 2):
        rows.insert(i + 3, rows[i][:10] + "   MW" + rows[i][15:])
    for i in range(2, 10):
        rows[i] = rows[i][:15] + f"{i - 1:5d}" + rows[i][20:]
    gro.write_text("\n".join(rows) + "\n")
    source = (
        top.read_text()
        .replace("[ moleculetype ]", "MW 0.00 0.00 A 0.00 0.00\n[ moleculetype ]")
        .replace("O 1 -0.8476", "O 1 0")
        .replace(
            "[ constraints ]",
            "4 MW 1 HOH MW 1 -0.8476 0\n[ exclusions ]\n"
            "1 2 3 4\n2 1 3 4\n3 1 2 4\n4 1 2 3\n[ constraints ]",
        )
    )

    def engine(**updates):
        return chem_compute_call_tool(
            dict(server="md-engine", tool=ENGINE, arguments=args | updates)
        )["result"]

    top.write_text(source)
    assert "invalid particle mass" in engine(execute=False)["diagnostic"]
    top.write_text(
        source.replace("[ exclusions ]", "[ virtual_sites3 ]\n4 1 2 3 1 0.1 0.1\n[ exclusions ]")
    )
    run = engine(export_final_gro=True)
    assert run["status"] == "ok", str(run)[:500]
    exported = run["replicas"][0]["final_gro"]
    assert "not measured velocities" in exported["velocity_scope"]
    assert "half-step" in exported["velocity_convention"]
    assert exported["virtual_site_blocks"] == [
        dict(name="WATBOX", start_index=0, count=2, atoms_per_molecule=4, virtual_sites_local=[3])
    ]
    original = Path(exported["path"]).read_bytes()
    replay = engine(export_final_gro=True)
    assert not replay["execution_performed"] and not replay["files_written"]
    assert replay["replicas"][0]["final_gro"] == exported | dict(reused=True)
    assert Path(exported["path"]).read_bytes() == original
    inputs = run["analysis_inputs"]
    assert inputs == engine(max_segments=0)["analysis_inputs"]
    assert "atomic_numbers_sha256" not in inputs["openmm_binding"]
    (template,) = inputs["molecule_blocks"]
    assert template["virtual_sites_local"] == [3]
    assert template["masses_da"] == [16, 2, 2]

    def analyze(options):
        return chem_compute_call_tool(
            dict(server="md-analysis", tool="md_analysis_interface", arguments=options)
        )

    assert "bound OpenMM" in str(
        analyze({k: v for k, v in inputs.items() if k != "molecule_blocks_sha256"})
    )
    assert "template" in str(
        analyze(
            inputs
            | dict(
                molecule_blocks=[
                    template | dict(virtual_sites_local=[2], bonds=[[0, 1], [0, 3], [1, 3]])
                ]
            )
        )
    )
    result = analyze(inputs | dict(extract=[0]))["result"]
    a, b = result["indexed_snapshots"][0]["whole_molecules"]
    assert a["particle_ids"] == [0, 1, 2] and b["particle_ids"] == [4, 5, 6]
    assert "symbols" not in a and "symbols" not in b
    block = result["block_msd"]
    assert block["directional"]["origin_molecule_pairs_per_block"] == [6, 4, 2]
    # The OpenMM writer stores whole molecules in original images. Use direct
    # Cartesian weighted COMs for the fixed NVT box, not the analysis graph.
    expected = []
    for path in inputs["paths"]:
        with md.open(path) as reader:
            xyz, _, _, cell = reader.read()[:4]
        assert np.any((xyz[:, 0, 0] < cell[:, 0, 0]) & (xyz[:, 1, 0] > cell[:, 0, 0]))
        centers = np.average(xyz.astype(float).reshape(-1, 2, 4, 3), axis=2, weights=[16, 2, 2, 0])
        expected.append(
            [((centers[i:] - centers[:-i]) ** 2).sum(axis=-1).mean() for i in (1, 2, 3)]
        )
    np.testing.assert_allclose(block["nonaffine_msd_nm2"], np.mean(expected, axis=0), atol=1e-14)


def test_virtual_site_offsets_do_not_compact_particle_indices():
    from chem_compute_md.msd_sites import expand_blocks

    block = dict(start_index=1, count=2, masses_da=[1, 2], bonds=[[0, 2]], virtual_sites_local=[1])
    assert list(expand_blocks([block], 7, anchor=6)) == [dict(masses_da=[1, 2], bonds=[[4, 6]])]
    one = block | dict(masses_da=[3], bonds=[], virtual_sites_local=[0])
    assert [r["atom_index"] for r in expand_blocks([one], 5)] == [2, 4]
    for offsets in ([0, 0], [-1], [3]):
        with pytest.raises(ValueError, match="virtual site offsets"):
            list(expand_blocks([block | dict(virtual_sites_local=offsets)], 9))


@pytest.mark.parametrize("unicode_path", [False, True])
def test_native_gromacs_water_names(tmp_path, monkeypatch, unicode_path):
    pytest.importorskip("openmm")
    md = pytest.importorskip("mdtraj")
    monkeypatch.setenv("OPENMM_CPU_THREADS", "1")
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    from mcp_router_call import chem_compute_call_tool

    args = _inputs(tmp_path)
    args.update(max_segments=2, seeds=[11], export_final_gro=True)
    args["msd_handoff"] = dict(molecule_type="WATBOX", block_frames=4, msd_block_max_lag_frames=3)
    top, gro = Path(args["topology"]), Path(args["coordinate"])
    top.write_text(top.read_text().replace("HOH O ", "SOL OW ").replace("HOH H", "SOL HW"))

    def engine(**updates):
        return chem_compute_call_tool(
            dict(server="md-engine", tool=ENGINE, arguments=args | updates)
        )["result"]

    # Legacy OpenMM names for the same source TOP remain valid.
    normalized = engine(execute=False)
    assert normalized["status"] == "planned"
    rows = gro.read_text().splitlines()
    for i in range(6):
        label = ["OW", "HW1", "HW2"][i % 3]
        rows[i + 2] = rows[i + 2][:5] + "SOL  " + f"{label:>5}" + rows[i + 2][15:]
    source = "\n".join(rows) + "\n"
    for wrong in (
        source.replace("HW1", "tmp").replace("HW2", "HW1").replace("tmp", "HW2"),
        source.replace("HW1", " H1", 1),
        source.replace("SOL", "ION", 1),
    ):
        gro.write_text(wrong)
        assert engine(execute=False)["status"] == "BLOCK"
    gro.write_text(source)
    assert (
        engine(execute=False)["topology"]["system_sha256"]
        == normalized["topology"]["system_sha256"]
    )
    if unicode_path:
        pytest.importorskip("MDAnalysis")
        target = tmp_path / "03_计算" / "水"
        target.parent.mkdir()
        args["output_dir"] = str(target)
        started = engine(max_segments=1)
        assert started["status"] == "partial"
        assert started["replicas"][0]["new_segments"] == 1
    done = engine()
    assert done["status"] == "ok", str(done)[:500]
    export = done["replicas"][0]["final_gro"]
    assert "virtual_site_blocks" not in export
    assert [r[:20] for r in Path(export["path"]).read_text().splitlines()[2:-1]] == [
        r[:20] for r in rows[2:-1]
    ]
    assert engine(execute=False, **export["structure_inputs"])["status"] == "planned"
    from packages.chem_compute_md.tests.test_gromacs_pipeline_submit import request

    gmx = request(tmp_path, tmp_path / "staged")
    options = {k: gmx["pipeline"][k] for k in ("mdp", "seeds")}

    def preflight(check, topology=top):
        return chem_compute_call_tool(
            dict(
                server="md-engine",
                tool="md_system_preflight",
                arguments=dict(
                    coordinate_ref=export["path"],
                    topology_ref=str(topology),
                    system_asset_ref="water",
                    backend_profile_ref="gmx",
                    box_ref="water-box",
                    force_field_ref="water-top",
                    parameters=dict(openmm_check=check, gromacs_pipeline=options),
                ),
            )
        )["result"]

    assert preflight(False)["status"] == "BLOCK"
    wrapper = tmp_path / "wrapper.top"
    wrapper.write_text(f'#include "{top.name}"\n')
    assert "include" in preflight(True, wrapper)["diagnostic"]
    checked = preflight(True)
    assert checked["status"] == "PASS", str(checked.get("diagnostic"))
    staging = checked["pipeline"]["staging"]
    assert not staging["files_staged"]
    gmx.update(staging["engine_inputs"], operation="preview")
    assert gmx["expected_input_identity"]["final.gro"]["sha256"] == export["sha256"]
    assert gmx["expected_input_identity"][top.name]["sha256"] == export["topology_sha256"]
    preview = chem_compute_call_tool(
        dict(server="md-engine", tool="md_engine_gromacs_run", arguments=gmx)
    )["result"]
    assert preview["status"] == "planned", str(preview.get("blockers"))
    assert not preview["submission_performed"] and not (tmp_path / "staged").exists()
    script = preview["plan"]["pipeline"]["replicas"][0]["bash"]
    assert f"-c final.gro -r final.gro -p {top.name}" in script
    assert str(tmp_path) not in script
    inputs = done["analysis_inputs"]
    result = chem_compute_call_tool(
        dict(server="md-analysis", tool="md_analysis_interface", arguments=inputs)
    )["result"]
    paths = inputs["paths"]
    if unicode_path:
        from chem_compute_md.online import check_trr_records
        from MDAnalysis.lib.formats.libmdaxdr import TRRFile

        assert done["replicas"][0]["reused_segments"] == 1
        replay = engine(max_segments=0, export_final_gro=False)
        assert not replay["execution_performed"]
        assert replay["analysis_inputs"] == inputs
        ascii_paths = []
        for i, path in enumerate(paths):
            assert check_trr_records(path, 6) == 4
            with TRRFile(path, "r") as source:
                assert all(frame.hasx and not frame.hasv and not frame.hasf for frame in source)
            copy = tmp_path / f"segment-{i}.trr"
            copy.write_bytes(Path(path).read_bytes())
            ascii_paths.append(str(copy))
        paths = ascii_paths
    np.testing.assert_allclose(
        result["block_msd"]["nonaffine_msd_nm2"], _reference(md, paths), atol=1e-14
    )


def test_openmm_aliases_to_grompp(tmp_path, monkeypatch):
    """Handoff uses resolved labels, not a grompp warning override."""
    import shlex
    import shutil
    import subprocess

    pytest.importorskip("openmm")
    pytest.importorskip("mdtraj")
    from openmm import app, unit

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    from mcp_router_call import chem_compute_call_tool

    def call(tool, arguments):
        return chem_compute_call_tool(dict(server="md-engine", tool=tool, arguments=arguments))[
            "result"
        ]

    args = _inputs(tmp_path)
    args.update(max_segments=2, seeds=[11])
    args["protocol"]["production_ensemble"] = "nvt"
    top, gro = Path(args["topology"]), Path(args["coordinate"])
    original = gro.read_bytes()
    text = top.read_text().replace("HOH O ", "SOL OW ").replace("HOH H", "SOL HW")
    top.write_text(
        text.split("[ constraints ]")[0]
        + "[ settles ]\n1 1 0.1 0.1633\n[ exclusions ]\n1 2 3\n2 1 3\n3 1 2\n[ system ]"
        + text.split("[ system ]")[1]
    )
    plan = skill_example(
        "chem-md-real-compute-runbook", "md_system_preflight", case="gromacs_contiguous_trr"
    )["parameters"]["gromacs_pipeline"]

    def preflight(path):
        return call(
            "md_system_preflight",
            dict(
                coordinate_ref=str(path),
                topology_ref=str(top),
                system_asset_ref="water",
                backend_profile_ref="gmx",
                box_ref="water-box",
                force_field_ref="water-top",
                parameters=dict(openmm_check=True, gromacs_pipeline=plan),
            ),
        )

    original_check = preflight(gro)
    assert original_check["status"] == "BLOCK" and "aliases" in original_check["diagnostic"]
    run = call(ENGINE, args)
    assert run["status"] == "ok"
    old = Path(run["replicas"][0]["segments"][-1]["checkpoint_path"]).parent.parent / "final.gro"
    old.write_bytes(original)
    args["export_final_gro"] = True
    replay = call(ENGINE, args)
    assert replay["files_written"] and not replay["execution_performed"]
    exported = replay["replicas"][0]["final_gro"]
    assert exported["label_source"] == "resolved_top_replacing_openmm_aliases"
    final = Path(exported["path"])
    assert final.parent == old.parent and old.read_bytes() == gro.read_bytes() == original
    assert call(ENGINE, args)["replicas"][0]["final_gro"]["reused"]
    parsed = app.GromacsGroFile(str(final))
    assert parsed.atomNames == ["OW", "HW1", "HW2"] * 2
    assert parsed.residueNames == ["SOL"] * 6
    checked = preflight(final)
    assert checked["status"] == "PASS"
    script = checked["pipeline"]["replicas"][0]["bash"]
    first = next(line for line in script.splitlines() if line.startswith("gmx grompp "))
    assert "-maxwarn" not in first
    if shutil.which("gmx"):
        shutil.copyfile(final, tmp_path / final.name)
        (tmp_path / "r17_em.mdp").write_text(plan["mdp"]["em"])
        subprocess.run(shlex.split(first), cwd=tmp_path, check=True, timeout=30)
        subprocess.run(
            ["gmx", "editconf", "-f", "r17_em.tpr", "-o", "from_tpr.gro"],
            cwd=tmp_path,
            check=True,
            timeout=30,
        )
        check = app.GromacsGroFile(str(tmp_path / "from_tpr.gro"))
        assert check.atomNames == parsed.atomNames
        np.testing.assert_allclose(
            check.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
            parsed.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
            atol=0.00051,
        )
        np.testing.assert_allclose(
            check.getPeriodicBoxVectors().value_in_unit(unit.nanometer),
            parsed.getPeriodicBoxVectors().value_in_unit(unit.nanometer),
            atol=0.000006,
        )
        # Parse the three dynamics decks independently against this same geometry,
        # without simulating any prior stage or claiming checkpoint continuity.
        for stage in ("nvt", "npt", "production"):
            mdp = plan["mdp"][stage]
            if stage == "nvt":
                mdp += "\ngen-seed = 17"
            (tmp_path / f"{stage}.mdp").write_text(mdp + "\n")
            subprocess.run(
                [
                    "gmx",
                    "grompp",
                    "-f",
                    f"{stage}.mdp",
                    "-c",
                    final.name,
                    "-p",
                    top.name,
                    "-o",
                    f"{stage}.tpr",
                    "-po",
                    f"{stage}.processed.mdp",
                ],
                cwd=tmp_path,
                check=True,
                timeout=30,
            )


def test_preflight_summary_distinguishes_rebuild_from_checkpoint(tmp_path):
    pytest.importorskip("openmm")
    from mcp.client.stdio import stdio_client
    from packages.chem_compute_core.tests._mcp_test_helpers import router_stdio_parameters

    from mcp import ClientSession

    server = router_stdio_parameters(
        tmp_path, OPENMM_CPU_THREADS="1", CHEM_COMPUTE_RESPONSE_MODE="bounded"
    )
    args = _inputs(tmp_path)
    args.update(max_segments=2, seeds=[11], export_final_gro=True)
    plan = skill_example(
        "chem-md-real-compute-runbook", "md_system_preflight", case="gromacs_contiguous_trr"
    )["parameters"]["gromacs_pipeline"]

    async def invoke():
        async with stdio_client(server) as stream, ClientSession(*stream) as client:
            await client.initialize()
            reply = await client.call_tool(
                "chem_compute_call_tool", dict(server="md-engine", tool=ENGINE, arguments=args)
            )
            export = reply.structuredContent["result"]["replicas"][0]["final_gro"]
            top = Path(args["topology"])
            alternate = tmp_path / "different.top"
            alternate.write_text(top.read_text().replace("0.3166 0.65", "0.3166 0.60"))
            assert export["nonbonded_method"] == "CutoffPeriodic"

            async def review(path, receipt):
                request = dict(
                    coordinate_ref=export["path"], topology_ref=str(path),
                    system_asset_ref="water", backend_profile_ref="gmx", box_ref="water-box",
                    force_field_ref="same-label",
                    parameters=dict(openmm_check=True, openmm_final_gro=receipt, gromacs_pipeline=plan),
                )
                reply = await client.call_tool(
                    "chem_compute_call_tool",
                    dict(server="md-engine", tool="md_system_preflight",
                         fields=["force_field_ref"], arguments=request),
                )
                result = reply.structuredContent["result"]
                assert result["status"] == "PASS" and result["force_field_ref"] == "same-label"
                brief = json.loads(reply.content[0].text)
                assert brief["full_result"] == "structuredContent"
                text = brief["result"]
                assert result["warnings"] == text["warnings"]
                assert "not an OpenMM checkpoint" in text["warnings"][0]
                identity = result["identity"]
                assert not identity["hamiltonian_equivalence_verified"]
                assert identity["coordinate_matches_export"]
                assert identity["topology_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
                assert identity["topology_sha256"] in text["warnings"][0]
                return result

            base = await review(top, export)
            assert base["identity"]["topology_matches_export"]
            assert base["identity"]["export_cutoff_nm"] == args["protocol"]["cutoff_nm"]
            assert "CutoffPeriodic" in base["warnings"][-1] and "coulombtype=pme" in base["warnings"][-1]
            changed = await review(alternate, export)
            assert not changed["identity"]["topology_matches_export"]
            assert "topology SHA-256 differs" in changed["warnings"][1]
            plan["mdp"]["production"] = plan["mdp"]["production"].replace("PME", "Cut-off")
            legacy = {k: v for k, v in export.items() if k not in ("nonbonded_method", "cutoff_nm")}
            other = await review(top, legacy)
            assert other["identity"]["export_nonbonded_method"] is None
            assert "coulombtype=cut-off" in other["warnings"][-1]

    asyncio.run(invoke())


def test_declared_nonbonded_comparison_is_not_tpr_equivalence():
    mm = pytest.importorskip("openmm")
    from chem_compute_md.gromacs_request_plan import openmm_input_review
    from chem_compute_md.openmm_gro import nonbonded_settings

    plan = skill_example(
        "chem-md-real-compute-runbook", "md_system_preflight", case="gromacs_contiguous_trr"
    )["parameters"]["gromacs_pipeline"]
    original = plan["mdp"]["production"]
    system = mm.System()
    force = mm.NonbondedForce()
    force.setNonbondedMethod(force.CutoffPeriodic)
    force.setReactionFieldDielectric(51.0)
    force.setUseDispersionCorrection(True)
    system.addForce(force)
    old = dict(status="verified", nonbonded_method="CutoffPeriodic", cutoff_nm=0.8)
    new = old | nonbonded_settings(system)
    assert new["reaction_field_dielectric"] == 51 and new["use_dispersion_correction"] is True

    def compare(receipt, deck):
        plan["mdp"]["production"] = deck
        checked = dict(coordinate_sha256="1" * 64, topology_sha256="2" * 64)
        out = openmm_input_review(checked, plan, receipt)
        assert not out["identity"]["hamiltonian_equivalence_verified"]
        assert plan["mdp"]["production"] == deck
        return out["identity"]["production_nonbonded_comparison"]

    pme = original + "\nDispCorr=no\nvdw-type=Cut-off\n"
    legacy = compare(old, pme)
    assert legacy["electrostatics"] == "different"
    assert legacy["dispersion_energy"] == "unknown"
    assert compare(new, original)["dispersion_energy"] == "unknown"
    assert compare(new, pme)["dispersion_energy"] == "different"
    rf = original.replace("PME", "Reaction-Field") + "\nDispCorr=EnerPres\nepsilon-rf=51\n"
    match = compare(new, rf)
    assert match["electrostatics"] == "same_family_only"
    assert match["epsilon-rf"] == "same_value"
    assert match["dispersion_energy"] == "same_switch_only"
    assert compare(new, rf.replace("rf=51", "rf=0"))["epsilon-rf"] == "different"
    assert compare({}, pme)["electrostatics"] == "unknown"


def test_msd_plan_preserves_explicit_top_elements_only(tmp_path):
    pytest.importorskip("openmm")
    md = pytest.importorskip("mdtraj")
    from chem_compute_md.openmm_run import run_openmm
    from chem_compute_md.trajectory_sites import xdr_elements

    args = _inputs(tmp_path)
    args.update(execute=False, msd_handoff=dict(
        molecule_type="WATBOX", block_frames=4, msd_block_max_lag_frames=3,
    ))
    symbols = run_openmm(args)["msd_plan"]["topology_symbols"]
    assert symbols == ["O", "H", "H"] * 2
    digest = hashlib.sha256(bytes([8, 1, 1] * 2)).hexdigest()
    top = md.load_topology(args["coordinate"])
    assert xdr_elements(top, symbols, None, digest) == (symbols, "verified_openmm")
    with pytest.raises(ValueError, match="conflict with OpenMM"):
        xdr_elements(top, symbols[::-1], None, digest)
    path = Path(args["topology"])
    # The parser can still recognize H1/H2, but its guess isn't a TOP declaration.
    path.write_text(path.read_text().replace("HW 1 1 0.0", "HW 1 0.0"))
    assert "topology_symbols" not in run_openmm(args)["msd_plan"]
