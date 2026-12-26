"""Use the unified source MCP router for offline modeling and file handoffs."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
import sys
from contextlib import contextmanager
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    persistent_authority_fixture,
    skill_example,
    start_mcp_server,
)
from ase.io import read, write
from chem_compute_vasp.modeling import LocalStructureSnapshot as Snapshot
from chem_compute_vasp.modeling.adapters import snapshot_to_ase
from chem_compute_vasp.modeling.screening import CandidateManifestEntry, CandidateStructureManifest
from jsonschema import validate


def _example(name, case, tmp_path=None):
    example = skill_example("chem-scientific-modeling", name, case=case)
    assert example["server"] == name.split("_")[0]
    arguments = example["arguments"]
    if tmp_path is not None:
        for key, value in arguments.items():
            if isinstance(value, str) and value.startswith("/project/"):
                arguments[key] = str(tmp_path / value.removeprefix("/project/"))
    return arguments


@contextmanager
def _router(root: Path, *, controlled=False):
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(root),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(root),
        "CHEM_COMPUTE_PYTHON_MAIN": sys.executable,
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
    }
    options = {}
    if controlled:
        db, auth = persistent_authority_fixture(root)
        env["CHEM_COMPUTE_AUTHORITY_DB"] = str(db)
        options.update(execution_mode="controlled", decision_context=auth)
    process = start_mcp_server("compute", env_overrides=env)
    sequence = itertools.count(2)

    def call(name, **arguments):
        return call_mcp_tool(process, name, arguments, next(sequence))

    def invoke(name, arguments, *, context=None, reject=None):
        server = name.split("_", 1)[0]
        spec = call("chem_compute_list_tools", server=server, tool=name, detail="input")
        [tool] = spec["tools"]
        assert tool["name"] == name
        validate(arguments, tool["inputSchema"])
        envelope = call(
            "chem_compute_call_tool",
            server=server,
            tool=name,
            arguments=arguments,
            **({"decision_context": context} if context else options),
        )
        result = envelope.get("result") or envelope
        if reject:
            assert result["status"].lower() in {"error", "block", "blocked"}
            assert reject in json.dumps(result)
        return result

    try:
        initialize_mcp(process)
        assert {"structure", "vasp"}.issubset(
            call("chem_compute_list_servers", compact=True)["servers"]
        )
        yield invoke
    finally:
        process.stdin.close()
        process.wait(timeout=15)


def test_local_atomsk_supercell_matches_periodic_distances(tmp_path):
    if not shutil.which(os.getenv("CHEM_COMPUTE_COMMAND_ATOMSK", "atomsk")):
        pytest.skip("native Atomsk unavailable")
    name = "structure_run_atomsk"
    args = _example(name, "cu_supercell", tmp_path)
    folder = Path(args["workdir"])
    folder.mkdir()
    with _router(tmp_path) as run:
        result = run(name, args)
    assert result["status"] == "completed"
    assert result["env_id"] == ("windows-wrapper" if os.name == "nt" else "local-command")
    atoms = read(folder / "POSCAR", format="vasp")
    assert atoms.get_chemical_formula() == "Cu8"
    assert atoms.cell.lengths() == pytest.approx([7.2, 3.6, 3.6])
    distances = atoms.get_all_distances(mic=True)
    assert distances[np.triu_indices(8, 1)].min() == pytest.approx(3.6 / np.sqrt(2))


def test_scan_mode_cluster_and_input_recovery(tmp_path):
    pytest.importorskip("rdkit")
    trajectory = tmp_path / "scan.xyz"
    trajectory.write_text("2\nA\nC 0 0 0\nO 0 0 1.14\n2\nB\nC 0 0 0\nO 0 0 1.5\n")
    (tmp_path / "Cu4.xyz").write_text(
        "4\nCu\nCu 1.25 0.72 0\nCu 0 0 2\nCu 2.5 0 2\nCu 1.25 2.165 2\n"
    )
    with _router(tmp_path) as run:
        scan = "structure_extract_scan_endpoint"
        args = _example(scan, "first_frame", tmp_path)
        out = tmp_path / "CO.xyz"
        run(scan, dict(args, frame_index=-3), reject="frame_index outside")
        assert not out.exists()
        first = run(scan, args)
        assert first["resolved_frame_index"] == 0 and first["frame_count"] == 2
        assert read(out).get_distance(0, 1) == pytest.approx(1.14)
        last = tmp_path / "last.xyz"
        assert (
            run(scan, dict(args, frame_index=-1, output_path=str(last)))["resolved_frame_index"]
            == 1
        )
        assert read(last).get_distance(0, 1) == pytest.approx(1.5)
        mode = "structure_displace_along_imaginary_mode"
        args = _example(mode, "zero_reference", tmp_path)
        run(mode, dict(args, mode_vectors=[[0, 0, 1]]), reject="mode_vector_count_mismatch")
        assert run(mode, args)["amplitude"] == 0
        np.testing.assert_allclose(read(args["output_path"]).positions, read(out).positions)
        place = "structure_build_surface_adsorbate"
        args = _example(place, "finite_cluster", tmp_path)
        run(place, dict(args, site_types=["typo"]), reject="unknown site")
        placed = run(place, args)
        assert [item["site_indices"] for item in placed["candidates"]] == [[1], [1, 3], [1, 3, 2]]
        expected = [[0, 0, 3.8], [0.625, 2.165 / 2, 3.8], [1.25, 2.165 / 3, 3.8]]
        for row, anchor in zip(placed["candidates"], expected, strict=True):
            atoms = read(row["path"])
            np.testing.assert_allclose(atoms.positions[-2], anchor)
            assert atoms.get_distance(-2, -1) == pytest.approx(1.14)
        manifest = Path(placed["manifest_path"])
        previous = manifest.read_bytes()
        run(place, args, reject="local_output_exists")
        assert previous == manifest.read_bytes()
        run(
            "structure_check_bond_lengths", {"structure_path": str(trajectory)}, reject="single XYZ"
        )
        for text, reason in [
            ("-2\ncount\n", "count"),
            ("1\ntruncated\n", "truncated"),
            ("1\nCO\nC nan 0 0\n", "non-finite"),
            ("1\nProperties=species:S:1:pos:R:3\nH 0 0 0\n", "plain XYZ"),
        ]:
            invalid = tmp_path / "invalid.xyz"
            invalid.write_text(text)
            run(
                scan,
                dict(trajectory_path=str(invalid), output_path=str(tmp_path / "refused.xyz")),
                reject=reason,
            )
            assert not (tmp_path / "refused.xyz").exists()


def test_poscar_scaling_and_large_periodic_connectivity(tmp_path):
    pytest.importorskip("rdkit")
    from ase.build import bulk

    path = tmp_path / "POSCAR"
    check = "structure_check_clashes"
    args = _example(check, "periodic_pair", tmp_path)
    with _router(tmp_path) as run:
        for scale in ("-64", "4 3 2"):
            path.write_text(
                f"H2\n{scale}\n1 0 0\n0 1 0\n0 0 1\nH\n2\nSelective dynamics\nDirect\n"
                "0 0 0 F F F\n0.9 0 0 T T T\n"
            )
            result = run(check, args)
            assert result["status"] == "REVIEW" and "short_contact_clash" in result["blockers"]
            assert result["min_distance"] == pytest.approx(0.4)
            assert result["execution"]["script_sha256"] and "import" not in str(
                result["execution"]["command_preview"]
            )
        aligned = tmp_path / "aligned.xyz"
        run(
            "structure_align_atom_order",
            dict(
                reference_path=str(path),
                target_path=str(path),
                input_format="vasp",
                atom_mapping=[0, 1],
                output_path=str(aligned),
            ),
            reject="periodic_atom_order",
        )
        assert not aligned.exists()
        slab = bulk("Cu", "fcc", a=3.6).repeat((5, 5, 4))
        write(path, slab, format="vasp", direct=True)
        result = run("structure_check_connectivity", args)
        assert result["status"] == "ok"
        assert result["pair_count"] == 4950 and result["bond_count"] == 600
        assert len(result["identity_record"]["source_atom_mapping"]) == 100
        assert result["min_distance"] == pytest.approx(3.6 / np.sqrt(2))
        assert result["max_distance"] == pytest.approx(slab.get_all_distances(mic=True).max())


def _cu_surface(run):
    name = "vasp_modeling_slab_candidates"
    response = run(name, _example(name, "cu_surface"))
    assert response["status"] == "ok"
    return response["candidates"][0]


def test_periodic_preview_coverage_readback_and_screening(tmp_path):
    pytest.importorskip("pymatgen")
    molecule = Snapshot.from_payload(
        structure_id="CO",
        species=["C", "O"],
        lattice_angstrom=(np.eye(3) * 10).tolist(),
        fractional_coordinates=[[0, 0, 0], [0, 0, 0.114]],
        pbc=(False, False, False),
    )
    with _router(tmp_path) as run:
        source = Snapshot.model_validate(_cu_surface(run)["structure"])
        bottom = int(np.argmin(np.asarray(source.fractional_coordinates)[:, 2]))
        slab = source.model_copy(update={"constraints": ((bottom,),)})
        args = dict(
            request_id="CO",
            slab=slab.model_dump(mode="json"),
            adsorbate=molecule.model_dump(mode="json"),
            site_kinds=["ontop"],
            symm_reduce=0,
            orientation_anchor_index=0,
            distance_angstrom=1.8,
        )
        preview = "vasp_modeling_adsorption_sites"
        generate = "vasp_modeling_adsorbate_candidates"
        assert run(preview, args)["site_count"] == 1
        run(generate, dict(args, coverage_fractions=[0.5]), reject="whole number")
        run(generate, dict(args, coverage_fractions=[0, 0.0000001]), reject="unique")
        run(generate, dict(args, surface_supercell=[1, 1, 2]), reject="one slab")
        fixed = Snapshot.model_validate(args["adsorbate"]).model_copy(update={"constraints": ((0,),)})
        run(generate, dict(args, adsorbate=fixed.model_dump(mode="json")), reject="remapping")
        nonperiodic = slab.model_copy(update={"pbc": (False, True, True)})
        run(preview, dict(args, slab=nonperiodic.model_dump(mode="json")), reject="in-plane")
        projected = run(preview, dict(args, site_kinds=["subsurface"]))
        assert projected["site_count"] == 2
        hollow = dict(args, site_kinds=["fcc", "hcp"])
        assert {s["kind"] for s in run(preview, hollow)["sites"]} == {"fcc", "hcp"}
        run(
            generate,
            dict(hollow, coverage_fractions=[0.5, 1], max_configurations=1),
            reject="max_configurations",
        )
        expanded = dict(args, surface_supercell=[3, 3, 1])
        sites = run(preview, expanded)
        assert sites["site_count"] == 9
        result = run(
            generate,
            dict(
                expanded,
                coverage_fractions=[1 / 9],
                max_configurations=2,
                retain_equivalent_seeds=True,
            ),
        )
        assert len(result["candidates"]) == 2
        paths = []
        manifest_rows = []
        for index, candidate in enumerate(result["candidates"]):
            snapshot = Snapshot.model_validate(candidate["structure"])
            metadata = candidate["metadata"]
            assert metadata["enumeration"]["unsampled"] == 7
            assert metadata["site_ids"] == [sites["sites"][index]["site_id"]]
            np.testing.assert_allclose(snapshot.lattice_angstrom, sites["lattice_angstrom"])
            assert [row.role for row in snapshot.atom_identity[-2:]] == ["adsorbate", "adsorbate"]
            assert len(snapshot.constraints[0]) == 9
            path = tmp_path / f"POSCAR.{index}"
            write(path, snapshot_to_ase(snapshot), format="vasp", direct=True, sort=False)
            readback = read(path, format="vasp")
            assert readback.get_distance(-2, -1) == pytest.approx(1.14)
            assert list(readback.constraints[0].get_indices()) == list(snapshot.constraints[0])
            np.testing.assert_allclose(
                readback.positions, snapshot_to_ase(snapshot).positions, atol=1e-12
            )
            paths.append(str(path))
            key = candidate["candidate_id"]
            manifest_rows.append(
                CandidateManifestEntry(
                    candidate_id=key,
                    source_ref=f"fixture:CO-Cu/candidate:{key}",
                    structure=snapshot,
                    structure_sha256=candidate["output_sha256"],
                )
            )
        batch = "structure_adsorption_batch_preflight"
        options = dict(
            structure_paths=paths,
            adsorbate_indices=[27, 28],
            slab_indices=list(range(27)),
            require_selective_dynamics=True,
            fixed_layer_indices=list(snapshot.constraints[0]),
        )
        review = run(batch, options)
        assert "adsorbate_bond_pairs_not_provided" in review["results"][0]["review_reasons"]
        checked = run(batch, dict(options, adsorbate_bond_pairs=[[27, 28]]))
        assert checked["status"] == "ok"
        for row in checked["results"]:
            assert row["height_summary"]["min_height_above_slab"] == pytest.approx(1.8)
            assert row["min_lateral_image_distance"] == pytest.approx(3 * 3.6 / np.sqrt(2))
            assert row["vacuum_thickness"] > 17
        manifest = CandidateStructureManifest.issue(
            manifest_id="CO-Cu",
            source_kind="fixture",
            source_ref="fixture:CO-Cu",
            candidates=manifest_rows,
        )
        screened = run(
            "vasp_modeling_structure_screen_preview",
            dict(
                manifest=manifest.model_dump(mode="json"),
                mode="execute_local",
                backend="ase_emt",
                metric="potential_energy",
                unit="eV",
                top_k=1,
                tie_break="score_ascending_candidate_id",
                failure_policy="fail_all",
                receipt_ttl_seconds=300,
            ),
        )
        assert screened["local_backend_executed"] and not screened["vasp_calculation_performed"]
        assert screened["manifest_sha256"] == manifest.content_sha256
        [selected] = screened["vasp_prepare_preview"]["selected_candidates"]
        assert selected["element_order"] == ["Cu", "C", "O"]
        rows = selected["atom_rows"]
        assert sum(r["selective_dynamics"] == [False] * 3 for r in rows) == 9
        assert len(rows) == 29 and not screened["scheduler_submit_performed"]


def test_emt_identity_scores_and_defect_chemistry(tmp_path):
    pytest.importorskip("pyxtal")
    with _router(tmp_path) as run:
        profile = "vasp_modeling_profile"
        emt = run(profile, _example(profile, "local_calculator"))["local_emt"]
        random_tool = "vasp_modeling_pyxtal_candidates"
        seeded = _example(random_tool, "seeded_cu")
        first = run(random_tool, seeded)
        assert (
            first["candidates"]
            and first["output_sha256"] == run(random_tool, seeded)["output_sha256"]
        )
        rank = "vasp_modeling_rank_candidates"
        args = _example(rank, "finite_ties")
        assert [item[0] for item in run(rank, args)["ranking"]] == ["a", "b", "c"]
        run(rank, dict(args, candidate_scores_ev={" ": 1}), reject="nonblank")
        run(rank, dict(args, ranking_policy_ref=" "), reject="nonblank")
        elastic = "vasp_modeling_elastic_strains"
        args = _example(elastic, "cartesian_cu")
        candidate = run(elastic, args)["candidates"][0]
        assert candidate["metadata"]["row_lattice_transform"] == "A @ F.T"
        assert np.array(candidate["structure"]["lattice_angstrom"])[:, 0] == pytest.approx(
            [0, 1.818, 1.818]
        )
        defects = "vasp_modeling_defect_candidates"
        nickel = _example(defects, "nickel_substitution")
        run(defects, dict(nickel, substitute_species="Cu"), reject="must change the element")
        run(defects, dict(nickel, target_species="Fe"), reject="not present")
        run(defects, dict(nickel, substitute_species="notNi"), reject="elemental symbol")
        ni = run(defects, nickel)["candidates"][0]
        vacancy = dict(nickel, request_id="vac", defect_kind="vacancy")
        del vacancy["substitute_species"]
        run(defects, dict(vacancy, source_structure=args["source_structure"]), reject="last atom")
        vac = run(defects, vacancy)["candidates"][0]
        assert ni["structure"]["species"].count("Ni") == 1
        assert vac["structure"]["species"] == ["Cu"] * 3
        preopt = "vasp_modeling_preoptimize_candidates"
        pre = dict(request_id="pre", candidates=[vac, ni], max_steps=1, **emt)
        mixed = run(preopt, pre)
        assert mixed["order"] == "input_incomparable_total_energies"
        assert [row["candidate_id"] for row in mixed["records"]] == [
            vac["candidate_id"],
            ni["candidate_id"],
        ]
        charged = run(defects, dict(vacancy, charge_states=[1]))["candidates"]
        run(preopt, dict(pre, candidates=charged), reject="charged defect")
        run(preopt, dict(pre, candidates=[vac, vac]), reject="IDs must be unique")
        copy = dict(vac, candidate_id="aliased-copy")
        run(preopt, dict(pre, candidates=[vac, copy]), reject="duplicate source structures")
        wrong = dict(vac, output_sha256=ni["output_sha256"])
        run(preopt, dict(pre, candidates=[wrong]), reject="candidate output hash")
        run(preopt, dict(pre, model_weights_sha256="a" * 64), reject="EMT identity")
        relax = "vasp_modeling_geometry_preoptimize"
        kwargs = dict(request_id="ni", source_structure=ni["structure"], max_steps=1)
        spec = emt["calculator_spec"]
        run(
            relax,
            dict(kwargs, calculator_spec=dict(spec, calculator_ref="ML")),
            reject="EMT identity",
        )
        geometry = run(relax, dict(kwargs, calculator_spec=spec))["candidates"][0]
        assert geometry["metadata"]["energy_ev"] == pytest.approx(mixed["records"][1]["energy_ev"])
        assert geometry["structure"]["atom_identity"] == ni["structure"]["atom_identity"]


def test_local_preopt_to_bound_vasp_render_refuses_hash_or_context_drift(tmp_path):
    from ase.calculators.emt import EMT
    from packages.chem_compute_vasp.tests.test_local_modeling import _context

    kpoints = {"mode": "gamma", "mesh": [1, 1, 1], "shift": [0.0, 0.0, 0.0]}
    context = _context(
        method_profile_ref="vasp.test@1.0.0",
        modeling_structure_refs=["structure:cu-model"],
        parameter_domain="vasp",
        parameter_values={"incar.ENCUT": 400, "parameter.vasp.kpoints": kpoints},
    ).model_dump(mode="json")
    with _router(tmp_path) as run:
        emt = run("vasp_modeling_profile", {})["local_emt"]
        slab = _cu_surface(run)
        args = dict(
            request_id="pre", candidates=[slab], fmax_ev_per_angstrom=1e-4, max_steps=1, **emt
        )
        [record] = run("vasp_modeling_preoptimize_candidates", args, context=context)["records"]
        optimized = snapshot_to_ase(Snapshot.model_validate(record["optimized_structure"]))
        optimized.calc = EMT()
        max_force = np.linalg.norm(optimized.get_forces(), axis=1).max()
        assert max_force > abs(optimized.get_forces()).max()
        assert record["max_force_ev_per_angstrom"] == pytest.approx(max_force)
        assert record["source_structure_sha256"] == slab["output_sha256"]
        assert record["converged"] == (max_force < args["fmax_ev_per_angstrom"])
        render = "vasp_modeling_reevaluation_render"
        kwargs = dict(
            render_id="check",
            record=record,
            canonical_object_id="structure:cu-model",
            method_profile=dict(
                profile_id="vasp.test",
                version="1.0.0",
                engine_family="vasp",
                software_versions=["fixture"],
                parameters={"functional": "PBE"},
                convergence={"energy": "fixture"},
                validator_gate_ids=["fixture"],
                citation_refs=["fixture"],
                known_limitations=["fixture"],
            ),
            potcar_policy=dict(
                policy_ref="potcar.fixture",
                element_order=["Cu"],
                potential_refs=["Cu.fixture"],
                content_hashes=["sha256:" + "e" * 64],
            ),
            potcar_content_sha256="f" * 64,
            potcar_byte_length=1,
            incar_tags={"ENCUT": 400},
            kpoints=kpoints,
        )
        for patch, reason in [
            ({"decision_context": None}, "decision_context"),
            ({"optimized_structure_sha256": "0" * 64}, "optimized structure hash"),
        ]:
            run(render, dict(kwargs, record={**record, **patch}), context=context, reject=reason)
        receipt = run(render, kwargs, context=context)["render_receipt"]
        assert not receipt["filesystem_materialized"] and not receipt["execution_permitted"]
        assert not receipt["potcar_content_rendered"] and not receipt["final_input_approved"]
        poscar = next(
            f["content"] for f in receipt["rendered_files"] if f["relative_path"] == "POSCAR"
        )
        readback = read(StringIO(poscar), format="vasp")
        np.testing.assert_allclose(readback.cell.array, optimized.cell.array, atol=1e-10)
        np.testing.assert_allclose(readback.positions, optimized.positions, atol=1e-10)


def test_controlled_local_neb_and_ga_use_declared_emt(tmp_path):
    pytest.importorskip("ase_ga")
    cu = _example("vasp_modeling_slab_candidates", "cu_surface")["source_structure"]
    end = (
        Snapshot.model_validate(cu)
        .model_copy(
            update={
                "structure_id": "end",
                "fractional_coordinates": ((0.01, 0.02, 0.03), *cu["fractional_coordinates"][1:]),
            }
        )
        .model_dump(mode="json")
    )
    with _router(tmp_path, controlled=True) as run:
        emt = run("vasp_modeling_profile", {})["local_emt"]
        band = run(
            "vasp_modeling_neb_optimize",
            dict(
                request_id="cu-band",
                initial_structure=cu,
                final_structure=end,
                intermediate_image_count=1,
                max_steps=2,
                calculator_spec=emt["calculator_spec"],
            ),
        )
        assert band["neb_path"]["operation"] == "neb_local_optimization"
        assert len(band["candidates"]) == 1
        ga = "vasp_modeling_genetic_search"
        args = dict(
            request_id="ga",
            initial_structures=[cu, end],
            population_size=2,
            generations=1,
            fitness_calculator_ref=emt["calculator_spec"]["calculator_ref"],
            fitness_calculator_version=emt["calculator_spec"]["version"],
            fitness_model_ref=emt["model_ref"],
            fitness_model_version=emt["model_version"],
            fitness_model_sha256=emt["model_weights_sha256"],
        )
        run(ga, dict(args, fitness_model_ref="other"), reject="EMT identity")
        result = run(ga, args)
        assert result["candidate_count"] > 2
        assert (
            result["session"]["model_provenance"]["weights_sha256"] == emt["model_weights_sha256"]
        )
        assert result["session"]["current_generation"] == 1
        assert result["qualification_ceiling"] == "engineering_validation"
        extended = dict(args, generations=2)
        bad = dict(result["session"], checkpoint_sha256="0" * 64)
        run(ga, dict(extended, resume_session=bad), reject="checkpoint")
        resumed = run(ga, dict(extended, resume_session=result["session"]))
        assert resumed["resumed_from_generation"] == 1
        assert resumed["output_sha256"] == run(ga, extended)["output_sha256"]


def test_wrapped_slab_vacuum_and_ontop_are_image_invariant(tmp_path):
    pytest.importorskip("pymatgen")
    molecule = Snapshot.from_payload(
        structure_id="CO",
        species=["C", "O"],
        lattice_angstrom=(np.eye(3) * 10).tolist(),
        fractional_coordinates=[[0, 0, 0], [0, 0, 0.114]],
        pbc=(False, False, False),
    )
    template = skill_example(
        "chem-vasp-real-compute-runbook", "vasp_task_family_check", case="convergence"
    )["arguments"]
    with _router(tmp_path) as run:
        positions = []
        for z in (0.95, -0.05):
            source = Snapshot.from_payload(
                structure_id="Cu",
                species=["Cu"] * 2,
                lattice_angstrom=[[5, 0, 0], [2, 4.5, 0], [4, 0, 20]],
                fractional_coordinates=[[0.25, 0.25, z], [0.25, 0.25, 0.05]],
                constraints=[[0]],
            ).model_dump(mode="json")
            scan = run(
                "vasp_task_family_check",
                dict(
                    template,
                    workdir=str(tmp_path),
                    mode="preflight",
                    modeling_request=dict(
                        request_id="cu-gap",
                        source_structure=source,
                        axis="vacuum",
                        values=[12, 15, 18],
                    ),
                    analysis_parameters=dict(
                        policy="static-specialized-series.v1", tolerance_ev_per_atom=0.01
                    ),
                ),
            )
            assert scan["status"] == "ok" and len(scan["points"]) == 3
            for point in scan["points"]:
                content = point["input_bundle_arguments"]["poscar_content"]
                readback = read(StringIO(content), format="vasp")
                assert readback.cell[2, 2] == pytest.approx(2 + point["value"])
                assert list(readback.constraints[0].get_indices()) == [0]
                np.testing.assert_allclose(
                    readback.positions[1] - readback.positions[0], [0.4, 0, 2], atol=1e-12
                )
            generated = run(
                "vasp_modeling_adsorbate_candidates",
                dict(
                    request_id="site",
                    slab=source,
                    adsorbate=molecule.model_dump(mode="json"),
                    distance_angstrom=1.8,
                    site_kinds=["ontop"],
                    orientation_anchor_index=0,
                    symm_reduce=0,
                ),
            )
            snapshot = Snapshot.model_validate(generated["candidates"][0]["structure"])
            coords = snapshot_to_ase(snapshot).positions
            np.testing.assert_allclose(coords[2] - coords[1], [0, 0, 1.8], atol=1e-8)
            positions.append(coords)
        np.testing.assert_allclose(*positions, atol=1e-12)


def test_local_source_record_and_canonical_handoff(tmp_path):
    pytest.importorskip("pymatgen")
    with _router(tmp_path) as run:
        name = "structure_python_probe"
        probe = run(name, _example(name, "local_imports"))
        assert probe["libraries"]["ase"]["checked"] == "ase.Atoms"
        assert probe["libraries"]["pymatgen"]["checked"] == "pymatgen.core.Structure"
        name = "structure_build_bulk_with_ase"
        args = _example(name, "cubic_cu", tmp_path)
        assert run(name, args)["status"] == "completed"
        path = Path(args["output_path"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        ref = {"record_id": "local-Cu", "provider_id": "provider.cod"}
        source = run(
            "structure_resolve_source_record",
            dict(
                **ref,
                fixture=dict(**ref, content=path.read_text(), content_format="poscar"),
                write_source_artifact=True,
                source_artifact_dir=str(tmp_path / "source"),
            ),
        )
        assert source["retrieval_status"] == "fixture_replay"
        receipt = run(
            "structure_prepare_canonical_package",
            dict(
                structure_path=str(path),
                task_family="slab",
                source_record=source["source_record"],
            ),
        )
        package = receipt["structure_package"]
        assert package["source_artifact"]["content_hash"] == f"sha256:{digest}"
        assert package["source_artifact_ref"] == package["canonical_object"]["source_artifact_ref"]
        assert package["task_family_structure_gate_status"] == "PASS"
        assert not package["can_promote_to_claim_evidence"]
        snapshot = Path(package["source_artifact"]["snapshot_path"])
        assert snapshot.read_bytes() == path.read_bytes()
        snapshot.write_bytes(snapshot.read_bytes() + b"drift")
        run(
            "structure_prepare_canonical_package",
            {"source_record": source["source_record"], "task_family": "slab"},
            reject="source_artifact_snapshot_hash_mismatch",
        )
        raw = "  Cu\r\n" + "\r\n".join(path.read_text().splitlines()[1:]) + "\r\n"
        options = dict(
            **ref,
            fixture=dict(**ref, content=raw, content_format="poscar"),
            write_source_artifact=True,
            source_artifact_dir=str(tmp_path / "source"),
        )
        crlf = run("structure_resolve_source_record", options)
        assert Path(crlf["source_artifact"]["snapshot_path"]).read_bytes() == raw.encode()
        assert (
            run("structure_resolve_source_record", options)["source_artifact"]["status"] == "reused"
        )
        options["fixture"]["raw_hash"] = "sha256:" + "0" * 64
        run(
            "structure_resolve_source_record",
            options,
            reject="source_artifact_content_hash_mismatch",
        )


def test_partial_periodicity_supercell_transforms_the_axes(tmp_path):
    pytest.importorskip("pymatgen")
    slab = Snapshot.from_payload(
        structure_id="partial",
        species=["Cu", "O"],
        lattice_angstrom=[[5, 0, 0], [2, 4.5, 0], [4, 0, 20]],
        fractional_coordinates=[[0.25, 0.25, -0.05], [0.25, 0.25, 0.05]],
        constraints=[[0]],
        pbc=(True, True, False),
    )
    with _router(tmp_path) as run:
        tool = "vasp_modeling_supercell"
        source = dict(request_id="partial", source_structure=slab.model_dump(mode="json"))
        run(
            tool,
            dict(source, scaling_matrix=[[1, 0, 1], [0, 1, 0], [0, 0, 1]]),
            reject="periodic subspace",
        )
        transform = [[2, 0, 0], [0, 0, 1], [0, 1, 0]]
        result = run(tool, dict(source, scaling_matrix=transform))
        child = Snapshot.model_validate(result["candidates"][0]["structure"])
        assert child.pbc == (True, False, True)
        np.testing.assert_allclose(
            child.lattice_angstrom, np.array(transform) @ slab.lattice_angstrom
        )
        assert [item.parent_source_index for item in child.atom_identity] == [0, 0, 1, 1]
        assert child.constraints == ((0, 1),)
        assert np.asarray(child.fractional_coordinates)[:, 1] == pytest.approx(
            [-0.05, -0.05, 0.05, 0.05]
        )


def test_mlip_import_checks_frames_boundaries_and_frozen_rows(tmp_path):
    """Replay the v1 dispatcher format using local structures, no weights."""
    from ase.constraints import FixScaled

    slab = Snapshot.from_payload(
        structure_id="partial",
        species=["Cu", "O"],
        lattice_angstrom=[[5, 0, 0], [2, 4.5, 0], [4, 0, 20]],
        fractional_coordinates=[[0.25, 0.25, -0.05], [0.25, 0.25, 0.05]],
        constraints=[[0]],
        pbc=(True, True, False),
    )
    slab = slab.model_copy(update={"atom_identity": tuple(
        item.model_copy(update={"role": role, "source_index": i + 20})
        for i, (item, role) in enumerate(zip(slab.atom_identity, ("substrate", "adsorbate"), strict=True))
    )})
    atoms = snapshot_to_ase(slab)
    atoms.positions[0] += atoms.cell[0]  # Equivalent along periodic a.
    final = atoms.copy()
    final.positions[1, 2] += 0.02
    src, dst = tmp_path / "initial.extxyz", tmp_path / "final.extxyz"
    write(src, atoms)
    write(dst, final, write_results=False)
    tool = "vasp_modeling_import_remote_mlip_relaxation"
    with _router(tmp_path) as run:
        args = dict(
            project_root=str(tmp_path),
            allowed_local_root=str(tmp_path),
            candidate_id="synthetic",
            source_structure=slab.model_dump(mode="json"),
            input_path=str(src),
            output_path=str(dst),
            model="mace",
            model_ref="synthetic",
            model_version="offline-fixture",
            model_weights_sha256="a" * 64,
            summary=dict(
                schema_version="yzw_mlip_relax.v1", status="executed",
                model="mace", model_ref="synthetic",
                input=src.name, output=dst.name, cpu_only=True,
                atom_count=2, energy_ev=-2.0, force_max_ev_per_ang=0.2,
                steps=1, converged=False, evidence_boundary="synthetic local fixture",
            ),
        )
        result = run(tool, args)
        assert result["status"] == "ok"
        unstated = dict(args["summary"])
        del unstated["status"]
        run(tool, dict(args, summary=unstated), reject="status")
        wrong_schema = dict(args["summary"], schema_version="unspecified")
        run(tool, dict(args, summary=wrong_schema), reject="unsupported remote MLIP")
        missing = final.copy()
        missing.set_constraint()
        lost = tmp_path / "lost.extxyz"
        write(lost, missing)
        run(tool, dict(args, output_path=str(lost)), reject="constraint mismatch")
        moved = final.copy()
        moved.positions[0, 0] += 0.01
        drift = tmp_path / "moved.extxyz"
        write(drift, moved)
        run(tool, dict(args, output_path=str(drift)), reject="fixed atom moved")
        shifted = atoms.copy()
        shifted.positions[1] += atoms.cell[2]
        wrong = tmp_path / "nonperiodic.extxyz"
        write(wrong, shifted)
        run(tool, dict(args, input_path=str(wrong)), reject="input coordinate")
        sequence = tmp_path / "frames.extxyz"
        write(sequence, [final, moved])
        run(tool, dict(args, output_path=str(sequence)), reject="single frame")
        partial = tmp_path / "partial.traj"
        missing.set_constraint(FixScaled(0, mask=[False, True, True]))
        write(partial, missing)
        run(tool, dict(args, input_path=str(partial)), reject="partial constraint")
        record = result["record"]
        assert not record["converged"]
        assert record["metadata"]["force_metric"] == "max_abs_cartesian_component"
        assert record["max_force_ev_per_angstrom"] is None
        assert record["metadata"]["force_max_ev_per_ang"] == pytest.approx(0.2)
        relaxed = Snapshot.model_validate(record["optimized_structure"])
        assert relaxed.atom_identity == slab.atom_identity
        assert relaxed.constraints == ((0,),)
        np.testing.assert_allclose(snapshot_to_ase(relaxed).positions, final.positions)
