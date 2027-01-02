"""One selected modeling candidate, through the published recommendation and compiler."""

import hashlib
import json
from copy import deepcopy
from io import StringIO
from itertools import count
from pathlib import Path

import numpy as np
import pytest
from chem_compute_vasp.modeling.structures import LocalStructureSnapshot
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
)


def test_copper_slab_and_co_candidate_to_input_bundle(tmp_path):
    pytest.importorskip("pymatgen")
    from ase.io import read

    project = tmp_path / "project"
    project.mkdir()
    unrelated = project / "POSCAR"
    unrelated.write_text("not the selected structure")
    destination = project / "03_计算" / "co"
    ids = count(2)
    with start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(project),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        },
    ) as server:
        initialize_mcp(server)

        for question, expected in (
            ("吸附位点如何枚举", "vasp_modeling_adsorption_sites"),
            ("在铜(111)上摆放 CO,哪些位点可以预览?", "vasp_modeling_adsorption_sites"),
            ("吸附位点的投影态密度", "vasp_parse_dos"),
            ("帮我在理想 Cu(111) 上比较一个氢原子吸附在不同位点的情况", "vasp_modeling_adsorption_sites"),
            ("我想在 Pt(100) 上枚举氧吸附位点", "vasp_modeling_adsorption_sites"),
            ("Ni(111) 表面有哪些 CO 吸附位点?", "vasp_modeling_adsorption_sites"),
            ("帮我对比 Pt(111) 不同位点已经算完的吸附能", "vasp_real_adsorption_qualify"),
            ("帮我找上次 Cu(111) 的吸附任务记录", "chem_compute_project_tasks"),
            ("帮我用模型预测 Pt(111) 不同位点的吸附能", "ml_train_evaluate_predictions"),
        ):
            found = call_mcp_tool(server, "chem_compute_list_tools", {"query": question}, next(ids))
            assert found["tools"][0]["name"] == expected

        for query in (
            "Ni(111) 吸附位点", "请在 Xx(111) 上枚举吸附位点",
            "帮我在 Cu(111) 上枚举吸附位点 unknown_parameter",
        ):
            assert not call_mcp_tool(server, "chem_compute_list_tools", {"query": query}, next(ids))["tools"]

        def run(tool, **args):
            response = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                {"server": "vasp", "tool": tool, "arguments": args},
                next(ids),
            )
            assert response.get("result"), response.get("error")
            return response["result"]

        tool = "vasp_modeling_slab_candidates"
        seed = skill_example("chem-scientific-modeling", tool, case="cu_surface")
        slab = run(tool, **seed["arguments"])["candidates"][0]
        recommend = "vasp_recommend_task_settings"
        options = dict(
            workdir=str(project),
            backend="local",
            task_family="slab",
            periodic_boundary_flags=[True, True, False],
        )
        bare = run(recommend, **options, modeling_candidate=slab)
        assert bare["status"] == "REVIEW" and not bare["structure_path"]
        assert bare["modeling_source"]["output_sha256"] == slab["output_sha256"]
        routed = call_mcp_tool(
            server, "chem_compute_recommend_engine_settings",
            dict(options, engine="vasp", modeling_candidate=slab), next(ids),
        )["recommendation_result"]
        assert routed["modeling_source"] == bare["modeling_source"]
        assert routed["application_plan"] == bare["application_plan"]
        # A constrained conventional Cu(111) cell has three repeats of each
        # bulk site. Reducing it would discard all but one site's properties.
        bulk = LocalStructureSnapshot.model_validate(seed["arguments"]["source_structure"])
        labels = tuple(
            atom.model_copy(update={"source_index": 100 + i, "role": "substrate"})
            for i, atom in enumerate(bulk.atom_identity)
        )
        marked = bulk.model_copy(update={"atom_identity": labels}).model_copy(
            update={"constraints": ((1,),)}
        )

        def cut(source, primitive=False):
            return run(tool, **dict(
                seed["arguments"], primitive=primitive, source_structure=source.model_dump(mode="json"),
            ))

        refused = cut(marked, primitive=True)
        assert refused["blockers"] == ["slab_site_identity_ambiguous_retry_primitive_false"]
        assert not refused["candidates"]
        unreduced = cut(marked)["candidates"][0]
        surface = unreduced["structure"]
        assert surface["constraints"] == [[1, 5, 9]]
        atoms = surface["atom_identity"]
        assert [a["source_index"] for a in atoms] == list(range(12))
        assert [a["parent_source_index"] for a in atoms] == [100, 101, 102, 103] * 3
        assert all(a["role"] == "substrate" for a in atoms)
        inherited = run(recommend, **options, modeling_candidate=unreduced)
        bound = inherited["application_plan"]["preview_parameters"]
        assert "selective_dynamics_policy" not in bound
        direct = run("vasp_input_bundle_compile", **bound, project_root=str(project), workdir=str(destination))
        assert direct["status"] == "preview", direct.get("blockers")
        assert direct["structure_identity"]["source_sha256"] == inherited["structure_sha256"]
        image = read(StringIO(bound["poscar_content"]), format="vasp")
        assert image.constraints[0].get_indices().tolist() == [1, 5, 9]
        np.testing.assert_allclose(
            image.get_scaled_positions(wrap=False), surface["fractional_coordinates"], atol=1e-12,
        )
        fixed_all = marked.model_copy(update={"constraints": ((0, 1, 2, 3),)})
        frozen = cut(fixed_all)["candidates"][0]
        assert run(recommend, **options, modeling_candidate=frozen)["blockers"] == [
            "modeling_relaxation_requires_mobile_atoms"
        ]
        molecule = LocalStructureSnapshot.from_payload(
            structure_id="CO",
            species=["C", "O"],
            lattice_angstrom=(np.eye(3) * 10).tolist(),
            fractional_coordinates=[[0, 0, 0], [0, 0, 0.114]],
            pbc=(False, False, False),
        )

        # A good match for the entire Cu slab need not preserve the CO registry.
        common = dict(
            request_id="single-co", slab=slab["structure"], surface_supercell=[3, 3, 1],
            distance_angstrom=1.8, orientation_anchor_index=0,
            adsorbate=molecule.model_dump(mode="json"),
        )

        def single_co(**settings):
            request = {**common, **settings}
            sites = run("vasp_modeling_adsorption_sites", **request)
            return run(
                "vasp_modeling_adsorbate_candidates", **request,
                coverage_fractions=[1 / sites["site_count"]],
            )["candidates"]

        kinds = ["ontop", "bridge", "fcc", "hcp"]
        assert len(single_co()) == 4  # default: two distinct hollow geometries
        assert len(single_co(site_kinds=["hollow", "fcc", "hcp"])) == 2
        translated = single_co(site_kinds=["ontop"], symm_reduce=0)
        assert len(translated) == 1
        assert translated[0]["metadata"]["enumeration"]["equivalent_seeds_omitted"] == 8
        for anchor in (0, 1):
            directed = molecule.model_copy(update={
                "fractional_coordinates": molecule.fractional_coordinates[::-1] if anchor else molecule.fractional_coordinates,
            })
            poses = single_co(
                site_kinds=kinds, orientation_anchor_index=anchor,
                adsorbate=directed.model_dump(mode="json"),
            )
            assert [c["metadata"]["site_ids"] for c in poses] == [[f"{k}-0"] for k in kinds]
            for pose in poses:
                snapshot = pose["structure"]
                assert snapshot["species"] == ["Cu"] * 27 + ["C", "O"]
                lattice = np.asarray(snapshot["lattice_angstrom"])
                normal = np.cross(*lattice[:2])
                heights = np.asarray(snapshot["fractional_coordinates"]) @ lattice @ (
                    normal / np.linalg.norm(normal)
                )
                relative = heights[-2:] - heights[:-2].max()
                assert relative[anchor] == pytest.approx(1.8)
                assert relative[1 - anchor] == pytest.approx(2.94)

        def generate(source, coverages):
            return run(
                "vasp_modeling_adsorbate_candidates",
                request_id="co",
                slab=source,
                adsorbate=molecule.model_dump(mode="json"),
                site_kinds=["ontop"],
                symm_reduce=0,
                orientation_anchor_index=0,
                distance_angstrom=1.8,
                surface_supercell=[3, 3, 1],
                coverage_fractions=coverages,
                max_configurations=len(coverages),
                retain_equivalent_seeds=True,
            )["candidates"]

        candidate = generate(slab["structure"], [1 / 9])[0]
        options["task_family"] = "adsorption"
        plan = run(recommend, **options, modeling_candidate=candidate)
        assert plan["modeling_source"]["adsorbate_indices_1based"] == [28, 29]
        assert plan["modeling_source"]["slab_indices_1based"] == list(range(1, 28))
        preview = plan["application_plan"]["preview_parameters"]
        assert "poscar_path" not in preview and "electronic_next" not in plan["application_plan"]
        assert preview["kpoints"][-1] == 1
        compiler = "vasp_input_bundle_compile"
        args = dict(project_root=str(project), workdir=str(destination))
        result = run(compiler, **args, **preview)
        assert result["status"] == "preview" and not destination.exists()
        policy = result["selective_dynamics_policy"]
        assert policy["fixed_atom_count"] == 9 and policy["adsorbate_fixed_atom_count"] == 0
        assert policy["generation_source"] == "preview_requires_vaspkit_402"

        for changes, reason in [
            ({"structure_path": "POSCAR"}, "modeling_candidate_source_or_atom_groups_conflict"),
            ({"adsorbate_indices": [2]}, "modeling_candidate_source_or_atom_groups_conflict"),
            (
                {"periodic_boundary_flags": [False, True, True]},
                "confirm_slab_periodic_boundary_flags_true_true_false",
            ),
            (
                {"task_family": "slab"},
                "modeling_candidate_requires_matching_slab_or_adsorption_task",
            ),
        ]:
            rejected = run(recommend, **{**options, **changes}, modeling_candidate=candidate)
            assert rejected["status"] == "BLOCK" and reason in rejected["blockers"]
        stale = deepcopy(candidate)
        stale["structure"]["fractional_coordinates"][0][2] += 0.1
        assert run(recommend, **options, modeling_candidate=stale)["status"] == "BLOCK"
        stale = dict(candidate, output_sha256="0" * 64)
        assert run(recommend, **options, modeling_candidate=stale)["status"] == "BLOCK"

        # Constraints already in the snapshot need neither new flags nor a VASPKIT operation.
        source = LocalStructureSnapshot.model_validate(slab["structure"])
        bottom = int(np.argmin(np.asarray(source.fractional_coordinates)[:, 2]))
        fixed = source.model_copy(update={"constraints": ((bottom,),)})
        control, constrained, dense = generate(fixed.model_dump(mode="json"), [0, 1 / 9, 2 / 9])
        slab_options = dict(options, task_family="slab")
        for c, opts in (
            (control, options),
            (control, dict(slab_options, system_type="slab_adsorbate")),
            (control, dict(slab_options, adsorbate_indices=[1])),
            (dict(control, metadata={}), slab_options),
            (dict(control, metadata={**control["metadata"], "coverage_site_count": False}), slab_options),
            (dict(control, metadata=dense["metadata"]), slab_options),
            (dict(dense, metadata=control["metadata"]), slab_options),
            (dict(dense, metadata=control["metadata"]), options),
        ):
            assert run(recommend, **opts, modeling_candidate=c)["status"] == "BLOCK"
        meshes = []
        for n, c in enumerate([control, constrained, dense]):
            opts = options if n else slab_options
            entry = run(recommend, **opts, modeling_candidate=c)
            identity = entry["modeling_source"]
            assert identity.get("zero_coverage_control", False) == (n == 0)
            assert identity["slab_indices_1based"] == list(range(1, 28))
            assert identity["adsorbate_indices_1based"] == list(range(28, 28 + 2 * n))
            preview_params = entry["application_plan"]["preview_parameters"]
            preview_atoms = read(StringIO(preview_params["poscar_content"]), format="vasp")
            assert preview_atoms.get_chemical_symbols() == ["Cu"] * 27 + ["C", "O"] * n
            assert preview_atoms.constraints[0].get_indices().tolist() == list(range(9))
            np.testing.assert_allclose(
                preview_atoms.get_scaled_positions(wrap=False)[:27],
                control["structure"]["fractional_coordinates"], atol=1e-12,
            )
            compiled = run(compiler, **args, **preview_params)
            assert compiled["status"] == "preview" and not destination.exists()
            assert compiled["task_family"] == opts["task_family"]
            assert compiled["structure_identity"]["planned_sha256"] == entry["structure_sha256"]
            meshes.append(compiled["kpoints_plan"]["verification"]["actual"]["mesh"])
        assert meshes[0] == meshes[1] == meshes[2]
        ready = run(recommend, **options, modeling_candidate=constrained)
        handoff = ready["application_plan"]["preview_parameters"]
        assert "selective_dynamics_policy" not in handoff
        poscar = handoff["poscar_content"]
        observed = read(StringIO(poscar), format="vasp")
        assert observed.get_chemical_symbols() == constrained["structure"]["species"]
        assert observed.get_distance(-2, -1) == pytest.approx(1.14)
        np.testing.assert_allclose(
            observed.get_scaled_positions(wrap=False),
            constrained["structure"]["fractional_coordinates"],
            atol=1e-12,
        )
        expected = sorted(constrained["structure"]["constraints"][0])
        assert len(expected) == 9 and sorted(observed.constraints[0].get_indices()) == expected
        receipt = run(compiler, **args, **handoff)
        digest = hashlib.sha256(poscar.encode()).hexdigest()
        assert ready["structure_sha256"] == digest == receipt["structure_identity"]["source_sha256"]
        assert receipt["kpoints_plan"]["mesh"] == handoff["kpoints"]
        assert not destination.exists()
        reasons = {
            k: f"合成 Cu 表面示例, 按已审核的吸附弛豫方案核对 {k} 模板参数。"
            for k in receipt["missing_incar_parameter_reasons"]
        }
        write_args = dict(handoff, write=True, parameter_reasons=reasons)
        stale_text = run(compiler, **args, **dict(write_args, poscar_content=poscar + "\n"))
        assert stale_text["status"] == "BLOCK" and not destination.exists()
        written = run(compiler, **args, **write_args)
        assert written["status"] == "partial", written.get("blockers")
        assert written["deferred_inputs"] == ["POTCAR"] and not (destination / "POTCAR").exists()
        assert (destination / "POSCAR").read_text() == poscar
        assert (destination / "KPOINTS").read_text().splitlines()[3].split() == list(
            map(str, handoff["kpoints"])
        )
        assert (destination / "INCAR").is_file()
        assert unrelated.read_text() == "not the selected structure"

        # Synthetic headers exercise the element/order checks, not licensed potential data.
        potential = project / "POTCAR"

        def headers(elements):
            return "".join(
                f"TITEL = PAW_PBE {s} 01Jan2000\nVRHFIN ={s}: s1\nEnd of Dataset\n"
                for s in elements
            )

        original = headers(["Cu", "C", "O"])
        full = destination.with_name("co-checked")
        inputs = dict(
            write_args,
            defer_potcar=False,
            potcar_path=str(potential),
            project_root=str(project),
            workdir=str(full),
        )
        for explicit in (True, False):
            missing = dict(inputs)
            if not explicit:
                missing.pop("potcar_path")
            for write in (False, True):
                rejected = run(compiler, **dict(missing, write=write))
                assert rejected["status"] == "BLOCK"
                assert rejected["blockers"] == [
                    "potcar_source_missing"
                    if explicit
                    else "inline_poscar_preview_requires_deferred_potcar"
                ]
                assert not rejected["files_written"] and not full.exists()
        for invalid, blocker in (
            (headers(["Cu", "O", "C"]), "potcar_symbol_order_mismatch"),
            (original.removesuffix("End of Dataset\n"), "potcar_dataset_terminator_mismatch"),
        ):
            potential.write_text(invalid)
            for write in (False, True):
                rejected = run(compiler, **dict(inputs, write=write))
                assert rejected["status"] == "BLOCK" and blocker in rejected["blockers"]
                assert not rejected["files_written"] and not full.exists()
                assert "TITEL" not in str(rejected)
        potential.write_text(original)
        checked = run(compiler, **dict(inputs, write=False))
        pinned = checked["potcar_order"]["potcar_sha256"]
        assert pinned == "sha256:" + hashlib.sha256(original.encode()).hexdigest()
        inputs["expected_potcar_sha256"] = pinned
        # An unchanged element order does not bind the specific datasets.
        potential.write_text(original.replace("01Jan2000", "01Jan2001"))
        for write in (False, True):
            drift = run(compiler, **dict(inputs, write=write))
            assert drift["blockers"] == ["potcar_identity_changed"] and not full.exists()
        potential.write_text(original)
        conflict = run(compiler, **dict(inputs, defer_potcar=True))
        assert conflict["blockers"] == ["potcar_source_conflict"] and not full.exists()
        assert (
            run(compiler, **dict(inputs, write=False, expected_potcar_sha256=pinned[7:]))["status"]
            == "preview"
        )
        compiled = run(compiler, **inputs)
        assert compiled["status"] == "compiled", compiled.get("blockers")
        assert (full / "POSCAR").read_text() == poscar
        assert (full / "POTCAR").read_bytes() == potential.read_bytes()
        assert "TITEL" not in str(compiled)
        audit = run(
            "vasp_validate_input_set",
            workdir=str(full),
            expected_kpoints=inputs["expected_kpoints"],
            periodic_boundary_flags=inputs["periodic_boundary_flags"],
            expected_poscar_sha256=compiled["structure_identity"]["planned_sha256"],
        )
        assert audit["status"] == "ok", audit.get("problems")
        assert audit["input_settings"]["poscar_matches"]
        assert audit["input_settings"]["potcar"]["symbols"] == ["Cu", "C", "O"]


def test_nonperiodic_co_sites_follow_translated_slab_into_compiled_poscar(tmp_path):
    pytest.importorskip("pymatgen")
    from ase.io import read

    project = tmp_path / "project"
    project.mkdir()
    potential = project / "POTCAR"
    potential.write_text(
        "".join(
            f"TITEL = PAW_PBE {s} 01Jan2000\nVRHFIN ={s}: s1\nEnd of Dataset\n"
            for s in ("Cu", "C", "O")
        )
    )
    molecule = LocalStructureSnapshot.from_payload(
        structure_id="CO",
        species=["C", "O"],
        lattice_angstrom=(np.eye(3) * 10).tolist(),
        fractional_coordinates=[[0, 0, 0], [0, 0, 0.114]],
        pbc=(False, False, False),
    )
    seq = count(2)
    with start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(project),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        },
    ) as server:
        initialize_mcp(server)

        def run(tool, **args):
            response = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                {
                    "server": "vasp",
                    "tool": tool,
                    "arguments": args,
                },
                next(seq),
            )
            assert response.get("result"), response.get("error")
            return response["result"]

        # A single horizontal OCO crosses the lateral boundary but is not
        # wrapped atom by atom. Its ends can touch those in a neighboring cell.
        _check_adsorbate_self_images(run)

        # Oblique c with the exposed layer below fractional zero, then a rectangular
        # triangular net with normal +y above fractional one. No c-image is equivalent.
        for kind, cell, sites, z in [
            ("ontop", [[3, 0, 0], [0, 3, 0], [4, 0, 20]], [[0.1, 0.5]], -0.05),
            (
                "bridge",
                [[6, 0, 0], [0, 0, -3 * np.sqrt(3)], [0, 20, 0]],
                [[0.15, 0.18], [0.65, 0.18], [0.4, 0.68], [0.9, 0.68]],
                1.35,
            ),
        ]:
            n = len(sites)
            slab = LocalStructureSnapshot.from_payload(
                structure_id="Cu",
                species=["Cu"] * (2 * n),
                lattice_angstrom=cell,
                fractional_coordinates=[[x, y, h] for h in [z - 0.1, z] for x, y in sites],
                constraints=(tuple(range(n)),),
                pbc=(True, True, False),
            )
            settings = dict(
                request_id="co",
                slab=slab.model_dump(mode="json"),
                adsorbate=molecule.model_dump(mode="json"),
                site_kinds=[kind],
                symm_reduce=0,
                orientation_anchor_index=0,
                distance_angstrom=1.8,
            )
            found = run("vasp_modeling_adsorption_sites", **settings)
            assert all(
                site["fractional_coordinates"][2] == pytest.approx(z + 0.09)
                for site in found["sites"]
            )
            candidate = run(
                "vasp_modeling_adsorbate_candidates",
                **settings,
                coverage_fractions=[1 / found["site_count"]],
                max_configurations=1,
            )["candidates"][0]
            plan = run(
                "vasp_recommend_task_settings",
                task_family="adsorption",
                backend="local",
                workdir=str(project),
                modeling_candidate=candidate,
            )
            assert plan["status"] == "REVIEW", plan.get("blockers")
            dest = project / "03_计算" / kind
            args = dict(
                plan["application_plan"]["preview_parameters"],
                project_root=str(project),
                workdir=str(dest),
                potcar_path=str(potential),
                defer_potcar=False,
            )
            preview = run("vasp_input_bundle_compile", **args)
            assert preview["status"] == "preview", preview.get("blockers")
            reasons = {
                k: f"合成 CO 位点检查, 保留已审核的吸附弛豫模板设置 {k}。"
                for k in preview["missing_incar_parameter_reasons"]
            }
            args.update(
                write=True,
                parameter_reasons=reasons,
                expected_potcar_sha256=preview["potcar_order"]["potcar_sha256"],
            )
            written = run("vasp_input_bundle_compile", **args)
            assert written["status"] == "compiled", written.get("blockers")
            atoms = read(dest / "POSCAR", format="vasp")
            assert atoms.get_chemical_symbols() == ["Cu"] * (2 * n) + ["C", "O"]
            assert atoms.constraints[0].get_indices().tolist() == list(range(n))
            coords = atoms.get_scaled_positions(wrap=False)
            np.testing.assert_allclose(coords[: 2 * n], slab.fractional_coordinates, atol=1e-10)
            normal = np.cross(cell[0], cell[1])
            normal = normal / np.linalg.norm(normal)
            np.testing.assert_allclose(
                atoms.positions[-1] - atoms.positions[-2], 1.14 * normal, atol=1e-7
            )
            delta = coords[-2] - coords[n : 2 * n]
            delta[:, :2] -= np.rint(delta[:, :2])
            vectors = delta @ cell
            np.testing.assert_allclose(vectors @ normal, 1.8, atol=1e-7)
            lateral = np.linalg.norm(vectors - 1.8 * normal, axis=1)
            expected = [0] if kind == "ontop" else [1.5, 1.5]
            np.testing.assert_allclose(np.sort(lateral)[: len(expected)], expected, atol=1e-7)


def test_native_adsorption_manifest_to_relaxation_with_shared_element(tmp_path):
    project = tmp_path / "surface"
    project.mkdir()
    slab = project / "POSCAR.slab"
    slab.write_text(
        "O-containing support\n1\n12 0 0\n0 12 0\n2 0 24\nO Cu\n1 2\n"
        "Selective dynamics\nCartesian\n3 3 4 T F F\n6 3 4 T T T\n2 2 2 F F F\n"
    )
    oh = project / "OH.xyz"
    oh.write_text("2\nOH\nO 0 0 0\nH 0 0 1\n")
    ids = count(2)
    with start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(project),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        },
    ) as server:
        initialize_mcp(server)

        def run(tool, **args):
            response = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                {"server": tool.split("_")[0], "tool": tool, "arguments": args},
                next(ids),
            )
            assert response.get("result"), response.get("error")
            return response["result"]

        build_args = dict(
            slab_path=str(slab),
            adsorbate_path=str(oh),
            output_dir=str(project / "poses"),
            height=1.8,
            placement=dict(
                site_indices=[0], molecule_index=0, molecule_axis=[0, 0, 1],
                direction="surface_normal",
            ),
        )
        built = run("structure_build_adsorption_sites", **build_args)
        candidate = built["candidates"][0]
        assert candidate["adsorbate_indices"] == [1, 4]
        manifest = Path(built["manifest_path"])
        source = Path(candidate["path"])
        content = source.read_bytes()
        recommend = "vasp_recommend_task_settings"
        example = skill_example("chem-vasp-real-compute-runbook", recommend, case="adsorption_manifest")
        args = dict(example["arguments"], workdir=str(project))
        assert args["candidate_manifest_path"] == str(manifest.relative_to(project))
        assert args["structure_path"] == str(source.relative_to(project))
        result = run(recommend, **args)
        assert result["status"] == "REVIEW", result.get("blockers")
        assert result["structure_path"] == str(source)
        identity = result["modeling_source"]
        assert identity["atom_identity_map_sha256"] == candidate["atom_identity_map_sha256"]
        assert identity["adsorbate_indices_1based"] == [2, 5]
        assert identity["slab_indices_1based"] == [1, 3, 4]
        masks = result["recommendation"]["selective_dynamics"]
        assert masks["strategy"] == "preserve_existing"
        assert masks["partial_atom_indices"] == [1] and masks["fixed_atom_indices"] == [4]
        preview = result["application_plan"]["preview_parameters"]
        assert preview["expected_structure_sha256"] == hashlib.sha256(content).hexdigest()
        assert preview["kpoints"][2] == 1 and "selective_dynamics_policy" not in preview
        destination = project / "03_计算" / "OH"
        compiler = "vasp_input_bundle_compile"
        params = dict(preview, project_root=str(project), workdir=str(destination))
        receipt = run(compiler, **params)
        assert receipt["status"] == "preview", receipt.get("blockers")
        reasons = {
            k: f"合成 OH 表面, 按已审核的吸附弛豫方案核对 {k} 模板参数。"
            for k in receipt["missing_incar_parameter_reasons"]
        }
        params.update(write=True, parameter_reasons=reasons)
        for override in (
            {"adsorbate_indices": [1, 4]}, {"periodic_boundary_flags": [True, False, True]},
            {"task_family": "slab"}, {"candidate_manifest_path": "missing.json"},
            {"fixed_layer_count": 1},
        ):
            assert run(recommend, **dict(args, **override))["status"] == "BLOCK"
        original = manifest.read_bytes()
        forged = json.loads(original)
        forged["candidates"][0]["atom_identity_map"][1]["role"] = "substrate"
        manifest.write_text(json.dumps(forged))
        assert run(recommend, **args)["blockers"] == ["candidate_atom_map_unverified"]
        manifest.write_bytes(original)
        source.write_bytes(content + b"\n")
        assert run(recommend, **args)["blockers"] == ["candidate_manifest_requires_unique_poscar_match"]
        assert run(compiler, **params)["blockers"] == ["structure_identity_changed"]
        assert not destination.exists()
        source.write_bytes(content)
        written = run(compiler, **params)
        assert written["status"] == "partial", written.get("blockers")
        assert written["deferred_inputs"] == ["POTCAR"]
        assert (destination / "POSCAR").read_bytes() == source.read_bytes() == content

        slab.write_text(
            "O-containing support\n1\n12 0 0\n0 12 0\n2 0 24\nO Cu\n1 2\n"
            "Cartesian\n3 3 4\n6 3 4\n2 2 2\n"
        )
        free = run("structure_build_adsorption_sites", **dict(
            build_args, output_dir=str(project / "free"), freeze_policy={"mode": "preserve"},
        ))
        mobile = run(recommend, **dict(
            args, structure_path=free["candidates"][0]["path"],
            candidate_manifest_path=free["manifest_path"],
        ))
        assert mobile["recommendation"]["selective_dynamics"]["mobile_atom_indices"] == [1, 2, 3, 4, 5]
        assert "selective_dynamics_policy" not in mobile["application_plan"]["preview_parameters"]


def _check_adsorbate_self_images(run):
    from ase.geometry import find_mic

    cell = np.diag([2.5, 4.0, 16.0])
    slab = LocalStructureSnapshot.from_payload(
        structure_id="surface", species=["Cu", "Cu"], lattice_angstrom=cell.tolist(),
        fractional_coordinates=[[0, 0, 0.25], [0, 0, 0.4]], pbc=(True, True, False),
    )
    oco = LocalStructureSnapshot.from_payload(
        structure_id="OCO", species=["C", "O", "O"], lattice_angstrom=(np.eye(3) * 10).tolist(),
        fractional_coordinates=[[0, 0, 0], [0.116, 0, 0], [-0.116, 0, 0]], pbc=(False,) * 3,
    )
    tool = "vasp_modeling_adsorbate_candidates"
    args = dict(
        request_id="oco", slab=slab.model_dump(mode="json"), adsorbate=oco.model_dump(mode="json"),
        site_kinds=["ontop"], symm_reduce=0, orientation_anchor_index=0, distance_angstrom=1.8,
        max_configurations=2, retain_equivalent_seeds=True,
    )
    assert find_mic([2.32, 0, 0], cell, pbc=slab.pbc)[1] == pytest.approx(0.18)
    blocked = run(tool, **args)
    assert blocked["blockers"] == ["adsorbate_collision:periodic_self_image"]
    assert not blocked["candidates"] and "0.18" in blocked["detail"]
    mixed = run(tool, **args, azimuth_angles_deg=[0, 90], min_interatomic_distance_angstrom=1.3)
    assert mixed["candidate_count"] == 1  # The 1.16 A intramolecular bond is not a collision.
    metadata = mixed["candidates"][0]["metadata"]
    assert metadata["azimuth_angle_deg"] == 90
    audit = metadata["enumeration"]
    assert audit["visited"] == 2 and not audit["unsampled"]
    assert audit["collision_rejections"] == {"periodic_self_image": 1}
    assert audit["equivalent_seeds_omitted"] == 0
    expanded = run(tool, **args, surface_supercell=[2, 1, 1], coverage_fractions=[0.5])
    assert expanded["candidate_count"] == 2
    for candidate in expanded["candidates"]:
        snapshot = candidate["structure"]
        lattice = np.array(snapshot["lattice_angstrom"])
        coords = np.array(snapshot["fractional_coordinates"]) @ lattice
        assert find_mic(coords[-1] - coords[-2], lattice, pbc=slab.pbc)[1] == pytest.approx(2.32)


def test_adsorption_layer_preview_checks_existing_mask_and_reordered_rows(tmp_path):
    pytest.importorskip("pymatgen")
    from ase.io import read
    from packages.chem_compute_core.tests._mcp_router_helpers import load_chem_mcp_server

    server = load_chem_mcp_server()

    def run(tool, **arguments):
        reply = server.chem_compute_call_tool({
            "server": "vasp", "tool": tool, "execution_mode": "assist", "arguments": arguments,
        })
        assert reply.get("result"), reply.get("error")
        return reply["result"]

    cut = "vasp_modeling_slab_candidates"
    seed = skill_example("chem-scientific-modeling", cut, case="cu_surface")
    slab = run(cut, **seed["arguments"])["candidates"][0]["structure"]
    # Put the uppermost Cu first, and reverse the rows of upright C-down CO.
    support = LocalStructureSnapshot.from_payload(
        structure_id="reordered", species=slab["species"], lattice_angstrom=slab["lattice_angstrom"],
        fractional_coordinates=[slab["fractional_coordinates"][i] for i in [2, 0, 1]],
        pbc=slab["pbc"],
    )
    molecule = LocalStructureSnapshot.from_payload(
        structure_id="OC", species=["O", "C"], lattice_angstrom=(np.eye(3) * 10).tolist(),
        fractional_coordinates=[[0, 0, 0.114], [0, 0, 0]], pbc=(False, False, False),
    )

    def recommend(source, count):
        [pose] = run(
            "vasp_modeling_adsorbate_candidates", request_id="oc", slab=source.model_dump(mode="json"),
            adsorbate=molecule.model_dump(mode="json"), distance_angstrom=1.8,
            orientation_anchor_index=1, site_kinds=["ontop"], surface_supercell=[3, 3, 1],
        )["candidates"]
        return run(
            "vasp_recommend_task_settings", workdir=str(tmp_path), backend="local",
            task_family="adsorption", modeling_candidate=pose,
            periodic_boundary_flags=[True, True, False], fixed_layer_count=count,
        )

    frozen = support.model_copy(update={"constraints": ((1,),)})
    conflict = recommend(frozen, 2)
    assert conflict["blockers"] == ["modeling_candidate_fixed_layers_conflict_with_existing_mask"]
    assert conflict["application_plan"]["preview_parameters"] is None
    review = conflict["recommendation"]["selective_dynamics"]
    assert len(review["fixed_atom_indices"]) == 9
    assert len(review["requested_layer_review"]["fixed_atom_indices"]) == 18
    assert recommend(support, 3)["blockers"] == ["modeling_candidate_requested_fixed_layers_unresolved"]
    for source, layer_count in [(support, 2), (frozen, 1)]:
        plan = recommend(source, layer_count)
        args = plan["application_plan"]["preview_parameters"]
        destination = tmp_path / "preview"
        result = run(
            "vasp_input_bundle_compile", **args, project_root=str(tmp_path), workdir=str(destination),
        )
        assert result["status"] == "preview" and not destination.exists()
        text = result["files"]["POSCAR"]["content"]
        assert result["structure_identity"]["planned_sha256"] == hashlib.sha256(text.encode()).hexdigest()
        actual = read(StringIO(text), format="vasp")
        original = read(StringIO(args["poscar_content"]), format="vasp")
        np.testing.assert_allclose(actual.positions, original.positions)
        assert actual.get_chemical_symbols() == ["Cu"] * 27 + ["O", "C"]
        assert sorted(actual.constraints[0].get_indices()) == list(range(9, 9 + 9 * layer_count))
        if layer_count == 2:
            assert result["selective_dynamics_policy"]["generation_source"] == "preview_requires_vaspkit_402"
            assert not original.constraints
        else:
            assert text == args["poscar_content"]
