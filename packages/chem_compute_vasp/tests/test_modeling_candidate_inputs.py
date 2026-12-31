"""One selected modeling candidate, through the published recommendation and compiler."""

import hashlib
from copy import deepcopy
from io import StringIO
from itertools import count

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
        molecule = LocalStructureSnapshot.from_payload(
            structure_id="CO",
            species=["C", "O"],
            lattice_angstrom=(np.eye(3) * 10).tolist(),
            fractional_coordinates=[[0, 0, 0], [0, 0, 0.114]],
            pbc=(False, False, False),
        )

        def generate(source):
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
                coverage_fractions=[1 / 9],
                max_configurations=2,
                retain_equivalent_seeds=True,
            )["candidates"][0]

        candidate = generate(slab["structure"])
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
        constrained = generate(fixed.model_dump(mode="json"))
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
