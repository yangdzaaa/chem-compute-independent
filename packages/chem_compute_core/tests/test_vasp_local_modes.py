import hashlib

from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server


def test_adsorbate_mode_selection_uses_declared_boundaries_and_unique_groups(tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    header = "slab\n1\n4 0 0\n0 4 0\n0 0 12\n"
    initial = bare / "POSCAR"
    initial.write_text(header + "O\n1\nDirect\n0 0 .01\n")
    system = tmp_path / "CONTCAR"
    options = dict(
        workdir=str(tmp_path),
        task_family="phonon",
        structure_path=system.name,
        bare_slab_workdir=str(bare),
    )
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)

        def recommend(i, flags=None, **overrides):
            if flags is not None:
                overrides["periodic_boundary_flags"] = flags
            reply = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                dict(
                    server="vasp",
                    tool="vasp_recommend_task_settings",
                    arguments=options | overrides,
                ),
                i,
            )
            return reply["result"]["recommendation"]["adsorbate_vibration"]

        slab = [True, True, False]
        system.write_text(header + "O H\n1 1\nDirect\n0 0 .99\n0 0 .15\n")
        assert recommend(2, slab)["reason"] == "adsorbate_vibration_slab_match_incomplete"
        legacy = recommend(3)
        assert legacy["status"] == "candidate" and not legacy["periodicity_declared"]
        assert recommend(4, [False, True, True])["status"] == "candidate"

        system.write_text(header + "H O\n1 1\nDirect\n0 0 .15\n1 0 .01\n")
        choice = recommend(5, slab)
        assert choice["expected_mode_count"] == 3
        assert choice["periodic_boundary_flags"] == slab
        assert choice["slab_matches"][0]["system_index"] == 1
        assert choice["selective_dynamics_policy"]["groups"][1]["indices"] == [0]
        assert choice["system_sha256"] == hashlib.sha256(system.read_bytes()).hexdigest()
        assert choice["bare_sha256"] == hashlib.sha256(initial.read_bytes()).hexdigest()

        conflict = recommend(8, slab, adsorbate_indices=[2], slab_indices=[1])
        assert conflict["reason"] == "adsorbate_vibration_atom_roles_inconsistent_with_match"
        assert "preview_parameters" not in conflict
        assert recommend(9, slab, adsorbate_indices=[1], slab_indices=[1])["reason"] == (
            "adsorbate_vibration_invalid_atom_roles"
        )
        system.write_text(header + "O\n2\nDirect\n.20 0 .01\n-.2 0 .01\n")
        assert (
            recommend(6, slab, slab_match_distance_angstrom=1)["reason"]
            == "adsorbate_vibration_mobile_set_ambiguous"
        )
        resolved = recommend(
            10,
            slab,
            slab_match_distance_angstrom=1,
            adsorbate_indices=[0],
            atom_indices_index_base=0,
        )
        assert resolved["selective_dynamics_policy"]["groups"][1]["indices"] == [0]
        resolved = recommend(11, slab, slab_match_distance_angstrom=1, slab_indices=[1])
        assert resolved["selective_dynamics_policy"]["groups"][1]["indices"] == [1]
        # Nearest-first matching assigns the middle O atom to the wrong parent.
        initial.write_text(header + "O\n2\nDirect\n0 0 .01\n.4 0 .01\n")
        system.write_text(header + "O H\n2 1\nDirect\n.18 0 .01\n-.2 0 .01\n0 0 .15\n")
        choice = recommend(7, slab, slab_match_distance_angstrom=1)
        assert [r["bare_index"] for r in choice["slab_matches"]] == [1, 0]
        assert choice["selective_dynamics_policy"]["groups"][1]["indices"] == [2]


def test_reviewed_local_modes_preview_counts_planned_constraints_without_writing(tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    header = "slab\n1\n4 0 0\n0 4 0\n0 0 12\n"
    (bare / "POSCAR").write_text(header + "O\n1\nDirect\n0 0 .01\n")
    source = tmp_path / "CONTCAR"
    original = header + "H O\n1 1\nDirect\n0 0 .15\n1 0 .01\n"
    source.write_text(original)
    child = tmp_path / "child"
    with start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}
    ) as server:
        initialize_mcp(server)

        def invoke(i, tool, **args):
            reply = call_mcp_tool(
                server, "chem_compute_call_tool", dict(server="vasp", tool=tool, arguments=args), i
            )
            assert reply.get("result"), reply
            return reply["result"]

        result = invoke(
            2,
            "vasp_recommend_task_settings",
            workdir=str(tmp_path),
            task_family="phonon",
            structure_path=source.name,
            bare_slab_workdir=str(bare),
            periodic_boundary_flags=[True, True, False],
        )
        candidate = result["recommendation"]["adsorbate_vibration"]
        plan = candidate["preview_parameters"]
        assert not plan["write"]
        assert plan["expected_structure_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        compiled = invoke(3, "vasp_input_bundle_compile", workdir=str(child), **plan)
        assert compiled["status"] == "preview"
        assert compiled["selective_dynamics_policy"]["planned_fixed_indices_0based"] == [1]
        review = compiled["displacement_review"]
        assert review["requested_components"] == candidate["expected_mode_count"] == 3
        assert review["input_components"] == 6
        assert review["generated_poscar_verified"] is False
        assert review["basis_source"] == "planned_constraints_before_vaspkit"
        full = invoke(
            4,
            "vasp_input_bundle_compile",
            workdir=str(child),
            **result["application_plan"]["preview_parameters"],
        )
        assert full["displacement_review"]["requested_components"] == 6
        assert source.read_text() == original
        assert not (child / "POSCAR").exists()
        source.write_text(original.replace(".15", ".2"))
        stale = invoke(5, "vasp_input_bundle_compile", workdir=str(child), **plan)
        assert "structure_identity_changed" in stale["blockers"]


def test_planned_freeze_respects_partial_flags():
    from chem_compute_vasp.force_metrics import displacement_review
    from test_vasp_axial_handoff import AXIAL, CONFLICT, SKEW

    for original, issue in ((AXIAL, []), (SKEW, [CONFLICT])):
        mixed = original.replace("F F F", "T T T")
        reduced = displacement_review(mixed, "5", planned_fixed_indices=[0])
        assert reduced["input_components"] == 4 and reduced["requested_components"] == 1
        assert reduced["blockers"] == issue
        fixed = displacement_review(mixed, "5", planned_fixed_indices=[1])
        assert fixed["requested_components"] == 3 and not fixed["blockers"]
