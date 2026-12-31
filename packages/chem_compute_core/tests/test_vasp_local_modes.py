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

        system.write_text(header + "O\n2\nDirect\n.20 0 .01\n-.2 0 .01\n")
        assert (
            recommend(6, slab, slab_match_distance_angstrom=1)["reason"]
            == "adsorbate_vibration_mobile_set_ambiguous"
        )
        # Nearest-first matching assigns the middle O atom to the wrong parent.
        initial.write_text(header + "O\n2\nDirect\n0 0 .01\n.4 0 .01\n")
        system.write_text(header + "O H\n2 1\nDirect\n.18 0 .01\n-.2 0 .01\n0 0 .15\n")
        choice = recommend(7, slab, slab_match_distance_angstrom=1)
        assert [r["bare_index"] for r in choice["slab_matches"]] == [1, 0]
        assert choice["selective_dynamics_policy"]["groups"][1]["indices"] == [2]
