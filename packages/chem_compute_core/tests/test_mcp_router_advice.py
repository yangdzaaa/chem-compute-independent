from __future__ import annotations

from pathlib import Path

from _mcp_router_cases import router_project_identity as router_project_identity
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    mcp_request,
    start_mcp_server,
    write_adsorption_vasp_input_set,
)


def test_compute_text_input_hygiene_scans_and_normalizes_current_workdir(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "task"
    workdir.mkdir()
    (workdir / "INCAR").write_bytes(b"ENCUT=450\r\n")
    (workdir / "input.gjf").write_bytes(b"\xef\xbb\xbf#p wb97xd/def2svp\r\n")
    (workdir / "submit.sbatch").write_bytes(b"#!/bin/bash\r\n#SBATCH --nodes=1\r\n")
    (workdir / "WAVECAR").write_bytes(b"\x00binary\r\n")

    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        audit = call_mcp_tool(
            process,
            "chem_compute_text_input_hygiene",
            {"workdir": str(workdir), "mode": "preflight"},
            1,
        )
        fixed = call_mcp_tool(
            process,
            "chem_compute_text_input_hygiene",
            {"workdir": str(workdir), "mode": "submit"},
            2,
        )
    finally:
        process.kill()

    assert audit["status"] == "BLOCK"
    assert {finding["issue"] for finding in audit["findings"]} == {"crlf", "utf8_bom"}
    assert fixed["status"] == "ok"
    assert {record["action"] for record in fixed["provenance"]} == {
        "normalized_lf",
        "removed_utf8_bom",
    }
    assert b"\r\n" not in (workdir / "INCAR").read_bytes()
    assert not (workdir / "input.gjf").read_bytes().startswith(b"\xef\xbb\xbf")
    assert (workdir / "WAVECAR").read_bytes() == b"\x00binary\r\n"


def test_compute_text_input_hygiene_covers_generic_engine_text_roles(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "task"
    workdir.mkdir()
    (workdir / "control").write_bytes(b"$chrg 0\r\n")
    (workdir / "input").write_bytes(b"coord=geom.xyz\r\n")
    (workdir / "structure.data").write_bytes(b"LAMMPS data file\r\n")

    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        fixed = call_mcp_tool(
            process,
            "chem_compute_text_input_hygiene",
            {
                "workdir": str(workdir),
                "mode": "submit",
                "preflight_issue_status": "WARN",
            },
            1,
        )
    finally:
        process.kill()

    assert fixed["status"] == "ok"
    assert {(record["file_name"], record["role"]) for record in fixed["provenance"]} == {
        ("control", "xtb_crest:text_input"),
        ("input", "xtb_crest:text_input"),
        ("structure.data", "lammps:data"),
    }
    assert b"\r\n" not in (workdir / "control").read_bytes()
    assert b"\r\n" not in (workdir / "input").read_bytes()
    assert b"\r\n" not in (workdir / "structure.data").read_bytes()


def test_compute_text_input_hygiene_remote_dry_run_is_current_workdir_scoped() -> None:
    process = start_mcp_server("compute", env_overrides={"CHEM_REMOTE_SSH_TARGET": "fixture-site"})
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "chem_compute_text_input_hygiene",
            {
                "backend": "remote",
                "target": "default",
                "workdir": "/home/example/current-task",
                "mode": "submit",
                "dry_run": True,
            },
            1,
        )
    finally:
        process.kill()

    assert payload["status"] == "dry_run"
    assert payload["target"] == "fixture-site"
    assert payload["side_effect_level"] == "P4_remote_file_write"
    assert payload["command_preview"][2].count("/home/example/current-task") == 1
    assert "os.listdir(workdir)" in payload["command_preview"][2]
    assert "os.walk" not in payload["command_preview"][2]


def test_compute_router_exposes_vasp_recommend_task_settings(tmp_path: Path) -> None:
    write_adsorption_vasp_input_set(tmp_path)
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        tools_payload = call_mcp_tool(process, "chem_compute_list_tools", {"server": "vasp"}, 1)
        assert "vasp_recommend_task_settings" in {tool["name"] for tool in tools_payload["tools"]}

        routed = call_mcp_tool(
            process,
            "chem_compute_call_tool",
            {
                "server": "vasp",
                "tool": "vasp_recommend_task_settings",
                "arguments": {
                    "workdir": str(tmp_path),
                    "task_family": "adsorption_relax",
                    "system_type": "slab_adsorbate",
                    "adsorbate_indices": [3],
                },
            },
            2,
        )
        assert routed["call_status"] == "ok" and routed["handler_executed"] is True
        assert routed["status"] == routed["result_status"] == "partial"
        assert routed["result"]["status"] == "REVIEW"
        assert routed["result"]["can_apply_automatically"] is False
        assert routed["result"]["tool"] == "vasp_recommend_task_settings"
        assert routed["result"]["recommendation"]["selective_dynamics"]["strategy"]
    finally:
        process.kill()


def test_structure_advice_preserves_selected_geometry_in_both_routes(tmp_path: Path) -> None:
    from hashlib import sha256

    for name, z in [("POSCAR", 0.0), ("CONTCAR", 0.3), ("other.vasp", 0.7)]:
        (tmp_path / name).write_text(f"Si\n1\n3 0 0\n0 3 0\n0 0 12\nSi\n1\nDirect\n0 0 {z}\n")
    with start_mcp_server("compute") as process:
        initialize_mcp(process)
        for backend in ("remote", "local"):
            args = {"backend": backend, "workdir": str(tmp_path), "task_family": "static"}
            if backend == "remote":
                args.update(target="offline", remote_fixture_mode="local_snapshot")
            for name, z in [("CONTCAR", 0.3), ("other.vasp", 0.7), ("POSCAR", 0.0)]:
                selected = tmp_path / name
                for path in (name, str(selected)):
                    values = {**args, "structure_path": path}
                    direct = call_mcp_tool(process, "chem_compute_call_tool", {
                        "server": "vasp", "tool": "vasp_recommend_task_settings", "arguments": values,
                    })["result"]
                    delegated = call_mcp_tool(process, "chem_compute_recommend_engine_settings", {
                        **values, "engine": "vasp",
                    })["recommendation_result"]
                    for result in (direct, delegated):
                        assert result["structure_summary"]["axis_max"] == z * 12  # Cartesian Å
                        assert result["structure_path"] == str(selected)
                        assert result["structure_sha256"] == sha256(selected.read_bytes()).hexdigest()
                        assert result["status"] == "REVIEW"
                        assert result["application_plan"]["preview_tool"] == "vasp_input_bundle_compile"
                        assert not result["application_plan"].get("apply_tool")
                        if backend == "remote":
                            assert len(result["remote"]["files"]) == 1
            for name in ("absent.vasp", "../other.vasp", " "):
                reply = call_mcp_tool(process, "chem_compute_recommend_engine_settings", {
                    **args, "structure_path": name, "engine": "vasp",
                })
                assert reply["status"] == "BLOCK" and reply["blockers"]


def test_recommendation_uses_slab_lattice_index_for_dipole_mesh_and_vacuum(tmp_path: Path) -> None:
    write_adsorption_vasp_input_set(tmp_path)
    selected = tmp_path / "CONTCAR"
    with start_mcp_server("compute") as process:
        initialize_mcp(process)
        for cell, expected, mesh in [
            ("20 0 0\n0 10 0\n0 0 10", "1", [1, 3, 3]),
            ("0 0 10\n20 0 0\n0 10 0", "2", [3, 1, 3]),
            ("0 10 0\n0 0 10\n20 0 0", "3", [3, 3, 1]),
        ]:
            selected.write_text(f"Pt H\n1\n{cell}\nPt H\n2 1\nCartesian\n0 0 0\n0 2 0\n2 1 1\n")
            values = {"workdir": str(tmp_path), "structure_path": selected.name, "task_family": "adsorption",
                      "surface_axis": "x", "adsorbate_indices": [2], "atom_indices_index_base": 0}
            direct = call_mcp_tool(process, "chem_compute_call_tool", {
                "server": "vasp", "tool": "vasp_recommend_task_settings", "arguments": values,
            })["result"]
            rec = direct["recommendation"]
            assert rec["incar"]["IDIPOL"]["recommended"] == expected
            assert rec["kpoints"]["mesh"] == mesh
            assert direct["structure_summary"]["vacuum_thickness"] == 18
            assert rec["selective_dynamics"]["mobile_atom_indices"] == [1, 2, 3]
            assert "no_mobile_support_layer_review_constraints" in direct["warnings"]
            delegated = call_mcp_tool(process, "chem_compute_recommend_engine_settings", {
                **values, "engine": "vasp",
            })
            assert delegated["recommendation_result"]["recommendation"] == rec
        selected.write_text(selected.read_text().replace("20 0 0", "20 2 0"))
        tilted = call_mcp_tool(process, "chem_compute_recommend_engine_settings", {
            **values, "engine": "vasp",
        })["recommendation_result"]
        assert "IDIPOL" not in tilted["recommendation"]["incar"]
        assert "LDIPOL" not in tilted["recommendation"]["incar"]
        assert tilted["structure_summary"]["vacuum_thickness"] == 18


def test_compute_router_recommends_engine_settings_with_search_plan(
    tmp_path: Path,
) -> None:
    write_adsorption_vasp_input_set(tmp_path)
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        listed = mcp_request(
            process,
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        names = {tool["name"] for tool in listed["result"]["tools"]}
        assert "chem_compute_recommend_engine_settings" in names

        payload = call_mcp_tool(
            process,
            "chem_compute_recommend_engine_settings",
            {
                "engine": "vasp",
                "workdir": str(tmp_path),
                "task_family": "adsorption_relax",
                "system_type": "slab_adsorbate",
                "adsorbate_indices": [3],
                "evidence_mode": "hybrid_live_search_ready",
            },
            2,
        )

        assert payload["status"] == "REVIEW"
        assert payload["engine"] == "vasp"
        assert payload["tool"] == "chem_compute_recommend_engine_settings"
        assert payload["delegate_tool"] == "vasp_recommend_task_settings"
        assert payload["side_effect_level"] == "P0_readonly"
        assert payload["can_apply_automatically"] is False
        assert payload["can_promote_to_success"] is False
        providers = set(payload["evidence_search_plan"]["provider_candidates"])
        assert {
            "codex_web_search",
            "firecrawl_page_extraction",
            "crossref_metadata",
            "openalex_metadata",
            "semantic_scholar_metadata",
        }.issubset(providers)
        assert payload["evidence_search_plan"]["requires_external_evidence_results"] is True
        assert payload["recommendation_result"]["tool"] == "vasp_recommend_task_settings"
        assert payload["recommendation_result"]["recommendation"]["selective_dynamics"]["strategy"]
        assert payload["boundary"]["mcp_invokes_host_web_search"] is False
        assert "ResearchDecisionPackage" in payload["boundary"]["forbidden_outputs"]
    finally:
        process.kill()


def test_compute_router_gates_external_recommendation_evidence(tmp_path: Path) -> None:
    write_adsorption_vasp_input_set(tmp_path)
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "chem_compute_recommend_engine_settings",
            {
                "engine": "vasp",
                "workdir": str(tmp_path),
                "task_family": "adsorption_relax",
                "system_type": "slab_adsorbate",
                "adsorbate_indices": [3],
                "external_evidence_results": [
                    {
                        "source_ref": "vasp-wiki-poscar",
                        "source_type": "official-documentation",
                        "title": "VASP Wiki POSCAR",
                        "url": "https://www.vasp.at/wiki/index.php/POSCAR",
                        "evidence_role": "parameter",
                        "supports": ["selective_dynamics"],
                    },
                    {
                        "source_ref": "background-review",
                        "source_type": "review",
                        "title": "Slab adsorption review",
                        "url": "https://example.invalid/review",
                        "evidence_role": "parameter",
                    },
                ],
            },
            2,
        )

        assert payload["source_quality"]["status"] == "WARN"
        assert "vasp-wiki-poscar" in payload["source_quality"]["accepted_source_refs"]
        assert "vasp-wiki-poscar" in payload["source_quality"]["parameter_evidence_source_refs"]
        assert "background-review" in payload["source_quality"]["rejected_source_refs"]
        assert "background-review" in payload["source_quality"]["background_only_source_refs"]
        assert (
            "background_only_parameter_source_rejected"
            in payload["source_quality"]["quality_flags"]
        )
        assert "parameter_evidence_available" in payload["source_quality"]["quality_flags"]
        assert payload["evidence_fusion"]["accepted_external_parameter_evidence_count"] == 1
        assert payload["evidence_fusion"]["rejected_external_evidence_count"] == 1
    finally:
        process.kill()


def test_compute_router_blocks_unsupported_engine_recommendation(tmp_path: Path) -> None:
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "chem_compute_recommend_engine_settings",
            {
                "engine": "orca",
                "workdir": str(tmp_path),
                "task_family": "single_point",
                "system_type": "molecule",
            },
            2,
        )

        assert payload["status"] == "BLOCK"
        assert payload["engine"] == "orca"
        assert payload["blockers"] == ["unsupported_engine_recommendation:orca"]
        assert payload["delegate_tool"] is None
        assert payload["can_apply_automatically"] is False
        assert payload["evidence_search_plan"]["query_intent"] == "parameter_and_method_evidence"
    finally:
        process.kill()
