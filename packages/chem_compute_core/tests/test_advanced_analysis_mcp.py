from __future__ import annotations

from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server


def test_advanced_analysis_discovered_and_called_through_single_mcp(tmp_path):
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path.parent / (tmp_path.name + "-evidence"))})
    try:
        initialize_mcp(process)
        listing = call_mcp_tool(process, "chem_compute_list_tools", {
            "server": "visualization", "tool": "visualization_molecular_analysis", "detail": "full"}, 2)
        assert listing["tools"][0]["inputSchema"]["properties"]["operation"]["enum"]
        result = call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "visualization", "tool": "visualization_molecular_analysis",
            "arguments": {"operation": "capabilities", "project_root": str(tmp_path)}}, 3)
        assert result["status"] == "ok", result
        assert "slice" in result["result"]["operations"]
        assert result["result"]["engines"] == ["gaussian", "orca"]
        (tmp_path / "source.log").write_text("Entering Gaussian System, Link 0=g16\n # HF/STO-3G\n")
        # Project-relative output_path must reach the owning file service, not generic staging.
        saved = call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "visualization", "tool": "visualization_molecular_analysis",
            "arguments": {"operation": "save", "project_root": str(tmp_path), "path": "scene.json",
                "document": {"schema_version": "chem.compute.molecular-scene.v1", "scene_id": "demo",
                    "atomnos": [1], "frames": [[[0, 0, 0]]]}}}, 4)
        assert saved["result"]["status"] == "saved", saved
    finally:
        process.terminate()
        process.communicate(timeout=10)
