"""The routed file-preparation stage is not a quantum chemistry run."""

import hashlib
import itertools

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server


@pytest.mark.parametrize("skill", ["chem-gaussian-real-compute-runbook", "chem-orca"])
def test_conformer_stage_tracks_only_this_invocations_writes(tmp_path, skill):
    root = tmp_path / "project"
    source = root / "prepare" / "candidates.extxyz"
    source.parent.mkdir(parents=True)
    source.write_text("3\nwater\nO 0 0 0\nH 0 0 0.97\nH 0.938 0 -0.244\n")
    request = skill_example(skill, "visualization_molecular_analysis", case="candidate_bohr")
    args = request["arguments"]
    args["project_root"] = str(root)
    ids = itertools.count(2)
    process = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(root),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })

    def invoke(expected, *, written=False, mode="real.local"):
        reply = call_mcp_tool(process, "chem_compute_call_tool", request, next(ids))
        assert reply["call_status"] == "ok", reply
        stage = reply["stage_response"]
        assert stage["source_mode"] == mode, stage
        assert stage["backend"] == "local.file"
        assert stage["stage"] == expected
        assert stage["files_written"] is written
        assert "unknown_source_mode" not in stage["blockers"]
        assert stage["qualification_ceiling"] == ("dry_run" if mode == "preview" else "not_qualified")
        for key in (
            "execution_requested", "execution_performed", "execution_completed", "process_started",
            "scheduler_accepted", "output_collected", "output_parsed", "integrity_passed",
            "scientific_qualification_passed", "evidence_recorded", "claim_release_allowed",
        ):
            assert stage[key] is False
        return reply["result"], stage

    try:
        initialize_mcp(process)
        response, stage = invoke("inputs_written", written=True)
        result = response["result"]
        assert result["scientifically_qualified"] is False
        artifact = result["candidates"][0]["artifact"]
        assert artifact["reused"] is False
        deck = root / artifact["path"]
        assert artifact["sha256"] == hashlib.sha256(deck.read_bytes()).hexdigest()
        assert stage["input_hash"] == hashlib.sha256(source.read_bytes()).hexdigest()

        response, _ = invoke("inputs_reused")
        assert response["result"]["candidates"][0]["artifact"] == {**artifact, "reused": True}

        with source.open("a") as stream:
            stream.write("3\nstretched\nO 0 0 0\nH 0 0 1.10\nH 0.938 0 -0.244\n")
        response, _ = invoke("inputs_written", written=True)
        assert [row["artifact"]["reused"] for row in response["result"]["candidates"]] == [True, False]

        args["output_stem"] = "review"
        args["parameters"]["review_only"] = True
        response, _ = invoke("plan_created", mode="preview")
        assert "artifact" not in response["result"]["candidates"][0]
        del args["parameters"]["review_only"]
        args["parameters"]["expected_sha256"] = "0" * 64
        response, stage = invoke("blocked")
        assert response["status"] == "blocked"
        assert stage["blockers"] == ["candidate_source_revision_mismatch"]
        assert not list(root.glob("review-*"))
    finally:
        process.communicate(timeout=20)
