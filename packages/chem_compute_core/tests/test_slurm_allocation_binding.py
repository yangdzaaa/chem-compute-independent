"""An identical numeric ID and clock do not override explicit allocation conflicts."""
import os
import sys

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate
from test_remote_slurm_monitor import SACCT_HEADER, job_result, sacct_row, scontrol_row, source


@pytest.mark.parametrize(("member", "restart"), [
    ("123_5", "1"), ("124_4", "1"), ("123_4", "0"), ("123_4", "1"), ("123_4", ""),
])
def test_numeric_alias_keeps_cost_for_only_one_array_element(monkeypatch, member, restart):
    result = job_result(
        monkeypatch, "127",
        controller=source(scontrol_row("127", "COMPLETED", array_job_id="123", array_task_id="4", restarts="1")),
        accounting=source(
            SACCT_HEADER + "|Restarts|AllocCPUS|ElapsedRaw\n"
            + sacct_row(member, "COMPLETED", raw_job_id="127") + f"|{restart}|32|600"
        ),
    )
    controller = result["jobs"]["lookup_by_job"]["127"]
    assert controller["ArrayTaskId"] == "4" and controller["JobState"] == "COMPLETED"
    evidence = result["jobs"]["accounting_by_job"]["127"]
    if member != "123_4" or restart == "0":
        assert evidence is None
        assert result["status"] == "partial"
        assert result["sources"][-1]["error"]["failure_class"] == "scheduler_allocation_identity_mismatch"
    else:
        assert evidence["AllocCPUS"] == "32"
        assert evidence["ElapsedRaw"] == "600"
        assert evidence["allocation_epoch"] == controller["allocation_epoch"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX fixture client")
def test_skill_keeps_live_identity_on_conflicting_accounting(tmp_path):
    request = skill_example("chem-real-compute-orchestration", "remote_job_detail")
    request["arguments"].update(target="fixture.invalid", job_ids=["123_4"], include_sacct=True)
    client = tmp_path / "ssh"
    client.write_text(f"#!{sys.executable}\n" + """
from pathlib import Path
import sys
if "scontrol" in sys.argv[-1]:
    print("JobId=127 ArrayJobId=123 ArrayTaskId=4 JobState=COMPLETED Restarts=1")
elif "sacct" in sys.argv[-1]:
    print("JobID|JobIDRaw|State|Restarts|ElapsedRaw")
    print("123_4|127|COMPLETED|" + Path(__file__).with_name("attempt").read_text() + "|600")
else:
    sys.exit(5)
""")
    client.chmod(0o700)
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_COMMAND_SSH": str(client), "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
    }) as server:
        initialize_mcp(server)
        query = dict(server=request["server"], tool=request["tool"], detail="full")
        schema = call_mcp_tool(server, "chem_compute_list_tools", query, 2)["tools"][0]["inputSchema"]
        validate(request["arguments"], schema)
        for attempt in (0, 1):
            (tmp_path / "attempt").write_text(str(attempt))
            result = call_mcp_tool(server, "chem_compute_call_tool", request, attempt + 3)["result"]
            row, = result["jobs"]
            assert row["JobId"] == "123_4" and row["SchedulerJobId"] == "127"
            assert not result["can_promote_to_success"]
            if attempt:
                assert result["status"] == "ok" and row["accounting"]["ElapsedRaw"] == "600"
            else:
                assert result["status"] == "partial_ok" and not row.get("accounting")
                fallback = result["failed_by_job"]["123_4"]["fallback"]
                assert fallback["failure_class"] == "scheduler_allocation_identity_mismatch"
