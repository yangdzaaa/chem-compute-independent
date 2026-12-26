"""Run the exact remote listing pipeline with pre-coreutils-8.25 head."""

import shlex
import shutil
import subprocess

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate


@pytest.mark.skipif(not shutil.which("bash"), reason="remote shell contract needs Bash")
@pytest.mark.parametrize("limit", [1, 3, 4])
def test_old_head_limits_complete_nul_records(monkeypatch, limit):
    remote = load_mcp_module("servers.remote_cluster")
    records = ["d:user|0|/test", "f:user|3|/test/ a\nb|c\\d ", "l:user|1|/test/中文"]

    def observe(arguments, command, **kwargs):
        assert kwargs["preserve_stdout"]
        script = shlex.split(command)[-1]
        preamble = (
            'head() { echo "invalid option -- z" >&2; return 1; }\n'
            "find() { printf '%s\\0' " + shlex.join(records) + "; }\n"
        )
        result = subprocess.run(
            ["bash", "-c", preamble + script], capture_output=True, text=True, timeout=5
        )
        assert result.stderr == ""
        assert result.stdout == "".join(row + "\0" for row in records[:limit + 1])
        return result.stdout, {"status": "completed", "exit_code": result.returncode}

    monkeypatch.setattr(remote, "remote_text_or_fixture", observe)
    tree = remote.remote_project_tree({"project_root": "/test", "max_entries": limit})
    assert tree["status"] == "ok"
    assert tree["truncated"] == (limit < len(records))
    assert [e["path"] for e in tree["entries"]] == [r.split("|", 2)[2] for r in records[:limit]]


def test_directory_skill_protocol_and_limit(tmp_path):
    args = skill_example("chem-real-compute-orchestration", "remote_project_tree", case="root_owner")
    assert args["arguments"]["backend"] == "remote"
    args["arguments"].update(backend="local", project_root=str(tmp_path))
    args["arguments"].pop("target")
    (tmp_path / "child").mkdir()
    process = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    try:
        initialize_mcp(process)
        servers = call_mcp_tool(process, "chem_compute_list_servers", {"compact": True}, 2)
        assert args["server"] in servers["servers"]
        query = dict(server=args["server"], tool=args["tool"], detail="full")
        schema = call_mcp_tool(process, "chem_compute_list_tools", query, 3)["tools"][0]
        validate(args["arguments"], schema["inputSchema"])
        root = call_mcp_tool(process, "chem_compute_call_tool", args, 4)["result"]
        assert root["status"] == "ok" and not root["truncated"]
        assert root["entries"][0]["relative_path"] == "." and not root["can_promote_to_success"]
        args["arguments"].update(project_root=root["entries"][0]["path"], max_depth=1)
        short = call_mcp_tool(process, "chem_compute_call_tool", args, 5)["result"]
        assert short["truncated"] and len(short["entries"]) == 1
        args["arguments"].update(max_entries=2)
        full = call_mcp_tool(process, "chem_compute_call_tool", args, 6)["result"]
        assert not full["truncated"] and full["entries"][1]["relative_path"] == "child"
    finally:
        process.terminate()
        process.wait(timeout=10)
