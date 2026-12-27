"""Run the exact remote listing pipeline with pre-coreutils-8.25 head."""

import os
import shlex
import shutil
import subprocess

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import validate
from test_mcp_catalog_delivery import invoke as invoke


@pytest.mark.parametrize(("fault", "code"), [
    ({"timed_out": True}, 0), ({"stderr_truncated": True}, 141), ({"stdout_truncated": True}, 0),
    ({"failure_class": "timeout"}, 141), ({"failure_class": "permission_denied"}, 141),
    ({"stderr": "find: permission denied"}, 1), ({"exit_code": None}, 0),
])
def test_failed_tree_observation_never_certifies_permissions(monkeypatch, fault, code):
    remote = load_mcp_module("servers.remote_cluster")
    output = "d:me|4096:700|/test\0f:me|12:600|/test/log\0"
    receipt = {"status": "completed", "exit_code": code, **fault}
    monkeypatch.setattr(remote, "remote_text_or_fixture", lambda *a, **kw: (output, receipt))
    tree = remote.remote_project_tree({"project_root": "/test", "max_entries": 1})
    assert tree["status"] == "failed" and tree["truncated"] and not tree["can_promote_to_success"]


def test_tree_modes_stay_separate_from_sizes_and_untrusted_names(monkeypatch):
    remote = load_mcp_module("servers.remote_cluster")
    names = ["/test", "/test/ a\nb|7:777|c\\d ", "/test/中文", "/test/:000"]
    rows = ["d:me|4096:2700", "f:me|42:600", "l:me|2:777", "p:me|0:0"]
    output = "".join(f"{row}|{path}\0" for row, path in zip(rows, names, strict=True))
    calls = []

    def observe(arguments, command, **kwargs):
        calls.append(command)
        return output, {"status": "completed", "exit_code": 0}

    monkeypatch.setattr(remote, "remote_text_or_fixture", observe)
    tree = remote.remote_project_tree({"project_root": "/test", "max_depth": 1, "max_entries": 4})
    assert tree["status"] == "ok" and not tree["truncated"]
    assert [row["path"] for row in tree["entries"]] == names
    assert [row["mode"] for row in tree["entries"]] == ["2700", "600", "777", "000"]
    assert [row["size"] for row in tree["entries"]] == [4096, 42, 2, 0]
    assert all(row["owner"] == "me" for row in tree["entries"])
    assert len(calls) == 1 and "%s:%m" in calls[0] and "-maxdepth 1" in calls[0]
    assert "mode" not in remote.parse_find_rows("d:me|0|/test\n", "/test")[0]
    for invalid in ("", "888", "10000", "\u0667\u0660\u0660"):
        output = f"d:me|0:{invalid}|/test\0"
        assert remote.remote_project_tree({"project_root": "/test"})["status"] == "failed"


@pytest.mark.skipif(not shutil.which("bash"), reason="remote shell contract needs Bash")
@pytest.mark.parametrize("limit", [1, 3, 4])
def test_old_head_limits_complete_nul_records(monkeypatch, limit):
    remote = load_mcp_module("servers.remote_cluster")
    records = ["d:user|0:700|/test", "f:user|3:600|/test/ a\nb|c\\d ", "l:user|1:777|/test/中文"]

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
    assert [e["mode"] for e in tree["entries"]] == ["700", "600", "777"][:limit]


@pytest.mark.parametrize(("code", "timed_out", "records", "status"), [
    (141, False, 2, "ok"), (141, True, 2, "failed"), (141, False, 1, "failed"),
    (1, False, 2, "failed"), (0, True, 2, "failed"),
])
def test_pipe_close_requires_exact_evidence_and_no_timeout(monkeypatch, code, timed_out, records, status):
    remote = load_mcp_module("servers.remote_cluster")
    output = "".join(["d:user|0|/test\0", "f:user|2|/test/a\0"][:records])

    def read(**kwargs):
        return {"status": "completed", "exit_code": code, "timed_out": timed_out, "stdout": output}

    monkeypatch.setattr(remote, "run_remote_snapshot_process", read)
    tree = remote.remote_project_tree({"target": "default", "project_root": "/test", "max_entries": 1})
    assert tree["status"] == status
    assert tree["truncated"] is (records == 2)


@pytest.mark.parametrize("diagnostic", ["", "find: permission denied"])
def test_expected_limit_with_locale_warning_keeps_actual_find_errors(monkeypatch, diagnostic):
    remote = load_mcp_module("servers.remote_cluster")
    warning = "bash: warning: setlocale: LC_ALL: cannot change locale (C.UTF-8)\n"
    result = {"status": "failed", "exit_code": 141, "stderr": warning + diagnostic,
              "stdout": "d:user|0|/test\0f:user|2|/test/a\0"}
    monkeypatch.setattr(remote, "run_remote_snapshot_process", lambda **_: result)
    tree = remote.remote_project_tree({"target": "default", "project_root": "/test", "max_entries": 1})
    assert tree["status"] == ("failed" if diagnostic else "ok")
    assert tree["truncated"] and tree["execution"]["stderr"] == warning + diagnostic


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
        assert root["entries"][0]["mode"] == format(tmp_path.lstat().st_mode & 0o7777, "03o")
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


def test_tree_mode_survives_codex_wire_budget_and_selective_read(tmp_path, invoke):
    root = tmp_path / "tree"
    root.mkdir()
    for index in range(200):
        (root / f"data-{index:03d}-目录").touch()
    args = skill_example("chem-real-compute-orchestration", "remote_project_tree", case="root_owner")
    args["arguments"] = dict(backend="local", project_root=str(root), max_depth=1, max_entries=200)
    bounded = invoke("chem_compute_call_tool", args)
    read = bounded["delivery"]["next_call"]
    request = dict(read["arguments"], result_path=["result", "entries", 199])
    entry = invoke(read["tool"], request)["result"]["value"]
    assert entry["relative_path"] == "data-198-目录"
    assert entry["mode"] == format(os.lstat(entry["path"]).st_mode & 0o7777, "03o")
    request["result_path"] = ["result", "truncated"]
    assert invoke(read["tool"], request)["result"]["value"] is True
