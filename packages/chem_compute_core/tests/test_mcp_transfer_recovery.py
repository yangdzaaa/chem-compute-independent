"""File-level recovery through injected reads and the source stdio router."""

import errno
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server


def test_read_retry_budget_and_permissions(monkeypatch):
    retry = load_mcp_module("mcp_transfer_retry")
    clock = [0.0]
    calls = []

    def remaining():
        if clock[0] >= 1:
            raise TimeoutError
        return 1 - clock[0]

    def transient(seconds):
        calls.append(seconds)
        return {
            "status": "failed",
            "exit_code": 255,
            "stderr": "Connection reset by fixture port 22",
        }

    monkeypatch.setattr(
        retry.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    response = retry.attempt_read(transient, remaining)
    assert response["status"] == "interrupted"
    assert response["attempts"] == 3
    assert calls == pytest.approx([1.0, 0.9, 0.7])

    def permission(seconds):
        calls.append(seconds)
        return {"status": "failed", "exit_code": 255, "stderr": "Permission denied (publickey)."}

    calls.clear()
    response = retry.attempt_read(permission, remaining)
    assert response["failure_class"] == "permission"
    assert not response["retryable"] and len(calls) == 1
    clock[0] = 1.0
    calls.clear()
    assert retry.attempt_read(transient, remaining, retry_timeouts=True)["status"] == "timeout"
    assert not calls


def test_corrupted_partial_and_existing_data_never_get_published_over(tmp_path):
    transfer = load_mcp_module("mcp_transfer")
    destination = tmp_path / "data.log"
    data = b"payload sent in two calls"
    arguments = dict(
        target="fixture",
        remote_path="/fixture/data.log",
        destination=destination,
        digest=hashlib.sha256(data).hexdigest(),
        max_bytes=100,
        timeout=10,
    )
    offsets = []

    def transport(**kwargs):
        staged = Path(kwargs["expected_outputs"][0])
        offset = staged.stat().st_size if staged.exists() else 0
        offsets.append(offset)
        with staged.open("ab") as file:
            file.write(data[offset:5] if len(offsets) == 1 else data[offset:])
        if len(offsets) == 1:
            raise TimeoutError
        return {"status": "completed"}

    def fetch():
        return transfer._resume_output(**arguments, process_executor=transport)

    partial = fetch()
    assert partial["status"] == "timeout"
    Path(partial["staging_path"]).write_bytes(b"wrong")
    corrupted = fetch()
    assert corrupted["failure_class"] == "checksum_mismatch"
    assert not destination.exists()
    verified = fetch()
    assert verified["local_sha256"] == arguments["digest"]
    assert verified["artifacts"][0]["sha256"] == arguments["digest"]
    assert offsets == [0, 5, 0] and destination.read_bytes() == data
    assert fetch()["transfer_status"] == "reused"
    destination.write_bytes(b"other trusted local data")
    assert fetch()["blockers"] == ["local_destination_exists"]
    assert destination.read_bytes() == b"other trusted local data"


def test_unavailable_hard_link_and_failed_readback_preserve_only_verified_bytes(
    tmp_path, monkeypatch
):
    transfer = load_mcp_module("mcp_transfer")
    staged = tmp_path / "staged"
    destination = tmp_path / "dest"
    staged.write_bytes(b"content")
    digest = hashlib.sha256(staged.read_bytes()).hexdigest()

    def no_links(*_):
        raise OSError(errno.ENOTSUP, "no hard links")

    monkeypatch.setattr(transfer.os, "link", no_links)

    def facts(path):
        data = path.read_bytes()
        return len(data), hashlib.sha256(data).hexdigest()

    with pytest.raises(ValueError, match="download_destination_digest_mismatch"):
        transfer._publish_verified_file(staged, destination, 7, "a" * 64, facts)
    assert not destination.exists() and staged.read_bytes() == b"content"
    transfer._publish_verified_file(staged, destination, 7, digest, facts)
    assert destination.read_bytes() == staged.read_bytes()
    with pytest.raises(FileExistsError):
        transfer._publish_verified_file(staged, destination, 7, digest, facts)


@pytest.fixture
def transfer_stdio_fixture(tmp_path):
    remote = (tmp_path / "remote").resolve()
    local = (tmp_path / "local").resolve()
    remote.mkdir()
    local.mkdir()
    source = remote / "OUTCAR"
    source.write_bytes(b"initial lines\nand remaining lines\n")
    driver = tmp_path / "fixture-transfer"
    driver.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, shlex, subprocess, sys, time\n"
        "home = pathlib.Path(os.environ['CHEM_TEST_TRANSFER_FIXTURE'])\n"
        "args = sys.argv[1:]\n"
        "if '-O' in args:\n"
        "    sys.exit(0)\n"
        "with (home / 'transport.log').open('a') as log:\n"
        "    log.write(pathlib.Path(sys.argv[0]).name + ' ' + ' '.join(a for a in args if a.startswith('-oControlPath=')) + '\\n')\n"
        "if pathlib.Path(sys.argv[0]).name == 'fixture-ssh':\n"
        "    if (home / 'permission').exists():\n"
        "        sys.stderr.write('Permission denied (publickey).\\n'); sys.exit(255)\n"
        "    assert args[-2] == 'fixture' and args[-1].startswith('bash -lc ')\n"
        "    sys.exit(subprocess.run(shlex.split(args[-1]), check=False).returncode)\n"
        "verb, source, destination = shlex.split(sys.stdin.read())\n"
        "assert verb in ('get', 'reget') and args[-1] == 'fixture'\n"
        "source, destination = pathlib.Path(source), pathlib.Path(destination)\n"
        "assert source.is_relative_to(home / 'remote') and destination.is_relative_to(home / 'local')\n"
        "size = destination.stat().st_size if destination.exists() else 0\n"
        "data = source.read_bytes()[size:]\n"
        "if not size and (not (home / 'plan').exists() or destination.name == 'OSZICAR'):\n"
        "    destination.write_bytes(data[:7]); sys.exit(0)\n"
        "if (home / 'hold').exists() and destination.name == 'OUTCAR':\n"
        "    (home / 'ready').touch()\n"
        "    for _ in range(1000):\n"
        "        if not (home / 'hold').exists(): break\n"
        "        time.sleep(.01)\n"
        "with destination.open('ab') as out: out.write(data)\n",
        encoding="utf-8",
    )
    driver.chmod(0o700)
    ssh = driver.with_name("fixture-ssh")
    sftp = driver.with_name("fixture-sftp")
    ssh.symlink_to(driver)
    sftp.symlink_to(driver)
    env = {
        "CHEM_TEST_TRANSFER_FIXTURE": str(tmp_path.resolve()),
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
        "CHEM_REMOTE_PROJECT_ROOTS": json.dumps({"fixture": str(remote)}),
        "CHEM_COMPUTE_COMMAND_SSH": str(ssh),
        "CHEM_COMPUTE_COMMAND_SFTP": str(sftp),
        "CHEM_COMPUTE_COMMAND_SCP": str(sftp),
    }
    return remote, local, source, env


@pytest.mark.skipif(os.name != "posix", reason="local Bash and executable fixture")
def test_skill_transfer_stdio_recovers_across_processes(tmp_path, transfer_stdio_fixture):
    remote, local, source, env = transfer_stdio_fixture
    tool = "chem_compute_call_tool"
    request = skill_example(
        "chem-real-compute-orchestration", "remote_transfer_get", case="resumable_file_snapshot"
    )
    request["arguments"].update(
        remote_root=str(remote), remote_path=str(source), allowed_local_root=str(local)
    )
    first = start_mcp_server("compute", env_overrides=env)
    second = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(first)
        initialize_mcp(second)
        servers = call_mcp_tool(first, "chem_compute_list_servers", {"compact": True}, 1)
        assert "remote-transfer" in servers["servers"]
        discovery = call_mcp_tool(
            first,
            "chem_compute_list_tools",
            {
                "server": "remote-transfer",
                "tool": "remote_transfer_get",
                "detail": "full",
            },
            2,
        )
        props = discovery["tools"][0]["inputSchema"]["properties"]
        assert "Total read budget" in props["timeout_seconds"]["description"]
        permission = tmp_path / "permission"
        permission.touch()
        denied = call_mcp_tool(first, tool, request, 3)["result"]
        assert denied["failure_class"] == "permission" and denied["resolve_result"]["attempts"] == 1
        permission.unlink()
        interrupted = call_mcp_tool(first, tool, request, 4)["result"]
        destination = local / "OUTCAR"
        assert interrupted["failure_class"] == "incomplete_download"
        assert interrupted["bytes_present"] == 7 and not destination.exists()

        hold = tmp_path / "hold"
        hold.touch()
        with ThreadPoolExecutor(max_workers=1) as pool:
            whole = pool.submit(call_mcp_tool, first, tool, request, 5)
            try:
                for _ in range(500):
                    if (tmp_path / "ready").exists():
                        break
                    time.sleep(0.01)
                assert (tmp_path / "ready").exists()
                waiting = call_mcp_tool(second, tool, request, 1)["result"]
                assert waiting["status"] == "in_progress" and waiting["bytes_present"] == 7
                other = {**request, "arguments": {**request["arguments"], "local_path": "other"}}
                assert call_mcp_tool(second, tool, other, 2)["result"]["bytes_present"] == 7
                assert call_mcp_tool(second, tool, other, 3)["result"]["status"] == "completed"
            finally:
                hold.unlink()
            completed = whole.result(timeout=10)["result"]
        assert completed["status"] == "completed" and completed["resume_offset"] == 7
        assert (
            completed["artifacts"][0]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        )
        assert destination.read_bytes() == source.read_bytes()
        readback = call_mcp_tool(second, tool, request, 4)["result"]
        assert readback["transfer_status"] == "reused" and readback["bytes_received"] == 0
        commands = (tmp_path / "transport.log").read_text().splitlines()
        scopes = {line.split()[1] for line in commands if line.startswith("fixture-sftp ")}
        assert any(sum(scope in line for line in commands) >= 3 for scope in scopes)
    finally:
        for process in (first, second):
            process.kill()
            process.wait()


@pytest.mark.skipif(os.name != "posix", reason="local Bash and executable fixture")
def test_multifile_skill_transfer_isolates_and_resumes_middle_member(
    tmp_path, transfer_stdio_fixture
):
    remote, local, _, env = transfer_stdio_fixture
    (tmp_path / "plan").touch()
    (remote / "OSZICAR").write_bytes(b"  1 F= -.12345E+02 E0= -.12340E+02 d E =-.10000E-03\n")
    (remote / "vasprun.xml").write_bytes(b"<modeling>example</modeling>")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "private.txt").write_text("outside fixture scope")
    (remote / "alias").symlink_to(tmp_path / "outside", target_is_directory=True)
    request = skill_example(
        "chem-real-compute-orchestration", "remote_transfer_get", case="resumable_file_plan"
    )
    request["arguments"].update(
        remote_root=str(remote), remote_path=str(remote), allowed_local_root=str(local)
    )
    first = start_mcp_server("compute", env_overrides=env)
    second = start_mcp_server("compute", env_overrides=env)
    hold = tmp_path / "hold"
    tool = "chem_compute_call_tool"
    try:
        initialize_mcp(first)
        initialize_mcp(second)
        discovery = call_mcp_tool(
            first,
            "chem_compute_list_tools",
            {
                "server": "remote-transfer",
                "tool": "remote_transfer_get",
                "detail": "full",
            },
            1,
        )
        assert discovery["tools"][0]["inputSchema"]["properties"]["files"]["maxItems"] == 2000
        denied = {
            **request,
            "arguments": {**request["arguments"], "remote_path": str(tmp_path / "outside")},
        }
        assert (
            call_mcp_tool(first, tool, denied, 2)["result"]["failure_class"] == "remote_path_policy"
        )
        alias = {**request, "arguments": {**request["arguments"], "files": ["alias/private.txt"]}}
        rejected = call_mcp_tool(first, tool, alias, 3)["result"]
        assert rejected["failures"][0]["failure_class"] == "remote_read_policy"
        assert not rejected["artifacts"]
        hold.touch()
        with ThreadPoolExecutor(max_workers=1) as pool:
            collecting = pool.submit(call_mcp_tool, first, tool, request, 4)
            try:
                for _ in range(500):
                    if (tmp_path / "ready").exists():
                        break
                    time.sleep(0.01)
                assert (tmp_path / "ready").exists()
                assert call_mcp_tool(second, tool, request, 1)["result"]["status"] == "in_progress"
            finally:
                hold.unlink(missing_ok=True)
            partial = collecting.result(timeout=10)["result"]
        assert partial["status"] == "partial"
        assert [entry["name"] for entry in partial["artifacts"]] == ["OUTCAR", "vasprun.xml"]
        assert [entry["logical_name"] for entry in partial["parser_inputs"]] == [
            "OUTCAR",
            "vasprun.xml",
        ]
        assert partial["failures"][0]["bytes_present"] == 7
        assert not (local / "run-results" / "OSZICAR").exists()
        complete = call_mcp_tool(second, tool, request, 2)["result"]
        assert complete["status"] == "completed"
        assert complete["transfer_summary"]["reused_files"] == 2
        assert complete["transfer_summary"]["transport_attempts"] == 1
        assert (
            complete["transfer_summary"]["bytes_received"]
            == (remote / "OSZICAR").stat().st_size - 7
        )
        for item, parser_input in zip(
            complete["artifacts"], complete["parser_inputs"], strict=True
        ):
            assert (
                item["sha256"]
                == item["remote_sha256"]
                == hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()
            )
            assert parser_input == {
                "logical_name": item["name"],
                "path": item["path"],
                "sha256": item["sha256"],
                "byte_size": item["size"],
                "status": "verified",
            }
        parser_input = complete["parser_inputs"][1]
        parsed = call_mcp_tool(
            second,
            tool,
            {
                "server": "vasp",
                "tool": "vasp_parse_oszicar",
                "arguments": {"path": parser_input["path"], "backend": "local"},
            },
            3,
        )["result"]
        assert parsed["ionic_step_count"] == 1
        assert parsed["last_free_energy"] == pytest.approx(-12.345)
        assert (
            call_mcp_tool(first, tool, request, 5)["result"]["transfer_summary"][
                "transport_attempts"
            ]
            == 0
        )
    finally:
        hold.unlink(missing_ok=True)
        for process in (first, second):
            process.kill()
            process.wait()


@pytest.mark.skipif(os.name != "posix", reason="local Bash guard")
def test_transfer_plan_shared_budget_defers_later_files(tmp_path, monkeypatch):
    from types import SimpleNamespace

    plan = load_mcp_module("mcp_transfer_plan")
    transfer = load_mcp_module("mcp_transfer")
    retry = load_mcp_module("mcp_transfer_retry")
    remote = (tmp_path / "source").resolve()
    local = (tmp_path / "destination").resolve()
    remote.mkdir()
    local.mkdir()
    names = ["done", "proxy-interrupted", "deferred"]
    for name in names:
        (remote / name).write_bytes(b"verified bytes")
    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOTS", json.dumps({"fixture": str(remote)}))
    clock = [0.0]
    timing = SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda delay: clock.__setitem__(0, clock[0] + delay)
    )
    for module in (plan, transfer, retry):
        monkeypatch.setattr(module, "time", timing)
    budgets = []

    def probe(**kwargs):
        budgets.append(kwargs["timeout_seconds"])
        process = subprocess.run(
            shlex.split(kwargs["remote_command"]), check=False, capture_output=True, text=True
        )
        clock[0] += 0.04
        return {
            "status": "completed" if not process.returncode else "failed",
            "stdout": process.stdout,
            "stderr": process.stderr,
        }

    attempts = []

    def download(**kwargs):
        budgets.append(kwargs["timeout_seconds"])
        staged = Path(kwargs["expected_outputs"][0])
        attempts.append(staged.name)
        if staged.name == "done":
            staged.write_bytes((remote / "done").read_bytes())
            return {"status": "completed"}
        if attempts.count(staged.name) == 1:
            staged.write_bytes(b"verified")
            raise ConnectionResetError
        clock[0] += kwargs["timeout_seconds"]
        raise TimeoutError

    args = {
        "target": "fixture",
        "remote_root": str(remote),
        "remote_path": str(remote),
        "allowed_local_root": str(local),
        "local_path": ".",
        "files": names,
        "timeout_seconds": 1,
    }
    result = plan.collect_transfer_plan(args, process_executor=download, remote_executor=probe)
    assert result["status"] == "partial"
    assert [row["logical_name"] for row in result["parser_inputs"]] == ["done"]
    assert result["failures"][0]["failure_class"] == "timeout"
    assert result["failures"][0]["retryable"]
    assert result["deferred"] == ["deferred"]
    assert attempts == ["done", "proxy-interrupted", "proxy-interrupted"]
    assert result["transfer_summary"]["elapsed_seconds"] == pytest.approx(1)
    assert budgets == sorted(budgets, reverse=True)


@pytest.mark.skipif(os.name != "posix", reason="local Bash guard")
def test_transfer_plan_append_replacement_and_single_segment_corruption(tmp_path, monkeypatch):
    plan = load_mcp_module("mcp_transfer_plan")
    remote, local = [tmp_path.resolve() / name for name in ("src", "dst")]
    remote.mkdir()
    local.mkdir()
    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOTS", json.dumps({"fixture": str(remote)}))
    original = b"a" * (3 * 1024 * 1024)
    names = ["growing", "corrupt", "replaced"]
    for name in names:
        (remote / name).write_bytes(original)

    def probe(**kwargs):
        command = subprocess.run(
            shlex.split(kwargs["remote_command"]),
            check=False,
            capture_output=True,
            text=True,
            timeout=kwargs["timeout_seconds"],
        )
        return {
            "status": "failed" if command.returncode else "completed",
            "stdout": command.stdout,
            "stderr": command.stderr,
        }

    enabled = True
    downloads = []

    def fetch(**kwargs):
        destination = Path(kwargs["expected_outputs"][0])
        source = remote / destination.name
        downloads.append(destination.name)
        payload = source.read_bytes()
        if enabled:
            if source.name == "growing":
                payload += b"append"
                source.write_bytes(payload)
            elif source.name == "corrupt":
                payload = payload[:1048576] + b"b" * 1048576 + payload[2097152:]
            else:
                replacement = source.with_suffix(".new")
                payload = b"b" + payload[1:]
                replacement.write_bytes(payload)
                replacement.replace(source)
        destination.write_bytes(payload)
        return {"status": "completed"}

    args = {
        "target": "fixture",
        "remote_root": str(remote),
        "remote_path": str(remote),
        "allowed_local_root": str(local),
        "local_path": ".",
        "files": names,
    }
    partial = plan.collect_transfer_plan(args, process_executor=fetch, remote_executor=probe)
    assert partial["status"] == "partial"
    [artifact] = partial["artifacts"]
    assert artifact["source_change"] == "appended_during_transfer"
    assert artifact["snapshot_current"] is False
    assert Path(artifact["path"]).read_bytes() == original
    assert {row["name"]: row["failure_class"] for row in partial["failures"]} == {
        "corrupt": "checksum_mismatch",
        "replaced": "source_changed",
    }
    assert not any((local / name).exists() for name in names[1:])
    enabled = False
    recovered = plan.collect_transfer_plan(
        {**args, "files": names[1:]}, process_executor=fetch, remote_executor=probe
    )
    assert recovered["status"] == "completed"
    assert downloads == [*names, *names[1:]]
    assert recovered["transfer_summary"]["local_hash_reads"] == 2
    assert (local / "growing").read_bytes() == original
