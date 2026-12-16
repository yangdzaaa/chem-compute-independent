"""File-level recovery through injected reads and the source stdio router."""

import errno
import hashlib
import json
import os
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
        "if not size:\n"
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
