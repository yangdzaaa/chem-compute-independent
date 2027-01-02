"""File-level recovery through injected reads and the source stdio router."""

import errno
import gzip
import hashlib
import json
import os
import random
import shlex
import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server


@pytest.mark.skipif(os.name != "posix", reason="POSIX process supervision")
def test_transfer_preview_keeps_client_but_omits_watchdog_and_private_socket(monkeypatch):
    ports = load_mcp_module("mcp_transfer_ports")
    command = ["/usr/bin/scp", "-C", "fixture:/file", "/tmp/file"]

    def capture(**kwargs):
        assert ports._WATCH_CLIENT in kwargs["command"]
        assert "-oControlPath=/private/control" in kwargs["command"]
        return {"status": "completed", "command_preview": kwargs["command"]}

    monkeypatch.setattr(ports, "run_process_group", capture)
    token = ports._snapshot_socket.set(("fixture", "/private/control"))
    try:
        result = ports._transfer_process(command=command, tool_id="scp", timeout_seconds=10)
        assert result["command_preview"] == command
    finally:
        ports._snapshot_socket.reset(token)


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


def test_project_vasp_budget_keeps_verified_files_and_defers_unstarted(monkeypatch, tmp_path):
    collection = load_mcp_module("mcp_vasp_collection")
    root = tmp_path.resolve()
    local = root / "collection"
    target = "/authorized/project"
    files = ["INCAR", "slow.txt", "unstarted.txt"]
    calls = []
    clock = [100.0]
    monkeypatch.setattr(collection, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    data = b"fixture recovered"
    digest = hashlib.sha256(data).hexdigest()

    def resolve(_target, path, *, remaining, **_):
        assert 0 < remaining() <= 1
        calls.append(path)
        clock[0] += 0.1
        return {"status": "completed", "path": path}

    def download(arguments):
        dest = Path(arguments["local_path"])
        assert arguments["_deadline"] == 101
        assert arguments["collection_identity"]["task_id"] == "budget-task"
        if dest.name == "slow.txt":
            clock[0] = arguments["_deadline"]
            return {"status": "timeout"}
        dest.write_bytes(data)
        return {"status": "completed", "artifacts": [{"size": len(data)}]}

    def checksum(arguments):
        assert arguments["_deadline"] == 101
        return {"status": "completed", "stdout": digest}

    result = collection._project_facade_collect_vasp_read_only_outputs(
        arguments={
            "timeout_seconds": 1,
            "remote_root": target,
            "collection_identity": {
                "project_id": "budget-project",
                "task_id": "budget-task",
                "input_sha256": "a" * 64,
                "source_version": "fixture-v1",
            },
        },
        project_root=root,
        local_dir=local,
        remote_workdir=target,
        expected_artifacts=files,
        checksum_tool=checksum,
        download=download,
        resolve_source=resolve,
    )["result"]
    assert [row["name"] for row in result["artifacts"]] == ["INCAR"]
    assert result["artifacts"][0]["local_sha256"] == digest
    assert result["deferred"] == ["unstarted.txt"]
    assert calls == [target, f"{target}/INCAR", f"{target}/slow.txt"]
    assert "vasp_artifact_transfer_timeout:slow.txt" in result["blockers"]
    assert result["transfer_summary"]["elapsed_seconds"] == pytest.approx(1)


def test_project_vasp_probe_timeout_returns_verified_prefix(monkeypatch, tmp_path):
    collection = load_mcp_module("mcp_vasp_collection")
    root = tmp_path.resolve()
    local = root / "collection"
    clock = [100.0]
    monkeypatch.setattr(collection, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    content = b"already verified"
    digest = hashlib.sha256(content).hexdigest()

    def resolve(_target, path, *, remaining, **_):
        if path.endswith("slow.xml"):
            raise TimeoutError("probe budget")
        remaining()
        return {"status": "completed", "path": path}

    def download(arguments):
        path = Path(arguments["local_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return {
            "status": "completed",
            "snapshot_current": True,
            "source_sha256": digest,
            "local_sha256": digest,
            "destination_identity": [
                path.stat().st_dev,
                path.stat().st_ino,
                path.stat().st_size,
                path.stat().st_mtime_ns,
                path.stat().st_ctime_ns,
            ],
            "artifacts": [{"size": len(content)}],
        }

    def checksum(_arguments):
        return {"status": "completed", "stdout": f"{digest}  output"}

    result = collection._project_facade_collect_vasp_read_only_outputs(
        arguments={"timeout_seconds": 10},
        project_root=root,
        local_dir=local,
        remote_workdir="/source",
        expected_artifacts=["OUTCAR", "slow.xml", "later.xml"],
        checksum_tool=checksum,
        download=download,
        resolve_source=resolve,
    )["result"]
    assert result["status"] == "blocked"
    assert [row["name"] for row in result["artifacts"]] == ["OUTCAR"]
    assert result["deferred"] == ["slow.xml", "later.xml"]
    assert result["blockers"] == ["remote_artifact_resolution_timeout:slow.xml"]


@pytest.mark.skipif(os.name != "posix", reason="local read-only transfer fixture")
def test_conditional_collection_page_rebuilds_from_verified_bytes(transfer_stdio_fixture):
    remote, local, _, env = transfer_stdio_fixture
    (remote / "OSZICAR").write_bytes(b"source bytes")
    request = skill_example(
        "chem-real-compute-orchestration", "remote_transfer_get", case="conditional_collection_page"
    )
    arguments = request["arguments"]
    arguments.update(
        remote_root=str(remote), remote_path=str(remote), allowed_local_root=str(local)
    )
    process = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(process)
        schema = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            {
                "detail": "full",
                "server": "remote-transfer",
                "tool": "remote_transfer_get",
            },
        )["tools"][0]["inputSchema"]
        assert "if_page_sha256" in schema["properties"]
        invoke = "chem_compute_call_tool"
        first = call_mcp_tool(process, invoke, request, 2)["result"]
        assert first["status"] == "completed" and not first["not_modified"]
        assert first["parser_inputs"][0]["logical_name"] == "OSZICAR"
        assert first["file_page"]["next_offset"] == 1
        arguments["if_page_sha256"] = first["page_sha256"]
        unchanged = call_mcp_tool(process, invoke, request, 3)["result"]
        assert unchanged["not_modified"] and not unchanged["parser_inputs"]
        source = remote / "OSZICAR"
        stamp = source.stat()
        source.write_bytes(b"edited bytes")
        os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        conflict = call_mcp_tool(process, invoke, request, 4)["result"]
        assert conflict["status"] == "partial" and not conflict["not_modified"]
        assert conflict["failures"][0]["failure_class"] == "destination_conflict"
        arguments["if_page_sha256"] = conflict["page_sha256"]
        repeated = call_mcp_tool(process, invoke, request, 5)["result"]
        assert repeated["status"] == "partial" and repeated["not_modified"]
        assert repeated["failures"] == []
        assert (local / "OSZICAR").read_bytes() == b"source bytes"
        (local / "OSZICAR").unlink()
        again = call_mcp_tool(process, invoke, request, 6)["result"]
        assert again["status"] == "completed" and not again["not_modified"]
        assert again["parser_inputs"][0]["sha256"] == hashlib.sha256(b"edited bytes").hexdigest()
    finally:
        process.kill()
        process.wait()


@pytest.mark.skipif(os.name != "posix", reason="local Bash source guard")
def test_truncated_batch_frame_and_source_change_isolate_files(monkeypatch, tmp_path):
    plan = load_mcp_module("mcp_transfer_plan")
    root = tmp_path.resolve() / "source"
    local = tmp_path.resolve() / "received"
    root.mkdir()
    local.mkdir()
    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOTS", json.dumps({"fixture": str(root)}))
    for name in ("before", "changed", "after"):
        (root / name).write_bytes(b"published bytes\n")
    requests = []
    transports = []

    def probe(**kwargs):
        command = shlex.split(kwargs["remote_command"])
        script_args = shlex.split(command[-1]) if command[:2] == ["bash", "-lc"] else []
        is_fast = script_args[:4] == ["exec", "python3", "-I", "-c"]
        if is_fast:
            names, payload_limits = json.loads(script_args[-3]), json.loads(script_args[-1])
            requests.append(names)
            if names == ["before", "changed", "after"] and not payload_limits:
                return {"status": "completed", "stdout": "chem_transfer truncated"}
            if payload_limits and "changed" in names:
                (root / "changed").write_bytes(b"rewritten source bytes\n")
        response = subprocess.run(
            command, capture_output=True, text=True, timeout=kwargs["timeout_seconds"], check=True
        )
        return {"status": "completed", "stdout": response.stdout}

    def transport(**kwargs):
        transports.append(kwargs)
        pytest.fail("the unaffected files should be read in the guarded payload batch")

    receipt = plan.collect_transfer_plan(
        {
            "target": "fixture",
            "remote_root": str(root),
            "remote_path": str(root),
            "allowed_local_root": str(local),
            "local_path": ".",
            "files": ["before", "changed", "after"],
            "batch_small_files": True,
        },
        process_executor=transport,
        remote_executor=probe,
    )
    assert requests == [
        ["before", "changed", "after"],
        ["before"],
        ["changed", "after"],
        ["before", "changed", "after"],
    ]
    assert receipt["status"] == "partial"
    assert [row["logical_name"] for row in receipt["parser_inputs"]] == ["before", "after"]
    assert receipt["failures"][0]["failure_class"] == "source_changed"
    assert not (local / "changed").exists() and not transports


@pytest.mark.skipif(os.name != "posix", reason="local Bash and pinned publication")
@pytest.mark.parametrize(
    "source_edit",
    ["unchanged", "replace", "truncate", "range_disconnect", "range_permission", "range_enospc"],
)
def test_batched_file_recovery_skill_repairs_only_damaged_block(
    transfer_stdio_fixture, tmp_path, source_edit
):
    remote, local, _, env = transfer_stdio_fixture
    (remote / "OSZICAR").write_text(" 1 F= -.12345E+02 E0= -.12340E+02 d E =-.100E-03\n")
    chunk_size = 4 << 20
    original = b"a" * chunk_size + b"b" * chunk_size + b"c" * chunk_size
    (remote / "vasprun.xml").write_bytes(original)
    request = skill_example(
        "chem-real-compute-orchestration",
        "remote_transfer_get",
        case="batched_file_recovery",
    )
    request["arguments"].update(
        remote_root=str(remote),
        remote_path=str(remote),
        allowed_local_root=str(local),
    )
    first = start_mcp_server("compute", env_overrides=env)
    second = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(first)
        initialize_mcp(second)
        calls = "chem_compute_call_tool"
        schema = call_mcp_tool(
            first,
            "chem_compute_list_tools",
            {
                "server": "remote-transfer",
                "tool": "remote_transfer_get",
                "detail": "full",
            },
            1,
        )
        fields = schema["tools"][0]["inputSchema"]["properties"]
        assert {"batch_small_files", "repair_ranges"} <= fields.keys()
        partial = call_mcp_tool(first, calls, request, 2)["result"]
        assert partial["status"] == "partial"
        assert [row["name"] for row in partial["artifacts"]] == ["OSZICAR"]
        assert partial["transfer_summary"]["small_file_batches"] == 1
        assert not (local / "vasprun.xml").exists()
        [stage] = local.glob(".chem-xml-*/vasprun.xml")
        stage.write_bytes(original[:chunk_size] + b"x" * chunk_size + original[2 * chunk_size :])
        expected = original
        source = remote / "vasprun.xml"
        if source_edit == "replace":
            stamp = source.stat()
            expected = original[:chunk_size] + b"d" * chunk_size + original[2 * chunk_size :]
            replacement = source.with_suffix(".new")
            replacement.write_bytes(expected)
            os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            replacement.replace(source)
        if source_edit == "truncate":
            expected = original[: (9 << 20)]
            with source.open("r+b") as stream:
                stream.truncate(len(expected))
        if source_edit == "range_disconnect":
            (tmp_path / "fail-range").touch()
        if source_edit in {"range_permission", "range_enospc"}:
            failure = (
                "permission" if source_edit == "range_permission" else "local_storage_exhausted"
            )
            injected = tmp_path / (
                "deny-range" if source_edit == "range_permission" else "full-range"
            )
            injected.touch()
            denied = call_mcp_tool(second, calls, request, 2)["result"]
            assert denied["status"] == "partial"
            assert denied["failures"][0]["failure_class"] == failure
            assert denied["transfer_summary"]["transport_attempts"] == 0
            assert not (local / "vasprun.xml").exists()
            assert stage.stat().st_size == len(original)
            injected.unlink()
        recovered = call_mcp_tool(second, calls, request, 1)["result"]
        assert recovered["status"] == "completed", recovered.get("failures")
        summary = recovered["transfer_summary"]
        if source_edit == "range_disconnect":
            assert summary["transport_attempts"] == 1
            assert summary["range_read_bytes"] == 0
            assert summary["bytes_received"] == 2 * chunk_size
        else:
            assert summary["range_read_bytes"] == chunk_size
            assert summary["transport_attempts"] == 0
        assert (local / "vasprun.xml").read_bytes() == expected
        assert recovered["artifacts"][1]["sha256"] == hashlib.sha256(expected).hexdigest()
    finally:
        for process in (first, second):
            process.kill()
            process.wait()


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
        "    assert args[-2] == 'fixture'\n"
        "    command = shlex.split(args[-1])\n"
        "    if command[0] == 'sha256sum':\n"
        "        source = pathlib.Path(command[-1]).resolve(strict=True)\n"
        "        assert source.is_relative_to(home / 'remote')\n"
        "    else:\n"
        "        assert command[:2] == ['bash', '-lc']\n"
        "        program = shlex.split(command[-1])\n"
        "        if (home / 'fail-range').exists() and len(program) > 4 and 'def _emit_range' in program[4]:\n"
        "            sys.stderr.write('Connection reset by fixture peer port 22\\n'); sys.exit(255)\n"
        "        if (home / 'deny-range').exists() and len(program) > 4 and 'def _emit_range' in program[4]:\n"
        "            sys.stderr.write('Permission denied\\n'); sys.exit(1)\n"
        "        if (home / 'full-range').exists() and len(program) > 4 and 'def _emit_range' in program[4]:\n"
        "            sys.stderr.write('No space left on device\\n'); sys.exit(1)\n"
        "        if program[:4] == ['exec', 'python3', '-I', '-c'] and (home / 'stall-inline-port').exists():\n"
        "            import json, socket\n"
        "            if 'shared.log' in json.loads(program[-1]):\n"
        "                port = int((home / 'stall-inline-port').read_text())\n"
        "                with socket.create_connection(('127.0.0.1', port)) as stalled: stalled.recv(1)\n"
        "                sys.exit(1)\n"
        "    sys.exit(subprocess.run(command, check=False).returncode)\n"
        "verb, source, destination = shlex.split(sys.stdin.read())\n"
        "assert verb in ('get', 'reget') and args[-1] == 'fixture'\n"
        "source, destination = pathlib.Path(source), pathlib.Path(destination)\n"
        "assert source.is_relative_to(home / 'remote') and destination.is_relative_to(home / 'local')\n"
        "if (home / 'stall-port').exists() and source.name == 'slow.log':\n"
        "    import socket\n"
        "    with socket.create_connection(('127.0.0.1', int((home / 'stall-port').read_text()))) as stalled:\n"
        "        stalled.recv(1)\n"
        "    sys.exit(1)\n"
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
    (remote / "unrelated.log").write_bytes(b"independent completion")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "private.txt").write_text("outside fixture scope")
    (remote / "alias").symlink_to(tmp_path / "outside", target_is_directory=True)
    request = skill_example(
        "chem-real-compute-orchestration", "remote_transfer_get", case="resumable_file_plan"
    )
    request["arguments"].update(
        remote_root=str(remote),
        remote_path=str(remote),
        allowed_local_root=str(local),
        local_path="04_分析/run-results",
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
        assert discovery["tools"][0]["inputSchema"]["properties"]["files"]["maxItems"] == 10000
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
                overlap = {
                    **request,
                    "arguments": {**request["arguments"], "files": ["OUTCAR", "unrelated.log"]},
                }
                overlapping = call_mcp_tool(second, tool, overlap, 9)["result"]
                assert overlapping["status"] == "partial"
                assert [row["name"] for row in overlapping["artifacts"]] == ["unrelated.log"]
                assert overlapping["failures"][0]["status"] == "in_progress"
                assert overlapping["transfer_summary"]["transport_attempts"] == 1
            finally:
                hold.unlink(missing_ok=True)
            partial = collecting.result(timeout=10)["result"]
        assert partial["status"] == "partial"
        assert [entry["name"] for entry in partial["artifacts"]] == ["OUTCAR", "vasprun.xml"]
        assert [entry["logical_name"] for entry in partial["parser_inputs"]] == [
            "OUTCAR",
            "vasprun.xml",
        ]
        timing = load_mcp_module("mcp_transfer_timing")
        incomparable = timing.transfer_timeline({
            "first": partial["transfer_summary"], "other": overlapping["transfer_summary"],
        })
        assert incomparable["unavailable"] == "incomparable_collection_clocks"
        assert incomparable["critical_path_s"] is None and incomparable["busy_union_s"] is None
        assert partial["failures"][0]["bytes_present"] == 7
        assert not (local / "04_分析" / "run-results" / "OSZICAR").exists()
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
        first_page = {
            **request,
            "arguments": {**request["arguments"], "file_page": {"offset": 0, "limit": 1}},
        }
        second_page = {
            **first_page,
            "arguments": {**first_page["arguments"], "file_page": {"offset": 1, "limit": 2}},
        }
        page_one = call_mcp_tool(first, tool, first_page, 6)["result"]
        page_two = call_mcp_tool(second, tool, second_page, 4)["result"]
        assert page_one["file_page"]["next_offset"] == 1
        assert page_one["plan_sha256"] == page_two["plan_sha256"] == complete["plan_sha256"]
        assert page_one["parser_inputs"] + page_two["parser_inputs"] == complete["parser_inputs"]
        compact = {**request, "arguments": {**request["arguments"], "report": "changes"}}
        warm = call_mcp_tool(second, tool, compact, 5)["result"]
        assert warm["parser_inputs"] == [] and warm["transfer_summary"]["verified_files"] == 3
        assert warm["transfer_summary"]["transport_attempts"] == 0
        assert warm["page_sha256"] == complete["page_sha256"]
        project_receipt = call_mcp_tool(
            second,
            "chem_compute_project_collect",
            {
                "project_root": str(local),
                "task_id": "fixture-transfer-plan",
                "engine": "vasp",
                "backend": "remote",
                "target": "fixture",
                "remote_root": str(remote),
                "remote_workdir": str(remote),
                "local_dir": "04_分析/run-results",
                "artifact_names": ["OSZICAR"],
                "execute": True,
            },
            8,
        )
        assert project_receipt["status"] == "collected", project_receipt.get("blockers")
        [observed] = project_receipt["vasp_collection"]["collection_observation"]["artifacts"]
        assert observed["local_sha256"] == parser_input["sha256"]
        sibling = remote / "sibling"
        sibling.mkdir()
        (sibling / "OSZICAR").write_bytes(b"different task")
        collision = call_mcp_tool(
            second,
            "chem_compute_project_collect",
            {
                "project_root": str(local),
                "task_id": "fixture-transfer-other-source",
                "engine": "vasp",
                "backend": "remote",
                "target": "fixture",
                "remote_root": str(remote),
                "remote_workdir": str(sibling),
                "local_dir": "04_分析/run-results",
                "artifact_names": ["OSZICAR"],
                "execute": True,
            },
            12,
        )
        assert collision["status"] == "blocked"
        assert "collection_existing_content_conflict:OSZICAR" in collision["blockers"]
        assert (
            hashlib.sha256(Path(parser_input["path"]).read_bytes()).hexdigest()
            == parser_input["sha256"]
        )
        source = remote / "OSZICAR"
        stamp = source.stat()
        source.write_bytes(source.read_bytes().replace(b"12345", b"12346"))
        os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        changed = call_mcp_tool(second, tool, compact, 6)["result"]
        assert changed["status"] == "partial"
        assert [failure["name"] for failure in changed["failures"]] == ["OSZICAR"]
        assert changed["transfer_summary"]["reused_files"] == 2
        assert changed["page_sha256"] != warm["page_sha256"]
        [conflict] = changed["failures"]
        assert conflict["local_sha256"] == parser_input["sha256"]
        assert conflict["source_sha256"] != conflict["local_sha256"]
        source.write_bytes(source.read_bytes().replace(b"12346", b"12347"))
        os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        revised = call_mcp_tool(second, tool, compact, 11)["result"]
        assert revised["page_sha256"] != changed["page_sha256"]
        pinned = {
            **compact,
            "arguments": {
                **compact["arguments"],
                "file_sha256": {
                    "OSZICAR": parser_input["sha256"],
                },
            },
        }
        rejected = call_mcp_tool(second, tool, pinned, 10)["result"]
        [failure] = rejected["failures"]
        assert failure["expected_sha256"] == parser_input["sha256"]
        assert failure["observed_sha256"] != failure["expected_sha256"]
        assert rejected["transfer_summary"]["transport_attempts"] == 0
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
@pytest.mark.parametrize("file_budget, disconnect", [(False, False), (True, False), (True, True)])
def test_transfer_plan_shared_budget_defers_later_files(
    tmp_path, monkeypatch, file_budget, disconnect
):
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
        if staged.name != "proxy-interrupted":
            staged.write_bytes((remote / staged.name).read_bytes())
            return {"status": "completed"}
        if disconnect:
            raise ConnectionResetError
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
        "timeout_seconds": 3 if file_budget else 1,
        **({"file_timeout_seconds": 1} if file_budget else {}),
    }
    result = plan.collect_transfer_plan(args, process_executor=download, remote_executor=probe)
    assert result["status"] == "partial"
    expected = ["done", "deferred"] if file_budget else ["done"]
    assert [row["logical_name"] for row in result["parser_inputs"]] == expected
    assert result["failures"][0]["failure_class"] == (
        "temporarily_unavailable" if disconnect else "timeout"
    )
    assert result["failures"][0]["retryable"]
    assert result["deferred"] == ([] if file_budget else ["deferred"])
    assert attempts == [
        "done",
        "proxy-interrupted",
        "proxy-interrupted",
        *(["proxy-interrupted"] if disconnect else []),
        *(["deferred"] if file_budget else []),
    ]
    if file_budget:
        assert result["transfer_summary"]["elapsed_seconds"] < 3
    else:
        assert result["transfer_summary"]["elapsed_seconds"] == pytest.approx(1)
        assert budgets == sorted(budgets, reverse=True)


@pytest.mark.skipif(os.name != "posix", reason="local Bash guard")
def test_transfer_plan_append_replacement_and_single_segment_corruption(tmp_path, monkeypatch):
    plan = load_mcp_module("mcp_transfer_plan")
    remote, local = [tmp_path.resolve() / name for name in ("src", "dst")]
    remote.mkdir()
    local.mkdir()
    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOTS", json.dumps({"fixture": str(remote)}))
    original = b"a" * (9 * 1024 * 1024)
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
    offsets = []

    def fetch(**kwargs):
        destination = Path(kwargs["expected_outputs"][0])
        source = remote / destination.name
        downloads.append(destination.name)
        offset = destination.stat().st_size if destination.exists() else 0
        offsets.append(offset)
        payload = source.read_bytes()
        if enabled:
            if source.name == "growing":
                payload += b"append"
                source.write_bytes(payload)
            elif source.name == "corrupt":
                payload = payload[: 5 * 1048576] + b"b" * 1048576 + payload[6 * 1048576 :]
            else:
                replacement = source.with_suffix(".new")
                payload = b"b" + payload[1:]
                replacement.write_bytes(payload)
                replacement.replace(source)
        with destination.open("ab") as handle:
            handle.write(payload[offset:])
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
    assert partial["failures"][0]["verified_prefix_bytes"] == 4 * 1024 * 1024
    enabled = False
    recovered = plan.collect_transfer_plan(
        {**args, "files": names[1:]}, process_executor=fetch, remote_executor=probe
    )
    assert recovered["status"] == "completed"
    assert downloads == [*names, *names[1:]]
    assert offsets == [0, 0, 0, 4 * 1024 * 1024, 0]
    assert recovered["transfer_summary"]["bytes_received"] == 14 * 1024 * 1024
    assert recovered["transfer_summary"]["local_hash_reads"] == 2
    assert (local / "growing").read_bytes() == original

    compressed_name = "trajectory.gz"
    trajectory = random.Random(42).randbytes(9 * 1024 * 1024)
    compressed = gzip.compress(trajectory, compresslevel=1, mtime=0)
    (remote / compressed_name).write_bytes(compressed)
    enabled = True
    compressed_offsets = []

    def fetch_compressed(**kwargs):
        stage = Path(kwargs["expected_outputs"][0])
        offset = stage.stat().st_size if stage.exists() else 0
        compressed_offsets.append(offset)
        end = 5 * 1024 * 1024 if enabled else len(compressed)
        with stage.open("ab") as handle:
            handle.write(compressed[offset:end])
        if enabled:
            raise TimeoutError
        return {"status": "completed"}

    request = {**args, "files": [compressed_name], "repair_ranges": True}

    def unexpected_range_read(**_):
        pytest.fail("compressed stream must use the sequential resume path")

    stopped = plan.collect_transfer_plan(
        request,
        process_executor=fetch_compressed,
        remote_executor=probe,
        range_executor=unexpected_range_read,
    )
    assert stopped["status"] == "partial" and stopped["parser_inputs"] == []
    enabled = False
    done = plan.collect_transfer_plan(
        request,
        process_executor=fetch_compressed,
        remote_executor=probe,
        range_executor=unexpected_range_read,
    )
    assert done["status"] == "completed" and not done["failures"]
    assert compressed_offsets == [0, 5 * 1024 * 1024]
    assert gzip.decompress((local / compressed_name).read_bytes()) == trajectory


def test_publication_interruption_reconciles_verified_inode_and_disk_full(tmp_path, monkeypatch):
    transfer = load_mcp_module("mcp_transfer")
    destination = tmp_path / "vasprun.xml"
    content = b"verified publication"
    digest = hashlib.sha256(content).hexdigest()
    calls = []

    def fetch(**kwargs):
        calls.append(1)
        Path(kwargs["expected_outputs"][0]).write_bytes(content)
        return {"status": "completed"}

    def resume():
        return transfer._resume_output(
            target="fixture",
            remote_path="/fixture/vasprun.xml",
            destination=destination,
            digest=digest,
            timeout=5,
            process_executor=fetch,
            max_bytes=None,
            atomic_only=True,
        )

    original = os.link

    def fail_disk(*_):
        raise OSError(errno.ENOSPC, "fixture filesystem is full")

    with monkeypatch.context() as patch:
        patch.setattr(transfer.os, "link", fail_disk)
        blocked = resume()
    assert blocked["failure_class"] == "local_storage_exhausted" and not destination.exists()
    staging = Path(blocked["staging_path"])
    assert staging.read_bytes() == content

    def stop_after_link(source, target):
        original(source, target)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(transfer.os, "link", stop_after_link)
        with pytest.raises(KeyboardInterrupt):
            resume()
    assert destination.read_bytes() == content
    recovered = resume()
    assert recovered["transfer_status"] == "reused" and not staging.exists()
    assert calls == [1]


def test_project_collection_only_reuses_current_verified_inode(tmp_path):
    files = load_mcp_module("mcp_collection_files")
    path = tmp_path / "OUTCAR"
    path.write_bytes(b"observed")
    size, digest, info = files._project_facade_readback_file_facts(path, with_identity=True)
    transfer = {
        "snapshot_current": True,
        "local_sha256": digest,
        "source_sha256": digest,
        "destination_identity": files._local_file_identity(info),
    }
    assert files._verified_download_for_collection(transfer, path) == (size, digest)
    assert (
        files._verified_download_for_collection({**transfer, "snapshot_current": False}, path)
        is None
    )
    replacement = path.with_suffix(".new")
    replacement.write_bytes(b"modified")
    os.utime(replacement, ns=(info.st_atime_ns, info.st_mtime_ns))
    replacement.replace(path)
    assert files._verified_download_for_collection(transfer, path) is None


@pytest.mark.skipif(os.name != "posix", reason="POSIX transfer supervision")
def test_transfer_client_ends_when_parent_exits(tmp_path):
    ports = load_mcp_module("mcp_transfer_ports")
    ready, late = tmp_path / "started", tmp_path / "late"
    client = (
        "import pathlib, sys, time\n"
        "pathlib.Path(sys.argv[1]).touch()\n"
        "time.sleep(1)\n"
        "pathlib.Path(sys.argv[2]).touch()\n"
    )
    parent = (
        "import os, subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-I', '-c', sys.argv[1], str(os.getpid()), "
        "sys.executable, '-I', '-c', sys.argv[2], *sys.argv[3:]], start_new_session=True)\n"
        "print(child.pid, flush=True)\n"
        "child.wait()\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-I", "-c", parent, ports._WATCH_CLIENT, client, str(ready), str(late)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        for _ in range(200):
            if ready.exists():
                break
            time.sleep(0.01)
        assert ready.exists()
        process.kill()
        start = time.monotonic()
        pid, _ = process.communicate(timeout=0.8)
        assert int(pid) > 0
        assert time.monotonic() - start < 0.8
        assert not late.exists()
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=3)


@pytest.mark.skipif(os.name != "posix", reason="local Bash and process-group deadlines")
def test_silent_loopback_client_times_out_without_starving_next_file(
    tmp_path, transfer_stdio_fixture
):
    remote, local, _, env = transfer_stdio_fixture
    (tmp_path / "plan").touch()
    (remote / "slow.log").write_bytes(b"slow source")
    (remote / "fast.log").write_bytes(b"fast source")
    request = skill_example(
        "chem-real-compute-orchestration",
        "remote_transfer_get",
        case="batched_file_recovery",
    )
    request["arguments"].update(
        remote_root=str(remote),
        remote_path=str(remote),
        allowed_local_root=str(local),
        files=["slow.log", "fast.log"],
        batch_small_files=False,
        file_timeout_seconds=1,
        timeout_seconds=6,
    )
    process = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(process)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(5)
            (tmp_path / "stall-port").write_text(str(listener.getsockname()[1]))

            def stalled_connection_ends():
                connection, _ = listener.accept()
                with connection:
                    connection.settimeout(3)
                    return connection.recv(1)

            with ThreadPoolExecutor(max_workers=1) as pool:
                ended = pool.submit(stalled_connection_ends)
                result = call_mcp_tool(process, "chem_compute_call_tool", request, 1)["result"]
                assert ended.result(timeout=5) == b""
        assert [row["name"] for row in result["artifacts"]] == ["fast.log"]
        assert result["failures"][0]["failure_class"] == "timeout"
        assert not (local / "slow.log").exists()
        (tmp_path / "stall-port").unlink()
        recovered = call_mcp_tool(process, "chem_compute_call_tool", request, 2)["result"]
        assert recovered["status"] == "completed"
        assert recovered["transfer_summary"]["reused_files"] == 1
    finally:
        process.kill()
        process.wait()


@pytest.mark.skipif(os.name != "posix", reason="local read-only transfer fixture")
def test_batched_small_file_client_exit_releases_overlapping_plan(transfer_stdio_fixture, tmp_path):
    remote, local, _, env = transfer_stdio_fixture
    for name in ("shared.log", "other.log"):
        (remote / name).write_text(name + "\n")
    request = skill_example(
        "chem-real-compute-orchestration", "remote_transfer_get", case="batched_file_recovery"
    )
    request["arguments"].update(
        remote_root=str(remote),
        remote_path=str(remote),
        allowed_local_root=str(local),
        files=["shared.log"],
    )
    first = start_mcp_server("compute", env_overrides=env)
    second = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(first)
        initialize_mcp(second)
        discovery = call_mcp_tool(
            second, "chem_compute_list_tools", {"detail": "full", "server": "remote-transfer"}
        )
        assert discovery["status"] == "ok"
        invoke = "chem_compute_call_tool"
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(8)
            stall_port = tmp_path / "stall-inline-port"
            stall_port.write_text(str(listener.getsockname()[1]))
            with ThreadPoolExecutor(max_workers=1) as pool:
                running = pool.submit(call_mcp_tool, first, invoke, request, 2)
                try:
                    accepted, _ = listener.accept()
                    with accepted:
                        overlap = {
                            **request,
                            "arguments": {
                                **request["arguments"],
                                "files": ["shared.log", "other.log"],
                            },
                        }
                        partial = call_mcp_tool(second, invoke, overlap, 3)["result"]
                        assert partial["status"] == "partial"
                        assert [row["name"] for row in partial["artifacts"]] == ["other.log"]
                        assert partial["failures"][0]["status"] == "in_progress"
                        assert not (local / "shared.log").exists()
                        first.kill()
                        first.wait()
                        accepted.settimeout(5)
                        assert accepted.recv(1) == b""
                finally:
                    if first.poll() is None:
                        first.kill()
                        first.wait()
                with pytest.raises(AssertionError):
                    running.result(timeout=5)
            stall_port.unlink()
        complete = call_mcp_tool(second, invoke, overlap, 4)["result"]
        assert complete["status"] == "completed", complete["failures"]
        assert complete["transfer_summary"]["reused_files"] == 1
        assert complete["transfer_summary"]["transport_attempts"] == 0
    finally:
        for process in (first, second):
            if process.poll() is None:
                process.kill()
                process.wait()


@pytest.mark.skipif(os.name != "posix", reason="local read-only transfer fixture")
def test_verified_plan_handoff_to_xml_trajectory_and_gaussian(transfer_stdio_fixture, tmp_path):
    remote, local, _, env = transfer_stdio_fixture
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    env["CHEM_COMPUTE_EVIDENCE_ROOT"] = str(evidence)
    (tmp_path / "plan").touch()
    (remote / "sample.log").write_text(
        " SCF Done: E(RHF) = -12.34 A.U. after 5 cycles\n Normal termination of Gaussian 16\n",
    )
    (remote / "XDATCAR").write_text(
        "AIMD\n1\n10 0 0\n0 10 0\n0 0 10\nH\n1\n"
        "Direct configuration= 0\n0.5 0 0\nDirect configuration= 1\n0.6 0 0\n",
    )
    xml = (
        Path(__file__).resolve().parents[2]
        / "chem_compute_vasp/tests/fixtures/vasprun_minimal_converged.xml"
    )
    header, remainder = xml.read_bytes().split(b"\n", 1)
    (remote / "vasprun.xml").write_bytes(
        header + b"\n<!--" + b"x" * (5 << 20) + b"-->\n" + remainder
    )
    request = skill_example(
        "chem-real-compute-orchestration",
        "remote_transfer_get",
        case="batched_file_recovery",
    )
    request["arguments"].update(
        remote_root=str(remote),
        remote_path=str(remote),
        allowed_local_root=str(local),
        files=["vasprun.xml", "XDATCAR", "sample.log", "missing.log"],
    )
    process = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(process)
        tool = "chem_compute_call_tool"
        result = call_mcp_tool(process, tool, request, 1)["result"]
        assert result["status"] == "partial"
        assert result["failures"][0]["failure_class"] == "source_missing"
        parser = {row["logical_name"]: row for row in result["parser_inputs"]}
        assert set(parser) == {"vasprun.xml", "XDATCAR", "sample.log"}
        for artifact in parser.values():
            assert (
                hashlib.sha256(Path(artifact["path"]).read_bytes()).hexdigest()
                == artifact["sha256"]
            )
        xml_result = call_mcp_tool(
            process,
            tool,
            {
                "server": "vasp",
                "tool": "vasp_parse_vasprun",
                "arguments": {"path": parser["vasprun.xml"]["path"], "backend": "local"},
            },
            2,
        )["result"]
        assert xml_result["source_sha256"] == parser["vasprun.xml"]["sha256"]
        assert xml_result["free_energy_ev"] == pytest.approx(-12.3456)
        gaussian_request = {
            "project_root": str(local),
            "task_id": "transfer-fixture-parse",
            "engine": "gaussian",
            "backend": "local",
            "log_path": parser["sample.log"]["path"],
            "execute": True,
            "execution_mode": "assist",
            "analyze_arguments": {"use_cclib": False, "checks": ["minimum"]},
        }
        first = call_mcp_tool(process, "chem_compute_project_analyze", gaussian_request, 3)
        warm = call_mcp_tool(process, "chem_compute_project_analyze", gaussian_request, 4)
        assert first["analysis_result"]["last_scf_energy_hartree"] == pytest.approx(-12.34)
        assert warm["parse_reused"], (warm["parser_parameters"], warm["execution_mode"])
        assert warm["analysis_result"] == first["analysis_result"]
        trajectory_request = {
            "server": "md-analysis",
            "tool": "md_analysis_aimd",
            "arguments": {
                "project_root": str(local),
                "execute": True,
                "request": {
                    "operation": "ingest",
                    "store_path": "run.db",
                    "segments": [
                        {
                            "format": "vasp_xdatcar",
                            "path": parser["XDATCAR"]["path"],
                            "trajectory_id": "synthetic-two-frames",
                            "timestep_fs": 1,
                            "first_native_step": 0,
                            "expected_last_step": 1,
                        }
                    ],
                },
            },
        }
        trajectory = call_mcp_tool(process, tool, trajectory_request, 5)["result"]
        assert trajectory["status"] == "ok", trajectory.get("blockers")
        assert trajectory["frame_count"] == 2
        (remote / "missing.log").write_text("recovered independent file\n")
        request["arguments"]["report"] = "changes"
        recovery = call_mcp_tool(process, tool, request, 6)["result"]
        assert recovery["status"] == "completed"
        assert [art["logical_name"] for art in recovery["parser_inputs"]] == ["missing.log"]
        assert recovery["transfer_summary"]["reused_files"] == 3
        trajectory_warm = call_mcp_tool(process, tool, trajectory_request, 7)["result"]
        assert trajectory_warm["cached_segments"] == 1
        assert trajectory_warm["frame_count"] == 2 and trajectory_warm["files_written"] is False
    finally:
        process.kill()
        process.wait()


@pytest.mark.skipif(os.name != "posix", reason="local read-only transfer fixture")
def test_verified_plan_recovers_one_neb_image_and_preserves_parser_identity(
    transfer_stdio_fixture, tmp_path
):
    remote, local, _, env = transfer_stdio_fixture
    (tmp_path / "plan").touch()
    fixture = (
        Path(__file__).resolve().parents[2]
        / "chem_compute_vasp/src/chem_compute_vasp/reference_fixtures/neb_project_qualification"
    )
    names = sorted(
        p.relative_to(fixture).as_posix()
        for p in fixture.rglob("*")
        if p.is_file() and p.suffix not in {".md", ".txt"}
    )
    withheld = "01/OUTCAR"
    for name in names:
        destination = remote / name
        destination.parent.mkdir(exist_ok=True)
        (local / name).parent.mkdir(exist_ok=True)
        if name != withheld:
            shutil.copyfile(fixture / name, destination)
    request = skill_example(
        "chem-real-compute-orchestration", "remote_transfer_get", case="batched_file_recovery"
    )
    request["arguments"].update(
        remote_root=str(remote), remote_path=str(remote), allowed_local_root=str(local), files=names
    )
    process = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(process)
        discovery = call_mcp_tool(
            process,
            "chem_compute_list_tools",
            {"detail": "full", "selections": {"remote-transfer": ["remote_transfer_get"]}},
        )
        assert discovery["status"] == "ok"
        invoke = "chem_compute_call_tool"
        first = call_mcp_tool(process, invoke, request, 2)["result"]
        assert first["status"] == "partial"
        assert first["failures"] == [
            {"name": withheld, "status": "blocked", "failure_class": "source_missing"}
        ]
        assert not (local / withheld).exists()
        shutil.copyfile(fixture / withheld, remote / withheld)
        complete = call_mcp_tool(process, invoke, request, 3)["result"]
        assert complete["status"] == "completed", complete["failures"]
        assert complete["transfer_summary"]["reused_files"] == len(names) - 1
        assert complete["transfer_summary"]["bytes_received"] == (fixture / withheld).stat().st_size
        analysis = call_mcp_tool(
            process,
            "chem_compute_project_analyze",
            {
                "project_root": str(local),
                "task_id": "transfer-neb-fixture",
                "engine": "vasp",
                "backend": "local",
                "vasp_output_dir": str(local),
                "analysis_kind": "neb",
                "execute": True,
            },
            4,
        )
        assert analysis["status"] == "ok", analysis.get("blockers")
        for artifact in complete["parser_inputs"]:
            assert (
                analysis["output_identity"][artifact["logical_name"]]["sha256"]
                == artifact["sha256"]
            )
        images = analysis["analysis_result"]["images"]
        assert [row["image_id"] for row in images] == ["00", "01", "02"]
        free = [row["final_energy_ev"] for row in images]
        extrapolated = [row["energy_sigma0_ev"] for row in images]
        assert free == pytest.approx([-256.31451612, -255.97297811, -256.31561198], abs=1e-8)
        assert extrapolated == pytest.approx([-255.97992669, -255.65472488, -255.98097765], abs=1e-8)
        assert max(free) - free[0] == pytest.approx(0.34153801, abs=1e-8)
        assert max(extrapolated) - extrapolated[0] == pytest.approx(0.32520181, abs=1e-8)
        assert analysis["scientific_qualification_passed"] is False
    finally:
        process.kill()
        process.wait()


@pytest.mark.skipif(os.name != "posix", reason="local read-only transfer fixture")
def test_verified_plan_resumes_xtc_compressed_gaussian_and_orca(transfer_stdio_fixture, tmp_path):
    md = pytest.importorskip("mdtraj")
    np = pytest.importorskip("numpy")
    from chem_compute_orca.results import parse_output

    remote, local, _, env = transfer_stdio_fixture
    (remote / "top.gro").write_text(
        "sample\n3\n    1ELE     AU    1   0.000   0.000   0.000\n"
        "    2MOL      C    2   0.100   0.100   0.100\n"
        "    2MOL      N    3   0.200   0.100   0.100\n 2 2 2\n"
    )
    with md.open(str(remote / "paths.xtc"), "w") as output:
        output.write(
            np.array([[[0, 0, 0], [0.1, 0.1, 0.1], [0.2, 0.1, 0.1]]] * 3, dtype=np.float32),
            time=np.arange(3, dtype=np.float32),
            step=100 * np.arange(3, dtype=np.int32),
            box=np.broadcast_to(2 * np.eye(3, dtype=np.float32), (3, 3, 3)).copy(),
        )
    gaussian = (
        b" SCF Done: E(RHF) = -12.34 A.U. after 5 cycles\n Normal termination of Gaussian 16\n"
    )
    (remote / "gaussian.log.gz").write_bytes(gzip.compress(gaussian, mtime=0))
    (remote / "orca.out").write_text(
        "Program Version 6.1.0\nFINAL SINGLE POINT ENERGY -75.123456\n"
        "****ORCA TERMINATED NORMALLY****\n"
    )
    request = skill_example(
        "chem-real-compute-orchestration", "remote_transfer_get", case="resumable_file_plan"
    )
    request["arguments"].update(
        remote_root=str(remote),
        remote_path=str(remote),
        allowed_local_root=str(local),
        local_path=".",
        files=["top.gro", "paths.xtc", "gaussian.log.gz", "orca.out"],
        file_page={"limit": 4},
    )
    process = start_mcp_server("compute", env_overrides=env)
    try:
        initialize_mcp(process)
        invoke = "chem_compute_call_tool"
        assert (
            call_mcp_tool(
                process,
                "chem_compute_list_tools",
                {
                    "detail": "full",
                    "selections": {
                        "remote-transfer": ["remote_transfer_get"],
                        "gaussian": ["gaussian_parse_log_summary"],
                        "md-analysis": ["md_analysis_interface"],
                    },
                },
            )["status"]
            == "ok"
        )
        first = call_mcp_tool(process, invoke, request, 2)["result"]
        assert first["status"] == "partial" and first["parser_inputs"] == []
        assert [failure["bytes_present"] for failure in first["failures"]] == [7] * 4
        (tmp_path / "plan").touch()
        recovery = call_mcp_tool(process, invoke, request, 3)["result"]
        assert recovery["status"] == "completed"
        outputs = {row["logical_name"]: row for row in recovery["parser_inputs"]}
        paths = {name: row["path"] for name, row in outputs.items()}
        assert recovery["transfer_summary"]["bytes_received"] == (
            sum(row["byte_size"] for row in outputs.values()) - 28
        )
        xtc_response = call_mcp_tool(
            process,
            invoke,
            {
                "server": "md-analysis",
                "tool": "md_analysis_interface",
                "arguments": {
                    "paths": [paths["paths.xtc"]],
                    "topology": paths["top.gro"],
                    "seed": 1,
                    "surface": [0],
                    "carbon": [1],
                    "nitrogen": [2],
                    "edges_nm": [0, 0.5],
                    "step_interval": 100,
                    "discard_ps": 0,
                    "stride": 1,
                    "block_frames": 1,
                },
            },
            4,
        )
        assert xtc_response["result"] is not None, json.dumps(xtc_response, default=str)
        xtc = xtc_response["result"]
        assert xtc["frames"] == 3, xtc
        decoded = local / "gaussian.log"
        decoded.write_bytes(gzip.decompress(Path(paths["gaussian.log.gz"]).read_bytes()))
        log = call_mcp_tool(
            process,
            invoke,
            {
                "server": "gaussian",
                "tool": "gaussian_parse_log_summary",
                "arguments": {"path": str(decoded), "use_cclib": False},
            },
            5,
        )["result"]["parsed"]
        assert log["normal_termination"] and log["last_scf_energy_hartree"] == pytest.approx(-12.34)
        orca = parse_output(Path(paths["orca.out"]), use_cclib=False)
        assert orca["normal_termination"] and orca["last_scf_energy_hartree"] == pytest.approx(
            -75.123456
        )
    finally:
        process.kill()
        process.wait()
