"""Source MCP with real OpenSSH clients and an isolated user-space SFTP server."""

import asyncio
import json
import os
import shlex
import time

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server


@pytest.mark.skipif(os.name != "posix", reason="OpenSSH client and POSIX process supervision")
@pytest.mark.parametrize("interruption", ["none", "cancel", "timeout"])
def test_loopback_sftp_and_range_share_authenticated_transport(tmp_path, interruption):
    asyncssh = pytest.importorskip("asyncssh")
    source = tmp_path.resolve() / "source"
    destination = tmp_path.resolve() / "destination"
    source.mkdir()
    destination.mkdir()
    block = 4 << 20
    original = b"a" * block + b"b" * block + b"c" * block
    name = "trajectory.dat"
    (source / name).write_bytes(original)
    host_key = asyncssh.generate_private_key("ssh-ed25519")
    client_key = asyncssh.generate_private_key("ssh-ed25519")
    identity = tmp_path / "identity"
    client_key.write_private_key(identity)
    identity.chmod(0o600)
    connections = []
    channels = []
    partial = True
    stall_range = False
    range_started = asyncio.Event()

    class ReadOnlySFTP(asyncssh.SFTPServer):
        def __init__(self, channel):
            super().__init__(channel)
            channels.append(("sftp", channel.get_connection()))

        def map_path(self, path):
            resolved = (source / os.fsdecode(path)).resolve()
            if not resolved.is_relative_to(source):
                raise asyncssh.SFTPPermissionDenied("outside the fixture")
            return os.fsencode(resolved)

        def open(self, path, pflags, attrs):
            if pflags != asyncssh.FXF_READ:
                raise asyncssh.SFTPPermissionDenied("read-only fixture")
            if partial and path.endswith(b"/trajectory.dat"):
                # A guarded source probe still sees the complete file.
                return (source / "prefix").open("rb")
            return super().open(path, pflags, attrs)

    async def shell(process):
        is_range = "def _emit_range" in process.command
        channels.append(("range" if is_range else "probe", process.channel.get_connection()))
        if is_range and stall_range:
            range_started.set()
            await process.wait_closed()
            return
        command = shlex.split(process.command)
        assert command[:2] == ["bash", "-lc"] and str(source) in command[-1]
        child = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await child.communicate()
        process.stdout.write(stdout)
        process.stderr.write(stderr)
        process.exit(child.returncode)

    async def run():
        nonlocal partial, stall_range
        (source / "prefix").write_bytes(original[: 2 * block])
        listener = await asyncssh.listen(
            "127.0.0.1",
            0,
            server_host_keys=[host_key],
            authorized_client_keys=asyncssh.import_authorized_keys(
                client_key.export_public_key().decode()
            ),
            acceptor=connections.append,
            process_factory=shell,
            sftp_factory=ReadOnlySFTP,
            encoding=None,
        )
        try:
            port = listener.get_port()
            known_hosts = tmp_path / "known-hosts"
            known_hosts.write_bytes(f"[127.0.0.1]:{port} ".encode() + host_key.export_public_key())
            config = tmp_path / "ssh-config"
            config.write_text(
                "Host loopback-fixture\n"
                f"    HostName 127.0.0.1\n    Port {port}\n    User fixture\n"
                f'    IdentityFile "{identity}"\n    UserKnownHostsFile "{known_hosts}"\n'
                "    IdentitiesOnly yes\n    StrictHostKeyChecking yes\n"
                "    ClearAllForwardings yes\n    ForwardAgent no\n"
            )
            env = {
                "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
                "CHEM_REMOTE_PROJECT_ROOTS": json.dumps({"loopback-fixture": str(source)}),
            }
            for command in ("ssh", "sftp"):
                wrapper = tmp_path / f"fixture-{command}"
                stall_close = (
                    'case "$*" in *"-O exit "*) exec /bin/sleep 10 ;; esac\n'
                    if command == "ssh" and interruption == "timeout"
                    else ""
                )
                wrapper.write_text(
                    f'#!/bin/sh\n{stall_close}exec /usr/bin/{command} -F {shlex.quote(str(config))} "$@"\n'
                )
                wrapper.chmod(0o700)
                env[f"CHEM_COMPUTE_COMMAND_{command.upper()}"] = str(wrapper)
            server = start_mcp_server("compute", env_overrides=env)
            try:
                await asyncio.to_thread(initialize_mcp, server)
                discovery = await asyncio.to_thread(
                    call_mcp_tool,
                    server,
                    "chem_compute_list_tools",
                    {"server": "remote-transfer", "tool": "remote_transfer_get", "detail": "full"},
                )
                assert discovery["status"] == "ok"
                request = skill_example(
                    "chem-real-compute-orchestration",
                    "remote_transfer_get",
                    case="batched_file_recovery",
                )
                request["arguments"].update(
                    target="loopback-fixture",
                    remote_root=str(source),
                    remote_path=str(source),
                    allowed_local_root=str(destination),
                    files=[name],
                )
                first = await asyncio.to_thread(
                    call_mcp_tool,
                    server,
                    "chem_compute_call_tool",
                    request,
                    2,
                )
                assert first["result"]["status"] == "partial", first
                assert len(connections) == 1
                assert {"probe", "sftp"} == {kind for kind, _ in channels}
                assert not (destination / name).exists()
                stages = list(destination.glob(f".chem-xml-*/{name}"))
                assert len(stages) == 1, first
                [stage] = stages
                with stage.open("r+b") as stream:
                    stream.seek(block)
                    stream.write(b"x" * block)
                    stream.write(original[2 * block :])
                partial = False
                channels.clear()
                if interruption == "cancel":
                    stall_range = True
                    running = asyncio.create_task(
                        asyncio.to_thread(
                            call_mcp_tool, server, "chem_compute_call_tool", request, 4
                        )
                    )
                    await asyncio.wait_for(range_started.wait(), timeout=10)
                    server.kill()
                    await asyncio.to_thread(server.wait)
                    with pytest.raises(AssertionError):
                        await asyncio.wait_for(running, timeout=3)
                    assert not (destination / name).exists()
                    await asyncio.wait_for(connections[-1].wait_closed(), timeout=7)
                    stall_range = False
                    channels.clear()
                    server = start_mcp_server("compute", env_overrides=env)
                    await asyncio.to_thread(initialize_mcp, server)
                elif interruption == "timeout":
                    stall_range = True
                    budget_request = {
                        **request,
                        "arguments": {
                            **request["arguments"],
                            "timeout_seconds": 2,
                        },
                    }
                    started = time.monotonic()
                    timed = await asyncio.to_thread(
                        call_mcp_tool,
                        server,
                        "chem_compute_call_tool",
                        budget_request,
                        4,
                    )
                    assert time.monotonic() - started < 2.5
                    assert range_started.is_set()
                    assert timed["result"]["status"] == "partial"
                    assert timed["result"]["failures"][0]["failure_class"] == "timeout"
                    assert not (destination / name).exists()
                    await asyncio.wait_for(connections[-1].wait_closed(), timeout=7)
                    stall_range = False
                    channels.clear()
                second = await asyncio.to_thread(
                    call_mcp_tool,
                    server,
                    "chem_compute_call_tool",
                    request,
                    3,
                )
                repair = second["result"]
                assert repair["status"] == "completed", repair
                assert repair["transfer_summary"]["range_read_bytes"] == block
                assert repair["transfer_summary"]["transport_attempts"] == 0
                assert len(connections) == (2 if interruption == "none" else 3)
                assert {"probe", "range"} <= {kind for kind, _ in channels}
                assert {connection for _, connection in channels} == {connections[-1]}
                assert (destination / name).read_bytes() == original
                await asyncio.wait_for(connections[-1].wait_closed(), timeout=7)
            finally:
                server.kill()
                await asyncio.to_thread(server.wait)
        finally:
            listener.close()
            await listener.wait_closed()
            for connection in connections:
                connection.close()
                await connection.wait_closed()

    asyncio.run(run())
