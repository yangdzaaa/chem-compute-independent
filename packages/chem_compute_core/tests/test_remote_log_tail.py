import importlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.name == "nt",
    reason="Remote Linux descriptor protocol; local executable smoke requires POSIX",
)


def module():
    root = Path(__file__).resolve().parents[3] / "tools" / "mcp"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return importlib.import_module("remote_log_tail")


def capture(root, names, transform=None, previous=None, **options):
    reader = module()
    root = root.resolve()
    command = shlex.split(
        reader.build_remote_log_tail_command(
            workdir=str(root), names=names, remote_root=str(root.parent), previous=previous, **options
        )
    )
    command[0] = sys.executable
    if transform:
        command[2] = transform(command[2])
    result = subprocess.run(command, capture_output=True, text=True, timeout=5, check=True)
    return reader.decode_remote_log_tails(result.stdout, names=names, previous=previous)


def test_unchanged_tail_uses_version_cursor_and_invalidates_on_rewrite_rotation_and_truncation(tmp_path):
    path = tmp_path / "run.log"
    path.write_bytes(b"energy=-75.0\npartial")
    first = capture(tmp_path, [path.name])
    assert first[0]["last_line_complete"] is False

    def forbid_read(program):
        return program.replace("rows = []", "os.pread = lambda *args: (_ for _ in ()).throw(AssertionError('unchanged log was read'))\nrows = []")

    reused = capture(tmp_path, [path.name], transform=forbid_read, previous=first)
    assert reused[0]["reused"] and reused[0]["text"] == first[0]["text"]
    before = path.stat()
    path.write_bytes(b"energy=-76.0\npartial")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    rewritten = capture(tmp_path, [path.name], previous=reused)
    assert not rewritten[0]["reused"] and "-76.0" in rewritten[0]["text"]
    path.rename(tmp_path / "old.log")
    path.write_bytes(b"new\n")
    rotated = capture(tmp_path, [path.name], previous=rewritten)
    assert not rotated[0]["reused"] and rotated[0]["last_line_complete"]
    path.write_bytes(b"")
    truncated = capture(tmp_path, [path.name], previous=rotated)
    assert not truncated[0]["reused"] and truncated[0]["text"] == ""


def test_log_cursor_reuse_requires_requested_evidence(tmp_path):
    names = ["slurm-7.out", "stdout"]
    (tmp_path / names[0]).write_bytes(b"CHEM_START\nKILLED BY SIGNAL: 9\n" + b"x" * 40000)
    (tmp_path / names[1]).write_bytes(b"no change")
    tail = capture(tmp_path, names)
    assert "KILLED" not in tail[0]["text"]
    launch = capture(tmp_path, names, previous=tail, launch_only=True)
    assert not launch[0]["reused"] and launch[1]["reused"]
    assert launch[0]["head"].startswith("CHEM_START")
    scanned = capture(tmp_path, names, previous=launch, scan_signals=True)
    assert scanned[0]["scan"]["first"] == 9 and scanned[0]["scan"]["phase"] == "startup"
    assert not scanned[0]["reused"] and scanned[1]["reused"]
    assert all(row["reused"] for row in capture(tmp_path, names, previous=scanned, scan_signals=True))


def test_tail_has_bounded_bytes_and_hash_and_preserves_empty_log(tmp_path):
    (tmp_path / "run.log").write_bytes(b"A" * 70000 + b"Segmentation fault\n")
    (tmp_path / "run.err").write_bytes(b"")
    rows = capture(tmp_path, ["run.log", "run.err", "missing.log"])
    assert len(rows[0]["text"].encode()) == module().LOG_TAIL_MAX_BYTES
    assert rows[0]["truncated"] is True
    assert rows[0]["offset_bytes"] + rows[0]["captured_bytes"] == rows[0]["size_bytes"]
    assert rows[1]["status"] == "observed" and rows[1]["text"] == ""
    assert rows[2]["status"] == "missing"


def test_mcp_runner_keeps_the_full_bounded_log_frame_only_for_machine_reads(tmp_path):
    from _mcp_router_helpers import load_mcp_module

    reader = module()
    names = ["water.out", "stdout", "stderr"]
    root = tmp_path.resolve()
    for name in names:
        (root / name).write_bytes(b"x" * 50000)
    command = shlex.split(reader.build_remote_log_tail_command(
        workdir=str(root), names=names, remote_root=str(root.parent)
    ))
    command[0] = sys.executable
    run = load_mcp_module("mcp_process").run_process
    kwargs = dict(command=command, workdir=str(root), expected_outputs=[], env_id="test",
                  timeout_seconds=5, side_effect_level="P3_remote_probe")
    assert len(run(**kwargs, tool_id="display")["stdout"]) == 20000
    for tool_id in ("project-log-tail", "gaussian-failure-logs"):
        reply = run(**kwargs, tool_id=tool_id)
        rows = reader.decode_remote_log_tails(reply["stdout"], names=names)
        assert [item["captured_bytes"] for item in rows] == [32768] * 3


def test_long_valid_engine_prefix_is_supported(tmp_path):
    name = "a" * 120 + ".slurm.err"
    (tmp_path / name).write_text("Segmentation fault")
    assert capture(tmp_path, [name])[0]["status"] == "observed"


@pytest.mark.skipif(os.name == "nt", reason="Linux remote protocol uses descriptor flags")
def test_symlink_directory_and_fifo_rejected_without_blocking(tmp_path):
    (tmp_path / "target").write_text("secret")
    (tmp_path / "link.log").symlink_to(tmp_path / "target")
    (tmp_path / "directory.log").mkdir()
    os.mkfifo(tmp_path / "pipe.log")
    rows = capture(tmp_path, ["link.log", "directory.log", "pipe.log"])
    assert [row["status"] for row in rows] == ["unsafe"] * 3
    assert "secret" not in str(rows)
    (tmp_path / "alias").symlink_to(tmp_path, target_is_directory=True)
    reader = module()
    command = shlex.split(
        reader.build_remote_log_tail_command(
            workdir=str(tmp_path.resolve() / "alias"),
            names=["target"],
            remote_root=str(tmp_path.resolve()),
        )
    )
    command[0] = sys.executable
    result = subprocess.run(command, capture_output=True, text=True, timeout=5, check=True)
    assert (
        reader.decode_remote_log_tails(result.stdout, names=["target"])[0]["status"]
        == "unavailable"
    )


def test_file_changed_during_read_is_not_trusted(tmp_path):
    (tmp_path / "run.log").write_text("initial")

    def change(source):
        anchor = "                after = os.fstat(fd)"
        assert source.count(anchor) == 1
        return source.replace(
            anchor,
            '                with open(os.path.join(workdir, name), "a") as out: out.write("changed")\n'
            + anchor,
        )

    rows = capture(tmp_path, ["run.log"], change)
    assert rows == [{"name": "run.log", "status": "changed"}]


@pytest.mark.parametrize("names", [["../secret"], ["run.log;id"], ["run.log"] * 2, ["x"] * 4])
def test_invalid_names_blocked_before_remote_command(tmp_path, names):
    with pytest.raises(ValueError):
        module().build_remote_log_tail_command(
            workdir=str(tmp_path), names=names, remote_root=str(tmp_path.parent)
        )


def test_path_escape_and_control_characters_blocked(tmp_path):
    for workdir in [str(tmp_path / ".." / "outside"), str(tmp_path) + "\n", "/outside"]:
        with pytest.raises(ValueError):
            module().build_remote_log_tail_command(
                workdir=workdir, names=["run.log"], remote_root=str(tmp_path)
            )


def test_corrupt_frame_is_not_domain_input(tmp_path):
    (tmp_path / "run.log").write_text("test")
    reader = module()
    command = shlex.split(
        reader.build_remote_log_tail_command(
            workdir=str(tmp_path.resolve()),
            names=["run.log"],
            remote_root=str(tmp_path.resolve().parent),
        )
    )
    command[0] = sys.executable
    raw = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
    duplicate = json.dumps(raw).replace('"status":', '"status": "missing", "status":')
    with pytest.raises(ValueError, match="log_tail_response_invalid"):
        reader.decode_remote_log_tails(duplicate, names=["run.log"])
    for key, value in [
        ("last_line_complete", True),
        ("mtime_ns", 0),
        ("tail_sha256", "0" * 64),
        ("size_bytes", True),
        ("offset_bytes", 999),
        ("content_base64", "bad"),
    ]:
        changed = json.loads(json.dumps(raw))
        changed["files"][0][key] = value
        with pytest.raises(ValueError, match="log_tail_response_invalid"):
            reader.decode_remote_log_tails(json.dumps(changed), names=["run.log"])
    with pytest.raises(ValueError):
        reader.decode_remote_log_tails(json.dumps(raw), names=["other.log"])
