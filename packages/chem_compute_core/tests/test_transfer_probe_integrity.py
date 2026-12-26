"""Offline wire corruption, filesystem identity and resumable transfer checks."""

import base64
import errno
import hashlib
import json
import os
import shlex
import sys
import zlib
from types import SimpleNamespace

import pytest
from _mcp_router_helpers import load_mcp_module

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX pinned source reads")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _frame(rows):
    compressed = zlib.compress(json.dumps(rows).encode())
    return "chem_transfer " + base64.b64encode(compressed).decode()


@pytest.mark.parametrize("fault", [
    "truncated", "wrong_shape", "invalid_failure", "bad_alias", "unrequested_payload",
    "invalid_segments", "nested", "corrupt", "extra_frame", "wrong_length", "bad_digest",
])
def test_incomplete_probe_never_establishes_a_snapshot(fault):
    plan = load_mcp_module("mcp_transfer_plan")
    row = [1, _digest(b"x"), None]
    rows = {
        "wrong_shape": [True],
        "invalid_failure": [[{"failure_class": "source_missing"}]],
        "bad_alias": [[1, row[1], "../outside"]],
        "unrequested_payload": [[*row, "eA=="]],
        "invalid_segments": [[*row, {row[1]: "ignored"}]],
        "wrong_length": [],
        "bad_digest": [[1, "short", None]],
    }.get(fault, [row])
    frame = _frame(rows)
    if fault == "nested":
        frame = "chem_transfer " + base64.b64encode(zlib.compress(b"[" * 2000 + b"]" * 2000)).decode()
    elif fault == "extra_frame":
        frame += "\n" + frame
    elif fault == "corrupt":
        frame = "chem_transfer YmFk"
    result = dict(status="completed", stdout=frame, stdout_truncated=fault == "truncated")
    replies, receipt = plan._probe_batch("offline", "/source", ["log"], lambda **kw: result,
                                         lambda: 1, segment_size=int(fault == "invalid_segments"))
    assert replies is None and receipt["failure_class"] == "invalid_plan_probe", replies


@pytest.mark.parametrize("fault", ["ok", "truncated", "outside", "sensitive", "wrong_index", "trailing"])
def test_probe_shell_fallback_keeps_file_identity_and_missing_class(fault):
    plan = load_mcp_module("mcp_transfer_plan")
    digest = _digest(b"verified")
    outputs = [
        {"status": "failed", "exit_code": 127},
        {"status": "completed", "stdout": (
            f"chem_snapshot|8|{digest}|{_digest(b'')}\n/source/a\nchem_plan|0|0\n"
            "remote_transfer_read_block|source_missing\nchem_plan|1|1\n"
        )},
    ]

    frame = outputs[1]
    if fault == "truncated":
        frame["stdout_truncated"] = True
    elif fault == "trailing":
        frame["stdout"] += "unverified suffix"
    elif fault == "wrong_index":
        frame["stdout"] = frame["stdout"].replace("chem_plan|0", "chem_plan|1")
    elif fault != "ok":
        alias = "/elsewhere/a" if fault == "outside" else "/source/LOCPOT"
        frame["stdout"] = frame["stdout"].replace("/source/a", alias)

    def execute(**request):
        assert request["side_effect_level"] == "P0_readonly"
        return outputs.pop(0)

    replies, receipt = plan._probe_batch("offline", "/source", ["a", "b"], execute, lambda: 3)
    assert receipt["attempts"] == 2 and receipt["probe_backend"] == "shell"
    if fault != "ok":
        assert replies is None and receipt["failure_class"] == "invalid_plan_probe"
        return
    assert replies[0]["snapshot_sha256"] == digest and replies[0]["path"] == "/source/a"
    assert replies[1]["failure_class"] == "source_missing"


def test_probe_source_and_segment_identity(tmp_path, capsys, monkeypatch):
    probe = load_mcp_module("mcp_transfer_probe")
    root = tmp_path.resolve() / "root"
    root.mkdir()
    (root / "run").mkdir()
    path = root / "run" / "log"
    data = b"entry abc\n"
    path.write_bytes(data)
    (root / "alias").symlink_to(path)
    (root / "blocked").mkdir()
    (root / "blocked" / "LOCPOT").touch()
    (root / "link").symlink_to(root / "run")
    outside = tmp_path / "unrelated"
    outside.touch()
    names = ["run/log", "alias", "../unrelated", "blocked/LOCPOT", "missing", "run", "link/log"]
    probe._probe(root, names, 0, {"run/log": len(data)})
    rows = probe.decode_probe_rows(capsys.readouterr().out, len(names))
    assert rows[0] == [len(data), _digest(data), None, base64.b64encode(data).decode()]
    assert rows[1:4] == [["remote_read_policy"]] * 3
    assert rows[4:6] == [["source_missing"], ["remote_read_policy"]]
    assert rows[6] == [len(data), _digest(data), "run/log"]
    assert probe._snapshot(root, "run/log", segment_size=4)[3] == [
        _digest(data[index:index + 4]) for index in range(0, len(data), 4)
    ]
    with pytest.raises(ValueError, match="remote_read_policy"):
        probe._probe(root / "link", ["log"], 0, {})

    real_open = probe._open_beneath

    def replace(r, relative):
        path.rename(root / "previous")
        path.write_bytes(data)
        return real_open(r, relative)

    monkeypatch.setattr(probe, "_open_beneath", replace)
    with pytest.raises(ValueError, match="source_changed"):
        probe._snapshot(root, "run/log")


@pytest.mark.parametrize("fault", ["ok", "digest", "short", "timeout", "permission", "quota"])
def test_range_repair_rechecks_failed_block_only(tmp_path, monkeypatch, fault):
    probe = load_mcp_module("mcp_transfer_probe")
    plan = load_mcp_module("mcp_transfer_plan")
    root = tmp_path.resolve()
    source = root / "source"
    stage = root / "stage"
    original = b"aaaabbbbcccc"
    source.write_bytes(original)
    damaged = b"aaaa????cccc"
    stage.write_bytes(damaged)
    info = probe._snapshot(root, "source", segment_size=4)
    snapshot = {"snapshot_size": info[0], "path": str(source)}
    calls = []

    def fetch(**request):
        from io import BytesIO

        argv = shlex.split(shlex.split(request["remote_command"])[-1])
        assert argv[:4] == ["exec", "python3", "-I", "-c"]
        directory, name, offset, size = argv[-4:]
        assert directory == str(root) and name == source.name
        assert request["preserve_stdout_bytes"] and request["stdout_limit_bytes"] == int(size)
        calls.append((int(offset), int(size)))
        output = BytesIO()
        with monkeypatch.context() as patch:
            patch.setattr(sys, "stdout", SimpleNamespace(buffer=output))
            probe._emit_range(directory, name, int(offset), int(size))
        if fault in {"timeout", "permission", "quota"}:
            failure = "local_storage_exhausted" if fault == "quota" else fault
            return {"status": "failed", "failure_class": failure}
        result = {"digest": b"xxxx", "short": b"x"}.get(fault, output.getvalue())
        return {"status": "completed", "_stdout_bytes": result}

    def repair():
        return plan._repair_staged_ranges(stage, "offline", str(root), snapshot, (4, info[3]), fetch, lambda: 3)

    errors = {"timeout": TimeoutError, "permission": PermissionError, "quota": OSError}
    if fault in errors:
        with pytest.raises(errors[fault]) as caught:
            repair()
        if fault == "quota":
            assert caught.value.errno == errno.ENOSPC
        assert stage.read_bytes() == damaged
    else:
        received = repair()
        assert received == (1 if fault == "short" else 4)
        assert stage.read_bytes() == (original if fault == "ok" else original[:4])
    assert calls == [(4, 4)]
    assert source.read_bytes() == original
    for index, size in ((-1, 1), (0, 0), (11, 2)):
        with pytest.raises(ValueError, match="invalid_source_range"):
            probe._emit_range(root, source.name, index, size)
