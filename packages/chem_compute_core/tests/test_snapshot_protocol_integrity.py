"""Local replay of the shared transport contract. No connection or real site files."""
from __future__ import annotations

import base64
import hashlib
import os

import pytest

from chem_compute_core import runtime_support as rt

META = "__CHEM_FILE_META__"
BODY = "__CHEM_FILE__"
END = "__CHEM_ENDFILE__"
PROBE = "__CHEM_GAUSSIAN_PROBE__"
DONE = "__CHEM_GAUSSIAN_PROBE_DONE__"
HASH = hashlib.sha256(b"").hexdigest()


def framed(name="water.log", data=b"", *, reason="present"):
    body = base64.encodebytes(data).decode()
    sha = hashlib.sha256(data).hexdigest()
    return f"{META}|{name}|{len(data)}|{reason}|{sha}\n{BODY}|{name}|{len(data)}\n{body}{END}\n"


def summary(raw=b"TITEL = fixture\nignore\nVRHFIN = H\n"):
    return "__CHEM_FILE_SUMMARY__|POTCAR\n" + base64.encodebytes(raw).decode() + "__CHEM_ENDSUMMARY__\n"


def test_local_replay_empty_body_is_distinct_from_missing_denied_and_oversized(tmp_path):
    data = bytes(range(256)) * 3
    stream = (
        "informational banner\n" + framed() + framed("geometry.out", data)
        + f"{META}|third.log|2048|oversized|{HASH}\n" + framed("third.log.tail", b"tail")
        + "__CHEM_FILE_UNAVAILABLE__|absent|missing\n__CHEM_FILE_UNAVAILABLE__|denied|permission_denied\n"
        + f"{META}|POTCAR|99|metadata_only|{HASH}\n__CHEM_POTCAR_META__|dataset_end_count|1\n" + summary()
    )
    assert rt.decode_remote_snapshot_stdout("", tmp_path) == {}
    result = rt.decode_remote_snapshot_stdout(stream, tmp_path)
    assert (tmp_path / "water.log").read_bytes() == b"" and result["water.log"]["fetched"]
    assert result["absent"]["exists"] is False and result["denied"]["exists"] is None
    assert result["POTCAR"]["summary"] == ["TITEL = fixture", "VRHFIN = H"]
    assert result["POTCAR"]["dataset_end_count"] == 1 and not (tmp_path / "POTCAR").exists()
    assert (tmp_path / "geometry.out").read_bytes() == data
    assert result["third.log"]["reason"] == "oversized"
    assert (tmp_path / "third.log.tail").read_bytes() == b"tail"
    assert rt.decode_remote_snapshot_stdout(stream, tmp_path) == result


@pytest.mark.parametrize("broken", [
    framed("other", b"x").replace(END, ""), framed("other", b"x").replace("eA==", "****"),
    framed("other", b"x").replace("eA==", "eQ=="), framed("other", b"x").replace("eA==", ""),
    framed(), f"{META}|other|1|present|{HASH}", f"{META}|other|²|oversized|{HASH}",
    f"{META}|other|{'9' * 5000}|oversized|{HASH}", f"{BODY}|other|²",
    f"{META}|POTCAR|99|metadata_only|{HASH}\n__CHEM_POTCAR_META__|dataset_end_count|²",
    f"{META}|POTCAR|99|metadata_only|{HASH}\n" + summary(b"") + summary(),
    f"{META}|POTCAR|99|metadata_only|{HASH}\n" + summary() + summary(),
    "__CHEM_FILE_META__", "__CHEM_FILE__|", "__CHEM_ENDFILE", "__CHEM_ENDFILE__|extra",
    "__CHEM_FILE_UNAVAILABLE__|dup|missing\n__CHEM_FILE_UNAVAILABLE__|dup|permission_denied",
    f"{META}|other|0|present|{HASH}\n{BODY}|other|0\n{BODY}|other|0\n{END}",
    f"{META}|POTCAR|0|metadata_only|{HASH}\n" + summary(b"x" * 17000),
    f"{META}|POTCAR|0|metadata_only|{HASH}\n" + summary(b"\xff"),
    f"{META}|other|0|oversized|{HASH}\n{BODY}|other|0\n{END}\n{BODY}|other|0\n{END}",
], ids=lambda item: item.split("|")[0][:30])
def test_bad_following_frame_never_materializes_first_good_file(tmp_path, broken):
    with pytest.raises(rt.RemoteSnapshotDecodeError):
        rt.decode_remote_snapshot_stdout(framed() + broken, tmp_path)
    assert not list(tmp_path.iterdir())


def test_materialization_preserves_unrelated_files_and_rejects_aliases(tmp_path):
    dest = tmp_path / "snapshot"
    dest.mkdir()
    owned = dest / "water.log"
    owned.write_bytes(b"previous record")
    with pytest.raises(rt.RemoteSnapshotDecodeError, match="destination_conflict"):
        rt.decode_remote_snapshot_stdout(framed("first") + framed(), dest)
    assert owned.read_bytes() == b"previous record" and not (dest / "first").exists()
    if os.name != "nt":
        link = dest / "alias.out"
        link.symlink_to(owned)
        with pytest.raises(rt.RemoteSnapshotDecodeError, match="destination_conflict"):
            rt.decode_remote_snapshot_stdout(framed("alias.out", owned.read_bytes()), dest)
        assert link.is_symlink()


@pytest.mark.parametrize("name", ["a|b", "a\nb", "a\rb", "a\x1cb"])
def test_snapshot_basename_round_trips_as_one_protocol_field(name):
    assert not rt.is_safe_remote_snapshot_basename(name)
    with pytest.raises(ValueError):
        rt.build_remote_file_snapshot_script("fixture", [name], 1024)


def probe(lines, *, status="completed", code=0, utilities=("formchk",)):
    return rt.parse_gaussian_module_probe(
        dict(status=status, exit_code=code, stdout="\n".join(lines)), utilities=list(utilities)
    )


def test_gaussian_probe_does_not_merge_different_runs_or_invent_exit_status():
    module = PROBE + "|module_loaded|/tools"
    utility = PROBE + "|utility_available|formchk|/tools/formchk"
    missing = PROBE + "|utility_missing|formchk"
    assert probe(["module banner", module, utility, DONE])["probe_status"] == "probe_ok"
    assert probe([module, missing, DONE], status="failed", code=22)["probe_status"] == "executable_missing"
    assert probe([module, DONE, utility])["probe_status"] == "invalid_output"
    assert probe([utility, module, DONE])["probe_status"] == "invalid_output"
    assert probe([module, utility, missing, DONE], status="failed", code=22,
                 utilities=("formchk", "formchk"))["probe_status"] == "invalid_output"
    for bad in (0.5, False, None, "0.5"):
        assert probe([module, utility, DONE], code=bad)["probe_status"] == "invalid_output"
    assert probe([module, utility, DONE], code="0")["probe_status"] == "probe_ok"
    assert probe([module, utility])["probe_status"] == "invalid_output"
    assert probe([module, utility, DONE, DONE])["probe_status"] == "invalid_output"
    assert probe([], status="failed", code=255)["probe_status"] == "transport_failed"


def replay_fetch(monkeypatch, tmp_path, stdout, *, marker=None):
    path = "/fixture/owned"
    if marker is None:
        marker = f"{rt.REMOTE_PATH_PROBE_MARKER}|observed|{path.encode().hex()}|\n"
    monkeypatch.setattr(rt, "run_remote_snapshot_process", lambda **_: dict(
        status="completed", stdout=stdout, stderr=marker, exit_code=0, tool_id="local-fixture"))
    return rt.fetch_remote_file_snapshot(
        source_workdir=path, filenames=["water.log"], target="default", destination=tmp_path,
        max_file_bytes=1024, remote_root="/fixture")


@pytest.mark.parametrize("extra", [framed("other.log"), framed("water.log.tail", b"unrelated"),
                                   "__CHEM_FILE_UNAVAILABLE__|other.log|missing\n"])
def test_unrequested_frames_are_blocked_before_publication(tmp_path, monkeypatch, extra):
    result = replay_fetch(monkeypatch, tmp_path, framed() + extra)
    assert result["status"] == "BLOCK" and result["failure_class"] == "remote_snapshot_protocol"
    assert not list(tmp_path.iterdir())


def test_snapshot_tail_and_source_receipt_recovery(tmp_path, monkeypatch):
    data = b"a" * 200001
    digest = hashlib.sha256(data).hexdigest()
    content = f"{META}|water.log|{len(data)}|oversized|{digest}\n" + framed("water.log.tail", data[-200000:])
    for marker in ("", f"{rt.REMOTE_PATH_PROBE_MARKER}|observed|not-hex|\n",
                   f"{rt.REMOTE_PATH_PROBE_MARKER}|observed|6162|\n" * 2):
        broken = replay_fetch(monkeypatch, tmp_path, content, marker=marker)
        assert broken["status"] == "failed" and not list(tmp_path.iterdir())
    result = replay_fetch(monkeypatch, tmp_path, content)
    assert result["status"] == "completed"
    assert result["file_metadata"]["water.log"]["reason"] == "oversized"
    assert not result["file_metadata"]["water.log"]["fetched"]
    assert (tmp_path / "water.log.tail").read_bytes() == data[-200000:]
    assert not (tmp_path / "water.log").exists()
    assert result["transport_receipt"]["observations"][0]["resolved_path"] == "/fixture/owned"
