import hashlib
import shlex
import subprocess
from pathlib import Path

import pytest
from _mcp_router_helpers import load_mcp_module


@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.parametrize("filename", ["vasprun.xml", "OUTCAR"])
def test_partial_xml_reget_only_on_identical_source(tmp_path, changed, filename):
    transfer = load_mcp_module("mcp_transfer")
    dest = tmp_path / filename
    contents = b"<xml>final</xml>"
    digest = hashlib.sha256(contents).hexdigest()
    calls = []

    def transport(**kwargs):
        calls.append(kwargs["tool_id"])
        path = Path(kwargs["expected_outputs"][0])
        if len(calls) == 1:
            path.write_bytes(contents[:6])
            raise subprocess.TimeoutExpired(kwargs["command"], 15)
        if changed:
            assert not path.exists()
            path.write_bytes(contents)
        else:
            assert shlex.split(kwargs["stdin_text"]) == ["reget", "/fixture/"+filename, str(path)]
            with path.open("ab") as stream:
                stream.write(contents[6:])
        return {"status": "completed"}

    def download():
        return transfer._resume_output(target="fixture", remote_path="/fixture/"+filename,
                                    destination=dest, digest=digest, timeout=15,
                                    process_executor=transport, max_bytes=100)

    partial = download()
    assert partial["bytes_present"] == 6
    assert not dest.exists()
    if changed:
        contents = b"<xml>other</xml>"
        digest = hashlib.sha256(contents).hexdigest()
    final = download()
    assert final["other_source_partial"] is changed
    assert final["resume_offset"] == (0 if changed else 6)
    assert dest.read_bytes() == contents
    assert download()["bytes_received"] == 0
    assert calls == ["scp", "scp" if changed else "sftp"]
    assert load_mcp_module("mcp_results").mcp_business_result_status(partial) == "partial"
