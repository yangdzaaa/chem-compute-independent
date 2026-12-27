"""OpenPBS identity checks. Only private loopback clients are on PATH."""

import json
import os
import subprocess
import sys

import pytest
from _mcp_router_helpers import load_mcp_module

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX loopback")
JOB = "123.test"
CREATED = "Tue Nov 10 07:08:09 2026"


@pytest.mark.parametrize("fault", [
    "ok", "missing", "wrong_job", "owner", "directory", "no_workdir", "alias",
    "recycled", "ambiguous", "duplicate", "finished", "qstat_error", "malformed",
])
def test_pbs_cancel_checks_live_identity_before_request(tmp_path, monkeypatch, fault):
    import pwd

    api = load_mcp_module("mcp_scheduler")
    root = tmp_path.resolve()
    work = root / "work with spaces"
    work.mkdir()
    if fault == "alias":
        (root / "alias").symlink_to(work)
        work = root / "alias"
    owner = pwd.getpwuid(os.getuid()).pw_name
    row = {
        "Job_Owner": ("other" if fault == "owner" else owner) + "@submit",
        "job_state": "F" if fault == "finished" else "Q",
        "ctime": "Tue Nov 10 07:08:10 2026" if fault == "recycled" else CREATED,
        "Variable_List": {"PBS_O_WORKDIR": str(root if fault == "directory" else work),
                          "IGNORED": "fixture-must-not-appear-in-result"},
    }
    if fault == "no_workdir":
        del row["Variable_List"]["PBS_O_WORKDIR"]
    if fault == "missing":
        del row["Job_Owner"]
    jobs = {"234.test" if fault == "wrong_job" else JOB: row}
    if fault == "ambiguous":
        jobs["234.test"] = row
    raw = json.dumps({"Jobs": jobs})
    if fault == "duplicate":
        raw = raw.replace('"ctime":', '"ctime":"another","ctime":')
    (root / "python3").symlink_to(sys.executable)
    for name, script in [
        ("qstat", 'test "$*" = "-f -F json 123.test" || exit 9\nprintf "%s" "$DATA"\nexit "$CODE"'),
        ("qdel", 'printf "%s" "$*" > "$MARKER"'),
    ]:
        path = root / name
        path.write_text("#!/bin/sh\n" + script + "\n")
        path.chmod(0o700)
    marker = root / "requested"
    candidates = []

    def admit(*args, **kwargs):
        candidates.append(kwargs["command_candidate"])
        return None, {"status": "authorized"}

    monkeypatch.setattr(api, "admit_remote_mutation", admit)

    def run(**request):
        proc = subprocess.run(["/bin/sh", "-c", request["remote_command"]], timeout=10,
                              capture_output=True, text=True,
                              env=dict(PATH=str(root), MARKER=str(marker), DATA="{" if fault == "malformed" else raw,
                                       CODE=str(int(fault == "qstat_error"))))
        return dict(exit_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr,
                    status="completed" if proc.returncode == 0 else "failed")

    result = api.remote_scheduler(dict(scheduler_command="qdel", args=[JOB], target="fixture.invalid",
                                       workdir=str(work), remote_root=str(root), pbs_ctime=CREATED),
                                  process_executor=None, remote_executor=run)
    assert marker.exists() == (fault == "ok")
    assert "fixture-must-not-appear" not in str(result)
    assert len(candidates) == 1 and CREATED in candidates[0]
    if fault == "ok":
        assert result["status"] == "completed" and marker.read_text() == JOB
    else:
        assert result["status"] == "BLOCK" and result["remote_scheduler_mutation_executed"] is False


@pytest.mark.parametrize("changes", [
    {"args": ["123"]}, {"args": ["-W", JOB]}, {"args": [JOB, "234.test"]},
    {"pbs_ctime": None}, {"pbs_ctime": "unknown"}, {"workdir": ""},
])
def test_unbound_pbs_cancel_cannot_reach_transport(tmp_path, monkeypatch, changes):
    api = load_mcp_module("mcp_scheduler")
    monkeypatch.setattr(api, "admit_remote_mutation", lambda *a, **kw: (None, {"status": "authorized"}))
    args = dict(scheduler_command="qdel", args=[JOB], target="fixture.invalid",
                workdir=str(tmp_path), remote_root=str(tmp_path), pbs_ctime=CREATED)
    result = api.remote_scheduler({**args, **changes}, process_executor=None,
                                  remote_executor=lambda **kw: pytest.fail("sent unbound qdel"))
    assert result["status"] == "BLOCK" and result["remote_scheduler_mutation_executed"] is False
