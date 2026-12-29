"""Independent review of monitor events must never dispatch a notification."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))

import project_monitor_control as control
from test_project_background import monitor_state

TOOL = "chem_compute_background_monitor"


@pytest.fixture
def recorded(tmp_path, monkeypatch):
    project, evidence = tmp_path / "project", tmp_path / "evidence"
    project.mkdir()
    args = skill_example("chem-real-compute-orchestration", TOOL, case="assess-events", reference="methods.md")
    args.update(project_root=str(project))
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(project), "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
           "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "", "CHEM_COMPUTE_TASK_AUTHORITY_SCHEMA": ""}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    directory = control._monitor_directory(args, args["monitor_id"])
    directory.mkdir(parents=True)
    state = dict(monitor_state(), project_root=str(project))
    (directory / "state.json").write_text(json.dumps(state))
    events = [
        dict(monitor_id=args["monitor_id"], event_type=kind, event_id=f"alert{i}", handled=True)
        for i, kind in [(1, "abnormal"), (2, "abnormal"), (5, "stalled"), (6, "remote_unreachable")]
    ]
    (directory / "events.jsonl").write_text("".join(json.dumps(x) + "\n" for x in events))
    monkeypatch.setattr(control, "_refresh_worker_state", lambda *_: pytest.fail("wakeup attempted"))
    return args, directory, env


def test_review_through_stdio_and_read_only_control(recorded):
    args, directory, env = recorded
    before = {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}
    args["review_samples"].extend([
        dict(args["review_samples"][0]),
        dict(event_id="alert6", event_type="remote_unreachable", confirmed=True, review_ref="infra"),
    ])
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        result = call_mcp_tool(process, TOOL, args, 2)
    assert result["status"] == "ok", result
    assert result["by_type"] == control.background_monitor_control(args, read_only=True)["by_type"]
    assert result["duplicates"] == 1 and result["unreviewed"] == 1
    assert result["reviewed"] == 5 and not result["can_promote_to_success"]
    abnormal = result["by_type"]["abnormal"]
    assert [abnormal[k] for k in ("tp", "fp", "fn", "tn")] == [1, 1, 1, 1]
    assert abnormal["accuracy"] == abnormal["false_negative_rate"] == abnormal["false_positive_rate"] == 0.5
    assert result["by_type"]["stalled"]["accuracy"] is None
    offline = result["by_type"]["remote_unreachable"]
    assert offline["scope"] == "monitor" and offline["false_positive_rate"] is None
    assert all((directory / name).read_bytes() == value for name, value in before.items())
    assert not (directory / "handled.jsonl").exists()


@pytest.mark.parametrize("change", [
    {"event_id": "absent"}, {"event_type": "remote_unreachable"}, {"confirmed": 1},
    {"review_ref": "  "}, {"review_ref": "alert1"}, {"no_alert_ref": "window3"},
    {"confirmed": False}, {"event_type": "terminal"},
])
def test_reject_wrong_event_identity_or_nonindependent_review(recorded, change):
    args, _, _ = recorded
    args["review_samples"].append({**args["review_samples"][0], **change})
    with pytest.raises(ValueError, match="monitor_review_"):
        control.background_monitor_control(args)


def test_same_reference_cannot_count_as_alert_and_negative(recorded):
    args, _, _ = recorded
    args["review_samples"][2]["no_alert_ref"] = "alert1"
    with pytest.raises(ValueError, match="conflicting_alert_reference"):
        control.background_monitor_control(args)


def test_project_drift_and_review_on_start_are_rejected(recorded):
    args, directory, _ = recorded
    state = dict(monitor_state(), project_root=os.fspath(directory))
    (directory / "state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="project"):
        control.background_monitor_control(args)
    with pytest.raises(ValueError, match="review"):
        control.background_monitor_control(dict(args, action="start"))
