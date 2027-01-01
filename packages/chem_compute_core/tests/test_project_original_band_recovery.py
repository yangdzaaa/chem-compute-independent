"""An original-input retry must retain every recorded image of the selected band."""

from pathlib import Path

import pytest
from _mcp_router_helpers import load_chem_mcp_server
from chem_compute_ops.project_task_store import save_task_event

pytest_plugins = ["test_vasp_submission_neb_inputs"]


def _call(target, action="tasks", **kwargs):
    server = load_chem_mcp_server()
    response = server.invoke_mcp_tool(
        "compute", "chem_compute_project_" + action, server.build_tools("compute"),
        {**target, **kwargs}, execution_mode="assist",
    )
    assert response["call_status"] == "ok", response.get("error")
    return response["payload"]


def test_selected_band_recovers_sealed_images_and_original_event(recorded_band):
    target, ctx, _, identity, folder, _ = recorded_band
    root = {"project_root": target["project_root"]}
    parent = {**target, **ctx}
    failed = save_task_event(parent, action="status", result={
        "status": "failed", "job_id": "123", "scheduler_terminal_confirmed": True,
        "logs": {"text": "selected failure"},
    })
    for task, job, state in (("other", "124", "failed"), ("success", "125", "completed")):
        save_task_event({**parent, "task_id": task, "remote_workdir": ctx["remote_workdir"] + task},
                        action="status", result={"status": state, "job_id": job, "scheduler_terminal_confirmed": True})
    query = dict(view="results", limit=1, review_filter={"findings": ["scheduler_failed"]},
                 fields=["review.findings", "task_record_ref"])
    selected = []
    while True:
        page = _call(root, **query)
        selected += page["tasks"]
        if not page["has_more"]:
            break
        query["cursor"] = page["next_cursor"]
    assert [row["task_id"] for row in selected] == ["other", target["task_id"]]
    assert selected[-1]["task_record_ref"] == failed
    fields = ["last_observation.logs.text"]
    log = _call(root, record_ref=failed, view="full", fields=fields)["task"]
    assert log["last_observation"]["logs"]["text"] == "selected failure"
    retry = {"new_task_id": "band-rerun", "recovery_mode": "original"}
    preview = _call(target, "recover", **retry)
    assert set(preview["input_files"]) == set(identity)
    child = Path(preview["new_workdir"])
    assert not child.exists()
    saved = _call(target, "recover", **retry, execute=True)
    assert saved["status"] == "inputs_recovered" and not saved["submission_performed"]
    for name in identity:
        assert (child / name).read_bytes() == (folder / name).read_bytes()
    again = _call(target, "recover", **retry, execute=True)
    assert again["recovery_reused"] and again["task_record_ref"] == saved["task_record_ref"]
    save_task_event(parent, action="status", result={
        "status": "completed", "job_id": "123", "scheduler_terminal_confirmed": True,
        "logs": {"text": "corrected observation"},
    })
    record = _call(root, task_id=retry["new_task_id"], view="full")["task"]
    assert not record["job_ids"] and record["input_identity"].keys() == identity.keys()
    assert record["context"]["neb_path"] == ctx["neb_path"]
    ref = record["lineage"]["parent_task_record_ref"]
    assert ref == failed
    archived = _call(root, record_ref=ref, view="full", fields=fields)["task"]
    assert archived["status"] == "failed" and archived["job_ids"] == ["123"]
    # Volatile tails are not retained by the event store. Never borrow the
    # corrected observation from the latest version to fill that gap.
    assert archived["missing_fields"] == fields
    assert _call(target, view="full", fields=fields)["task"]["status"] == "completed"
    assert _call(root, view="results", task_id="success")["task"]["stage"] == "completed"
    original = child / "01"
    original.rename(child / "moved")
    original.symlink_to(child / "moved", target_is_directory=True)
    assert _call(target, "recover", **retry, execute=True)["status"] == "blocked"
    original.unlink()
    (child / "moved").rename(original)
    (child / "01/POSCAR").write_text("altered")
    assert _call(target, "recover", **retry, execute=True)["blockers"] == ["recovery_destination_content_mismatch"]


@pytest.mark.parametrize("damage", ["missing", "changed", "linked"])
def test_bad_band_image_never_publishes_a_partial_retry(recorded_band, damage):
    target, _, _, _, folder, _ = recorded_band
    request = dict(new_task_id="band-new")
    destination = Path(_call(target, "recover", **request)["new_workdir"])
    image = folder / "01/POSCAR"
    if damage == "missing":
        image.unlink()
    elif damage == "changed":
        image.write_text("changed")
    else:
        original = folder / "01"
        original.rename(folder / "moved")
        original.symlink_to(folder / "moved", target_is_directory=True)
    for execute in (False, True):
        result = _call(target, "recover", **request, execute=execute)
        assert result["status"] == "blocked" and result["blockers"]
        assert not destination.exists()
    assert _call(target, task_id="band-new")["status"] == "blocked"


def test_archived_band_image_recovers_when_original_is_absent(recorded_band):
    target, ctx, _, identity, folder, _ = recorded_band
    path = folder / "01/POSCAR"
    original = path.read_bytes()
    identity["01/POSCAR"]["snapshot_path"] = str(path)
    save_task_event({**target, **ctx}, action="status", result={
        "status": "failed", "job_id": "123", "scheduler_terminal_confirmed": True, "input_identity": identity,
    })
    path.unlink()
    retry = _call(target, "recover", new_task_id="archived-retry", execute=True)
    assert retry["status"] == "inputs_recovered" and not retry["submission_performed"]
    assert (Path(retry["workdir"]) / "01/POSCAR").read_bytes() == original
    assert not path.exists()


def test_old_band_cannot_substitute_an_unrecorded_image_from_disk(recorded_band):
    target, ctx, _, identity, folder, _ = recorded_band
    # Even if an equally named file exists, the old receipt lacks its digest.
    identity.pop("02/POSCAR")
    save_task_event({**target, **ctx}, action="status", result={
        "status": "failed", "job_id": "123", "scheduler_terminal_confirmed": True, "input_identity": identity,
    })
    assert (folder / "02/POSCAR").is_file()
    for execute in (False, True):
        result = _call(target, "recover", new_task_id="old-band", execute=execute)
        assert result["status"] == "blocked" and "recovery_input_identity_missing:02/POSCAR" in result["blockers"]
    assert _call(target, task_id="old-band")["status"] == "blocked"
