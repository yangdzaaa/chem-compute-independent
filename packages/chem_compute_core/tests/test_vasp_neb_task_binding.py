"""A task lookup failure must not instruct a researcher to rerun a vibration."""

import hashlib

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import write_minimal_vasp_input_set

from chem_compute_ops import project_task_store

checks = load_mcp_module("servers.vasp_family_checks")


@pytest.fixture
def path_case(tmp_path, monkeypatch):
    root = tmp_path / "03_计算" / "band_01"
    root.mkdir(parents=True)
    write_minimal_vasp_input_set(root)
    (root / "INCAR").write_text("IMAGES=1\nIBRION=3\n")
    for label in ("00", "01", "02"):
        (root / label).mkdir()
        (root / label / "POSCAR").write_bytes((root / "POSCAR").read_bytes())
    names = dict(path="band", initial="start", final="end", transition_frequency="freq")
    config = dict(project_tasks=names, min_overlap=0.9, force_limit_ev_ang=0.02)
    monkeypatch.setattr(project_task_store, "selected_latest_tasks", lambda args: [None] * len(args["task_ids"]))
    return root, config


def test_missing_project_tasks_contain_targeted_recovery(path_case):
    root, config = path_case
    result = checks.vasp_family_result(
        root, "neb", "acceptance", options={"saddle_review": config, "expected_frequency_modes": 3},
    )
    saddle = result["details"]["saddle"]
    assert saddle["blockers"] == ["unbound_saddle_task:path"]
    assert saddle["status"] == "blocked" and not saddle["can_promote_to_success"]
    assert saddle["missing_task_roles"] == list(config["project_tasks"])
    assert saddle["next_call"]["tool"] == "chem_compute_project_tasks"
    lookup = saddle["next_call"]["arguments"]
    assert lookup["task_ids"] == list(config["project_tasks"].values())
    assert lookup["project_root"] == str(root.parent.parent)
    assert "rerun" not in saddle["recovery"].lower()


@pytest.mark.parametrize("args,blocker", [
    ({"temperature_k": 298.15, "expected_frequency_modes": 3},
     "both_endpoint_frequencies_and_temperature_required"),
    ({}, "expected_frequency_modes_required"),
])
def test_do_not_drop_requested_thermal_correction(path_case, args, blocker):
    root, config = path_case
    report = checks.vasp_family_result(root, "neb", "acceptance", options={"saddle_review": config, **args})
    assert report["details"]["saddle"]["blockers"] == [blocker]
    assert report["scientific_qualification_status"] == "not_evaluated"


@pytest.mark.parametrize("invalid,reason", [
    ("shared_id", "unbound_saddle_task:initial"),
    ("missing_id", "unbound_saddle_task:path"),
    ("scheduler", "unbound_saddle_task:path"),
    ("target", "unbound_saddle_task:path"),
    ("duplicate_output", "saddle_collection_duplicate_artifact:path"),
])
def test_each_role_needs_a_distinct_terminal_collection(path_case, monkeypatch, invalid, reason):
    root, config = path_case
    records = []
    for role, task in config["project_tasks"].items():
        bundle = root if role == "path" else root.parent / (task + "_01")
        bundle.mkdir(exist_ok=True)
        hashes = {str(p.relative_to(bundle)): {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                  for p in bundle.rglob("*") if p.is_file()}
        context = dict(engine="vasp", target="fixture", local_bundle_dir=str(bundle), remote_workdir="/" + task)
        records.append({
            "calculation_id": task, "context": context, "scheduler_terminal_confirmed": True,
            "retained_vasp_collection": {
                "task_id": task, "calculation_id": task, "target": "fixture", "remote_workdir": "/" + task,
                "directory_relative": str(bundle.relative_to(root.parent.parent)),
            },
            "input_identity": hashes, "preparation_plan": {"local_hashes": {"POTCAR": hashes.get("POTCAR", {}).get("sha256")}},
        })
    path = records[0]
    collection = path["retained_vasp_collection"]
    if invalid == "shared_id":
        path["calculation_id"] = collection["calculation_id"] = records[1]["calculation_id"]
    elif invalid == "missing_id":
        path["calculation_id"] = collection["calculation_id"] = None
    elif invalid == "scheduler":
        path["scheduler_terminal_confirmed"] = "false"
    elif invalid == "target":
        path["context"].pop("target")
        collection.pop("target")
    else:
        collection["artifacts"] = [{"name": "01/OUTCAR"}] * 2
    monkeypatch.setattr(project_task_store, "selected_latest_tasks", lambda _: records)
    with pytest.raises(ValueError, match=reason):
        checks._project_saddle_runs(root, config, "neb", "acceptance", {})
