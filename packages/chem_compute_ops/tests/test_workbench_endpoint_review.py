"""The workbench must not promote a changed endpoint or stale assessment."""
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import sha256
from types import SimpleNamespace

import pytest
from chem_compute_ops.workbench_service import WorkbenchService, _task_overview_row

from chem_compute_ops import project_task_store as tasks


def _record(root, classification="intact", *, stage="relax"):
    ok = classification == "intact"
    missing = classification == "not_evaluated"
    label = "declared_checks_passed" if ok else "not_evaluated" if missing else "changed"
    record = {
        "context": {"engine": "vasp"}, "action": "assess", "status": "accepted" if ok else "blocked",
        "project_root": str(root), "task_id": classification,
        "scientific_qualification_passed": ok, "qualification_ceiling": "engineering_validation" if ok else "not_qualified",
        "publication_ready": False, "output_origin": "collected", "event_id": "1" * 32,
        "recorded_at_ns": 1, "calculation_id": "calculation." + "d" * 64,
        "input_identity": {"POSCAR": {"sha256": "c" * 64, "bytes": 12}},
        "output_identity": {"OUTCAR": {"sha256": "a" * 64, "bytes": 45},
                            "CONTCAR": {"sha256": "b" * 64, "bytes": 15}},
    }
    record["assessment"] = tasks._assessment_summary(record)
    name, digest = ("CONTCAR", "b" * 64) if stage == "relax" else ("POSCAR", "c" * 64)
    record["operation_results"] = {"assess": {
        "stage": stage, "status": record["status"], "result_readable": True,
        "summary": {"completed": True, "source_sha256": "a" * 64},
        "electronic": {"energy_sigma0_ev": 0.0}, "numerical_convergence": {"electronic": True, "ionic": True},
        "scientific_qualification_passed": ok, "original_species_metric_eligible": ok,
        "project_original_species_metric_eligible": ok, "original_species_status": label,
        "original_species_energy_ev": 0.0 if ok else None, "retain_original_label": ok,
        "endpoint_identity": {"source_poscar_sha256": digest, "reference_sha256": "c" * 64,
                              "classification": classification, "original_species_status": label,
                              "changes": [] if ok or missing else [classification], "retain_original_label": ok,
                              "evidence_gaps": ["surface_contact_mapping_missing"] if missing else []},
        "endpoint_structure": {"name": name, "sha256": digest, "matches_output_frame": True,
                               "reusable_as_new_structure": True},
    }}
    return record


def _hub(record):
    return _task_overview_row({"record": record}, datetime.now(UTC).isoformat(), 120)["endpoint_review"]


def test_project_default_engine_does_not_filter_mixed_task_pages(tmp_path):
    def call(action, args):
        values = {"engine": "orca", **args}
        records = [{"engine": engine} for engine in ("vasp", "orca", None)]
        if values["engine"]:
            records = [r for r in records if r["engine"] == values["engine"]]
        return {"tasks": records}

    project = SimpleNamespace(id="demo", root=tmp_path, defaults={"engine": "vasp"},
                              assert_identity=lambda: None, application=SimpleNamespace(call=call))
    service = object.__new__(WorkbenchService)
    service.operations = {"demo": SimpleNamespace(store=None)}
    result = service.call(project, "tasks", {"view": "full", "limit": 100})
    assert [r["engine"] for r in result["tasks"]] == ["vasp", "orca", None]
    assert service.call(project, "tasks", {"engine": "orca"})["tasks"] == [{"engine": "orca"}]
    assert service.call(project, "prepare", {})["tasks"] == [{"engine": "vasp"}]


@pytest.mark.parametrize("stage", ["static", "relax"])
def test_workbench_requires_consistent_species_qualification(tmp_path, stage):
    record = _record(tmp_path, stage=stage)
    assert _hub(record)["original_species_energy_ev"] == 0.0
    retained = deepcopy(record)
    retained.update(action="status", event_id="2" * 32)
    assert _hub(retained)["original_species_energy_ev"] == 0.0
    retained["assessment"]["status"] = "blocked"
    assert "original_species_energy_ev" not in _hub(retained)
    for field, value in (("numerical_convergence", {"electronic": False}),
                         ("original_species_energy_ev", False), ("original_species_energy_ev", -1),
                         ("result_readable", False), ("project_original_species_metric_eligible", False),
                         ("simulation_only", True)):
        copy = deepcopy(record)
        copy["operation_results"]["assess"][field] = value
        assert not _hub(copy)["original_species_metric_eligible"]
        assert "original_species_energy_ev" not in _hub(copy)
    record["operation_results"]["assess"]["endpoint_identity"]["changes"] = ["hydrogen_transfer"]
    assert not _hub(record)["original_species_metric_eligible"]


def test_workbench_batch_projection_is_event_bound_and_matches_hub_and_detail(tmp_path):
    records = [_record(tmp_path, code) for code in (
        "intact", "hydrogen_transfer", "coordination_migration", "desorbed", "dissociation", "not_evaluated",
    )]
    compact = [{k: v for k, v in r.items() if k != "operation_results"} for r in records]
    prefix = sha256(str(tmp_path).encode()).hexdigest() + ":"
    reads = []

    def page(scope, **kwargs):
        reads.append(kwargs["entity_ids"])
        return [SimpleNamespace(key=SimpleNamespace(entity_id=prefix + r["task_id"]),
                                payload={"record": r}) for r in records], None

    project = SimpleNamespace(id="demo", root=tmp_path)
    service = SimpleNamespace(
        operations={"demo": SimpleNamespace(store=SimpleNamespace(read_scope_recent_page=page))},
        _application_call=lambda *args: {"tasks": compact, "task": records[0]},
    )

    def listing():
        return WorkbenchService.call(service, project, "tasks", {"view": "full"})

    response = listing()
    assert len(reads) == 1
    assert response["task"]["endpoint_review"] == _hub(records[0])
    for record, row in zip(records, response["tasks"], strict=True):
        assert "operation_results" not in row
        review = row["endpoint_review"]
        assert review == _hub(record)
        assert review["electronic"] and review["ionic"] and review["reusable_as_new_structure"]
        assert review["energy_sigma0_ev"] == 0
        assert review["classification"] == row["task_id"]
        assert review["original_species_metric_eligible"] is (row["task_id"] == "intact")
    for field in ("project_root", "event_id", "analysis_id", "calculation_id"):
        original = records[0].get(field)
        records[0][field] = "different"
        review = listing()["tasks"][0]["endpoint_review"]
        assert not review["original_species_metric_eligible"]
        assert "energy_sigma0_ev" not in review
        records[0][field] = original
    records[0]["output_identity"]["OUTCAR"]["sha256"] = "a" * 63 + "0"
    assert "energy_sigma0_ev" not in _hub(records[0])
    assert "original_species_energy_ev" not in _hub(records[0])
    records[0]["operation_results"]["assess"]["endpoint_identity"] = []
    assert not listing()["tasks"][0]["endpoint_review"]["original_species_metric_eligible"]
    service.operations["demo"].store.read_scope_recent_page = None
    assert all(not row["endpoint_review"]["original_species_metric_eligible"] for row in listing()["tasks"])


def test_local_directory_snapshot_keeps_readings_without_promoting_to_project_energy(tmp_path):
    record = _record(tmp_path)
    record.update(context={"scientific_spec": {}}, output_identity={}, output_origin=None,
                  scientific_qualification_passed=False, assessment=None)
    op = record["operation_results"]["assess"]
    op["summary"]["source_unchanged"] = True
    folder = tmp_path / "relaxed"
    op.update(input_dir=str(folder), source_dir=str(folder), input_sha256={
        str(folder / "POSCAR"): "c" * 64, str(folder / "CONTCAR"): "b" * 64,
    })
    row = _hub(record)
    assert row["classification"] == "intact" and row["energy_sigma0_ev"] == 0.0
    assert row["reusable_as_new_structure"] and row["source_scope"] == "local_snapshot"
    assert not row["original_species_metric_eligible"] and "original_species_energy_ev" not in row
    op["input_sha256"][str(folder / "CONTCAR")] = "a" * 64
    assert "reusable_as_new_structure" not in _hub(record)
    op["summary"]["source_unchanged"] = False
    assert "energy_sigma0_ev" not in _hub(record)
    op["summary"]["source_unchanged"] = True
    op["source_dir"] = str(tmp_path.parent / "another-project")
    assert "energy_sigma0_ev" not in _hub(record)


def test_review_uses_assessment_threshold_and_never_promotes_raw_to_active_force(tmp_path):
    record = _record(tmp_path, "desorbed")
    op = record["operation_results"]["assess"]
    op["force_threshold_ev_per_ang"] = .01
    summary = op["summary"]
    summary.update(force_scope="final_complete_block", latest_force_block_complete=True,
                   max_force_ev_per_ang=3, max_force_atom_1based=1, active_force_available=True,
                   active_max_force_ev_per_ang=.04, active_max_force_atom_1based=3,
                   force_threshold_ev_per_ang=.05, force_to_threshold_ratio=.8)
    reviewed = _hub(record)["assessment_force"]
    assert reviewed["force_to_threshold_ratio"] == 4
    assert reviewed["max_force_atom_1based"] == 1 and reviewed["active_max_force_atom_1based"] == 3
    summary["force_mask_warning"] = "unverified"
    reviewed = _hub(record)["assessment_force"]
    assert reviewed["max_force_ev_per_ang"] == 3
    assert "active_max_force_ev_per_ang" not in reviewed and "force_to_threshold_ratio" not in reviewed
    summary["force_scope"] = "finite_difference_series"
    assert "assessment_force" not in _hub(record)


def test_explicit_local_assessment_without_calculation_id_needs_an_intact_snapshot(tmp_path):
    record = _record(tmp_path)
    record.update(context={"scientific_spec": {"force_threshold_ev_per_ang": .01}},
                  project_root_sha256=sha256(str(tmp_path).encode()).hexdigest(),
                  job_ids=[], calculation_id=None, input_identity={}, output_identity={}, output_origin=None,
                  assessment=None, scientific_qualification_passed=False)
    folder = tmp_path / "archive"
    op = record["operation_results"]["assess"]
    op.update(input_dir=str(folder), source_dir=str(folder), force_threshold_ev_per_ang=.01,
              input_sha256={str(folder / "POSCAR"): "c" * 64, str(folder / "INCAR"): "e" * 64,
                            str(folder / "CONTCAR"): "b" * 64})
    op["summary"].update(force_scope="final_complete_block", latest_force_block_complete=True,
                         source_unchanged=True, source_bytes=400, max_force_ev_per_ang=.1,
                         active_force_available=True, active_max_force_ev_per_ang=.005,
                         active_max_force_atom_1based=2)
    snapshot = _hub(record)
    assert snapshot["assessment_force"]["force_to_threshold_ratio"] == .5
    assert snapshot["source_scope"] == "local_snapshot" and snapshot["energy_sigma0_ev"] == 0
    assert not snapshot["original_species_metric_eligible"] and "original_species_energy_ev" not in snapshot
    for mismatch in ({"project_root_sha256": "0" * 64}, {"job_ids": ["41"]}, {"event_id": ""},
                     {"input_identity": {"POSCAR": {"sha256": "c" * 64}}}, {"analysis_id": "other"}):
        assert "assessment_force" not in _hub({**record, **mismatch})
    for key in ("POSCAR", "CONTCAR", "INCAR"):
        hashes = op["input_sha256"]
        digest = hashes.pop(str(folder / key))
        assert "assessment_force" not in _hub(record)
        hashes[str(folder / key)] = digest
    op["endpoint_identity"]["reference_sha256"] = "f" * 64
    assert "assessment_force" not in _hub(record)
