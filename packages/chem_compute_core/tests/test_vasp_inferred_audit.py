"""Audit the selected run without silently replacing an optimization by a static task."""

import hashlib
import json
from pathlib import Path

import pytest
from _mcp_test_helpers import (
    call_mcp_tool,
    import_vasp_server,
    initialize_mcp,
    skill_example,
    start_mcp_server,
    write_minimal_vasp_input_set,
)


@pytest.mark.parametrize(("isif", "family"), [(2, "relax"), (3, "cell_relax")])
def test_incar_family_and_explicit_override_across_audits(tmp_path, isif, family):
    vasp = import_vasp_server()
    write_minimal_vasp_input_set(tmp_path)
    settings = {"NSW": 30, "IBRION": 2, "ISIF": isif, "EDIFFG": -0.03}
    (tmp_path / "INCAR").write_text(
        f"NSW = 0\nnsw = 30; IBRION=2; ISIF={isif} ! NSW=0\nEDIFFG=-0.03\n"
    )
    request = {"workdir": str(tmp_path), "stage": "preflight", "backend": "local"}
    for audit in (vasp.vasp_compute_task_audit, vasp.vasp_task_readiness_audit):
        inferred = audit(request)
        assert inferred["task_family"] == family
        assert inferred["task_family_source"] == "INCAR"
        static = audit(dict(request, task_family="static"))
        assert static["task_family"] == "static"
        assert static["task_family_source"] == "request"
        assert "incar.static_nsw_not_zero" in str(static)
        assert "incar.static_nsw_not_zero" not in str(inferred)
    coverage = vasp.vasp_parameter_reason_coverage({"incar": settings})
    assert coverage["task_family"] == family and coverage["task_family_source"] == "INCAR"


def test_audit_streams_digests_and_reads_only_the_requested_output_suffix(tmp_path, monkeypatch):
    import_vasp_server()
    from servers.vasp_audit_utils import file_record, parse_outcar, read_bounded

    output = tmp_path / "OUTCAR"
    data = b"header\n" + b"X" * 2_100_000 + b"\n free energy TOTEN = -5.51312 eV\n"
    output.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()
    read_bytes = Path.read_bytes

    def no_bulk_read(self):
        assert self != output, "OUTCAR should not be materialized to hash it or read its tail"
        return read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", no_bulk_read)
    assert file_record(output)["sha256"] == expected
    assert read_bounded(output, 36) == data[-36:].decode()
    assert read_bounded(output, 0) == ""
    assert parse_outcar(output)["toten"] == pytest.approx(-5.51312)
    output.write_bytes("Si 氧".encode())
    assert read_bounded(output, 32) == "Si 氧"
    assert read_bounded(output, 2) == "Si 氧".encode()[-2:].decode(errors="replace")


def test_job_identity_matters_after_submission_not_before(tmp_path):
    vasp = import_vasp_server()
    write_minimal_vasp_input_set(tmp_path)
    data = {"workdir": str(tmp_path), "backend": "local", "task_family": "static"}
    for audit in (vasp.vasp_task_readiness_audit, vasp.vasp_compute_task_audit):
        before = audit(dict(data, stage="preflight"))
        after = audit(dict(data, stage="acceptance"))
        assert "provenance.missing_job_id" not in str(before["findings"])
        assert "provenance.missing_job_id" in str(after["findings"])
        assert "directory.missing_output.OUTCAR" in str(after["findings"])
        assert "directory.potcar_git_guard" in str(before)
    explicit = vasp.vasp_compute_task_audit(dict(data, mode="preflight"))
    assert explicit["stage"] == "preflight"
    assert "provenance.missing_job_id" not in str(explicit["findings"])


def test_preflight_separates_file_handling_and_future_outputs_from_input_quality(tmp_path):
    vasp = import_vasp_server()
    workdir = tmp_path / "h_static_01"
    write_minimal_vasp_input_set(workdir)
    (workdir / "INCAR").write_text("ENCUT=400\nNSW=0\nIBRION=-1\nEDIFF=1E-6\nISMEAR=0\nSIGMA=0.05\n")
    (workdir / "POTCAR").write_text("VRHFIN =H: s1\nENMAX = 280.00\nEnd of Dataset\n")
    (workdir / "runbook.md").write_text("method_profile: static\n")
    (workdir / "submit.slurm").write_text(
        "#SBATCH --ntasks=1\n#SBATCH --time=00:02:00\nmodule load VASP\nvasp_std\n"
    )
    (workdir / "metadata.json").write_text(json.dumps({
        "stage": "preflight", "stage_id": "static", "logical_task_id": workdir.name,
        "logical_item": "h", "input_source": "synthetic", "parent_stage": "relax",
        "task_family": "static", "dependencies": [
            {"task_id": "h_relax", "task_family": "relax", "status": "accepted"}
        ],
    }))
    args = {"workdir": str(workdir), "backend": "local", "stage": "preflight"}
    for audit in (vasp.vasp_task_readiness_audit, vasp.vasp_compute_task_audit):
        report = audit(args)
        assert report["status"] == "PASS", report["findings"]
        assert report["handling_notices"][0]["check_id"] == "directory.potcar_git_guard"
        assert report["can_promote_to_success"] is False
        if "vasp" in report:
            assert report["vasp"]["family_check"]["scientific_qualification_status"] == "not_evaluated"
            assert not report["vasp"]["warnings"]
    batch = vasp.vasp_compute_task_audit(dict(
        args, workdir=str(tmp_path), task_directories=[workdir.name]
    ))
    assert batch["tasks"][0]["handling_notices"][0]["check_id"] == "directory.potcar_git_guard"
    (workdir / "POTCAR").write_text("VRHFIN =He: s2\nENMAX = 280.00\nEnd of Dataset\n")
    for audit in (vasp.vasp_task_readiness_audit, vasp.vasp_compute_task_audit):
        assert audit(args)["status"] in {"BLOCK", "FAIL"}


def test_remote_preflight_mode_does_not_require_the_future_outcar(tmp_path, monkeypatch):
    vasp = import_vasp_server()
    from servers import vasp_remote_audit

    write_minimal_vasp_input_set(tmp_path)
    source = "/work/example/static"
    row = {"name": "OUTCAR", "read_status": "timeout"}

    def snapshot(**kwargs):
        return {
            "source_workdir": source, "local_workdir": str(tmp_path), "status": "completed",
            "execution": {}, "files": [row],
        }

    monkeypatch.setattr(vasp_remote_audit, "snapshot_remote_vasp_workdir", snapshot)
    args = {"workdir": source, "mode": "preflight", "backend": "remote", "target": "fixture-site"}
    result = vasp.vasp_compute_task_audit(args)
    assert result["stage"] == "preflight"
    assert "provenance.missing_job_id" not in str(result["findings"])
    assert vasp.vasp_compute_task_audit(dict(args, stage="acceptance"))["blockers"] == [
        "remote_snapshot_incomplete"
    ]
    row["name"] = "INCAR"
    assert vasp.vasp_compute_task_audit(args)["blockers"] == ["remote_snapshot_incomplete"]


def test_audit_reuses_metadata_from_task_directory(tmp_path):
    vasp = import_vasp_server()
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("IBRION=1; NSW=40; ISIF=2")
    (tmp_path / "purpose.json").write_text(json.dumps({"task_family": "adsorption"}))
    args = dict(workdir=str(tmp_path), stage="preflight", metadata_path="purpose.json")
    for audit in (vasp.vasp_compute_task_audit, vasp.vasp_task_readiness_audit):
        result = audit(args)
        assert result["task_family"] == "adsorption"
        assert result["task_family_source"] == "metadata"
        assert audit(dict(args, task_family="static"))["task_family"] == "static"


@pytest.mark.parametrize(("supplied", "policy", "expected"), [
    ({}, {}, None), ({}, {"fixed_layer_indices": [0]}, [0]),
    ({"fixed_layer_indices": []}, {"fixed_layer_indices": [0]}, []),
    ({"fixed_layer_indices": [1]}, {}, [1]),
])
def test_adsorption_gate_preserves_explicit_mask_and_omission(tmp_path, monkeypatch, supplied, policy, expected):
    from _mcp_router_helpers import load_mcp_module

    write_minimal_vasp_input_set(tmp_path)
    audit = load_mcp_module("servers.vasp_compute_audit")
    captured = {}

    def preflight(arguments):
        captured.update(arguments)
        return {"status": "ok"}

    monkeypatch.setattr(load_mcp_module("servers.structure"), "structure_adsorption_preflight", preflight)
    audit.build_structure_preflight_section(tmp_path, {
        "task_family": "adsorption", "structure_preflight": True, "adsorbate_indices": [2],
        "adsorption_scientific_policy": policy, **supplied,
    })
    assert captured["fixed_layer_indices"] == expected


def test_skill_preflight_uses_current_incar(tmp_path):
    write_minimal_vasp_input_set(tmp_path)
    request = skill_example("chem-vasp-real-compute-runbook", "vasp_compute_task_audit", case="infer_ionic")
    request["arguments"]["workdir"] = str(tmp_path)
    with start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}) as process:
        initialize_mcp(process)
        for i, (content, expected) in enumerate([
            ("IBRION=1;NSW=20", "relax"),
            ("IBRION=-1;NSW=0", "static"),
            ("IBRION=2;NSW=20;ISIF=3", "cell_relax"),
        ], 2):
            (tmp_path / "INCAR").write_text(content)
            reply = call_mcp_tool(process, "chem_compute_call_tool", request, i)
            assert reply["handler_executed"]
            assert reply["result"]["task_family"] == expected
            assert reply["result"]["task_family_source"] == "INCAR"
        reasons = call_mcp_tool(process, "chem_compute_call_tool", {
            "server": "vasp", "tool": "vasp_parameter_reason_coverage",
            "arguments": {"incar": {"IBRION": 1, "NSW": 20}},
        }, 5)
        assert reasons["handler_executed"]
        assert reasons["result"]["task_family"] == "relax"
        assert reasons["result"]["gate_status"] == "BLOCK"


def test_vibration_snapshot_keeps_task_metadata(tmp_path):
    vasp = import_vasp_server()
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "metadata.json").write_text(json.dumps({
        "logical_task_id": "si", "task_family": "static", "stage": "acceptance",
    }))
    report = vasp.vasp_compute_task_audit({
        "workdir": str(tmp_path),
        "vibration_snapshot": {"status": "completed", "file_metadata": {"OUTCAR": {"exists": True}}},
    })
    provenance = report["sections"]["provenance"]
    assert provenance["required_refs"]["logical_task_id"]
    assert "OUTCAR" not in provenance["metadata_keys"]


@pytest.mark.parametrize("tags", [
    {"NSW": True}, {"NSW": "bad"}, {"NSW": -1}, {"NSW": 3, "IBRION": 0},
    {"NSW": 12, "IBRION": 3, "IMAGES": 4}, {"NSW": 1, "IBRION": 5},
    {"NSW": 10, "IBRION": 1, "ISIF": 10}, {"NSW": 10, "IBRION": True},
])
def test_unrecognized_ionic_method_needs_explicit_family(tags):
    from chem_compute_vasp.input_validation import infer_ionic_family

    assert infer_ionic_family(tags) is None
    report = import_vasp_server().vasp_parameter_reason_coverage({"incar": tags})
    assert report["task_family_source"] == "unspecified"
    assert "explicit_task_family_required" in report["blockers"]
