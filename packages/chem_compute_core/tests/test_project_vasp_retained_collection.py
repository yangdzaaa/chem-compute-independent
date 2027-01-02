"""Project analysis reuses only its verified original collection."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from _mcp_router_helpers import load_chem_mcp_server, load_mcp_module, router_stub_result
from test_slurm_batched_reads import local_commands  # noqa: F401


@pytest.fixture(params=["assist", "reproducible"])
def retained_case(request, monkeypatch, tmp_path):
    server = load_chem_mcp_server()
    project = tmp_path / "project"
    project.mkdir()
    (tmp_path / "evidence").mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(project))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    monkeypatch.setenv("CHEM_COMPUTE_EXECUTION_MODE", request.param)
    monkeypatch.delenv("CHEM_COMPUTE_AUTHORIZATION_TICKET_ROOT", raising=False)
    arguments = {
        "project_root": str(project),
        "task_id": "retained-vasp",
        "engine": "vasp",
        "backend": "remote",
        "execution_mode": request.param,
        "target": "cluster.fixture",
        "remote_root": "/validation",
        "remote_workdir": "/validation/retained-vasp",
        "artifact_names": ["OUTCAR"],
        "local_dir": "03_计算/Cu111_static_01",
        "execute": True,
    }
    import project_tasks

    project_tasks.save_task_event(
        arguments, action="submit", result={"status": "submitted", "job_id": "123"}
    )
    content = (
        Path(__file__).resolve().parents[2]
        / "chem_compute_vasp/tests/fixtures/outcar_minimal_converged.txt"
    ).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    calls = []
    case = SimpleNamespace(
        server=server,
        project=project,
        arguments=arguments,
        calls=calls,
        tasks=project_tasks,
        file=project / "03_计算/Cu111_static_01/OUTCAR",
        parser_hook=None,
        parser_failed=False,
        real_delegate=server.lifecycle_delegate_tool,
    )

    def forbidden(*args, **kwargs):
        pytest.fail("project collection requested a mutation authorization")

    def resolve(target, path, **kwargs):
        calls.append("resolve")
        return {"status": "completed", "path": path}

    def transfer(arguments):
        calls.append("transfer")
        destination = Path(arguments["local_path"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        return {
            "status": "completed",
            "local_path": str(destination),
            "resolved_remote_path": arguments["remote_path"],
        }

    def checksum(arguments):
        calls.append("checksum")
        return {"status": "completed", "stdout": f"{digest}  {arguments['path']}\n"}

    def delegate(**kwargs):
        assert kwargs["tool"] == "vasp_diagnose_convergence"
        calls.append("parser")
        assert Path(kwargs["arguments"]["workdir"], "OUTCAR").read_bytes() == content
        if case.parser_hook:
            case.parser_hook()
        payload = (
            {"status": "blocked", "blockers": ["fixture_parser_failed"]}
            if case.parser_failed
            else {
                "status": "ok",
                "failure_class": "converged",
                "convergence": {"status": "converged", "mode": "ionic"},
                "outcar_summary": {
                    "completed": True,
                    "reached_required_accuracy": True,
                    "nelm_reached": False,
                    "error_markers": [],
                    "max_force_ev_per_ang": 0.03,
                    "total_energy_ev": -22.0,
                },
                "oszicar_summary": None,
                "contcar_summary": None,
            }
        )
        return router_stub_result(server, kwargs, payload)

    monkeypatch.setattr(load_mcp_module('mcp_project_analysis'), "_project_facade_remote_lease_block", forbidden)
    monkeypatch.setattr(load_mcp_module('mcp_project_analysis'), "issue_project_operation_ticket", forbidden)
    monkeypatch.setattr(load_mcp_module('mcp_project_results'), "resolve_remote_transfer_source", resolve)
    monkeypatch.setattr(load_mcp_module('mcp_project_results'), "remote_transfer_get", transfer)
    monkeypatch.setattr(load_mcp_module('mcp_project_results'), "remote_checksum", checksum)
    monkeypatch.setattr(load_mcp_module('mcp_project_results'), "lifecycle_delegate_tool", delegate)
    return case


def test_conflicting_output_version_is_blocked_in_event_and_public_receipt(retained_case, monkeypatch):
    case = retained_case
    module = load_mcp_module("mcp_project_results")
    collect = module.implementation__project_facade_collect

    def conflicting(*args, **kwargs):
        result = collect(*args, **kwargs)
        assert result["status"] == "collected"
        result["output_identity"]["OUTCAR"]["sha256"] = "b" * 64
        return result

    monkeypatch.setattr(module, "implementation__project_facade_collect", conflicting)
    payload = case.server.chem_compute_project_collect(case.arguments)
    saved = case.tasks.latest_task(case.arguments)
    assert saved["retained_vasp_collection"]["artifacts"][0]["sha256"] == hashlib.sha256(case.file.read_bytes()).hexdigest()
    assert saved["status"] == payload["status"] == "blocked"
    assert "output_manifest_hash_mismatch" in payload["blockers"]
    assert not payload.get("output_identity") and not payload.get("analysis_id")
    assert not payload.get("output_parsed") and not payload.get("execution_allowed")
    before = list(case.calls)
    _parsed(_analyze(case))
    assert case.calls[len(before):] == ["parser"]


def _analyze(case, **updates):
    return case.server.chem_compute_project_analyze(case.arguments | updates)


def _parsed(result):
    assert result["status"] == "ok", json.dumps(result)
    assert result["analysis_result"]["energy_ev"] == -22.0
    assert result["output_origin"] == "collected"
    assert result["output_identity"]["OUTCAR"]["bytes"] > 0
    assert result["analysis_id"].startswith("analysis.")


def test_repeated_analysis_reuses_original_collection_without_remote(retained_case):
    case = retained_case
    first = _analyze(case)
    _parsed(first)
    assert first["parse_reused"] is False
    before = list(case.calls)
    repeated = _analyze(case)
    _parsed(repeated)
    assert repeated["parse_reused"] is True
    assert repeated["analysis_result"] == first["analysis_result"]
    assert case.calls == before
    fresh = _analyze(case, reuse_parsed=False)
    _parsed(fresh)
    assert fresh["parse_reused"] is False
    assert case.calls[len(before) :] == ["parser"]


def test_cached_diagnosis_is_scoped_to_project_task_and_parser_options(retained_case):
    case = retained_case
    parse = load_mcp_module("mcp_vasp_parse")
    calls = []

    def delegate(**kwargs):
        calls.append(kwargs)
        return {"call_status": "ok", "result": {"status": "ok", "outcar_summary": {"energy": 1}}}

    def reused(project=case.project, task="first", **options):
        return parse._diagnose_snapshot(
            delegate, options, {"OUTCAR": {"sha256": "a" * 64, "bytes": 10}}, project, task
        )[1]

    assert not reused()
    assert reused()
    assert not reused(project=case.project.parent / "other")
    assert not reused(task="second")
    assert not reused(incar_text="NELM=100")
    assert reused(incar_text="NELM=100")
    assert not reused(incar_text="NELM=200")
    assert len(calls) == 5


def test_collect_then_analyze_reuses_original_collection(retained_case):
    case = retained_case
    collected = case.server.chem_compute_project_collect(case.arguments)
    assert collected["status"] in {"ok", "collected"}, collected
    before = list(case.calls)
    _parsed(_analyze(case))
    assert case.calls[len(before) :] == ["parser"]


def test_collect_and_parse_binds_one_transfer_and_one_parse_to_task(retained_case):
    case = retained_case
    arguments = case.arguments | {"parse": True}
    outcome = case.server.invoke_mcp_tool(
        "compute", "chem_compute_project_collect", case.server.build_tools("compute"), arguments
    )
    assert outcome["call_status"] == "ok", outcome["error"]
    result = outcome["payload"]
    _parsed(result)
    assert result["action"] == "collect"
    assert result["parse_requested"] is True
    assert case.calls.count("transfer") == case.calls.count("parser") == 1
    assert case.calls.index("transfer") < case.calls.index("parser")
    record = case.tasks.latest_task(arguments)
    assert record["analysis_id"] == result["analysis_id"]
    assert record["action"] == "analyze"
    assert record["retained_vasp_collection"]
    receipt = case.server.mcp_success_call_result(result).structuredContent
    assert receipt["analysis_result"]["energy_ev"] == -22.0
    assert receipt["collection"]["status"] == "completed"
    assert receipt["collection"]["artifact_count"] == 1
    assert Path(receipt["collection"]["local_dir"]) == case.file.parent
    assert "vasp_collection" not in receipt
    assert "output_identity" not in receipt
    assert "task_record_path" not in receipt
    full_receipt = case.server.mcp_success_call_result(result, full_receipt=True)
    assert full_receipt.structuredContent["output_identity"] == result["output_identity"]
    assert receipt["stage_response"] == full_receipt.structuredContent["stage_response"]
    assert receipt["analysis_id"] == record["analysis_id"]
    assert receipt["task_record_ref"] == result["task_record_ref"]
    dos = dict(result, analysis_result={"analysis_kind": "dos", "plot_data": {"x": list(range(100))}})
    compact = case.server.mcp_success_call_result(dos).structuredContent
    assert compact["analysis_result"] == {"analysis_kind": "dos", "plot_data_available": True}
    assert compact["details_call"]["arguments"]["record_ref"] == result["task_record_ref"]


def test_combined_parse_projects_retained_outputs_before_requesting_another_transfer(retained_case):
    from chem_compute_ops.project_task_store import task_recovery_card

    case = retained_case
    case.tasks.save_task_event(
        case.arguments, action="status",
        result={"status": "completed", "job_id": "123", "scheduler_terminal_confirmed": True},
    )
    result = case.server.chem_compute_project_collect(case.arguments | {"parse": True})
    _parsed(result)
    record = case.tasks.latest_task(case.arguments)
    assert record["scheduler_terminal_confirmed"] and record["retained_vasp_collection"]
    assert record["lifecycle_stage"] == "collected"
    legacy = dict(record, lifecycle_stage="completed")
    for item in (record, legacy):
        card = task_recovery_card(item)
        assert (card["stage"], card["next_action"]) == ("collected", "analyze")
        assert card["next_call"]["tool"] == "chem_compute_project_vasp_assess"
        assert not item["scientific_qualification_passed"]
    for patch in (
        {"retained_vasp_collection": None},
        {"calculation_id": "different"},
        {"scheduler_terminal_confirmed": False},
        {"output_identity": {}},
        {"output_origin": "local_import"},
        {"incomplete_collection": ["vasprun.xml"]},
    ):
        assert task_recovery_card(legacy | patch)["stage"] != "collected"
    changed = deepcopy(legacy)
    changed["retained_vasp_collection"]["artifacts"][0]["sha256"] = "0" * 64
    assert task_recovery_card(changed)["stage"] != "collected"
    for key, value in (
        ("version", "unrecognized"),
        ("directory_relative", "../other"),
        ("missing", ["OUTCAR"]),
    ):
        invalid = deepcopy(legacy)
        invalid["retained_vasp_collection"][key] = value
        assert task_recovery_card(invalid)["stage"] != "collected"
    assert task_recovery_card(legacy | {"job_ids": ["987"]})["stage"] != "collected"
    for key, value in (("bytes", True), ("bytes", -1), ("sha256", "not-a-digest")):
        invalid = deepcopy(legacy)
        artifact = invalid["retained_vasp_collection"]["artifacts"][0]
        artifact[key] = invalid["output_identity"][artifact["name"]][key] = value
        if key == "sha256":
            artifact["remote_sha256"] = value
        assert task_recovery_card(invalid)["stage"] != "collected"
    assert case.calls.count("transfer") == case.calls.count("parser") == 1


def test_collect_and_parse_preview_does_not_transfer_parse_or_record(retained_case):
    case = retained_case
    before = case.tasks.latest_task(case.arguments)
    for flags in ({"execute": False}, {"dry_run": True}, {"execute": False, "dry_run": False}):
        result = case.server.chem_compute_project_collect(case.arguments | flags | {"parse": True})
        assert result["status"] == "planned", result
        assert result["execute_requested"] is False
        assert not case.calls
        assert case.tasks.latest_task(case.arguments) == before


def test_collect_and_parse_does_not_bypass_specialized_collector(retained_case):
    case = retained_case
    result = case.server.chem_compute_project_collect(
        case.arguments | {"parse": True, "collector": "vasp_submission"}
    )
    assert result["status"] == "blocked"
    assert result["blockers"] == ["collect_parse_requires_standard_collection"]
    assert not case.calls
    assert not result.get("analysis_id")


def test_retained_collection_reaches_actual_local_parser(retained_case, monkeypatch):
    case = retained_case
    first = _analyze(case)
    _parsed(first)
    _forbid_remote(case, monkeypatch)
    monkeypatch.setattr(load_mcp_module("mcp_project_results"), "lifecycle_delegate_tool", case.real_delegate)
    recovered = _analyze(case, reuse_parsed=False)
    assert recovered["parse_reused"] is False
    assert recovered["status"] == "ok", recovered
    assert recovered["output_origin"] == "collected"
    assert recovered["output_identity"] == first["output_identity"]
    assert recovered["calculation_id"] == first["calculation_id"]
    assert isinstance(recovered["analysis_result"]["energy_ev"], float)
    assert recovered["analysis_id"].startswith("analysis.")


def _forbid_remote(case, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("retained collection attempted a remote operation")

    for name in ("remote_transfer_get", "remote_checksum", "resolve_remote_transfer_source"):
        monkeypatch.setattr(case.server, name, forbidden)


@pytest.mark.parametrize("fault", ["changed", "missing", "symlink"])
def test_retained_file_fault_blocks_before_parser_and_remote(retained_case, monkeypatch, fault):
    case = retained_case
    _parsed(_analyze(case))
    if fault == "changed":
        case.file.write_bytes(b"substituted OUTCAR")
    elif fault == "missing":
        case.file.unlink()
    else:
        original = case.file.with_name("original-bytes")
        case.file.rename(original)
        case.file.symlink_to(original)
    _forbid_remote(case, monkeypatch)
    before = list(case.calls)
    result = _analyze(case)
    assert result["status"].lower() in {"blocked", "block"}, result
    assert not result.get("analysis_id")
    assert not result.get("output_identity")
    assert case.calls == before


def test_unbound_existing_file_is_never_adopted(retained_case):
    case = retained_case
    case.file.parent.mkdir(parents=True)
    case.file.write_bytes(b"unbound file")
    result = _analyze(case)
    assert result["status"].lower() in {"blocked", "block"}, result
    assert case.file.read_bytes() == b"unbound file"
    assert "parser" not in case.calls and "transfer" not in case.calls
    assert not case.tasks.latest_task(case.arguments).get("retained_vasp_collection")


def test_same_calculation_status_and_failed_analysis_keep_source_clear_success(
    retained_case, monkeypatch
):
    case = retained_case
    first = _analyze(case)
    _parsed(first)
    binding = deepcopy(case.tasks.latest_task(case.arguments)["retained_vasp_collection"])
    case.tasks.save_task_event(
        case.arguments, action="status", result={"status": "failed", "job_id": "123"}
    )
    assert case.tasks.latest_task(case.arguments)["retained_vasp_collection"] == binding
    _forbid_remote(case, monkeypatch)
    case.parser_failed = True
    failed = _analyze(case, reuse_parsed=False)
    assert failed["status"].lower() in {"blocked", "block"}, failed
    latest = case.tasks.latest_task(case.arguments)
    assert latest["retained_vasp_collection"] == binding
    assert latest["calculation_id"] == first["calculation_id"]
    assert latest["analysis_id"] is None and latest["output_identity"] == {}
    case.parser_failed = False
    _parsed(_analyze(case))


def test_new_calculation_drops_retained_collection(retained_case):
    case = retained_case
    _parsed(_analyze(case))
    old = case.tasks.latest_task(case.arguments)
    case.tasks.save_task_event(
        case.arguments, action="submit", result={"status": "submitted", "job_id": "456"}
    )
    current = case.tasks.latest_task(case.arguments)
    assert current["calculation_id"] != old["calculation_id"]
    assert current.get("retained_vasp_collection") is None
    assert current["analysis_id"] is None and current["output_identity"] == {}


@pytest.mark.parametrize("change", ["file", "source", "calculation"])
def test_parser_cannot_commit_after_source_or_calculation_changes(
    retained_case, monkeypatch, change
):
    case = retained_case
    first = _analyze(case)
    _parsed(first)
    _forbid_remote(case, monkeypatch)

    def mutate():
        if change == "file":
            case.file.write_bytes(b"changed during parser")
        elif change == "calculation":
            case.tasks.save_task_event(
                case.arguments,
                action="submit",
                result={"status": "submitted", "job_id": "456"},
            )
        else:
            directory = case.project / "results/other-collection"
            directory.mkdir()
            path = directory / "OUTCAR"
            path.write_bytes(case.file.read_bytes())
            collection = deepcopy(first["vasp_collection"])
            collection["local_dir"] = str(directory)
            for artifact in collection["artifacts"]:
                artifact["local_path"] = str(path)
            case.tasks.save_task_event(
                case.arguments,
                action="collect",
                result={"status": "ok", "vasp_collection": collection},
            )

    case.parser_hook = mutate
    result = _analyze(case, reuse_parsed=False)
    assert result["status"].lower() in {"blocked", "block"}, result
    assert not result.get("analysis_id"), result
    assert not result.get("output_identity"), result
    assert not result.get("parser_contract"), result


def test_file_change_after_locked_pin_check_blocks_record_commit(retained_case, monkeypatch):
    case = retained_case
    _parsed(_analyze(case))
    _forbid_remote(case, monkeypatch)
    original = case.tasks._save_task_event_locked
    before = case.tasks.latest_task(case.arguments)
    calls_before = len(case.calls)
    entered = []

    def change_after_pin_check(arguments, *, action, result, **expected):
        assert action == "analyze"
        assert result.get("_retained_vasp_collection_pin")
        assert result.get("output_identity") and result.get("parser_contract")
        entered.append(action)
        case.file.write_bytes(b"output replaced after locked source pin check")
        return original(arguments, action=action, result=result, **expected)

    monkeypatch.setattr(case.tasks, "_save_task_event_locked", change_after_pin_check)
    result = _analyze(case)
    assert entered == ["analyze"]
    assert case.calls[calls_before:] == []  # A cache hit still requires the locked source pin.
    assert result["recording_error"] == "output_manifest_hash_mismatch", result
    assert result["status"] == "blocked", result
    assert not result.get("execution_allowed")
    assert not result.get("output_identity")
    assert not result.get("output_origin")
    assert not result.get("parser_contract")
    assert not result.get("analysis_id")
    assert case.tasks.latest_task(case.arguments)["event_id"] == before["event_id"]


def test_dry_run_with_retained_collection_never_reads_parses_or_records(retained_case, monkeypatch):
    case = retained_case
    _parsed(_analyze(case))
    directory, _ = case.tasks.task_directory(case.arguments)
    before = {path.name: path.read_bytes() for path in directory.glob("*.json")}
    _forbid_remote(case, monkeypatch)

    def forbidden(*args, **kwargs):
        pytest.fail("preview opened retained output or invoked the parser")

    import output_identity
    import vasp_retained_collection

    monkeypatch.setattr(vasp_retained_collection, "load_retained_vasp_collection", forbidden)
    monkeypatch.setattr(output_identity, "_read", forbidden)
    monkeypatch.setattr(case.server, "lifecycle_delegate_tool", forbidden)
    case.file.unlink()
    result = _analyze(case, dry_run=True)
    assert result["status"] == "planned", result
    assert not result.get("analysis_id") and not result.get("output_identity")
    assert {path.name: path.read_bytes() for path in directory.glob("*.json")} == before


def test_tampered_database_collection_without_digest_update_is_rejected(
    retained_case, monkeypatch
):
    case = retained_case
    first = _analyze(case)
    _parsed(first)
    import sqlite3
    database = case.tasks._task_authority_database(case.arguments)
    with sqlite3.connect(database) as connection:
        raw = connection.execute("select payload_json from durable_state_records where scope='daily_task'").fetchone()[0]
    document = json.loads(raw)
    document["record"]["retained_vasp_collection"]["directory_relative"] = "results/caller-replacement"
    with sqlite3.connect(database) as connection:
        connection.execute("update durable_state_records set payload_json=? where scope='daily_task'", (json.dumps(document),))
    _forbid_remote(case, monkeypatch)
    before = list(case.calls)
    result = _analyze(case)
    assert result["status"].lower() in {"blocked", "block"}, result
    assert any("integrity" in blocker for blocker in result["blockers"])
    assert case.calls == before
    assert not result.get("analysis_id") and not result.get("output_identity")


def test_caller_retained_manifest_cannot_replace_original_binding(retained_case, monkeypatch):
    case = retained_case
    first = _analyze(case)
    _parsed(first)
    original = deepcopy(case.tasks.latest_task(case.arguments)["retained_vasp_collection"])
    forged = deepcopy(original)
    forged["directory_relative"] = "results/caller-replacement"
    forged["artifacts"][0]["sha256"] = "0" * 64
    _forbid_remote(case, monkeypatch)
    result = _analyze(case, retained_vasp_collection=forged)
    _parsed(result)
    assert result["output_identity"] == first["output_identity"]
    assert case.tasks.latest_task(case.arguments)["retained_vasp_collection"] == original
    assert "retained_vasp_collection" not in result


def test_new_explicit_collection_directory_does_not_follow_old_directory_symlink(retained_case):
    case = retained_case
    _parsed(_analyze(case))
    old_directory = case.file.parent
    original_directory = old_directory.with_name("original-directory")
    old_directory.rename(original_directory)
    old_directory.symlink_to(original_directory, target_is_directory=True)
    before = list(case.calls)
    result = _analyze(case, local_dir="03_计算/Cu111_static_02")
    _parsed(result)
    subsequent = case.calls[len(before) :]
    assert subsequent.count("transfer") == 1 and subsequent.count("parser") == 0
    assert result["parse_reused"] is True
    assert Path(result["vasp_collection"]["local_dir"]).name == "Cu111_static_02"
    assert old_directory.is_symlink()
    assert (case.project / "03_计算/Cu111_static_02/OUTCAR").read_bytes() == case.file.read_bytes()
    assert (
        case.tasks.latest_task(case.arguments)["retained_vasp_collection"]["directory_relative"]
        == "03_计算/Cu111_static_02"
    )


def test_new_process_restores_only_project_and_task_without_remote(retained_case, tmp_path):
    case = retained_case
    first = _analyze(case)
    _parsed(first)
    script = tmp_path / "retained-restart.py"
    script.write_text(
        """import json,sys
sys.path.insert(0,sys.argv[1])
import chem_mcp_server as server
def forbidden(*args,**kwargs):
    raise AssertionError('new process attempted remote access or authorization')
for name in ('remote_transfer_get','remote_checksum','resolve_remote_transfer_source',
             '_project_facade_remote_lease_block','issue_project_operation_ticket'):
    setattr(server,name,forbidden)
delegate=server.lifecycle_delegate_tool
def local_parser_only(**kwargs):
    assert kwargs['server']=='vasp'
    assert kwargs['tool'] in ('vasp_diagnose_convergence','vasp_parse_oszicar')
    return delegate(**kwargs)
server.lifecycle_delegate_tool=local_parser_only
print(json.dumps(server.chem_compute_project_analyze({
    'project_root':sys.argv[2],'task_id':sys.argv[3],'execute':True})))
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            str(Path(case.server.__file__).parent),
            str(case.project),
            case.arguments["task_id"],
        ],
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    recovered = json.loads(result.stdout)
    assert recovered["status"] == "ok", recovered
    assert recovered["output_origin"] == "collected"
    assert recovered["output_identity"] == first["output_identity"]
    assert recovered["calculation_id"] == first["calculation_id"]
    assert recovered["context_restored"]


@pytest.mark.parametrize("changed", [False, True])
def test_collect_parse_rechecks_xml_before_reconnecting(retained_case, monkeypatch, changed):
    case = retained_case
    module = load_mcp_module("mcp_project_results")
    transfer = load_mcp_module("mcp_transfer")
    data = {
        "OUTCAR": (
            Path(__file__).resolve().parents[2]
            / "chem_compute_vasp/tests/fixtures/outcar_minimal_converged.txt"
        ).read_bytes(),
        "OSZICAR": b" 1 F= -22.0 E0= -22.0\n",
        "CONTCAR": b"H\n1\n8 0 0\n0 8 0\n0 0 8\nH\n1\nDirect\n0 0 0\n",
        "vasprun.xml": b"<modeling>first</modeling>",
    }
    attempts = []

    def checksum(arguments):
        digest = hashlib.sha256(data[Path(arguments["path"]).name]).hexdigest()
        return dict(status="completed", stdout=digest)

    def resolve(target, path, **kwargs):
        content = data[Path(path).name]
        digest = hashlib.sha256(content).hexdigest()
        return dict(status="completed", path=path, snapshot_size=len(content),
                    snapshot_sha256=digest, prefix_sha256=digest)

    def fetch(**kwargs):
        path = Path(kwargs["expected_outputs"][0])
        offset = path.stat().st_size if path.exists() else 0
        attempts.append((path.name, offset))
        content = data[path.name]
        if len(attempts) == 4:
            path.write_bytes(content[:12])
            if changed:
                data[path.name] = b"<modeling>other</modeling>"
            raise ConnectionError("fixture disconnected")
        with path.open("ab") as stream:
            stream.write(content[offset:])
        return dict(status="completed")

    def download(arguments):
        return transfer.remote_transfer_get(arguments, process_executor=fetch, remote_executor=None)

    def parse(**kwargs):
        case.calls.append(kwargs["tool"])
        return case.real_delegate(**kwargs)

    monkeypatch.setattr(module, "lifecycle_delegate_tool", parse)
    monkeypatch.setattr(transfer, "resolve_remote_transfer_source", resolve)
    monkeypatch.setattr(transfer, "local_command_path", lambda tool: tool)
    monkeypatch.setattr(module, "remote_checksum", checksum)
    monkeypatch.setattr(module, "remote_transfer_get", download)
    arguments = case.arguments | {"artifact_names": list(data), "parse": True}
    collect = case.server.chem_compute_project_collect
    result = collect(arguments)
    xml = case.file.with_name("vasprun.xml")
    if changed:
        assert result["status"] == "blocked" and not xml.exists()
        assert "snapshot_digest_changed" in result["blockers"]
        assert "vasp_diagnose_convergence" not in case.calls
        assert attempts == [(name, 0) for name in data]
        result = collect(arguments)
    assert result["status"] == "ok", result.get("blockers")
    assert result["analysis_result"]["energy_ev"] == -12.3456
    assert xml.read_bytes() == data["vasprun.xml"]
    assert result["output_identity"]["vasprun.xml"]["sha256"] == hashlib.sha256(xml.read_bytes()).hexdigest()
    assert collect(arguments)["parse_reused"]
    assert case.calls.count("vasp_diagnose_convergence") == 1
    assert attempts == [(name, 0) for name in data] + [("vasprun.xml", 0 if changed else 12)]


def test_completed_job_rechecks_local_files_separately_from_receipts(retained_case, monkeypatch):
    case = retained_case
    case.tasks.save_task_event(case.arguments, action="status", result={
        "status": "completed", "job_id": "123", "scheduler_terminal_confirmed": True,
    })
    tools = case.server.build_tools("compute")

    def invoke(tool, /, **arguments):
        response = case.server.invoke_mcp_tool("compute", tool, tools, arguments)
        assert response["call_status"] == "ok", response.get("error")
        return response["payload"]

    assert invoke("chem_compute_project_collect", **case.arguments)["status"] == "collected"
    _forbid_remote(case, monkeypatch)
    question = "集群显示完成\uff0c为什么电脑里仍没完整结果\uff1f"
    card = invoke("chem_compute_list_tools", query=question, detail="index")["tools"][0]
    assert card["name"] == "chem_compute_project_tasks"
    spec, = invoke("chem_compute_list_tools", server="compute", tool=card["name"], detail="input")["tools"]
    verify = "chem_compute_campaign_hash_manifest"
    assert verify in spec["inputSchema"]["properties"]["fields"]["description"]
    query = dict(project_root=str(case.project), job_ids=["123"])
    record, = invoke(card["name"], **query, view="full",
                     fields=["retained_vasp_collection.artifacts", "output_identity"])["tasks"]
    artifact, = record["retained_vasp_collection"]["artifacts"]
    expected = record["output_identity"]["OUTCAR"]["sha256"]

    def local():
        item, = invoke(verify, source_root=query["project_root"], paths=[artifact["relative_path"]])["files"]
        return item

    assert local()["sha256"] == expected
    case.file.rename(case.file.with_suffix(".saved"))
    assert local()["status"] == "missing"
    case.file.write_text("same name, different output")
    assert local()["sha256"] != expected
    row, = invoke(card["name"], **query, view="results")["tasks"]
    assert row["stage"] == "collected" and not row["source_rechecked"]


def test_job_lookup_reopens_unassessed_outcar_for_local_diagnosis(retained_case, monkeypatch):
    case = retained_case
    case.tasks.save_task_event(
        case.arguments, action="status",
        result={"status": "completed", "job_id": "123", "scheduler_terminal_confirmed": True},
    )
    tools = case.server.build_tools("compute")

    def invoke(tool, arguments):
        response = case.server.invoke_mcp_tool("compute", tool, tools, arguments)
        assert response["call_status"] == "ok", response.get("error")
        return response["payload"]

    assert invoke("chem_compute_project_collect", case.arguments)["status"] == "collected"
    module = load_mcp_module("mcp_project_results")
    monkeypatch.setattr(module, "lifecycle_delegate_tool", case.real_delegate)
    for name in ("remote_transfer_get", "remote_checksum", "resolve_remote_transfer_source"):
        monkeypatch.setattr(module, name, lambda *_a, **_kw: pytest.fail("unexpected remote operation"))
    snapshot = case.tasks.latest_task(case.arguments)
    question = "我的计算昨晚断了\uff0c现在该补哪些文件\uff1f"
    catalog = invoke("chem_compute_list_tools", {"query": question, "server": "compute", "detail": "index"})
    card, = [item for item in catalog["tools"] if item["name"] == "chem_compute_project_tasks"]
    assert "vasp_evidence" in card["description"]
    query = {"project_root": str(case.project), "job_ids": ["123"], "view": "results",
             "fields": ["next_call", "analysis_status", "assessment_status", "metrics", "vasp_evidence"]}
    row, = invoke("chem_compute_project_tasks", query)["tasks"]
    assert case.tasks.latest_task(case.arguments) == snapshot
    assert row["analysis_status"] == "unavailable"
    goals = row["vasp_evidence"]
    assert goals["energy"] == goals["max_force"] == {"status": "inspect_recorded_file", "file": "OUTCAR"}
    assert goals["structure"] == {"status": "check_source", "file": "CONTCAR"}
    call = row["next_call"]
    result = invoke(**call)
    assert result["status"] == "ok", (call, result.get("blockers"))
    assert call["tool"] == "chem_compute_project_analyze"
    assert result["output_identity"] == snapshot["output_identity"]
    assert isinstance(result["analysis_result"]["energy_ev"], float)
    assert not result.get("scientific_qualification_passed")
    after, = invoke("chem_compute_project_tasks", query)["tasks"]
    assert after["assessment_status"] == "not_evaluated"
    assert after["metrics"]["energy_ev"] == result["analysis_result"]["energy_ev"]
    for goal, metric in (("energy", "energy_ev"), ("max_force", "max_force_ev_per_ang")):
        assert after["vasp_evidence"][goal] == {"status": "recorded_metric", metric: after["metrics"][metric]}
    assert after["next_call"]["tool"] == "chem_compute_project_vasp_assess"
    assessment = invoke(**after["next_call"])
    assert assessment["status"] == "blocked" and not assessment.get("scientific_qualification_passed")
    assert "scientific_input_missing_or_symlink:INCAR" in assessment["blockers"]
    retained, = invoke("chem_compute_project_tasks", query)["tasks"]
    assert retained["metrics"] == after["metrics"]


def test_result_window_reopens_prior_day_across_sites_after_later_edits(retained_case, monkeypatch):
    from datetime import datetime

    from chem_compute_ops import project_task_events

    case = retained_case
    tools = case.server.build_tools("compute")

    def invoke(name, arguments):
        response = case.server.invoke_mcp_tool("compute", "chem_compute_project_" + name, tools, arguments)
        assert response["call_status"] == "ok", response.get("error")
        return response["payload"]

    first = case.arguments
    other = dict(first, task_id="second", target="other.fixture", remote_workdir="/validation/second",
                 local_dir="03_计算/second")
    case.tasks.save_task_event(other, action="submit", result={"status": "submitted", "job_id": "123"})
    for key in (first, other):
        case.tasks.save_task_event(key, action="status",
            result={"status": "completed", "job_id": "123", "scheduler_terminal_confirmed": True})
    start = "2035-06-01T00:00:00+08:00"
    end = "2035-06-02T00:00:00+08:00"
    stamp = int(datetime.fromisoformat(start).timestamp()) * 10**9
    monkeypatch.setattr(project_task_events, "time", SimpleNamespace(time_ns=lambda: stamp))
    assert invoke("collect", first)["status"] == "collected"
    module = load_mcp_module("mcp_project_results")
    monkeypatch.setattr(module, "lifecycle_delegate_tool", case.real_delegate)
    parsed = invoke("collect", dict(other, parse=True))
    assert parsed["status"] == "ok", parsed.get("blockers")
    stamp = int(datetime.fromisoformat(end).timestamp()) * 10**9
    # A later annotation must neither hide yesterday's analysis nor count as a new result.
    root = str(case.project)
    assert invoke("tasks", dict(project_root=root, task_id="second", view="annotate", note="follow up"))["status"] == "recorded"
    (case.project / "sample.log").write_text(
        " SCF Done: E(RHF) = -12.34 A.U. after 5 cycles\n Normal termination of Gaussian 16\n"
    )
    local = invoke("analyze", dict(
        project_root=root, engine="gaussian", backend="local", execute=True,
        local_outputs={"molecule": "sample.log"},
        analyze_arguments={"use_cclib": False, "checks": ["thermochemistry"]},
    ))
    assert local["status"] == "ok", local.get("blockers")
    before = list(case.calls)
    query = dict(project_root=root, view="results", result_window=dict(start=start, end=end), limit=1)
    page = invoke("tasks", query)
    assert page["has_more"] and page["live_state_verified"] is False
    rows = page["tasks"] + invoke("tasks", dict(query, cursor=page["next_cursor"]))["tasks"]
    from chem_compute_ops import project_task_store

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromisoformat(now).astimezone(tz)

    monkeypatch.setattr(project_task_store, "datetime", Clock)
    now = "2035-06-01T16:30Z"  # June 2 in Shanghai; June 1 in UTC.
    relative = dict(query, result_window=dict(day="yesterday", timezone="Asia/Shanghai"))
    yesterday = invoke("tasks", relative)
    assert yesterday["timezone"] == "Asia/Shanghai"
    assert yesterday["resolved_result_window"] == query["result_window"]
    assert yesterday["tasks"] == page["tasks"]
    assert yesterday["next_cursor"] == page["next_cursor"]
    now = "2035-06-02T00:30Z"  # UTC June 1 includes only the later local analysis.
    utc = invoke("tasks", dict(query, result_window=dict(day="yesterday", timezone="UTC")))
    assert [row["engine"] for row in utc["tasks"]] == ["gaussian"]
    assert invoke("tasks", relative)["tasks"] == yesterday["tasks"]
    invalid = invoke("tasks", dict(query, result_window=dict(day="yesterday", timezone="unknown/zone")))
    assert invalid["status"] == "blocked"
    now = "2025-03-10T12:00Z"
    dst = invoke("tasks", dict(query, result_window=dict(day="yesterday", timezone="America/New_York")))
    assert dst["resolved_result_window"] == {
        "start": "2025-03-09T00:00:00-05:00", "end": "2025-03-10T00:00:00-04:00",
    }
    # Replaying the exact resolved bounds survives a change of calendar day.
    pinned = dict(query, result_window=yesterday["resolved_result_window"], cursor=yesterday["next_cursor"])
    assert invoke("tasks", pinned)["tasks"] == rows[1:]
    assert len(rows) == 2 and all(r["historical"] and r["next_action"] == "review" for r in rows)
    by_target = {row["target"]: row for row in rows}
    saved = by_target[other["target"]]
    assert saved["metrics"]["energy_ev"] == parsed["analysis_result"]["energy_ev"]
    assert saved["last_action"] == "analyze" and not saved["source_rechecked"]
    raw = by_target[first["target"]]
    assert raw["analysis_status"] == "unavailable" and raw["last_status"] == "collected"
    assert raw["recorded_next_action"] == "analyze"
    reroute = dict(project_root=root, job_ids=raw["job_ids"], target=raw["target"],
                   view="results", fields=["next_call"])
    current, = invoke("tasks", reroute)["tasks"]
    assert current["next_call"]["tool"] == "chem_compute_project_analyze"
    assert invoke("tasks", dict(query, if_task_version=page["task_version"]))["not_modified"]
    today = dict(query, result_window=dict(start=end, end="2035-06-03T00:00:00+08:00"))
    molecule, = invoke("tasks", dict(today, fields=["review.observations.last_scf_energy_hartree"]))["tasks"]
    assert molecule["engine"] == "gaussian" and molecule["task_record_ref"].startswith("chem-task://")
    assert molecule["review"]["observations"]["last_scf_energy_hartree"] == -12.34
    assert "gaussian_check_blocked" in molecule["scientific_warnings"]
    chosen = [row["task_record_ref"] for row in (raw, saved, molecule)]
    summary = invoke("tasks", dict(project_root=root, view="results", result_refs=chosen))
    assert [row["task_record_ref"] for row in summary["tasks"]] == chosen
    assert [row["target"] for row in summary["tasks"][:2]] == [first["target"], other["target"]]
    assert summary["tasks"][0]["analysis_status"] == "unavailable"
    assert summary["tasks"][2]["review"]["observations"]["last_scf_energy_hartree"] == -12.34
    assert invoke("tasks", dict(today, cursor=page["next_cursor"]))["status"] == "blocked"
    assert invoke("tasks", dict(query, result_window=dict(start=start[:-6], end=end)))["status"] == "blocked"
    assert invoke("tasks", dict(query, job_ids=["123"]))["status"] == "blocked"
    assert case.calls == before

    # A repeated download or an analysis of yesterday's bytes isn't new output.
    stamp += 10**9
    assert invoke("collect", first)["task_record_ref"] == raw["task_record_ref"]
    assert invoke("analyze", dict(project_root=root, task_id=first["task_id"], execute=True))["status"] == "ok"
    before = list(case.calls)
    comparison = dict(today, seen_result_refs=chosen[:2], fields=["review.findings"])
    fresh = invoke("tasks", comparison)
    analyzed, = fresh["tasks"]
    assert analyzed["task_id"] == first["task_id"]
    assert analyzed["result_comparison"]["output"] == "seen"
    assert analyzed["result_comparison"]["analysis"] == "not_in_baseline"
    added, = invoke("tasks", dict(comparison, cursor=fresh["next_cursor"]))["tasks"]
    assert added["task_id"] == "molecule" and added["result_comparison"]["output"] == "not_in_baseline"
    reread = invoke("tasks", dict(comparison, seen_result_refs=chosen + fresh["result_refs"],
                                  if_task_version=fresh["task_version"]))
    assert reread["tasks"][0]["result_comparison"]["analysis"] == "seen"
    wrong = chosen[0].replace(chosen[0].split("/")[2], "0" * 64)
    assert invoke("tasks", dict(comparison, seen_result_refs=[wrong]))["status"] == "blocked"
    assert case.calls == before


@pytest.mark.parametrize("scenario", ["unchanged", "changed", "requeue", "cancelled", "timeout"])
def test_collect_resumes_xml_with_actual_transfer_receipts(
    retained_case, monkeypatch, tmp_path, scenario, local_commands,  # noqa: F811 - imported pytest fixture
):
    import shlex

    changed = scenario == "changed"
    case = retained_case
    transfer = load_mcp_module("mcp_transfer")
    module = load_mcp_module("mcp_project_results")
    remote = tmp_path / "remote"
    remote.mkdir()
    names = ["OUTCAR", "INCAR", "OSZICAR", "vasprun.xml"]
    (remote / "OUTCAR").write_bytes((
        Path(__file__).resolve().parents[2] / "chem_compute_vasp/tests/fixtures/outcar_minimal_converged.txt"
    ).read_bytes())
    (remote / "INCAR").write_text("NSW = 0\n")
    (remote / "OSZICAR").write_text(" 1 F= -.123456E+02 E0= -.123456E+02 d E =0.0\n")
    xml = remote / "vasprun.xml"
    cut = 2 * 1024 * 1024
    padding = b" " * (2 * cut)
    xml.write_bytes(b"<old>calculation</old>" + padding)
    args = dict(case.arguments, task_id="xml-resume", remote_root=str(tmp_path), remote_workdir=str(remote),
                local_dir="03_计算/restart", artifact_names=names, parse=True)
    interrupted = scenario in {"cancelled", "timeout"}
    inputs = {}
    if interrupted:
        from chem_compute_ops.project_execution import file_identity

        args.update(workdir="03_计算/parent", task_family="relax")
        parent = case.project / args["workdir"] / "POSCAR"
        parent.parent.mkdir(parents=True)
        parent.write_text("Cu\n1\n4 0 0\n0 4 0\n0 0 4\nCu\n1\nDirect\n0 0 0\n")
        inputs["POSCAR"] = file_identity(parent)
        names[2] = "CONTCAR"
        (remote / "POSCAR").write_bytes(parent.read_bytes())
        (remote / "CHGCAR").touch()
        (remote / "CONTCAR").write_text(parent.read_text().replace("Direct\n0 ", "Direct\n0.1 "))
    case.tasks.save_task_event(args, action="submit", result=dict(
        **({"input_identity": inputs} if interrupted else {}),
        status="submitted", job_id="431", scheduler_identity=dict(
            owner="fixture", job_id="431", submit_time="2026-01-02T10:00:00", cluster="site",
            sluid="one", original_sluid="one", restarts="0",
        ),
    ))
    case.tasks.save_task_event(args, action="status", result={
        "status": scenario if interrupted else "completed", "job_id": "431", "scheduler_terminal_confirmed": True,
    })
    sent, parsed, receipts = [], [], []

    def probe(**kw):
        result = subprocess.run(shlex.split(kw["remote_command"]), capture_output=True, text=True)
        return dict(status="completed" if not result.returncode else "failed", stdout=result.stdout, stderr=result.stderr)

    def fetch(**kw):
        staged = Path(kw["expected_outputs"][0])
        data = (remote / staged.name).read_bytes()
        offset = staged.stat().st_size if staged.exists() else 0
        sent.append((staged.name, offset))
        if len(sent) == 4:
            assert staged.name == xml.name
            staged.write_bytes(data[:cut])
            raise subprocess.TimeoutExpired(kw["command"], 15)
        if offset:
            assert shlex.split(kw["stdin_text"]) == ["reget", str(xml), str(staged)]
        with staged.open("ab") as stream:
            if changed and len(sent) == 5:
                stream.write(data[offset:offset + cut // 2])
                return {"status": "failed", "exit_code": 1}
            stream.write(data[offset:])
        return {"status": "completed"}

    def download(request):
        result = transfer.remote_transfer_get(request, process_executor=fetch, remote_executor=probe)
        receipts.append(result)
        return result

    def delegate(**kw):
        assert kw["tool"] in {"vasp_diagnose_convergence", "vasp_parse_vasprun"}
        parsed.append(kw["tool"])
        return case.real_delegate(**kw)

    def checksum(request):
        return dict(status="completed", stdout=hashlib.sha256(Path(request["path"]).read_bytes()).hexdigest())

    monkeypatch.setattr(module, "remote_transfer_get", download)
    monkeypatch.setattr(module, "remote_checksum", checksum)
    monkeypatch.setattr(module, "lifecycle_delegate_tool", delegate)
    tools = case.server.build_tools("compute")

    def run():
        response = case.server.invoke_mcp_tool("compute", "chem_compute_project_collect", tools, args)
        assert response["call_status"] == "ok", response.get("error")
        return response["payload"]

    partial = run()
    assert receipts, partial.get("blockers")
    assert partial["status"] == "blocked" and not parsed, partial.get("blockers")
    assert receipts[-1]["bytes_received"] == cut and not (case.project / args["local_dir"] / xml.name).exists()
    tools = case.server.build_tools("compute")
    query = dict(project_root=str(case.project), job_ids=["431", "123"], view="results",
                 fields=["next_action", "next_call", "review.collection"])
    if interrupted:
        query.update(job_ids=["431"], fields=["vasp_evidence", "recovery_children"])
        card, = case.server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools, query)["payload"]["tasks"]
        assert card["scheduler_failure_stage"] == scenario and card["assessment_status"] == "not_evaluated"
        assert card["recovery_children"]["status"] == "none_recorded"
        evidence = card["vasp_evidence"]
        assert evidence["structure"] == {"status": "inspect_partial_file", "file": "CONTCAR"}
        assert evidence["energy"] == {"status": "inspect_partial_file", "file": "OUTCAR"}
        assert evidence["electronic_checkpoints"]["WAVECAR"]["status"] == "check_source"
        assert evidence["electronic_checkpoints"]["CHGCAR"]["status"] == "check_source"
        check = evidence["electronic_checkpoints"]["next_tool"]
        restart = case.server.invoke_mcp_tool("vasp", check, case.server.build_tools("vasp"), dict(
            workdir=str(remote), backend="remote", target="fixture", remote_fixture_mode="local_snapshot",
            task_family="relax",
        ))["payload"]
        assert "WAVECAR" in restart["missing_restart_artifacts"]
        assert restart["recovery_evidence"]["electronic_checkpoints"]["CHGCAR"]["reason"] == "checkpoint_empty"
        preview = dict(project_root=str(case.project), task_id=args["task_id"], new_task_id="geometry-review",
                       recovery_mode="final_geometry", execute=False)

        def review():
            return case.server.invoke_mcp_tool("compute", "chem_compute_project_recover", tools, preview)["payload"]

        result = review()
        assert result["source_review"]["geometry"]["verification_source"] == "hash_bound_partial_pair"
        assert not result["submission_performed"] and not result["source_review"]["remote_verified"]
        (case.project / args["local_dir"] / "CONTCAR").write_text("changed")
        assert "recovery_local_geometry_changed:CONTCAR" in review()["blockers"]
        assert not case.tasks.latest_task(args).get("output_identity")
        assert len(sent) == 4 and not parsed
        return
    lookup = case.server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools, query)["payload"]
    retry, = [row for row in lookup["tasks"] if row["next_action"] == "collect"]
    assert retry["job_ids"] == ["431"] and retry["review"]["collection"]["unverified"] == [xml.name]
    assert retry["next_call"]["arguments"]["artifact_names"] == names
    from chem_compute_ops.project_task_store import task_recovery_card

    for override in ({"local_dir": str(case.project / "elsewhere")}, {"expected": names[::-1]}):
        altered = deepcopy(case.tasks.latest_task(args))
        altered["operation_results"]["analyze"]["vasp_collection"].update(override)
        assert not task_recovery_card(altered).get("next_call")
    call = retry["next_call"]
    # A later status lookup sees neither queue nor accounting evidence.
    # It must not erase the original transfer scope or claim a new exit.
    _, _, env, transport = local_commands
    env.update(ROWS="", HISTORY="")
    (tmp_path / "bin/scontrol").write_text("#!/bin/bash\nexit 1\n")

    def missing_status():
        before = len(transport)
        status = case.server.invoke_mcp_tool("compute", "chem_compute_project_status", tools, dict(
            project_root=str(case.project), task_id=args["task_id"], execute=True,
        ))["payload"]
        assert len(transport) > before and status["status"] == "unknown" and not status["scheduler_terminal_confirmed"]
        return case.server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools, query)["payload"]["tasks"][0]

    resumed = missing_status()
    assert resumed["next_call"] == call and resumed["review"]["collection"] == retry["review"]["collection"]
    replaced = deepcopy(case.tasks.latest_task(args))
    replaced["operation_results"]["analyze"]["run_id"] = "different-receipt"
    assert not task_recovery_card(replaced).get("next_call")
    call = resumed["next_call"]
    if scenario == "requeue":
        # Same job number, path, contents and manifest. Only the allocation changed.
        def scheduler(**request):
            assert request["tool_id"] == "squeue"
            return dict(status="completed", stdout=(
                f"WORKDIR={remote}\nACCOUNT_USER=fixture\n431|{remote}|2026-01-02T11:00:00|431|N/A\n"
                "ACCOUNT_FIELDS=JobID,State,ExitCode,User,WorkDir,Submit,Cluster,SLUID,OriginalSLUID,Restarts\n"
                f"ACCOUNT|431|COMPLETED|0:0|fixture|{remote}|2026-01-02T10:00:00|site|one|one|0\n"
                f"ACCOUNT|431|RUNNING|0:0|fixture|{remote}|2026-01-02T11:00:00|site|two|one|1\n"
            ))

        monkeypatch.setattr(load_mcp_module("mcp_router_catalog"), "run_remote_process", scheduler)
        tools = case.server.build_tools("compute")
        rec = case.server.invoke_mcp_tool("compute", "chem_compute_project_reconcile", tools, dict(
            project_root=str(case.project), task_id=args["task_id"], execute=True,
        ))["payload"]
        assert rec["verified_requeue_submit_times"] == {"431": "2026-01-02T11:00:00"}
        after_restart = missing_status()
        assert after_restart["next_action"] == "monitor" and "collection" not in after_restart["review"]
        current = case.tasks.latest_task(args)
        case.calls.clear()
        stale = case.server.invoke_mcp_tool("compute", call["tool"], tools, call["arguments"])["payload"]
        assert stale["blockers"] == ["collection_allocation_changed"] and not stale["execution_performed"]
        assert not case.calls and not parsed and len(sent) == 4 and case.tasks.latest_task(args) == current
        refreshed = case.server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools, query)["payload"]
        assert refreshed["tasks"][0]["next_action"] == "monitor"
        assert "collection" not in refreshed["tasks"][0]["review"]
        return
    if changed:
        # A second connection breaks after another MiB, without a timeout.
        again = case.server.invoke_mcp_tool("compute", call["tool"], tools, call["arguments"])["payload"]
        middle = again["vasp_collection"]
        assert again["status"] == "blocked" and not parsed
        assert middle["transfer_summary"]["transferred_bytes"] == cut // 2
        assert middle["transfers"][-1]["bytes_present"] == cut + cut // 2
        assert middle["transfers"][-1]["failure_class"] == "incomplete_download"
        assert middle["transfer_summary"]["reused_files"] == 3
        wrong = deepcopy(case.tasks.latest_task(args))
        wrong["operation_results"]["analyze"]["vasp_collection"]["transfers"][-1]["retryable"] = False
        assert not task_recovery_card(wrong).get("next_call")
        retry = case.server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools, query)["payload"]
        call = retry["tasks"][0]["next_call"]
        xml.write_bytes(b"<new>calculation</new>" + padding)
    done = case.server.invoke_mcp_tool("compute", call["tool"], tools, call["arguments"])["payload"]
    assert done["status"] == "ok", done.get("blockers")
    assert sent == [(name, 0) for name in names] + [(xml.name, cut)] + ([(xml.name, 0)] if changed else [])
    assert (case.project / args["local_dir"] / xml.name).read_bytes() == xml.read_bytes()
    assert parsed == ["vasp_diagnose_convergence", "vasp_parse_vasprun"]
    assert isinstance(done["analysis_result"]["energy_ev"], float)
    assert done["analysis_result"]["diagnostic_summary"]["frame_alignment"] == "incomplete"
    interrupted = partial["vasp_collection"]
    final = done["vasp_collection"]
    timing = load_mcp_module("mcp_transfer_timing")
    calls = {"first": interrupted["transfer_summary"]}
    if changed:
        calls["middle"] = middle["transfer_summary"]
    calls["final"] = final["transfer_summary"]
    chain = {name: [parent] if parent else [] for parent, name in zip([None, *calls], calls, strict=False)}
    timeline = timing.transfer_timeline(calls, dependencies=chain)
    assert timeline["critical_path"] == list(calls)
    assert timeline["critical_path_s"] == pytest.approx(timeline["cumulative_s"])
    assert timeline["critical_path_s"] < timeline["elapsed_s"]  # intervening task lookups excluded
    verified = sum((remote / name).stat().st_size for name in names[:3])
    assert interrupted["transfer_summary"]["transferred_bytes"] == verified + cut
    assert interrupted["transfer_summary"]["verified_bytes"] == verified
    failed = interrupted["transfers"][-1]
    assert failed["status"] == "timeout" and failed["bytes_present"] == cut and not failed["verified"]
    assert final["transfer_summary"]["transferred_bytes"] == len(xml.read_bytes()) - sent[-1][1]
    assert final["transfer_summary"]["verified_bytes"] == verified + len(xml.read_bytes())
    assert [row["name"] for row in final["transfers"]] == names
    assert all(row["status"] == "reused" and row["bytes_received"] == 0 for row in final["transfers"][:3])
    assert all(row["verified"] for row in final["transfers"])
    assert final["transfers"][-1]["resume_offset"] == sent[-1][1]
    assert final["transfers"][-1]["other_source_partial"] is changed
    assert (failed["source_sha256"] != final["transfers"][-1]["source_sha256"]) is changed
    replay = case.server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools, {
        "project_root": str(case.project), "record_ref": partial["task_record_ref"], "view": "full",
        "fields": ["operation_results.analyze.vasp_collection.transfers"],
    })
    assert replay["payload"]["task"]["operation_results"]["analyze"]["vasp_collection"]["transfers"] == interrupted["transfers"]
    current, = case.server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools, {
        "project_root": str(case.project), "job_ids": ["431"], "view": "full",
    })["payload"]["tasks"]
    assert not current.get("incomplete_collection")
    matrix = case.server.invoke_mcp_tool("compute", "chem_compute_campaign_evidence_matrix", tools, {
        "tasks": [dict(task_record=current, system_id=current["task_id"], attempt=1)], "efficiency": {"closed": True},
    })["payload"]["efficiency"]
    assert matrix["first_dispatch_evidence"]["collected"] == 1 and matrix["P_first"]["pending"] == 1
    assert parsed == ["vasp_diagnose_convergence", "vasp_parse_vasprun"] and len(sent) == (6 if changed else 5)


@pytest.mark.parametrize("has_outcar", [False, True])
def test_empty_energy_files_are_verified_not_missing_or_retryable(retained_case, monkeypatch, has_outcar):
    case = retained_case
    module = load_mcp_module("mcp_project_results")
    names = ["OUTCAR", "vasprun.xml"]
    source = Path(__file__).resolve().parents[2] / "chem_compute_vasp/tests/fixtures/outcar_minimal_converged.txt"
    data = {"OUTCAR": source.read_bytes() if has_outcar else b"", "vasprun.xml": b""}
    empty = [name for name in names if not data[name]]
    args = dict(case.arguments, artifact_names=names)
    case.tasks.save_task_event(args, action="status", result=dict(
        status="completed", job_ids=["123"], scheduler_terminal_confirmed=True,
    ))
    sent = []

    def download(request):
        path = Path(request["local_path"])
        path.write_bytes(data[path.name])
        sent.append(path.name)
        return dict(status="completed", bytes_received=len(data[path.name]), local_path=str(path),
                    resolved_remote_path=request["remote_path"])

    def checksum(request):
        return dict(status="completed", stdout=hashlib.sha256(data[Path(request["path"]).name]).hexdigest())

    monkeypatch.setattr(module, "remote_transfer_get", download)
    monkeypatch.setattr(module, "remote_checksum", checksum)
    monkeypatch.setattr(module, "lifecycle_delegate_tool", case.real_delegate)
    tools = case.server.build_tools("compute")

    def invoke(action, values):
        result = case.server.invoke_mcp_tool("compute", "chem_compute_project_" + action, tools, values)
        assert result["call_status"] == "ok", result.get("error")
        return result["payload"]

    receipt = invoke("collect", args)["vasp_collection"]
    assert receipt["empty"] == empty and not receipt["missing"] and not receipt["unverified"]
    assert all(t["verified"] for t in receipt["transfers"])
    assert [t["name"] for t in receipt["transfers"] if t.get("empty")
            and t["next_action"] == "check_remote_output"] == empty
    analysis = invoke("analyze", dict(project_root=str(case.project), task_id=args["task_id"], execute=True))
    assert analysis["status"] == "ok"
    assert (analysis["analysis_result"].get("energy_ev") is not None) is has_outcar
    assert ("vasp_energy_missing" in analysis["scientific_warnings"]) is not has_outcar
    row, = invoke("tasks", dict(project_root=str(case.project), view="results",
                               review_filter={"findings": ["empty_output"]},
                               fields=["review.collection", "vasp_evidence.energy"]))["tasks"]
    assert row["vasp_evidence"]["energy"]["status"] == ("recorded_metric" if has_outcar else "empty")
    assert row["review"]["collection"]["empty"] == empty
    assert row["next_action"] not in {"collect", "submit"} and sent == names


def test_historical_job_separates_unread_from_missing_outputs(retained_case, tmp_path, monkeypatch):
    import shlex

    case = retained_case
    remote = tmp_path / "cluster" / "static"
    remote.mkdir(parents=True)
    source = Path(__file__).resolve().parents[2] / "chem_compute_vasp/tests/fixtures/outcar_minimal_converged.txt"
    (remote / "OUTCAR").write_bytes(source.read_bytes())
    args = dict(case.arguments, task_id="cu-static", task_family="static", remote_root=str(remote.parent),
                remote_workdir=str(remote), workdir="03_计算/cu", local_dir="03_计算/cu")
    (case.project / args["workdir"]).mkdir(parents=True)
    case.tasks.save_task_event(args, action="submit", result={"status": "submitted", "job_id": "431"})

    def scheduler(**kw):
        assert kw["tool_id"] == "squeue"
        return {"status": "completed", "stdout": (
            f"WORKDIR={remote}\nACCOUNT_USER=fixture\nACCOUNT|431|COMPLETED|0:0|fixture|{remote}\n"
        )}

    disconnected = True

    def probe(**kw):
        assert kw["tool_id"] == "remote-transfer-source-guard"
        if disconnected and "OUTCAR" in kw["remote_command"]:
            raise TimeoutError
        result = subprocess.run(shlex.split(kw["remote_command"]), capture_output=True, text=True)
        return dict(status="completed" if not result.returncode else "failed", exit_code=result.returncode,
                    stdout=result.stdout, stderr=result.stderr)

    ports = load_mcp_module("mcp_transfer_ports")
    module = load_mcp_module("mcp_project_results")
    monkeypatch.setattr(ports, "run_remote_process", probe)
    monkeypatch.setattr(module, "resolve_remote_transfer_source", ports.resolve_remote_transfer_source)
    monkeypatch.setattr(load_mcp_module("mcp_router_catalog"), "run_remote_process", scheduler)
    tools = case.server.build_tools("compute")

    def invoke(tool, arguments):
        response = case.server.invoke_mcp_tool("compute", tool, tools, arguments)
        assert response["call_status"] == "ok", response.get("error")
        return response["payload"]

    query = dict(project_root=str(case.project), job_ids=["431"], view="results",
                 fields=["next_call", "analysis_status", "assessment_status", "review.collection", "vasp_evidence"])

    def lookup():
        row, = invoke("chem_compute_project_tasks", query)["tasks"]
        return row

    row = lookup()
    key = dict(project_root=str(case.project), task_id=row["task_id"], execute=True)
    receipt = invoke("chem_compute_project_reconcile", key)
    assert receipt["scheduler_terminal_confirmed"]
    call = lookup()["next_call"]
    assert call["tool"] == "chem_compute_project_collect"
    scan = dict(project_root=str(case.project), view="results", engine="vasp", limit=1,
                fields=["next_call", "review.collection"], review_filter={"findings": ["partial_collection"]})

    def offline(**kw):
        raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(ports, "run_remote_process", offline)
        assert "remote_workdir_resolution_failed" in invoke(**call)["blockers"]
    page = invoke("chem_compute_project_tasks", scan)
    pending, = page["tasks"]
    assert pending["task_id"] == args["task_id"] and pending["next_call"] == call
    first = pending["review"]["collection"]
    assert first["unverified"] == first["without_recorded_identity"] == ["OUTCAR", "vasprun.xml"]
    assert not first["missing"] and "transfer_summary" not in first
    assert not case.calls
    result = invoke(**pending["next_call"])
    assert result["status"] == "blocked" and not case.calls
    failed = result["vasp_collection"]
    assert failed["missing"] == ["vasprun.xml"] and failed["unverified"] == ["OUTCAR"], failed
    assert [r["status"] for r in failed["transfers"]] == ["timeout", "missing"]
    assert [r["next_action"] for r in failed["transfers"]] == ["retry_collection", "check_remote_output"]
    assert not result.get("output_identity") and not result.get("scientific_qualification_passed")
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(case.project), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        "CHEM_COMPUTE_EXECUTION_MODE": args["execution_mode"],
    }) as process:
        initialize_mcp(process)
        restored, = call_mcp_tool(process, "chem_compute_project_tasks", query, 2)["tasks"]
        assert "remote_artifact_resolution_timeout:OUTCAR" in restored["blockers"], restored
        assert "remote_artifact_missing:vasprun.xml" in restored["blockers"]
        assert restored["vasp_evidence"]["max_force"] == {"status": "unverified", "file": "OUTCAR"}
        assert restored["vasp_evidence"]["structure"]["file"] == "POSCAR"
        assert restored["stage"] == "completed" and restored["assessment_status"] == "not_evaluated"
        waiting, = call_mcp_tool(process, "chem_compute_project_tasks", scan, 3)["tasks"]
        assert waiting["next_call"] == call
        assert waiting["review"]["collection"]["unverified"] == ["OUTCAR"]
        assert waiting["review"]["collection"]["missing"] == ["vasprun.xml"]

    assert invoke("chem_compute_project_reconcile", key)["scheduler_terminal_confirmed"]
    resumed = lookup()
    assert resumed["next_call"] == call
    disconnected = False
    sent = []

    def download(request):
        data = Path(request["remote_path"]).read_bytes()
        sent.append(Path(request["remote_path"]).name)
        Path(request["local_path"]).write_bytes(data)
        return dict(status="completed", bytes_received=len(data), local_path=request["local_path"],
                    resolved_remote_path=request["remote_path"])

    def checksum(request):
        return dict(status="completed", stdout=hashlib.sha256(Path(request["path"]).read_bytes()).hexdigest())

    monkeypatch.setattr(module, "remote_transfer_get", download)
    monkeypatch.setattr(module, "remote_checksum", checksum)
    monkeypatch.setattr(module, "lifecycle_delegate_tool", case.real_delegate)
    partial = invoke(**resumed["next_call"])
    assert partial["status"] == "blocked" and sent == ["OUTCAR"]
    assert invoke("chem_compute_project_reconcile", key)["scheduler_terminal_confirmed"]
    pending = lookup()
    assert pending["stage"] == "completed" and pending["next_call"] == call, pending
    assert pending["vasp_evidence"]["energy"] == {"status": "inspect_recorded_file", "file": "OUTCAR"}
    scope = pending["review"]["collection"]
    assert scope["without_recorded_identity"] == scope["missing"] == ["vasprun.xml"]
    assert scope["transfer_summary"] == partial["vasp_collection"]["transfer_summary"]
    assert scope["transfer_summary"]["transferred_bytes"] == source.stat().st_size
    check = dict(query, seen_result_refs=[partial["task_record_ref"]])
    same, = invoke("chem_compute_project_tasks", check)["tasks"]
    assert same["result_comparison"]["output"] == "seen"
    assert same["review"]["collection"]["missing"] == ["vasprun.xml"]
    assert same["next_call"] == call and sent == ["OUTCAR"]

    from chem_compute_ops.project_task_store import task_recovery_card

    persisted = case.tasks.latest_task(args)
    legacy = deepcopy(persisted)
    legacy.pop("incomplete_collection", None)
    legacy["lifecycle_stage"] = "collected"
    assert task_recovery_card(legacy)["next_call"] == call
    for override in ({"local_dir": "another-directory"}, {"expected": ["OUTCAR", "vasprun.xml", "OSZICAR"]}):
        changed = deepcopy(persisted)
        changed["operation_results"]["collect"]["vasp_collection"].update(override)
        assert not task_recovery_card(changed).get("next_call")

    (remote / "vasprun.xml").write_bytes(source.with_name("vasprun_minimal_converged.xml").read_bytes())
    recovered = invoke(**pending["next_call"])
    assert recovered["status"] == "collected", recovered.get("blockers")
    assert recovered["vasp_collection"]["transfer_summary"]["reused_files"] == 1
    updated, = invoke("chem_compute_project_tasks", check)["tasks"]
    assert updated["result_comparison"]["output"] == "not_in_baseline"
    assert not recovered["vasp_collection"].get("empty")
    next_call = lookup()["next_call"]
    assert next_call["tool"] == "chem_compute_project_analyze"
    analysis = invoke(**next_call)
    assert analysis["status"] == "ok", analysis.get("blockers")
    assert analysis["output_identity"] == recovered["output_identity"]
    assert invoke("chem_compute_project_reconcile", key)["scheduler_terminal_confirmed"]
    final = lookup()
    assert final.get("next_action") not in {"collect", "monitor", "submit"}, final
    assert final["assessment_status"] == "not_evaluated"
    assert not invoke("chem_compute_project_tasks", scan)["tasks"]
    assert sent == ["OUTCAR", "vasprun.xml"]


def test_reopen_jobs_after_source_resolution_timeout(retained_case, monkeypatch):
    from chem_compute_ops.project_task_store import task_recovery_card

    case = retained_case
    root = str(case.project)
    module = load_mcp_module("mcp_project_results")
    sent = []
    data = {
        "OUTCAR": (Path(__file__).resolve().parents[2]
                   / "chem_compute_vasp/tests/fixtures/outcar_minimal_converged.txt").read_bytes(),
        "CONTCAR": b"Cu\n1\n4 0 0\n0 4 0\n0 0 4\nCu\n1\nDirect\n0 0 0\n",
    }

    disconnected = True

    def resolve(target, path, **kw):
        if path.endswith("/CONTCAR") and disconnected:
            raise TimeoutError
        return dict(status="completed", path=path)

    def download(request):
        name = Path(request["remote_path"]).name
        sent.append(name)
        path = Path(request["local_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data[name])
        return dict(status="completed", local_path=str(path), resolved_remote_path=request["remote_path"])

    def checksum(request):
        return dict(status="completed", stdout=hashlib.sha256(data[Path(request["path"]).name]).hexdigest())

    monkeypatch.setattr(module, "resolve_remote_transfer_source", resolve)
    monkeypatch.setattr(module, "remote_transfer_get", download)
    monkeypatch.setattr(module, "remote_checksum", checksum)
    monkeypatch.setattr(module, "lifecycle_delegate_tool", case.real_delegate)
    tools = case.server.build_tools("compute")

    def invoke(tool, arguments):
        result = case.server.invoke_mcp_tool("compute", tool, tools, arguments)
        assert result["call_status"] == "ok", result.get("error")
        return result["payload"]

    keys = {}
    for job, state in (("401", "completed"), ("402", "unknown"), ("403", "completed"),
                       ("404", "cancelled"), ("405", "completed"), ("501", "running")):
        folder = "03_计算/job-" + job
        (case.project / folder).mkdir(parents=True)
        key = keys[job] = dict(case.arguments, task_id="job-" + job, workdir=folder, local_dir=folder,
                               task_family="relax", remote_workdir="/validation/" + job)
        if job == "501":
            parent = case.tasks.latest_task(keys["404"])
            lineage = dict(parent_task_id=parent["task_id"], parent_calculation_id=parent["calculation_id"],
                           recovery_mode="final_geometry")
            case.tasks.save_task_event(key, action="recover_inputs", result=dict(status="prepared", lineage=lineage))
        case.tasks.save_task_event(key, action="submit", result=dict(status="submitted", job_id=job))
        case.tasks.save_task_event(key, action="status", result=dict(
            status=state, job_ids=[job], scheduler_terminal_confirmed=state in {"completed", "cancelled"},
            blockers=["remote_unreachable"] if state == "unknown" else [],
        ))

    collect = "chem_compute_project_collect"
    prior = invoke(collect, dict(keys["401"], parse=True))
    stopped = invoke(collect, dict(keys["405"], parse=True, artifact_names=list(data)))
    assert "remote_artifact_resolution_timeout:CONTCAR" in stopped["blockers"]
    snapshot = case.tasks.latest_task(keys["405"])
    for field, value in (("retryable", False), ("status", "missing"), ("name", "OUTCAR")):
        invalid = deepcopy(snapshot)
        invalid["operation_results"]["analyze"]["vasp_collection"]["transfers"][-1][field] = value
        assert not task_recovery_card(invalid).get("next_call")
    question = "哪几个可以用原结果\uff0c哪几个要收回文件\uff0c哪几个还不能动\uff1f"
    card, = invoke("chem_compute_list_tools", dict(server="compute", query=question, detail="index"))["tools"]
    assert card["name"] == "chem_compute_project_tasks"
    query = dict(project_root=root, job_ids=["401", "402", "403", "404", "405", "999"], view="results",
                 fields=["metrics", "next_call", "review.collection", "recovery_children"])
    result = invoke(card["name"], query)
    assert result["missing_job_ids"] == ["999"]
    rows = {row["job_ids"][0]: row for row in result["tasks"]}
    assert rows["401"]["metrics"]["energy_ev"] == prior["analysis_result"]["energy_ev"]
    assert rows["402"]["next_call"]["tool"] == "chem_compute_project_status"
    assert rows["403"]["next_call"]["tool"] == collect
    assert rows["404"]["scheduler_failure_stage"] == "cancelled"
    child, = rows["404"]["recovery_children"]["children"]
    assert child["job_ids"] == ["501"] and child["recorded_stage"] == "running"
    assert rows["405"]["review"]["collection"]["unverified"] == ["CONTCAR"]
    assert case.tasks.latest_task(keys["405"]) == snapshot and sent == ["OUTCAR", "OUTCAR"]
    call = rows["405"]["next_call"]
    assert call["arguments"]["artifact_names"] == list(data) and call["arguments"]["parse"]
    assert call["arguments"]["expected_allocation_sha256"]
    repair_query = dict(query, job_ids=["405"], fields=["collection_repair"])
    partial, = invoke(card["name"], repair_query)["tasks"]
    evidence, = invoke(card["name"], dict(repair_query, fields=["local_outcar"]))["tasks"]
    local = evidence["local_outcar"]
    assert local["status"] == "file_matches_at_lookup", local
    assert local["expected_source_sha256"] == hashlib.sha256(data["OUTCAR"]).hexdigest()
    repair_hint = partial["collection_repair"]
    assert repair_hint["collection"]["unverified"] == ["CONTCAR"]
    retry_args = repair_hint["preview"]["arguments"]
    assert retry_args["expected_partial_sha256"] == call["arguments"]["expected_partial_sha256"]
    assert not retry_args["execute"] and invoke(**repair_hint["preview"])["status"] == "planned"
    invalid = deepcopy(snapshot)
    invalid["operation_results"]["analyze"]["vasp_collection"]["artifacts"][0]["local_sha256"] = "a" * 64
    assert not task_recovery_card(invalid).get("next_call")
    original = data["OUTCAR"]
    assert call["arguments"]["expected_partial_sha256"] == {"OUTCAR": hashlib.sha256(original).hexdigest()}
    disconnected = False
    path = Path(call["arguments"]["local_dir"]) / "OUTCAR"
    # The two current copies can agree with each other and still both differ
    # from the verified file that supplied the interrupted handoff.
    changed = original.replace(b"12.3456", b"11.3456") + b"\n"
    path.write_bytes(changed)
    for source, reason in ((original, "collection_existing_content_conflict"), (changed, "collection_partial_changed")):
        data["OUTCAR"] = source
        refused = invoke(**call)
        assert refused["status"] == "blocked" and f"{reason}:OUTCAR" in refused["blockers"]
        assert not refused.get("output_parsed") and not refused.get("analysis_id")
        assert path.read_bytes() == changed and sent == ["OUTCAR", "OUTCAR"]
        latest, = invoke(card["name"], dict(query, job_ids=["405"]))["tasks"]
        assert latest["next_action"] == "review" and "next_call" not in latest and "metrics" not in latest
    data["OUTCAR"] = original
    path.write_bytes(original)
    # The earlier OUTCAR must be revalidated and reused, not downloaded again.
    done = invoke(**call)
    assert done["status"] == "ok" and sent == ["OUTCAR", "OUTCAR", "CONTCAR"]
    assert done["vasp_collection"]["transfer_summary"]["reused_files"] == 1

    # A later repair can use the recorded hashes without parsing the job again.
    tools = case.server.build_tools("compute")
    found = invoke("chem_compute_list_tools", dict(query="只补没收回来的文件", detail="index"))
    tool = found["tools"][0]["name"]
    assert tool == "chem_compute_project_tasks"
    spec, = invoke("chem_compute_list_tools", dict(server="compute", tool=tool, detail="input"))["tools"]
    assert "collection_repair" in spec["inputSchema"]["properties"]["fields"]["description"]
    request = dict(project_root=root, view="results", task_id="job-405", fields=["collection_repair"])
    endpoint = path.with_name("CONTCAR")
    old = endpoint.rename(path.with_name("saved"))
    sent.clear()
    hint = invoke(tool, request)["task"]["collection_repair"]
    assert hint["status"] == "compare_local_first"
    local = invoke(**hint["local_check"])
    assert {Path(f["path"]).name: f["status"] for f in local["files"]} == {"OUTCAR": "ok", "CONTCAR": "missing"}
    preview = hint["preview"]
    params = preview["arguments"]
    assert params["expected_partial_sha256"] == {name: item["sha256"] for name, item in done["output_identity"].items()}
    assert params["expected_allocation_sha256"] == call["arguments"]["expected_allocation_sha256"]
    assert not params["execute"] and not params["parse"]
    assert invoke(**preview)["status"] == "planned" and not endpoint.exists() and not sent
    # Reopen with the exact comparison field as well: only a missing file
    # can be offered for repair, even alongside a same-length local edit.
    snapshot = invoke(tool, dict(request, fields=["review.collection"]))["task"]
    scope = snapshot["review"]["collection"]
    assert not scope.get("missing") and not snapshot["source_rechecked"]
    assert scope["inspect_fields"] == ["collection_repair", "collection_repair.local_files"]
    checked = dict(request, fields=scope["inspect_fields"])
    before = case.tasks.latest_task(keys["405"])
    edit = original.replace(b"12.3456", b"11.3456")
    path.write_bytes(edit)
    mixed = invoke(tool, checked)["task"]["collection_repair"]
    assert mixed["local_files"] == {"OUTCAR": "changed", "CONTCAR": "missing"}
    assert mixed["local_check"] == hint["local_check"]
    assert mixed["preview"]["arguments"] == dict(
        params, artifact_names=["CONTCAR"], expected_partial_sha256={"CONTCAR": hashlib.sha256(old.read_bytes()).hexdigest()},
    )
    assert invoke(**mixed["preview"])["status"] == "planned"
    assert not endpoint.exists() and path.read_bytes() == edit and not sent
    endpoint.write_bytes(old.read_bytes())
    assert "preview" not in invoke(tool, checked)["task"]["collection_repair"]
    path.write_bytes(original)
    assert "preview" not in invoke(tool, checked)["task"]["collection_repair"]
    assert case.tasks.latest_task(keys["405"]) == before and not sent
    endpoint.unlink()

    repair = dict(params, execute=True)
    data["CONTCAR"] = b"new attempt"
    blocked = invoke(collect, repair)
    assert "collection_partial_changed:CONTCAR" in blocked["blockers"]
    assert not endpoint.exists() and not sent
    data["CONTCAR"] = old.read_bytes()
    repaired = invoke(collect, repair)
    assert repaired["status"] == "collected" and sent == ["CONTCAR"]
    assert endpoint.read_bytes() == old.read_bytes()
    endpoint.write_bytes(b"local edits")
    refused = invoke(collect, repair)
    assert "collection_existing_content_conflict:CONTCAR" in refused["blockers"]
    assert endpoint.read_bytes() == b"local edits" and sent == ["CONTCAR"]


def test_mixed_job_collection_rechecks_restart_before_transfer(retained_case):
    case = retained_case
    tools = case.server.build_tools("compute")
    keys = {}
    for job, state in (("401", "completed"), ("402", "running"), ("403", "completed"),
                       ("404", "failed"), ("405", "completed")):
        directory = "03_计算/job-" + job
        (case.project / directory).mkdir(parents=True)
        key = keys[job] = dict(case.arguments, task_id="job-" + job, task_family="frequency",
                               workdir=directory, local_dir=directory, remote_workdir="/validation/" + job)
        case.tasks.save_task_event(key, action="submit", result=dict(status="submitted", job_id=job))
        case.tasks.save_task_event(key, action="status", result=dict(
            status=state, job_ids=[job], scheduler_identity_verified=True, scheduler_terminal_confirmed=state != "running"
        ))

    def invoke(tool, arguments):
        reply = case.server.invoke_mcp_tool("compute", tool, tools, arguments)
        assert reply["call_status"] == "ok", reply.get("error")
        return reply["payload"]

    def lookup():
        result = invoke("chem_compute_project_tasks", dict(
            project_root=str(case.project), target=case.arguments["target"], job_ids=[*keys, "999"],
            view="results", fields=["next_action", "next_call"],
        ))
        assert result["missing_job_ids"] == ["999"]
        return {r["job_ids"][0]: r for r in result["tasks"]}

    pending = lookup()
    # The scheduler can report a restart after the agent has read its batch.
    case.tasks.save_task_event(keys["403"], action="status", result=dict(
        status="unknown", job_ids=["403"], blockers=["scheduler_restart_identity_mismatch"],
    ))
    # A transient outage alone does not invalidate another confirmed exit.
    case.tasks.save_task_event(keys["405"], action="status", result=dict(
        status="unknown", job_ids=["405"], blockers=["remote_unreachable"],
    ))
    conflict = case.tasks.latest_task(keys["403"])
    calls = []
    for job, row in pending.items():
        if row["next_action"] != "collect":
            continue
        call = row["next_call"]
        result = invoke(**call)
        if job == "403":
            assert result["status"] == "blocked" and result["next_action"] == "reconcile"
            parsed = invoke(call["tool"], dict(call["arguments"], parse=True))
            assert parsed["blockers"] == result["blockers"] == ["scheduler_restart_identity_mismatch"]
            continue
        assert result["status"] == "collected", result.get("blockers")
        calls.append(job)
    assert calls == ["401", "405"]
    assert case.calls.count("transfer") == 2 and "parser" not in case.calls
    assert case.tasks.latest_task(keys["403"]) == conflict
    assert {job: row["next_action"] for job, row in lookup().items()} == {
        "401": "analyze", "402": "monitor", "403": "reconcile", "404": "review", "405": "analyze",
    }

    # Use the reopened task records directly, without constructing separate
    # scheduler or collection receipts or interpreting lifecycle status.
    records = invoke("chem_compute_project_tasks", dict(
        project_root=str(case.project), target=case.arguments["target"], job_ids=list(keys), view="full",
    ))["tasks"]

    results = invoke("chem_compute_project_tasks", dict(
        project_root=str(case.project), job_ids=list(keys), view="results", fields=["vasp_evidence.energy"],
    ))["tasks"]
    assert {item["job_ids"][0]: item["vasp_evidence"]["energy"]["status"] for item in results} == {
        "401": "inspect_recorded_file", "402": "not_recorded", "403": "not_recorded",
        "404": "check_source", "405": "inspect_recorded_file",
    }

    def efficiency():
        return invoke("chem_compute_campaign_evidence_matrix", dict(
            tasks=[dict(system_id=r["task_id"], attempt=1, task_record=r) for r in records],
            efficiency={"closed": True},
        ))["efficiency"]

    report = efficiency()
    assert report["first_scheduler_acceptance"]["yes"] == 5
    assert report["first_dispatch_evidence"] == {
        "n": 5, "collected": 2, "partial_collection_only": 0, "vasp_iteration_observed": 0,
    }
    assert report["P_first"]["pending"] == 5 and report["unique_valid"] == 0
    by_job = {record["job_ids"][0]: record for record in records}
    by_job["401"]["retained_vasp_collection"] = by_job["405"]["retained_vasp_collection"]
    by_job["402"]["submission_uncertain"] = True
    by_job["404"]["operation_results"]["submit"]["job_id"] = "999"
    report = efficiency()
    assert report["first_scheduler_acceptance"]["yes"] == 3
    assert report["first_dispatch_evidence"]["collected"] == 1
    assert case.calls.count("transfer") == 2 and "parser" not in case.calls


def test_geometry_preview_separates_unverified_job_and_unbound_endpoint(retained_case, monkeypatch):
    from chem_compute_ops.project_execution import file_identity

    case = retained_case
    monkeypatch.setattr(load_mcp_module("project_vasp"), "mutation", lambda *_a, **_kw: pytest.fail("remote write"))
    tools = case.server.build_tools("compute")
    root = str(case.project)

    def call(name, **args):
        reply = case.server.invoke_mcp_tool("compute", "chem_compute_" + name, tools, args)
        assert reply["call_status"] == "ok", reply.get("error")
        return reply["payload"]

    question = "上次没收敛\uff0c现有文件够不够接着算\uff1f有没有可能重复提交\uff1f"
    cards = call("list_tools", server="compute", detail="index", query=question)["tools"]
    assert {"chem_compute_project_tasks", "chem_compute_project_recover"} <= {c["name"] for c in cards}
    jobs = ["201", "202", "203", "204"]
    for job in jobs:
        name = "job-" + job
        folder = case.project / "03_计算" / name
        folder.mkdir(parents=True)
        args = dict(case.arguments, task_id=name, task_family="relax", workdir=str(folder),
                    local_dir=str(folder), remote_workdir="/validation/" + job)
        parent = "Cu\n1\n4 0 0\n0 4 0\n0 0 4\nCu\n1\nDirect\n0 0 0\n"
        (folder / "POSCAR").write_text(parent)
        (folder / "OUTCAR").write_text("electronic not converged")
        (folder / "CONTCAR").write_text(parent.replace("Direct\n0 ", "Direct\n0.1 "))
        case.tasks.save_task_event(args, action="submit", result=dict(
            status="submitted", job_id=job, input_identity={"POSCAR": file_identity(folder / "POSCAR")},
        ))
        if job != "201":
            case.tasks.save_task_event(args, action="status", result=dict(
                status="completed", job_ids=[job], scheduler_terminal_confirmed=True,
            ))
            files = ["OUTCAR"] if job == "202" else ["OUTCAR", "CONTCAR"]
            case.tasks.save_task_event(args, action="collect", result=dict(
                status="collected", job_id=job, output_origin="collected",
                output_identity={n: file_identity(folder / n) for n in files},
            ))
        if job == "204":
            case.tasks.save_task_event(args, action="status", result=dict(
                status="unknown", job_ids=[job], blockers=["scheduler_restart_identity_mismatch"],
            ))

    query = dict(project_root=root, job_ids=[*jobs, "999"], view="results", fields=["vasp_evidence.structure"])
    page = call("project_tasks", **query)
    assert page["missing_job_ids"] == ["999"]
    reviews = {}
    for row in page["tasks"]:
        plan = call("project_recover", project_root=root, task_id=row["task_id"], new_task_id=row["task_id"] + "-new",
                    recovery_mode="final_geometry", execute=False)
        assert plan["status"] == "planned" and not plan["submission_performed"]
        assert not Path(plan["workdir"]).exists() and not plan["source_review"]["remote_verified"]
        reviews[row["job_ids"][0]] = plan["source_review"]
    assert reviews["201"]["next_tool"] == "chem_compute_project_status"
    assert reviews["202"]["missing_hashes"] == ["CONTCAR"]
    assert reviews["203"]["geometry"]["verification_source"] == "hash_bound_local_pair"
    assert reviews["203"]["status"] == "local_geometry_checked"
    assert reviews["204"]["next_tool"] == "chem_compute_project_reconcile" and "geometry" not in reviews["204"]
    assert call("project_tasks", **query)["task_version"] == page["task_version"] and not case.calls

    from chem_compute_ops.project_task_store import collection_allocation_digest

    query["fields"] = ["recovery_children"]
    before = call("project_tasks", **query)
    parent_key = dict(case.arguments, task_id="job-203")
    parent = case.tasks.latest_task(parent_key)
    for number, state in (("301", "running"), ("302", "unknown"), ("303", "old"), ("304", "prior_allocation")):
        child = dict(case.arguments, task_id="child-" + number, remote_workdir="/validation/" + number)
        lineage = dict(parent_task_id="job-203", recovery_mode="final_geometry",
                       parent_calculation_id="old" if state == "old" else parent["calculation_id"])
        if number == "301":
            lineage["parent_allocation_sha256"] = collection_allocation_digest(parent)
        elif state == "prior_allocation":
            lineage["parent_allocation_sha256"] = "0" * 64
        case.tasks.save_task_event(child, action="recover_inputs", result=dict(status="prepared", lineage=lineage))
        case.tasks.save_task_event(child, action="submit", result=dict(status="submitted", job_id=number))
        case.tasks.save_task_event(child, action="status", result=dict(
            status="unknown" if state == "unknown" else "running", job_ids=[number],
            scheduler_identity_verified=state != "unknown",
            blockers=["remote_unreachable"] if state == "unknown" else [],
        ))
    from chem_compute_ops.project_task_tracking import SUBMIT_NOT_DISPATCHED

    for number in ("305", "306", "307", "308"):
        child = dict(case.arguments, task_id="child-" + number, remote_workdir="/validation/" + number)
        lineage = dict(parent_task_id="job-203", recovery_mode="final_geometry",
                       parent_calculation_id=parent["calculation_id"], parent_allocation_sha256=collection_allocation_digest(parent))
        case.tasks.save_task_event(child, action="recover_inputs", result=dict(status="prepared", lineage=lineage))
        if number == "306":
            # The submit worker disappeared between reserving and recording intent.
            marker = case.tasks.task_directory(child)[0] / "submit-reservation"
            marker.write_bytes(SUBMIT_NOT_DISPATCHED)
        if number in {"307", "308"}:
            case.tasks.save_task_event(child, action="submit_intent", result=dict(status="started", submission_uncertain=True))
        if number == "308":
            case.tasks.save_task_event(child, action="submit", result=dict(status="submitted", job_id=number, submission_uncertain=False))
    tools = case.server.build_tools("compute")
    reopened = call("project_tasks", **query, if_task_version=before["task_version"])
    plan = call("project_recover", project_root=root, task_id="job-203", new_task_id="explicit-branch",
                recovery_mode="final_geometry", execute=False)

    by_parent = {r["task_id"]: r["recovery_children"] for r in reopened["tasks"]}
    assert by_parent["job-202"]["status"] == "none_recorded"
    assert by_parent["job-204"]["status"] == "unknown"
    linked = by_parent["job-203"]
    assert linked["status"] == "review_existing" and not linked["live_state_verified"]
    assert {c["task_id"]: c["recorded_stage"] for c in linked["children"]} == {
        "child-301": "running", "child-302": "unknown", "child-305": "prepared",
        "child-306": "unknown", "child-307": "unknown", "child-308": "submitted",
    }
    children = {c["task_id"]: c for c in linked["children"]}
    assert children["child-305"]["next_action"] == "submit"
    assert children["child-308"]["job_ids"] == ["308"]
    for key in ("child-306", "child-307"):
        assert children[key]["next_action"] == "reconcile" and not children[key]["job_ids"]
    for view in ("summary", "results"):
        row = call("project_tasks", project_root=root, task_id="child-306", view=view)["task"]
        assert row["next_action"] == "reconcile" and row.get("submission_state") != "submit_ready"
    assert marker.read_bytes() == SUBMIT_NOT_DISPATCHED
    assert plan["status"] == "planned" and not plan["submission_performed"]
    assert plan["recovery_children"] == linked and not case.calls
    cards = call("list_tools", server="compute", detail="index", query="上次没收敛的这些 VASP\uff0c哪些现在值得续算\uff1f")
    assert any(c["name"] == "chem_compute_project_tasks" and "recovery_children" in c["description"]
               for c in cards["tools"])
    (case.project / "03_计算/job-203/CONTCAR").write_text("different geometry")
    changed = call("project_recover", project_root=root, task_id="job-203", new_task_id="job-203-new",
                   recovery_mode="final_geometry", execute=False)
    assert "recovery_local_geometry_changed:CONTCAR" in changed["blockers"]


def test_reference_review_keeps_inflight_work_out_of_missing_local_analyses(retained_case):
    case = retained_case
    case.tasks.save_task_event(case.arguments, action="status",
                               result=dict(status="running", job_id="123", scheduler_terminal_confirmed=False))
    pending = dict(case.arguments, task_id="other", remote_workdir="/validation/other")
    case.tasks.save_task_event(pending, action="submit_intent", result=dict(status="started", submission_uncertain=True))
    search = case.server.chem_compute_list_tools
    card = search(dict(query="哪些是已经算过且收全的裸面、气相、吸附结构\uff0c哪些还在跑\uff1f", detail="index"))["tools"][0]
    assert card["name"] == "chem_compute_project_tasks"
    spec, = search(dict(server="compute", tool=card["name"], detail="input"))["tools"]
    assert "reference_review_only" in spec["inputSchema"]["properties"]["fields"]["description"]
    tools = case.server.build_tools("compute")
    query = dict(project_root=str(case.project), engine="vasp", view="results", fields=["vasp_adsorption_run"], limit=1)
    rows = []
    for _ in range(2):
        page = case.server.invoke_mcp_tool("compute", card["name"], tools, query)["payload"]
        rows.extend(page["tasks"])
        query["cursor"] = page.get("next_cursor")
    assert {r["task_id"]: r["vasp_adsorption_run"]["status"] for r in rows} == {
        "retained-vasp": "monitor_first", "other": "reconcile_first",
    }
    assert all(not r["vasp_adsorption_run"]["live_state_verified"] for r in rows)
    assert next(r for r in rows if r["job_ids"])["vasp_adsorption_run"]["last_check_status"] == "running"
    # A failed refresh can retain a previous running observation.
    case.tasks.save_task_event(case.arguments, action="status", result=dict(
        status="unknown", job_ids=["123"], blockers=["remote_unreachable"], observed_at="2035-06-01T01:00:00Z",
    ))
    query = dict(project_root=str(case.project), task_id="retained-vasp", view="results", fields=["vasp_adsorption_run"])
    item = case.server.invoke_mcp_tool("compute", card["name"], tools, query)["payload"]["task"]
    assert item["vasp_adsorption_run"]["last_check_status"] == "unknown"
    assert item["vasp_adsorption_run"]["last_checked_at"] == "2035-06-01T01:00:00Z"
    assert item["next_action"] in {"monitor", "reconcile"}
    assert not case.calls


def test_local_import_reopens_adsorption_runs_without_using_generated_workdir(retained_case, monkeypatch):
    from datetime import datetime

    from packages.chem_compute_vasp.tests.test_adsorption_directory_series import _call, _inputs

    from chem_compute_ops import project_task_events

    case = retained_case
    monkeypatch.setattr(load_mcp_module("mcp_project_results"), "lifecycle_delegate_tool", case.real_delegate)
    tools = case.server.build_tools("compute")
    expected = _inputs(case.project)

    def invoke(action, **kwargs):
        reply = case.server.invoke_mcp_tool("compute", "chem_compute_project_" + action, tools,
                                            dict(project_root=str(case.project), **kwargs))
        assert reply["call_status"] == "ok", reply.get("error")
        return reply["payload"]

    window = {"start": "2035-06-01T00:00:00+08:00", "end": "2035-06-02T00:00:00+08:00"}
    stamp = int(datetime.fromisoformat(window["start"]).timestamp()) * 10**9
    monkeypatch.setattr(project_task_events, "time", SimpleNamespace(time_ns=lambda: stamp))
    roles = ("clean_slab", "isolated_adsorbate", "slab_adsorbate")
    for role in roles:
        result = invoke("analyze", engine="vasp", backend="local", task_id=role, execute=True,
                        vasp_output_dir=role)
        assert result["status"] == "ok", result.get("blockers")
        assert result["workdir"] != expected[role]["output_directory"]
    incomplete = case.project / "partial"
    incomplete.mkdir()
    (incomplete / "OUTCAR").write_bytes((case.project / "clean_slab/OUTCAR").read_bytes())
    invoke("analyze", engine="vasp", backend="local", task_id="partial", execute=True, vasp_output_dir="partial")

    stamp = int(datetime.fromisoformat(window["end"]).timestamp()) * 10**9
    invoke("analyze", engine="vasp", backend="local", task_id="today", execute=True, vasp_output_dir="partial")
    tools = case.server.build_tools("compute")
    question = "昨天导进来的那几个 VASP 任务\uff0c有哪些能拿来比吸附能\uff0c哪些要补文件\uff1f"
    search = case.server.chem_compute_list_tools
    card = search(dict(query=question, detail="index"))["tools"][0]
    assert card["name"] == "chem_compute_project_tasks"
    assert "vasp_adsorption_run" in card["description"]
    spec, = search(dict(server="compute", tool=card["name"], detail="input"))["tools"]
    properties = spec["inputSchema"]["properties"]
    assert "vasp_adsorption_run" in properties["result_window"]["description"]
    assert "vasp_real_adsorption_qualify" in properties["fields"]["description"]
    dated = dict(view="results", result_window=window, limit=2)
    first = invoke("tasks", **dated)
    events = first["tasks"] + invoke("tasks", **dated, cursor=first["next_cursor"])["tasks"]
    refs = {r["task_id"]: r["task_record_ref"] for r in events
            if r["engine"] == "vasp" and r["output_origin"] == "local_import"}
    assert set(refs) == {*roles, "partial"}
    hint = invoke("tasks", view="results", task_id=roles[0], fields=["vasp_evidence"])["task"]
    field = hint["vasp_evidence"]["directory_check_field"]
    query = dict(view="results", task_ids=list(refs), fields=[field, "metrics", "task_record_ref"])
    page = invoke("tasks", **query)
    assert len(page["tasks"]) == 4
    args = dict(expected, isolated_reference_units=2)
    for row in page["tasks"]:
        role = row["task_id"]
        evidence = row["vasp_adsorption_run"]
        assert row["task_record_ref"] == refs[role]
        if role == "partial":
            assert evidence == {"status": "incomplete_import", "missing_or_empty": ["vasprun.xml", "CONTCAR"]}
            continue
        assert evidence["status"] == "files_match_at_lookup", evidence
        assert row["metrics"]["diagnostic_summary"]["outcar_completed"]
        assert not row["can_promote_to_success"]
        run = evidence["run"]
        assert "execution_evidence_ref" not in run
        assert run["output_directory"] == expected[role]["output_directory"]
        # The independent fixture supplies reference roles and execution evidence.
        args[role] = dict(run, expected_atom_count=expected[role]["expected_atom_count"],
                          execution_evidence_ref=expected[role]["execution_evidence_ref"])
    assert _call(args)["report"]["adsorption_energy_ev"] == pytest.approx(-0.8)
    # A coherent replacement after lookup still passes energy cross-checks.
    # Only an independent analysis can use it, never the old project pins.
    path = case.project / "clean_slab/OUTCAR"
    xml = path.with_name("vasprun.xml")
    for role in roles:
        assert args[role]["expected_output_sha256"] == {
            name: hashlib.sha256((case.project / role / name).read_bytes()).hexdigest()
            for name in ("OUTCAR", "vasprun.xml")
        }
    for source in (path, xml):
        source.write_bytes(source.read_bytes().replace(b"-10.", b"-12."))
    report = _call(args)["report"]
    assert report["adsorption_energy_ev"] is None and report["energy_terms_ev"]["clean_slab"] == -12
    assert {"clean_slab:outcar_hash_mismatch", "clean_slab:vasprun_xml_hash_mismatch"} <= set(report["blockers"])
    manual = _call(dict(expected, isolated_reference_units=2))
    assert manual["report"]["adsorption_energy_ev"] == pytest.approx(1.2)
    covered = dict(args["slab_adsorbate"], isolated_reference_units=2, adsorbed_faces=1)
    series = dict(args, periodic_boundary_flags=[True, True, False], slab_adsorbate=[covered])
    del series["isolated_reference_units"]
    covered_xml = case.project / "slab_adsorbate/vasprun.xml"
    covered_xml.write_bytes(covered_xml.read_bytes() + b"\n")
    [row] = _call(series)["rows"]
    assert "slab_adsorbate:vasprun_xml_hash_mismatch" in row["blockers"]
    assert "adsorption_energy_ev" not in row
    covered_xml.write_bytes(covered_xml.read_bytes()[:-1])
    changed = invoke("tasks", **query, if_task_version=page["task_version"])
    checks = {row["task_id"]: row["vasp_adsorption_run"] for row in changed["tasks"]}
    assert checks["clean_slab"] == {"status": "recheck_import"}
    assert "run" in checks["slab_adsorbate"]


def test_reopened_child_distinguishes_analysis_from_assessment(retained_case, monkeypatch):
    case = retained_case
    save = case.tasks.save_task_event
    save(case.arguments, action="status", result=dict(status="failed", job_ids=["123"], scheduler_terminal_confirmed=True))
    parent = case.tasks.latest_task(case.arguments)
    child = dict(case.arguments, task_id="retry", remote_workdir="/validation/retry", local_dir="03_计算/retry", workdir="03_计算/retry")
    lineage = dict(parent_task_id=parent["task_id"], parent_calculation_id=parent["calculation_id"], recovery_mode="original")
    save(child, action="recover_inputs", result=dict(status="prepared", lineage=lineage))
    save(child, action="submit", result=dict(status="submitted", job_id="456"))
    save(child, action="status", result=dict(status="completed", job_ids=["456"], scheduler_terminal_confirmed=True))
    tools = case.server.build_tools("compute")

    def invoke(tool, arguments):
        reply = case.server.invoke_mcp_tool("compute", tool, tools, arguments)
        assert reply["call_status"] == "ok", reply.get("error")
        return reply["payload"]

    def reopen():
        query = dict(project_root=str(case.project), view="results")
        row = invoke("chem_compute_project_tasks", dict(query, task_id=parent["task_id"], fields=["recovery_children"]))["task"]
        link, = row["recovery_children"]["children"]
        saved = invoke("chem_compute_project_tasks", dict(query, task_id=link["task_id"],
                       fields=["next_call", "analysis_status", "assessment_status", "metrics"]))["task"]
        assert link["job_ids"] == ["456"]
        for key in ("analysis_status", "assessment_status", "next_action"):
            assert link[key] == saved[key]
        return saved

    (case.project / "03_计算/retry").mkdir(parents=True, exist_ok=True)
    collected = invoke("chem_compute_project_collect", child)
    assert collected["status"] == "collected", collected.get("blockers")
    raw = reopen()
    assert raw["analysis_status"] == "unavailable" and raw["next_action"] == "analyze"
    monkeypatch.setattr(load_mcp_module("mcp_project_results"), "lifecycle_delegate_tool", case.real_delegate)
    assert invoke(**raw["next_call"])["status"] == "ok"
    tools = case.server.build_tools("compute")
    before = case.tasks.latest_task(child)
    parsed = reopen()
    assert parsed["analysis_status"] == "recorded" and parsed["assessment_status"] == "not_evaluated"
    assert parsed["metrics"]["energy_ev"] == -12.3456 and parsed["next_action"] == "review"
    assert parsed["next_call"]["tool"] == "chem_compute_project_vasp_assess"
    assert case.tasks.latest_task(child) == before and case.calls.count("transfer") == 1


def test_same_name_retries_found_from_project_question(retained_case):
    from chem_compute_ops.project_task_store import collection_allocation_digest

    case = retained_case
    keys = {}

    def record(task, job, status, parent=None):
        key = dict(case.arguments, task_id=task, remote_root="/calc", remote_workdir=f"/calc/{task}/sample")
        keys[task] = key
        if parent:
            source = case.tasks.latest_task(keys[parent])
            lineage = dict(parent_task_id=parent, parent_calculation_id=source["calculation_id"],
                           parent_allocation_sha256=collection_allocation_digest(source), recovery_mode="original")
            case.tasks.save_task_event(key, action="recover_inputs", result=dict(status="prepared", lineage=lineage))
        case.tasks.save_task_event(key, action="submit", result=dict(status="submitted", job_id=job))
        case.tasks.save_task_event(key, action="status", result=dict(
            status=status, job_ids=[job], scheduler_terminal_confirmed=status in {"failed", "completed"},
        ))

    record("first", "501", "failed")
    record("second", "502", "failed")
    record("third", "503", "failed")
    record("retry-a", "504", "completed", "first")
    record("retry-b", "505", "running", "second")
    record("independent", "506", "completed")
    before = {k: case.tasks.latest_task(key)["event_id"] for k, key in keys.items()}
    tools = case.server.build_tools("compute")

    def invoke(name, **kwargs):
        response = case.server.invoke_mcp_tool("compute", name, tools, kwargs)
        assert response["call_status"] == "ok", response.get("error")
        return response["payload"]

    found = invoke("chem_compute_list_tools", query="只告诉我还有哪些要修、哪些不必重交\uff1f", detail="index")
    name = found["tools"][0]["name"]
    assert name == "chem_compute_project_tasks" and "next_call" not in found
    query = dict(project_root=str(case.project), view="results", limit=2, fields=["recovery_children", "task_record_ref"])
    rows = {}
    while True:
        page = invoke(name, **query)
        assert not page["live_state_verified"]
        rows.update({r["task_id"]: r for r in page["tasks"]})
        if not page.get("next_cursor"):
            break
        query["cursor"] = page["next_cursor"]
    assert keys.keys() <= rows.keys()
    for task, job, action in (("first", "504", "collect"), ("second", "505", "monitor")):
        child, = rows[task]["recovery_children"]["children"]
        assert child["binding"] == "allocation" and child["job_ids"] == [job]
        assert child["next_action"] == action
    assert rows["third"]["stage"] == "failed"
    assert rows["third"]["recovery_children"]["status"] == "none_recorded"
    follow = invoke("chem_compute_list_tools", query="从这几项里把需要修的那一项查清", detail="index")
    assert follow["tools"][0]["name"] == name
    assert "failure_diagnosis" in follow["tools"][0]["description"]

    def evidence(row):
        return invoke(name, project_root=str(case.project), view="full", record_ref=row["task_record_ref"],
                      fields=["failure_diagnosis", "scheduler_terminal_confirmed"])["task"]

    original = evidence(rows["third"])
    assert original["scheduler_terminal_confirmed"] and not original.get("failure_diagnosis")
    assert not case.calls and before == {k: case.tasks.latest_task(key)["event_id"] for k, key in keys.items()}

    from test_slurm_signal_evidence import diagnose

    directory = case.project / "fixture"
    directory.mkdir()
    (directory / "slurm-503.out").write_text("DAV: 1\nrank 0 KILLED BY SIGNAL: 11\n")
    issue = diagnose(directory, "503", transport_path=keys["third"]["remote_workdir"], target=case.arguments["target"])
    case.tasks.save_task_event(keys["third"], action="status", result=dict(
        status="failed", job_ids=["503"], scheduler_terminal_confirmed=True, failure_diagnosis=issue,
    ))
    current = invoke(name, project_root=str(case.project), view="results", task_id="third")["task"]
    saved = evidence(current)["failure_diagnosis"]
    assert saved["job_id"] == "503" and saved["scheduler_exit_code"] == "127:0"
    assert saved["phase"] == "electronic" and saved["first_observed_signal"] == 11
    assert current["next_action"] == "review" and not saved.get("root_cause_confirmed")
    assert evidence(rows["third"]) == original and not case.calls


def test_failed_task_read_only_restart_handoff(retained_case, monkeypatch):
    from _mcp_test_helpers import write_minimal_vasp_input_set
    from chem_compute_ops.project_execution import file_identity

    case = retained_case
    monkeypatch.setattr(load_mcp_module("project_vasp"), "mutation", lambda *_a, **_kw: pytest.fail("remote write"))
    tools = case.server.build_tools("compute")
    folder = case.project / "03_计算" / "relax"
    write_minimal_vasp_input_set(folder)
    key = dict(case.arguments, task_id="relax", task_family="relax", workdir=str(folder),
               local_dir=str(folder), remote_workdir="/validation/relax")
    save = case.tasks.save_task_event
    save(key, action="submit", result=dict(
        status="submitted", job_id="506", input_identity={
            k: file_identity(folder / k) for k in ("POSCAR", "INCAR", "POTCAR", "KPOINTS")
        },
    ))
    save(key, action="status", result=dict(status="failed", job_ids=["506"], scheduler_terminal_confirmed=True))

    def read():
        response = case.server.invoke_mcp_tool("compute", "chem_compute_project_tasks", tools, dict(
            project_root=str(case.project), task_id="relax", view="results", fields=["restart_review"],
        ))
        return response["payload"]["task"]["restart_review"]

    bare = read()
    assert bare["unbound_files"] == ["CONTCAR"] and "checkpoint_preview" not in bare
    final = (folder / "POSCAR").read_text() + "\n"
    (folder / "CONTCAR").write_text(final)
    (folder / "CHGCAR").write_text(final + "\n1 1 1\n1.0\n")
    (folder / "WAVECAR").write_bytes(b"short")
    save(key, action="collect", result=dict(
        status="collected", job_id="506", output_origin="collected",
        output_identity={k: file_identity(folder / k) for k in ("CONTCAR", "CHGCAR", "WAVECAR")},
    ))
    parent = case.tasks.latest_task(key)
    review = read()
    call = review["next_call"]
    assert not call["arguments"]["execute"]
    plan = case.server.invoke_mcp_tool("compute", call["tool"], tools, call["arguments"])["payload"]
    assert plan["source_review"]["status"] == "local_geometry_checked" and not Path(plan["workdir"]).exists()
    restart = case.server.chem_compute_call_tool(review["checkpoint_preview"])["result"]
    checks = restart["recovery_evidence"]["electronic_checkpoints"]
    assert checks["CHGCAR"]["sha256"] == review["expected_checkpoint_sha256"]["CHGCAR"]
    assert checks["WAVECAR"]["reason"] == "wavecar_truncated"
    (folder / "CHGCAR").write_text("changed")
    assert "checkpoint_preview" not in read()
    assert case.tasks.latest_task(key) == parent and not case.calls
    save(dict(key, task_id="retry"), action="recover_inputs", result=dict(
        status="prepared", lineage=dict(parent_task_id="relax", parent_calculation_id=parent["calculation_id"],
                                       recovery_mode="original"),
    ))
    linked = read()
    assert linked["status"] == "check_recoveries_first"
    assert "next_call" not in linked and "checkpoint_preview" not in linked


def test_failed_relaxation_without_transfer_manifest(retained_case):
    from chem_compute_ops.project_execution import file_identity

    case = retained_case
    folder = case.project / "03_计算" / "old"
    folder.mkdir(parents=True)
    key = dict(case.arguments, task_id="old", task_family="relax", workdir=str(folder),
               local_dir=str(folder), remote_workdir="/validation/old")
    save = case.tasks.save_task_event
    save(key, action="submit", result=dict(status="submitted", job_id="503"))
    save(key, action="status", result=dict(status="failed", job_ids=["503"], scheduler_terminal_confirmed=True))
    out = folder / "OUTCAR"
    out.write_text("electronic not converged")
    save(key, action="collect", result=dict(status="collected", job_id="503", output_origin="collected",
                                           output_identity={"OUTCAR": file_identity(out)}))
    before = case.tasks.latest_task(key)
    tools = case.server.build_tools("compute")
    index = case.server.chem_compute_list_tools(dict(query="作业号503\uff0c只看已取回材料还缺什么", detail="index"))
    call = index["next_call"]

    def read(**extra):
        result = case.server.invoke_mcp_tool("compute", call["tool"], tools, {**call["arguments"], **extra})
        row, = result["payload"]["tasks"]
        return row

    fields = read()["review"]["collection"]["inspect_fields"]
    repair = read(fields=fields)["collection_repair"]
    assert repair["absent_in_workdir"] == ["CONTCAR"] and repair["local_files"]["OUTCAR"] == "matches_digest"
    assert "preview" not in repair and not repair["source_rechecked"]
    (folder / "CONTCAR").write_text("unbound")
    out.write_text("user edit")
    repair = read(fields=fields)["collection_repair"]
    assert not repair["absent_in_workdir"] and "preview" not in repair
    assert repair["local_files"] == {"OUTCAR": "changed", "CONTCAR": "present_without_digest"}
    assert out.read_text() == "user edit" and (folder / "CONTCAR").read_text() == "unbound"
    assert not case.calls and case.tasks.latest_task(key) == before


def test_repair_review_does_not_analyze_missing_local_copy(retained_case):
    case = retained_case
    case.tasks.save_task_event(case.arguments, action="status", result=dict(
        status="completed", job_ids=["123"], scheduler_terminal_confirmed=True,
    ))
    assert case.server.chem_compute_project_collect(case.arguments)["status"] == "collected"
    before = case.tasks.latest_task(case.arguments)
    case.calls.clear()
    tools = case.server.build_tools("compute")

    def read(**extra):
        request = dict(project_root=str(case.project), view="results", job_ids=["123"],
                       fields=["collection_repair", "next_call", "review.collection"])
        return case.server.invoke_mcp_tool(
            "compute", "chem_compute_project_tasks", tools, {**request, **extra},
        )["payload"]

    first = read()
    original, = first["tasks"]
    assert original["next_action"] == "analyze" and not original["collection_repair"]["local_metadata_gaps"]
    moved = case.file.rename(case.file.with_name("saved"))
    row, = read(if_task_version=first["task_version"])["tasks"]
    assert row["collection_repair"]["local_metadata_gaps"] == {"OUTCAR": "missing"}
    assert row["stage"] == "collected" and row["next_action"] == "review" and "next_call" not in row
    assert row["review"] == original["review"] and not row["source_rechecked"]
    case.file.write_bytes(b"edit")
    edited, = read()["tasks"]
    assert edited["collection_repair"]["local_metadata_gaps"] == {"OUTCAR": "size_changed"}
    assert edited["next_action"] == "review" and "next_call" not in edited
    case.file.write_bytes(moved.read_bytes())
    assert read(if_task_version=first["task_version"])["not_modified"]
    assert case.tasks.latest_task(case.arguments) == before and not case.calls


def test_repair_digest_review_is_explicit_and_task_scoped(retained_case, monkeypatch):
    from chem_compute_ops import output_identity

    case = retained_case
    keys = []
    for task in ("first", "second"):
        key = dict(case.arguments, task_id=task, local_dir="03_计算/" + task, remote_workdir="/validation/" + task)
        keys.append(key)
        case.tasks.save_task_event(key, action="submit", result=dict(status="submitted", job_id="981"))
        case.tasks.save_task_event(key, action="status", result=dict(
            status="completed", job_ids=["981"], scheduler_terminal_confirmed=True,
        ))
        assert case.server.chem_compute_project_collect(key)["status"] == "collected"
    before = [case.tasks.latest_task(key) for key in keys]
    case.calls.clear()
    tools = case.server.build_tools("compute")
    hashed = []
    original = output_identity.collected_file_identity

    def observe(collection, **kwargs):
        hashed.append(collection["local_dir"])
        return original(collection, **kwargs)

    monkeypatch.setattr(output_identity, "collected_file_identity", observe)

    def query(**kw):
        return case.server.invoke_mcp_tool(
            "compute", "chem_compute_project_tasks", tools,
            dict(project_root=str(case.project), view="results", **kw),
        )["payload"]

    choices = query(job_ids=["981"])
    assert choices["ambiguous_job_ids"] == ["981"] and not choices["tasks"]
    ids = [match["task_id"] for match in choices["job_matches"]["981"]]
    assert set(ids) == {"first", "second"}

    def read(field="collection_repair.local_files"):
        rows = query(task_ids=ids, fields=[field, "next_call"])["tasks"]
        return {row["task_id"]: row for row in rows}

    path = case.project / keys[0]["local_dir"] / "OUTCAR"
    saved = path.read_bytes()
    path.write_bytes(saved.replace(b"12.3456", b"15.3456"))
    hint = read("collection_repair")["first"]["collection_repair"]
    assert not hint["local_metadata_gaps"] and "local_files" not in hint and not hashed
    rows = read()
    assert rows["first"]["collection_repair"]["local_files"] == {"OUTCAR": "changed"}
    assert rows["first"]["next_action"] == "review" and "next_call" not in rows["first"]
    assert rows["second"]["collection_repair"]["local_files"] == {"OUTCAR": "matches_digest"}
    assert rows["second"]["next_action"] == "analyze"
    assert len(hashed) == 2 and path.read_bytes() != saved
    path.unlink()
    assert read()["first"]["collection_repair"]["local_files"] == {"OUTCAR": "missing"}
    path.symlink_to(case.project / keys[1]["local_dir"] / "OUTCAR")
    assert read()["first"]["collection_repair"]["local_files"] == {"OUTCAR": "unverified"}
    path.unlink()
    path.write_bytes(saved)
    assert read()["first"]["next_action"] == "analyze"
    assert [case.tasks.latest_task(key) for key in keys] == before and not case.calls

    # A historical analysis remains readable, but cannot authorize assessing the replacement.
    case.tasks.save_task_event(keys[0], action="analyze", result=dict(
        status="ok", task_id="first", analysis_result={"energy_ev": -12.3456}, parser_contract="fixture",
        output_origin="collected", output_identity=before[0]["output_identity"],
    ))
    analyzed = case.tasks.latest_task(keys[0])
    path.write_bytes(saved.replace(b"12.3456", b"15.3456"))
    row, = query(task_ids=["first"], fields=["collection_repair.local_files", "metrics", "next_call"])["tasks"]
    assert row["metrics"]["energy_ev"] == -12.3456 and row["collection_repair"]["warnings"]
    assert row["next_action"] == "review" and "next_call" not in row and not row["source_rechecked"]
    assert case.tasks.latest_task(keys[0]) == analyzed and not case.calls


def test_moved_collection_review_is_read_only_and_event_bound(retained_case, monkeypatch):
    from chem_compute_ops import output_identity, project_task_store

    case = retained_case
    tools = case.server.build_tools("compute")

    def query(**kw):
        return case.server.invoke_mcp_tool(
            "compute", "chem_compute_project_tasks", tools,
            dict(project_root=str(case.project), view="results", **kw),
        )["payload"]

    fields = ["collection_repair", "collection_repair.local_files"]
    candidate = dict(collection_copy_dir="organized/run", fields=fields)
    key = case.arguments
    prior, = query(job_ids=["123"], fields=["task_record_ref"])["tasks"]
    old = prior["task_record_ref"]
    assert "candidate" not in query(record_ref=old, **candidate)["task"]["collection_repair"]
    case.tasks.save_task_event(key, action="status", result=dict(
        status="completed", job_ids=["123"], scheduler_terminal_confirmed=True,
    ))
    assert case.server.chem_compute_project_collect(key)["status"] == "collected"
    row, = query(job_ids=["123"], fields=["task_record_ref"])["tasks"]
    ref = row["task_record_ref"]
    case.tasks.save_task_event(dict(key, task_id="other"), action="submit", result=dict(status="submitted", job_id="123"))
    before = case.tasks.latest_task(key)
    case.calls.clear()
    assert query(job_ids=["123"])["ambiguous_job_ids"] == ["123"]
    assert query(job_ids=["123"], **candidate)["status"] == "blocked"
    assert query(record_ref=old, **candidate)["status"] == "blocked"
    assert query(record_ref=ref, collection_copy_dir="organized/run", fields=fields[:1])["status"] == "blocked"

    moved = case.project / "organized/run"
    moved.parent.mkdir()
    case.file.parent.rename(moved)
    path = moved / "OUTCAR"
    saved = path.read_bytes()
    hashed = []
    original = output_identity.collected_file_identity

    def observe(collection, **kwargs):
        hashed.append(collection["local_dir"])
        return original(collection, **kwargs)

    monkeypatch.setattr(output_identity, "collected_file_identity", observe)

    def review(directory="organized/run"):
        return query(record_ref=ref, collection_copy_dir=directory, fields=fields)["task"]["collection_repair"]

    (case.project / "alias").symlink_to(moved, target_is_directory=True)
    for directory in ("../run", "/run", str(moved), "alias", "organized/../organized/run"):
        assert review(directory)["candidate"]["status"] == "directory_unverified"
    assert not hashed
    repair = review()
    assert repair["local_files"] == {"OUTCAR": "missing"}
    assert repair["preview"]["arguments"]["local_dir"] == key["local_dir"]
    assert repair["candidate"]["status"] == "matches_manifest" and "preview" not in repair["candidate"]
    assert hashed == ["organized/run"]
    path.write_bytes(saved.replace(b"12.3456", b"15.3456"))
    assert review()["candidate"]["files"] == {"OUTCAR": "changed"}
    path.rename(moved / "saved")
    assert review()["candidate"]["files"] == {"OUTCAR": "missing"}
    path.symlink_to(moved / "saved")
    assert review()["candidate"]["files"] == {"OUTCAR": "unverified"}
    assert hashed == ["organized/run"] * 2

    path.unlink()
    path.write_bytes(saved)
    case.file.parent.mkdir()
    case.file.write_bytes(saved)
    monkeypatch.setattr(project_task_store, "_COLLECTION_REVIEW_BYTES", len(saved))
    repair = review()
    assert repair["local_files"] == {"OUTCAR": "matches_digest"} and "preview" not in repair
    assert repair["candidate"]["files"] == {"OUTCAR": "unverified"}
    assert hashed == ["organized/run", "organized/run", key["local_dir"]]
    assert case.tasks.latest_task(key) == before and not case.calls
