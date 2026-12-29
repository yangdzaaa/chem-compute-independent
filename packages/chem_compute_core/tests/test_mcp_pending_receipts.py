"""Business evidence is independent of successful transport and scientific qualification."""
import json

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from test_mcp_router_protocol_limits import CALL, SKILL, _domain
from test_mcp_router_protocol_limits import client as client


@pytest.mark.parametrize(("payload", "expected"), [
    ({"status": "REVIEW"}, "partial"),
    ({"status": " review "}, "partial"),
    ({"gate_status": "REVIEW"}, "partial"),
    ({"gate": {"status": "REVIEW"}}, "partial"),
    ({"call_status": "ok", "gate_status": "REVIEW"}, "partial"),
    ({"call_status": "error", "gate_status": "REVIEW"}, "failed"),
    ({"status": "unavailable", "reason": "scheduler_accounting_unavailable"}, "partial"),
    ({"status": "ok", "action": "submit", "target_result_status": "REVIEW"}, "partial"),
    ({"status": "REVIEW", "action": "submit", "target_result_status": "failed_after_submit"}, "failed"),
    ({"status": "BLOCK", "target_result_status": "REVIEW"}, "blocked"),
    ({"status": "cancelled", "action": "cancel"}, "ok"),
    ({"status": "ok", "tools": [], "unavailable_servers": ["optional"]}, "ok"),
    ({"status": "planned", "execution_performed": False}, "ok"),
    ({"status": "PASS", "scientific_gate_status": "unknown", "publication_ready": False}, "ok"),
    ({"status": "ok", "gate_status": "REVIEW", "risk": "REVIEW"}, "ok"),
    ({"status": "ok", "progress_status": "unavailable", "scheduler_state": "RUNNING"}, "ok"),
    ({"status": "ok", "result": {"status": "unavailable", "reason": "optional_metric"}}, "ok"),
    ({"status": "ok", "action": "status", "job_summary": {"state": "FAILED"}}, "ok"),
    ({"status": "unknown"}, "unknown"),
])
def test_only_the_requested_operation_sets_the_business_status(payload, expected):
    assert load_mcp_module("mcp_results").mcp_business_result_status(payload) == expected


def test_inventory_warning_is_visible_and_recoverable_through_stdio(client):
    example = skill_example(SKILL, "method_advisor_missing_evidence", case="unspecified-requirements",
                            reference="methods.md")
    audit = _domain(client, example["server"], example["tool"])
    assert example["arguments"] == {} and example["fields"] == ["missing"]
    unselected = {k: v for k, v in example.items() if k != "fields"}
    for args in (example, unselected, dict(unselected, text_mode="full")):
        result, text = client(CALL, args, with_text=True)
        assert result["call_status"] == "ok" and result["handler_executed"] and result["error"] is None
        for layer in (result, text):
            assert layer["result_status"] == layer["status"] == "partial"
            assert layer["call_status"] == "ok"
            assert layer["result"]["status"] == "REVIEW"
            assert layer["result"]["warnings"] == ["required_refs_unspecified"]
        evidence = result["result"]
        assert not evidence["missing"] and evidence["scientific_gate_status"] == "unknown"
        assert not evidence["publication_ready"] and not result["can_promote_to_success"]
    missing = audit({"required_refs": ["geo"]}, fields=["missing"])
    assert missing["result_status"] == "blocked" and missing["result"]["missing"] == ["geo"]
    _, text = client(CALL, dict(example, arguments={"required_refs": ["geo"]}), with_text=True)
    assert text["result_status"] == "blocked" and text["result"]["missing"] == ["geo"]
    inventory = audit({"required_refs": ["geo"], "evidence_refs": ["geo"]})
    assert inventory["result_status"] == "ok" and inventory["result"]["status"] == "PASS"
    assert inventory["result"]["scientific_gate_status"] == "unknown"
    assert not inventory["can_promote_to_success"] and not inventory["result"]["publication_ready"]


def test_cost_review_keeps_missing_inputs_when_score_is_selected(client, tmp_path):
    audit = _domain(client, "vasp", "vasp_cost_queue_strategy")
    args = {"backend": "local", "workdir": str(tmp_path)}
    pending = audit(args, fields=["cost_score"])
    assert pending["call_status"] == "ok" and pending["result_status"] == "partial"
    assert pending["result"]["missing_inputs"] == ["POSCAR", "KPOINTS"]
    assert pending["result"]["cost_score"] is None
    recovered = audit(dict(args, atom_count=4, kpoints_mesh=[2, 2, 1]), fields=["cost_score"])
    assert recovered["result_status"] == "ok" and recovered["result"]["cost_score"] > 0
    assert not recovered["can_promote_to_success"]


def test_local_profile_requires_configuration_but_not_a_live_site_probe(tmp_path):
    case = skill_example(SKILL, "remote_cluster_profile", case="offline-site-binding", reference="methods.md")
    home = tmp_path / "home"
    home.mkdir()
    env = {
        "HOME": str(home), "USERPROFILE": str(home), "PATH": str(home), "CODEX_HOME": str(home / ".codex"),
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_AUTHORITY_DB": "", "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "", "CHEM_COMPUTE_COMMAND_SSH": "",
        "CHEM_REMOTE_SSH_TARGET": "", "CHEM_REMOTE_PROJECT_ROOT": "", "CHEM_REMOTE_PROJECT_ROOTS": "",
    }
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server, client_name="codex")
        short = call_mcp_tool(server, CALL, case, 2)
        assert short["result_status"] == "blocked" and short["result"]["required_configuration"]
        missing = call_mcp_tool(server, CALL, dict(case, text_mode="full"), 3)
        assert missing["call_status"] == "ok" and missing["result_status"] == "blocked"
        assert missing["result"]["status"] == "needs_configuration"
        assert missing["result"]["required_configuration"] and missing["result"]["remote_root"] is None
        assert missing["result"]["configuration_error"] is None
        params = dict(case["arguments"], remote_root="/fixture/offline")
        read = call_mcp_tool(server, CALL, dict(case, arguments=params, text_mode="full"), 4)
        assert read["result_status"] == "ok" and read["result"]["remote_root"] == params["remote_root"]
        assert read["result"]["evidence"] == "unverified" and not read["result"]["live_probe_performed"]


@pytest.mark.parametrize("executable", [True, False])
def test_profile_reports_unusable_transport_without_running_the_client(tmp_path, executable):
    case = skill_example(SKILL, "remote_cluster_profile", case="offline-site-binding", reference="methods.md")
    case["arguments"]["remote_root"] = "/fixture/offline"
    fake = tmp_path / "private-client"
    fake.write_text("not an OpenSSH client")
    if executable:
        fake.chmod(0o700)
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_COMMAND_SSH": str(fake), "CHEM_REMOTE_PROJECT_ROOTS": "", "CHEM_REMOTE_PROJECT_ROOT": "",
    }
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server, client_name="codex")
        read = call_mcp_tool(server, CALL, case, 2)
        assert read["call_status"] == "ok" and read["result_status"] == "blocked", read.get("error")
        outcome = read["result"]
        assert outcome["status"] == "needs_configuration" and outcome["configuration_error"] == "invalid_transport_profile"
        assert "CHEM_COMPUTE_COMMAND_SSH" in str(outcome["required_configuration"])
        assert not outcome["live_probe_performed"] and "runner_transport_profile" not in outcome
        assert "private-client" not in json.dumps(outcome)


def test_unavailable_phonon_input_keeps_reason_and_qualification(client, tmp_path):
    case = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_phonon",
                         case="phonon_qha", reference="workflows.md")
    args = case["arguments"]
    args["workdir"] = str(tmp_path)
    args["qha"]["temperatures_k"] = [0, 600, 300]
    audit = _domain(lambda name, data: client(name, data, with_text=name == CALL), case["server"], case["tool"])
    reply, text = audit(args, fields=["equilibrium_volume_angstrom3"])
    for response in (reply, text):
        assert response["call_status"] == "ok" and response["result_status"] == "partial"
        result = response["result"]
        assert result["status"] == "unavailable" and result["reason"]
        assert result["scientific_qualification_status"] == "not_evaluated"
        assert "equilibrium_volume_angstrom3" not in result


def test_unverified_control_is_not_lost_in_fields_or_cached_result(client):
    case = skill_example("chem-reaction-kinetics", "reaction_profile_missing_nodes", case="path-evidence")
    audit = _domain(client, case["server"], case["tool"])
    args = case["arguments"]
    args["nodes"].append({"label": "C"})
    first = audit(args, fields=["missing"])
    assert first["result_status"] == "partial"
    assert first["result"]["hypotheses"][0]["unverified_nodes"] == ["C"]
    assert first["result"]["mechanism"] == "not_evaluated"
    args["hypotheses"] = [dict(args["hypotheses"][0], name=f"path-{i}") for i in range(24)]
    large = audit(args, fields=["missing"])
    assert large["result_status"] == "partial" and large["result"]["status"] == "REVIEW"
    assert large["result"]["mechanism_evidence"] == "insufficient_evidence"
    selection = dict(large["delivery"]["next_call"]["arguments"], result_path=["result"], fields=["missing"])
    for _ in range(2):
        read, text = client(CALL, selection, with_text=True)
        assert read["result_status"] == "ok" and read["result"]["source_status"] == "partial"
        assert text["result_status"] == "ok" and text["result"]["source_status"] == "partial"
        assert text["result"]["can_promote_to_success"] is False
        evidence = read["result"]["value"]["data"]
        assert evidence["mechanism"] == "not_evaluated" and evidence["missing"] == []
        assert evidence["unverified_evidence"] == {"C": [f"path-{i}" for i in range(24)]}
        assert not evidence["can_promote_to_success"]
    first_page, text = client(CALL, large["delivery"]["next_call"]["arguments"], with_text=True)
    assert first_page["result"]["next_call"]["arguments"]["result_offset"] > 0
    assert text["result"]["source_status"] == "partial"


@pytest.mark.parametrize("accepted", [True, False])
def test_cancel_receipt_is_not_terminal_even_if_command_was_accepted(tmp_path, monkeypatch, accepted):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    gaussian = load_mcp_module("mcp_gaussian_observation")
    monkeypatch.setattr(gaussian, "remote_scheduler",
                        lambda _: {"status": "completed", "exit_code": 0} if accepted else None)
    payload = gaussian.remote_cancel_own_gaussian_job({"job_id": "123", "remote_workdir": "/test/work"})
    assert payload["status"] == ("cancel_requested" if accepted else "cancel_unconfirmed")
    results = load_mcp_module("mcp_results")
    assert results.mcp_business_result_status(payload) == "partial"
    assert payload["scheduler_terminal_confirmed"] is False and payload["retry_permitted"] is False
    assert payload["next_action"] == "reconcile"
    delivery = load_mcp_module("mcp_delivery")
    tool = "remote_cancel_own_gaussian_job"
    envelope = results.mcp_invocation_envelope({
        "requested_tool": tool, "canonical_tool": tool, "compatibility_alias_used": False,
        "handler_executed": True, "call_status": "ok", "result_status": results.mcp_business_result_status(payload),
        "payload": dict(payload, execution=dict(payload["execution"], stdout="x" * 30000)), "error": None,
    }, server="remote-cluster")
    compact = delivery.bounded_reply(results.mcp_success_call_result(envelope))
    for item in (compact.structuredContent, json.loads(compact.content[0].text)):
        assert item["result_status"] == "partial" and item["call_status"] == "ok"
        result = item["result"]
        assert result["status"] == payload["status"] and result["job_id"] == "123"
        assert result["next_action"] == "reconcile" and result["scheduler_terminal_confirmed"] is False
        assert result["retry_permitted"] is False
    ref = compact.structuredContent["delivery"]["next_call"]["arguments"]
    read = delivery.read_result(dict(ref, result_path=["result"], fields=["status"]))
    assert read["source_status"] == "partial"
    selected = read["value"]["data"]
    assert selected["job_id"] == "123" and selected["scheduler_terminal_confirmed"] is False
    assert selected["remote_scheduler_mutation_executed"] == payload["remote_scheduler_mutation_executed"]


def test_compact_project_observation_keeps_the_origin_of_unavailable_accounting():
    results = load_mcp_module("mcp_results")
    receipt = dict(contract_version=results.PROJECT_FACADE_CONTRACT_VERSION, execution_mode="assist",
                   engine="vasp", action="status", status="REVIEW", task_id="one",
                   job_summary={"state": "RUNNING"}, scheduler_terminal_confirmed=False,
                   status_evidence_blockers=["scheduler_accounting_unavailable"],
                   details={"scheduler": {"result": {"accounting_unavailable": True, "queue": "x" * 30000}},
                            "status_evidence_complete": False, "monitoring_evidence_status": "REVIEW",
                            "failure_diagnosis": {"root_cause_confirmed": False, "stderr_tail": "x" * 30000}})
    for full in (False, True):
        rendered = results.mcp_success_call_result(receipt, full_receipt=full)
        short = rendered.structuredContent
        assert short["status_evidence_blockers"] == receipt["status_evidence_blockers"]
        assert short["job_summary"] == {"state": "RUNNING"} and not short["scheduler_terminal_confirmed"]
        assert short["details"]["status_evidence_complete"] is False
        assert short["details"]["monitoring_evidence_status"] == "REVIEW"
        if full:
            assert short["details"] == receipt["details"]
        else:
            assert short["failure_diagnosis"] == {"root_cause_confirmed": False}
            assert len(rendered.content[0].text.encode()) < 1024
        assert json.loads(rendered.content[0].text) == short


def test_text_receipt_keeps_no_retry_controls_when_submission_is_unconfirmed(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    controls = load_mcp_module("mcp_gaussian_submission")._unconfirmed_receipt()
    for size in (2000, 30000):
        payload = dict(status="REVIEW", job_id=None, diagnostics="x" * size, **controls)
        for receipt in (payload, dict(status="partial", result_status="partial", call_status="ok", result=payload)):
            short = delivery.bounded_reply(results.mcp_success_call_result(receipt))
            text = json.loads(short.content[0].text)
            projected = text.get("result", text)
            assert projected["submission_uncertain"] is True and projected["resubmission_permitted"] is False
            assert projected["blockers"] == controls["blockers"]
            assert projected["next_step"] == controls["next_step"]


def test_pending_row_keeps_diagnostic_next_to_its_id_and_never_reuses_a_body(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    row = {"id": "pending", "status": "partial", "handler_executed": True, "result_status": "partial",
           "result": {"status": "REVIEW", "warnings": ["inspect_inputs"], "rows": "x" * 30000,
                      "scientific_gate_status": "unknown", "publication_ready": False, "missing": []}}
    batch = {"status": "partial", "result_status": "partial", "call_status": "ok",
             "contract_version": "chem.mcp.invocation.v1",
             "result": {"items": [row], "unsuccessful_ids": ["pending"]}}
    projected = results.project_local_batch_versions(batch, known={"pending": "old"}, binding="current",
                                                     project_roots={"pending": None})
    item, = projected["result"]["items"]
    assert item["result"] == row["result"] and "result_version" not in item
    raw = results.mcp_success_call_result(projected, summarize_local_read_text=True)
    assert json.loads(raw.content[0].text)["unsuccessful_items"] == [row]
    bounded = delivery.bounded_reply(raw)
    failure, = bounded.structuredContent["result"]["failure_previews"]["rows"]
    assert failure["id"] == row["id"] and failure["result_status"] == "partial"
    assert failure["warnings"] == ["inspect_inputs"]
    short = json.loads(bounded.content[0].text)
    assert short["result"]["failure_previews"]["rows"] == [failure]
    read = delivery.read_result(dict(bounded.structuredContent["delivery"]["next_call"]["arguments"],
                                     result_path=["result", "items"], fields=["result.missing"]))
    assert read["source_status"] == "partial"
    selected, = read["value"]["data"]
    assert selected["result"]["scientific_gate_status"] == "unknown"
    assert selected["result"]["publication_ready"] is False
    assert selected["result"]["warnings"] == ["inspect_inputs"]


def test_unresolved_body_is_not_versioned_as_a_success_even_with_an_old_envelope():
    results = load_mcp_module("mcp_results")
    pending = {"id": "old", "status": "ok", "handler_executed": True, "result": {"status": "REVIEW"}}
    payload = {"result": {"items": [pending]}}
    assert results.project_local_batch_versions(payload, known={}, binding="current",
                                                 project_roots={"old": None}) == payload


def test_diagnostic_preview_stays_bounded_and_recoverable(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    long_list = ["evidence-" + str(i) for i in range(100)]
    result = dict(status="REVIEW", publication_ready=False, scientific_gate_status="unknown",
                  warnings=["confirm_evidence"], reason="x" * 1480, failure_reason="y" * 1480,
                  next_action={"verify": long_list}, details="x" * 30000)
    for key in ("missing", "missing_inputs", "missing_evidence", "unverified_evidence", "node_inventory",
                "status_evidence_blockers", "blockers", "issues", "errors"):
        result[key] = long_list
    payload = dict(result, result=dict(result))
    bounded = delivery.bounded_reply(results.mcp_success_call_result(payload))
    assert len(bounded.model_dump_json(by_alias=True).encode()) <= delivery.WIRE_LIMIT
    receipt = bounded.structuredContent
    assert receipt["result"]["scientific_gate_status"] == "unknown"
    assert receipt["result"]["warnings"] == ["confirm_evidence"]
    read = delivery.read_result(dict(receipt["delivery"]["next_call"]["arguments"],
                                     result_path=["result", "unverified_evidence"]))
    assert read["value"] == long_list


def test_many_short_notes_do_not_duplicate_the_whole_result_in_text():
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    note = "check " * 40
    result = dict(status="REVIEW", job_id="123", scheduler_terminal_confirmed=False, retry_permitted=False,
                  next_action="reconcile", warnings=[note], blockers=[note], missing=[note],
                  missing_evidence=[note], unverified_evidence=[note], reason=note, failure_reason=note,
                  status_evidence_blockers=[note], missing_inputs=[note], can_promote_to_success=False)
    reply = delivery.bounded_reply(results.mcp_success_call_result(result))
    assert reply.structuredContent == result
    assert len(reply.content[0].text.encode()) <= 1600
    short = json.loads(reply.content[0].text)
    assert short["job_id"] == "123" and short["next_action"] == "reconcile"
    assert not short["retry_permitted"] and not short["scheduler_terminal_confirmed"]
    assert short["warnings"] == [note] and not short["can_promote_to_success"]
