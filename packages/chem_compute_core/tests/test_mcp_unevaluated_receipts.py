"""A measured value alone cannot complete a comparison or a fit."""

import hashlib
import json

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import skill_example
from test_mcp_router_protocol_limits import CALL, SKILL, _domain
from test_mcp_router_protocol_limits import client as client


def test_mixed_spin_inputs_keep_observations_without_ranking(client, tmp_path):
    tool = "vasp_soc_magnetism_check"
    args = skill_example("chem-vasp-real-compute-runbook", tool, case="paired_seeds")["arguments"]
    a, b = tmp_path / "up", tmp_path / "down"
    for i, root in enumerate((a, b)):
        root.mkdir()
        (root / "POSCAR").write_text(f"case {i}\n1\n5 0 0\n0 5 0\n0 0 5\nNi H\n1 1\nCartesian\n0 0 0\n0 0 1\n")
        (root / "INCAR").write_text(f"ISPIN = 2\nNSW = 0\nMAGMOM = {i} -1\n")
        (root / "KPOINTS").write_text("mesh\n0\nGamma\n1 1 1\n0 0 0\n")
        (root / "OUTCAR").write_text(
            "Iteration 1( 1)\nnumber of electron 2 magnetization 0.0\n"
            "aborting loop because EDIFF is reached\nmagnetization (x)\n1 0.5\n2 -0.5\n---\n"
            "TOTAL-FORCE\n---\n0 0 0 0 0 0\n0 0 1 0 0 0\n---\n"
            f"energy(sigma->0) = {-2 + i * 0.001}\nGeneral timing and accounting informations\n"
        )
    args["workdir"] = str(a)
    args["spin_comparison"]["other_workdirs"] = [str(b)]
    compare = _domain(lambda name, data: client(name, data, with_text=name == CALL), "vasp", tool)
    for options in ({}, {"fields": ["runs.energy_sigma0_ev"]}, {"text_mode": "full"}):
        full, text = compare(args, **options)
        assert full["handler_executed"] and full["error"] is None
        for reply in full, text:
            assert reply["call_status"] == "ok"
            assert reply["result_status"] == reply["status"] == "blocked"
            assert reply["result"]["status"] == "not_evaluated"
            assert reply["result"]["blockers"] == [
                "geometry_potentials_grid_or_incar_differ", "input_identity_incomplete"
            ]
            assert reply["result"]["attribution"] == "mixed_or_incomplete"
        rows = full["result"]["runs"]
        assert [r["energy_sigma0_ev"] for r in rows] == [-2, -1.999]
        assert all(r["unavailable_inputs"] == ["POTCAR"] and r["delta_energy_ev"] is None for r in rows)
        assert "input_sha256.POSCAR" in full["result"]["differences_in_run_order"]
        assert full["can_promote_to_success"] is False
    (b / "POSCAR").write_bytes((a / "POSCAR").read_bytes())
    for root in (a, b):
        (root / "POTCAR").write_text("fixture")
    good, _ = compare(args)
    assert good["result_status"] == "ok" and good["result"]["status"] == "compared"
    assert good["result"]["runs"][1]["delta_energy_ev"] == pytest.approx(0.001)


def test_root_readiness_is_distinct_from_empty_search(client, tmp_path):
    spec = skill_example(SKILL, "legacy_search", case="literal-legacy-flag", reference="methods.md")
    search = _domain(lambda name, data: client(name, data, with_text=name == CALL), spec["server"], spec["tool"])
    root = tmp_path / "sources"
    args = dict(spec["arguments"], roots=[str(root)])
    missing, short = search(args, fields=["results"])
    assert missing["result_status"] == "blocked" and missing["result"]["results"] == []
    assert short["result"]["status"] == "not_ready" and short["result"]["missing_roots"] == [str(root)]
    root.mkdir()
    empty, _ = search(args, fields=["results"])
    assert empty["result_status"] == "ok" and empty["result"]["results"] == []
    other = str(tmp_path / "absent")
    partial, short = search(dict(args, roots=[str(root), other]))
    assert partial["result_status"] == "partial" and short["result"]["missing_roots"] == [other]
    invalid = dict(server=spec["server"], tool=spec["tool"], batch=[dict(id="one", arguments=args)])
    refused, short = client(CALL, invalid, with_text=True)
    for reply in refused, short:
        assert not reply["handler_executed"] and reply["call_status"] == "error"
        assert reply["error"]["code"] == "invalid_local_batch" and not reply["error"]["retryable"]
    assert str(root) not in str(short)


def test_sparse_evaluation_reports_only_requested_layer_gaps(client, tmp_path):
    tool = "ml_train_evaluate_predictions"
    args = skill_example("chem-ml-real-compute-runbook", tool, case="sparse-layers",
                         reference="sparse-multiobjective.md")
    args["project_root"] = str(tmp_path)
    args["request"]["export_model"] = False
    request = dict(server="ml-train", tool=tool, arguments=args, fields=["metric_origin"])
    partial, short = client(CALL, request, with_text=True)
    assert partial["result_status"] == "partial" and partial["call_status"] == "ok"
    for reply in partial, short:
        result = reply["result"]
        assert result["training_executed"] and result["evaluation_executed"]
        assert sorted(result["receipt"]["fitted_layers"]) == ["high", "low"]
        assert result["receipt"]["layers"]["saddle"]["reasons"] == ["insufficient_training_groups"]
    assert partial["result"]["receipt"]["observed_pareto_ranks"] == {"s4": 0, "s1": 1}
    layers = args["request"]["layers"]
    obs = layers[-1]["observations"]
    obs.append(dict(obs[0], sample_id="s2", label=0.29,
                    label_evidence=dict(obs[0]["label_evidence"], observation_id="row-2")))
    complete = client(CALL, request)
    assert complete["result_status"] == "ok" and complete["result"]["metric_origin"] == "shared_group_holdout"
    assert not complete["can_promote_to_success"]
    for layer in layers:
        layer["observations"] = []
    empty, short = client(CALL, request, with_text=True)
    for reply in empty, short:
        assert reply["result_status"] == "blocked" and reply["call_status"] == "ok"
        assert not reply["result"]["training_executed"] and not reply["result"]["evaluation_executed"]
        assert reply["result"]["metric_origin"] == "not_evaluable"
        assert reply["result"]["receipt"]["layers"]["low"]["reasons"] == ["no_training_labels"]


@pytest.mark.parametrize("body", [
    {"status": "ok", "quality_status": "not_evaluated", "fit": {"status": "not_evaluable"}},
    {"status": "PASS", "scientific_gate_status": "not_evaluated", "publication_ready": False},
    {"status": "ok", "operation": "predict_grouped_v1", "evaluation_executed": False,
     "schema_version": "chem.compute.ml.preview-operation.v1", "prediction_executed": True},
    {"status": "ok", "receipt": {"layers": {"optional": {"status": "not_evaluable"}}}},
    {"status": "planned", "training_executed": False, "evaluation_executed": False},
    {"status": "ok", "jobs": [], "accounting_unavailable": True},
])
def test_optional_scientific_qualifications_do_not_invalidate_observations(body):
    assert load_mcp_module("mcp_results").mcp_business_result_status(body) == "ok"


def test_charge_check_keeps_the_explicit_negative_separate_from_the_optional_gate(client):
    case = skill_example("chem-gaussian-real-compute-runbook", "gaussian_audit_charge_multiplicity",
                         case="water_cation", reference="workflows.md")
    check = _domain(lambda name, data: client(name, data, with_text=name == CALL), case["server"], case["tool"])
    valid, _ = check(case["arguments"])
    assert valid["result_status"] == "ok" and valid["result"]["scientific_gate_status"] == "not_evaluated"
    failed, text = check(dict(case["arguments"], multiplicity=1), fields=["electron_count"])
    for reply in failed, text:
        assert reply["result_status"] == "blocked" and reply["result"]["status"] == "BLOCK"
        assert reply["result"]["blockers"] == ["charge_multiplicity_electron_parity_mismatch"]
        assert reply["result"]["scientific_gate_status"] == "not_evaluated"


@pytest.mark.parametrize(("status", "expected"), [
    (" NOT_EVALUATED ", "blocked"), ("not_evaluable", "blocked"),
    ("insufficient_evidence", "partial"), ("compared", "ok"), ("no_jobs", "ok"),
])
def test_requested_status_is_distinct_from_subordinate_analyses(status, expected):
    classify = load_mcp_module("mcp_results").mcp_business_result_status
    assert classify(dict(status=status, gate_status="PASS")) == expected
    assert classify(dict(status="ok", optional=dict(status=status, blockers=["missing"]))) == "ok"


def test_cached_comparison_keeps_input_gaps_and_raw_receipt(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    body = dict(status="not_evaluated", blockers=["input_identity_incomplete"], attribution="mixed_or_incomplete",
                runs=[dict(energy_sigma0_ev=-2, unavailable_inputs=["POTCAR"], delta_energy_ev=None)],
                differences_in_run_order={"input_sha256.POSCAR": ["a", "b"]}, log="x" * 30000)
    envelope = dict(contract_version="chem.mcp.invocation.v1", call_status="ok", status="blocked",
                    result_status="blocked", result=body)
    preview = delivery.bounded_reply(results.mcp_success_call_result(envelope))
    for data in preview.structuredContent, json.loads(preview.content[0].text):
        assert data["result"]["attribution"] == body["attribution"]
    read = preview.structuredContent["delivery"]["next_call"]["arguments"]
    selected = delivery.read_result(dict(read, result_path=["result"], fields=["runs.energy_sigma0_ev"]))
    assert selected["source_status"] == "blocked" and not selected["can_promote_to_success"]
    assert selected["value"]["data"] == {k: v for k, v in body.items() if k != "log"}
    rows = delivery.read_result(dict(read, result_path=["result", "runs"], fields=["energy_sigma0_ev"]))
    assert rows["source_diagnostics"]["blockers"] == body["blockers"]
    assert rows["value"]["data"] == body["runs"]
    rows["source_diagnostics"]["blockers"].clear()
    again = delivery.read_result(dict(read, result_path=["result", "runs"], fields=["energy_sigma0_ev"]))
    assert again["source_diagnostics"]["blockers"] == body["blockers"]
    legacy = dict(envelope, status="ok", result_status="ok")
    key, _ = delivery._save(delivery._json(legacy).encode())
    request = {"result_ref": key}
    chunks = []
    while request:
        page = delivery.read_result(request)
        assert page["source_status"] == "ok" and page["source_result_status"] == "blocked"
        assert page["source_diagnostics"]["attribution"] == "mixed_or_incomplete"
        chunks.append(page["json_chunk"])
        request = page.get("next_call", {}).get("arguments")
    raw = "".join(chunks)
    assert hashlib.sha256(raw.encode()).hexdigest() == page["value_sha256"]
    assert json.loads(raw) == legacy


def test_cached_sparse_fit_keeps_missing_layers_without_exporting_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    blocked = {"status": "not_evaluable", "reasons": ["insufficient_training_groups"]}
    fit = dict(status="evaluated", artifact="x" * 32000, calibration={"status": "not_evaluable"})
    body = dict(status="ok", schema_version="chem.compute.ml.preview-operation.v1",
                operation="sparse_multiobjective_v1", metric_origin="shared_group_holdout",
                receipt=dict(layers={"ref": fit, "new": blocked}, fitted_layers=["ref"]))
    envelope = dict(status="partial", call_status="ok", result_status="partial", result=body,
                    contract_version="chem.mcp.invocation.v1")
    preview = delivery.bounded_reply(results.mcp_success_call_result(envelope))
    for channel in preview.structuredContent, json.loads(preview.content[0].text):
        receipt = channel["result"]["receipt"]
        assert receipt["layers"] == {"new": blocked} and receipt["fitted_layers"] == ["ref"]
    read = preview.structuredContent["delivery"]["next_call"]["arguments"]
    for path, field in (([], "result.metric_origin"), (["result"], "receipt.layers.ref.status")):
        page = delivery.read_result(dict(read, result_path=path, fields=[field]))
        assert page["source_status"] == "partial" and "artifact" not in str(page)
        data = page["value"]["data"]
        receipt = (data if path else data["result"])["receipt"]
        assert receipt["fitted_layers"] == ["ref"] and receipt["layers"]["new"] == blocked
        if path:
            assert receipt["layers"]["ref"] == {"status": "evaluated"}
    del body["receipt"]["layers"]["new"]
    assert results.mcp_business_result_status(body) == "ok"


def test_large_msd_batch_keeps_fit_error_and_reuses_only_corrected_rows(client):
    case = skill_example(SKILL, "md_analysis_diffusion_from_msd", case="reusable-inline-msd",
                         reference="workflows.md")
    good = case["batch"][0]
    large = dict(case, max_workers=1, batch=[dict(good, id=f"row{i}") for i in range(24)])
    large["batch"][-1]["arguments"] = dict(good["arguments"], fit_start=3)
    reply, text = client(CALL, large, with_text=True)
    for channel in reply, text:
        assert channel["result_status"] == "partial"
        failure, = channel["result"]["failure_previews"]["rows"]
        assert failure["index"] == 23 and failure["id"] == "row23"
        assert failure["exception_message"] == "too_few_fit_points" and not failure["retryable"]
    ref = reply["delivery"]["next_call"]["arguments"]
    row = client(CALL, dict(ref, result_path=["result", "items", 23]))["result"]["value"]
    assert row["result_status"] == "failed" and "result_version" not in row
    assert row["error"]["details"]["exception_message"] == "too_few_fit_points"
    fixed = dict(case, max_workers=1, batch=[dict(good, id=row["id"])])
    repaired, = client(CALL, fixed)["result"]["items"]
    assert repaired["result"]["msd_fit_diagnostics"]["status"] == "estimated"
    versions = {row["id"]: repaired["result_version"]}
    reused, = client(CALL, dict(fixed, known_result_versions=versions))["result"]["items"]
    assert reused["result_reused"] and reused["result"] is None


def test_batch_summary_does_not_copy_free_form_exception_details():
    delivery = load_mcp_module("mcp_delivery")
    error = dict(code="handler_exception", retryable=False, details={"exception_message": "path /private/input"})
    result = dict(items=[dict(id="one", status="error", error=error)], unsuccessful_ids=["one"])
    summary = delivery._batch_failures(result)
    assert "private" not in str(summary) and summary["failure_previews"]["rows"][0]["retryable"] is False


def test_large_repair_list_is_counted_and_recoverable(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    labels = [f"volume-{i:04d}" for i in range(201)]
    fit = dict(status="needs_attention", blockers=["repair_volume_points"],
               retry_labels=labels, retry_permitted=False, diagnostics="x" * 30000)
    reply = delivery.bounded_reply(results.mcp_success_call_result(
        dict(status="partial", result_status="partial", call_status="ok", result=fit)
    ))
    assert len(reply.model_dump_json(by_alias=True).encode()) <= delivery.WIRE_LIMIT
    for channel in reply.structuredContent, json.loads(reply.content[0].text):
        assert channel["result"]["blockers"] == ["repair_volume_points"]
        assert channel["result"]["retry_labels_count"] == len(labels)
        assert not channel["result"]["retry_permitted"] and "retry_labels" not in channel["result"]
    args = reply.structuredContent["delivery"]["next_call"]["arguments"]
    assert delivery.read_result(dict(args, result_path=["result", "retry_labels"]))["value"] == labels


def test_batch_note_cannot_crowd_out_the_only_unsuccessful_row():
    delivery = load_mcp_module("mcp_delivery")
    result = dict(status="needs_attention", retry_permitted=False, warnings=["w" * 350],
                  blockers=["b" * 300], retry_labels=[f"vol-{i}" for i in range(40)])
    row = dict(id="fit", status="partial", result_status="partial", handler_executed=True, result=result)
    report = delivery._batch_failures(dict(items=[row], unsuccessful_ids=["fit"]), budget=1024)
    failure, = report["failure_previews"]["rows"]
    assert failure["id"] == "fit" and not failure["retry_permitted"]
    assert failure["blockers"] == result["blockers"] and failure["retry_labels"] == result["retry_labels"]
    assert len(delivery._json(failure).encode()) <= 1024


def test_failed_batch_fit_keeps_repair_and_no_retry_in_both_channels(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    results, delivery = (load_mcp_module(name) for name in ("mcp_results", "mcp_delivery"))
    fit = dict(status="needs_attention", blockers=["repair_volume_points"], retry_labels=["vol-12"],
               retry_permitted=False, log="x" * 30000)
    row = dict(id="fit", status="partial", result_status="partial", handler_executed=True, result=fit)
    batch = dict(status="partial", result_status="partial", call_status="ok",
                 result=dict(items=[row], unsuccessful_ids=["fit"]))
    preview = delivery.bounded_reply(results.mcp_success_call_result(batch))
    for channel in preview.structuredContent, json.loads(preview.content[0].text):
        failure, = channel["result"]["failure_previews"]["rows"]
        assert failure["id"] == "fit" and failure["result_status"] == "partial"
        assert failure["retry_labels"] == ["vol-12"] and not failure["retry_permitted"]
    read = preview.structuredContent["delivery"]["next_call"]["arguments"]
    selected = delivery.read_result(dict(read, result_path=["result", "items"], fields=["result.status"]))
    item, = selected["value"]["data"]
    assert item["result"]["retry_labels"] == ["vol-12"] and not item["result"]["retry_permitted"]
    for status in ("not_evaluated", "not_evaluable", "not_ready", "needs_attention"):
        old = dict(result=dict(items=[dict(row, status="ok", result_status="ok", result=dict(fit, status=status))]))
        assert results.project_local_batch_versions(old, known={}, binding="here", project_roots={}) == old
