"""Developer lookup, verification and execution receipts must describe what was checked."""
import os
import shutil
import sys

import pytest
from _mcp_router_helpers import load_mcp_module
from jsonschema import Draft202012Validator


def test_legacy_fallback_matches_multiple_lines_and_skips_links(tmp_path, monkeypatch):
    legacy = load_mcp_module("mcp_legacy_reuse")
    monkeypatch.setattr(legacy, "local_command_path", lambda _: "rg")
    monkeypatch.setattr(legacy.shutil, "which", lambda _: None)
    root = tmp_path / "sources"
    root.mkdir()
    (root / "index.txt").write_text("Alpha\nbeta\nALPHA\nalpha", encoding="utf-8")
    if os.name != "nt":
        outside = tmp_path / "outside.txt"
        outside.write_text("alpha outside", encoding="utf-8")
        (root / "link.txt").symlink_to(outside)
    args = {"roots": [str(root)], "query": "alpha", "max_results": 2}
    result = legacy.legacy_search(args)
    assert [r["line"] for r in result["results"]] == [1, 3]
    assert result["truncated"]
    all_rows = legacy.legacy_search({**args, "max_results": 3})
    assert not all_rows["truncated"]
    assert [r["line"] for r in all_rows["results"]] == [1, 3, 4]


def test_legacy_anchor_lookup_resolves_identity_not_mentions(tmp_path, monkeypatch):
    legacy = load_mcp_module("mcp_legacy_reuse")
    monkeypatch.setattr(legacy, "DEFAULT_DESIGN_ROOT", tmp_path)
    path = tmp_path / "08_实施规格/05_LEGACY_CODE_ANCHOR_MAP.yaml"
    path.parent.mkdir()
    path.write_text("- anchor_id: A10\n- anchor_id: B\n  see: A1\n- anchor_id: A1\n", encoding="utf-8")
    assert legacy.legacy_anchor_lookup({"anchor_id": "A1"})["results"] == [{"anchor_id": "A1"}]
    assert len(legacy.legacy_anchor_lookup({"query": "A1"})["results"]) == 3


@pytest.mark.parametrize("status,normalized", [
    ("degraded", "partial"), ("not_ready", "blocked"), ("needs_review", "partial"),
])
def test_lookup_does_not_report_unconditional_success(status, normalized):
    assert load_mcp_module("mcp_results").mcp_business_result_status({"status": status}) == normalized


def test_input_selectors_are_unambiguous():
    runtime = load_mcp_module("mcp_wsl_runtime")
    claim = load_mcp_module("servers.knowledge_claim")
    specs = {s.name: Draft202012Validator(s.input_schema) for s in runtime.wsl_runtime_tools() + claim.tools()}
    python = specs["wsl_run_python"]
    assert python.is_valid({"module": "sys", "code": " "})
    assert not any(python.is_valid(v) for v in ({}, {"code": " "}, {"code": "pass", "module": "sys"}))
    record = specs["knowledge_claim_validate_evidence_record"]
    assert record.is_valid({"record": {}}) and record.is_valid({"path": "file.json"})
    assert not any(record.is_valid(v) for v in ({}, {"path": " "}, {"path": "f", "record": {}}))


def test_empty_claim_is_not_saved_as_candidate(tmp_path):
    claim = load_mcp_module("servers.knowledge_claim")
    spec = next(s for s in claim.tools() if s.name == "knowledge_claim_create_claim_candidate")
    validator = Draft202012Validator(spec.input_schema)
    args = {"claim": "candidate", "evidence_ids": ["e1"], "boundary": "test",
            "output_path": str(tmp_path / "out.json")}
    assert validator.is_valid(args)
    for change in ({"evidence_ids": []}, {"evidence_ids": [" "]}, {"claim": " "}, {"boundary": ""}):
        assert not validator.is_valid(args | change)
    assert not (tmp_path / "out.json").exists()


@pytest.mark.skipif(not shutil.which("bash") or os.name=="nt", reason="local bash protocol replay")
def test_wsl_command_scope_and_artifact_readback(tmp_path, monkeypatch):
    wsl = load_mcp_module("mcp_wsl_runtime")
    launcher = tmp_path / "wsl"
    launcher.write_text(
        f"#!{sys.executable}\nimport sys, os\nargs = sys.argv[1:]\n"
        "assert args.pop(0)=='--exec'\n"
        "if args[:2]==['bash','-lc']: args[1]='-c'\n"
        "os.execvp(args[0],args)\n", encoding="utf-8",
    )
    launcher.chmod(0o700)
    monkeypatch.setattr(wsl, "wsl_executable", lambda: str(launcher))
    monkeypatch.setattr(wsl, "PROJECT_ROOT", tmp_path)
    missing = wsl.wsl_run_shell({"workdir": str(tmp_path / "missing"), "command": "true; echo escaped"})
    assert missing["exit_code"] != 0 and "escaped" not in missing["stdout"]
    cwd = tmp_path / "test ' $x"
    cwd.mkdir()
    (tmp_path / "decoy").write_text("host", encoding="utf-8")
    output = "file ' $x"
    result = wsl.wsl_run_python({
        "python": sys.executable, "code": "import sys,pathlib; pathlib.Path(sys.argv[1]).write_bytes(b'abc')",
        "args": [output], "workdir": str(cwd), "expected_outputs": [output, "decoy"],
    })
    assert result["exit_code"] == 0 and (cwd / output).read_bytes() == b"abc"
    assert [(r["exists"],r["size"]) for r in result["artifacts"]] == [(True,3),(False,None)]
    assert result["wsl_workdir"] == str(cwd)


def test_verify_bundle_needs_explicit_workdir(monkeypatch):
    repair = load_mcp_module("servers.repair_verify")
    monkeypatch.setattr(repair, "run_process", lambda **_: pytest.fail("must not start"))
    with pytest.raises(ValueError, match="workdir"):
        repair.repair_verify_bundle({})


def test_verification_import_error_is_not_a_test_assertion():
    repair = load_mcp_module("servers.repair_verify")
    assert repair.classify_failure_text("pytest failed during collection: ModuleNotFoundError") == "import"


def test_no_docs_does_not_exit_design_adapter(tmp_path):
    adapter = load_mcp_module("mcp_design_knowledge")
    for handler in (adapter.design_kb_verify, adapter.design_kb_refresh, adapter.design_kb_refresh_doc_index):
        result = handler({"docs_root": str(tmp_path), "db": str(tmp_path / "test.db")})
        assert result["status"] == "failed" and "DOC_INDEX" in result["error"]


@pytest.mark.parametrize("key, expected", [("retrieval_gate_blocked_unknown_slice", "blocked"),
                                             ("retrieval_gate_empty", "blocked")])
def test_missing_retrieval_gate_is_blocked(key, expected):
    result = load_mcp_module("mcp_results")
    assert result.mcp_business_result_status({"status": key}) == expected


def test_missing_slice_database_never_created_by_read(tmp_path):
    adapter = load_mcp_module("mcp_design_knowledge")
    db = tmp_path / "absent.db"
    assert adapter.design_kb_slice_gate({"db": str(db), "slice_id": "A"})["status"] == "degraded"
    assert not db.exists()


def test_absent_expected_artifact_is_partial_local_execution(tmp_path):
    local = load_mcp_module("mcp_local_runtime")
    request = {"workdir": str(tmp_path), "env_id": "main-python", "code": "print('finished')",
               "expected_outputs": ["missing.txt"]}
    result = local.local_run_python_env(request)
    assert result["exit_code"] == 0 and result["artifacts"][0]["exists"] is False
    assert load_mcp_module("mcp_results").mcp_business_result_status(result) == "partial"


def test_honest_line_ranges_in_character_limited_document(tmp_path):
    read = load_mcp_module("mcp_text_files").read_text_window
    source = tmp_path / "input.txt"
    source.write_text("line1\n" + "z" * 200 + "\nthird\n", encoding="utf-8")
    result = read(path=source, start_line=1, max_lines=20, max_chars=100)
    assert result["truncated"] and result["character_limit_reached"]
    assert result["end_line"] == 2 and len(result["content"]) <= 100
    result = read(path=source, start_line=3, max_lines=1, max_chars=100)
    assert not result["truncated"] and result["content"] == "third"


def test_claim_finality_terms_respect_word_boundaries():
    screen = load_mcp_module("servers.knowledge_claim").knowledge_claim_check_claim_boundary
    record = {"claim": "improved fit", "boundary": "nonequilibrium data"}
    assert screen(record)["status"] == "ok"
    assert screen({**record, "claim": "PROVED."})["status"] == "needs_review"
    assert not screen(record)["scientifically_qualified"]


def test_config_snippets_flag_omitted_matches_without_showing_values(tmp_path, monkeypatch):
    ops = load_mcp_module("servers.codex_ops")
    path = tmp_path / "config.toml"
    path.write_text("".join(f'[mcp_servers.item{i}]\narg="hidden-{i}"\n' for i in range(6)), encoding="utf-8")
    monkeypatch.setattr(ops, "CODEX_CONFIG", path)
    data = ops.codex_ops_read_config_snippet({"marker": "mcp_servers"})
    assert data["match_count"] == 6 and len(data["snippets"]) == 5
    assert data["truncated"] and "hidden-" not in str(data)


def test_custom_design_root_does_not_follow_implicit_database_directory_link(tmp_path):
    adapter = load_mcp_module("mcp_design_knowledge")
    root = tmp_path / "docs"
    root.mkdir()
    (root / "DOC_INDEX.yaml").write_text("documents: []", encoding="utf-8")
    other = tmp_path / "other"
    other.mkdir()
    try:
        (root / ".kb").symlink_to(other, target_is_directory=True)
    except OSError:
        pytest.skip("no symlinks")
    result = adapter.design_kb_refresh({"docs_root": str(root), "provider": "offline",
                                        "rebuild_vector_index": True})
    assert not list(other.iterdir()) and result["status"] == "failed"


def test_absent_wsl_is_an_explicit_block_not_a_launch_attempt(tmp_path, monkeypatch):
    wsl = load_mcp_module("mcp_wsl_runtime")
    monkeypatch.setattr(wsl, "wsl_executable", lambda: str(tmp_path / "absent-wsl"))
    monkeypatch.setattr(wsl, "local_tool_registry", lambda: {})
    monkeypatch.setattr(wsl, "run_process", lambda **_: pytest.fail("unexpected launch"))
    assert wsl.wsl_list_commands({})["launcher_available"] is False
    for run, args in (
        (wsl.wsl_run_command, {"executable": "true"}),
        (wsl.wsl_run_python, {"code": "pass"}),
        (wsl.wsl_run_shell, {"command": "true"}),
        (wsl.wsl_run_registered_tool, {"tool_id": "python3"}),
    ):
        result = run(args)
        assert result["status"] == "blocked" and not result["execution_performed"]
        assert result["blockers"] == ["wsl_launcher_unavailable"]


def test_oversized_read_receipt_keeps_clipping_and_scope(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    results = load_mcp_module("mcp_results")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    metadata = {"truncated": True, "character_limit_reached": True, "end_line": 1,
                "start_line": 1, "total_lines": 100, "validation_scope": "schema_only",
                "scientifically_qualified": False}
    response = results.mcp_success_call_result({"status": "ok", "content": "能量" * 10000, **metadata})
    brief = delivery.bounded_reply(response).structuredContent
    assert metadata.items() <= brief.items()
    args = brief["delivery"]["next_call"]["arguments"]
    projection = delivery.read_result({**args, "fields": ["end_line"]})["value"]["data"]
    assert projection["truncated"] and projection["character_limit_reached"]
    assert not projection["scientifically_qualified"] and projection["validation_scope"] == "schema_only"


@pytest.mark.parametrize("target", ["absent", "empty"])
def test_compileall_cannot_succeed_without_sources(tmp_path, monkeypatch, target):
    repair = load_mcp_module("servers.repair_verify")
    (tmp_path / "empty").mkdir()
    monkeypatch.setattr(repair, "run_process", lambda **_: pytest.fail("no source was selected"))
    result = repair.run_compileall({"workdir": str(tmp_path), "paths": [target]})
    assert result["status"] == "missing_input" and not result["execution_performed"]
    assert result["missing_paths"] == [target]


def test_verification_target_does_not_accept_process_flags(tmp_path):
    repair = load_mcp_module("servers.repair_verify")
    by_name = {s.name: Draft202012Validator(s.input_schema) for s in repair.tools()}
    for value in ("--version", " -h", " ", "@args"):
        assert not by_name["run_pytest"].is_valid(dict(workdir=str(tmp_path), target=value))
        for name in ("run_compileall", "run_ruff"):
            assert not by_name[name].is_valid(dict(workdir=str(tmp_path), paths=[value]))


def test_legacy_search_distinguishes_missing_root_from_absent_match(tmp_path):
    legacy = load_mcp_module("mcp_legacy_reuse")
    root = tmp_path / "sources"
    args = {"roots": [str(root)], "query": "alpha"}
    assert legacy.legacy_search(args)["status"] == "not_ready"
    root.mkdir()
    assert legacy.legacy_search(args)["status"] == "ok"
    (root / "file.txt").write_text("Alpha", encoding="utf-8")
    args["roots"].append(str(tmp_path / "missing"))
    partial = legacy.legacy_search(args)
    assert partial["status"] == "partial" and partial["results"][0]["line"] == 1
    assert partial["missing_roots"] == [str(tmp_path / "missing")]


def test_verifiers_do_not_pass_when_no_file_was_examined(tmp_path, monkeypatch):
    repair = load_mcp_module("servers.repair_verify")
    (tmp_path / "note.txt").write_text("not a python file")
    monkeypatch.setattr(repair, "run_process", lambda **_: {
        "status": "completed", "exit_code": 0,
        "stderr": "warning: No Python files found under the given path(s)\n",
    })
    lint = repair.run_ruff({"workdir": str(tmp_path), "paths": ["."]})
    assert lint["status"] == "missing_input" and lint["exit_code"] == 0
    assert lint["failure_class"] == "path" and lint["execution_performed"]
    compiled = repair.run_compileall({"workdir": str(tmp_path), "paths": ["note.txt"]})
    assert compiled["status"] == "missing_input" and not compiled["execution_performed"]


def test_runtime_schema_rejects_blank_output_paths_and_shell_noops():
    for module in ("local_runtime", "wsl_runtime"):
        specs = getattr(load_mcp_module("mcp_" + module), module + "_tools")()
        for spec in specs:
            if "expected_outputs" not in spec.input_schema["properties"]:
                continue
            props = spec.input_schema["properties"]
            validate = Draft202012Validator(props["expected_outputs"]).is_valid
            assert validate(["a b.txt"]) and not validate([""]) and not validate([" "]), spec.name
            if spec.name == "wsl_run_shell":
                assert not Draft202012Validator(spec.input_schema).is_valid({"command": " "})


def test_wsl_wrapper_and_failed_probe_keep_execution_receipts(tmp_path, monkeypatch):
    wsl = load_mcp_module("mcp_wsl_runtime")
    monkeypatch.setattr(wsl, "wsl_executable", lambda: sys.executable)
    monkeypatch.setattr(wsl, "local_tool_registry", lambda: {
        "wrapped": {"env_id": "wsl", "command": sys.executable},
    })
    wrapper = wsl.wsl_run_registered_tool({
        "tool_id": "wrapped", "args": ["-c", "pass"],
        "expected_outputs": ["not-created"], "workdir": str(tmp_path),
    })
    assert wrapper["exit_code"] == 0 and wrapper["completeness"] == "partial"
    calls = []

    def run(**kwargs):
        calls.append(kwargs["command"])
        return {"status": "completed", "stdout": "ran once", "artifacts": []}

    def timeout(command, **kwargs):
        raise wsl.subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(wsl, "run_process", run)
    monkeypatch.setattr(wsl.subprocess, "run", timeout)
    result = wsl.wsl_run_python({"module": "pkg", "args": ["a b"], "expected_outputs": ["proof"]})
    assert calls == [[sys.executable, "--exec", "python3", "-m", "pkg", "a b"]]
    assert result["stdout"] == "ran once" and result["completeness"] == "partial"
    assert result["artifact_probe_failed"] and result["artifacts"][0]["exists"] is None


@pytest.mark.skipif(os.name != "posix", reason="requires private POSIX cache")
def test_disk_quota_and_process_cache_preserve_latest_readback(tmp_path, monkeypatch):
    from collections import OrderedDict

    delivery = load_mcp_module("mcp_delivery")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    monkeypatch.setattr(delivery, "_MAX_DISK", 1)
    monkeypatch.setattr(delivery, "_MEMORY", OrderedDict())
    old, storage = delivery._save(b'{"status":"old"}')
    assert storage == "local_cache"
    unrelated = tmp_path / "mcp-replies" / "unrelated.json.gz"
    unrelated.write_bytes(b"preserve")
    new, _ = delivery._save(b'{"status":"new"}')
    assert unrelated.read_bytes() == b"preserve"
    assert delivery.read_result({"result_ref": old})["blockers"] == ["result_ref_unavailable"]
    assert delivery.read_result({"result_ref": new})["value"]["status"] == "new"

    monkeypatch.delenv("CHEM_COMPUTE_EVIDENCE_ROOT")
    refs = [delivery._save(b'{"index":%d}' % i) for i in range(33)]
    assert all(storage == "process_only" for _, storage in refs)
    assert delivery.read_result({"result_ref": refs[0][0]})["status"] == "blocked"
    last = {"result_ref": refs[-1][0], "result_path": ["index"]}
    assert delivery.read_result(last)["value"] == 32
    assert delivery.read_result({**last, "result_offset": 2})["blockers"] == ["result_offset_out_of_range"]
    missing = delivery.read_result({**last, "result_path": ["index", 0]})
    assert missing["path_error"] == {"index": 1, "expected": "end_of_path"}


def test_bounded_and_selected_submission_receipts_keep_reconciliation(tmp_path, monkeypatch):
    delivery = load_mcp_module("mcp_delivery")
    results = load_mcp_module("mcp_results")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    evidence = {
        "target_result_status": "submission_result_unknown", "scheduler_job_id": None,
        "scheduler_submit_attempted": True, "scheduler_submission_confirmed": False,
        "scheduler_submit_outcome_known": False, "resubmission_permitted": False,
        "submitted_script_sha256": "a" * 64, "next_action": "reconcile",
    }
    lifecycle = {"status": "REVIEW", "action": "submit", "result": {"logs": "x" * 40000}, **evidence}
    response = results.mcp_success_call_result({
        "contract_version": "chem.mcp.invocation.v1", "status": "partial",
        "result_status": "partial", "result": lifecycle,
    })
    brief = delivery.bounded_reply(response).structuredContent
    assert evidence.items() <= brief["result"].items()
    args = brief["delivery"]["next_call"]["arguments"]
    projected = delivery.read_result({**args, "result_path": ["result"], "fields": ["status"]})
    assert evidence.items() <= projected["value"]["data"].items()


@pytest.mark.parametrize("offset", [1, 2, 3, 4, 5, 6, 7, 11])
def test_line_windows_preserve_boundaries_in_large_utf8_files(tmp_path, offset):
    files = load_mcp_module("mcp_text_files")
    path = tmp_path / "source.txt"
    text = "能" * 65535 + "\r\n\r\n" + "x" * 140000 + "\u2028一行\rfinal\n\nlast"
    path.write_bytes(text.encode())
    lines = text.splitlines()
    expected = "\n".join(lines[offset - 1:offset + 2])
    clipped = len(expected) > 100
    shown = expected[:100 - len("\n...[truncated]")] if clipped else expected
    end = offset - 1 + (len(shown.splitlines()) if clipped else len(lines[offset - 1:offset + 2]))
    result = files.read_text_window(path=path, start_line=offset, max_lines=3, max_chars=100)
    assert result["end_line"] == end and result["total_lines"] == len(lines)
    assert result["content"] == (shown + "\n...[truncated]" if clipped else shown)
    assert result["character_limit_reached"] == clipped
    assert result["truncated"] == (clipped or end < len(lines))


def test_non_regular_document_is_not_opened(tmp_path):
    files = load_mcp_module("mcp_text_files")
    with pytest.raises(ValueError, match="regular file"):
        files.read_text_window(path=tmp_path, start_line=1, max_lines=3, max_chars=100)


def test_blank_design_locations_do_not_select_default_library():
    specs = load_mcp_module("mcp_design_knowledge").design_kb_tools()
    for spec in specs:
        for key in ("docs_root", "db", "provider", "model", "path"):
            props = spec.input_schema["properties"]
            if key in props:
                assert not Draft202012Validator(props[key]).is_valid(" "), (spec.name, key)


def test_legacy_anchor_map_summary_and_escape(tmp_path, monkeypatch):
    legacy = load_mcp_module("mcp_legacy_reuse")
    docs = tmp_path / "docs"
    path = docs / "08_实施规格" / "05_LEGACY_CODE_ANCHOR_MAP.yaml"
    path.parent.mkdir(parents=True)
    monkeypatch.setattr(legacy, "DEFAULT_DESIGN_ROOT", docs)
    assert legacy.legacy_anchor_lookup({})["status"] == "not_ready"
    path.write_text("- anchor_id: A\n- anchor_id: B\n", encoding="utf-8")
    assert legacy.legacy_anchor_lookup({})["results"][0]["map_bytes"] == path.stat().st_size
    assert legacy.legacy_anchor_lookup({"query": "anchor", "max_results": 1})["truncated"]
    other = tmp_path / "outside.yaml"
    path.rename(other)
    path.symlink_to(other)
    assert legacy.legacy_anchor_lookup({"anchor_id": "A"})["status"] == "blocked"


@pytest.mark.parametrize("raw,expected", [
    ("ambiguous_frequency_source", "blocked"),
    ("invalid_frequencies", "failed"),
    ("missing_frequencies", "failed"),
])
def test_frequency_diagnostics_survive_route_and_cached_selections(raw, expected, tmp_path, monkeypatch):
    results = load_mcp_module("mcp_results")
    router = load_mcp_module("mcp_router_call")
    delivery = load_mcp_module("mcp_delivery")
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    detail = (
        {"candidates": ["band.yaml", "mesh.yaml"]} if raw == "ambiguous_frequency_source"
        else {"summary": {"path": "phonopy.yaml", "source_sha256": "d" * 64,
                         "invalid_records": int(raw == "invalid_frequencies"), "imaginary_mode_count": None}}
    )
    evidence = {"status": raw, "scientifically_qualified": False, **detail}
    payload = {**evidence, "run_result": {"stdout": "x" * 40000}}
    outcome = results.mcp_business_result_status(payload)
    assert outcome == expected
    envelope = results.mcp_invocation_envelope({
        "requested_tool": "phonopy_run_and_parse", "canonical_tool": "phonopy_run_and_parse",
        "handler_executed": True, "compatibility_alias_used": False,
        "call_status": "ok", "result_status": outcome, "payload": payload, "error": None,
    }, server="electronic-post")
    router._select_fields(envelope, ["status"])
    assert envelope["status"] == expected and envelope["result"] == payload
    brief = delivery.bounded_reply(results.mcp_success_call_result(envelope)).structuredContent
    assert evidence.items() <= brief["result"].items()
    args = brief["delivery"]["next_call"]["arguments"]
    projected = delivery.read_result({**args, "result_path": ["result"], "fields": ["status"]})
    assert evidence.items() <= projected["value"]["data"].items()
