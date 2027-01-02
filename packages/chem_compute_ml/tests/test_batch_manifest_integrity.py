"""Remote manifest scripts must preserve prior runs even under name collisions."""

import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest

from chem_compute_ml import mlip_runtime as mlip


@pytest.mark.parametrize("stdout", [
    "", "no receipt", '{"status":"ok"}\nTraceback', '{"status":"failed"}', "[]",
    '{"status":"ok","energy_ev":NaN}', '{"status":"ok","energy_ev":1e309}',
    '{"status":"failed","status":"ok"}',
])
def test_process_exit_cannot_replace_a_valid_receipt(stdout):
    result = mlip._wrap_remote_result({"status": "completed", "stdout": stdout}, None)
    assert result["status"] == "failed"
    assert result["remote_execution"]["status"] == "completed"


def test_preparation_receipt_never_supersedes_batch_failure():
    stdout = '{"status":"ok"}\n{"status":"partial_failed","failed":1}'
    result = mlip._wrap_remote_result({"status": "completed", "stdout": stdout}, None)
    assert result["status"] == "partial"
    assert result["result"]["failed"] == 1


@pytest.fixture
def prepare(tmp_path, monkeypatch):
    if os.name != "posix" or not shutil.which("bash"):
        pytest.skip("Linux runtime script requires bash")
    monkeypatch.setattr(mlip, "REMOTE_MLIP_ROOT", str(tmp_path))
    structure = tmp_path / "input with spaces.xyz"
    structure.write_text("1\nSi\nSi 0 0 0\n", encoding="utf-8")

    def run_script(*, script, **kwargs):
        completed = subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True, cwd=tmp_path, timeout=10,
        )
        return mlip._wrap_remote_result(
            {"status": "failed" if completed.returncode else "completed",
             "stdout": completed.stdout, "stderr": completed.stderr},
            kwargs["selection"],
        )

    monkeypatch.setattr(mlip, "_run_mlip_remote_shell_script", run_script)
    return {
        "manifest_path": str(tmp_path / "batch.json"),
        "structures": [str(structure)],
        "model": "chgnet",
    }


@pytest.mark.parametrize("suffix", ["", ".results.jsonl", ".summary.json"])
def test_prepare_never_overwrites_or_reuses_an_earlier_batch(prepare, tmp_path, suffix):
    collision = tmp_path / ("batch.json" + suffix)
    collision.write_bytes(b"existing")
    result = mlip.mlip_prepare_batch_manifest(prepare)
    assert collision.read_bytes() == b"existing"
    assert result["status"] == "failed"
    assert result["result"]["failure_class"] == "mlip_batch_path_exists"
    if suffix:
        assert not (tmp_path / "batch.json").exists()


def test_prepared_manifest_matches_remote_bytes(prepare, tmp_path):
    result = mlip.mlip_prepare_batch_manifest(prepare)
    manifest = (tmp_path / "batch.json").read_bytes()
    assert result["status"] == "ok"
    assert result["result"]["manifest_sha256"] == hashlib.sha256(manifest).hexdigest()
    assert json.loads(manifest)["structures"] == prepare["structures"]
    assert result["result"]["structure_sha256_checked"] is False


def test_prepare_empty_batch_cannot_leave_a_manifest(prepare, tmp_path):
    result = mlip.mlip_prepare_batch_manifest({**prepare, "structures": []})
    assert result["status"] == "blocked"
    assert not (tmp_path / "batch.json").exists()


@pytest.mark.parametrize("tool", [
    mlip.mlip_submit_batch, mlip.mlip_batch_status, mlip.mlip_collect_batch_results,
])
@pytest.mark.parametrize(("change", "reason"), [
    ("digest", "mlip_manifest_digest_mismatch"),
    ("structures", "mlip_batch_input_outside_scope"),
    ("results_path", "mlip_batch_output_path_invalid"),
    ("summary_path", "mlip_batch_output_path_invalid"),
])
def test_saved_batch_scope_and_digest(prepare, tmp_path, tool, change, reason):
    result = mlip.mlip_prepare_batch_manifest(prepare)
    path = tmp_path / "batch.json"
    data = json.loads(path.read_bytes())
    args = {"manifest_path": str(path)}
    if change == "digest":
        args["manifest_sha256"] = result["result"]["manifest_sha256"]
        data["steps"] += 1
    else:
        outside = str(tmp_path.parent / "unrelated")
        data[change] = [outside] if change == "structures" else outside
    path.write_text(json.dumps(data), encoding="utf-8")
    blocked = tool(args)
    assert blocked["status"] == "failed"
    assert blocked["result"]["failure_class"] == reason
    assert not (tmp_path / "batch.json.running").exists()


def test_duplicate_submission_preserves_status_and_results(prepare, tmp_path):
    mlip.mlip_prepare_batch_manifest(prepare)
    args = {"manifest_path": prepare["manifest_path"]}
    lock = tmp_path / "batch.json.running"
    lock.mkdir()
    assert mlip.mlip_submit_batch(args)["result"]["failure_class"] == "mlip_batch_busy"
    assert lock.is_dir()
    lock.rmdir()
    rows = tmp_path / "batch.json.results.jsonl"
    rows.write_bytes(b"existing")
    assert mlip.mlip_submit_batch(args)["result"]["failure_class"] == "mlip_batch_path_exists"
    assert rows.read_bytes() == b"existing"


def test_saved_matgl_dispatch_checks_identity_and_sets_library_path(prepare, monkeypatch, tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "mlip_batch.py").write_text(
        "import json, os, sys\n"
        "print(json.dumps(dict(status='ok', args=sys.argv[1:], "
        "library=os.getenv('LD_LIBRARY_PATH'), runtime=os.getenv('MLIP_RUNTIME_ROOT'))))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(mlip, "REMOTE_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_MLIP_MATGL_LIBRARY_PATH", "/example/library path")
    monkeypatch.setitem(mlip.MODEL_PYTHONS, "matgl", sys.executable)
    result = mlip.mlip_prepare_batch_manifest({**prepare, "model": "matgl"})
    args = dict(
        manifest_path=prepare["manifest_path"],
        manifest_sha256=result["result"]["manifest_sha256"],
    )
    for extra in ({"model": "chgnet"}, {"steps": 2}, {"weight_ref": "different"}):
        rejected = mlip.mlip_submit_batch({**args, **extra})
        assert rejected["result"]["failure_class"] == "mlip_manifest_request_mismatch"
    submitted = mlip.mlip_submit_batch(dict(args, model="m3gnet"))
    assert submitted["result"] == dict(
        status="ok", args=["run", prepare["manifest_path"]],
        library="/example/library path", runtime=str(tmp_path),
    )


def test_silent_batch_cannot_inherit_success_from_manifest_creation(prepare, monkeypatch, tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "mlip_batch.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(mlip, "REMOTE_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setitem(mlip.MODEL_PYTHONS, "chgnet", sys.executable)
    result = mlip.mlip_submit_batch(prepare)
    assert result["remote_execution"]["status"] == "completed"
    assert result["status"] == "failed"
    assert result["result"] is None
    assert (tmp_path / "batch.json").is_file()
    assert not (tmp_path / "batch.json.running").exists()


def test_pinned_batch_dry_run_only_builds_checks(monkeypatch, tmp_path):
    monkeypatch.setattr(mlip, "REMOTE_MLIP_ROOT", str(tmp_path))
    monkeypatch.setattr(mlip, "REMOTE_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setattr(mlip, "active_execution_mode", lambda: mlip.ExecutionMode.CONTROLLED)
    monkeypatch.setattr(mlip, "normalize_remote_target", lambda _: "fixture")
    monkeypatch.setattr(mlip, "run_remote_process", lambda **kw: pytest.fail("no remote operations"))
    args = dict(manifest_path=str(tmp_path / "new.json"), structures=[str(tmp_path / "missing.xyz")],
                model="chgnet", structure_sha256=["a"*64], dry_run=True)
    for spec in mlip.tools():
        if spec.name in ("mlip_prepare_batch_manifest", "mlip_submit_batch"):
            assert "structure_sha256" in spec.input_schema["properties"]
            result = spec.handler(args)
            assert result["status"] == "dry_run" and result["remote_execution"] is None
            assert "a"*64 in result["command_preview"] and not (tmp_path / "new.json").exists()
            for bad in ([], ["bad"], ["a"*64, "b"*64]):
                assert spec.handler(dict(args, structure_sha256=bad))["status"] == "blocked"


def test_pinned_batch_preserves_order_and_rechecks_bytes(prepare, tmp_path, monkeypatch):
    second = tmp_path / "another.xyz"
    second.write_bytes(b"1\nCu\nCu 0 0 0\n")
    structures = [*prepare["structures"], str(second)]
    pins = [hashlib.sha256(open_file.read_bytes()).hexdigest() for open_file in
            (tmp_path / "input with spaces.xyz", second)]
    args = dict(prepare, structures=structures, structure_sha256=pins)
    path = tmp_path / "batch.json"
    for tool in (mlip.mlip_prepare_batch_manifest, mlip.mlip_submit_batch):
        bad = tool(dict(args, structure_sha256=pins[::-1]))
        assert bad["result"]["failure_class"] == "mlip_batch_structure_digest_mismatch"
        assert not path.exists()
    receipt = mlip.mlip_prepare_batch_manifest(args)["result"]
    assert receipt["structure_sha256_checked"] is True
    saved = json.loads(path.read_bytes())
    assert saved["structures"] == structures and saved["structure_sha256"] == pins
    read = dict(manifest_path=str(path), manifest_sha256=receipt["manifest_sha256"])
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    runner = scripts / "mlip_batch.py"
    runner.write_text('#!/usr/bin/env python3\nprint(\'{"status":"ok","mock":true}\')\n')
    runner.chmod(0o700)
    monkeypatch.setattr(mlip, "REMOTE_RUNTIME_ROOT", str(tmp_path))
    original = mlip.mlip_batch_status(read)["result"]
    assert original["mock"] and original["structure_file_review"] == {"status": "matched", "file_count": 2}
    second.write_bytes(b"1\nCu\nCu 0 1 0\n")
    blocked = mlip.mlip_submit_batch(read)["result"]
    assert blocked["failure_class"] == "mlip_batch_structure_digest_mismatch"
    assert blocked["structure_index_zero_based"] == 1
    for tool in (mlip.mlip_batch_status, mlip.mlip_collect_batch_results):
        history = tool(read)
        assert history["status"] == history["result"]["status"] == "partial"
        assert history["result"]["mock"] and history["result"]["historical_status"] == "ok"
        assert history["result"]["structure_file_review"]["failure_class"] == blocked["failure_class"]
    second.unlink()
    assert mlip.mlip_collect_batch_results(read)["result"]["structure_file_review"]["failure_class"] == (
        "mlip_batch_structure_file_required"
    )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == read["manifest_sha256"]
    path.write_text(json.dumps(dict(saved, structure_sha256=pins[:1])))
    assert mlip.mlip_batch_status(dict(manifest_path=str(path)))["result"]["failure_class"] == (
        "mlip_batch_structure_sha256_invalid"
    )


def test_pinned_batch_scope_and_regular_files_before_digest(prepare, tmp_path, monkeypatch):
    work = tmp_path / "permitted"
    work.mkdir()
    monkeypatch.setenv("CHEM_MLIP_LEASE_ROOT", str(work))
    args = dict(prepare, manifest_path=str(work / "batch.json"), structure_sha256=["0"*64])
    assert mlip.mlip_prepare_batch_manifest(args)["result"]["failure_class"] == "mlip_batch_input_outside_scope"
    fifo = work / "pipe"
    os.mkfifo(fifo)
    link = work / "alias"
    link.symlink_to(fifo)
    for item in (fifo, link, work / "missing"):
        result = mlip.mlip_prepare_batch_manifest(dict(args, structures=[str(item)]))
        assert result["result"]["failure_class"] == "mlip_batch_structure_file_required"
    assert not (work / "batch.json").exists()


@pytest.mark.parametrize("change", ["replace", "remove", "unchanged", "legacy"])
def test_native_collect_retains_manifest_review(prepare, tmp_path, monkeypatch, change):
    from unittest.mock import Mock

    from chem_compute_ml.project_engine import MlProjectEngine

    structure = tmp_path / "input with spaces.xyz"
    if change != "legacy":
        prepare["structure_sha256"] = [hashlib.sha256(structure.read_bytes()).hexdigest()]
    receipt = mlip.mlip_prepare_batch_manifest(prepare)["result"]
    runner = tmp_path / "scripts" / "mlip_batch.py"
    runner.parent.mkdir()
    runner.write_text('#!/usr/bin/env python3\nprint(\'{"status":"completed"}\')\n')
    runner.chmod(0o700)
    monkeypatch.setattr(mlip, "REMOTE_RUNTIME_ROOT", str(tmp_path))
    args = dict(input_file="batch.json", remote_workdir=str(tmp_path),
                manifest_sha256=receipt["manifest_sha256"], execute=True)
    runtime = Mock()
    runtime.collect.return_value = {
        "status": "collected", "output_identity": {"batch.json.summary.json": {"sha256": "a"*64}},
        "output_collected": True, "integrity_passed": True,
    }
    engine = MlProjectEngine(runtime)
    if change == "replace":
        structure.write_bytes(b"1\nCu\nCu 0 1 0\n")
    elif change == "remove":
        structure.unlink()

    result = engine.call("collect", args)
    assert runtime.collect.call_count == 1
    assert result["output_identity"] == runtime.collect.return_value["output_identity"]
    if change in {"replace", "remove"}:
        assert result["status"] == "partial"
        assert result["historical_status"] == "completed"
        assert result["structure_file_review"] == {
            "status": "unverified", "structure_index_zero_based": 0,
            "failure_class": ("mlip_batch_structure_digest_mismatch" if change == "replace"
                              else "mlip_batch_structure_file_required"),
        }
        runtime.collect.return_value = {"status": "blocked", "blockers": ["copy_failed"]}
        failed = engine.call("collect", args)
        assert failed["status"] == "blocked" and failed["blockers"] == ["copy_failed"]
        assert failed["structure_file_review"] == result["structure_file_review"]
    else:
        assert result["status"] == "collected"
        assert result["structure_file_review"]["status"] == ("matched" if change == "unchanged" else "unpinned")

    runtime.collect.reset_mock()
    blocked = engine.call("collect", dict(args, manifest_sha256="0"*64))
    assert blocked["result"]["failure_class"] == "mlip_manifest_digest_mismatch"
    runtime.collect.assert_not_called()


def test_native_preflight_compares_manifest_pins_to_measured_files(prepare, tmp_path, monkeypatch):
    from unittest.mock import Mock

    from chem_compute_ml.project_engine import MlProjectEngine

    structure = prepare["structures"][0]
    digest = hashlib.sha256((tmp_path / "input with spaces.xyz").read_bytes()).hexdigest()
    mlip.mlip_prepare_batch_manifest(dict(prepare, structure_sha256=[digest]))
    manifest = json.loads((tmp_path / "batch.json").read_bytes())
    monkeypatch.setitem(mlip.WEIGHTS["chgnet"], manifest["weight_ref"], {"path": "/fixture/model"})
    args = dict(remote_root=str(tmp_path), remote_workdir=str(tmp_path), execute=True)
    runtime = Mock()
    engine = MlProjectEngine(runtime)
    contents = {"batch.json": json.dumps(manifest)}
    runtime.inspect_dependencies.return_value = {structure: {"sha256": "b"*64}}
    mismatch = engine.check(contents, args)
    assert not mismatch["can_submit"]
    assert "mlip_batch_structure_digest_mismatch" in mismatch["blockers"]
    runtime.inspect_dependencies.return_value = {structure: {"sha256": digest}}
    assert engine.check(contents, args)["can_submit"]
    invalid = {"batch.json": json.dumps(dict(manifest, structure_sha256=[]))}
    assert "mlip_batch_structure_sha256_invalid" in engine.check(invalid, args)["blockers"]


def test_native_analysis_reviews_archived_rows_without_requalifying_inputs(tmp_path):
    from unittest.mock import Mock

    from chem_compute_ml.project_engine import MlProjectEngine

    runtime = Mock()
    engine = MlProjectEngine(runtime)
    args = {"remote_workdir": "/fixture", "input_file": "batch.json"}
    results, summary = engine.output_names(args)
    stored = {}

    def analyze(request, parser):
        return parser(tmp_path, {**request, "_analysis_bytes": stored})

    runtime.analyze.side_effect = analyze
    first = {"candidate_id": "A", "status": "completed", "energy_ev": 0}
    second = {"candidate_id": "B", "status": "completed", "energy_ev": -1}
    complete = {"status": "completed", "task_count": 2, "status_counts": {"completed": 2}}

    def read(rows, header=complete):
        stored[summary] = json.dumps(header).encode()
        stored[results] = b"\n".join(json.dumps(row).encode() for row in rows)
        return engine.call("analyze", args)

    for rows, issue in [
        ([first], "task_count_mismatch"),
        ([first, first], "duplicate_row"),
        ([first, {"status": "completed", "energy_ev": -1}], "missing_candidate_id"),
        ([first, dict(second, candidate_id="A")], "duplicate_candidate_id"),
        ([first, {"candidate_id": "B"}], "missing_row_status"),
        ([first, dict(second, energy_ev=None)], "missing_or_invalid_energy_ev"),
        ([first, {"candidate_id": "B", "status": "failed", "reason": "input_error"}], "status_counts_mismatch"),
    ]:
        result = read(rows)
        assert result["status"] == "partial"
        assert result["output_parsed"] and result["result"]["results"] == rows
        assert issue in result["result"]["archive_review"]["issues"]
    partial = read([first, dict(second, status="failed")], {
        "status": "partial", "task_count": 2, "status_counts": {"completed": 1, "failed": 1},
    })
    assert partial["status"] == "partial"
    assert partial["result"]["archive_review"]["non_success_rows_zero_based"] == [1]
    good = read([first, second])
    assert good["status"] == "analyzed"
    assert good["result"]["archive_review"]["issues"] == []
    assert good["result"]["archive_review"]["structure_file_review"] == "not_checked"
    assert good["result"]["results"][0]["energy_ev"] == 0
    assert runtime.analyze.call_args.args[0]["analysis_method_version"] != "mlip.batch-results.v1"
    legacy = read([first], {})
    assert legacy["result"]["results"] == [first]
    assert legacy["result"]["archive_review"]["status"] == "unverified"
