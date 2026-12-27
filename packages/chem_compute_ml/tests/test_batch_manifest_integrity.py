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
