"""Replay staged writes only in synthetic memory stores, never against a cluster."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired

import pytest
from chem_compute_core.object_store import ArtifactStoreNotFoundError

from chem_compute_ops import production_submission_staging as staging

from .test_production_submission_staging import NOW, _session, _transport_profile


def _stage(session):
    return session.stage(source_locator=session.context.source_locator, source_ref=session.context.source_ref)


@pytest.mark.parametrize("failure", [
    "timeout", "nonzero", "lost_ack", "lost_readback", "lost_progress", "changed", "mismatched_progress",
    "missing", "bool_exit", "bad_timeout", "duplicate", "empty", "malformed",
])
def test_unconfirmed_write_is_read_back_before_any_retry(tmp_path, monkeypatch, failure):
    session, context, _, executor, uploader, _ = _session(tmp_path)
    label = "00/POSCAR"
    original = uploader.upload_bytes
    execute = executor.run
    advance = session._advance_attempt

    def interrupted_upload(**kw):
        result = original(**kw)
        if failure == "missing":
            return None
        if failure == "bool_exit":
            return staging.RemoteCommandResult(return_code=False)
        if failure == "bad_timeout":
            return staging.RemoteCommandResult(return_code=0, timed_out=None)
        if failure == "timeout":
            return staging.RemoteCommandResult(return_code=124, timed_out=True)
        if failure == "nonzero":
            return staging.RemoteCommandResult(return_code=1)
        if failure in {"lost_ack", "mismatched_progress"}:
            raise ConnectionError("lost acknowledgement")
        return result

    def interrupted_read(**kw):
        if kw["command"][0] == "sha256sum" and failure in ("lost_readback", "changed"):
            raise TimeoutError("lost hash response")
        result = execute(**kw)
        if kw["command"][0] == "sha256sum" and failure in ("duplicate", "empty", "malformed"):
            return staging.RemoteCommandResult(
                return_code=0,
                stdout={"duplicate": result.stdout * 2, "empty": "", "malformed": "bad row"}[failure],
            )
        return result

    def interrupted_progress(attempt, **kw):
        if failure == "lost_progress" and kw.get("uploaded_hashes"):
            raise OSError("lost local write")
        return advance(attempt, **kw)

    with monkeypatch.context() as m:
        m.setattr(uploader, "upload_bytes", interrupted_upload)
        m.setattr(executor, "run", interrupted_read)
        m.setattr(session, "_advance_attempt", interrupted_progress)
        with pytest.raises((ValueError, OSError)):
            _stage(session)
    assert list(executor.remote_content) == [label]
    assert not session._descriptor_path().exists()
    assert json.loads(session._attempt_path().read_bytes())["payload"]["pending_upload"] == label
    original_bytes = executor.remote_content[label]
    if failure == "mismatched_progress":
        path = session._attempt_path()
        original_receipt = path.read_bytes()
        attempt = session._load_attempt(path)
        session._advance_attempt(attempt, pending_upload=context.expected_staged_manifest.files[1].label)
        with pytest.raises(ValueError, match="verified prefix"):
            _stage(session)
        assert len(uploader.calls) == 1 and not session._descriptor_path().exists()
        path.write_bytes(original_receipt)
    if failure == "changed":
        executor.remote_content[label] = b"unrelated"
        with pytest.raises(ValueError, match="hash mismatch"):
            _stage(session)
        assert executor.remote_content[label] == b"unrelated"
        executor.remote_content[label] = original_bytes
    receipt = _stage(session)
    assert receipt.manifest == context.expected_staged_manifest
    assert [name for _, name in uploader.calls].count(label) == 1
    assert session.readback(staged_locator=receipt.staged_locator).manifest == receipt.manifest
    assert "pending_upload" not in json.loads(session._attempt_path().read_bytes())["payload"]


def test_concurrent_stagers_only_upload_once(tmp_path):
    session, context, _, _, uploader, _ = _session(tmp_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(_stage, (session, session))
    assert first == second
    assert [label for _, label in uploader.calls] == [item.label for item in context.expected_staged_manifest.files]


def test_scope_must_include_individual_checks_before_writing(tmp_path):
    session, context, store, executor, uploader, _ = _session(tmp_path)
    labels = [item.label for item in context.expected_staged_manifest.files]
    auth = context.authorization.model_copy(update={
        "allowed_commands": ["mkdir *", "scp *", "sha256sum " + " ".join(labels)],
    })
    session.context = context.model_copy(update={"authorization": auth})
    with pytest.raises(ValueError, match="not authorized"):
        _stage(session)
    assert not store.retain_calls and not executor.calls and not uploader.calls


@pytest.mark.parametrize("label", [".", "00//file", "./file", "00/.", "-option"])
def test_labels_are_canonical_and_not_flags(label):
    with pytest.raises(ValueError, match="safe relative path"):
        staging._validate_relative_label(label)


def test_memory_s3_binds_producer_key_and_versions(monkeypatch):
    from . import test_s3_artifact_store as memory

    monkeypatch.setenv("CHEM_COMPUTE_TEST_S3_ACCESS_KEY", "fixture")
    monkeypatch.setenv("CHEM_COMPUTE_TEST_S3_SECRET_KEY", "fixture")
    profile = memory._profile()
    ticket = memory._ticket()
    req = memory._write_request(profile, ticket)
    client = memory._InMemoryS3Client()
    adapter = staging.S3ArtifactStoreAdapter(
        profile, ticket=ticket, operator=req.operator, purpose=req.purpose,
        client_factory=lambda *_: client,
    )
    store = staging.S3RetainedSubmissionObjectStore(
        adapter=adapter, ticket=ticket, namespace_policy=memory._namespace_policy(),
        operator=req.operator, purpose=req.purpose, producer_ref=req.producer_ref,
        producing_run_id=req.producing_run_id,
    )
    args = dict(label="prom-t0026.txt", content=memory.CONTENT,
                expected_sha256=memory.CONTENT_SHA256, retain_until=memory.RETAIN_UNTIL)
    with pytest.raises(ValueError, match="hash mismatch"):
        store.retain(**dict(args, content=b"changed"))
    binding = store.retain(**args)
    assert binding.object_key == memory.OBJECT_KEY
    assert store.read_exact(binding) == memory.CONTENT
    for field in ("object_version_id", "manifest_version_id"):
        with pytest.raises(ArtifactStoreNotFoundError):
            store.read_exact(binding.model_copy(update={field: "different"}))
    for field in ("label", "object_uri", "manifest_uri"):
        with pytest.raises(ValueError):
            store.read_exact(binding.model_copy(update={field: "different"}))
    original = adapter.read
    for field in ("object_key", "producer_ref", "producing_run_id", "object_version_id", "manifest_version_id"):
        def wrong_receipt(request, key=field):
            return original(request).model_copy(update={key: "different"})

        monkeypatch.setattr(adapter, "read", wrong_receipt)
        with pytest.raises(ValueError):
            store.read_exact(binding)


def test_authorization_expiring_during_retention_stops_before_first_remote_write(tmp_path, monkeypatch):
    session, context, store, executor, uploader, _ = _session(tmp_path)
    monkeypatch.setattr(session, "_clock", lambda: context.authorization.expires_at if store.retain_calls else NOW)
    with pytest.raises(ValueError, match="compute_authorization_expired"):
        _stage(session)
    assert not executor.calls and not uploader.calls


def test_authorization_expiring_during_upload_keeps_partial_receipt(tmp_path, monkeypatch):
    session, context, _, executor, uploader, _ = _session(tmp_path)
    expires = context.authorization.expires_at
    monkeypatch.setattr(session, "_clock", lambda: expires + timedelta(seconds=1) if uploader.calls else NOW)
    with pytest.raises(ValueError, match="compute_authorization_expired"):
        _stage(session)
    assert len(uploader.calls) == 1
    assert not any(cmd[0] == "sha256sum" for _, cmd in executor.calls)
    assert not session._descriptor_path().exists()


@pytest.mark.parametrize("artifact", ["attempt", "descriptor"])
def test_staged_receipt_cannot_be_repointed_within_the_same_store(tmp_path, artifact):
    session, *_ = _session(tmp_path)
    staged = _stage(session)
    path = session._attempt_path() if artifact == "attempt" else staged.staged_locator
    renamed = path.with_name("other.json")
    path.rename(renamed)
    try:
        path.symlink_to(renamed)
    except OSError:
        pytest.skip("symlink unavailable")
    with pytest.raises(ValueError, match="locator mismatch"):
        session.readback(staged_locator=staged.staged_locator)
    with pytest.raises(ValueError, match="locator mismatch"):
        _stage(session)


@pytest.mark.parametrize("outcome", ["ok", "timeout", "unavailable", "interrupted"])
def test_openssh_uploader_pins_target_and_cleans_private_temporary(tmp_path, monkeypatch, outcome):
    profile = _transport_profile()
    uploader = staging.OpenSshScpUploader(transport_profile=profile, scp_executable="scp")
    calls = []

    def fake_run(command, **kwargs):
        private = Path(command[-2])
        calls.append(private)
        assert private.read_bytes() == b"local fixture"
        assert not kwargs["shell"] and kwargs["timeout"] == 10
        if outcome == "timeout":
            raise TimeoutExpired(command, 10, output=b"interrupted", stderr="late")
        if outcome == "unavailable":
            raise FileNotFoundError("offline")
        if outcome == "interrupted":
            raise OSError("transport interrupted")
        return CompletedProcess(command, 0, "done", "")

    monkeypatch.setattr(staging.subprocess, "run", fake_run)
    args = dict(target=profile.ssh_target, remote_workdir=profile.remote_root + "/fixture/job",
                relative_path="input.dat", content=b"local fixture", timeout_seconds=10)
    for overrides in ({"target": "other"}, {"relative_path": "../input"}, {"remote_workdir": "/outside"},
                      {"remote_workdir": profile.remote_root + "/fixture//job"}, {"timeout_seconds": 31}):
        with pytest.raises(ValueError):
            uploader.upload_bytes(**dict(args, **overrides))
    assert not calls
    result = uploader.upload_bytes(**args)
    assert len(calls) == 1 and not calls[0].exists()
    assert result.return_code == {"ok": 0, "timeout": 124, "unavailable": 127, "interrupted": 127}[outcome]
    assert isinstance(result, staging.UploadNotStarted) == (outcome == "unavailable")
    if outcome == "timeout":
        assert result.timed_out and result.stdout == "interrupted" and result.stderr == "late"
