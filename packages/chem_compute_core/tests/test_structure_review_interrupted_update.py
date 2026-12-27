"""All simulated failures use only newly created temp paths and a test identity."""

import os
from hashlib import sha256
from pathlib import Path

import pytest
from test_structure_review_recovery import _materialize, _settings, deployment, runtime
from test_structure_review_runtime_deployment import (
    _NOW,
    _Protector,
    _runtime_rebinding_inputs,
)


def _update(root):
    inputs = _runtime_rebinding_inputs(root, allow_rebinding=True, authorize_rebinding=True)[:3]
    for name in ["packages", "tools"]:
        (inputs[0].installation_root / name).mkdir(exist_ok=True)
    return inputs


def _replace(path):
    other = path.with_name("other-writer")
    other.write_bytes(b"unrelated writer")
    other.replace(path)


@pytest.mark.parametrize("where", ["identity", "report"])
def test_interrupted_sync_never_unlinks_a_replacement(tmp_path, monkeypatch, where):
    output = tmp_path / "new-file"

    def interrupt(_fd):
        _replace(output)
        raise OSError("simulated interruption")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", interrupt)
        with pytest.raises(OSError, match="interruption"):
            if where == "identity":
                runtime.Ed25519SigningIdentity.create(
                    output, protector=_Protector(), clock=lambda: _NOW
                )
            else:
                deployment._write_new_file(output, b"first writer")
    assert output.read_bytes() == b"unrelated writer"


@pytest.mark.parametrize("directory", ["cas", "metadata", "render-work"])
def test_review_store_does_not_share_a_redirected_subdirectory(tmp_path, directory):
    root = runtime.resolve_structure_review_project_paths(tmp_path).state_root
    sibling = root / "unrelated"
    sibling.mkdir(parents=True)
    try:
        (root / directory).symlink_to(sibling, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(ValueError, match="redirected"):
        runtime.resolve_structure_review_project_paths(tmp_path)
    assert not list(sibling.iterdir())


def test_identity_does_not_follow_a_dangling_link(tmp_path):
    target = tmp_path / "unintended"
    link = tmp_path / "test-identity"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(FileExistsError):
        runtime.Ed25519SigningIdentity.create(link, protector=_Protector(), clock=lambda: _NOW)
    assert link.is_symlink() and not target.exists()


def test_initial_config_publication_cannot_report_another_writers_file(tmp_path, monkeypatch):
    identity = runtime.Ed25519SigningIdentity.create(
        tmp_path / "identity.json", protector=_Protector(), clock=lambda: _NOW
    )
    config = tmp_path / "config.json"
    document = runtime.issue_signed_runtime_config(_settings(tmp_path, _NOW), identity)
    sync = os.fsync

    def swap(fd):
        sync(fd)
        _replace(config)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", swap)
        with pytest.raises(FileExistsError):
            runtime.write_signed_runtime_config(config, document)
    assert config.read_bytes() == b"unrelated writer"


@pytest.mark.parametrize("change", ["target", "staging"])
def test_config_update_rechecks_ownership_after_sync(tmp_path, monkeypatch, change):
    inputs = _update(tmp_path)
    config = inputs[0].installation_root / "config" / "structure-review-runtime.json"
    prior = config.read_bytes()
    original = os.fsync
    swapped = []

    def substitute(fd):
        original(fd)
        path = config if change == "target" else next(config.parent.glob("*.tmp"))
        _replace(path)
        swapped.append(path)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", substitute)
        with pytest.raises((FileExistsError, runtime.StructureReviewBootstrapError)):
            _materialize(inputs)
    assert swapped[0].read_bytes() == b"unrelated writer"
    if change == "staging":
        assert config.read_bytes() == prior


@pytest.mark.parametrize("failure", [1, 2, 3])
def test_failed_update_archive_can_be_retried_without_clobbering(tmp_path, monkeypatch, failure):
    plan = _update(tmp_path)[0]
    root = plan.installation_root / "installation-records" / plan.authorization_id

    def archive():
        return deployment._archive_existing_installation(
            plan, authorization_id=plan.authorization_id
        )

    original = os.fsync
    calls = 0

    def interrupt(fd):
        nonlocal calls
        calls += 1
        if calls == failure:
            raise OSError("interrupted")
        original(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            archive()
    assert not root.exists()
    result = archive()
    assert sha256(Path(result["record_path"]).read_bytes()).hexdigest() == result["record_sha256"]
    assert len(list(root.iterdir())) == 3
    with pytest.raises(FileExistsError):
        archive()


def test_archive_must_not_redirect_into_a_different_installation_subfolder(tmp_path):
    plan = _update(tmp_path)[0]
    destination = plan.installation_root / "config"
    records = plan.installation_root / "installation-records"
    try:
        records.symlink_to(destination, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(deployment.StructureReviewDeploymentError, match="record path"):
        deployment._archive_existing_installation(plan, authorization_id=plan.authorization_id)
    assert not (destination / plan.authorization_id).exists()


def test_failed_archive_preserves_another_writer(tmp_path, monkeypatch):
    plan = _update(tmp_path)[0]
    root = plan.installation_root / "installation-records" / plan.authorization_id
    saved = root / "prior-install-manifest.json"
    original = deployment._write_new_file

    def interrupt(path, content):
        if path.name == "prior-runtime-config.json":
            _replace(saved)
            raise OSError("concurrent replacement")
        original(path, content)

    monkeypatch.setattr(deployment, "_write_new_file", interrupt)
    with pytest.raises(OSError, match="concurrent replacement"):
        deployment._archive_existing_installation(plan, authorization_id=plan.authorization_id)
    assert saved.read_bytes() == b"unrelated writer"
