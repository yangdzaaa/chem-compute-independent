"""Signed project indices require an existing database and verified immutable artifacts."""

import sqlite3
from types import SimpleNamespace

import pytest

from chem_compute_core import (
    DomainRef,
    EvidenceInvalidError,
    EvidenceNotFoundError,
    EvidenceUntrustedError,
)
from chem_compute_ops import structure_review_store as signed

from .test_structure_review_store import _Evidence, _store


def _write(store, value="record"):
    return store.write(
        content=_Evidence(value=value),
        object_type="test_evidence",
        schema_id="schema.test_evidence",
        schema_version="1.0.0",
        revision="1",
    )


@pytest.mark.parametrize(
    "operation", ["context", "neb", "neb_result", "lifecycle", "by_preparation"]
)
def test_missing_index_does_not_reappear_during_read(tmp_path, operation):
    store, _ = _store(tmp_path)
    db = tmp_path / "metadata.sqlite3"
    saved = tmp_path / "previous.sqlite3"
    db.rename(saved)
    task = DomainRef(ref_id="fixture", ref_type="calculation_task")
    prep = DomainRef(ref_id="prep", ref_type="vasp_structure_review_preparation")
    actions = {
        "context": lambda: store.resolve_task_context_ref(task),
        "neb": lambda: store.resolve_neb_qualification_context_ref(task),
        "neb_result": lambda: store.read_neb_qualification_result_ref(
            task_ref=task, qualification_context_ref=prep
        ),
        "lifecycle": lambda: store.read_lifecycle_state_ref(task_ref=task, task_context_ref=prep),
        "by_preparation": lambda: store.read_lifecycle_state_binding(prep),
    }
    with pytest.raises(sqlite3.OperationalError):
        actions[operation]()
    assert not db.exists()
    saved.rename(db)
    assert store.read_lifecycle_state_binding(prep) is None


@pytest.mark.parametrize("empty", [False, True])
def test_restart_cannot_install_empty_index_over_existing_evidence(tmp_path, empty):
    store, _ = _store(tmp_path)
    ref = _write(store)
    db = tmp_path / "metadata.sqlite3"
    saved = tmp_path / "saved.sqlite3"
    db.rename(saved)
    if empty:
        db.touch()
    with pytest.raises(signed.StructureReviewStoreError, match="index"):
        _store(tmp_path, identity=store.identity)
    if empty:
        assert db.stat().st_size == 0
        db.unlink()
    assert not db.exists()
    saved.rename(db)
    reopened, _ = _store(tmp_path, identity=store.identity)
    assert reopened.resolve(ref, "test_evidence", "1.0.0").content.value == "record"


@pytest.mark.parametrize("when", ["before", "during", "redirected", "replaced"])
def test_signed_write_requires_the_same_project_index(tmp_path, monkeypatch, when):
    store, _ = _store(tmp_path)
    original = _write(store, "first")
    db = tmp_path / "metadata.sqlite3"
    saved = tmp_path / "saved.sqlite3"
    files = set((tmp_path / "cas").rglob("*"))
    if when in {"during", "replaced"}:
        write = store._write_cas

        def interrupt(**kwargs):
            result = write(**kwargs)
            if not saved.exists():
                db.rename(saved)
                if when == "replaced":
                    db.write_bytes(saved.read_bytes())
            return result

        monkeypatch.setattr(store, "_write_cas", interrupt)
    else:
        db.rename(saved)
        if when == "redirected":
            try:
                db.symlink_to(saved)
            except OSError:
                pytest.skip("symlinks unavailable")
            with pytest.raises(EvidenceUntrustedError, match="index"):
                store.inspect(original)
    with pytest.raises((EvidenceInvalidError, EvidenceUntrustedError), match="index"):
        _write(store, "second")
    if when not in {"during", "replaced"}:
        assert set((tmp_path / "cas").rglob("*")) == files
    if when == "replaced":
        assert db.read_bytes() == saved.read_bytes()
        db.unlink()
    if when == "redirected":
        assert db.is_symlink()
        db.unlink()
    assert not db.exists()
    saved.rename(db)
    recovered, _ = _store(tmp_path, identity=store.identity, initialize=False)
    assert _write(recovered, "first") == original
    ref = _write(recovered, "second")
    assert recovered.resolve(ref, "test_evidence", "1.0.0").content.value == "second"


@pytest.mark.parametrize("committed", [False, True])
def test_lost_metadata_acknowledgement_checks_commit_before_retry(tmp_path, monkeypatch, committed):
    store, _ = _store(tmp_path)
    real = signed.write_local_metadata_records
    calls = []

    def lose_ack(request):
        calls.append(request.transaction_id)
        if committed:
            assert real(request).status == "committed"
        return SimpleNamespace(status="unknown", failure_class="interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(signed, "write_local_metadata_records", lose_ack)
        if committed:
            first = _write(store)
            assert _write(store) == first
        else:
            with pytest.raises(EvidenceInvalidError, match="metadata write failed"):
                _write(store)
    assert len(calls) == 1
    reopened, _ = _store(tmp_path, identity=store.identity, initialize=False)
    ref = _write(reopened)
    committed_files = set((tmp_path / "cas").rglob("*"))
    assert _write(reopened) == ref
    assert set((tmp_path / "cas").rglob("*")) == committed_files
    assert reopened.resolve(ref, "test_evidence", "1.0.0").content.value == "record"


def test_incomplete_or_bad_signed_index_never_yields_an_object(tmp_path, monkeypatch):
    store, _ = _store(tmp_path)
    ref = _write(store)
    original = signed.read_local_metadata_record
    record = original(store.metadata_profile, signed._record_id(ref))
    for change, error in [
        (dict(record_type="unrelated"), EvidenceInvalidError),
        (dict(payload={}), EvidenceInvalidError),
        (dict(authoritative_refs=("other-authority",)), EvidenceUntrustedError),
        (
            dict(
                payload=dict(record.payload, object_ref=dict(ref_id="other", ref_type=ref.ref_type))
            ),
            EvidenceInvalidError,
        ),
    ]:
        with monkeypatch.context() as patch:
            altered = record.model_copy(update=change)
            patch.setattr(signed, "read_local_metadata_record", lambda *_, value=altered: value)
            with pytest.raises(error):
                store.inspect(ref)
    assert store.inspect(ref).object_ref == ref
    with pytest.raises(EvidenceNotFoundError):
        store.inspect(DomainRef(ref_type=ref.ref_type, ref_id="missing"))


def test_switching_context_invalidates_all_old_state_writes(tmp_path):
    store, _ = _store(tmp_path)
    task = DomainRef(ref_id="task", ref_type="calculation_task")
    prep = DomainRef(ref_id="prep", ref_type="vasp_structure_review_preparation")
    old, new, state = (_write(store, label) for label in ("old", "new", "state"))

    def advance():
        store.compare_and_set_lifecycle_state_ref(
            task_ref=task,
            task_context_ref=old,
            expected_state_ref=None,
            new_state_ref=state,
            preparation_ref=prep,
        )

    with pytest.raises(EvidenceNotFoundError):
        advance()
    store.bind_task_context(task_ref=task, task_context_ref=old)
    advance()
    store.bind_task_context(task_ref=task, task_context_ref=new)
    assert store.read_lifecycle_state_binding(prep) is None
    with pytest.raises(EvidenceUntrustedError):
        store.read_lifecycle_state_ref(task_ref=task, task_context_ref=old)
    with pytest.raises(EvidenceUntrustedError):
        advance()
    assert store.read_lifecycle_state_ref(task_ref=task, task_context_ref=new) is None
