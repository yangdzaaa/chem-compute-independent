from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

import chem_compute_core as core

NOW = datetime(2026, 7, 27, 12, 0, tzinfo=UTC)


def test_durable_state_record_exact_binds_canonical_payload() -> None:
    record_type = getattr(core, "DurableStateRecord", None)
    key_type = getattr(core, "DurableStateKey", None)
    assert record_type is not None
    assert key_type is not None
    key = key_type(scope="vasp_submission", entity_id="a" * 64)
    record = record_type.issue(
        key=key,
        schema_ref="chem_compute_vasp.submission_checkpoint.v1",
        revision=1,
        payload={"state": "submitting", "task_key": "task.vasp.fixture"},
        recorded_at=NOW,
    )

    assert record.payload_sha256 == core.durable_state_payload_sha256(record.payload)
    assert record.revision == 1

    with pytest.raises(ValidationError, match="payload hash"):
        record_type.model_validate(
            record.model_dump(mode="python")
            | {"payload": {"state": "submitted", "task_key": "task.vasp.fixture"}}
        )


def test_durable_state_write_receipt_rejects_success_without_record() -> None:
    status_type = getattr(core, "DurableStateWriteStatus", None)
    receipt_type = getattr(core, "DurableStateWriteReceipt", None)
    assert status_type is not None
    assert receipt_type is not None

    with pytest.raises(ValidationError, match="record"):
        receipt_type(
            status=status_type.CREATED,
            current_revision=1,
        )


def test_record_detaches_nested_payload_before_issuing_receipt():
    payload = {"metrics": {"energy_ev": -12.3}}
    record = core.DurableStateRecord.issue(
        key=core.DurableStateKey(scope="analysis", entity_id="one"),
        schema_ref="analysis.v1", revision=1, payload=payload, recorded_at=NOW,
    )
    payload["metrics"]["energy_ev"] = 0
    assert record.payload["metrics"]["energy_ev"] == -12.3
    record.payload["metrics"]["energy_ev"] = 1
    with pytest.raises(ValidationError, match="hash mismatch"):
        core.DurableStateWriteReceipt(
            status=core.DurableStateWriteStatus.CREATED, current_revision=1, record=record,
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_results_cannot_become_null_during_json_roundtrip(value):
    with pytest.raises(ValueError):
        core.DurableStateWriteRequest(
            key=core.DurableStateKey(scope="analysis", entity_id="one"),
            schema_ref="analysis.v1", expected_revision=0,
            payload={"energies": [value]}, recorded_at=NOW,
        )


def test_json_keys_are_checked_without_rewriting_legacy_python_tuples():
    key = core.DurableStateKey(scope="analysis", entity_id="series")
    values = ({"index": 2}, {"index": 11})
    request = core.DurableStateWriteRequest(
        key=key, schema_ref="analysis.v1", expected_revision=0,
        payload={"values": values}, recorded_at=NOW,
    )
    values[0]["index"] = 0
    assert request.payload["values"] == ({"index": 2}, {"index": 11})
    with pytest.raises(ValidationError, match="keys must be strings"):
        core.DurableStateRecord.issue(
            key=key, schema_ref="analysis.v1", revision=1,
            payload={"values": [{2: "two", 11: "eleven"}]}, recorded_at=NOW,
        )
