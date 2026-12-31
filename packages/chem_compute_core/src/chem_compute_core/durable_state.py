from __future__ import annotations

import json
from datetime import UTC, datetime
from enum import StrEnum
from hashlib import sha256
from typing import Any, Protocol, Self, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_validator,
)

DURABLE_STATE_CONTRACT_VERSION = "chem_compute_core.durable_state.v1"
_ISSUE_DIGEST = object()
_FRESH_JSON = object()
_PAYLOAD = TypeAdapter(dict[str, Any])


def _snapshot(value: dict[str, Any]) -> dict[str, Any]:
    # JSON coerces numeric keys to strings. Re-sorting those keys on read
    # can change the digest of the very record that was just committed.
    snapshot = _PAYLOAD.dump_python(value, mode="json")
    if snapshot == value:
        return snapshot
    # Legacy tuples are JSON arrays. Preserve their Python representation
    # and let the canonical encoder reject nonfinite or unsupported values.
    _check_keys(value)
    return _PAYLOAD.dump_python(value)


def _check_keys(value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("durable state payload keys must be strings")
            _check_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_keys(item)


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DurableStateKey(_FrozenModel):
    scope: str = Field(min_length=1)
    entity_id: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_key(self) -> Self:
        for value in (self.scope, self.entity_id):
            if value != value.strip() or any(character in value for character in "\r\n\0"):
                raise ValueError("durable state keys must be normalized")
        return self


class DurableStateRecord(_FrozenModel):
    model_config = ConfigDict(revalidate_instances="always")

    contract_version: str = DURABLE_STATE_CONTRACT_VERSION
    key: DurableStateKey
    schema_ref: str = Field(min_length=1)
    revision: int = Field(ge=1)
    payload: dict[str, Any]
    payload_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    recorded_at: datetime

    @classmethod
    def issue(
        cls,
        *,
        key: DurableStateKey,
        schema_ref: str,
        revision: int,
        payload: dict[str, Any],
        recorded_at: datetime,
    ) -> DurableStateRecord:
        return cls.model_validate({
            "key": key,
            "schema_ref": schema_ref,
            "revision": revision,
            "payload": payload,
            "payload_sha256": _ISSUE_DIGEST,
            "recorded_at": recorded_at,
        })

    @classmethod
    def _from_json_payload(cls, *, payload_json: str, **fields: Any) -> Self:
        # A new decoder tree belongs exclusively to this record. Never reuse
        # this path for externally supplied mappings or shared decoded rows.
        payload = json.loads(payload_json)
        if not isinstance(payload, dict):
            raise ValueError("durable state payload must be an object")
        return cls.model_validate({**fields, "payload": payload}, context=_FRESH_JSON)

    @field_validator("payload")
    @classmethod
    def detach_payload(cls, value: dict[str, Any], info: ValidationInfo) -> dict[str, Any]:
        if info.context is _FRESH_JSON:
            return value
        # Frozen models alone still alias nested dictionaries and lists.
        return _snapshot(value)

    @field_validator("payload_sha256", mode="before")
    @classmethod
    def bind_digest(cls, value: Any, info: ValidationInfo) -> Any:
        # Only issue() can request a new digest. External records must supply
        # the existing one, and nested receipt validation checks it again.
        if "payload" not in info.data:
            return value
        digest = durable_state_payload_sha256(info.data["payload"])
        if value is not _ISSUE_DIGEST and value != digest:
            raise ValueError("durable state payload hash mismatch")
        return digest

    @model_validator(mode="after")
    def validate_record(self) -> Self:
        if self.contract_version != DURABLE_STATE_CONTRACT_VERSION:
            raise ValueError("durable state contract version mismatch")
        if self.schema_ref != self.schema_ref.strip():
            raise ValueError("durable state schema ref must be normalized")
        _require_aware(self.recorded_at, "recorded_at")
        return self


class DurableStateWriteRequest(_FrozenModel):
    key: DurableStateKey
    schema_ref: str = Field(min_length=1)
    expected_revision: int = Field(ge=0)
    payload: dict[str, Any]
    recorded_at: datetime

    @model_validator(mode="after")
    def validate_request(self) -> Self:
        if self.schema_ref != self.schema_ref.strip():
            raise ValueError("durable state schema ref must be normalized")
        _require_aware(self.recorded_at, "recorded_at")
        payload = _snapshot(self.payload)
        _payload_bytes(payload)
        object.__setattr__(self, "payload", payload)
        return self


class DurableStateWriteStatus(StrEnum):
    CREATED = "created"
    UPDATED = "updated"
    IDEMPOTENT_REPLAY = "idempotent_replay"
    CONFLICT = "conflict"


class DurableStateWriteReceipt(_FrozenModel):
    contract_version: str = DURABLE_STATE_CONTRACT_VERSION
    status: DurableStateWriteStatus
    current_revision: int = Field(ge=0)
    record: DurableStateRecord | None = None
    blockers: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_receipt(self) -> Self:
        if self.contract_version != DURABLE_STATE_CONTRACT_VERSION:
            raise ValueError("durable state receipt contract version mismatch")
        if self.status in {
            DurableStateWriteStatus.CREATED,
            DurableStateWriteStatus.UPDATED,
            DurableStateWriteStatus.IDEMPOTENT_REPLAY,
        }:
            if self.record is None or self.record.revision != self.current_revision:
                raise ValueError("successful durable state receipt requires its current record")
            if self.blockers:
                raise ValueError("successful durable state receipt cannot have blockers")
        elif not self.blockers:
            raise ValueError("conflicting durable state receipt requires blockers")
        if self.record is not None and self.record.revision != self.current_revision:
            raise ValueError("durable state receipt revision mismatch")
        return self


class DurableStateBindingConflict(RuntimeError):
    """A create-only companion binding differs. Neither write was committed."""


class DurableStateHistoryLimitExceeded(ValueError):
    """Retained history exceeds the requested batch size."""


@runtime_checkable
class DurableStateStorePort(Protocol):
    def read(self, key: DurableStateKey) -> DurableStateRecord | None: ...

    def compare_and_set(
        self,
        request: DurableStateWriteRequest,
        *,
        binding: DurableStateWriteRequest | None = None,
    ) -> DurableStateWriteReceipt:
        """Optionally bind another key atomically on success or replay only."""
        ...


def _payload_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
    ).encode("utf-8")


def durable_state_payload_sha256(payload: dict[str, Any]) -> str:
    return sha256(_payload_bytes(payload)).hexdigest()


def _require_aware(value: datetime, label: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware")
    value.astimezone(UTC)


__all__ = [
    "DURABLE_STATE_CONTRACT_VERSION",
    "DurableStateBindingConflict",
    "DurableStateHistoryLimitExceeded",
    "DurableStateKey",
    "DurableStateRecord",
    "DurableStateStorePort",
    "DurableStateWriteReceipt",
    "DurableStateWriteRequest",
    "DurableStateWriteStatus",
    "durable_state_payload_sha256",
]
