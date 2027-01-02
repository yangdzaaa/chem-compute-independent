"""Resolve one explicitly named project prediction, never instructions from the file."""

import json
from hashlib import sha256
from typing import Annotated

from pydantic import Field

from .kinetic_handoff import Input
from .kinetics_inference_forward import digest

_Hash = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]


class PredictionFile(Input):
    path: str = Field(pattern=r"\.[jJ][sS][oO][nN]$", description="Project-relative Cantera JSON receipt.")
    sha256: _Hash | None = None
    project_root_sha256: _Hash | None = None


class ArchiveReference(Input):
    archive: PredictionFile


def _unique(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate_cantera_archive_key")
    return row


def _extract(payload, project, *, allow_gas=False):
    if not isinstance(payload, dict):
        raise ValueError("expected_cantera_archive_object")
    response = payload.get("response", payload)
    if not isinstance(response, dict) or ("response" in payload and "required_followups" in payload):
        raise ValueError("expected_one_cantera_archive_response")
    if "required_followups" in response:
        rows = response["required_followups"]
        if (response.get("status") != "ok" or response.get("gate_status") != "PASS"
                or not isinstance(rows, list) or len(rows) != 1):
            raise ValueError("expected_one_successful_cantera_prediction")
        prediction = rows[0]
    else:
        prediction = response
    allowed = ["cantera_surface_transient"]
    if allow_gas:
        allowed.append("cantera_gas_instantaneous")
    if not isinstance(prediction, dict) or prediction.get("type") not in allowed:
        raise ValueError("expected_cantera_surface_prediction")
    request = payload.get("request", {})
    if not isinstance(request, dict):
        raise ValueError("invalid_cantera_archive_metadata")
    task = request.get("task", payload.get("task", {}))
    provenance = prediction.get("provenance", {})
    if not isinstance(task, dict) or not isinstance(provenance, dict):
        raise ValueError("invalid_cantera_archive_metadata")
    if task and (task.get("task_id") != response.get("task_id") or task.get("task_family") != "microkinetics"):
        raise ValueError("cantera_archive_task_mismatch")
    declared = False
    for row in (payload, request, task, response, prediction, provenance):
        if "project_root_sha256" in row:
            declared = True
            if row["project_root_sha256"] != project:
                raise ValueError("cantera_archive_project_mismatch")
    return prediction, declared


def bind_prediction(options, reader, *, allow_gas=False):
    source = options.get("prediction")
    if not isinstance(source, dict) or "archive" not in source:
        return options, {}
    ref = ArchiveReference.model_validate(source).archive
    if reader is None:
        raise ValueError("cantera_project_file_reader_required")
    raw, project = reader(ref.path, archive=True)
    checksum = sha256(raw).hexdigest()
    if ref.project_root_sha256 and ref.project_root_sha256 != project:
        raise ValueError("cantera_archive_project_mismatch")
    if ref.sha256 and ref.sha256 != checksum:
        raise ValueError("cantera_archive_sha256_mismatch")
    try:
        payload = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique)
        prediction, declared = _extract(payload, project, allow_gas=allow_gas)
        identity = digest(prediction)
    except (RecursionError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid_cantera_archive_json") from exc
    options = dict(options, prediction=prediction)
    return options, dict(
        prediction_archive=dict(path=ref.path, sha256=checksum, project_root_sha256=project),
        archive_evidence=dict(prediction_sha256=identity, file_pinned=bool(ref.sha256),
                              project_pinned=bool(ref.project_root_sha256), original_project_declared=declared),
    )
