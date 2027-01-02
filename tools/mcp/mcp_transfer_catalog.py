"""Transfer tool catalog over the existing bound transfer operations."""

from __future__ import annotations

from dataclasses import replace

from chem_mcp_shared import ToolSpec
from mcp_artifact_collection import (
    remote_collect_gaussian_outputs as remote_collect_gaussian_outputs,
)
from mcp_artifact_collection import (
    transfer_collect_task_artifacts_with_hash as transfer_collect_task_artifacts_with_hash,
)
from mcp_gaussian_staging import remote_stage_gaussian_bundle as remote_stage_gaussian_bundle
from mcp_remote_catalog import remote_transfer_tools as catalog_remote_transfer_tools
from mcp_remote_profile import remote_transfer_profile as remote_transfer_profile
from mcp_transfer_plan import MAX_FILES
from mcp_transfer_ports import remote_checksum as remote_checksum
from mcp_transfer_ports import remote_gaussian_hash_check as remote_gaussian_hash_check
from mcp_transfer_ports import remote_pack as remote_pack
from mcp_transfer_ports import remote_rclone as remote_rclone
from mcp_transfer_ports import remote_rsync as remote_rsync
from mcp_transfer_ports import remote_sftp_batch as remote_sftp_batch
from mcp_transfer_ports import remote_transfer_get as remote_transfer_get
from mcp_transfer_ports import remote_transfer_put as remote_transfer_put
from mcp_vasp_archive_collection import (
    remote_collect_vasp_artifacts as remote_collect_vasp_artifacts,
)


def remote_transfer_tools() -> list[ToolSpec]:
    specs = catalog_remote_transfer_tools(
        {
            "remote_checksum": remote_checksum,
            "remote_collect_gaussian_outputs": remote_collect_gaussian_outputs,
            "remote_collect_vasp_artifacts": remote_collect_vasp_artifacts,
            "remote_gaussian_hash_check": remote_gaussian_hash_check,
            "remote_pack": remote_pack,
            "remote_rclone": remote_rclone,
            "remote_rsync": remote_rsync,
            "remote_sftp_batch": remote_sftp_batch,
            "remote_stage_gaussian_bundle": remote_stage_gaussian_bundle,
            "remote_transfer_get": remote_transfer_get,
            "remote_transfer_profile": remote_transfer_profile,
            "remote_transfer_put": remote_transfer_put,
            "transfer_collect_task_artifacts_with_hash": transfer_collect_task_artifacts_with_hash,
        }
    )
    for index, spec in enumerate(specs):
        if spec.name != "remote_transfer_get":
            continue
        schema = dict(spec.input_schema)
        properties = dict(schema["properties"])
        for field, description in {
            "expected_sha256": "Known source SHA-256 for a resumable regular-file download.",
            "incremental": "Probe and verify a regular-file snapshot using SCP or SFTP. Use a fresh local_path for each source revision.",
            "timeout_seconds": "Total read budget in seconds, including source probes, file verification and retry backoff.",
        }.items():
            properties[field] = {**properties[field], "description": description}
        properties["files"] = {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_FILES,
            "uniqueItems": True,
            "items": {"type": "string", "minLength": 1, "maxLength": 512},
            "description": "Verified regular files by relative name. remote_path and local_path are directories. Files resume independently under a shared deadline. "
            "Keep transfer_summary per call. Use remote_transfer_profile with transfer_summaries for "
            "overlap and explicit dependencies; never align different collection_interval.clock_id values.",
        }
        properties["report"] = {
            "enum": ["full", "changes"],
            "default": "full",
            "description": "For a file plan, changes omits reused artifacts and retains counts, new artifacts and failures.",
        }
        properties["batch_small_files"] = {
            "type": "boolean",
            "default": False,
            "description": "Group guarded reads of files through 3072 bytes with source Python and pinned atomic publication. An explicit per-file timeout uses individual transfers.",
        }
        properties["repair_ranges"] = {
            "type": "boolean",
            "default": False,
            "description": "Repair damaged blocks of large staged regular files using guarded random reads and verify the assembled SHA-256.",
        }
        properties["file_page"] = {
            "type": "object",
            "additionalProperties": False,
            "required": ["limit"],
            "properties": {
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_FILES},
            },
            "description": "Verify a slice in request order. Completion applies only to that page.",
        }
        properties["if_page_sha256"] = {
            "type": "string",
            "pattern": "^[a-f0-9]{64}$",
            "description": "For report=changes, omit identical failures when a fresh read matches the prior page_sha256 for the same plan and slice.",
        }
        properties["file_timeout_seconds"] = {
            "type": "integer",
            "minimum": 1,
            "maximum": 7200,
            "description": "Optional per-file transfer and verification budget inside the shared file-plan deadline.",
        }
        properties["file_sha256"] = {
            "type": "object",
            "maxProperties": MAX_FILES,
            "additionalProperties": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
            "description": "Optional independently known source SHA-256 by requested file name.",
        }
        properties["collection_identity"] = {
            "type": "object",
            "additionalProperties": False,
            "required": ["project_id", "task_id", "input_sha256", "source_version"],
            "properties": {
                "project_id": {"type": "string", "minLength": 1, "maxLength": 200},
                "task_id": {"type": "string", "minLength": 1, "maxLength": 200},
                "input_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                "source_version": {"type": "string", "minLength": 1, "maxLength": 200},
            },
            "description": "Caller-supplied project provenance, bound into the plan receipt identity.",
        }
        specs[index] = replace(spec, input_schema={**schema, "properties": properties})
        break
    return specs
