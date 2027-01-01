"""Monitor tool declaration over the existing control and request schemas."""
from __future__ import annotations

from chem_mcp_shared import JsonDict, ToolSpec, object_schema
from monitor_notifications import notification_schema
from project_monitor_config import _scientific_profile_schema
from project_monitor_control import _guarded
from project_monitor_review import REVIEW_SCHEMA
from project_monitor_values import (
    MAX_JOB_IDS,
    MAX_POLL_SECONDS,
    MAX_RUNTIME_SECONDS,
    MAX_TASK_REFS,
    MAX_WORKDIRS,
    WAKEUP_EVENT_TYPE_NAMES,
)


def background_monitor_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="chem_compute_background_monitor",
            description=(
                "Start or control a bounded detached read-only monitor. The default vasp mode observes "
                "Slurm plus VASP progress and markers; monitor_kind=slurm observes exact Slurm job IDs "
                "for any engine without reading calculation files. Selected events go to the bound Codex thread "
                "after debounce. Choose delivery_mode independently of notification_profile. update changes it "
                "in place. queued, steered and started await acknowledgement. For uncertain delivery check the "
                "original thread and events before acting. Never send a second copy. Agent chooses notification_profile "
                "without a user menu; auto records its effective choice. For action=start, always pass "
                "the exact project_root, target, job_ids, and (for VASP mode) remote_root plus workdirs "
                "under that root; monitor_id is returned for later actions. update preserves ID, deadline and bindings. "
                "For a deadline-expired incomplete observation, recover with an explicit max_seconds "
                "to renew the same monitor. This does not extend job time or submit a job. "
                "Chinese wake messages put readable progress and next steps first and tool references below. status "
                "returns trend_sample_counts and latest_snapshot_ref for direct action=snapshot use. "
                "The latest reference is null until a sample matches the current selection. "
                "On monitor_not_found check the project, evidence root and monitor_authority against registration. "
                "Event snapshot_refs are SHA-256 verified. "
                "Use assess_events for read-only per-type rates from explicit event IDs, "
                "no-alert windows and independent labels. It never sends notifications. "
                "Sampling is silent; the worker never submits, cancels, restarts, "
                "or writes to remote calculation directories. Scheduler completion does not establish "
                "scientific success."
            ),
            input_schema={
                **object_schema(
                    {
                    "action": {"type": "string", "enum": ["start", "update", "status", "events", "snapshot", "acknowledge", "stop", "recover", "recover_all", "assess_events"]},
                    "review_samples": REVIEW_SCHEMA,
                    "monitor_id": {"type": "string"},
                    "event_id": {"type": "string"},
                    "snapshot_ref": {
                        "type": "string",
                        "description": "chem-monitor://<monitor_id>/latest or a snapshot SHA-256 reference from status/events.",
                    },
                    "evidence_root": {"type": "string"},
                    "monitor_kind": {"type": "string", "enum": ["vasp", "slurm"], "default": "vasp"},
                    "project_root": {"type": "string", "description": "Exact local project root. Required at start. For recover_all, limits recovery to this project; omit for all projects. A delivery_mode-only update can omit it for a unique monitor on this SDK thread or an explicitly configured project."},
                    "codex_thread_id": {
                        "type": "string",
                        "description": "Codex thread identifier for event delivery. SDK calls bind this to host-provided request metadata. Slurm mode requires an explicit request binding or caller argument and never infers a chat from shared process environment; only legacy direct VASP calls may use the validated CODEX_THREAD_ID compatibility source.",
                    },
                    "target": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "queue_workdir_prefix": {"type": "string"},
                    "job_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": MAX_JOB_IDS, "uniqueItems": True},
                    "task_ref": {"type": "string", "maxLength": 4096},
                    "task_refs": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1, "maxLength": 4096},
                        "maxItems": MAX_TASK_REFS,
                        "uniqueItems": True,
                    },
                    "workdirs": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_WORKDIRS, "uniqueItems": True},
                    "poll_seconds": {"type": "integer", "minimum": 15, "maximum": MAX_POLL_SECONDS, "default": 180},
                    **notification_schema(),
                    "max_seconds": {"type": "integer", "minimum": 60, "maximum": MAX_RUNTIME_SECONDS,
                                    "description": "Start defaults to 86400. Recovery of an expired monitor "
                                                   "requires an explicit duration at least as long as poll_seconds."},
                    "stall_after": {
                        "type": "integer",
                        "minimum": 3,
                        "maximum": 128,
                        "description": "VASP mode only; when omitted, the runtime uses 6 observations.",
                    },
                    "walltime_minimum_loops": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "description": "VASP mode only; when omitted, the runtime uses 10 loops. Emit a read-only walltime-risk event when the most recent OUTCAR LOOP time times this count exceeds the remaining finite Slurm TimeLimit. This is an estimate, not a convergence or completion prediction.",
                    },
                    "wake_on": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(WAKEUP_EVENT_TYPE_NAMES)},
                        "uniqueItems": True,
                        "description": "Candidate wake types, further filtered by debounce/cooldown. Omitted uses the effective profile; explicit list without a profile selects custom. [] records without waking.",
                    },
                    "scientific_profile": {
                        "description": (
                            "Optional evidence-bound VASP scientific monitor profile. "
                            "The intact-adsorbate profile requires explicit atom mapping, "
                            "required bonds, per-bond distance criteria, evidence refs, and "
                            "one exact remote workdir. It only alerts; it never stops or repairs jobs."
                        ),
                        **_scientific_profile_schema(),
                        "type": ["object", "null"],
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 100},
                    "unhandled_only": {"type": "boolean", "default": True},
                    "event_ids": {"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1, "maxItems": 100, "uniqueItems": True,
                                  "description": "Filter events to a notification's IDs or acknowledge exactly those already processed."},
                    },
                    required=["action"],
                ),
                "allOf": [
                    {
                        "if": {"properties": {"action": {"const": "assess_events"}}},
                        "then": {"required": ["project_root", "monitor_id", "review_samples"]},
                        "else": {"not": {"required": ["review_samples"]}},
                    },
                    {
                        "if": {
                            "properties": {
                                "action": {"const": "start"},
                                "monitor_kind": {"const": "slurm"},
                            },
                            "required": ["action", "monitor_kind"],
                        },
                        "then": {
                            "required": ["project_root", "target", "job_ids", "monitor_kind"]
                        },
                    },
                    {
                        "if": {
                            "properties": {"action": {"const": "start"}},
                            "required": ["action"],
                        },
                        "then": {
                            "if": {
                                "properties": {"monitor_kind": {"const": "slurm"}},
                                "required": ["monitor_kind"],
                            },
                            "else": {"required": ["project_root", "target", "remote_root", "job_ids"]},
                        },
                    }
                ],
            },
            handler=_guarded,
            annotations={
                "title": "Control a background compute monitor",
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": False,
                "openWorldHint": True,
            },
        )
    ]


def submission_monitor_options_schema() -> JsonDict:
    return object_schema({
        **notification_schema(),
        "wake_on": {"type": "array", "items": {"type": "string", "enum": list(WAKEUP_EVENT_TYPE_NAMES)}, "uniqueItems": True},
        "scientific_profile": _scientific_profile_schema(schema_path="#/properties/monitor_options/properties/scientific_profile"),
        "stall_after": {"type": "integer", "minimum": 3, "maximum": 128},
        "walltime_minimum_loops": {"type": "integer", "minimum": 1, "maximum": 100},
    })
