"""Remote command and transfer tool declarations with explicit host bindings."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from chem_compute_core.monitor_snapshot import MonitorSnapshotReceipt
from chem_mcp_shared import ToolSpec, remote_project_root_for_target, remote_read_path_blocker
from cluster_jobsub import JOBSUB_TOOL_PROPERTIES, remote_jobsub
from mcp_operation_values import checked_remote_root
from mcp_schemas import gaussian_submit_resources_schema as gaussian_submit_resources_schema
from mcp_schemas import object_schema as object_schema
from servers.remote_monitor_snapshot import MONITOR_MAX_JOB_IDS, MONITOR_MAX_WORKDIRS

ROOT_FIELDS = {
    "remote_run_command": "workdir",
    "remote_submit_short_smoke_job": "workdir",
    "remote_run_shell": "workdir",
    "remote_run_with_modules": "workdir",
    "remote_scheduler": "workdir",
    "remote_tail_scheduler_logs": "log_path",
    "remote_gaussian_tail_log": "log_path",
    "remote_gaussian_hash_check": "path",
    "remote_cancel_own_gaussian_job": "remote_workdir",
    "remote_stage_gaussian_bundle": "remote_workdir",
    "transfer_collect_task_artifacts_with_hash": "source_dir",
    "remote_checksum": "path",
    "remote_transfer_get": "remote_path",
    "remote_transfer_put": "remote_path",
    "remote_collect_vasp_artifacts": "remote_workdir",
    "remote_collect_gaussian_outputs": "remote_workdir",
    "remote_jobsub": "workdir",
    "remote_pack": "workdir",
}


def scoped_remote_tool(spec: ToolSpec) -> ToolSpec:
    # Multi-operand clients parse and check their own remote references.
    batch = spec.name in {"remote_sftp_batch", "remote_rsync", "remote_rclone"}
    field = ROOT_FIELDS.get(spec.name)
    if batch:
        field = "batch_lines" if spec.name == "remote_sftp_batch" else "destination"
    if not field:
        return spec
    properties = dict(spec.input_schema["properties"])
    properties["remote_root"] = {
        "type": "string", "minLength": 1,
        "description": "Absolute authorized project directory within the configured target scope.",
    }

    def scoped(arguments):
        if arguments.get("backend") == "local" or arguments.get("location") == "local":
            return spec.handler(arguments)
        configured, error = remote_project_root_for_target(arguments.get("target"))
        explicit = arguments.get("remote_root")
        root = explicit if explicit is not None else configured
        path = arguments.get(field)
        if root is None and error != "remote_project_roots_invalid":
            # Lease-bound collectors and host-only probes resolve their own scope.
            return spec.handler(arguments)
        if not error:
            root, error = checked_remote_root(root, configured)
        if not error and path and not batch:
            error = remote_read_path_blocker(path, remote_root=root)
        if error:
            return {
                "status": "BLOCK", "failure_class": "remote_path_policy",
                "blockers": [error], "field": field, "side_effects_executed": False,
                "next_step": f"Pass target and authorized absolute remote_root containing {field}.",
                "can_promote_to_success": False,
            }
        return spec.handler({**arguments, "remote_root": root})

    return replace(spec, handler=scoped, input_schema={**spec.input_schema, "properties": properties})


def remote_cluster_tools(_handlers: dict[str, Any]) -> list[ToolSpec]:
    specs = [
        *cluster_and_command_tools(_handlers),
        *scheduler_observation_tools(_handlers),
        *gaussian_execution_tools(_handlers),
        *engine_collection_tools(_handlers),
    ]
    return _handlers['remote_cluster_backend_contract']([scoped_remote_tool(s) for s in specs])


def cluster_and_command_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="remote_jobsub",
            description="Use the cluster's live jobsub command for its full software/version catalog, help, native menu batch answers, script preview, generation, and Slurm submission. Software and variant IDs are discovered at runtime. generate and submit reuse project authorization and preserve the generated .slurm, do.pbs and jobsub.log. submit requires input_hashes and returns the Slurm job ID.",
            input_schema=object_schema(JOBSUB_TOOL_PROPERTIES, required=["target", "action"]),
            handler=remote_jobsub,
        ),
        ToolSpec(
            name="remote_cluster_profile",
            description="Check local configuration and return historical hints if available. Missing scope or an invalid transport profile returns needs_configuration. No live probe.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "remote_root": {"type": "string"},
                }
            ),
            handler=_handlers['remote_cluster_profile'],
        ),
        ToolSpec(
            name="remote_targets",
            description="Return the configured remote target and concrete SSH config aliases. Pass a listed alias as target when no default is configured.",
            input_schema=object_schema({}),
            handler=_handlers['remote_cluster_tool_handler']("remote_targets"),
        ),
        ToolSpec(
            name="remote_run_command",
            description=(
                "Run a bounded read-only SSH probe. Use whoami or pwd with no args for account or physical directory. "
                "No ticket is needed. Supply remote_root when setting workdir."
            ),
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "executable": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                },
                required=["executable"],
            ),
            handler=_handlers['remote_run_command'],
        ),
        ToolSpec(
            name="remote_run_shell",
            description="Run a remote shell command through SSH for module, queue, and log operations.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "command": {"type": "string"},
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "expected_outputs": {"type": "array", "items": {"type": "string"}},
                    "resources": {"type": "object"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                },
                required=["command", "workdir"],
            ),
            handler=_handlers['remote_run_shell'],
        ),
        ToolSpec(
            name="remote_run_with_modules",
            description="Load remote environment modules and run a command in one SSH shell.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "modules": {"type": "array", "items": {"type": "string"}},
                    "executable": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "expected_outputs": {"type": "array", "items": {"type": "string"}},
                    "resources": {"type": "object"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                },
                required=["executable", "workdir"],
            ),
            handler=_handlers['remote_run_with_modules'],
        ),
        ToolSpec(
            name="remote_scheduler",
            description="Observe scheduler or cancel exact jobs. scancel requires exact job or array element IDs in args and their actual scheduler workdir. qdel requires one full PBS job ID, workdir and original pbs_ctime. Read-only Slurm sstat accepts one job or step ID and returns structured resource metrics. Generic sbatch/qsub submission requires an engine submission service.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "scheduler_command": {"type": "string"},
                    "pbs_ctime": {"type": "string", "minLength": 1, "description": "Original qstat -f -F json Jobs[full_id].ctime from the submission record."},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "resources": {"type": "object"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                },
                required=["scheduler_command"],
            ),
            handler=_handlers['remote_scheduler'],
        ),
    ]


def scheduler_observation_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="remote_slurm_queue",
            description="Read a Slurm queue with project/user filters. The timeout covers reconnects and expected-job rechecks. Partial results cannot establish absence.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "project_filter": {"type": "string"},
                    "engine": {"type": "string"},
                    "job_name_prefix": {"type": "string"},
                    "workdir_prefix": {"type": "string"},
                    "user": {"type": "string"},
                    "states": {"type": "array", "items": {"type": "string"}},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                    "fixture_stdout": {"type": "string"},
                    "scheduler_stdout": {"type": "string"},
                    "scheduler_match_count": {"type": "integer", "minimum": 0},
                    "expected_jobs": {
                        "type": "object", "additionalProperties": {"type": "string"},
                        "description": "Job ID to exact workdir. Recheck missing IDs once in chunks.",
                    },
                    "own_jobs_only": {"type": "boolean", "default": False,
                        "description": "Scope squeue to the effective remote user without guessing the account from the target alias."},
                    "expected_jobs_only": {
                        "type": "boolean", "default": False,
                        "description": "Read only 1-128 expected_jobs once, without accounting_job_ids. "
                            "For open_wait_unknown_job_ids, retry their exact original directory bindings.",
                    },
                    "accounting_job_ids": {
                        "type": "array", "minItems": 1, "maxItems": 2048, "uniqueItems": True,
                        "items": {"type": "string", "pattern": "^[0-9]+(_[0-9]+)?$"},
                        "description": "With own_jobs_only, include exact dated terminal allocations absent from the live queue. Verify workdirs before use.",
                    },
                },
            ),
            handler=_handlers['remote_cluster_tool_handler']("remote_slurm_queue"),
        ),
        ToolSpec(
            name="remote_node_status",
            description="Return Slurm nodes. cpus and cpu_state are raw sinfo values. For ordinary allocations use effective_cpus and schedulable_idle_cpus (null if unknown). slurm_real_memory_mib is configured RealMemory, not free RAM or guaranteed capacity. Set dedupe=false for partition rows, include_gpu=true for raw GRES and usage. Check parse_status and query.parse_failure_count. Missing GRES usage is unknown.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "nodes": {"type": "array", "items": {"type": "string"}},
                    "dedupe": {"type": "boolean", "default": True},
                    "include_gpu": {"type": "boolean", "default": False},
                    "full_node_only": {"type": "boolean"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                    "fixture_stdout": {"type": "string"},
                    "fixture_partition_stdout": {"type": "string"},
                },
            ),
            handler=_handlers['remote_cluster_tool_handler']("remote_node_status"),
        ),
        ToolSpec(
            name="remote_job_detail",
            description=(
                "Return parsed scheduler job details for one or more Slurm job IDs. "
                "StartTime and SubmitTime use the scheduler site's local time. A pending StartTime is a prediction. "
                "Conflicting allocation evidence preserves the controller row and marks accounting unavailable. "
                "Read observations_by_job for all probes and failed_by_job for unresolved reads. "
                "Check reconciliation_required_job_ids and exit_code_sources before accepting a terminal state. "
                "The timeout is shared across all controller and accounting queries. "
                "Results collected before the deadline remain available. If Slurm accounting is "
                "disabled or refuses connections, return any available controller records."
            ),
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "job_ids": {"type": "array", "items": {"type": "string"}},
                    "include_sacct": {"type": "boolean"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                    "fixture_stdout": {"type": "string"},
                },
                required=["job_ids"],
            ),
            handler=_handlers['remote_cluster_tool_handler']("remote_job_detail"),
        ),
        ToolSpec(
            name="remote_project_tree",
            description=(
                "List a bounded project tree including the root. mode is an octal permission string "
                "(e.g. 700 or 2750), absent on legacy records. Remote entries include owner. "
                "Only status=ok and truncated=false indicate a complete listing to max_depth. "
                "Symlinks are leaves and report their own mode."
            ),
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "project_root": {"type": "string"},
                    "max_depth": {"type": "integer", "minimum": 0, "maximum": 8},
                    "max_entries": {"type": "integer", "minimum": 1, "maximum": 2000},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                },
                required=["project_root"],
            ),
            handler=_handlers['remote_cluster_tool_handler']("remote_project_tree"),
        ),
        ToolSpec(
            name="remote_vasp_progress",
            description="Summarize bounded OUTCAR/OSZICAR/vasp.err progress for local or remote VASP workdirs.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "workdirs": {"type": "array", "items": {"type": "string"}},
                    "lines": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 500,
                        "default": 32,
                    },
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                    "fixture_stdout": {"type": "string"},
                },
                required=["workdirs"],
            ),
            handler=_handlers['remote_cluster_tool_handler']("remote_vasp_progress"),
        ),
        ToolSpec(
            name="remote_vasp_monitor_snapshot",
            description=(
                "Return one coherent bounded Slurm/VASP monitor observation with a single "
                "client timestamp and transport receipt. All batches share one deadline; "
                "completed evidence is retained with per-workdir timeout and failure results."
            ),
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "job_ids": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "maxItems": MONITOR_MAX_JOB_IDS,
                        "uniqueItems": True,
                    },
                    "workdirs": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "maxItems": MONITOR_MAX_WORKDIRS,
                        "uniqueItems": True,
                    },
                    "lines": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 500,
                        "default": 32,
                    },
                    "timeout_seconds": {
                        "type": "integer", "minimum": 1, "maximum": 300,
                        "description": "Total remote-read deadline shared by all batches, not a timeout per batch.",
                    },
                    "fixture_stdout": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "queue_workdir_prefix": {"type": "string"},
                    "status_only": {
                        "type": "boolean", "default": False,
                        "description": "Limit the queue to explicit job_ids. Read compact progress from exact workdirs, skipping pending-only directories, topology, images and duplicate log probes. Incompatible with parser, structure or convergence file requests.",
                    },
                    "include_parser_files": {"type": "boolean", "default": False},
                    "include_structure_files": {"type": "boolean", "default": False},
                    "inspection_terminal_workdirs": {
                        "type": "array", "items": {"type": "string", "minLength": 1},
                        "maxItems": MONITOR_MAX_WORKDIRS, "uniqueItems": True,
                        "description": "Evidence only. Final scans for this subset of workdirs and bounded windows for the rest. Omit for regular snapshots.",
                    },
                    "include_convergence_evidence": {
                        "type": "boolean", "default": False,
                        "description": "Read compact full-cycle VASP evidence after a native convergence/end marker. Terminal OUTCAR scans have up to 20 s plus 5 s startup within the shared deadline. Requires remote stdlib python3. Missing evidence remains unknown.",
                    },
                    "walltime_minimum_loops": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 10,
                    },
                }
            ),
            handler=_handlers['remote_cluster_tool_handler']("remote_vasp_monitor_snapshot"),
            output_schema={
                **MonitorSnapshotReceipt.model_json_schema(),
                "properties": {
                    **MonitorSnapshotReceipt.model_json_schema()["properties"],
                    "convergence_evidence": {"type": "object", "additionalProperties": {"type": "object"}},
                },
            },
            annotations={
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": True,
            },
            examples=(
                {
                    "target": "yzw-cluster",
                    "job_ids": ["41544"],
                    "workdirs": ["/home/gengzi/yzw/vasp/projects/example/run"],
                    "lines": 32,
                },
            ),
        ),
        ToolSpec(
            name="remote_task_layout_profile",
            description="Preview engine file roles and the shared layout under the configured target root or an authorized absolute remote_root within its scope. No directory creation.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "engine": {"type": "string"},
                    "remote_root": {"type": "string"},
                }
            ),
            handler=_handlers['remote_task_layout_profile'],
        ),
        ToolSpec(
            name="remote_task_path_plan",
            description="Plan canonical remote task directories under the target's configured root or an authorized absolute remote_root within its scope. Missing roots require configuration.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "engine": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "project_id": {"type": "string"},
                    "campaign_id": {"type": "string"},
                    "logical_task_id": {"type": "string"},
                    "stage_id": {"type": "string"},
                    "run_id": {"type": "string"},
                    "naming_policy": {"type": "string"},
                },
                required=["engine", "logical_task_id"],
            ),
            handler=_handlers['remote_task_path_plan'],
        ),
        ToolSpec(
            name="remote_task_path_audit",
            description="Audit a task directory against the shared layout. For local audits provide local remote_root and workdir paths. Remote audits require a configured target or fixture.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "engine": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "workdir": {"type": "string"},
                    "project_id": {"type": "string"},
                    "campaign_id": {"type": "string"},
                    "logical_task_id": {"type": "string"},
                    "stage_id": {"type": "string"},
                    "run_id": {"type": "string"},
                    "naming_policy": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                    "fixture_stdout": {"type": "string"},
                },
                required=["engine", "workdir"],
            ),
            handler=_handlers['remote_task_path_audit'],
        ),
        ToolSpec(
            name="remote_task_materialize_dirs",
            description="Create shallow calculations, analyses and exports directories and one named run, without a layout manifest file.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "engine": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "project_id": {"type": "string"},
                    "campaign_id": {"type": "string"},
                    "logical_task_id": {"type": "string"},
                    "stage_id": {"type": "string"},
                    "run_id": {"type": "string"},
                    "naming_policy": {"type": "string"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "resources": {"type": "object"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                },
                required=["engine", "logical_task_id"],
            ),
            handler=_handlers['remote_task_materialize_dirs'],
        ),
        ToolSpec(
            name="remote_tail_file",
            description="Tail a remote text log or output file through SSH.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "path": {"type": "string"},
                    "lines": {"type": "integer", "minimum": 1, "maximum": 5000},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "missing_policy": {
                        "type": "string",
                        "enum": ["required", "report", "not_applicable"],
                        "default": "required",
                    },
                },
                required=["path"],
            ),
            handler=_handlers['remote_tail_file'],
        ),
        ToolSpec(
            name="remote_stage_vasp_input_bundle",
            description="Retired overwrite-capable VASP staging entrypoint. Always blocks and directs callers to the immutable VASP staging service.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "local_bundle_dir": {"type": "string"},
                    "remote_workdir": {"type": "string"},
                    "manifest_path": {"type": "string"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                },
                required=["local_bundle_dir", "remote_workdir"],
            ),
            handler=_handlers['remote_stage_vasp_input_bundle'],
        ),
        ToolSpec(
            name="remote_submit_short_smoke_job",
            description="Run one fixed bounded hostname or whoami probe locally or remotely without scheduler submission.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "workdir": {"type": "string"},
                    "command": {
                        "type": "string",
                        "enum": ["hostname", "whoami"],
                        "default": "hostname",
                    },
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                    "resources": {"type": "object"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                },
                required=["workdir"],
            ),
            handler=_handlers['remote_submit_short_smoke_job'],
        ),
        ToolSpec(
            name="remote_tail_scheduler_logs",
            description="Tail scheduler logs under remote_root or read a local suffix (up to 8 MiB). Check truncated before interpreting local output.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "log_path": {"type": "string"},
                    "lines": {"type": "integer", "minimum": 1, "maximum": 5000},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                },
                required=["log_path"],
            ),
            handler=_handlers['remote_tail_scheduler_logs'],
        ),
    ]


def gaussian_execution_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="remote_submit_gaussian_slurm",
            description="Preview or submit one authorized Gaussian input with Slurm. Recheck the queue while holding the task directory reservation. Reconcile an unknown job before retrying.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "workdir": {"type": "string"},
                    "input_file": {"type": "string"},
                    "job_name": {"type": "string"},
                    "module": {"type": "string"},
                    "script_path": {"type": "string"},
                    "resources": gaussian_submit_resources_schema(),
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "dry_run": {"type": "boolean"},
                    "render_only": {"type": "boolean"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                },
                required=["workdir", "input_file"],
            ),
            handler=_handlers['remote_submit_gaussian_slurm'],
        ),
        ToolSpec(
            name="remote_submit_gaussian_pbs",
            description="Preview with dry_run or submit one Gaussian PBS job. One shared-memory host, cpus_per_task sets ppn, partition sets the queue. Walltime defaults to 00:10:00. Reconcile missing qsub receipts before retrying.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "workdir": {"type": "string"},
                    "input_file": {"type": "string"},
                    "job_name": {"type": "string"},
                    "module": {"type": "string"},
                    "script_path": {"type": "string"},
                    "resources": gaussian_submit_resources_schema(),
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "dry_run": {"type": "boolean"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                },
                required=["workdir", "input_file"],
            ),
            handler=_handlers['remote_submit_gaussian_pbs'],
        ),
        ToolSpec(
            name="remote_submit_canonical_gaussian_task",
            description="Preflight a Gaussian task and submit on authorized Slurm resources. Specify input_file if more than one .gjf or .com exists. Bind its digest and preserve any returned job ID, including on REVIEW.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "workdir": {"type": "string"},
                    "input_file": {"type": "string"},
                    "logical_task_id": {"type": "string"},
                    "stage_id": {"type": "string"},
                    "run_id": {"type": "string"},
                    "task_family": {"type": "string"},
                    "naming_policy": {"type": "string"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "project_operation": {"type": "string"},
                    "project_root": {"type": "string"},
                    "authorized_nodes": {"type": "array", "items": {"type": "string"}},
                    "partition_candidates": {"type": "array", "items": {"type": "string"}},
                    "resources": gaussian_submit_resources_schema(),
                    "module": {"type": "string"},
                    "executable": {"type": "string"},
                    "script_name": {"type": "string"},
                    "provenance_name": {"type": "string"},
                    "scratch_root": {"type": "string"},
                    "queue_allowed": {"type": "boolean"},
                    "allow_pending": {"type": "boolean"},
                    "dry_run": {"type": "boolean"},
                    "render_only": {"type": "boolean"},
                    "supersedes_job_ids": {"type": "array", "items": {"type": "string"}},
                    "recovery_reason": {"type": "string"},
                    "recovery_proposal": {"type": "object"},
                    "recovery_parent_task_id": {"type": "string"},
                    "recovery_parent_run_id": {"type": "string"},
                    "recovery_parent_attempt_id": {"type": "string"},
                    "recovery_parent_state": {"type": "string"},
                    "recovery_dependency_states": {"type": "array", "items": {"type": "string"}},
                    "recovery_isolated_scope": {"type": "string"},
                    "recovery_authorization_ref": {"type": "string"},
                    "recovery_snapshot_id": {"type": "string"},
                    "recovery_snapshot_sha256": {
                        "type": "string",
                        "pattern": "^[0-9a-f]{64}$",
                    },
                    "recovery_snapshot_fresh": {"type": "boolean"},
                    "recovery_new_attempt_id": {"type": "string"},
                    "recovery_prior_attempt_ids": {"type": "array", "items": {"type": "string"}},
                    "recovery_attempts_used": {"type": "integer", "minimum": 0},
                    "recovery_corrections_used": {"type": "integer", "minimum": 0},
                    "fixture_recovery_input_sha256": {
                        "type": "string",
                        "pattern": "^[0-9a-f]{64}$",
                    },
                    "local_or_remote_ledger_path": {"type": "string"},
                    "ledger_backend": {
                        "type": "string",
                        "enum": ["local", "remote"],
                        "description": "Ledger location, independent of compute backend. Defaults to compute backend; legacy Windows paths remain local. Use local explicitly for a Mac/Linux client path.",
                    },
                    "verbose": {"type": "boolean"},
                    "include_script_preview": {"type": "boolean"},
                    "include_provenance": {"type": "boolean"},
                    "include_execution": {"type": "boolean"},
                    "fixture_sinfo_stdout": {"type": "string"},
                    "fixture_squeue_stdout": {"type": "string"},
                    "fixture_preflight_stdout": {"type": "string"},
                    "fixture_link0_text": {"type": "string"},
                    "fixture_module_probe_stdout": {"type": "string"},
                    "fixture_module_probe_stderr": {"type": "string"},
                    "fixture_module_probe_exit_code": {"type": "integer"},
                    "fixture_sbatch_stdout": {"type": "string"},
                    "fixture_scontrol_stdout": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                },
                required=["workdir"],
            ),
            handler=_handlers['remote_submit_canonical_gaussian_task'],
        ),
        ToolSpec(
            name="remote_gaussian_adapt_node_resume_package",
            description="Rewrite Gaussian node-resume submission packages for 48/52/64/104 node classes while preserving provenance.",
            input_schema=object_schema(
                {
                    "package_path": {"type": "string"},
                    "output_dir": {"type": "string"},
                    "node_classes": {"type": "array", "items": {"type": "string"}},
                    "resources_by_class": {"type": "object"},
                    "manifest_glob": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                },
                required=["package_path"],
            ),
            handler=_handlers['remote_gaussian_adapt_node_resume_package'],
        ),
        ToolSpec(
            name="remote_gaussian_status",
            description="Return scheduler status for Gaussian job IDs or job names.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "job_ids": {"type": "array", "items": {"type": "string"}},
                    "include_sacct": {"type": "boolean"},
                    "job_name": {"type": "string"},
                    "fixture_stdout": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                }
            ),
            handler=_handlers['remote_gaussian_status'],
        ),
        ToolSpec(
            name="remote_gaussian_tail_log",
            description="Tail a Gaussian log file locally or remotely.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "log_path": {"type": "string"},
                    "lines": {"type": "integer", "minimum": 1, "maximum": 5000},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                },
                required=["log_path"],
            ),
            handler=_handlers['remote_gaussian_tail_log'],
        ),
        ToolSpec(
            name="remote_cancel_own_gaussian_job",
            description="Request cancellation of an exact owned Gaussian job. Reconcile cancel_requested or cancel_unconfirmed against scheduler terminal evidence before any retry.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "scheduler": {"type": "string"},
                    "job_id": {"type": "string"},
                    "pbs_ctime": {"type": "string", "minLength": 1, "description": "Required for PBS with full server-qualified job_id. Supply original qstat ctime."},
                    "remote_workdir": {"type": "string"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "resources": {"type": "object"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                },
                required=["job_id"],
            ),
            handler=_handlers['remote_cancel_own_gaussian_job'],
        ),
        ToolSpec(
            name="remote_gaussian_cleanup_scratch",
            description="Remove one explicitly authorized owned Gaussian run scratch directory. Supply an absolute physical path for a finished job. Never pass a shared scratch root.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "scratch_path": {"type": "string"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                },
                required=["scratch_path"],
            ),
            handler=_handlers['remote_gaussian_cleanup_scratch'],
        ),
        ToolSpec(
            name="remote_gaussian_module_probe",
            description="Probe remote Gaussian module and utility availability without submitting a job.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "module": {"type": "string"},
                    "utilities": {"type": "array", "items": {"type": "string"}},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                }
            ),
            handler=_handlers['remote_gaussian_module_probe'],
        ),
        ToolSpec(
            name="remote_gaussian_scratch_check",
            description="Check a writable Gaussian scratch directory and free space. Omit scratch_path to probe the remote $GAUSS_SCRDIR. An unset or unconfirmed path blocks the check.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "scratch_path": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                }
            ),
            handler=_handlers['remote_gaussian_scratch_check'],
        ),
        ToolSpec(
            name="remote_rehome_own_pending_gaussian_job",
            description="Dry-run plan for safely replacing an own pending Gaussian job on another node/partition.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "job_id": {"type": "string"},
                    "target_node": {"type": "string"},
                    "target_partition": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "dry_run": {"type": "boolean"},
                    "fixture_job_detail_stdout": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                required=["job_id", "target_node", "target_partition"],
            ),
            handler=_handlers['remote_rehome_own_pending_gaussian_job'],
        ),
    ]


def engine_collection_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="remote_collect_vasp_artifacts",
            description=(
                "Compatibility entry exposed by chem-remote-cluster for VASP artifact "
                "collection; delegates to the shared remote-transfer collector."
            ),
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_workdir": {"type": "string"},
                    "local_dir": {"type": "string"},
                    "artifact_names": {"type": "array", "items": {"type": "string"}},
                    "dry_run": {"type": "boolean"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "project_operation": {"type": "string"},
                    "project_root": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                },
                required=["remote_workdir", "local_dir"],
            ),
            handler=_handlers['remote_collect_vasp_artifacts'],
        ),
        *_handlers['vasp_remote_cluster_proxy_tools'](),
    ]


def remote_transfer_tools(_handlers: dict[str, Any]) -> list[ToolSpec]:
    specs = [
        ToolSpec(
            name="remote_transfer_profile",
            description="Return local transfer tools, or summarize concurrent collection calls from "
                        "transfer_summary receipts without connecting. 并发回收累计耗时、区间并集及依赖关键路径。",
            input_schema=object_schema({
                "transfer_summaries": {
                    "type": "object", "minProperties": 1, "maxProperties": 512,
                    "additionalProperties": {"type": "object"},
                    "description": "Each distinct call label maps to one transfer_summary from a file plan "
                                   "or vasp_collection. Include only calls required for this delivery.",
                },
                "dependencies": {
                    "type": "object", "maxProperties": 512,
                    "additionalProperties": {"type": "array", "items": {"type": "string"},
                                             "uniqueItems": True, "maxItems": 512},
                    "description": "Every label maps to its required predecessors (empty list for none). "
                                   "Omit if unknown. Critical path excludes gaps and parsing.",
                },
            }),
            handler=_handlers['remote_transfer_profile'],
        ),
        ToolSpec(
            name="remote_transfer_get",
            description="Fetch a remote file or directory to the local machine using scp, sftp, rsync, or rclone.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "remote_path": {"type": "string"},
                    "local_path": {"type": "string"},
                    "expected_sha256": {
                        "type": "string", "pattern": "^[a-f0-9]{64}$",
                        "description": "Known source digest for resumable OUTCAR, OSZICAR or vasprun.xml downloads. Optional with incremental.",
                    },
                    "incremental": {
                        "type": "boolean",
                        "description": "Probe and verify a resumable snapshot of OUTCAR, OSZICAR or vasprun.xml. Use a fresh local_path for each revision.",
                    },
                    "previous_local_path": {
                        "type": "string", "minLength": 1,
                        "description": "Reuse an earlier snapshot under allowed_local_root after remote prefix verification. Implies incremental. Use a new destination.",
                    },
                    "method": {"type": "string"},
                    "create_parents": {"type": "boolean"},
                    "allowed_local_root": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "expected_outputs": {"type": "array", "items": {"type": "string"}},
                },
                required=["remote_path", "local_path", "allowed_local_root"],
            ),
            handler=_handlers['remote_transfer_get'],
        ),
        ToolSpec(
            name="remote_transfer_put",
            description="Send a local file or directory to the remote machine using scp, sftp, rsync, or rclone.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "local_path": {"type": "string"},
                    "remote_path": {"type": "string"},
                    "method": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "expected_outputs": {"type": "array", "items": {"type": "string"}},
                    "resources": {"type": "object"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                },
                required=["local_path", "remote_path"],
            ),
            handler=_handlers['remote_transfer_put'],
        ),
        ToolSpec(
            name="remote_rsync",
            description="Upload with rsync. For an absolute local source, workdir defaults to its parent. Relative sources require workdir.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "source": {"type": "string"},
                    "destination": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "expected_outputs": {"type": "array", "items": {"type": "string"}},
                    "resources": {"type": "object"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                },
                required=["source", "destination"],
            ),
            handler=_handlers['remote_rsync'],
        ),
        ToolSpec(
            name="remote_sftp_batch",
            description="Run explicit SFTP batch lines against the remote target.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "batch_lines": {"type": "array", "items": {"type": "string"}},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "expected_outputs": {"type": "array", "items": {"type": "string"}},
                    "resources": {"type": "object"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                },
                required=["batch_lines"],
            ),
            handler=_handlers['remote_sftp_batch'],
        ),
        ToolSpec(
            name="remote_rclone",
            description="Run rclone with explicit paths and options. For an absolute local source, workdir defaults to its parent. Relative sources require workdir.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "subcommand": {"type": "string"},
                    "source": {"type": "string"},
                    "destination": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "expected_outputs": {"type": "array", "items": {"type": "string"}},
                    "resources": {"type": "object"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                },
                required=["subcommand"],
            ),
            handler=_handlers['remote_rclone'],
        ),
        ToolSpec(
            name="remote_checksum",
            description="Compute a local or remote checksum for transfer verification.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "location": {"type": "string"},
                    "path": {"type": "string"},
                    "algorithm": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                },
                required=["location", "path"],
            ),
            handler=_handlers['remote_checksum'],
        ),
        ToolSpec(
            name="remote_pack",
            description="Create a tar archive on the remote machine for artifact collection.",
            input_schema=object_schema(
                {
                    "target": {"type": "string"},
                    "archive_path": {"type": "string"},
                    "paths": {"type": "array", "items": {"type": "string"}},
                    "workdir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "expected_outputs": {"type": "array", "items": {"type": "string"}},
                    "resources": {"type": "object"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                },
                required=["archive_path", "paths"],
            ),
            handler=_handlers['remote_pack'],
        ),
        ToolSpec(
            name="remote_collect_vasp_artifacts",
            description="Collect selected VASP artifacts from remote/local workdir to local directory.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_workdir": {"type": "string"},
                    "local_dir": {"type": "string"},
                    "artifact_names": {"type": "array", "items": {"type": "string"}},
                    "dry_run": {"type": "boolean"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "project_operation": {"type": "string"},
                    "project_root": {"type": "string"},
                    "resources": {"type": "object"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                },
                required=["remote_workdir", "local_dir"],
            ),
            handler=_handlers['remote_collect_vasp_artifacts'],
        ),
        ToolSpec(
            name="transfer_collect_task_artifacts_with_hash",
            description="Collect task artifacts with SHA-256 hashes.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "source_dir": {"type": "string"},
                    "local_dir": {"type": "string"},
                    "artifact_names": {"type": "array", "items": {"type": "string"}},
                    "record_manifest": {"type": "boolean", "default": False, "description": "Also save the receipt to disk. An explicit manifest_path opts in unless disabled."},
                    "manifest_path": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "resources": {"type": "object"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                },
                required=["source_dir", "local_dir"],
            ),
            handler=_handlers['transfer_collect_task_artifacts_with_hash'],
        ),
        ToolSpec(
            name="remote_stage_gaussian_bundle",
            description="Stage a Gaussian input bundle to a local or remote workdir with a receipt.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "local_bundle_dir": {"type": "string"},
                    "remote_workdir": {"type": "string"},
                    "record_manifest": {"type": "boolean", "default": False, "description": "Also save the receipt to disk. An explicit manifest_path opts in unless disabled."},
                    "manifest_path": {"type": "string"},
                    "recursive": {"type": "boolean"},
                    "runtime_files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Additional required runtime dependencies, relative to local_bundle_dir. Defaults to Gaussian inputs and their referenced local checkpoints.",
                    },
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                },
                required=["local_bundle_dir", "remote_workdir"],
            ),
            handler=_handlers['remote_stage_gaussian_bundle'],
        ),
        ToolSpec(
            name="remote_collect_gaussian_outputs",
            description="Collect Gaussian log/checkpoint/fchk/cube outputs to a local directory.",
            input_schema=object_schema(
                {
                    "record_manifest": {"type": "boolean", "default": False, "description": "Also save gaussian_collect_manifest.json in local_dir."},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_workdir": {"type": "string"},
                    "local_dir": {"type": "string"},
                    "artifact_names": {"type": "array", "items": {"type": "string"}},
                    "recursive": {"type": "boolean"},
                    "resources": {"type": "object"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "project_operation": {"type": "string"},
                    "project_root": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                },
                required=["remote_workdir", "local_dir"],
            ),
            handler=_handlers['remote_collect_gaussian_outputs'],
        ),
        ToolSpec(
            name="remote_gaussian_hash_check",
            description="Compute local or remote Gaussian artifact hashes for transfer verification.",
            input_schema=object_schema(
                {
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "path": {"type": "string"},
                    "algorithm": {"type": "string"},
                    "resources": {"type": "object"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                },
                required=["path"],
            ),
            handler=_handlers['remote_gaussian_hash_check'],
        ),
    ]
    return [scoped_remote_tool(s) for s in specs]
