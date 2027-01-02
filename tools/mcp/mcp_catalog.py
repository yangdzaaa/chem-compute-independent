"""Router tool declarations with explicit callable bindings from the host."""
from __future__ import annotations

from typing import Any

from canonical_parsing import canonical_parser_schema
from chem_compute_core.execution_lifecycle import ExecutionActionKind
from chem_compute_core.execution_mode import (
    ExecutionMode,
    active_execution_mode,
    configured_execution_mode,
)
from chem_compute_md.msd_profile import GromacsMsdParameters
from chem_compute_md.rdf_profile import GromacsRdfParameters
from chem_mcp_shared import JsonDict, ToolSpec
from cluster_jobsub import JOBSUB_SCHEMA
from mcp_campaign_tools import campaign_budget_schema
from mcp_profiles import MCP_DISCOVERY_DETAILS as MCP_DISCOVERY_DETAILS
from mcp_profiles import MCP_DISCOVERY_STAGE_TOOLS as MCP_DISCOVERY_STAGE_TOOLS
from mcp_profiles import REGISTERED_RECIPE_IDS as REGISTERED_RECIPE_IDS
from mcp_schemas import mcp_discovery_output_schema as mcp_discovery_output_schema
from mcp_schemas import mcp_invocation_output_schema as mcp_invocation_output_schema
from mcp_schemas import neb_restart_schema
from mcp_schemas import object_schema as object_schema
from mcp_schemas import passthrough_object_schema as passthrough_object_schema
from mcp_schemas import project_facade_output_schema as project_facade_output_schema
from mcp_schemas import (
    remote_collection_source_attestation_schema as remote_collection_source_attestation_schema,
)
from project_background import background_monitor_tools, submission_monitor_options_schema
from project_tasks import TASK_INTENT_SCHEMA
from servers.adsorption_policy_schema import adsorption_policy_schema_properties
from servers.authorization import execution_source_schema
from servers.vasp_catalog import periodic_sampling_properties, vasp_structure_selection_properties
from vasp_run_inspection import inspection_options, trajectory_bonds_schema


def _vasp_parse_options():
    return {
        "bonds": trajectory_bonds_schema(),
        "include_force_reference": {
            "type": "boolean", "default": False,
            "description": "Include first SCF-converged ionic step 1 raw forces with OUTCAR geometry and POSCAR mask, or null if unavailable.",
        },
        "adsorbate_indices_1based": {
            "type": "array", "items": {"type": "integer", "minimum": 1},
            "minItems": 1, "uniqueItems": True,
        },
        "surface_normal": {
            "type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
        },
        "reuse_parsed": {
            "type": "boolean", "default": True,
            "description": "Reuse verified VASP and native Gaussian (use_cclib=false) observations for matching bytes and parser options.",
        },
    }


def materials_project_router_tools(_handlers: dict[str, Any]) -> list[ToolSpec]:
    def delegate(structure_tool: str):
        def call(arguments: JsonDict) -> JsonDict:
            mode = active_execution_mode() or configured_execution_mode()
            result = _handlers['chem_compute_call_tool'](
                {
                    "server": "structure",
                    "tool": structure_tool,
                    "arguments": dict(arguments),
                    "execution_mode": mode.value,
                }
            )
            if result.get("call_status") != "ok":
                error = result.get("error")
                error = error if isinstance(error, dict) else {}
                return {
                    "status": result.get("result_status") or "failed",
                    "blockers": [error.get("code") or "materials_project_tool_call_failed"],
                    "details": error.get("details") or {},
                }
            payload = result.get("result")
            return payload if isinstance(payload, dict) else {"status": "unknown"}

        return call

    common_annotations = {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    }
    return [
        ToolSpec(
            name="chem_compute_mp_status",
            description=(
                "Check MP SDK, API key, network, and live authentication independently "
                "through the internal structure tools."
            ),
            input_schema=object_schema({}),
            handler=delegate("mp_status"),
            annotations={"title": "Check Materials Project access", **common_annotations},
        ),
        ToolSpec(
            name="chem_compute_mp_search",
            description=(
                "Search Materials Project by formula, chemical system, or comma-delimited "
                "Robocrystallographer keywords."
            ),
            input_schema=object_schema(
                {"query": {"type": "string", "minLength": 1}}, required=["query"]
            ),
            handler=delegate("mp_search"),
            annotations={"title": "Search Materials Project", **common_annotations},
        ),
        ToolSpec(
            name="chem_compute_mp_fetch",
            description="Fetch one Materials Project entry by ID, formula, or chemical system.",
            input_schema=object_schema(
                {"idx": {"type": "string", "minLength": 1}}, required=["idx"]
            ),
            handler=delegate("mp_fetch"),
            annotations={"title": "Fetch a Materials Project entry", **common_annotations},
        ),
        ToolSpec(
            name="chem_compute_mp_fetch_many",
            description=(
                "Fetch Materials Project entries for at most 100 comma-separated IDs, formulas, "
                "or chemical systems."
            ),
            input_schema=object_schema(
                {
                    "str_idxs": {"type": "string", "minLength": 1},
                    "limit_one_per_chemsys": {"type": "boolean", "default": False},
                },
                required=["str_idxs"],
            ),
            handler=delegate("mp_fetch_many"),
            annotations={"title": "Fetch Materials Project entries", **common_annotations},
        ),
        ToolSpec(
            name="chem_compute_mp_fetch_all",
            description=(
                "Fetch all Materials Project summary entries with the official MCP metadata "
                "fields. The result may be very large."
            ),
            input_schema=object_schema({}),
            handler=delegate("mp_fetch_all"),
            annotations={"title": "Fetch all Materials Project summaries", **common_annotations},
        ),
        ToolSpec(
            name="chem_compute_mp_get_phase_diagram_from_elements",
            description="Get an MP phase diagram for a chemical system.",
            input_schema=object_schema(
                {
                    "elements": {"type": "string", "minLength": 1},
                    "thermo_type": {
                        "type": "string",
                        "enum": ["GGA_GGA+U", "GGA_GGA+U_R2SCAN", "R2SCAN"],
                        "default": "GGA_GGA+U_R2SCAN",
                    },
                },
                required=["elements"],
            ),
            handler=delegate("mp_get_phase_diagram_from_elements"),
            annotations={"title": "Get Materials Project phase diagram", **common_annotations},
        ),
    ]


def compute_router_tools(_handlers: dict[str, Any]) -> list[ToolSpec]:
    from chem_compute_vasp.modeling import StructureScreeningWorkflowRequest
    from servers.vasp_submission_outputs import SubmissionOutputsRequest

    native_output_schema = SubmissionOutputsRequest.model_json_schema()
    native_output_definitions = native_output_schema.pop("$defs", {})
    source_attestation_schema = remote_collection_source_attestation_schema()
    source_attestation_definitions = source_attestation_schema.pop("$defs", {})
    return [
        *router_discovery_tools(_handlers),
        *project_prepare_tools(_handlers, StructureScreeningWorkflowRequest),
        *project_action_tools(_handlers, native_output_definitions, native_output_schema, source_attestation_definitions, source_attestation_schema),
        *real_run_tools(_handlers, native_output_definitions, native_output_schema, source_attestation_definitions, source_attestation_schema),
        *campaign_tools(_handlers),
        *research_tools(_handlers),
        *advice_tools(_handlers),
    ]


def router_discovery_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="chem_compute_list_servers",
            description=(
                "List Chem Compute routes. compact=true (Codex default) includes skill_binding. "
                "计算入口不明时按返回的 root 查 chem-real-compute-orchestration/SKILL.md 开头。"
            ),
            input_schema=object_schema({"compact": {"type": "boolean"}}),
            handler=_handlers['chem_compute_list_servers'],
        ),
        ToolSpec(
            name="chem_compute_authority_status",
            description=(
                "Read the current project authorization setup. This is read-only and reports "
                "the safe project/evidence/database paths and a next-step diagnosis when "
                "persistent authority is unavailable."
            ),
            input_schema=object_schema({}),
            handler=_handlers['chem_compute_authority_status'],
            annotations={
                "title": "Check project authorization setup",
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        ),
        ToolSpec(
            name="chem_compute_list_tools",
            description=(
                "Use query alone to search all domains, or scope it by server or search_servers. Use selections for exact "
                "input schemas across servers in one call. Project tools use server=chem-compute. "
                "Codex defaults to pages of 16 or named input schemas. Reuse via if_schema_version."
            ),
            input_schema=object_schema(
                {
                    "server": {"type": "string"},
                    "search_servers": {
                        "type": "array", "minItems": 1, "maxItems": 8, "uniqueItems": True,
                        "items": {"type": "string", "minLength": 1},
                        "description": "Search these domains in order. With stage=analyze, md means md-analysis. Omit server and named selections.",
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100,
                              "description": "Requested page size. Default 16, capped at 32. Continue with next_call."},
                    "offset": {"type": "integer", "minimum": 0,
                               "description": "Catalog page offset. Continue with next_call."},
                    "catalog_version": {"type": "string", "pattern": "^[a-f0-9]{64}$",
                                        "description": "Pin ordered search membership across pages."},
                    "text_mode": {
                        "type": "string", "enum": ["full", "summary"],
                        "description": (
                            "Use summary for structured clients. Codex avoids duplicated text by default. "
                            "For large Codex results, use delivery.next_call to read exact fields."
                        ),
                    },
                    "query": {
                        "type": "string", "minLength": 1, "maxLength": 128,
                        "description": "Match all words in tool name, description or exact input field and operation names. An unsegmented Chinese question can also match distinct phrases in a description. Omit tool and tools.",
                    },
                    "selections": {
                        "type": "object", "minProperties": 1, "maxProperties": 32,
                        "additionalProperties": {
                            "type": "array", "minItems": 1, "maxItems": 32, "uniqueItems": True,
                            "items": {"type": "string", "minLength": 1, "pattern": r"\S"},
                        },
                        "description": "Map server names to lists of tools (32 total). Replaces server, tool, tools, query and stage. Defaults to input.",
                    },
                    "tool": {
                        "type": "string", "minLength": 1, "pattern": r"\S",
                        "description": "One canonical tool name. Set detail=full for examples and outputs.",
                    },
                    "tools": {
                        "type": "array", "minItems": 1, "maxItems": 32, "uniqueItems": True,
                        "items": {"type": "string", "minLength": 1, "pattern": r"\S"},
                        "description": "Ordered tool names on one server. Omit tool.",
                    },
                    "allow_partial": {
                        "type": "boolean", "default": False,
                        "description": "For named selections, return the exact definitions found alongside diagnostics for unknown tool names.",
                    },
                    "detail": {
                        "type": "string",
                        "enum": [*MCP_DISCOVERY_DETAILS, "names"],
                        "description": (
                            "index (alias names) lists tools, summary lists fields and batch capabilities, input returns complete inputSchema, "
                                "contract includes input and output definitions with annotations. "
                                "full also includes defaults, aliases and schema-valid examples when available."
                        ),
                    },
                    "stage": {"type": "string", "enum": list(MCP_DISCOVERY_STAGE_TOOLS)},
                    "if_schema_version": {
                        "type": "string",
                        "description": "Reuse the cached response for this exact query if its version matches.",
                    },
                    "known_tool_versions": {
                        "type": "object", "minProperties": 1, "maxProperties": 32,
                        "additionalProperties": {
                            "type": "object", "minProperties": 1, "maxProperties": 32,
                            "additionalProperties": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                        },
                        "description": (
                            "Map server and canonical tool names to retained per-tool schema_version values "
                                "(32 total). Use with named selections or paged search at the same detail and mode. "
                            "Matching items appear in reused_tools. Omit if_schema_version."
                        ),
                    },
                    "refresh": {
                        "type": "boolean",
                        "default": False,
                        "description": "Refresh discovery after a tool list or schema change.",
                    },
                    "execution_mode": {
                        "type": "string",
                        "enum": [item.value for item in ExecutionMode],
                        "default": ExecutionMode.ASSIST.value,
                    },
                },
            ),
            handler=_handlers['chem_compute_list_tools'],
            output_schema=mcp_discovery_output_schema(),
            annotations={
                "title": "List Chem Compute MCP tools",
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
            examples=({"server": "remote-cluster"},),
        ),
        ToolSpec(
            name="chem_compute_call_tool",
            description=(
                "Read a cached response with result_ref and optional result_path and fields, or call a domain tool or batch of local reads. "
                "The target tool keeps its original side-effect and authorization behavior. "
                "This router is for domain-server tools. For project tools, call the exposed "
                "chem_compute_project_* tool directly. For dedicated_remote_tool_required, "
                "select the matching domain tool and follow chem_compute_list_tools.call_with. "
                "Supply the task's explicit remote_root when a target path is used. "
                "Use for remote_slurm_queue, remote_node_status, remote_vasp_progress, "
                "classify_vasp_campaign, vasp_validate_input_set, "
                "preflight_vasp_submission_strategy, remote_submit_canonical_vasp_task, "
                "remote_submit_gaussian_slurm, remote_job_detail, "
                "gaussian_audit_modredundant, gaussian_parse_log_summary, mp_status, "
                "mp_search, mp_fetch, mp_fetch_many, mp_fetch_all, "
                "mp_get_phase_diagram_from_elements, and related Chem Compute tools."
            ),
            input_schema=object_schema(
                {
                    "server": {"type": "string"},
                    "tool": {"type": "string"},
                    "arguments": {
                        "type": "object",
                        "not": {"required": ["execution_binding"]},
                    },
                    "result_ref": {"type": "string", "pattern": "^[a-f0-9]{64}$",
                                   "description": "Read delivery.next_call without repeating the original operation."},
                    "result_path": {"type": "array", "maxItems": 24,
                                    "items": {"oneOf": [{"type": "string", "maxLength": 1024},
                                                        {"type": "integer", "minimum": 0}]},
                                    "description": "Exact keys and zero-based array indices, e.g. [\"result\",\"items\",0]. On result_path_missing, path_error.index identifies the first invalid component."},
                    "result_offset": {"type": "integer", "minimum": 0,
                                      "description": "Continue the same JSON value using next_call."},
                    "fields": {
                        "type": "array", "minItems": 1, "maxItems": 32, "uniqueItems": True,
                        "items": {"type": "string", "pattern": r"^[\w-]+(?:\.[\w-]+){0,7}$", "maxLength": 256},
                        "description": "Select paths or columns, e.g. jobs.JobState. With result_ref, fields are relative to result_path and keep row IDs, routing and reuse flags. Read value.data and value.selection.missing. Cached fields list and path each have a 1024-byte JSON limit.",
                    },
                    "max_workers": {"type": "integer", "minimum": 1, "maximum": 8, "default": 1,
                                    "description": "Concurrent local batch reads. Results stay in request order."},
                    "text_mode": {
                        "type": "string", "enum": ["full", "summary"],
                        "description": "Use summary for structured clients. Full also retains embedded ASE and plot scripts in command_preview. Codex still enforces a response budget.",
                    },
                    "result_versions": {
                        "type": "boolean", "default": False,
                        "description": "Return content versions for successful items in an eligible local read batch.",
                    },
                    "reuse_execution": {
                        "type": "boolean", "default": False,
                        "description": "With batch, opt into execution reuse only for definitions advertising execution_reuse_available. Each item is validated again. execution_cache_available reports whether a cache could be opened and execution_reused reports a hit. In a mixed batch an unsupported reuse request fails per item with execution_reuse_unavailable and retry_with.reuse_execution=false. A single-route batch fails before any item runs.",
                    },
                    "known_result_versions": {
                        "type": "object", "maxProperties": 100,
                        "propertyNames": {"minLength": 1, "maxLength": 128},
                        "additionalProperties": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                        "description": "Map batch IDs to versions of result bodies you retain. Each item is validated again. Matching bodies are omitted with result_reused=true. Use reuse_execution separately for eligible inline computations.",
                    },
                    "batch": {
                        "type": "array", "minItems": 1, "maxItems": 100,
                        "items": object_schema({
                            "id": {"type": "string", "minLength": 1, "maxLength": 128},
                            "arguments": {"type": "object"},
                            "server": {"type": "string", "minLength": 1},
                            "tool": {"type": "string", "minLength": 1},
                        }, required=["id", "arguments"]),
                        "description": "Use unique IDs and tools advertising local_batch=true. With a top-level server and tool, rows override shared arguments. Otherwise specify the server, canonical tool, and full arguments on every row. Mixed batches admit local reads only and reject persistent cursors, remote actions and output writes. Retry local_batch_busy after an outstanding batch finishes. Single-route VASP persistent cursors use per-item if_observation_version and exclude result_versions and known_result_versions.",
                    },
                    "execution_mode": {
                        "type": "string",
                        "enum": [item.value for item in ExecutionMode],
                        "default": ExecutionMode.ASSIST.value,
                    },
                    "decision_context": {"type": "object"},
                    "execution_binding": {
                        "type": "object",
                        "description": "Top-level binding for a single controlled domain call. Reuse the attempt and input identity across lifecycle actions. Do not put it inside arguments.",
                        "properties": {
                            "attempt_ref": {"type": "string"},
                            "action_id": {"type": "string"},
                            "action_kind": {
                                "type": "string",
                                "enum": [item.value for item in ExecutionActionKind],
                            },
                            "attempt_number": {"type": "integer", "minimum": 1},
                            "authorization_ref": {
                                "type": "object",
                                "properties": {
                                    "ref_id": {"type": "string"},
                                    "ref_type": {"type": "string"},
                                },
                                "required": ["ref_id", "ref_type"],
                                "additionalProperties": False,
                            },
                            "input_refs": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "ref_id": {"type": "string"},
                                        "ref_type": {"type": "string"},
                                    },
                                    "required": ["ref_id", "ref_type"],
                                    "additionalProperties": False,
                                },
                                "minItems": 1,
                            },
                            "input_sha256": {"type": "string", "pattern": "^[0-9a-fA-F]{64}$"},
                            "idempotency_key": {"type": "string"},
                            "run_ref": {"type": "object"},
                            "scheduler_job_ref": {"type": "object"},
                            "artifact_refs": {"type": "array"},
                            "parser_receipt_ref": {"type": "object"},
                            "qualification_result_ref": {"type": "object"},
                            "failure_ref": {"type": "object"},
                            "failure_reason": {"type": "string"},
                        },
                        "required": [
                            "attempt_ref",
                            "action_kind",
                            "authorization_ref",
                            "input_refs",
                            "input_sha256",
                        ],
                        "additionalProperties": False,
                    },
                },
            ) | {"oneOf": [
                {
                    "required": ["result_ref"],
                    "propertyNames": {"enum": ["result_ref", "result_path", "result_offset", "fields", "execution_mode"]},
                },
                {
                    "required": ["server", "tool"],
                    "not": {"anyOf": [{"required": [key]} for key in ("result_ref", "result_path", "result_offset")]},
                    "properties": {"batch": {"items": {
                        "not": {"anyOf": [{"required": ["server"]}, {"required": ["tool"]}]},
                    }}},
                },
                {
                    "required": ["batch"],
                    "not": {"anyOf": [
                        {"required": [key]} for key in (
                            "server", "tool", "arguments", "execution_binding", "decision_context",
                            "result_ref", "result_path", "result_offset"
                        )
                    ]},
                    "properties": {"batch": {"items": {"required": ["server", "tool"]}}},
                },
            ]},
            handler=_handlers['chem_compute_call_tool'],
            output_schema=mcp_invocation_output_schema(),
            examples=(
                {
                    "server": "remote-cluster",
                    "tool": "remote_targets",
                    "arguments": {},
                },
            ),
        ),
        *materials_project_router_tools(_handlers),
        *_handlers["project_task_tools"](
            _handlers['run_remote_process'],
            facade={
                "prepare": _handlers['chem_compute_project_prepare'],
                "submit": _handlers['chem_compute_project_submit'],
                "collect": _handlers['chem_compute_project_collect'],
            },
        ),
        *background_monitor_tools(),
    ]


def project_prepare_tools(_handlers, StructureScreeningWorkflowRequest) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="chem_compute_project_prepare",
            description=(
                "Prepare one task inside an explicitly named project. Pass project_root and task_id. "
                "For remote work, also pass the exact target and authorized remote_root/workdir; "
                "the MCP will not guess a cluster path. This is a compact "
                "user-facing facade over the existing engine preflight handlers; it does not "
                "submit jobs and does not accept internal execution-binding fields. Local VASP "
                "preparation prefers installed VASPKIT for compatible meshes and the configured PBE library. For project "
                "remote VASP, local_bundle_dir/input_bundle_arguments use the project staging adapter; "
                "when POSCAR, INCAR and KPOINTS are project-local but POTCAR is absent, that adapter "
                "can generate and verify POTCAR remotely with the configured VASPKIT profile. "
                "For a frozen bundle, input_path selects the exact POSCAR, CONTCAR or .vasp/.poscar "
                "file staged as POSCAR. Check prepare_stages.selected_structure when POTCAR is deferred. "
                "Only redacted POTCAR integrity metadata is returned. "
                "Controlled execution remains blocked until its bundle gate can bind that remote POTCAR."
            ),
            input_schema=object_schema(
                {
                    "run_id": {"type": "string"},
                    "receipt_detail": {"type": "string", "enum": ["summary", "full"]},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "project_root": {"type": "string", "minLength": 1},
                    "task_id": {"type": "string", "minLength": 1},
                    "engine": {"type": "string", "minLength": 1},
                    "task_intent": TASK_INTENT_SCHEMA,
                    **{key: {"type": "string", "minLength": 1, "maxLength": 128}
                       for key in ("objective_ref", "research_question_ref", "branch_ref")},
                    "display_name": {"type": "string", "description": "Stable human-readable system and calculation purpose; sequence is allocated automatically."},
                    "remote_name": {"type": "string", "description": "English counterpart bound once to display_name."},
                    "input_revision_reason": {"type": "string", "maxLength": 160, "description": "For an unsubmitted task, explain the corrected remote_workdir and keep the task ID and local path. Reconcile uncertain submissions first."},
                    "input_path": {"type": "string", "description": "Project-relative native source file for the shared local workbench application."},
                    "source_directory": {"type": "string", "description": "Project-relative directory of complete native input files; preparation snapshots these into a new run."},
                    "input_paths": {"type": "array", "items": {"type": "string"}},
                    "jobsub": JOBSUB_SCHEMA,
                    **adsorption_policy_schema_properties(),
                    "task_family": {"type": "string"},
                    "workdir": {"type": "string"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "manifest_path": {"type": "string"},
                    "structure_path": {"type": "string"},
                    "local_bundle_dir": {"type": "string"},
                    "remote_workdir": {"type": "string", "description": "Absolute task input directory on the selected remote target; pass the exact path for existing project tasks."},
                    "remote_root": {"type": "string", "description": "Absolute authorized project root on the selected remote target. Pass it explicitly for remote work; the MCP does not guess a project root."},
                    "input_file": {"type": "string"},
                    "mpi_library": {"type": "string"},
                    "stack_limit": {"type": "string", "pattern": "^(unlimited|[1-9][0-9]{0,8})$",
                                    "description": "Generated VASP script soft stack in KiB or unlimited. Omit to inherit."},
                    "mpi_type": {"type": "string"},
                    "launcher": {"type": "string", "enum": ["srun", "mpirun"]},
                    "authorized_nodes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional VASP node allowlist to carry from prepare into submit.",
                    },
                    "remote_input_sources": {"type": "object"},
                    "scientific_spec": {
                        "type": "object",
                        "description": "Gaussian molecular preparation requires explicit route or method+basis, integer charge/multiplicity; freq/opt_freq also explicit temperature (K) and pressure (atm), or declared in route. Optional extra_route/title/checkpoint. No scientific settings are inferred.",
                    },
                    "tpr_path": {"type": "string"},
                    "deffnm": {"type": "string"},
                    "job_name": {"type": "string"},
                    "module": {"type": "string"},
                    "executable": {"type": "string"},
                    "logical_task_id": {"type": "string"},
                    "campaign_root": {"type": "string"},
                    "parameters": {"type": "object"},
                    "resources": {"type": "object", "description": "Scheduler resources including nodes, ntasks, partition and memory as required by the project adapter. VASP and Gaussian accept walltime=UNLIMITED or read the Slurm partition default when walltime is omitted."},
                    "project_lease_path": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "input_bundle_arguments": {
                        "type": "object",
                        "description": "For remote Gaussian: exactly one molecular source, smiles or a readable structure_path (plain XYZ in Angstrom, single 3D MOL/SDF); the source may be outside project_root and is read-only, while generated inputs stay in the project. Renders and stages a new input before preflight; existing remote gjf/com remains supported when absent. For VASP: input bundle compiler options. Set parameter_reasons to record why chosen INCAR values apply and vasp_version when the target executable version is known. For native KPOINTS set vaspkit_kspacing (2*pi/Angstrom) and kpoints_strategy, omitting a fixed kpoints mesh. A named vaspkit_incar_template selects native INCAR. selective_dynamics_policy assigns every zero-based POSCAR atom index to one role group and selects fixed, mobile, bottom_layers, or z_range constraints; bottom_layers uses only the selected group, so fixed catalyst particles and mobile adsorbates are handled independently. Resulting POSCAR T/F markers are audited against the exact policy. Local preparation can use PBE_PATH in ~/.vaspkit to generate missing POTCAR with VASPKIT. Remote preparation can defer POTCAR to cluster VASPKIT. POTCAR receipts contain redacted metadata.",
                    },
                    "candidate_source": {
                        "type": "object",
                        "description": "Hash-bound source identity for an explicitly selected VASP candidate; retained locally with the task and verified against POSCAR, never uploaded as a runtime file.",
                    },
                    "neb_restart": neb_restart_schema(),
                    "neb_path": {
                        "type": "object",
                        "description": "Complete hash-bound NEB path returned by the modeling interpolation/optimization entry. Preserves endpoints and every ordered image; prepare checks the existing NEB review before writing inputs and never submits.",
                    },
                    "materialize_arguments": {"type": "object"},
                    "system_asset_ref": {"type": "string"},
                    "topology_ref": {"type": "string"},
                    "coordinate_ref": {"type": "string"},
                    "force_field_ref": {"type": "string"},
                    "box_ref": {"type": "string"},
                    "backend_profile_ref": {"type": "string"},
                    "trajectory_ref": {"type": "string"},
                    "structure": {"type": "string"},
                    "model": {"type": "string"},
                    "weight_ref": {"type": "string"},
                    "live_probe": {"type": "boolean"},
                    "preflight_arguments": {"type": "object"},
                    "execute": {"type": "boolean"},
                    "execution_mode": {
                        "type": "string",
                        "enum": [item.value for item in ExecutionMode],
                        "default": ExecutionMode.ASSIST.value,
                    },
                },
                required=["task_id", "engine"],
            ),
            handler=_handlers['chem_compute_project_prepare'],
            output_schema=project_facade_output_schema(),
            annotations={
                "title": "Prepare a project task",
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": False,
                "openWorldHint": True,
            },
        ),
        ToolSpec(
            name="chem_compute_project_structure_screen",
            description=(
                "Run the local ASE EMT or explicitly selected local MLIP candidate prescreen from "
                "either a checked structure manifest or an explicit adsorbate modeling request "
                "that generates its manifest through the existing VASP candidate tool. MLIP "
                "requests bind a local weight path and SHA-256, device, and optional bounded "
                "optimizer settings. Return stable Top-K, force/model provenance, and an in-memory "
                "VASP prepare preview. Manifest issuer authenticity is not verified. "
                "This operation never writes files, uploads inputs, submits jobs, materializes "
                "POTCAR, or establishes scientific qualification."
            ),
            input_schema=StructureScreeningWorkflowRequest.model_json_schema(),
            handler=_handlers['chem_compute_project_structure_screen'],
            annotations={
                "title": "Screen structure candidates",
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": False,
                "openWorldHint": False,
            },
        ),
    ]


def project_action_tools(_handlers, native_output_definitions, native_output_schema, project_source_attestation_definitions, project_source_attestation_schema) -> list[ToolSpec]:
    from project_status_overview_anomalies import ANOMALY_REASONS

    mlip_manifest_digest = {
        "type": "string", "pattern": "^[a-f0-9]{64}$",
        "description": "Remote MLIP task only: expected SHA-256 of the saved manifest. Omit for a new batch.",
    }
    return [
        ToolSpec(
            name="chem_compute_project_status",
            description=(
                "项目任务计算进度与异常诊断: 只预览用 execute=false, 实查时按 anomalies_only 筛选, 跟随 next_page_cursor。"
                "Check a task by task_id with bounded live progress, or use include_progress=false "
                "for scheduler only. One overview call accepts task_ids, expected_jobs, "
                "status_scope=project (recorded jobs or TSV manifest_path), or monitor_id "
                "for a saved observation and worker health. Use execute=false for preview. "
                "Use next_observation for a fresh delta and next_page_cursor to page the same snapshot. "
                "指定节点占用和退出时间: node_filter 精确匹配节点名, 看 node_observation, 不代表集群空闲。"
                "Use anomalies_only or anomaly_reasons to filter an overview. "
                "VASP live rows use the real-run inspection levels. Read classification_counts separately from scheduler counts. "
                "For NEB, neb_progress reports synchronized complete optimizer forces (eV/Å), peak images and the ratio to negative EDIFFG when available. Compact previews retain image_forces_ev_per_ang. "
                "Use include_intermediate=true without inspection options for the additional native evidence pass or "
                "bounded Gaussian, ORCA and GROMACS log observations in an overview."
            ),
            input_schema=object_schema(
                {
                    "run_id": {"type": "string"},
                    "receipt_detail": {"type": "string", "enum": ["summary", "full"]},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "project_root": {"type": "string", "minLength": 1},
                    "task_id": {"type": "string", "minLength": 1},
                    **{key: {"type": "string", "minLength": 1, "maxLength": 128}
                       for key in ("objective_ref", "research_question_ref", "branch_ref")},
                    "engine": {"type": "string", "minLength": 1},
                    "workdir": {"type": "string"},
                    "remote_workdir": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "tpr_path": {"type": "string"},
                    "deffnm": {"type": "string"},
                    "job_name": {"type": "string"},
                    "module": {"type": "string"},
                    "executable": {"type": "string"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "job_ids": {"type": "array", "items": {"type": "string"}},
                    "include_scheduler": {"type": "boolean"},
                    "include_progress": {"type": "boolean", "default": True},
                    **inspection_options(),
                    "status_scope": {"type": "string", "enum": ["project"],
                        "description": "Recorded jobs in project_root for the selected engine or engine=all. For one engine, a project-local TSV may supply job_id and workdir."},
                    "task_ids": {"type":"array", "minItems":1, "uniqueItems":True,
                        "items":{"type":"string","minLength":1}, "description":"Task bindings in one project. Use engine=all to include multiple engines or targets."},
                    "expected_jobs": {"type":"object","minProperties":1, "additionalProperties":{"type":"string","minLength":1},
                        "description":"Exact Slurm ID to workdir (absolute or relative to remote_root)."},
                    "monitor_id": {"type":"string", "minLength":1,
                        "description":"Read the stored monitor snapshot and heartbeat only. Requires project_root. Check age_seconds."},
                    "max_age_seconds": {"type":"integer","minimum":0,"default":0,
                        "description":"Allow a cached batch observation no older than this. Zero requests a live read."},
                    "since_token": {"type":"string","pattern":"^[a-f0-9]{64}$",
                        "description":"Use the last page_token with the original selection. Implies changes_only=true. A task_id selects a one-task overview."},
                    "since_cursor": {"type":"string","pattern":r"^[a-f0-9]{64}\.[a-f0-9]{64}$",
                        "description":"Run next_observation with project_root and the same execution_mode. Restores the selection, rechecks bindings, returns changes. Do not supply task selectors or page tokens."},
                    "stale_if_error_seconds": {"type":"integer","minimum":0,"default":0,
                        "description":"On failure or busy refresh, permit a prior complete batch up to this age. Stale results are partial historical evidence."},
                    "changes_only": {"type":"boolean",
                        "description":"Only show changed jobs since the last matching batch read, always return counts."},
                    "node_filter": {"type":"string","pattern":"^[a-zA-Z0-9_.-]{1,128}$",
                        "description":"Exact Slurm node in an overview, expanded from observed allocations. Set target for engine=all. Filters jobs, not cohort counts. Check node_observation, freshness and observed_at."},
                    "anomalies_only": {"type":"boolean",
                        "description":"Show only anomalous jobs in the overview. Counts and total still cover the full cohort. A change query also returns newly cleared anomalies."},
                    "anomaly_reasons": {"type":"array","minItems":1,"uniqueItems":True,
                        "items":{"type":"string","enum":list(ANOMALY_REASONS)},
                        "description":"Show jobs matching any selected anomaly reason, including cleared reasons in a change query. Repeat the filter when paging."},
                    "offset": {"type":"integer","minimum":0,"default":0},
                    "page_token": {"type":"string","pattern":"^[a-f0-9]{64}$",
                        "description":"With next_offset, read a page from exactly the same overview without contacting Slurm. Repeat the original selectors."},
                    "page_cursor": {"type":"string","pattern":r"^[a-f0-9]{64}\.[a-f0-9]{64}\.[1-9][0-9]{0,9}$",
                        "description":"Use next_page_cursor with project_root and the original execution_mode if needed. Retains the original snapshot, view and offset."},
                    "limit": {"type":"integer","minimum":1,"maximum":1000,"default":50,
                        "description":"Overview page size. receipt_detail=full also lists unchanged pending jobs."},
                    "include_intermediate": {"type": "boolean", "default": False,
                        "description": "In overviews, use the explicit timeout to obtain native VASP evidence or bounded logs from matched Gaussian, ORCA, GROMACS or recorded native LAMMPS jobs. An unchanged file version can reuse parsed evidence."},
                    "require_authenticated_source": {"type": "boolean"},
                    "manifest_path": {"type": "string"},
                    "manifest_sha256": dict(mlip_manifest_digest),
                    "execute": {"type": "boolean", "default": True},
                    "execution_mode": {
                        "type": "string",
                        "enum": [item.value for item in ExecutionMode],
                        "default": ExecutionMode.ASSIST.value,
                    },
                },
            ),
            handler=_handlers['chem_compute_project_status'],
            output_schema=project_facade_output_schema(),
            annotations={
                "title": "Read project task status",
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": True,
            },
        ),
        ToolSpec(
            name="chem_compute_project_submit",
            description=(
                "Submit one project task through the engine-specific runner. Always pass project_root, "
                "task_id and engine. For remote work pass the exact target, authorized remote_root and "
                "task workdir. The user supplies "
                "project/task/engine inputs; internal authorization and lifecycle fields are generated "
                "by the router, while remote submission remains explicitly opt-in. Remote "
                "VASP can prepare, stage and submit complete local inputs in one call. Remote "
                "Gaussian can generate, stage and submit a molecular input when its source and "
                "scientific settings are complete. For remote calls, supply the explicit project_root, "
                "remote_root and task workdir; resources such as walltime and memory are never guessed. "
                "If passing reviewed_slurm_script, also pass its exact SHA-256 and resources that "
                "match its scheduler directives. Use prepare first when the task input identity has "
                "not yet been registered. Preview and execution both check prior runs. Follow next_action "
                "on reuse or uncertainty. A reused job is not a new dispatch."
            ),
            input_schema=object_schema(
                {
                    "run_id": {"type": "string"},
                    "receipt_detail": {"type": "string", "enum": ["summary", "full"]},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "project_root": {"type": "string", "minLength": 1},
                    "task_id": {"type": "string", "minLength": 1},
                    "engine": {"type": "string", "minLength": 1},
                    "workdir": {"type": "string"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "task_family": {"type": "string"},
                    "request_id": {"type": "string"},
                    "submission_locator": {"type": "string"},
                    "remote_workdir": {"type": "string"},
                    "remote_root": {"type": "string", "description": "Absolute authorized root on the selected remote target. Pass it explicitly; the MCP does not guess cluster project paths."},
                    "local_bundle_dir": {
                        "type": "string",
                        "description": "Remote VASP input bundle directory inside the project.",
                    },
                    "input_bundle_arguments": {
                        "type": "object",
                        "description": "Remote VASP bundle compiler options, including poscar_content or poscar_path and explicit INCAR, k-point and potential choices. For remote Gaussian, supply exactly one smiles or structure_path molecular source with explicit scientific_spec settings.",
                    },
                    "expected_input_identity": {
                        "type": "object",
                        "description": "Pin the complete prepared input_identity by file name, SHA-256 and byte count when known. Conflicting pins block submission and job reuse.",
                    },
                    "task_intent": TASK_INTENT_SCHEMA,
                    **{key: {"type": "string", "minLength": 1, "maxLength": 128}
                       for key in ("objective_ref", "research_question_ref", "branch_ref")},
                    "display_name": {"type": "string"},
                    "remote_name": {"type": "string"},
                    "reviewed_slurm_script": {
                        "type": "string",
                        "description": "Exact reviewed UTF-8 Slurm script for an individual VASP submit. Supply its SHA-256 and matching explicit scheduler resources. The validator accepts supported long options and common aliases (-n/-N/-p/-J/-t/-c/-w/-o/-e/-x/-D); --chdir must equal remote_workdir. The script remains byte-identical and owns its startup checks. Run prepare first when this task has no saved verified input identity.",
                    },
                    "jobsub": JOBSUB_SCHEMA,
                    "reviewed_slurm_script_sha256": {
                        "type": "string",
                        "pattern": "^[a-fA-F0-9]{64}$",
                    },
                    "input_file": {"type": "string"},
                    "mpi_library": {"type": "string"},
                    "stack_limit": {"type": "string", "pattern": "^(unlimited|[1-9][0-9]{0,8})$",
                                    "description": "Generated VASP script soft stack in KiB or unlimited. Omit to inherit."},
                    "mpi_type": {"type": "string"},
                    "launcher": {"type": "string", "enum": ["srun", "mpirun"]},
                    "scheduler_dependency": {
                        "type": "string",
                        "description": "Omit for independent jobs. Only supply an explicitly requested Slurm dependency. Never use it to enforce order or node limits.",
                    },
                    "authorized_nodes": {"type": "array", "items": {"type": "string"}},
                    "scientific_spec": {"type": "object"},
                    "tpr_path": {"type": "string"},
                    "deffnm": {"type": "string"},
                    "job_name": {
                        "type": "string",
                        "description": "Slurm job name. For VASP, defaults to the logical task ID.",
                    },
                    "module": {"type": "string"},
                    "executable": {"type": "string"},
                    "artifact_names": {"type": "array", "items": {"type": "string"}},
                    "project_lease_path": {"type": "string", "description": "Existing project lease whose target, operation, paths and explicit resource scope authorize this request."},
                    "lease_id": {"type": "string"},
                    "manifest_path": {"type": "string"},
                    "manifest_sha256": dict(mlip_manifest_digest),
                    "structure_sha256": {
                        "type": "array", "minItems": 1, "items": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                        "description": "New remote MLIP batch only: one complete file digest per structures entry, "
                                       "in the same order. Preview does not verify bytes; reopen with manifest_sha256.",
                    },
                    "structures": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string"},
                        "description": "New MLIP batch structure references. manifest_path selects the new manifest output; no separate prepare call is needed.",
                    },
                    "logical_task_id": {"type": "string"},
                    "parameters": {"type": "object"},
                    "resources": {"type": "object", "description": "Explicit Slurm resources. Generated VASP scripts with fixed ntasks use site sharing defaults unless exclusive=true or whole_node=true. Supply nodes, ntasks (or whole-node max_ntasks), partition and memory as required by the adapter, plus authorized_nodes when pinning hosts. Use walltime=UNLIMITED for an untimed VASP or Gaussian job. Omitting walltime uses the observed Slurm partition default. Values must match reviewed Slurm directives. For one heterogeneous whole node use nodes=1, whole_node=true, max_ntasks=<CPU ceiling>, partition=<comma-separated allowed partitions>, and optional exclude_nodes=[...], omitting ntasks. MPI ranks come from SLURM_CPUS_ON_NODE at runtime."},
                    "submit_arguments": {"type": "object", "description": "Engine parameters. Only top-level execute=true requests dispatch. A nested dry_run=true keeps the entire call in preview."},
                    "dry_run": {"type": "boolean", "description": "Force a preview even when execute=true."},
                    **adsorption_policy_schema_properties(),
                    "execute": {"type": "boolean"},
                    "background_monitor": {
                        "type": "boolean",
                        "description": "Enable or disable background Slurm terminal follow-up. When omitted, it starts automatically when this calling Codex session can be bound.",
                    },
                    "codex_thread_id": {
                        "type": "string",
                        "description": "Target Codex thread for background follow-up. SDK calls bind this to host-provided request metadata. Slurm monitoring never infers a chat from shared process environment; only legacy direct VASP calls may use the validated CODEX_THREAD_ID compatibility source. If no binding is available, submission is preserved and monitor registration reports failure.",
                    },
                    "monitor_max_seconds": {
                        "type": "integer",
                        "minimum": 60,
                        "maximum": 604800,
                        "default": 86400,
                        "description": "Maximum lifetime of the detached background monitor.",
                    },
                    "monitor_poll_seconds": {
                        "type": "integer",
                        "minimum": 15,
                        "maximum": 3600,
                        "default": 180,
                        "description": "Seconds between read-only Slurm observations.",
                    },
                    "monitor_options": submission_monitor_options_schema(),
                    "execution_mode": {
                        "type": "string",
                        "enum": [item.value for item in ExecutionMode],
                        "default": ExecutionMode.ASSIST.value,
                    },
                },
                required=["task_id", "engine"],
            ),
            handler=_handlers['chem_compute_project_submit'],
            output_schema=project_facade_output_schema(compact_submit=True),
            annotations={
                "title": "Submit a project task",
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": False,
                "openWorldHint": True,
            },
        ),
        ToolSpec(
            name="chem_compute_project_collect",
            description=(
                "Collect outputs for one project task through the engine-specific transfer boundary. "
                "Use execute=true to collect, or omit it to preview. Add parse=true to collect "
                "remote VASP, Gaussian or native ORCA outputs and parse verified files in the same call. "
                "Use chem_compute_project_vasp_assess on a complete retained VASP collection. Retry a partial transfer "
                "with the original scope."
            ),
            input_schema={
                **object_schema(
                    {
                        "run_id": {"type": "string"},
                        "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                        "project_root": {"type": "string", "minLength": 1},
                        "task_id": {"type": "string", "minLength": 1},
                        **{key: {"type": "string", "minLength": 1, "maxLength": 128}
                           for key in ("objective_ref", "research_question_ref", "branch_ref")},
                        "engine": {"type": "string", "minLength": 1},
                        "task_family": {"type": "string"},
                        "workdir": {"type": "string"},
                        "remote_workdir": {"type": "string"},
                        "remote_root": {
                            "type": "string",
                            "description": "Remote project root for read-only artifact collection.",
                        },
                        "tpr_path": {"type": "string"},
                        "deffnm": {"type": "string"},
                        "job_name": {"type": "string"},
                        "module": {"type": "string"},
                        "executable": {"type": "string"},
                        "local_dir": {"type": "string"},
                        "backend": {"type": "string"},
                        "target": {"type": "string"},
                        "expected_allocation_sha256": {
                            "type": "string", "pattern": "^[a-f0-9]{64}$",
                            "description": "Preserve this project task continuation pin to reject a stale call after requeue.",
                        },
                        "expected_partial_sha256": {
                            "type": "object", "additionalProperties": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                            "description": "Preserve verified VASP file hashes from a partial collection when retrying next_call.",
                        },
                        "artifact_names": {"type": "array", "items": {"type": "string"}},
                        "parse": {"type": "boolean", "default": False},
                        **_vasp_parse_options(),
                        "analysis_kind": {
                            "type": "string",
                            "enum": ["output", "convergence", "dos", "neb", "log"],
                            "description": "Parser choice with parse=true. Native ORCA uses its project output parser.",
                        },
                        "gaussian_log_name": {
                            "type": "string",
                            "description": "Gaussian log to collect and parse. A single artifact_names entry also selects the log.",
                        },
                        "receipt_detail": {"type": "string", "enum": ["summary", "full"]},
                        "project_lease_path": {"type": "string"},
                        "lease_id": {"type": "string"},
                        "manifest_path": {"type": "string"},
                        "manifest_sha256": dict(mlip_manifest_digest),
                        "logical_task_id": {"type": "string"},
                        "parameters": {"type": "object"},
                        "resources": {"type": "object"},
                        "collect_arguments": {"type": "object"},
                        "require_authenticated_source": {"type": "boolean"},
                        "collector": {"type": "string", "enum": ["vasp_submission"]},
                        "submission_output": native_output_schema,
                        "source_attestation": project_source_attestation_schema,
                        "dry_run": {"type": "boolean"},
                        "execute": {"type": "boolean"},
                        "execution_mode": {
                            "type": "string",
                            "enum": [item.value for item in ExecutionMode],
                            "default": ExecutionMode.ASSIST.value,
                        },
                    },
                    required=["task_id"],
                ),
                "$defs": {**native_output_definitions, **project_source_attestation_definitions},
            },
            handler=_handlers['chem_compute_project_collect'],
            output_schema=project_facade_output_schema(),
            annotations={
                "title": "Collect project task outputs",
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": False,
                "openWorldHint": True,
            },
        ),
        ToolSpec(
            name="chem_compute_project_analyze",
            description=(
                "Run one bounded MD energy/MSD/RDF analysis with cluster GROMACS, parse a Gaussian "
                "log or local ORCA output (log_path, FINAL energy), or inspect collected VASP outputs/DOS, then return "
                "non-promoting observations plus scientific warnings. PySCF 单点能: import one external "
                "local log with a new task_id, log_path and analyze_arguments (expected_sha256, exit_code=0, "
                "pyscf_fragment={atom:[[symbol,[x,y,z]],...],unit:'Angstrom',charge,spin:2S}). "
                "Optional analyze_arguments.process_receipt_path: project-local local_run_python_env result JSON "
                "with matching complete stdout; reported_process_wall_seconds is external process elapsed time, "
                "not core hours or project spend. Null if unknown. "
                "execute=true records a verified observation only, never starts a calculation. "
                "Reopen with project_tasks view=results. For a batch, replace task_id "
                "with local_outputs mapping task IDs to project-local files or directories. "
                "Check review_task_ids against saved records before retrying unverified writes."
            ),
            input_schema=object_schema(
                {
                    "run_id": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "project_root": {"type": "string", "minLength": 1},
                    "task_id": {"type": "string", "minLength": 1},
                    "max_workers": {"type": "integer", "minimum": 1, "maximum": 8, "default": 1,
                                    "description": "Concurrent local_outputs analyses. Each task is independently recorded."},
                    "trajectory_checks": {
                        "type": "object", "minProperties": 1, "maxProperties": 100,
                        "description": "For VASP local_outputs only. Key atom mappings and bond intervals by exact task ID. Omitted tasks have no mapping.",
                        "additionalProperties": {
                            "type": "object", "minProperties": 1, "additionalProperties": False,
                            "properties": {k: _vasp_parse_options()[k] for k in (
                                "bonds", "adsorbate_indices_1based", "surface_normal")},
                        },
                    },
                    "local_outputs": {
                        "type": "object", "minProperties": 1, "maxProperties": 100,
                        "propertyNames": {"pattern": "^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"},
                        "additionalProperties": {"type": "string", "minLength": 1},
                        "description": "One engine per batch. VASP directories or Gaussian/ORCA logs inside project_root. Preview by default. execute=true parses and records each independently. Use view=results via project_tasks to read the saved results.",
                    },
                    "engine": {"type": "string", "enum": ["md", "gaussian", "orca", "pyscf", "vasp"]},
                    "receipt_detail": {
                        "type": "string", "enum": ["summary", "full"],
                        "default": "summary",
                        "description": "Saved analyses return metrics, warnings and details_call. Use full for raw diagnostics. Explicit force reference requests default to full.",
                    },
                    **{key: {"type": "string", "minLength": 1, "maxLength": 128}
                       for key in ("objective_ref", "research_question_ref", "branch_ref")},
                    "workdir": {"type": "string"},
                    "remote_workdir": {"type": "string"},
                    "remote_root": {
                        "type": "string",
                        "description": "Remote project root for read-only artifact collection.",
                    },
                    "tpr_path": {"type": "string"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "module": {"type": "string"},
                    "executable": {"type": "string"},
                    "runtime_prefix": {"type": "string", "minLength": 1},
                    "analysis_kind": {
                        "type": "string",
                        "enum": ["energy", "msd", "rdf", "log", "output", "convergence", "dos", "neb", "band", "band_gap"],
                    },
                    "analysis_name": {"type": "string", "description": "Analysis object and purpose; versions are siblings."},
                    **GromacsRdfParameters.model_json_schema()["properties"],
                    **GromacsMsdParameters.model_json_schema()["properties"],
                    "dos_projection": {"type": "string", "enum": ["total", "spd", "element_spd"]},
                    "dos_elements": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                    "analysis_source_path": {"type": "string"},
                    "analysis_output_name": {"type": "string"},
                    "analysis_selection": {"type": "string"},
                    "analysis_index_path": {"type": "string"},
                    "log_path": {"type": "string"},
                    "gaussian_log_name": {"type": "string"},
                    "vasp_output_dir": {"type": "string"},
                    **_vasp_parse_options(),
                    "artifact_names": {"type": "array", "items": {"type": "string"}},
                    "task_family": {"type": "string"},
                    "parser": {
                        "type": "string",
                        "description": "For local VASP analysis_kind=dos, doscar reads DOSCAR alone (total or spd). The default uses vasprun.xml. VASPKIT supports total DOS, element-resolved DOS, bands (task_family=hybrid for task 252), and band_gap. Remote execution uses the job directory and returns derived artifact metadata and summaries.",
                    },
                    "local_dir": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "logical_task_id": {"type": "string"},
                    "resources": {"type": "object"},
                    "analyze_arguments": {
                        "type": "object",
                        "description": "Gaussian log options include checks (e.g. minimum and thermochemistry) and use_cclib=false for a text-only parse.",
                    },
                    "authorization_ticket_path": {"type": "string"},
                    "require_authenticated_source": {"type": "boolean"},
                    "execute": {"type": "boolean"},
                    "execution_mode": {
                        "type": "string",
                        "enum": [item.value for item in ExecutionMode],
                        "default": ExecutionMode.ASSIST.value,
                    },
                },
            ),
            handler=_handlers['chem_compute_project_analyze'],
            output_schema=project_facade_output_schema(),
            annotations={
                "title": "Analyze a project computation result",
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": False,
                "openWorldHint": True,
            },
        ),
    ]


def real_run_tools(_handlers, native_output_definitions, native_output_schema, source_attestation_definitions, source_attestation_schema) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="chem_compute_real_run_plan",
            description=(
                "Plan mode-appropriate Chem Compute MCP steps for a real run "
                "without executing side effects or promoting scientific success."
            ),
            input_schema=object_schema(
                {
                    "engine": {"type": "string"},
                    "task_family": {"type": "string"},
                    "execution_mode": {
                        "type": "string",
                        "enum": [item.value for item in ExecutionMode],
                    },
                },
                required=["engine"],
            ),
            handler=_handlers['chem_compute_real_run_plan'],
        ),
        ToolSpec(
            name="chem_compute_real_run_preflight",
            description=(
                "Plan or delegate submit-readiness checks for a VASP or Gaussian real run "
                "through existing MCP tools without approving final inputs."
            ),
            input_schema=passthrough_object_schema(
                {
                    "engine": {"type": "string"},
                    "workdir": {"type": "string"},
                    "manifest_path": {"type": "string"},
                    "task_family": {"type": "string"},
                    "target": {"type": "string"},
                    "backend": {"type": "string"},
                    "target_arguments": {"type": "object"},
                    "preflight_arguments": {"type": "object"},
                    "execute": {"type": "boolean"},
                },
                required=["engine"],
            ),
            handler=_handlers['chem_compute_real_run_preflight'],
        ),
        ToolSpec(
            name="chem_compute_real_run_submit",
            description=(
                "Plan or delegate authorized VASP/Gaussian submission through existing MCP "
                "submit tools while preserving authorization and non-promotion boundaries."
            ),
            input_schema=passthrough_object_schema(
                {
                    "engine": {"type": "string"},
                    "request_id": {"type": "string"},
                    "submission_locator": {"type": "string"},
                    "submission_ref": {
                        "type": "object",
                        "properties": {
                            "ref_id": {"type": "string"},
                            "ref_type": {"type": "string"},
                        },
                        "required": ["ref_id", "ref_type"],
                        "additionalProperties": False,
                    },
                    "workdir": {"type": "string"},
                    "task_family": {"type": "string"},
                    "target": {"type": "string"},
                    "backend": {"type": "string"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_root": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "target_arguments": {"type": "object"},
                    "submit_arguments": {"type": "object"},
                    "execute": {"type": "boolean"},
                    "background_monitor": {"type": "boolean"},
                    "codex_thread_id": {"type": "string"},
                    "monitor_max_seconds": {"type": "integer", "minimum": 60, "maximum": 604800},
                    "monitor_poll_seconds": {"type": "integer", "minimum": 15, "maximum": 3600},
                    "monitor_options": submission_monitor_options_schema(),
                },
                required=["engine"],
            ),
            handler=_handlers['chem_compute_real_run_submit'],
        ),
        ToolSpec(
            name="chem_compute_real_run_status",
            description=(
                "Read scheduler and engine progress for a VASP or Gaussian run through existing "
                "MCP tools without treating scheduler completion as scientific success. For VASP pair "
                "job_ids and absolute workdirs in order for one inspection. Read tasks, counts and "
                "transport_status. Only classification.state=converged confirms monitoring convergence."
            ),
            input_schema=object_schema(
                {
                    "engine": {"type": "string"},
                    "target": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "queue_workdir_prefix": {"type": "string"},
                    "job_ids": {"type": "array", "items": {"type": "string"}},
                    "workdir": {"type": "string"},
                    "workdirs": {"type": "array", "items": {"type": "string"}},
                    **inspection_options(),
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                    "include_scheduler": {"type": "boolean"},
                    "include_progress": {"type": "boolean"},
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "project_root": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "lease_id": {"type": "string"},
                    "execute": {"type": "boolean"},
                    "scheduler_arguments": {"type": "object"},
                    "progress_arguments": {"type": "object"},
                    "snapshot_arguments": {"type": "object"},
                },
                required=["engine"],
            ),
            handler=_handlers['chem_compute_real_run_status'],
        ),
        ToolSpec(
            name="chem_compute_real_run_preview",
            description=(
                "Plan or execute a bounded local or remote file preview through existing MCP "
                "tail/log tools without promoting preview text to evidence."
            ),
            input_schema=object_schema(
                {
                    "engine": {"type": "string"},
                    "target": {"type": "string"},
                    "backend": {"type": "string", "enum": ["local", "remote"], "default": "remote"},
                    "path": {"type": "string"},
                    "log_path": {"type": "string"},
                    "lines": {"type": "integer", "minimum": 1, "maximum": 5000},
                    "execute": {"type": "boolean"},
                },
                required=["engine"],
            ),
            handler=_handlers['chem_compute_real_run_preview'],
        ),
        ToolSpec(
            name="chem_compute_real_run_collect",
            description=(
                "By default, return a dry-run preview for VASP or Gaussian artifact collection. "
                "Set execute=true to opt into authorized transfer; an explicit dry_run=true "
                "always remains a preview and skips authorization and transfer. "
                "Choose collector=canonical_local with canonical_input to verify and import "
                "local source bytes for four-engine parsing, without remote transfer or "
                "authenticating the original source issuer. Choose collector=vasp_submission "
                "with submission_output for original signed service/native collection and "
                "bounded byte reads; remote identity comes from original history. Set "
                "require_authenticated_source=true to fail closed unless the signed source "
                "path is selected. A generic source_attestation is accepted only as a "
                "strict envelope; collection remains blocked until a trusted verifier is configured."
            ),
            input_schema={
                **object_schema(
                    {
                        "engine": {"type": "string"},
                        "collector": {
                            "type": "string",
                            "enum": ["canonical_local", "vasp_submission"],
                        },
                        "canonical_input": canonical_parser_schema(),
                        "submission_output": native_output_schema,
                        "source_attestation": source_attestation_schema,
                        "target": {"type": "string"},
                        "backend": {"type": "string"},
                        "remote_workdir": {"type": "string"},
                        "local_dir": {"type": "string"},
                        "artifact_names": {"type": "array", "items": {"type": "string"}},
                        "dry_run": {"type": "boolean"},
                        "authorization_ticket": {"type": "string"},
                        "authorization_ticket_path": {"type": "string"},
                        "execute": {"type": "boolean"},
                        "require_authenticated_source": {"type": "boolean"},
                    },
                    required=["engine"],
                ),
                "$defs": {**native_output_definitions, **source_attestation_definitions},
                "allOf": [
                    {
                        "if": {
                            "properties": {"collector": {"const": "canonical_local"}},
                            "required": ["collector"],
                        },
                        "then": {"required": ["canonical_input"]},
                        "else": {
                            "if": {
                                "properties": {"collector": {"const": "vasp_submission"}},
                                "required": ["collector"],
                            },
                            "then": {
                                "required": ["submission_output"],
                                "properties": {"engine": {"const": "vasp"}},
                            },
                            "else": {"required": ["remote_workdir", "local_dir"]},
                        },
                    }
                ],
            },
            handler=_handlers['chem_compute_real_run_collect'],
            annotations={
                "title": "Collect real-run artifacts",
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": False,
                "openWorldHint": True,
            },
        ),
        ToolSpec(
            name="chem_compute_real_run_parse",
            description=(
                "Parse outputs with existing parser tools or explicitly select canonical "
                "four-engine engineering parsing with verified local source receipts. "
                "Select parser=vasp_submission with submission_output for actual directory "
                "parsing of pinned original service outputs; select remote bytes (default) or "
                "four pinned completed local materializations. Both preview by default and "
                "require explicit execute=true and bounded byte budgets. Local source recovery "
                "uses read-only history/files without transport or current write-ticket issuance; "
                "parsing uses a private temporary external snapshot."
            ),
            input_schema={
                **object_schema(
                    {
                        "engine": {"type": "string"},
                        "parser": {"type": "string"},
                        "canonical_input": canonical_parser_schema(),
                        "submission_output": native_output_schema,
                        "path": {"type": "string"},
                        "log_text": {"type": "string"},
                        "max_bytes": {"type": "integer"},
                        "execute": {"type": "boolean"},
                        "dry_run": {"type": "boolean"},
                    },
                    required=["engine"],
                ),
                "$defs": native_output_definitions,
                "allOf": [
                    {
                        "if": {
                            "properties": {"parser": {"const": "vasp_submission"}},
                            "required": ["parser"],
                        },
                        "then": {
                            "required": ["submission_output"],
                            "properties": {
                                "engine": {"const": "vasp"},
                                "submission_output": {
                                    "properties": {"operation": {"const": "parse"}},
                                    "required": ["operation"],
                                },
                            },
                        },
                    }
                ],
            },
            handler=_handlers['chem_compute_real_run_parse'],
        ),
        ToolSpec(
            name="chem_compute_real_run_qualify",
            description=(
                "Assess results through existing gates or canonical four-engine engineering "
                "assessment bound to the persisted parser receipt; claims remain prohibited."
            ),
            input_schema=object_schema(
                {
                    "engine": {"type": "string"},
                    "parser": {"type": "string"},
                    "canonical_input": canonical_parser_schema(),
                    "task_family": {"type": "string"},
                    "workdir": {"type": "string"},
                    "gate_tool": {"type": "string"},
                    "gate_arguments": {"type": "object"},
                    "execute": {"type": "boolean"},
                },
                required=["engine"],
            ),
            handler=_handlers['chem_compute_real_run_qualify'],
        ),
        ToolSpec(
            name="chem_compute_real_run_record",
            description=(
                "Plan or append a real-run execution record through the authorization MCP "
                "without promoting the record to scientific evidence. An explicitly identified "
                "SSH fallback requires its lease-bounded command digest, target, workdir, resources, "
                "dry-run flag, and scheduler receipt. For an actual successful SSH submit, pass "
                "execute=true, dry_run=false, job_receipt.status (for example submitted), "
                "job_receipt.return_code=0, and job_receipt.job_id or job_ids, plus run_id, command, "
                "command_sha256, target, remote_workdir, resources and the existing project_lease_path. "
                "Supply project_root and task_id to bind the verified receipt to the existing task and "
                "its retained input hashes. A preview is not a persisted execution record."
            ),
            input_schema=object_schema(
                {
                    "engine": {"type": "string"},
                    "project_root": {"type": "string"},
                    "task_id": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "ticket_path": {"type": "string"},
                    "run_id": {"type": "string", "description": "Unique identifier for the external run or submit attempt."},
                    "command": {"type": "string", "description": "Exact command that was executed; its SHA-256 must match command_sha256."},
                    "status": {"type": "string", "description": "Observed execution status; for a successful submit pair this with a successful job_receipt."},
                    "job_id": {"type": "string"},
                    "job_ids": {"type": "array", "items": {"type": "string"}},
                    "return_code": {"type": "integer"},
                    "stdout_summary": {"type": "string"},
                    "stderr_summary": {"type": "string"},
                    "artifact_ids": {"type": "array", "items": {"type": "string"}},
                    "scp_artifacts": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 32,
                        "description": "Already retrieved SCP files to hash and record for this task and job.",
                        "items": object_schema(
                            {
                                "name": {"type": "string", "minLength": 1},
                                "local_path": {"type": "string", "minLength": 1},
                                "sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
                            },
                            required=["name", "local_path", "sha256"],
                        ),
                    },
                    "outcome_summary": {"type": "string"},
                    "resource_usage_summary": {"type": "string"},
                    "qualification_status": {"type": "string"},
                    "append_registry": {"type": "boolean"},
                    "execute": {"type": "boolean"},
                    "target": {"type": "string"},
                    **execution_source_schema(),
                },
                required=["engine"],
            ),
            handler=_handlers['chem_compute_real_run_record'],
        ),
        ToolSpec(
            name="chem_compute_real_run_cancel",
            description=(
                "Plan or delegate an authorization-gated real-run cancellation through existing "
                "remote MCP tools without bypassing scheduler authorization."
            ),
            input_schema=object_schema(
                {
                    "engine": {"type": "string"},
                    "task_id": {"type": "string"},
                    "project_root": {"type": "string"},
                    "project_lease_path": {"type": "string"},
                    "remote_workdir": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "target": {"type": "string"},
                    "scheduler": {"type": "string"},
                    "job_id": {"type": "string"},
                    "pbs_ctime": {
                        "type": "string", "minLength": 1,
                        "description": "Original PBS creation time reported for this exact job by qstat -f -F json.",
                    },
                    "authorization_ticket": {"type": "string"},
                    "authorization_ticket_path": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 7200},
                    "execute": {"type": "boolean"},
                },
                required=["engine"],
            ),
            handler=_handlers['chem_compute_real_run_cancel'],
        ),
    ]


def campaign_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="chem_compute_campaign_validate_ledger",
            description="Check readiness and completion receipts along the full dependency chain. Missing, pending, blocked, cyclic or withdrawn ancestors hold only affected branches.",
            input_schema=object_schema({"ledger": {"type": "object"}}, required=["ledger"]),
            handler=_handlers['chem_compute_campaign_validate_ledger'],
        ),
        ToolSpec(
            name="chem_compute_campaign_evaluate_resource_policy",
            description=(
                "Evaluate normalized node and job snapshots. Check rejected_nodes and partition_evidence."
                " A measured empty partition list excludes a node. Policy flags are booleans."
                " Optional policy.minimum_real_memory_mib requires a positive integer and excludes nodes"
                " with missing or insufficient Slurm RealMemory."
            ),
            input_schema=object_schema(
                {
                    "nodes": {"type": "array", "items": {"type": "object"}},
                    "active_jobs": {"type": "array", "items": {"type": "object"}},
                    "policy": {"type": "object"},
                },
                required=["nodes", "policy"],
            ),
            handler=_handlers['chem_compute_campaign_evaluate_resource_policy'],
        ),
        ToolSpec(
            name="chem_compute_campaign_idempotency_check",
            description=(
                "Check the task, active jobs and ledger before retry. Supply target, job_id or job_ids,"
                " directory, scheduler state and known allocation identity. Check each job separately."
                " A partially matched list returns only outstanding IDs in existing_job.job_ids."
            ),
            input_schema=object_schema(
                {
                    "task": {
                        "type": "object",
                        "properties": {
                            key: {"type": "string", "pattern": r"\S"}
                            for key in ("task_id", "workdir", "job_name", "input_hash")
                        },
                        "anyOf": [
                            {"required": [key]} for key in ("task_id", "workdir", "job_name", "input_hash")
                        ],
                    },
                    "active_jobs": {"type": "array", "items": {"type": "object"}},
                    "ledger_tasks": {"type": "array", "items": {"type": "object"}},
                },
                required=["task"],
            ),
            handler=_handlers['chem_compute_campaign_idempotency_check'],
        ),
        ToolSpec(
            name="chem_compute_campaign_discover_artifacts",
            description="Discover campaign artifacts in one task directory. Gaussian and ORCA check log markers. Resolve ambiguous_roles before choosing a file.",
            input_schema=object_schema(
                {"workdir": {"type": "string"}, "engine": {"type": "string"}},
                required=["workdir"],
            ),
            handler=_handlers['chem_compute_campaign_discover_artifacts'],
        ),
        ToolSpec(
            name="chem_compute_campaign_plan_followups",
            description=(
                "转化率、碳收率、法拉第效率(FE): schema=flow_review。气相机理与总压: handoff.cantera_schema=gas。"
                "分流: handoff.cantera_compare.conditions。封闭网络: Skill closed_flux.py --window-s。 "
                "单步净生成转负或净通量变负, 对照物种总通量与时窗覆盖度差。仅封闭单池历史用 chem-reaction-kinetics/scripts/closed_flux.py, "
                "固定进料表面用 cantera_history_window。"
                "进出口转化率与碳收率、恒电位电解法拉第效率用 microkinetics。"
                "反应分流: 对照物种稳定化与降低基元步势垒对产物分支与选择性的影响。"
                "区分物种自由能和过渡态能量。查格式用 handoff.cantera_schema=compare。见 chem-reaction-kinetics 的 cantera-compare-conditions。"
                "均相气体的反应生成与消耗: 确认进料摩尔分数和温度, handoff.cantera_gas 仅算初态瞬时通量。"
                "Cantera 温扫: 固定进料下对照升温前后的净生成与消耗速率、反应通量、前因子扰动的敏感性。"
                "两温度同一时间窗: 用 handoff.cantera_history_window 的 product_pair 核对按界面面积归一的累计净生成量"
                "、窗末瞬时净速率及各自的产物份额, 不是出口收率。"
                "电解取样量或浓度修订: 按时段核对 FE 和累计量, 见 chem-reaction-kinetics references/workflows.md#verify-sample-plot。"
                "按分钟分段核对产物 FE、净增量与累计量。按电极面积对照 CO/H2 分电流和电流密度差。"
                "电极的产率按几何面积或 ECSA 分别归一。"
                "产物净生成量表与同窗电流积分, 分列 FE 和平均净速率。进出口摩尔流量、甲烷 CH4 转化率与 CO 碳收率核算。"
                "分解反应通量 (reaction_flux), 区分反应灵敏度 (rate_sensitivity) 与控速步骤。"
                " Plan follow-ups and evaluate gated handoffs. For scientific handoffs use a nonblank task_id"
                " and consistent PASS evidence in gate_status or gate.status. In bridge_batch, malformed"
                " or cyclic dependencies block the affected branches. Recheck legacy bridge snapshots"
                " once with since_token and changes=[] before paging. Read saved condition pages"
                " with bridge_batch snapshot_page.inspect.kinetic_sweep and since_token, not new items."
                " For saved-page fields (task_prefix, transition_state, compare, include_table, include_plot)"
                " request task {task_family: bridge_batch, schema: kinetic_sweep}. Use schema: kinetic_channel"
                " instead for linking saved NEB and free energy parents."
                " For spatial kMC query task "
                "{task_family: microkinetics, schema: lattice_kmc}. Run with task_id, "
                "task_family=microkinetics, passing source gate and handoff containing "
                "model=lattice_kmc, document, options.event_budget and optional checkpoint."
                " Compare stored CHE receipts with task_family=periodic_review, schema=che_step_comparison"
                " or handoff.che_step_comparison using explicit state mapping and exact recorded conditions."
                " For measured inlet/outlet molar flows use microkinetics schema=flow_review and"
                " handoff.model=flow_review for conversion, listed shares and the tracked carbon gap. Carbon yield per"
                " inlet reference = conversion times listed_carbon_per_consumed_reference when defined."
                " For batch Faradaic efficiency request task {task_family: microkinetics, schema: flow_review}."
                " Use handoff.model=flow_review, mode=batch_net_amounts. See TableCharge for product CSV;"
                " flow_table.current_trace (CurrentTrace CSV, A/mA/uA) replaces charge_start_s, charge_end_s,"
                " absolute_charge_c and charge_source. Keep collection endpoints. List IDs first with"
                " flow_table.operation=list_conditions; then select condition_id and faradaic.charge_from=flow_table."
                " 已校正取样损失的累计净生成量不走 list_conditions: 查 $defs.CumulativeNet 两表模板, "
                "指定 condition_id, 同传 flow_table.cumulative_net、current_trace 和 split_sample_s='all'。"
                " 单批取补液记录: 选定一批后在 flow_table 同传 liquid_inventory、current_trace 与"
                " split_sample_s='all'。按 sample_intervals.windows 对照 window_mean_net_rates_mol_s。"
                " 同次实验已分段时保留共同 charge_source, 逐个 condition_id 核算净增量与电荷积分。勿相减累计 FE。"
                " batch_replicates 仅用于同条件独立重复实验。"
                " For two conditions compare window_mean_current with optional faradaic.electrode_area (cm2, basis,"
                " source). With saved batch trace results use chem-reaction-kinetics Skill"
                " scripts/check_batch_windows.py --currents first.json second.json; keep the unassigned charge gap."
                " 将 shell.water_cluster 候选的 handoff 原样传给 task_family=md_interface。"
                " 只读预览非周期 PySCF 片段, 不执行单点计算。"
                " For MKM fitting use schema=fit_kinetics or pass handoff with model=fit_kinetics,"
                " document, max_forward_solves and optional checkpoint."
                " For model=open, discover schema=potential_protocol for potential or bulk activity"
                " steps, or schema=condition_sweep for paged conditions including reservoir cases."
                " Use schema=backend_probe for availability. For gated microkinetics, request"
                " handoff.cantera_schema=gas|surface|mapped|compare|rate_plot|reaction_flux|rate_sensitivity for Cantera."
                " Reuse the same saved cantera_surface required_followups[0] as prediction in handoff.cantera_rate_plot"
                " and handoff.cantera_reaction_flux at recorded temperatures and time_s; flux is not rate control;"
                " use handoff.cantera_rate_sensitivity for log sensitivity from three saved project YAML runs or"
                " handoff.catmap_schema=export|readback for an external CatMAP run."
                " Schema discovery performs no calculation. Inspect the returned operation type"
                " and caveats to distinguish transients, comparisons and external data."
                " Use schema=external_kinetics_replay for closed-network coverage replay."
                " Closed isomerization requires the full project_free_energy receipt, including"
                " each state's trajectory, elemental references and state_checks."
            ),
            input_schema=object_schema({"task": {"type": "object"}}, required=["task"]),
            handler=_handlers['chem_compute_campaign_plan_followups'],
        ),
        ToolSpec(
            name="chem_compute_campaign_record_recovery_lineage",
            description=(
                "Link distinct parent and recovery IDs and compare declared settings and directories."
                " Check unpaired_scientific_fields. A null scientific_system_changed means incomplete evidence."
            ),
            input_schema=object_schema(
                {
                    "parent_task": {"type": "object"},
                    "recovery_task": {"type": "object"},
                    "failure_class": {"type": "string"},
                    "changed_parameters": {"type": "object"},
                },
                required=["parent_task", "recovery_task"],
            ),
            handler=_handlers['chem_compute_campaign_record_recovery_lineage'],
        ),
        ToolSpec(
            name="chem_compute_campaign_plan_dag",
            description="Classify tasks across all dependency levels. See task_blockers for scheduling and identity errors. Follow dependency_blockers upstream to missing or disputed receipts, gates and cycles.",
            input_schema=object_schema({"tasks": {"type": "array", "items": {"type": "object"}}}),
            handler=_handlers['chem_compute_campaign_plan_dag'],
        ),
        ToolSpec(
            name="chem_compute_campaign_evaluate_triggers",
            description=(
                "Evaluate conditions for campaign expansion or closure. Review unresolved separately from"
                " triggered and not_triggered. Supply one value or threshold per metric."
            ),
            input_schema=object_schema(
                {
                    "metrics": {"type": "object"},
                    "triggers": {"type": "array", "items": {"type": "object"}},
                }
            ),
            handler=_handlers['chem_compute_campaign_evaluate_triggers'],
        ),
        ToolSpec(
            name="chem_compute_campaign_evidence_matrix",
            description=(
                "Preview efficiency.budget or inspect costs, task gates, same-frame MLIP vs DFT errors"
                " and paired A/B/C outcomes. Check rows[].blockers and section_errors. Independent sections"
                " remain readable when one fails."
            ),
            input_schema=object_schema({
                "tasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "cost_only": {
                                "type": "boolean",
                                "description": "Count resources but exclude this system from candidate outcomes.",
                            },
                        },
                    },
                },
                "efficiency": {
                    "type": "object",
                    "description": (
                        "Attempts keyed by system_id and attempt in tasks with optional "
                        "analysis_receipt (matching task_id) and scheduler_receipt (matching job_id "
                        "and remote_workdir). Pass a project_tasks view=full row as task_record with "
                        "your system_id and attempt: a matched single remote submit and its complete retained "
                        "VASP collection count without copying receipts. Supply scheduler_receipt for usage. "
                        "first_dispatch_evidence counts positive evidence only: "
                        "VASP iterations from a scheduler-bound task_record.last_observation.progress "
                        "or job-bound trajectory analysis, and collected vs partial native collection_receipt. "
                        "RUNNING alone is not engine progress. Missing evidence is not failure. "
                        "Queue episodes use episode_id, queued_s and one of "
                        "started_s, cancelled_s or observed_s. Resized allocations use "
                        "scheduler_receipt.allocation_segments and allocation_segments_complete. "
                        "Withdraw a review with acceptance_withdrawn and withdrawal_source_ref. "
                        "Use positive integer attempts, nonblank text system, demand and result IDs, "
                        "and consistent nonblank text or integer event and fault IDs. Outcome flags "
                        "such as accepted, prediction, review, verified and replaced take booleans or null."
                    ),
                    "properties": {
                        "budget": campaign_budget_schema(),
                        "closed": {"type": "boolean"},
                        "group_by": {"type": "array", "items": {"type": "string"}},
                        "events": {"type": "array", "items": {"type": "object"}},
                        "repairs": {
                            "type": "array", "items": {"type": "object"},
                            "description": (
                                "fault_id, attempt, core_hours, accepted, recurred, "
                                "followup_complete and optional followup_until_s and observed_s. "
                                "Use booleans or null for recurred and followup_complete, finite "
                                "nonnegative times and a contiguous attempt history per fault. "
                                "Supply scheduler_state for ongoing charges (core_hours is a lower bound). "
                                "pending counts unresolved scientific outcomes; pending_followup counts "
                                "incomplete follow-ups. See faults[].pending_reason."
                            ),
                        },
                        "reuse": {
                            "type": "array", "items": {"type": "object"},
                            "description": (
                                "Bind a demand_id to a result_id and source_system_id (defaults to "
                                "demand_id). Check verified_reuse and reuse_source_conflicts before "
                                "counting replacements. Missing or withdrawn results are not savings."
                            ),
                        },
                        "intervals": {"type": "array", "items": {"type": "object"}},
                        "workflows": {
                            "type": "array", "items": {"type": "object"},
                            "description": (
                                "id, stages, currency, optional window_complete, report_execution "
                                "and evidence-backed upper_bounds for elapsed_s, fee, dft_core_hours, "
                                "mlip_cpu_hours, gpu_hours, queue_s, transfer_s and human_s."
                            ),
                        },
                        "focus_system_ids": {
                            "type": "array", "items": {"type": "string"}, "uniqueItems": True,
                        },
                        "comparison_window": {
                            "type": "object", "required": ["start_s", "end_s"],
                            "properties": {
                                "start_s": {"type": "number"}, "end_s": {"type": "number"},
                            },
                            "description": "Compare paired A/B/C costs at a common observation cutoff.",
                        },
                        "history": {
                            "type": "object",
                            "description": (
                                "Offline archive replay. Supply inputs and receipts, or read or "
                                "revise an immutable saved snapshot by snapshot_ref."
                            ),
                            "anyOf": [{"required": ["inputs", "receipts"]}, {"required": ["snapshot_ref"]}],
                            "properties": {
                                "save_snapshot": {"type": "boolean"},
                                "snapshot_ref": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                                "compare_to_ref": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                                "group_filter": {
                                    "type": "object", "additionalProperties": {"type": "string"},
                                    "description": "Exact labels in saved group_by. Totals use the complete cohort.",
                                },
                                "repair_records": {
                                    "type": "object", "required": ["shard", "records"],
                                    "properties": {
                                        "shard": {"type": "string", "pattern": "^[0-9a-f]{2}$"},
                                        "records": {"type": "object"},
                                    },
                                    "description": "Restore the original archive rows to a damaged record shard.",
                                },
                                "handoff_limit": {
                                    "type": "integer", "minimum": 1, "maximum": 500,
                                    "description": (
                                        "Discover waiting, failed, cancelled, unknown and missing-receipt "
                                        "rows in a saved archive, scoped by group_filter. Historical only. "
                                        "Missing submission evidence does not prove a job never ran. "
                                        "Pass returned job_id values to detail_ids to inspect receipts."
                                    ),
                                },
                                "handoff_cursor": {
                                    "type": "string",
                                    "description": "Returned next_handoff_cursor for the same snapshot and filter.",
                                },
                                "change_limit": {"type": "integer", "minimum": 1, "maximum": 500},
                                "change_cursor": {"type": "string"},
                                "snapshot_metadata": {
                                    "type": "object",
                                    "description": "Update observation metadata without rereading accounting records.",
                                    "properties": {
                                        "snapshot_observed_s": {"type": ["number", "null"], "minimum": 0},
                                        "snapshot_error": {"type": ["string", "null"]},
                                    },
                                    "additionalProperties": False,
                                },
                                "changes": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "required": ["collection", "id", "action"],
                                        "properties": {
                                            "collection": {"enum": ["inputs", "receipts", "snapshot", "allocations", "reviews"]},
                                            "id": {"type": ["string", "integer"]},
                                            "action": {"enum": ["upsert", "remove"]},
                                            "row": {"type": "object"},
                                        },
                                    },
                                },
                                "inputs": {
                                    "type": "array", "items": {"type": "object", "required": ["rel"]},
                                    "description": "Relative path, optional hashes, observed_hashes and strata.",
                                },
                                "receipts": {
                                    "type": "array", "items": {
                                        "type": "object", "required": ["job_id", "workdir"],
                                    },
                                },
                                "remote_root": {"type": ["string", "null"]},
                                "snapshot": {"type": "array", "items": {"type": "object"}},
                                "snapshot_observed_s": {"type": ["number", "null"], "minimum": 0},
                                "snapshot_error": {"type": ["string", "null"]},
                                "as_of_s": {"type": "number", "minimum": 0},
                                "max_observation_age_s": {"type": "number", "minimum": 0},
                                "allocations": {"type": "array", "items": {"type": "object"}},
                                "reviews": {
                                    "type": "array", "items": {"type": "object"},
                                    "description": (
                                        "job_id, workdir, status, poscar_sha256 and source_ref. "
                                        "Resolved reviews also include artifact_sha256."
                                    ),
                                },
                                "detail_ids": {
                                    "type": "array", "items": {"type": ["string", "integer"]},
                                },
                                "group_by": {
                                    "type": "array", "items": {"type": "string"}, "uniqueItems": True,
                                },
                                "group_limit": {
                                    "type": ["integer", "null"], "minimum": 0,
                                    "description": "Saved snapshots default to 20, allow 0 for summary only and cap each page at 500.",
                                },
                                "group_cursor": {
                                    "type": ["string", "null"],
                                    "description": "Returned next_group_cursor for unchanged evidence.",
                                },
                            },
                        },
                    },
                },
                "validation": {
                    "type": "object",
                    "description": (
                        "For frames give candidate_id, ml, dft, zero-based atom_map and numeric "
                        "geometry_tolerance_angstrom. Force checks use numeric normal, "
                        "near_zero_ev_per_angstrom and optional groups. Match force_basis on both sides. "
                        "For partial constraints specify mask_basis as direct or cartesian. "
                        "When raw_forces_available=false use only active metrics. For endpoint=true give "
                        "stable_substrate indices and dft.independent_label=true to score typed "
                        "labels. Keep ml.optimizer_steps and ml.optimizer_converged from relaxations. "
                        "Optimizer records without explicit true convergence keep geometry only. "
                        "Use eV for energies. Match ml.dft_energy_kind and ml.dft_energy_reference "
                        "for dft_single_point_ev to dft.energy_kind and dft.energy_reference. "
                        "Energy conflicts withhold affected differences or ranks, retaining other metrics. "
                        "Calibration uses edges, holdout_metals, group, optional rule_id, "
                        "max_component_rmse and min_parents. Linked parent_id, material_id, "
                        "rotation_group, sample source_sha256 and DFT observations link samples. "
                        "Supply dft.observation_id globally or within dft.artifact_sha256. "
                        "Without it, retain row diagnostics only, not independent endpoint scores "
                        "or force calibration. See calibration.unkeyed_observations. "
                        "A repeated model and observation count once. Endpoint accuracy averages "
                        "models per observation. See endpoint_observations for conflicts and unkeyed rows. "
                        "Screens require composition, model_version, dft_settings_hash, k, "
                        "degeneracy_ev, validity_rule and candidates. A stratified_srswor draw "
                        "can set seed and rejected_per_stratum."
                    ),
                },
                "paired": {
                    "type": "object",
                    "description": (
                        "Match A/B/C by source geometry, parent, method and hardware. "
                        "Include actual CPU/GPU allocations for retries. Preview or cost-only "
                        "records cannot establish an accepted DFT endpoint. Keep "
                        "optional origin rotation_group within one holdout split. With per_stratum "
                        "and seed, finite_roster compares sampled strata using their population "
                        "sizes. stratify_by optionally adds site, generator, model_version, "
                        "weights_sha256, settings, acceptance rule, environment or hardware."
                    ),
                    "properties": {
                        "origins": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"rotation_group": {"type": "string", "minLength": 1}},
                            },
                        },
                        "runs": {"type": "array", "items": {"type": "object"}},
                        "holdout_metals": {"type": "array", "items": {"type": "string"}},
                        "per_stratum": {"type": "integer", "minimum": 1},
                        "stratify_by": {
                            "type": "array",
                            "uniqueItems": True,
                            "minItems": 1,
                            "items": {
                                "enum": [
                                    "metal", "facet", "adsorbate", "site", "generator",
                                    "model_version", "weights_sha256", "dft_settings_hash",
                                    "acceptance_rule", "environment", "hardware",
                                ],
                            },
                        },
                        "seed": {"type": "integer"},
                        "from_tasks": {
                            "type": "boolean",
                            "description": (
                                "Join attempts from tasks by pair_id and arm, including retries. "
                                "Record resource observations on the task. observed_core_hours "
                                "is a pre-allocation lower bound. Match initial_hash, parent_id, "
                                "metal, facet, adsorbate, settings and acceptance basis to origins. "
                                "Preserve before/after INCAR changes and check parameter_interventions "
                                "before comparing arms."
                            ),
                        },
                        "overhead_system_ids": {
                            "type": "object",
                            "description": (
                                "With from_tasks=true, assign each overhead system_id once, to shared "
                                "or one arm. Keep these tasks separate from paired attempts."
                            ),
                            "properties": {
                                group: {
                                    "type": "array",
                                    "minItems": 1,
                                    "items": {"type": "string", "minLength": 1},
                                }
                                for group in ("shared", "A", "B", "C")
                            },
                            "additionalProperties": False,
                        },
                        "overhead_allocation": {
                            "type": "object",
                            "description": (
                                "With from_tasks and overhead_system_ids, compare unallocated, "
                                "equal and usage-based costs. Use positive relative weights for "
                                "the same beneficiaries within each group. Missing weights leave "
                                "the usage comparison incomplete."
                            ),
                            "properties": {
                                group: {
                                    "type": "object",
                                    "properties": {
                                        "usage": {
                                            "type": "object",
                                            "properties": {
                                                arm: {"type": "number", "exclusiveMinimum": 0}
                                                for arm in (("A", "B", "C") if group == "shared" else (group,))
                                            },
                                            "additionalProperties": False,
                                        },
                                    },
                                    "required": ["usage"],
                                    "additionalProperties": False,
                                }
                                for group in ("shared", "A", "B", "C")
                            },
                            "additionalProperties": False,
                        },
                        "closed": {"type": "boolean"},
                        "limits": {"type": "object"},
                        "paired": {"type": "object"},
                        "paired_sha256": {"type": "string"},
                    },
                },
            }),
            handler=_handlers['chem_compute_campaign_evidence_matrix'],
        ),
        ToolSpec(
            name="chem_compute_campaign_hash_manifest",
            description="Read SHA-256 digests of local artifacts. Relative paths resolve within source_root. Check each file status.",
            input_schema=object_schema(
                {
                    "paths": {"type": "array", "items": {"type": "string"}},
                    "source_root": {"type": "string"},
                },
                required=["paths"],
            ),
            handler=_handlers['chem_compute_campaign_hash_manifest'],
        ),
        ToolSpec(
            name="chem_compute_campaign_plan_candidate_structures",
            description=(
                "Build an engine-neutral candidate-structure manifest from slab/site, "
                "adsorption, fragment, or scan seeds without writing files or running compute. "
                "Use returned task IDs. Repeated IDs are listed in duplicate_task_ids and excluded."
            ),
            input_schema=object_schema(
                {
                    "campaign_id": {"type": "string"},
                    "remote_root": {"type": "string"},
                    "seeds": {"type": "array", "items": {"type": "object"}},
                },
                required=["seeds"],
            ),
            handler=_handlers['chem_compute_campaign_plan_candidate_structures'],
        ),
    ]


def research_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="chem_compute_research_list_plans",
            description=(
                "继续上次的研究计划、恢复研究目标和分支: 只读列出 project_root 下的 objectives, "
                "按目标选 details.objective_ref 再查。歧义只问区别; 按 scope_manifest 和 branch_states "
                "区分只做初筛与继续深入的分支, 不重启 deferred 分支。 "
                "Read-only discovery of project-local research plans. Returns safe plan summaries, "
                "the existing resume token only for waiting plans, and fixed skip diagnostics for "
                "corrupt records; never executes, resumes, polls, or changes a plan. "
                "Use explicit project_root and objective_ref in a new session to read the canonical "
                "goal, matching plan details, branches, evidence gaps and associated tasks before observing jobs. "
                "Pass next_cursor as cursor with the same project and filters for the next page. "
                "Restart discovery if the inventory changed."
            ),
            input_schema=object_schema(
                {
                    "project_root": {"type": "string", "minLength": 1},
                    "objective_ref": {"type": "string", "minLength": 1},
                    "status": {
                        "type": "string",
                        "enum": [
                            "blocked",
                            "cancelled",
                            "completed",
                            "executing",
                            "failed",
                            "needs_information",
                            "partial_failed",
                            "planned",
                            "review",
                            "waiting",
                            "unknown",
                        ],
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "cursor": {"type": "string", "pattern": "^[1-9][0-9]{0,18}:[0-9a-f]{64}$"},
                }
            ),
            handler=_handlers['chem_compute_research_list_plans'],
            annotations={
                "title": "Discover saved research plans",
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        ),
        ToolSpec(
            name="chem_compute_research_orchestrate",
            description=(
                "CHE 电位响应: 核对反应分支的势垒缺项, 不判速率。 "
                "Single internal orchestration entry for Codex. "
                "分子红外吸收峰:SMILES 起步先核查极小值、振动模式和偶极导数;已有频率输出或日志用 log_path 复核红外峰位和强度。"
                "构象是否都算完、单峰红外谱能否代表整体:逐一比对分子几何与选峰回执,再查缺项。"
                "室温或常温下的构象布居、占比与相对丰度:先核查频率、自由能、简并度和补算缺项。"
                "比较两个构象在气相和水相中的稳定顺序:按同一几何配对旧输出,区分单点能差和溶液布居。"
                "比较红外光谱或谱图时区分峰位偏移、同位素位移与显示缩放。 "
                "Turn the user's research question, characterization, materials, and allowed resources into an inspectable plan. "
                "Optionally run prepare/submit/monitor/collect/analyze through existing project tools. "
                "Name the engine and provide input_path for native ORCA inputs. Use log_path for "
                "existing Gaussian logs or local ORCA outputs, vasp_output_dir for VASP results. "
                "For a dihedral scan minimum in one Gaussian log, use available_resources.log_path; "
                "follow analysis_handoff (relaxed_scan import, trajectory, optional candidate export). "
                "For IR peaks from a single existing Gaussian or ORCA log, use available_resources.log_path; "
                "follow analysis_handoff (import then ir). This is a preview, not a calculation. "
                "For independent IR reviews of several logs use labelled local_outputs; follow "
                "analysis_handoff.independent_sources per label. No automatic comparison or overlay. "
                "For gas-phase conformer stability from two existing logs, use available_resources.local_outputs "
                "(task ID to project-relative log) and parameters as for reaction_free_energies: method, basis, "
                "temperature_k, gas environment, reference and target 1atm, one minimum species (smiles, atomnos, "
                "charge, multiplicity, role, rmsd_angstrom). Omit conformers; verified analyses bind automatically. "
                "For multiple labelled ORCA thermochemistry tables in one frequency stage, set "
                "parameters.select_thermal_by_temperature=true to require a unique match for temperature_k. "
                "Input-only checks preview preparation. "
                "For a confirmed VASP relaxation followed by static and frequency stages, "
                "supply workflow_id, max_seconds and the three ordered stages in available_resources. "
                "不同电位下比较自由能图、上坡步骤与质子电子计量。"
                "VASP 的能量用于核对热力学, 比较快慢还需检查过渡态与速率模型。 "
                "For a CHE profile supply available_resources.free_energy using project_free_energy inputs including che_profile. "
                "Declare che_profile.pathways for reaction steps. Read che_profile.barrier_review for evidence gaps, not rates. "
                "For supported monomers and clusters supply free_energy.site_comparison. "
                "For coverage and selectivity supply kinetic_task with a reviewed open condition sweep. "
                "For local ML relaxation before VASP supply screening with project_structure_screen inputs. "
                "A screening handoff leaves DFT pending until candidate lifecycle inputs are bound. "
                "Execution saves the chain. Explicit start_on_create also starts the project worker. "
                "Inspect needs_information and the exact operations before requesting execution. "
                "The registered recipes are vasp.collect-analyze.v1, "
                "vasp.structure-screening.v1, vasp.adsorbate-structure-screening.v1, "
                "vasp.candidate-lifecycle.v1, vasp.adsorption-screening-lifecycle.v1, vasp.neb-lifecycle.v1, vasp.phonon-lifecycle.v1, "
                "vasp.elastic-lifecycle.v1, vasp.defect-lifecycle.v1, vasp.convergence-lifecycle.v1, gaussian.lifecycle.v1, "
                "md.gromacs-lifecycle.v1, and ml.random-forest-compute.v1. "
                "Each recipe declares its own recipe_inputs, stage dependencies, and side-effect "
                "levels; values bind through declarations and validated predecessor receipts. "
                "The collect-analyze recipe only collects explicitly named existing VASP outputs "
                "and analyzes the verified local copy; it does not submit a calculation. "
                "Users do not prepare task graphs or tool calls. Preview is the default; execute=true "
                "may submit within existing project authorization, never invents scientific parameters, "
                "and requires durable plan/receipt saves. Unsupported routes remain previews."
                " execution_backend=queue explicitly binds registered VASP recipe stages to the "
                "existing durable queue and runner; dispatch_limit bounds ready-stage dispatches "
                "per call (default 1, maximum 20); 0 saves/enqueues the plan without executing an adapter, "
                "for a bounded project workflow worker to continue. Preview never enqueues or dispatches."
            ),
            input_schema=object_schema(
                {
                    "research_question": {"type": "string", "minLength": 1},
                    "objective_ref": {"type": "string", "minLength": 1},
                    "user_goal_summary": {"type": "string", "minLength": 1, "maxLength": 1024},
                    "scope_manifest": {
                        "type": "object", "required": ["branches"],
                        "description": "Agent interpretation, maximum 131072 UTF-8 bytes. Preserve comparisons, causal relationships, depth, exclusions, uncovered_scope, blocking_unknowns; branches carry branch_ref, research_question_ref, question and required. Routing hints never define the full user scope.",
                        "properties": {"branches": {"type": "array", "items": {
                            "type": "object", "required": ["branch_ref", "research_question_ref", "question"],
                            "properties": {key: {"type": "string", "minLength": 1}
                                           for key in ("branch_ref", "research_question_ref", "question")},
                        }}},
                    },
                    "goal_revision_source": {"type": "string", "minLength": 1},
                    "branch_updates": {"type": "array", "items": {"type": "object"}},
                    "complete_objective": {"type": "boolean"},
                    "objective_update_only": {"type": "boolean", "description": "Save a user revision or branch evidence review without deriving or executing another plan."},
                    "branch_ref": {"type": "string", "minLength": 1},
                    "research_question_ref": {"type": "string", "minLength": 1},
                    "characterization": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "string"}},
                            {"type": "object"},
                        ]
                    },
                    "materials": {"type": "array", "items": {"type": "string"}},
                    "available_resources": {
                        "type": "object", "minProperties": 1,
                        "description": "Supply at least the project root or a task resource such as free_energy or kinetic_task.",
                    },
                    "project_root": {"type": "string", "minLength": 1},
                    "recipe_id": {
                        "type": "string",
                        "enum": list(REGISTERED_RECIPE_IDS),
                        "description": "One of the finite recipes exposed by the current registry.",
                    },
                    "recipe_inputs": {"type": "object"},
                    "execution_backend": {"type": "string", "enum": ["direct", "queue"]},
                    "dispatch_limit": {"type": "integer", "minimum": 0, "maximum": 20},
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "step_id": {"type": "string", "minLength": 1},
                                "tool_name": {"type": "string", "minLength": 1},
                                "arguments": {"type": "object"},
                                "depends_on": {"type": "array", "items": {"type": "string"}},
                                "after_terminal": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Wait for a submit-parent monitor's confirmed terminal job identity; no successful-data dependency.",
                                },
                                "stage_kind": {"type": "string"},
                                "resume_policy": {"type": "string"},
                                "terminal_statuses": {"type": "array", "items": {"type": "string"}},
                                "poll_after_seconds": {"type": ["integer", "null"], "minimum": 0},
                                "result_requirements": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                            "required": ["step_id", "tool_name"],
                            "additionalProperties": False,
                        },
                    },
                    "execute": {"type": "boolean"},
                },
                required=["research_question", "available_resources"],
            ),
            handler=_handlers['chem_compute_research_orchestrate'],
            annotations={
                "title": "Coordinate a research calculation",
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": False,
                "openWorldHint": True,
            },
        ),
        ToolSpec(
            name="chem_compute_research_continue",
            description=(
                "Continue a previously waiting research plan from its project-local plan record. "
                "Set execute=false to inspect without advancing. Direct continuations default to advance. "
                "When advancing, the current monitor stage is invoked again; completed prerequisite stages are not "
                "repeated, and collection/analysis remain blocked until a terminal observation exists."
                " Queued plans require execute=true to advance and rotate resume_token after "
                "each bounded call; repeating the same token returns the saved outcome."
            ),
            input_schema=object_schema(
                {
                    "project_root": {"type": "string", "minLength": 1},
                    "plan_id": {"type": "string", "minLength": 1},
                    "resume_token": {"type": "string", "minLength": 1},
                    "execute": {"type": "boolean"},
                    "dispatch_limit": {"type": "integer", "minimum": 0, "maximum": 20},
                },
                required=["project_root", "plan_id", "resume_token"],
            ),
            handler=_handlers['chem_compute_research_continue'],
            annotations={
                "title": "Continue a research calculation",
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": False,
                "openWorldHint": True,
            },
        ),
        ToolSpec(
            name="chem_compute_research_replan",
            description=(
                "Validate answers to a saved clarification plan and persist a new read-only "
                "plan with parent lineage. Answers are bound to request_id and answer_type; "
                "the parent is never overwritten, project tools are never called, and execute "
                "is not supported by this entry. Scientific decisions, authorization and "
                "dispatch remain separate gates."
            ),
            input_schema=object_schema(
                {
                    "project_root": {"type": "string", "minLength": 1},
                    "parent_plan_id": {"type": "string", "minLength": 1},
                    "answers": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "request_id": {"type": "string", "minLength": 1},
                                "value": {},
                            },
                            "required": ["request_id", "value"],
                            "additionalProperties": False,
                        },
                    },
                    "execute": {"type": "boolean"},
                },
                required=["project_root", "parent_plan_id", "answers"],
            ),
            handler=_handlers['chem_compute_research_replan'],
            annotations={
                "title": "Replan from clarification answers",
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        ),
    ]


def advice_tools(_handlers) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="chem_compute_text_input_hygiene",
            description=(
                "Scan or normalize current-workdir computational text inputs for LF, UTF-8 BOM, "
                "and binary-safe role handling across schedulers, VASP, Gaussian, ORCA, CP2K, "
                "QE, LAMMPS, GROMACS, xTB/CREST, and manifests."
            ),
            input_schema=object_schema(
                {
                    "workdir": {"type": "string"},
                    "mode": {"type": "string"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "dry_run": {"type": "boolean"},
                    "preflight_issue_status": {"type": "string"},
                    "treat_potcar_as_text_input": {"type": "boolean"},
                    "max_file_bytes": {"type": "integer"},
                    "timeout_seconds": {"type": "integer"},
                },
                required=["workdir"],
            ),
            handler=_handlers['chem_compute_text_input_hygiene'],
        ),
        ToolSpec(
            name="chem_compute_recommend_engine_settings",
            description=(
                "Build a read-only, research-backed engine settings recommendation package. "
                "The router emits a Codex/web/literature evidence search plan, gates caller-supplied "
                "external evidence, and delegates implemented engine recommendations such as VASP."
            ),
            input_schema=object_schema(
                {
                    "engine": {"type": "string"},
                    "workdir": {"type": "string"},
                    "backend": {"type": "string"},
                    "target": {"type": "string"},
                    "task_family": {"type": "string"},
                    "system_type": {"type": "string"},
                    **periodic_sampling_properties(),
                    **vasp_structure_selection_properties(),
                    "structure_path": {
                        "type": "string",
                        "description": "Relative to workdir. Remote selection must be POSCAR, CONTCAR, *.vasp or *.poscar in workdir. Omit for POSCAR.",
                    },
                    "method_profile": {"type": "string"},
                    "surface_axis": {"type": "string", "description": "Cartesian surface normal x, y or z. Review lattice alignment before use."},
                    "adsorbate_indices": {"type": "array", "items": {"type": "integer"}},
                    "slab_indices": {"type": "array", "items": {"type": "integer"}},
                    "atom_indices_index_base": {"type": "integer", "enum": [0, 1]},
                    "fixed_layer_count": {"type": "integer", "minimum": 1},
                    "evidence_mode": {"type": "string"},
                    "external_evidence_results": {"type": "array", "items": {"type": "object"}},
                    "include_element_magmom": {"type": "boolean"},
                    "magnetic_order": {"type": "object"},
                    "bare_slab_workdir": {"type": "string"},
                    "slab_match_distance_angstrom": {"type": "number", "exclusiveMinimum": 0},
                    "aimd_temperature_schedule": {"type": "object"},
                    "remote_root": {"type": "string", "minLength": 1},
                    "remote_fixture_mode": {"type": "string"},
                    "remote_max_file_bytes": {"type": "integer"},
                },
                required=["engine", "workdir"],
            ),
            handler=_handlers['chem_compute_recommend_engine_settings'],
        ),
        ToolSpec(
            name="chem_compute_side_effect_policy",
            description="Return the shared side-effect level contract used by Chem Compute MCP tools.",
            input_schema=object_schema({}),
            handler=_handlers['chem_compute_side_effect_policy'],
        ),
    ]
