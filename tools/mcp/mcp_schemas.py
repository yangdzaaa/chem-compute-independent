"""MCP schema, compatibility aliases and SDK tool projections."""
from __future__ import annotations

import json
import re
from typing import Any

import jsonschema
from chem_compute_core.collection_source_attestation import RemoteCollectionSourceAttestationV1
from chem_compute_core.execution_lifecycle import ExecutionActionKind
from chem_compute_core.execution_mode import (
    ExecutionMode,
    configured_execution_mode,
    normalize_execution_mode,
)
from chem_mcp_shared import JsonDict, ToolSpec
from execution_authority import DECISION_CONTEXT_FIELDS, execution_authority_required
from mcp_profiles import _DIRECT_SLURM_SUBMIT_TOOLS as _DIRECT_SLURM_SUBMIT_TOOLS
from mcp_profiles import LOCAL_BATCH_TOOLS, PURE_LOCAL_READS
from mcp_profiles import MCP_DISCOVERY_DETAILS as MCP_DISCOVERY_DETAILS
from mcp_profiles import MCP_DISCOVERY_STAGE_TOOLS as MCP_DISCOVERY_STAGE_TOOLS
from mcp_profiles import (
    MCP_DISCOVERY_SUMMARY_MAX_ENUM_VALUES as MCP_DISCOVERY_SUMMARY_MAX_ENUM_VALUES,
)
from mcp_profiles import (
    MCP_DISCOVERY_SUMMARY_MAX_PROPERTIES as MCP_DISCOVERY_SUMMARY_MAX_PROPERTIES,
)
from mcp_profiles import PROJECT_FACADE_CONTRACT_VERSION as PROJECT_FACADE_CONTRACT_VERSION
from project_background import submission_monitor_options_schema

from mcp import types as mcp_types


def neb_restart_schema():
    return {
        "type": "object", "additionalProperties": False,
        "description": "New NEB task from all CONTCARs and endpoint POSCARs. Choose a recorded remote parent_task_id or a local source_dir. Set input_bundle_arguments.potcar_path to verify an existing local POTCAR in preview. Remote previews with remote_workdir defer POTCAR only when no source is supplied. Execution still requires a validated source or generation plan.",
        "properties": {
            "source_dir": {"type": "string", "minLength": 1},
            "parent_task_id": {"type": "string", "minLength": 1},
            "expected_step": {"type": "integer", "minimum": 1},
            "inherit_settings": {"type": "boolean", "default": False, "description": "Use parent INCAR and regular KPOINTS mesh with explicit INCAR overrides and clean electronic start. Otherwise compile from the new input bundle."},
        },
        "required": ["expected_step"],
        "oneOf": [{"required": ["source_dir"]}, {"required": ["parent_task_id"]}],
    }


def mcp_tool_compatibility_prefixes(server: str) -> tuple[str, ...]:
    server_underscore = server.replace("-", "_")
    server_dash = server.replace("_", "-")
    return (
        f"mcp__chem_{server_underscore}.",
        f"mcp__chem_{server_underscore}__",
        f"mcp__chem_{server_underscore}_",
        f"mcp__chem_{server_underscore}",
        f"mcp__chem-{server_dash}.",
        f"mcp__chem-{server_dash}__",
        f"mcp__chem-{server_dash}-",
        f"mcp__chem-{server_dash}",
    )


def normalize_tool_call_name(server: str, name: str, tools: dict[str, ToolSpec]) -> str:
    if name in tools:
        return name
    for prefix in mcp_tool_compatibility_prefixes(server):
        if name.startswith(prefix):
            candidate = name[len(prefix) :].lstrip("._-")
            if candidate in tools:
                return candidate
    return name


def mcp_dispatch_schema(schema: JsonDict) -> JsonDict:
    return json.loads(json.dumps(schema))


def mcp_tool_input_schema(
    server: str,
    tool: ToolSpec,
    *,
    mode: ExecutionMode | str | None = None,
    arguments: JsonDict | None = None,
    copy_unmodified: bool = True,
) -> JsonDict:
    schema_mode = configured_execution_mode() if mode is None else normalize_execution_mode(mode)
    direct_submit = tool.name in _DIRECT_SLURM_SUBMIT_TOOLS
    strict_path = execution_authority_required(
        server=server, tool=tool.name, arguments=arguments, mode=ExecutionMode.CONTROLLED
    )
    declared_mode = tool.input_schema.get("properties", {}).get("execution_mode")
    update_default = (
        isinstance(declared_mode, dict)
        and "default" in declared_mode
        and declared_mode["default"] != schema_mode.value
    )
    if not copy_unmodified and not direct_submit and not strict_path and not update_default:
        return tool.input_schema
    schema = mcp_dispatch_schema(tool.input_schema)
    if direct_submit:
        properties = schema.setdefault("properties", {})
        properties.update(
            {
                "project_root": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Local project identity used to scope monitor evidence for this exact submission.",
                },
                "background_monitor": {
                    "type": "boolean",
                    "default": True,
                    "description": "Register a read-only terminal-state monitor for the exact Slurm job IDs returned by this submission.",
                },
                "monitor_max_seconds": {
                    "type": "integer",
                    "minimum": 60,
                    "maximum": 604800,
                    "default": 86400,
                },
                "monitor_poll_seconds": {
                    "type": "integer",
                    "minimum": 15,
                    "maximum": 3600,
                    "default": 180,
                },
                "monitor_options": submission_monitor_options_schema(),
            }
        )
    if not strict_path:
        if update_default:
            schema["properties"]["execution_mode"]["default"] = schema_mode.value
        return schema
    properties = schema.setdefault("properties", {})
    if tool.name == "vasp_input_bundle_compile" or tool.name.startswith("gaussian_render_"):
        properties.setdefault("project_root", {"type": "string", "minLength": 1})
    properties["execution_mode"] = {
        "type": "string",
        "enum": [item.value for item in ExecutionMode],
        "default": schema_mode.value,
    }
    if schema_mode is not ExecutionMode.CONTROLLED:
        return schema
    decision_context_schema = {
        "type": "object",
        "properties": {
            "research_decision_package_ref": {"type": "string", "minLength": 1},
            "research_decision_package_version": {"type": "integer", "minimum": 1},
            "research_decision_package_sha256": {"type": "string", "pattern": "^[0-9a-fA-F]{64}$"},
            "method_decision_ref": {"type": "string", "minLength": 1},
            "method_decision_version": {"type": "integer", "minimum": 1},
            "method_decision_sha256": {"type": "string", "pattern": "^[0-9a-fA-F]{64}$"},
            "modeling_decision_ref": {"type": "string", "minLength": 1},
            "modeling_decision_version": {"type": "integer", "minimum": 1},
            "modeling_decision_sha256": {"type": "string", "pattern": "^[0-9a-fA-F]{64}$"},
            "parameter_decision_set_refs": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string", "minLength": 1},
            },
            "parameter_decision_set_versions": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "integer", "minimum": 1},
            },
            "parameter_decision_set_sha256": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string", "pattern": "^[0-9a-fA-F]{64}$"},
            },
            "task_graph_ref": {"type": "string", "minLength": 1},
            "task_node_ref": {"type": "string", "minLength": 1},
            "task_center_admission_ref": {"type": "string", "minLength": 1},
            "state_center_snapshot_ref": {"type": "string", "minLength": 1},
            "state_center_snapshot_sha256": {"type": "string", "pattern": "^[0-9a-fA-F]{64}$"},
        },
        "required": list(DECISION_CONTEXT_FIELDS),
        "additionalProperties": False,
    }
    properties["decision_context"] = decision_context_schema
    properties["execution_binding"] = {
        "type": "object",
        "properties": {
            "attempt_ref": {"type": "string", "minLength": 1},
            "action_id": {"type": "string", "minLength": 1},
            "action_kind": {
                "type": "string",
                "enum": [item.value for item in ExecutionActionKind],
            },
            "attempt_number": {"type": "integer", "minimum": 1},
            "authorization_ref": {
                "type": "object",
                "properties": {
                    "ref_id": {"type": "string", "minLength": 1},
                    "ref_type": {"type": "string", "minLength": 1},
                },
                "required": ["ref_id", "ref_type"],
                "additionalProperties": False,
            },
            "input_refs": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "ref_id": {"type": "string", "minLength": 1},
                        "ref_type": {"type": "string", "minLength": 1},
                    },
                    "required": ["ref_id", "ref_type"],
                    "additionalProperties": False,
                },
            },
            "input_sha256": {"type": "string", "pattern": "^[0-9a-fA-F]{64}$"},
            "idempotency_key": {"type": "string", "minLength": 1},
        },
        "required": [
            "attempt_ref",
            "action_kind",
            "authorization_ref",
            "input_refs",
            "input_sha256",
        ],
        "additionalProperties": False,
    }
    required = list(schema.get("required") or [])
    if "decision_context" not in required:
        required.append("decision_context")
    schema["required"] = required
    return schema


def mcp_tool_compatibility_aliases(server: str, canonical_name: str) -> list[str]:
    return [f"{prefix}{canonical_name}" for prefix in mcp_tool_compatibility_prefixes(server)]


def json_schema_defaults(schema: JsonDict) -> JsonDict:
    defaults: JsonDict = {}
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return defaults
    for name, child in properties.items():
        if not isinstance(child, dict):
            continue
        if "default" in child:
            defaults[name] = child["default"]
            continue
        nested = json_schema_defaults(child)
        if nested:
            defaults[name] = nested
    return defaults


def minimal_json_schema_value(schema: JsonDict) -> Any:
    if "default" in schema:
        return schema["default"]
    examples = schema.get("examples")
    if isinstance(examples, list) and examples:
        return examples[0]
    enum = schema.get("enum")
    if isinstance(enum, list) and enum:
        return enum[0]
    if "const" in schema:
        return schema["const"]
    expected_type = schema.get("type")
    if isinstance(expected_type, list):
        expected_type = next((item for item in expected_type if item != "null"), "null")
    if expected_type == "object":
        properties = schema.get("properties") or {}
        return {
            name: minimal_json_schema_value(properties[name])
            for name in schema.get("required") or []
            if isinstance(properties.get(name), dict)
        }
    if expected_type == "array":
        item_schema = schema.get("items")
        minimum = int(schema.get("minItems") or 0)
        if minimum > 0 and isinstance(item_schema, dict):
            return [minimal_json_schema_value(item_schema) for _ in range(minimum)]
        return []
    if expected_type == "string":
        return "example"
    if expected_type == "integer":
        return int(schema.get("minimum") or 0)
    if expected_type == "number":
        return float(schema.get("minimum") or 0.0)
    if expected_type == "boolean":
        return False
    return None


def mcp_tool_examples(tool: ToolSpec, input_schema: JsonDict | None = None) -> list[JsonDict]:
    """Publish only examples that fit the displayed mode, without inventing authority."""
    if tool.examples:
        candidates = [dict(example) for example in tool.examples]
    else:
        example = minimal_json_schema_value(tool.input_schema)
        candidates = [example if isinstance(example, dict) else {}]
    validator = jsonschema.Draft202012Validator(input_schema if input_schema is not None else tool.input_schema)
    return [candidate for candidate in candidates if validator.is_valid(candidate)]


def _mcp_discovery_schema_summary(schema: object, *, depth: int = 0) -> JsonDict:
    """Return the small, guidance-only part of a JSON schema.

    ``chem_compute_list_tools`` is a router tool, so its result is placed in the
    model context as ordinary tool output.  Full Pydantic schemas for VASP and
    ML tools can be hundreds of kilobytes; the project discovery path only needs
    names and required fields to choose a next tool.  A caller can request the
    authoritative schema with ``detail=full``.
    """

    if not isinstance(schema, dict):
        return {}
    summary: JsonDict = {}
    for key in (
        "type",
        "const",
        "default",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "format",
        "$ref",
    ):
        if key in schema:
            summary[key] = schema[key]
    for key in ("enum", "anyOf", "oneOf"):
        value = schema.get(key)
        if not isinstance(value, list):
            continue
        if key == "enum":
            summary[key] = value[:MCP_DISCOVERY_SUMMARY_MAX_ENUM_VALUES]
            if len(value) > MCP_DISCOVERY_SUMMARY_MAX_ENUM_VALUES:
                summary[f"{key}_truncated"] = True
        elif depth == 0:
            summary[key] = [
                _mcp_discovery_schema_summary(item, depth=depth + 1) for item in value[:8]
            ]
            if len(value) > 8:
                summary[f"{key}_truncated"] = True
    required = schema.get("required")
    if isinstance(required, list) and required:
        summary["required"] = [str(item) for item in required]
    properties = schema.get("properties")
    if isinstance(properties, dict):
        names = [str(name) for name in properties]
        if depth >= 1:
            summary["property_names"] = names[:MCP_DISCOVERY_SUMMARY_MAX_PROPERTIES]
            summary["property_count"] = len(names)
        else:
            # The all-tools response only needs a field inventory.  Returning
            # per-field bounds and nested models here recreates the large
            # schema payload this summary mode is intended to avoid.
            summary["field_names"] = names[:MCP_DISCOVERY_SUMMARY_MAX_PROPERTIES]
            summary["field_count"] = len(names)
            if len(names) > MCP_DISCOVERY_SUMMARY_MAX_PROPERTIES:
                summary["field_names_truncated"] = True
    items = schema.get("items")
    if isinstance(items, dict):
        summary["items"] = _mcp_discovery_schema_summary(items, depth=depth + 1)
    additional = schema.get("additionalProperties")
    if isinstance(additional, bool):
        summary["additionalProperties"] = additional
    return summary


def _mcp_discovery_detail(arguments: JsonDict) -> str:
    raw_detail = arguments.get("detail")
    if raw_detail is None or str(raw_detail).strip() == "":
        if "selections" in arguments:
            return "input"
        return "full" if arguments.get("tool") or arguments.get("tools") else "index"
    detail = str(raw_detail).strip().lower()
    if detail == "names":
        return "index"
    if detail not in MCP_DISCOVERY_DETAILS:
        allowed = ", ".join(MCP_DISCOVERY_DETAILS)
        raise ValueError(f"detail must be one of: {allowed}")
    return detail


def mcp_sdk_tool(server: str, tool: ToolSpec) -> mcp_types.Tool:
    # Deprecated aliases are still accepted and listed in named full discovery.
    input_schema = mcp_tool_input_schema(server, tool, mode=configured_execution_mode())
    annotations = (
        mcp_types.ToolAnnotations.model_validate(tool.annotations)
        if tool.annotations is not None
        else None
    )
    return mcp_types.Tool(
        name=tool.name,
        description=tool.description,
        inputSchema=input_schema,
        outputSchema=tool.output_schema,
        annotations=annotations,
        _meta={
            "chem.compute/contractVersion": "chem.mcp.discovery.v1",
            "chem.compute/canonicalName": tool.name,
        },
        examples=mcp_tool_examples(tool, input_schema),
        defaults=json_schema_defaults(input_schema),
    )


# Catalog copy, not tool aliases or execution routes. Keep the first step visible
# in the compact 160-character index as well as the detailed discovery view.
_DISCOVERY_HINTS = {
    "chem_compute_research_orchestrate": (
        "SMILES 初始构象与低能构象筛选、优化后极小值复核和振动峰: 先核实分子身份及计算条件。"
    ),
    "visualization_molecular_analysis": (
        "构象复用与溶剂变化重算核对: conformer_inputs, parameters.review_only=true, "
        "workload_review。先核对原始输出。"
    ),
    "chem_compute_project_status": (
        "Slurm 作业被取消: 谁取消、谁撤单看 cancellation.requester_uid, 非实名。"
        "按 task_ids 查, node_filter 筛节点, exit_utc 为退出时间。旧观测用 page_token。"
        "挂掉的 VASP 同类问题对照 repeated_signals。"
        "项目任务记录用 status_scope=project。作业账号 scheduler_login 不代表请求人。"
        "旧观测须保留原查询范围, 未记录 UID 时请求人未知。"
        "对照失败阶段、首发信号与节点。共同症状不能证明故障原因相同。"
        "作业占着的节点数看 observed_distinct_nodes, 核对 observed_node_coverage。"
        "作业排队原因: 等待原因汇总看 pending_reasons。"
    ),
    "chem_compute_project_tasks": (
        "任务未收齐或还没收完 view=results: next_call/review。比吸附能 vasp_adsorption_run。PySCF 原件另核。缺件 vasp_evidence。"
    ),
    "chem_compute_project_collect": (
        "结果没收齐时接着收取或断点补收: 先查任务卡, 按 next_call 原范围继续。"
    ),
    "structure_check_connectivity": (
        "XYZ 分子坐标文件做气相单点能或真空单点前, 用 structure_path 只读核对结构、帧、周期性、"
        "电荷和自旋多重度。identity_record 只报告声明, 缺项不猜。先确认方法、基组再预览输入。"
        "气相能量如 PySCF PBE/STO-3G 单点按 Skill 的 Local molecular single point 预览, 本工具不算能量。"
    ),
    "structure_build_defect": (
        "构建表面空位: 按 site_index 去掉表面的指定原子, 保留挖掉原子前的 POSCAR 和 builder_receipt。"
    ),
    "structure_build_adsorption_sites": (
        "表面放置吸附物分子。放在空位上时用原始结构和回执填 placement.vacancy_source, "
        "slab_path 指向未改动的缺陷结构。"
    ),
    "spectroscopy_broaden_ir": (
        "同位素氘代前后伸缩峰对应 (O-H/O-D): stretch_comparison 需同一几何的全套振动位移、质量和原子映射。"
    ),
}


def mcp_discovery_description(name: str, description: str) -> str:
    hint = _DISCOVERY_HINTS.get(name)
    return f"{hint} {description}" if hint else description


def mcp_discovery_index_row(name: str, description: str) -> JsonDict:
    if len(description) > 160:
        description = description[:157].rsplit(" ", 1)[0] + "..."
    return {"name": name, "description": description}


def mcp_tool_discovery_row(
    server: str,
    tool: ToolSpec,
    *,
    mode: ExecutionMode | str | None = None,
    detail: str = "full",
    copy_input: bool = True,
) -> JsonDict:
    schema_mode = configured_execution_mode() if mode is None else normalize_execution_mode(mode)
    batch = {"local_batch": True} if tool.name in LOCAL_BATCH_TOOLS.get(server, ()) else {}
    if schema_mode is not ExecutionMode.CONTROLLED and (server, tool.name) in PURE_LOCAL_READS:
        batch["execution_reuse_available"] = True
    if detail in {"index", "summary"}:
        index = mcp_discovery_index_row(tool.name, mcp_discovery_description(tool.name, tool.description))
        if detail == "index":
            return index
    input_schema = mcp_tool_input_schema(
        server, tool, mode=schema_mode,
        copy_unmodified=copy_input,
    )
    if detail == "input":
        return {"name": tool.name, "inputSchema": input_schema, **batch}
    if detail == "summary":
        return {
            "name": tool.name,
            **batch,
            "description": index["description"],
            "schema_detail": "summary",
            "input_schema_summary": _mcp_discovery_schema_summary(input_schema),
            "output_schema_available": tool.output_schema is not None,
        }
    contract = {
        "name": tool.name,
        **batch,
        "description": mcp_discovery_description(tool.name, tool.description),
        "schema_detail": detail,
        "inputSchema": input_schema,
        "outputSchema": tool.output_schema,
        "annotations": dict(tool.annotations or {}),
    }
    if detail == "contract":
        return contract
    return {
        **contract,
        "canonical_name": tool.name,
        "examples": mcp_tool_examples(tool, input_schema),
        "defaults": json_schema_defaults(input_schema),
        "compatibility_aliases": mcp_tool_compatibility_aliases(server, tool.name),
        "alias_status": "deprecated",
    }


def mcp_expected_fields(schema: JsonDict) -> list[str]:
    return sorted(str(item) for item in schema.get("required") or [])


def _validation_issues(error):
    """Report the selected object variant's child paths, never a dump of the whole batch."""
    if error.validator == "oneOf" and error.context and isinstance(error.instance, dict):
        variants = error.validator_value
        # A single-route batch also has a batch key, but the mixed route
        # explicitly forbids a top-level tool and server.
        excluded = {
            child.schema_path[0] for child in error.context
            if child.validator == "not" and not child.path and len(child.schema_path) == 2
        }
        candidates = [
            i for i, branch in enumerate(variants)
            if isinstance(branch, dict) and branch.get("required")
            and set(branch["required"]) <= error.instance.keys() and i not in excluded
        ]
        if len(candidates) == 1 and all(isinstance(v, dict) and v.get("required") for v in variants):
            selected = [child for child in error.context if child.schema_path and child.schema_path[0] == candidates[0]]
            if selected:
                for child in selected:
                    yield from _validation_issues(child)
                return
    yield error


def _constraint_message(error: jsonschema.ValidationError) -> str:
    # jsonschema messages often include repr(instance), even for a short object
    # containing credentials. Only describe the public schema constraint.
    rule = error.validator or "schema"
    expected = error.validator_value
    if isinstance(expected, (str, int, float, list)):
        rendered = str(expected)
        if len(rendered) <= 160:
            if rule == "pattern":
                return f"does not match pattern {rendered}"
            if rule in {"minLength", "minItems"}:
                return f"is too short ({rule} {rendered})"
            if rule in {"maxLength", "maxItems"}:
                return f"is too long ({rule} {rendered})"
            return f"expected {rule} {rendered}"
    return f"failed {rule} validation"


def validate_mcp_arguments(schema: JsonDict, value: Any, *, path: str = "arguments") -> list[str]:
    validator = jsonschema.Draft202012Validator(schema)
    formatted: list[str] = []
    reported_required = set()
    for error in sorted(
        (issue for failure in validator.iter_errors(value) for issue in _validation_issues(failure)),
        key=lambda item: tuple((isinstance(part, int), part) for part in item.absolute_path),
    ):
        location = path
        for part in error.absolute_path:
            location += f"[{part}]" if isinstance(part, int) else f".{part}"
        if error.validator == "required" and isinstance(error.instance, dict):
            # jsonschema reports one error per absent field for this same rule.
            rule = (location, tuple(error.validator_value))
            if rule in reported_required:
                continue
            reported_required.add(rule)
            for field in error.validator_value:
                if field not in error.instance:
                    formatted.append(f"{location}.{field} is required")
            continue
        if error.validator == "additionalProperties" and isinstance(error.instance, dict):
            properties = error.schema.get("properties") or {}
            patterns = error.schema.get("patternProperties") or {}
            extra = [field for field in sorted(set(error.instance) - set(properties))
                     if not any(re.search(pattern, field) for pattern in patterns)]
            if extra:
                formatted.extend(f"{location}.{field} is not allowed" for field in extra)
                continue
        if error.validator == "not" and isinstance(error.instance, dict) and isinstance(error.validator_value, dict):
            choices = error.validator_value.get("anyOf", [])
            if choices and all(
                isinstance(c, dict) and set(c) == {"required"} and len(c["required"]) == 1
                for c in choices
            ):
                matches = [c["required"][0] for c in choices if c["required"][0] in error.instance]
                if matches:
                    formatted.extend(f"{location}.{field} is not allowed" for field in matches)
                    continue
        if error.validator in ("oneOf", "anyOf", "not") and isinstance(error.instance, (dict, list)):
            message = f"{location}: failed {error.validator} validation"
            if error.validator != "not":
                choices = [" + ".join(v["required"]) for v in error.validator_value
                           if isinstance(v, dict) and v.get("required")]
                if len(choices) == len(error.validator_value):
                    message += ", check alternatives: " + " or ".join(choices)
            formatted.append(message[:512])
            continue
        formatted.append(f"{location}: {_constraint_message(error)}")
    return list(dict.fromkeys(formatted))


def mcp_invocation_output_schema() -> JsonDict:
    stage_properties = {
        "stage_response_version": {"type": "string"},
        "stage": {"type": "string"},
        "source_mode": {"type": "string"},
        "backend": {"type": ["string", "null"]},
        **{
            key: {"type": "boolean"}
            for key in (
                "execution_requested",
                "execution_performed",
                "files_written",
                "process_started",
                "scheduler_accepted",
                "execution_completed",
                "output_collected",
                "output_parsed",
                "integrity_passed",
                "scientific_qualification_passed",
                "evidence_recorded",
                "claim_release_allowed",
            )
        },
        "qualification_ceiling": {"type": "string"},
        "blockers": {"type": "array", "items": {"type": "string"}},
        **{
            key: {"type": ["string", "null"]}
            for key in ("run_id", "attempt_id", "input_hash", "output_hash")
        },
    }
    stage_required = list(stage_properties)
    return object_schema(
        {
            "stage_response": {
                "type": "object",
                "properties": stage_properties,
                "required": stage_required,
            },
            "contract_version": {"type": "string", "const": "chem.mcp.invocation.v1"},
            "router_elapsed_s": {"type": "number", "minimum": 0, "description": "In-process dispatch including handler; excludes client transport."},
            "selection": {"type": "object"},
            "status": {
                "type": "string",
                "enum": ["ok", "partial", "blocked", "failed", "error"],
            },
            "requested_server": {"type": ["string", "null"]},
            "server": {"type": "string"},
            "server_alias_used": {"type": ["string", "null"]},
            "requested_tool": {"type": "string"},
            "canonical_tool": {"type": ["string", "null"]},
            "compatibility_alias_used": {"type": "boolean"},
            "handler_executed": {"type": "boolean"},
            "call_status": {"type": "string", "enum": ["ok", "error"]},
            "result_status": {
                "type": "string",
                "enum": ["ok", "partial", "blocked", "failed", "unknown"],
            },
            "result": {"type": ["object", "null"]},
            "background_monitor": {"type": "object"},
            "error": {"type": ["object", "null"]},
            "execution_mode": {"type": ["string", "null"]},
            "run_id": {"type": "string"},
            "can_promote_to_success": {"type": "boolean", "const": False},
        },
        required=[
            "contract_version",
            "status",
            "requested_server",
            "server",
            "server_alias_used",
            "requested_tool",
            "canonical_tool",
            "compatibility_alias_used",
            "handler_executed",
            "call_status",
            "result_status",
            "result",
            "error",
            "execution_mode",
            "run_id",
            "can_promote_to_success",
            "stage_response",
        ],
    )


def mcp_discovery_output_schema() -> JsonDict:
    return object_schema(
        {
            "contract_version": {"type": "string", "const": "chem.mcp.discovery.v1"},
            "status": {"type": "string", "enum": ["ok", "partial", "error"]},
            "requested_server": {"type": ["string", "null"]},
            "server": {"type": "string"},
            "server_alias_used": {"type": ["string", "null"]},
            "requested_tool": {"type": ["string", "null"]},
            "requested_tools": {"type": "array", "items": {"type": "string"}},
            "tool_count": {"type": "integer", "minimum": 0},
            "available_tool_count": {"type": "integer", "minimum": 0},
            "tools": {"type": "array", "items": {"type": "object"}},
            "execution_mode": {"type": ["string", "null"]},
            "detail": {"type": ["string", "null"], "enum": [*MCP_DISCOVERY_DETAILS, None]},
            "stage": {"type": ["string", "null"], "enum": [*MCP_DISCOVERY_STAGE_TOOLS, None]},
            "schema_version": {"type": "string"},
            "catalog_version": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
            "catalog_cache_hits": {"type": "integer", "minimum": 1},
            "unavailable_servers": {"type": "array", "items": object_schema(
                {"server": {"type": "string"}, "reason": {"type": "string"}},
                required=["server", "reason"],
            )},
            "match_count": {"type": "integer", "minimum": 0},
            "offset": {"type": "integer", "minimum": 0},
            "schema_reused": {"type": "boolean"},
            "schema_cache_hits": {
                "type": "integer", "minimum": 1, "maximum": 32,
                "description": "Selected definitions loaded from the server's persistent cache.",
            },
            "not_modified": {"type": "boolean"},
            "reused_tools": {
                "type": "array",
                "items": object_schema(
                    {
                        "server": {"type": "string"},
                        "name": {"type": "string"},
                        "schema_version": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                        "position": {"type": "integer", "minimum": 0, "maximum": 31},
                        "call_with": {"type": "string", "enum": ["direct", "chem_compute_call_tool"]},
                    },
                    required=["server", "name", "schema_version", "position", "call_with"],
                ),
                "description": "Client-retained schema rows with zero-based positions in the selected result.",
            },
            "invalidated_tools": {
                "type": "array",
                "items": object_schema(
                    {"server": {"type": "string"}, "name": {"type": "string"},
                     "reason": {"enum": ["unavailable", "version_mismatch"]}},
                    required=["server", "name", "reason"],
                ),
            },
            "empty_reason": {"type": "string"},
            "next_call": {"type": "object"},
            "correction_call": {"type": "object", "description": "Discover proposed spelling corrections together; inspect the canonical tools before invocation."},
            "retry_call": {"type": "object", "description": "Retry the unavailable domains in a partial catalog search."},
            "call_with": {"type": "string", "enum": ["direct", "chem_compute_call_tool"]},
            "error": {"type": ["object", "null"]},
            "can_promote_to_success": {"type": "boolean", "const": False},
        },
        required=[
            "contract_version",
            "status",
            "requested_server",
            "server",
            "server_alias_used",
            "tool_count",
            "tools",
            "execution_mode",
            "error",
            "can_promote_to_success",
        ],
    )


def project_facade_output_schema(*, compact_submit: bool = False) -> JsonDict:
    """Describe the stable user-facing fields shared by project facades."""

    schema = passthrough_object_schema(
        {
            "contract_version": {
                "type": "string",
                "const": PROJECT_FACADE_CONTRACT_VERSION,
            },
            "status": {"type": "string"},
            "action": {
                "type": "string",
                "enum": ["prepare", "status", "submit", "collect", "analyze"],
            },
            "project_root": {"type": ["string", "null"]},
            "task_id": {"type": ["string", "null"]},
            "engine": {"type": "string"},
            "backend": {"type": ["string", "null"]},
            "workdir": {"type": ["string", "null"]},
            "execution_mode": {
                "type": "string",
                "enum": [item.value for item in ExecutionMode],
            },
            "run_id": {"type": "string"},
            "execution_allowed": {"type": "boolean"},
            "execute_requested": {"type": "boolean"},
            "execution_performed": {"type": "boolean"},
            "files_written": {"type": "boolean"},
            "source_mode": {"type": "string"},
            "input_hash": {"type": "string"},
            "quality_status": {"type": "string"},
            "input_identity": {"type": "object"},
            "scientific_warnings": {"type": "array", "items": {"type": "string"}},
            "evidence_level": {"type": "string"},
            "observed_at": {"type": "string", "format": "date-time"},
            "blockers": {"type": "array", "items": {"type": "string"}},
            "next_step": {"type": "string"},
            "details": {"type": "object"},
            "side_effects_executed": {"type": "boolean"},
            "mutating_side_effects_executed": {"type": "boolean"},
            "can_promote_to_success": {"type": "boolean", "const": False},
        },
        required=[
            "contract_version",
            "status",
            "action",
            "execution_mode",
            "run_id",
            "execution_allowed",
            "execute_requested",
            "can_promote_to_success",
        ],
    )
    if compact_submit:
        # A lost reply leaves the outcome unknown. Only that non-retryable
        # receipt may carry null effects, never an ordinary success or preview.
        effects = ("execution_performed", "side_effects_executed", "mutating_side_effects_executed")
        schema["properties"].update({key: {"type": ["boolean", "null"]} for key in effects})
        schema["if"] = {
            "properties": {
                "status": {"const": "uncertain"},
                "retry_permitted": {"const": False},
                "next_action": {"const": "reconcile"},
            },
            "required": ["status", "retry_permitted", "next_action"],
        }
        schema["else"] = {"properties": {key: {"type": "boolean"} for key in effects}}
        schema["properties"].update(
            job_id={"type": "string", "minLength": 1},
            can_submit={"type": "boolean"},
            submit_executed={"type": "boolean"},
            submission_reused={"type": "boolean"},
            retry_permitted={"type": "boolean"},
            scheduler_terminal_confirmed={"type": "boolean"},
            next_action={"type": "string"},
            selected_nodes={"type": "array", "items": {"type": "string"}},
            selected_nodes_role={
                "enum": ["recommendation_only", "reviewed_script_nodelist", "scheduler_selected"],
                "description": "VASP selection policy at preflight. Confirm actual allocation from the scheduler.",
            },
            selected_node_cpu_availability={
                "type": "object",
                "additionalProperties": {"enum": ["fits_idle_cpus", "queue_required", "unknown"]},
                "description": "Preflight CPU availability by node when reported. It can change before the job starts.",
            },
            background_monitor={"type": ["object", "null"]},
            result_summary={"type": "object"},
        )
        schema["anyOf"] = [
            {"required": schema["required"]},
            {"required": ["task_id", "job_id"]},
            {
                "required": ["task_id", "result_summary"],
                "properties": {"status": {"enum": ["ok", "completed"]}},
            },
        ]
        schema["required"] = ["status"]
    return schema


def object_schema(properties: JsonDict, required: list[str] | None = None) -> JsonDict:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


def remote_collection_source_attestation_schema() -> JsonDict:
    """Return the attestation schema with every nested object closed."""

    schema = RemoteCollectionSourceAttestationV1.model_json_schema()
    schema["description"] = (
        "Strict externally issued source proof. The current collection router has no trusted "
        "issuer verifier configured and will fail closed when this value is supplied."
    )
    schema["$defs"]["DomainRef"]["additionalProperties"] = False
    return schema


def passthrough_object_schema(properties: JsonDict, required: list[str] | None = None) -> JsonDict:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": True,
    }


def gaussian_submit_resources_schema() -> JsonDict:
    return {
        "type": "object",
        "properties": {
            "nodes": {"type": "integer", "minimum": 1},
            "ntasks": {"type": "integer", "minimum": 1},
            "cpus_per_task": {"type": "integer", "minimum": 1},
            "cpus": {"type": "integer", "minimum": 1},
            "nprocshared": {"type": "integer", "minimum": 1},
            "slurm_allocated_cpus": {"type": "integer", "minimum": 1},
            "gaussian_nprocshared": {"type": "integer", "minimum": 1},
            "mem": {"type": "string"},
            "memory": {"type": "string"},
            "mem_per_cpu": {"type": "string"},
            "walltime": {"type": "string"},
            "time": {"type": "string"},
            "partition": {"type": "string"},
            "nodelist": {"type": "string"},
            "node": {"type": "string"},
            "req_node_list": {"type": "string"},
            "exclusive": {"type": "boolean"},
            "account": {"type": "string"},
            "qos": {"type": "string"},
            "constraint": {"type": "string"},
            "reservation": {"type": "string"},
            "dependency": {"type": "string"},
            "gres": {"type": "string"},
            "licenses": {"type": "string"},
            "mail_user": {"type": "string"},
            "mail_type": {"type": "string"},
            "export": {"type": "string"},
            "nice": {"type": "integer"},
            "comment": {"type": "string"},
            "output": {"type": "string"},
            "error": {"type": "string"},
        },
        "additionalProperties": True,
    }
