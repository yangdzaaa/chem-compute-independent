"""Invoke existing Gaussian log parsers and project measured results without changing scientific qualification."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from contextlib import ExitStack, suppress
from functools import lru_cache
from pathlib import Path

from chem_compute_core.execution_mode import (
    ExecutionMode,
    active_execution_mode,
    configured_execution_mode,
    normalize_execution_mode,
)
from chem_mcp_shared import JsonDict
from mcp_operation_values import optional_string as optional_string
from mcp_project_context import (
    _project_facade_delegated_blocked as _project_facade_delegated_blocked,
)
from mcp_project_context import _project_facade_result_payload as _project_facade_result_payload

_CONTRACT = "chem.compute.gaussian.text-summary.v6"


@lru_cache(maxsize=1)
def _parser_version():
    from mcp_identity import runtime_server_version

    return [_CONTRACT, runtime_server_version(), sys.executable, sys.version]


def _digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def _complete_parse(data, identity):
    return (
        isinstance(data, dict)
        and data.get("normal_termination") is True
        and data.get("error_termination") is False
        and not data.get("results_after_termination")
        and data.get("source_unchanged") is True
        and data.get("truncated") is False
        and data.get("source_sha256") == identity["sha256"]
        and data.get("source_bytes") == data.get("consumed_bytes") == identity["bytes"]
        and not data.get("route_history_truncated")
        and not (data.get("log_scope") or {}).get("history_truncated")
    )


def _observed_log(delegated, result):
    return all(
        not item.get("simulation_only")
        and item.get("source_mode") in (None, "real.local", "real.remote")
        for item in (delegated, result)
    )


def _parse_text_snapshot(parse, path, identity, parameters, context):
    """Keep one verified native parse per project task. Re-evaluate checks on each read."""
    from chem_compute_ops._file_lock import project_file_lock

    root = os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    mode = normalize_execution_mode(
        context.get("execution_mode"), default=active_execution_mode() or configured_execution_mode()
    )
    if (
        not root or not Path(root).is_absolute()
        or not context.get("project_root") or not context.get("task_id")
        or parameters["use_cclib"] is not False
        or context.get("reuse_parsed", True) is not True or context.get("dry_run")
        or mode == ExecutionMode.CONTROLLED or active_execution_mode() == ExecutionMode.CONTROLLED
    ):
        return parse(), False
    directory = Path(root) / "gaussian-parses"
    slot = directory / (_digest([context["project_root"], context["task_id"]]) + ".json")
    with ExitStack() as stack:
        try:
            key = _digest([_parser_version(), slot.name, path.name, identity, parameters])
            if directory.is_symlink() or slot.is_symlink() or (slot.exists() and not slot.is_file()):
                raise ValueError("unsafe_parse_cache")
            directory.mkdir(mode=0o700, exist_ok=True)
            stack.enter_context(project_file_lock(slot))
        except (OSError, TypeError, ValueError):
            return parse(), False
        try:
            entry = json.loads(slot.read_text(encoding="utf-8"))
            data = entry["parsed"]
            if (entry["key"] == key and entry["digest"] == _digest([key, data])
                    and _complete_parse(data, identity)):
                if parameters.get("checks"):
                    from servers.gaussian_toolkit_runtime import toolkit

                    checks = {}
                    for name in parameters["checks"]:
                        gate = toolkit.gate_gaussian_result(
                            name, {**parameters, "path": str(path), "parsed": data}
                        )
                        checks[name] = {
                            k: gate[k] for k in ("status", "validation_scope", "warnings", "blockers")
                        }
                    data["checks"] = checks
                result = {"status": "ok", "parsed": data}
                return {"call_status": "ok", "result_status": "ok", "result": result}, True
        except (OSError, TypeError, KeyError, ValueError, RecursionError):
            pass
        fresh = parse()
        result = _project_facade_result_payload(fresh)
        parsed = result.get("parsed")
        if (not _project_facade_delegated_blocked(fresh) and result.get("status") == "ok"
                and _observed_log(fresh, result) and _complete_parse(parsed, identity)):
            data = {k: v for k, v in parsed.items() if k not in {"source", "checks"}}
            temporary = None
            try:
                payload = {"key": key, "parsed": data, "digest": _digest([key, data])}
                with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as handle:
                    temporary = Path(handle.name)
                    json.dump(payload, handle, allow_nan=False)
                temporary.replace(slot)
            except (OSError, TypeError, ValueError):
                if temporary:
                    with suppress(OSError):
                        temporary.unlink(missing_ok=True)
        return fresh, False


def _project_facade_gaussian_parse_snapshot(
    path: Path, *, parser_tool: str, max_bytes: object = None, collection: JsonDict | None = None,
    options: JsonDict | None = None, delegate, execute_requested: bool = False,
) -> JsonDict:
    from output_identity import verified_output_snapshot

    options = options or {}
    requested = {
        key: options[key] for key in ("use_cclib", "checks", "spin_tolerance", "irc_directions")
        if key in options
    }
    try:
        with verified_output_snapshot([path], collection=collection) as snapshot:
            parameters = {"use_cclib": True, **requested}
            if max_bytes is not None:
                parameters["max_bytes"] = max_bytes

            def parse():
                return delegate(
                    server="gaussian", tool=parser_tool,
                    arguments={"path": str(snapshot.directory / path.name), **parameters},
                )

            start = time.monotonic()
            if execute_requested and parser_tool == "gaussian_parse_log_summary":
                delegated, reused = _parse_text_snapshot(
                    parse, path, snapshot.identity[path.name], parameters, options
                )
            else:
                delegated, reused = parse(), False
            elapsed = time.monotonic() - start
        if not _project_facade_delegated_blocked(delegated):
            result = _project_facade_result_payload(delegated)
            parsed = result.get("parsed", {})
            if parsed and isinstance(parsed, dict):
                parsed["source"] = str(path)
            cclib = parsed.get("cclib", {}) if isinstance(parsed, dict) else {}
            geometry_xyz = cclib.get("geometry_xyz") if isinstance(cclib, dict) else None
            delegated["output_binding"] = {
                "output_identity": snapshot.identity,
                "output_origin": snapshot.origin,
                "parser_contract": _CONTRACT,
                "parse_reused": reused,
                "parse_seconds": elapsed,
                "parser_parameters": {"max_bytes": max_bytes, **requested},
                "structure_preview_unavailable": not bool(geometry_xyz),
                "visualization_structures": [
                    {
                        "role": "observed",
                        "format": "xyz",
                        "source_name": path.name,
                        "data": geometry_xyz,
                    }
                ]
                if geometry_xyz
                else [],
            }
            if _observed_log(delegated, result) and result.get("status") == "ok":
                delegated["output_binding"].update(
                    source_mode="real.remote" if snapshot.origin == "collected" else "real.local",
                    output_collected=True,
                    output_parsed=bool(parsed) and isinstance(parsed, dict),
                    integrity_passed=_complete_parse(parsed, snapshot.identity[path.name]),
                )
        return delegated
    except (ValueError, OSError) as exc:
        code = (
            str(exc)
            if isinstance(exc, ValueError) and str(exc).startswith("output_")
            else "output_snapshot_failed"
        )
        return {
            "status": "blocked",
            "blockers": [code],
            "result": {"status": "blocked", "blockers": [code]},
        }


def _project_facade_gaussian_analysis_result(
    delegated: JsonDict,
    *,
    parser_backend: str,
) -> tuple[JsonDict, list[str]]:
    result = _project_facade_result_payload(delegated)
    parsed = result.get("parsed") if isinstance(result.get("parsed"), dict) else {}
    warnings: list[str] = []
    if not parsed:
        warnings.append("gaussian_parser_warning")
    if not parsed.get("normal_termination"):
        warnings.append("gaussian_normal_termination_missing")
    if parsed.get("error_termination"):
        warnings.append("gaussian_error_termination")
    if parsed.get("results_after_termination"):
        warnings.append("ambiguous_restart_after_termination")
    if parsed.get("invalid_frequency_count"):
        warnings.append("frequency_values_invalid_or_nonfinite")
    failure_class = optional_string(parsed.get("failure_class"))
    if failure_class and failure_class != "none":
        warnings.append("gaussian_failure_marker")
    if int(parsed.get("imaginary_frequency_count") or 0) > 0:
        warnings.append("imaginary_frequencies")
    thermochemistry = parsed.get("thermochemistry")
    if parsed.get("rotational_temperature_overflow"):
        warnings.append("gaussian_rotational_temperature_overflow")
    if parsed.get("thermochemistry_requested") or "thermochemistry" in (parsed.get("checks") or {}):
        thermal_count = (
            sum(value is not None for value in thermochemistry.values())
            if isinstance(thermochemistry, dict)
            else 0
        )
        if thermal_count == 0:
            warnings.append("gaussian_thermochemistry_unavailable")
        elif thermal_count < 8:
            warnings.append("gaussian_thermochemistry_incomplete")
    route_metadata = parsed.get("route_metadata")
    if not isinstance(route_metadata, dict) or not optional_string(
        route_metadata.get("route_line")
    ):
        warnings.append("gaussian_route_metadata_missing")
    observations: list[str] = []
    if parsed.get("normal_termination"):
        observations.append("gaussian_normal_termination_observed")
    if parsed.get("last_scf_energy_hartree") is not None:
        observations.append("gaussian_scf_energy_observed")
    count = parsed.get("frequency_count", len(parsed.get("frequencies_cm1") or []))
    if count:
        observations.append(f"gaussian_frequency_count:{count}")
    if any(check["status"] != "PASS" for check in (parsed.get("checks") or {}).values()):
        warnings.append("gaussian_check_blocked")
    if isinstance(thermochemistry, dict) and any(
        value is not None for value in thermochemistry.values()
    ):
        observations.append("gaussian_thermochemistry_fields_observed")
    analysis_result = {
        **parsed,
        "parser_backend": parser_backend,
        "parser_status": str(result.get("status") or delegated.get("result_status") or "unknown"),
        "observations": observations,
        "scientific_warnings": sorted(set(warnings)),
    }
    return analysis_result, sorted(set(warnings))


def _project_facade_gaussian_analysis_feedback(
    analysis_result: JsonDict,
    *,
    scientific_warnings: list[str],
) -> JsonDict:
    normal = bool(analysis_result.get("normal_termination"))
    return {
        "status": "observed" if normal and not scientific_warnings else "review",
        "observations": list(analysis_result.get("observations") or []),
        "possible_explanation": (
            "Gaussian 日志显示了可解析的能量/频率或热化学观察; 这些观察仍取决于方法、参考态和收敛条件。"
            if normal
            else "Gaussian 日志未形成完整的正常终止证据, 当前只能作为不完整或失败运行的线索。"
        ),
        "experiment_correspondence": "可与实验能量、频率、热化学趋势或反应现象进行条件化对照。",
        "uncertainty": sorted(
            set(
                [
                    *scientific_warnings,
                    "method_basis_and_reference_state_not_independently_reviewed",
                    "parser_success_and_normal_termination_are_not_scientific_qualification",
                ]
            )
        ),
        "next_steps": [
            "核对方法、基组、荷电/自旋和 route",
            "检查 SCF/优化/频率收敛以及虚频是否符合任务目的",
            "需要文章或正式证据时再进入热化学参考态和结果资格流程",
        ],
        "parser_success_is_scientific_success": False,
        "normal_termination_is_scientific_success": False,
        "can_promote_to_success": False,
        "publication_ready": False,
    }


def gaussian_parse_tool_selection(value: object) -> tuple[str | None, str | None, str | None]:
    parser = str(value or "text_summary").strip().lower().replace("-", "_")
    mapping = {
        "summary": ("gaussian_parse_log_summary", "text_summary", "text log summary"),
        "text": ("gaussian_parse_log_summary", "text_summary", "text log summary"),
        "text_summary": ("gaussian_parse_log_summary", "text_summary", "text log summary"),
        "log": ("gaussian_parse_log_summary", "text_summary", "text log summary"),
        "log_summary": ("gaussian_parse_log_summary", "text_summary", "text log summary"),
        "gaussian_parse_log_summary": (
            "gaussian_parse_log_summary",
            "text_summary",
            "text log summary",
        ),
        "cclib": ("gaussian_parse_fchk_with_cclib", "cclib", "cclib fchk parser"),
        "fchk": ("gaussian_parse_fchk_with_cclib", "cclib", "cclib fchk parser"),
        "cclib_fchk": ("gaussian_parse_fchk_with_cclib", "cclib", "cclib fchk parser"),
        "fchk_cclib": ("gaussian_parse_fchk_with_cclib", "cclib", "cclib fchk parser"),
        "gaussian_parse_fchk_with_cclib": (
            "gaussian_parse_fchk_with_cclib",
            "cclib",
            "cclib fchk parser",
        ),
    }
    return mapping.get(parser, (None, None, None))
