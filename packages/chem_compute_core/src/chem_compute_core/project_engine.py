"""Common ordinary project action dispatch with injected execution ports."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, cast


@lru_cache(maxsize=1)
def analysis_runtime_versions() -> dict[str, str]:
    """Versions of scientific readers loaded by this interpreter generation."""
    result = {}
    for name in ("numpy", "ase", "cclib", "pymatgen"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "unavailable"
    return result


def project_source(arguments: dict[str, Any], value: str) -> Path:
    root = Path(arguments["project_root"]).resolve()
    path = Path(value).expanduser()
    if ".." in path.parts:
        raise ValueError("source_parent_traversal_forbidden")
    candidate = path if path.is_absolute() else root / path
    if not candidate.resolve().is_relative_to(root):
        raise ValueError("source_path_outside_project")
    return candidate


def clock_duration_seconds(value: object) -> int | None:
    """Parse the shared [days-]hours:minutes:seconds syntax, retaining zero."""
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"(?:([0-9]+)-)?([0-9]+):([0-5][0-9]):([0-5][0-9])", value)
    if not match:
        return None
    days, hours, minutes, seconds = (int(part or 0) for part in match.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def resource_blockers(arguments: dict[str, Any]) -> list[str]:
    resources = arguments.get("resources") or {}
    if not isinstance(resources, dict):
        return ["resources_object_required"]
    blockers = []
    if "exclusive" in resources and type(resources["exclusive"]) is not bool:
        blockers.append("exclusive_must_be_boolean")
    for name in ("nodes", "ntasks"):
        if type(resources.get(name)) is not int or resources[name] < 1:
            blockers.append("explicit_" + name + "_required")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", str(resources.get("partition") or "")):
        blockers.append("explicit_partition_required")
    if clock_duration_seconds(resources.get("walltime")) is None:
        blockers.append("explicit_walltime_required")
    if not re.fullmatch(r"0*[1-9][0-9]*[KMGT]B?", str(resources.get("mem") or ""), re.I):
        blockers.append("explicit_memory_required")
    for name in ("module", "executable", "mpi_type", "mpi_library"):
        if arguments.get(name) and not re.fullmatch(r"[A-Za-z0-9_./+-]+", str(arguments[name])):
            blockers.append("invalid_" + name)
    for name in ("job_name", "deffnm"):
        if arguments.get(name) and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", str(arguments[name])):
            blockers.append("invalid_" + name)
    for name in ("remote_root", "remote_workdir"):
        value = str(arguments.get(name) or "")
        if value and (not value.startswith("/") or ".." in Path(value).parts
                      or any(ord(char) < 32 or ord(char) == 127 for char in value)):
            blockers.append("invalid_" + name)
    return blockers


class NativeProjectEngine:
    """Share transport-independent project action sequencing across engines."""

    engine_id: str
    adapter_version: str

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime

    def call(self, action: str, arguments: dict[str, Any]) -> dict[str, Any]:
        args = {**arguments, "engine": self.engine_id}
        try:
            if action == "prepare":
                return cast(dict[str, Any], self.runtime.prepare(args, self.sources(args), self.check))
            if action == "submit":
                errors = resource_blockers(args)
                plan = args.get("_project_preparation_plan") or {}
                if plan.get("engine_adapter_version") != self.adapter_version:
                    errors.append("engine_adapter_changed_check_stale")
                if errors:
                    return {"status": "blocked", "blockers": errors, "can_submit": False}
                script = self.script(args)
                expected_script = plan.get("check", {}).get("slurm_script_sha256")
                if expected_script and hashlib.sha256(script.encode()).hexdigest() != expected_script:
                    return {"status": "blocked", "blockers": ["submission_script_changed_check_stale"], "can_submit": False}
                return cast(dict[str, Any], self.runtime.submit(args, script, self.output_names(args)))
            if action == "status":
                result = self.runtime.observe(args, self.log_names(args))
                if result.get("logs") and not result.get("progress_reused"):
                    complete = [{**row, "text": row.get("text", "").rsplit("\n", 1)[0] + "\n" if "\n" in row.get("text", "") else ""}
                                if row.get("last_line_complete") is False else row for row in result["logs"]]
                    result["progress"] = self.progress(complete, args)
                return cast(dict[str, Any], result)
            if action == "collect":
                requested = args.get("artifact_names") or self.output_names(args)
                if not isinstance(requested, list) or any(name not in self.output_names(args) for name in requested):
                    return {"status": "blocked", "blockers": ["artifact_not_in_engine_allowlist"]}
                parse = args.get("parse") is True
                if parse and (
                    self.engine_id not in {"orca", "gaussian", "vasp"}
                    or args.get("backend") == "local"
                    or any(args.get(key) is not None for key in (
                        "collector", "submission_output", "source_attestation", "collect_arguments",
                        "manifest_path", "local_dir",
                    ))
                ):
                    return {"status": "blocked", "blockers": ["collect_parse_requires_standard_collection"]}
                if parse and args.get("require_authenticated_source"):
                    return {"status": "blocked", "blockers": ["authenticated_source_required"]}
                if parse and (args.get("execute") is not True or args.get("dry_run") is True):
                    return {"status": "planned", "artifact_names": requested, "collect_executed": False}
                collected = cast(dict[str, Any], self.runtime.collect(args, requested))
                if not parse or collected.get("status") != "collected" or collected.get("blockers"):
                    return collected
                return self._parse_collection(args, collected)
            if action == "analyze":
                return self._analyze(args)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            return {"status": "blocked", "blockers": [str(exc)], "can_submit": False,
                    "engine": self.engine_id, "engine_adapter_version": self.adapter_version}
        return {"status": "blocked", "blockers": ["engine_project_action_not_supported"]}

    def _parse_collection(self, args: dict[str, Any], collected: dict[str, Any]) -> dict[str, Any]:
        primary = "OUTCAR" if self.engine_id == "vasp" else self.output_names(args)[0]
        if not collected.get("integrity_passed") or primary not in (collected.get("output_identity") or {}):
            return {**collected, "status": "blocked", "output_parsed": False,
                    "blockers": ["verified_parser_output_required:" + primary], "next_action": "collect"}
        try:
            parsed = self._analyze(args, collection=collected)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            parsed = {"status": "blocked", "output_parsed": False, "blockers": [str(exc)]}
        # Reused analysis must never replay transport fields from an earlier call.
        result = {**parsed, **collected, "status": parsed["status"], "blockers": parsed.get("blockers", [])}
        result.pop("next_action", None)
        if parsed.get("next_action"):
            result["next_action"] = parsed["next_action"]
        return result

    def _analyze(self, args: dict[str, Any], **verified: Any) -> dict[str, Any]:
        return cast(dict[str, Any], self.runtime.analyze(
            {**args, "analysis_method_version": getattr(self, "analysis_version", self.adapter_version),
             "analysis_runtime_versions": analysis_runtime_versions(),
             "_analysis_input_names": getattr(self, "analysis_input_files", ()),
             "_analysis_byte_budget": 64 * 1024 * 1024 if getattr(self, "analysis_reads_bytes", False) else 0},
            self.parse, **verified))

    def sources(self, arguments: dict[str, Any]) -> dict[str, Path]:
        raise NotImplementedError

    def check(self, contents: dict[str, bytes], arguments: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def script(self, arguments: dict[str, Any]) -> str:
        raise NotImplementedError

    def output_names(self, arguments: dict[str, Any]) -> list[str]:
        raise NotImplementedError

    def log_names(self, arguments: dict[str, Any]) -> list[str]:
        return self.output_names(arguments)[:4]

    def progress(self, logs: list[dict[str, Any]], arguments: dict[str, Any]) -> dict[str, Any]:
        return {"status": "not_provided", "percentage": None}

    def parse(self, workdir: Path, arguments: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def recover_geometry(self, arguments: dict[str, Any], source: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
        """Create one new native input from a verified parent artifact."""
        try:
            return cast(dict[str, Any], self.runtime.recover_geometry(arguments, source, record, self))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            return {"status": "blocked", "blockers": getattr(exc, "blockers", [str(exc)]), "can_submit": False}

    def recovery_artifact_name(self, arguments: dict[str, Any]) -> str:
        raise ValueError("native_final_geometry_recovery_not_supported_for_engine")

    def final_geometry_inputs(self, inputs: dict[str, bytes], output: Path, arguments: dict[str, Any]) -> dict[str, bytes]:
        raise ValueError("native_final_geometry_recovery_not_supported_for_engine")
