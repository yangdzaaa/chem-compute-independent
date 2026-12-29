"""Gaussian input preflight over existing execution ports."""
from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from chem_compute_ops.remote_observation import complete_remote_receipt, run_observation
from chem_mcp_shared import JsonDict
from mcp_execution_ports import run_remote_process
from mcp_gaussian_contracts import gaussian_submission_names_valid
from mcp_gaussian_resources import parse_memory_to_mb
from mcp_operation_values import file_sha256 as file_sha256
from mcp_operation_values import optional_string as optional_string
from mcp_operation_values import parse_marker as parse_marker
from mcp_operation_values import path_basename as path_basename
from mcp_operation_values import positive_int as positive_int
from mcp_operation_values import quote_linux as quote_linux


def build_gaussian_submit_preflight(
    arguments: JsonDict,
    *,
    backend: str,
    target: str,
    workdir: str,
    logical_task_id: str,
    family: str,
    require_input_sha256: bool = False,
) -> JsonDict:
    canonical = gaussian_canonical_directory_check(
        workdir=workdir,
        logical_task_id=logical_task_id,
        naming_policy=optional_string(arguments.get("naming_policy")) or "auto",
        stage_id=optional_string(arguments.get("stage_id")),
        run_id=optional_string(arguments.get("run_id")),
    )
    input_file = optional_string(arguments.get("input_file"))
    if input_file and not gaussian_submission_names_valid(input_file):
        return {"status": "BLOCK", "blockers": ["gaussian_input_outside_workdir"], "input_file": input_file}
    if backend == "local":
        local_workdir = Path(workdir).resolve()
        candidates = [] if input_file else _local_inputs(local_workdir)
        if len(candidates) == 1:
            input_file = candidates[0]
        blockers = []
        input_sha256 = None
        input_hash_source = None
        if not local_workdir.is_dir():
            blockers.append("workdir_missing")
        if not input_file:
            blockers.append("gaussian_input_ambiguous" if candidates else "gaussian_input_missing")
        elif not gaussian_submission_names_valid(input_file) or (local_workdir / input_file).is_symlink():
            blockers.append("gaussian_input_outside_workdir")
        elif (
            not (local_workdir / input_file).is_file()
            or (local_workdir / input_file).stat().st_size <= 0
        ):
            blockers.append("gaussian_input_empty_or_missing")
        elif require_input_sha256:
            input_path = (local_workdir / input_file).resolve()
            if not input_path.is_relative_to(local_workdir):
                blockers.append("gaussian_input_outside_workdir")
            else:
                input_sha256 = file_sha256(input_path)
                input_hash_source = "local_verified"
        if canonical["status"] != "PASS":
            blockers.append("canonical_directory_invalid")
        return {
            "status": "PASS" if not blockers else "BLOCK",
            "backend": backend,
            "workdir": str(local_workdir),
            "resolved_workdir": str(local_workdir),
            "input_file": input_file,
            "task_family": family,
            "canonical_directory": canonical,
            "blockers": blockers,
            "input_sha256": input_sha256,
            "input_hash_source": input_hash_source,
            "checks": ["workdir_exists", "input_file_exists", "canonical_directory"],
        }
    probe_script = "\n".join([
        "set -euo pipefail",
        f"workdir={quote_linux(workdir)}",
        'workdir="${workdir/#\\$HOME/$HOME}"',
        'workdir="${workdir/#\\~/$HOME}"',
        'workdir="${workdir//\\$USER/$USER}"',
        'cd -P -- "$workdir"',
        'test "$PWD" = "${workdir%/}"',
        'printf "__WORKDIR__|%s\\n" "$PWD"',
        *([f"candidate={quote_linux(input_file)}"] if input_file else [
            "shopt -s nullglob nocaseglob",
            "candidates=()",
            'for name in *.gjf *.com; do if test -f "$name"; then candidates+=("$name"); fi; done',
            'if (( ${#candidates[@]} > 1 )); then echo "__AMBIGUOUS_INPUT__"; exit 1; fi',
            'candidate=${candidates[0]:-}',
        ]),
        'test -f "$candidate"; test -s "$candidate"; test ! -L "$candidate"',
        r"""[[ "$candidate" != *$'\n'* && "$candidate" != *$'\r'* ]]""",
        'printf "__INPUT_NAME__|%s\\n" "$candidate"',
        *([
            'digest=$(sha256sum -- "$candidate")',
            'printf "__INPUT_SHA256__|%s\\n" "${digest%% *}"',
        ] if require_input_sha256 else []),
    ])
    if arguments.get("fixture_preflight_stdout") is not None:
        fixture_stdout = str(arguments.get("fixture_preflight_stdout") or "")
        if require_input_sha256 and arguments.get("fixture_recovery_input_sha256"):
            fixture_stdout += (
                "\n__INPUT_SHA256__|"
                + str(arguments.get("fixture_recovery_input_sha256"))
                + "\n"
            )
        result = {
            "status": "completed",
            "stdout": fixture_stdout,
            "stderr": "",
            "tool_id": "remote-gaussian-canonical-preflight-fixture",
            "side_effect_level": "P3_remote_read",
        }
    else:
        result = run_observation(
            run_remote_process,
            target=target,
            remote_command="bash -lc " + quote_linux(probe_script),
            timeout_seconds=int(arguments.get("timeout_seconds") or 120),
            expected_outputs=[],
            tool_id="remote-gaussian-canonical-preflight",
            side_effect_level="P3_remote_read",
        )
    stdout = str(result.get("stdout") or "")
    fixture = arguments.get("fixture_preflight_stdout") is not None
    lines = stdout.splitlines()
    roots = [s.removeprefix("__WORKDIR__|") for s in lines if s.startswith("__WORKDIR__|")]
    resolved = roots[0] if len(roots) == 1 else workdir
    inputs = _input_names(stdout)
    if fixture and not inputs and input_file:
        inputs = [input_file]
    discovered = inputs[0] if len(inputs) == 1 else None
    input_sha256 = parse_marker(stdout, "__INPUT_SHA256__") if require_input_sha256 else None
    blockers = []
    if not complete_remote_receipt(result, require_exit_code=not fixture) or len(roots) != 1:
        blockers.append("remote_input_probe_failed")
    if workdir.startswith("/") and "$USER" not in workdir and resolved.rstrip("/") != workdir.rstrip("/"):
        blockers.append("gaussian_workdir_identity_mismatch")
    if "__AMBIGUOUS_INPUT__" in lines or len(inputs) > 1:
        blockers.append("gaussian_input_ambiguous")
    elif not discovered:
        blockers.append("gaussian_input_missing")
    elif not gaussian_submission_names_valid(discovered) or (input_file and discovered != input_file):
        blockers.append("gaussian_input_identity_mismatch")
    if canonical["status"] != "PASS":
        blockers.append("canonical_directory_invalid")
    if require_input_sha256 and (
        not input_sha256 or re.fullmatch(r"[0-9a-fA-F]{64}", input_sha256) is None
        or sum(s.startswith("__INPUT_SHA256__|") for s in lines) != 1
    ):
        blockers.append("gaussian_input_sha256_missing_or_invalid")
    return {
        "status": "PASS" if not blockers else "BLOCK",
        "backend": backend,
        "target": target,
        "workdir": workdir,
        "resolved_workdir": resolved,
        "input_file": discovered,
        "task_family": family,
        "canonical_directory": canonical,
        "execution": result,
        "blockers": blockers,
        "input_sha256": input_sha256.lower() if input_sha256 else None,
        "input_hash_source": (
            "fixture_observed"
            if arguments.get("fixture_preflight_stdout") is not None
            else "remote_verified"
        )
        if require_input_sha256 and input_sha256
        else None,
        "checks": ["remote_workdir_exists", "input_file_exists", "canonical_directory"],
    }


def gaussian_canonical_directory_check(
    *,
    workdir: str,
    logical_task_id: str,
    naming_policy: str,
    stage_id: str | None = None,
    run_id: str | None = None,
) -> JsonDict:
    actual = path_basename(workdir)
    policy = naming_policy.lower().strip()
    parts = PurePosixPath(workdir).parts
    if len(parts) >= 2 and parts[-2] == "calculations":
        from project_layout import readable_base

        try:
            readable_base(actual)
            valid = re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*_\d{2,}", actual) is not None
        except ValueError:
            valid = False
        return {"status": "PASS" if valid else "BLOCK", "naming_policy": "project_shallow",
                "actual_name": actual, "expected_name": actual, "is_canonical": valid,
                "findings": [] if valid else ["gaussian_noncanonical_workdir_name"]}
    expected = gaussian_canonical_name(logical_task_id, policy)
    if policy in {"preserve", "none"}:
        expected = actual
    if policy == "auto":
        expected = gaussian_canonical_name(logical_task_id, infer_gaussian_naming_policy(actual))
    is_canonical = actual == expected
    return {
        "status": "PASS" if is_canonical else "BLOCK",
        "naming_policy": policy,
        "actual_name": actual,
        "expected_name": expected,
        "is_canonical": is_canonical,
        "findings": [] if is_canonical else ["gaussian_noncanonical_workdir_name"],
    }


def infer_gaussian_naming_policy(name: str) -> str:
    if "_" in name and "-" not in name:
        return "snake_case"
    if "-" in name and "_" not in name:
        return "kebab_case"
    return "preserve"


def gaussian_canonical_name(value: str, policy: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_-")
    if policy == "kebab_case":
        return re.sub(r"[_-]+", "-", text).lower()
    if policy == "snake_case":
        return re.sub(r"[_-]+", "_", text).lower()
    return text or value


def _local_inputs(workdir: Path) -> list[str]:
    return [
        path.name for path in workdir.iterdir()
        if path.suffix.lower() in {".gjf", ".com"} and not path.name.startswith(".") and path.is_file()
    ] if workdir.is_dir() else []


def discover_local_gaussian_input(workdir: Path) -> str | None:
    candidates = _local_inputs(workdir)
    return candidates[0] if len(candidates) == 1 and not (workdir / candidates[0]).is_symlink() else None


def _input_names(stdout: str) -> list[str]:
    lines = stdout.splitlines()
    return [s.removeprefix("__INPUT_NAME__|") for s in lines if s.startswith("__INPUT_NAME__|")] or [
        s for s in lines if not s.startswith("__") and s.lower().endswith((".gjf", ".com"))
    ]


def first_gaussian_input_from_stdout(stdout: str) -> str | None:
    candidates = _input_names(stdout)
    return candidates[0] if len(candidates) == 1 and gaussian_submission_names_valid(candidates[0]) else None


def gaussian_module_preflight_check(
    arguments: JsonDict,
    *,
    backend: str,
    target: str,
    module: str,
    executable: str,
) -> JsonDict:
    suggested_modules = gaussian_site_module_candidates(target=target, requested_module=module)
    suggested_executables = gaussian_site_executable_candidates(
        target=target, requested_executable=executable
    )
    if any(
        key in arguments
        for key in [
            "fixture_module_probe_stdout",
            "fixture_module_probe_stderr",
            "fixture_module_probe_exit_code",
        ]
    ):
        exit_code = int(arguments.get("fixture_module_probe_exit_code") or 0)
        result = {
            "status": "completed" if exit_code == 0 else "failed",
            "stdout": str(arguments.get("fixture_module_probe_stdout") or ""),
            "stderr": str(arguments.get("fixture_module_probe_stderr") or ""),
            "exit_code": exit_code,
            "tool_id": "remote-gaussian-module-preflight-fixture",
            "side_effect_level": "P3_remote_probe",
        }
    elif arguments.get("fixture_sbatch_stdout") is not None:
        return {
            "status": "SKIP",
            "reason": "fixture_submit_without_module_probe",
            "module": module,
            "executable": executable,
            "blockers": [],
        }
    elif backend == "local":
        return {
            "status": "SKIP",
            "reason": "local_backend_without_module_system",
            "module": module,
            "executable": executable,
            "blockers": [],
        }
    else:
        command = "\n".join(
            [
                "set -euo pipefail",
                f"module load {quote_linux(module)}",
                f"command -v {quote_linux(executable)}",
            ]
        )
        result = run_observation(
            run_remote_process,
            target=target,
            remote_command="bash -lc " + quote_linux(command),
            timeout_seconds=int(arguments.get("timeout_seconds") or 120),
            expected_outputs=[],
            tool_id="remote-gaussian-module-preflight",
            side_effect_level="P3_remote_probe",
        )
    blockers = []
    if not complete_remote_receipt(result):
        blockers.append("module_load_failed")
    elif executable and not str(result.get("stdout") or "").strip():
        blockers.append("gaussian_executable_not_found")
    return {
        "status": "PASS" if not blockers else "BLOCK",
        "module": module,
        "executable": executable,
        "suggested_modules": suggested_modules,
        "suggested_executables": suggested_executables,
        "blockers": blockers,
        "execution": result,
    }


def gaussian_site_module_candidates(*, target: str, requested_module: str) -> list[str]:
    candidates = ["Gaussian/16.A03"]
    if requested_module and requested_module not in candidates:
        return candidates
    return candidates


def gaussian_site_executable_candidates(*, target: str, requested_executable: str) -> list[str]:
    candidates = ["g16", "/opt/pub/softwares/Gaussian/16.A03/g16/g16"]
    if requested_executable and requested_executable not in candidates:
        return candidates
    return candidates


def gaussian_link0_resource_check(
    arguments: JsonDict,
    *,
    backend: str,
    target: str,
    workdir: str,
    input_file: str | None,
    runtime: JsonDict,
) -> JsonDict:
    if not input_file:
        return {"status": "BLOCK", "blockers": ["input_file_missing_for_link0_check"]}
    input_text_result = read_gaussian_input_head(
        arguments,
        backend=backend,
        target=target,
        workdir=workdir,
        input_file=input_file,
    )
    if input_text_result["status"] != "ok":
        return {
            "status": "BLOCK",
            "blockers": ["link0_input_unreadable"],
            "input_file": input_file,
            "evidence": input_text_result,
        }
    link0 = parse_gaussian_link0_directives(str(input_text_result.get("text") or ""))
    blockers = []
    warnings = []
    expected_nproc = positive_int(runtime.get("nprocshared"), default=0)
    requested_nproc = positive_int(link0.get("nprocshared"), default=0)
    if expected_nproc and requested_nproc != expected_nproc:
        blockers.append("link0_nprocshared_mismatch")
    cpus_per_task = positive_int(runtime.get("cpus_per_task"), default=0)
    if requested_nproc and cpus_per_task and requested_nproc > cpus_per_task:
        blockers.append("link0_nprocshared_exceeds_slurm_cpus")
    runtime_mem = optional_string(runtime.get("memory"))
    link0_mem = optional_string(link0.get("mem"))
    if runtime_mem:
        if not link0_mem:
            blockers.append("link0_mem_missing")
        else:
            runtime_mb = parse_memory_to_mb(runtime_mem)
            link0_mb = parse_memory_to_mb(link0_mem)
            if runtime_mb is None or link0_mb is None:
                warnings.append("memory_unit_unparsed")
            elif link0_mb > runtime_mb:
                blockers.append("link0_mem_exceeds_slurm_mem")
    return {
        "status": "PASS" if not blockers else "BLOCK",
        "input_file": input_file,
        "directives": link0,
        "expected": {
            "nprocshared": expected_nproc,
            "cpus_per_task": cpus_per_task,
            "memory": runtime_mem,
        },
        "warnings": warnings,
        "blockers": blockers,
        "evidence": input_text_result,
    }


def read_gaussian_input_head(
    arguments: JsonDict, *, backend: str, target: str, workdir: str, input_file: str
) -> JsonDict:
    if arguments.get("fixture_link0_text") is not None:
        return {
            "status": "ok",
            "backend": "fixture",
            "path": f"{workdir.rstrip('/')}/{input_file}",
            "text": str(arguments.get("fixture_link0_text") or ""),
        }
    line_count = positive_int(arguments.get("link0_head_lines"), default=80)
    if backend == "local":
        path = (Path(workdir) / input_file).resolve()
        if not path.is_file():
            return {"status": "failed", "failure_class": "input_file_missing", "path": str(path)}
        text = "\n".join(
            path.read_text(encoding="utf-8", errors="replace").splitlines()[:line_count]
        )
        return {"status": "ok", "backend": backend, "path": str(path), "text": text}
    script = "\n".join(
        [
            "set -euo pipefail",
            f"cd {quote_linux(workdir)}",
            f"test -s {quote_linux(input_file)}",
            f"sed -n '1,{line_count}p' {quote_linux(input_file)}",
        ]
    )
    result = run_observation(
        run_remote_process,
        target=target,
        remote_command="bash -lc " + quote_linux(script),
        timeout_seconds=int(arguments.get("timeout_seconds") or 120),
        expected_outputs=[],
        tool_id="remote-gaussian-link0-read",
        side_effect_level="P3_remote_read",
    )
    if not complete_remote_receipt(result):
        return {
            "status": "failed",
            "backend": backend,
            "failure_class": "remote_input_read_failed",
            "execution": result,
        }
    return {
        "status": "ok",
        "backend": backend,
        "path": f"{workdir.rstrip('/')}/{input_file}",
        "text": str(result.get("stdout") or ""),
        "execution": result,
    }


def parse_gaussian_link0_directives(text: str) -> JsonDict:
    directives: JsonDict = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("%"):
            continue
        match = re.match(r"%\s*([A-Za-z0-9_]+)\s*=\s*(.+?)\s*$", stripped)
        if not match:
            continue
        key = match.group(1).strip().lower()
        value = match.group(2).strip()
        if key in {"nprocshared", "nprocs", "nproc"}:
            directives["nprocshared"] = value
        elif key == "mem":
            directives["mem"] = value
        else:
            directives[key] = value
    return directives
