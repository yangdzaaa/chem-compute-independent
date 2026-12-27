"""Existing WSL command discovery and execution adapters."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path, PurePosixPath, PureWindowsPath

from chem_mcp_shared import JsonDict, ToolSpec
from mcp_operation_values import classify_tool_side_effect as classify_tool_side_effect
from mcp_operation_values import local_command_path as local_command_path
from mcp_operation_values import optional_string as optional_string
from mcp_operation_values import quote_linux as quote_linux
from mcp_operation_values import quote_linux_args as quote_linux_args
from mcp_paths import PROJECT_ROOT as PROJECT_ROOT
from mcp_process import run_process
from mcp_runtime_inventory import local_tool_registry as local_tool_registry
from mcp_support_catalog import wsl_runtime_tools as catalog_wsl_runtime_tools


def wsl_runtime_tools() -> list[ToolSpec]:
    return catalog_wsl_runtime_tools({
        'wsl_list_commands': wsl_list_commands,
        'wsl_run_command': wsl_run_command,
        'wsl_run_python': wsl_run_python,
        'wsl_run_registered_tool': wsl_run_registered_tool,
        'wsl_run_shell': wsl_run_shell,
    })


def wsl_list_commands(arguments: JsonDict) -> JsonDict:
    filter_text = optional_string(arguments.get("filter"))
    commands = []
    for tool_id, entry in sorted(wsl_command_registry().items()):
        rendered = json.dumps(entry, ensure_ascii=False).lower()
        if (
            filter_text
            and filter_text.lower() not in rendered
            and filter_text.lower() not in tool_id
        ):
            continue
        commands.append({"tool_id": tool_id, **entry})
    return {
        "status": "ok",
        "launcher_available": Path(wsl_executable()).is_file(),
        "commands": commands,
        "boundary": "WSL audit entries and wrappers are developer runtime tools, not product capability promotion",
    }


def _missing_launcher() -> JsonDict:
    return {
        "status": "blocked", "blockers": ["wsl_launcher_unavailable"],
        "execution_performed": False, "can_promote_to_success": False,
    }


def _run_wsl(arguments: JsonDict, command: list[str], **details) -> JsonDict:
    """Check Linux outputs in the same WSL working directory, never under the host repo."""
    if not Path(command[0]).is_file():
        return _missing_launcher()
    workdir = optional_string(arguments.get("workdir"))
    timeout = int(arguments.get("timeout_seconds") or 120)
    deadline = time.monotonic() + timeout
    outputs = arguments.get("expected_outputs") or []
    host = [path for path in outputs if PureWindowsPath(path).is_absolute()]
    linux = [path for path in outputs if path not in host]
    result = run_process(
        command=command, workdir=str(PROJECT_ROOT), timeout_seconds=timeout,
        expected_outputs=host, env_id="wsl", **details,
    )
    result["wsl_workdir"] = workdir
    if not linux:
        if any(not row["exists"] for row in result["artifacts"]):
            result["completeness"] = "partial"
        return result
    # Separate read-only probe. Paths are positional arguments, never shell source.
    # Keep the execution receipt even when the probe cannot be completed.
    script = (
        'if [ -n "$1" ]; then cd -- "$1" || exit 1; fi\nshift\n'
        'for p do\n'
        '  if [ -f "$p" ]; then wc -c < "$p" || exit 1\n'
        '  elif [ -e "$p" ]; then echo exists\n'
        '  else echo missing; fi\ndone'
    )
    artifacts = [
        {"path": str(PurePosixPath(workdir or ".") / p), "exists": None, "size": None}
        for p in linux
    ]
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        probe = subprocess.run(
            [command[0], "--exec", "bash", "-c", script, "probe", workdir or "", *linux],
            cwd=str(PROJECT_ROOT), stdin=subprocess.DEVNULL, capture_output=True,
            timeout=remaining, check=True,
        )
        values = [line.strip() for line in probe.stdout.splitlines()]
        if len(values) != len(linux) or not all(
            v in {b"exists", b"missing"} or v.isdigit() for v in values
        ):
            raise ValueError("invalid output probe")
        for row, value in zip(artifacts, values, strict=True):
            row.update(exists=value != b"missing", size=int(value) if value.isdigit() else None)
    except (OSError, subprocess.SubprocessError, ValueError):
        result["artifact_probe_failed"] = True
    hosts = iter(result["artifacts"])
    resolved = iter(artifacts)
    result["artifacts"] = [next(hosts if p in host else resolved) for p in outputs]
    if any(row["exists"] is not True for row in result["artifacts"]):
        result["completeness"] = "partial"
    return result


def wsl_run_command(arguments: JsonDict) -> JsonDict:
    executable = str(arguments["executable"])
    args = [str(arg) for arg in arguments.get("args") or []]
    command = wsl_command_line(
        executable=executable,
        args=args,
        workdir=optional_string(arguments.get("workdir")),
    )
    return _run_wsl(
        arguments, command,
        tool_id=Path(executable).name,
        side_effect_level=classify_tool_side_effect(executable),
        qualification_boundary="WSL runtime result only; not final scientific success",
    )


def wsl_run_shell(arguments: JsonDict) -> JsonDict:
    shell_command = str(arguments["command"])
    workdir = optional_string(arguments.get("workdir"))
    if workdir:
        shell_command = f"cd -- {quote_linux(workdir)} || exit $?\n{shell_command}"
    return _run_wsl(
        arguments, [wsl_executable(), "--exec", "bash", "-lc", shell_command],
        tool_id="wsl-bash",
        side_effect_level="P2_local_wsl_shell",
        qualification_boundary="WSL shell result only; not final scientific success",
    )


def wsl_run_python(arguments: JsonDict) -> JsonDict:
    python_executable = str(arguments.get("python") or "python3")
    code = optional_string(arguments.get("code"))
    script = optional_string(arguments.get("script"))
    module = optional_string(arguments.get("module"))
    selected = [value for value in [code, script, module] if value]
    if len(selected) != 1:
        raise ValueError("provide exactly one of code, script, or module")
    tail_args = [str(arg) for arg in arguments.get("args") or []]
    if code:
        command_args = ["-c", code, *tail_args]
    elif module:
        command_args = ["-m", module, *tail_args]
    else:
        command_args = [str(script), *tail_args]
    return wsl_run_command(
        {
            "executable": python_executable,
            "args": command_args,
            "workdir": arguments.get("workdir"),
            "timeout_seconds": arguments.get("timeout_seconds") or 120,
            "expected_outputs": arguments.get("expected_outputs") or [],
        }
    )


def wsl_run_registered_tool(arguments: JsonDict) -> JsonDict:
    tool_id = str(arguments["tool_id"]).lower()
    args = [str(arg) for arg in arguments.get("args") or []]
    local_registry = local_tool_registry()
    if tool_id in local_registry and str(local_registry[tool_id].get("env_id")) == "wsl":
        result = run_process(
            command=[str(local_registry[tool_id]["command"]), *args],
            workdir=optional_string(arguments.get("workdir")),
            timeout_seconds=int(arguments.get("timeout_seconds") or 120),
            expected_outputs=[str(path) for path in arguments.get("expected_outputs") or []],
            tool_id=tool_id,
            env_id="wsl-wrapper",
            side_effect_level=classify_tool_side_effect(tool_id),
            qualification_boundary="WSL-backed wrapper result only; not final scientific success",
        )
        if any(not row["exists"] for row in result["artifacts"]):
            result["completeness"] = "partial"
        return result
    if not Path(wsl_executable()).is_file():
        return _missing_launcher()
    wsl_registry = wsl_command_registry()
    if tool_id in wsl_registry and wsl_registry[tool_id].get("command"):
        return wsl_run_command(
            {
                "executable": str(wsl_registry[tool_id]["command"]),
                "args": args,
                "workdir": arguments.get("workdir"),
                "timeout_seconds": arguments.get("timeout_seconds") or 120,
                "expected_outputs": arguments.get("expected_outputs") or [],
            }
        )
    raise ValueError(f"unknown audited WSL tool: {tool_id}")


def wsl_executable() -> str:
    return local_command_path("wsl")


def wsl_command_registry() -> dict[str, JsonDict]:
    if not Path(wsl_executable()).is_file():
        return {}
    return {
        name: {
            "name": name,
            "command": name,
            "source": "wsl-path",
            "env_id": "wsl",
            "found": None,
            "availability": "not_probed",
            "side_effect_level": classify_tool_side_effect(name),
        }
        for name in ("bash", "python3", "vaspkit", "phonopy", "gmx", "lmp", "bader", "critic2")
    }


def wsl_command_line(*, executable: str, args: list[str], workdir: str | None) -> list[str]:
    command = [wsl_executable(), "--exec"]
    if workdir:
        shell_command = (
            "cd -- " + quote_linux(workdir) + " && " + quote_linux_args([executable, *args])
        )
        return [*command, "bash", "-lc", shell_command]
    return [*command, executable, *args]
