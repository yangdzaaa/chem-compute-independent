"""Guide Codex to Chem Compute tools and catch uncertain repeat submissions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath

_TOOLS = {
    "chem_compute_project_prepare": "prepare",
    "chem_compute_project_submit": "submit",
    "chem_compute_project_status": "status",
    "chem_compute_project_collect": "collect",
    "remote_slurm_queue": "queue",
    "remote_job_detail": "status",
    "remote_node_status": "cluster",
    "remote_cluster_profile": "cluster",
    "remote_tail_file": "read",
    "remote_vasp_monitor_snapshot": "observe",
    "remote_submit_canonical_vasp_task": "submit",
    "remote_submit_canonical_gaussian_task": "submit",
    "remote_collect_vasp_artifacts": "collect",
    "remote_collect_gaussian_outputs": "collect",
    "remote_scheduler": "scheduler",
    "remote_cancel_own_gaussian_job": "cancel",
}
_GAPS = {"unknown_tool", "tool_not_implemented", "operation_not_implemented", "tool_unavailable"}
_READ_FAILURES = {
    "timeout", "remote_timeout", "monitor_deadline_exceeded", "monitor_source_timeout",
    "job_detail_deadline_exceeded",
    "stdout_truncated", "remote_snapshot_stdout_truncated", "remote_file_snapshot_too_large",
    "mcp_connection_unavailable", "mcp_transport_closed",
}
_READS = {"queue", "status", "cluster", "read", "observe"}
_ROUTE_HINTS = {
    "queue": "remote_slurm_queue",
    "status": "remote_job_detail",
    "cluster": "remote_node_status",
    "read": "remote_tail_file",
    "observe": "chem_compute_project_status",
    "prepare": "chem_compute_project_prepare",
    "submit": "chem_compute_project_submit",
    "collect": "chem_compute_project_collect",
    "cancel": "chem_compute_project_cancel",
}
_MAX_AGE_SECONDS = 900
_SSH_CLIENTS = {"ssh", "scp", "sftp", "rsync"}
_SSH_ARGS = {"-o", "-F", "-i", "-J", "-l", "-p", "-P", "-S", "-b", "-B", "-c", "-D", "-L", "-R", "-W", "-w"}


def _words(command: str) -> list[str]:
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()<>\n")
    lexer.whitespace_split = True
    lexer.whitespace = " \t\r"
    return list(lexer)


def _segments(words: list[str]):
    segment: list[str] = []
    for word in words:
        if word and not word.strip(";&|()\n"):
            if segment:
                yield segment
                segment = []
        else:
            segment.append(word)
    if segment:
        yield segment


def _program(words: list[str]) -> tuple[str, list[str]]:
    while words and (words[0] in {"command", "exec", "env", "nohup"} or re.match(r"^\w+=", words[0])):
        words = words[1:]
    return (PurePosixPath(words[0]).name, words[1:]) if words else ("", [])


def _host(value: str) -> str:
    return value.rsplit("@", 1)[-1].lower()


def _absolute(value: object) -> str:
    if isinstance(value, str) and value.startswith("/") and ".." not in PurePosixPath(value).parts:
        return str(PurePosixPath(value))
    return ""


def _remote_actions(command: str):
    cwd = ""
    for segment in _segments(_words(command)):
        program, args = _program(segment)
        if program == "cd" and len(args) == 1 + (args[:1] == ["--"]):
            cwd = _absolute(args[-1])
            continue
        if any(c in command for c in ("`", "$", "<", ">")):
            yield "", ""
            return
        if program in {"squeue", "sacct", "sstat", "scancel"} or (program == "scontrol" and args[:2] == ["show", "job"]):
            job_ids = [match[1] for arg in args if (match := re.fullmatch(r"(?:--jobs?=|-j)?(\d+(?:_\d+)?)", arg))]
            if len(job_ids) > 1 or (program == "scancel" and not job_ids):
                yield "", ""
                continue
            job = next(iter(job_ids), "")
            action = "cancel" if program == "scancel" else "status" if job else "queue"
            yield action, job
        elif program == "sinfo" or (program == "scontrol" and args[:1] == ["show"]):
            yield "cluster", ""
        elif program in {"sbatch", "qsub", "jobsub"}:
            if any(arg in {"--version", "-V", "--help", "--usage", "--test-only"} for arg in args):
                continue
            directory = next((_absolute(arg.split("=", 1)[1]) for arg in args if arg.startswith("--chdir=")), cwd)
            yield "submit", directory
        elif program in {"cat", "tail", "head", "stat", "ls", "sha256sum", "readlink", "test"}:
            paths = [_absolute(arg) for arg in args if _absolute(arg)]
            for path in paths or [cwd]:
                yield "observe" if cwd and path == cwd else "read", path
        elif program in {"mkdir", "install"}:
            yield "prepare", next((_absolute(arg) for arg in args if _absolute(arg)), cwd)
        else:
            yield "", ""


def _direct_requests(command: str, targets: set[str]):
    for segment in _segments(_words(command)):
        program, args = _program(segment)
        if program in {"bash", "zsh", "sh"} and len(args) >= 2 and args[0] in {"-c", "-lc"}:
            yield from _direct_requests(args[1], targets)
            continue
        if program in {"timeout", "gtimeout"} and len(args) >= 2 and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?[smhd]?", args[0]):
            yield from _direct_requests(shlex.join(args[1:]), targets)
            continue
        if program not in _SSH_CLIENTS:
            continue
        if program in {"ssh", "sftp"}:
            while args and args[0].startswith("-"):
                count = 2 if args[0] in _SSH_ARGS else 1
                args = args[count:]
            if args and (not targets or _host(args[0].split(":", 1)[0]) in targets):
                target = _host(args[0].split(":", 1)[0])
                actions = list(_remote_actions(" ".join(args[1:]))) if program == "ssh" else []
                for action, scope in actions or [("", "")]:
                    yield target, action, scope
        else:
            for index, arg in enumerate(args):
                target, separator, path = arg.partition(":")
                if separator and not target.startswith(("-", "/")) and (not targets or _host(target) in targets):
                    yield _host(target), "prepare" if index == len(args) - 1 else "collect", _absolute(path)


def _result(value: object) -> dict:
    if not isinstance(value, dict):
        return {}
    for key in ("structuredContent", "structured_content"):
        if isinstance(value.get(key), dict):
            return value[key]
    content = value.get("content")
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
        try:
            decoded = json.loads(content[0].get("text", ""))
        except (ValueError, TypeError):
            return {}
        return decoded if isinstance(decoded, dict) else {}
    return value


def _object(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _mcp_attempt(event: dict):
    call = event.get("tool_input")
    if not isinstance(call, dict):
        return None
    tool = event["tool_name"].split("__", 2)[-1]
    if tool == "chem_compute_call_tool":
        tool = call.get("tool")
        server = call.get("server")
        if isinstance(server, str):
            server = server.removeprefix("chem-").replace("_", "-")
        expected = {"remote-cluster"}
        if tool == "remote_submit_canonical_vasp_task":
            expected = {"vasp"}
        if server not in expected:
            return None
    action = _TOOLS.get(tool) if isinstance(tool, str) else None
    args = call.get("arguments", call)
    if not action or not isinstance(args, dict) or any(
        item.get("execution_mode") == "controlled" for item in (call, args)
    ) or args.get("backend") == "local" or any(key.startswith("fixture_") for key in args):
        return None
    target = args.get("target")
    if not isinstance(target, str) or not target or target == "default":
        return None
    job_ids = args.get("job_ids")
    single_job = job_ids[0] if isinstance(job_ids, list) and len(job_ids) == 1 else None
    scope = str(args.get("job_id") or single_job or "") if action in {"cancel", "status"} else ""
    if action == "scheduler":
        command = args.get("scheduler_command")
        if command not in {"squeue", "sacct", "sstat", "scontrol", "sinfo", "scancel"}:
            return None
        argv = args.get("args") or []
        if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
            return None
        actions = list(_remote_actions(shlex.join([command, *argv])))
        if len(actions) != 1 or not actions[0][0]:
            return None
        action, scope = actions[0]
    if action in {"read", "observe", "prepare", "submit", "collect"}:
        workdirs = args.get("workdirs")
        single_workdir = workdirs[0] if isinstance(workdirs, list) and len(workdirs) == 1 else None
        scope = _absolute(args.get("remote_path") or args.get("path") or args.get("remote_workdir") or args.get("workdir") or single_workdir)
        if not scope:
            return None
    result = _result(event.get("tool_response"))
    payload = result.get("result") if isinstance(result.get("result"), dict) else result
    error = _object(result.get("error"))
    stage = _object(result.get("stage_response"))
    execution = _object(payload.get("execution"))
    codes = {code for code in (error.get("code"), payload.get("failure_class"), execution.get("failure_class")) if isinstance(code, str)}
    codes.update(item for item in (payload.get("blockers") or []) if isinstance(item, str))
    if action == "status" and scope:
        if scope in (payload.get("found_job_ids") or []):
            return (_host(target), action, scope), ""
        job_result = _object(_object(payload.get("failed_by_job")).get(scope))
        observation = _object(_object(payload.get("details")).get("scheduler_observation"))
        codes.update(
            item["failure_class"]
            for item in [*job_result.values(), *(observation.get("jobs") or [])]
            if isinstance(item, dict)
            and item.get("job_id", scope) == scope
            and isinstance(item.get("failure_class"), str)
        )
    denied = any(isinstance(code, str) and ("permission_denied" in code or "authorization" in code) for code in codes)
    status = str(payload.get("status") or result.get("result_status") or "").lower()
    failed = status in {"block", "blocked", "failed", "error", "partial", "partial_ok", "remote_unreachable", "unknown"}
    if action == "submit" and scope and (
        status == "uncertain" or payload.get("submission_uncertain") is True
    ):
        return (_host(target), action, scope), "reconcile"
    allowed = failed and not denied and bool(codes & _GAPS)
    if action in _READS:
        allowed |= not denied and (
            (failed and bool(codes & _READ_FAILURES))
            or (action == "queue" and payload.get("completeness") == "partial")
        )
    else:
        allowed &= (
            result.get("handler_executed") is False or stage.get("execution_performed") is False
        ) and not any(payload.get(field) or stage.get(field) for field in (
            "submission_attempted", "submission_performed", "scheduler_accepted", "execution_performed",
        )) and (action == "cancel" or args.get("execute") is True or args.get("dry_run") is False)
    return (_host(target), action, scope), "fallback" if allowed else ""


def _state_path(state: Path, event: dict, request: tuple) -> Path:
    values = [event.get("session_id"), event.get("turn_id"), *request]
    digest = hashlib.sha256(json.dumps(values).encode()).hexdigest()
    return state / digest


def _matching_evidence(state: Path, event: dict, target: str, action: str, scope: str) -> bool:
    candidates = [(target, action, scope)]
    if scope.startswith("/") and action in {"prepare", "collect"}:
        candidates.extend((target, action, str(parent)) for parent in PurePosixPath(scope).parents if str(parent) != "/")
    for request in candidates:
        try:
            path = _state_path(state, event, request)
            if time.time() - path.stat().st_mtime <= _MAX_AGE_SECONDS:
                return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            continue
    return ""


def _process(event: dict, targets: set[str], state: Path) -> dict | None:
    current_turn = bool(event.get("session_id") and event.get("turn_id"))
    post_tool = event.get("hook_event_name") == "PostToolUse"
    if post_tool and event.get("tool_name") != "Bash":
        if current_turn and event.get("tool_name", "").startswith(("mcp__chem-compute__", "mcp__chem_compute__")):
            attempt = _mcp_attempt(event)
            if attempt:
                request, decision = attempt
                path = _state_path(state, event, request)
                if decision:
                    path.write_text(decision, encoding="utf-8")
                else:
                    path.unlink(missing_ok=True)
        return None
    command = _object(event.get("tool_input")).get("command")
    if event.get("tool_name") != "Bash" or not isinstance(command, str):
        return None
    try:
        requests = list(_direct_requests(command, targets))
    except ValueError:
        return None
    advice = None
    for target, action, scope in requests:
        if post_tool:
            if action in {"submit", "cancel"} and current_turn:
                _state_path(state, event, (target, action, scope)).unlink(missing_ok=True)
            continue
        if action not in _ROUTE_HINTS:
            continue
        decision = _matching_evidence(state, event, target, action, scope) if current_turn else ""
        if decision == "reconcile":
            return {
                "permissionDecision": "deny",
                "permissionDecisionReason": (
                    "同一目录的 MCP 提交状态未确认。"
                    "先用 chem_compute_project_reconcile 核对原作业。"
                ),
            }
        if not decision:
            advice = (
                f"科研计算操作可优先调用 Chem Compute 的 {_ROUTE_HINTS[action]} 并使用原目标、目录或作业号。"
                "经授权的软件安装、模块配置和运维验收可沿用直连。"
            )
    return {"additionalContext": advice} if advice else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", action="append", default=[])
    options = parser.parse_args()
    event = json.load(sys.stdin)
    identity = getattr(os, "getuid", lambda: 0)()
    state = Path(tempfile.gettempdir()) / f"chem-compute-codex-route-{identity}"
    state.mkdir(mode=0o700, exist_ok=True)
    if state.is_symlink() or (hasattr(os, "getuid") and state.stat().st_uid != identity):
        raise RuntimeError("Chem Compute hook state is not owned by the current user")
    if event.get("hook_event_name") == "PostToolUse":
        cutoff = time.time() - _MAX_AGE_SECONDS
        for path in state.iterdir():
            try:
                if path.lstat().st_mtime < cutoff:
                    path.unlink(missing_ok=True)
            except FileNotFoundError:
                pass
    feedback = _process(event, {_host(target) for target in options.target}, state)
    if feedback:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", **feedback}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
