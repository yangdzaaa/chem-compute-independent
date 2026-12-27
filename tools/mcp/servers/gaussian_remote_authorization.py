"""Interpret existing Gaussian remote-operation tickets without changing their scope."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from chem_compute_ops.project_authorization import (
    extract_scope_paths,
    path_in_scope,
    ticket_scope_text,
)
from chem_mcp_shared import JsonDict, normalize_remote_target, optional_string

from servers.gaussian_toolkit_runtime import toolkit


def remote_validate_compute_authorization(arguments: JsonDict) -> JsonDict:
    ticket_path = optional_string(arguments.get("authorization_ticket_path"))
    ticket = optional_string(arguments.get("authorization_ticket"))
    if ticket and not ticket_path:
        return toolkit.boundary_payload(
            {
                "authorized": False,
                "mode": "inline_rejected",
                "blockers": ["authorization_ticket_path_required"],
                "allowed_commands": [],
                "allowed_nodes": [],
                "allowed_actions": [],
            },
            status="BLOCK",
            scientific_gate_status="not_evaluated",
            side_effect_level="P0_readonly",
        )
    if not ticket_path and not ticket:
        return toolkit.boundary_payload(
            {
                "authorized": False,
                "blockers": ["authorization_ticket_required"],
                "allowed_commands": [],
                "allowed_nodes": [],
                "allowed_actions": [],
            },
            status="BLOCK",
            scientific_gate_status="not_evaluated",
            side_effect_level="P0_readonly",
        )
    path = Path(ticket_path).resolve() if ticket_path else None
    if path is not None and not path.exists():
        return toolkit.boundary_payload(
            {
                "authorized": False,
                "blockers": ["authorization_ticket_missing"],
                "ticket_path": str(path),
                "allowed_commands": [],
                "allowed_nodes": [],
                "allowed_actions": [],
            },
            status="BLOCK",
            scientific_gate_status="not_evaluated",
            side_effect_level="P0_readonly",
        )
    import yaml

    ticket_data: JsonDict = {}
    if path is not None:
        ticket_data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    allowed_commands = [str(item) for item in ticket_data.get("allowed_commands") or []]
    allowed_actions = [str(item) for item in ticket_data.get("allowed_actions") or []]
    intended_actions = [str(item) for item in arguments.get("intended_actions") or []]
    intended_nodes = [str(item) for item in arguments.get("intended_nodes") or []]
    allowed_nodes = [str(item) for item in (ticket_data.get("allowed_nodes") or intended_nodes)]
    requested_target = optional_string(arguments.get("target")) or str(
        ticket_data.get("target") or ""
    )
    target = normalize_remote_target(requested_target) if requested_target else ""
    ticket_target = (
        normalize_remote_target(str(ticket_data.get("target") or ""))
        if ticket_data.get("target")
        else ""
    )
    blockers: list[str] = []
    requested = arguments.get("remote_paths") or []
    if requested:
        scopes = ticket_data.get("remote_paths", extract_scope_paths(ticket_scope_text(ticket_data)))
        if not isinstance(scopes, list) or (
            (scopes or "remote_paths" in ticket_data)
            and any(not any(isinstance(scope, str) and path_in_scope(path, scope) for scope in scopes)
                    for path in requested)
        ):
            blockers.append("authorization_remote_path_out_of_scope")
    if target and ticket_target not in {target, "any", "*"}:
        blockers.append("target_not_allowed")
    missing_actions = [
        action
        for action in intended_actions
        if not compute_action_allowed(
            action, allowed_actions=allowed_actions, allowed_commands=allowed_commands
        )
    ]
    if missing_actions:
        blockers.append("command_not_allowed")
    missing_nodes = [node for node in intended_nodes if allowed_nodes and node not in allowed_nodes]
    if missing_nodes:
        blockers.append("node_not_allowed")
    expires_at = optional_string(ticket_data.get("expires_at"))
    if expires_at and parse_ticket_datetime(expires_at) <= datetime.now(UTC):
        blockers.append("authorization_expired")
    authorized = not blockers
    return toolkit.boundary_payload(
        {
            "authorized": authorized,
            "authorization_id": ticket_data.get("authorization_id"),
            "expires_at": expires_at,
            "ticket_path": str(path) if path is not None else None,
            "target": requested_target,
            "resolved_target": target,
            "ticket_target": ticket_data.get("target"),
            "resolved_ticket_target": ticket_target,
            "allowed_commands": allowed_commands,
            "allowed_nodes": allowed_nodes,
            "allowed_actions": allowed_actions,
            "intended_task_prefix": optional_string(arguments.get("intended_task_prefix")),
            "missing_actions": missing_actions,
            "missing_nodes": missing_nodes,
            "blockers": blockers,
        },
        status="ok" if authorized else "BLOCK",
        scientific_gate_status="not_evaluated",
        side_effect_level="P0_readonly",
    )


def compute_action_allowed(
    action: str, *, allowed_actions: list[str], allowed_commands: list[str]
) -> bool:
    if action in allowed_actions or action in allowed_commands:
        return True
    aliases = {
        "submit_gaussian": {
            "submit_gaussian",
            "submit_gaussian_slurm",
            "submit_canonical_gaussian_task",
            "submit_canonical_slurm",
            "sbatch",
        },
        "monitor_gaussian_job": {"monitor_gaussian_job", "squeue", "scontrol show job", "sacct"},
        "collect_gaussian_outputs": {"collect_gaussian_outputs", "scp", "rsync", "tar"},
    }
    accepted = aliases.get(action, set())
    granted = set(allowed_actions) | set(allowed_commands)
    return bool(accepted & granted)


def parse_ticket_datetime(value: str) -> datetime:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)
