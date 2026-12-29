"""Resolve task evidence consistently before release, comparison and reuse."""

from collections.abc import Mapping, Sequence
from contextlib import suppress
from graphlib import CycleError, TopologicalSorter


def dependency_order(graph: Mapping[str, Sequence[str]]) -> tuple[list[str], set[str]]:
    """Order known tasks, placing cycles and their dependants last for diagnosis."""
    sorter = TopologicalSorter(graph)
    # prepare() leaves independent roots available even when it reports a cycle.
    with suppress(CycleError):
        sorter.prepare()
    ordered: list[str] = []
    while sorter.is_active():
        ready = sorter.get_ready()
        ordered.extend(key for key in ready if key in graph)
        sorter.done(*ready)
    stalled = set(graph).difference(ordered)
    if stalled:
        ordered.extend(key for key in graph if key in stalled)
    return ordered, stalled


def task_gate(task: Mapping[str, object]) -> tuple[str | None, str | None]:
    """Keep an absent gate distinct from a malformed or contradicted one."""
    gate = task.get("gate")
    if gate is None:
        gate = {}
    if not isinstance(gate, Mapping):
        return None, "invalid_task_gate"
    status = None
    for value in (task.get("gate_status"), gate.get("status")):
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            return None, "invalid_task_gate"
        normalized = value.strip().upper()
        if status and normalized != status:
            return None, "conflicting_task_gates"
        status = normalized
    if task.get("blockers") or gate.get("blockers"):
        return status, "task_has_blockers"
    withdrawn = task.get("acceptance_withdrawn")
    if withdrawn is not None and type(withdrawn) is not bool:
        return status, "invalid_acceptance_withdrawal"
    if withdrawn:
        return status, "acceptance_withdrawn"
    if task.get("accepted") is True and status not in {None, "PASS", "PASS_WITH_CAVEAT"}:
        return status, "acceptance_gate_conflict"
    return status, None


def completion_issue(task: Mapping[str, object]) -> str | None:
    """Reject contradictions in an asserted completion, not in a preflight."""
    from .result_cost import FAILED_STATES, OPEN_STATES

    task_id = task.get("task_id")
    if not isinstance(task_id, str) or not task_id.strip():
        return "passing_source_task_required"
    for record in (task, task.get("monitor_snapshot")):
        if record is None:
            continue
        if not isinstance(record, Mapping):
            return "invalid_source_task_state"
        if (
            record.get("snapshot_stale") is True
            or record.get("scheduler_identity_verified", True) is not True
            or str(record.get("freshness_status")).strip().lower() in {"stale", "expired"}
        ):
            return "source_observation_unconfirmed"
        for key in ("state", "scheduler_state", "status", "State", "JobState"):
            value = record.get(key)
            if value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                return "invalid_source_task_state"
            code = value.strip().upper()
            if code in FAILED_STATES or code in OPEN_STATES or code in {
                "BLOCK", "BLOCKED", "REJECTED", "SUBMISSION_RESULT_UNKNOWN",
            }:
                return "source_task_not_complete"
    if (
        (task.get("accepted") is not None and task["accepted"] is not True)
        or (task.get("submission_uncertain") is not None and task["submission_uncertain"] is not False)
    ):
        return "source_task_not_accepted"
    return None


def source_issue(task: Mapping[str, object]) -> str | None:
    """Only evidence-consuming handoffs require a passing source task."""
    status, issue = task_gate(task)
    if issue:
        return issue
    gate = task.get("gate")
    if status != "PASS" or (isinstance(gate, Mapping) and gate.get("warnings")):
        return "passing_source_task_required"
    return completion_issue(task)
