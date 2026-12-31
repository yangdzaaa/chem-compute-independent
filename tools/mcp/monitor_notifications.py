"""Notification selection and wording for the existing database-backed monitor."""

# Chinese notifications intentionally use Chinese punctuation.
# ruff: noqa: RUF001

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

JsonDict = dict[str, Any]
POLICY_VERSION = 1
DELIVERY_MODES = ("auto", "direct", "queue")
SUBMITTED = frozenset({"queued", "steered", "started"})
HARD_EVENTS = frozenset({
    "terminal", "monitor_completed", "monitor_blocked", "worker_failed", "permission_denied",
})
SCIENCE_EVENTS = HARD_EVENTS | {
    "scientific_converged", "abnormal", "stalled", "remote_unreachable",
    "monitor_observation_failed", "scientific_identity_violation_persistent", "scf_consecutive_failures",
}
BALANCED_EVENTS = SCIENCE_EVENTS | {
    "walltime_budget_risk", "scheduler_mismatch", "scientific_monitor_unavailable",
}
WAKEUP_EVENT_TYPES = frozenset(BALANCED_EVENTS | {
    "neb_images_advanced", "neb_stall_suspected",
    "checkpoint_updated", "parse_empty", "progress_scope_ambiguous", "scheduler_state_changed",
    "scientific_identity_suspect", "scientific_progress_needs_diagnosis", "recovered",
})
# Selection, thresholds and cooldowns run before routing. New event types
# need an explicit opt-in before they can intervene in a running turn.
DIRECT_EVENTS = BALANCED_EVENTS | {
    "neb_stall_suspected", "scientific_identity_suspect",
    "scientific_progress_needs_diagnosis", "workflow_finished",
}
NOTIFICATION_PROFILES = {
    "quiet_end": HARD_EVENTS,
    "quiet_science": SCIENCE_EVENTS,
    "balanced": BALANCED_EVENTS,
    "milestones": BALANCED_EVENTS | {"scheduler_state_changed"},
    "queue_watch": HARD_EVENTS | {
        "remote_unreachable", "monitor_observation_failed", "scheduler_mismatch",
        "scheduler_state_changed",
    },
    "debug": WAKEUP_EVENT_TYPES,
    "custom": frozenset(),
}
PROFILE_NAMES = ("auto", *NOTIFICATION_PROFILES)
PROFILE_LABELS = {
    "quiet_end": "安静结束", "quiet_science": "安静科学", "balanced": "标准异常",
    "milestones": "阶段里程碑", "queue_watch": "排队与调度", "debug": "调试", "custom": "自定义",
}
NOTIFICATION_FIELDS = (
    "delivery_mode", "notification_profile", "notification_reason", "monitoring_intent", "display_name", "task_family",
    "abnormal_min_consecutive", "stalled_min_consecutive", "identity_violation_min_consecutive",
    "cooldown_seconds", "recovery_notifications", "terminal_once", "scientific_converged_once",
)


def validate_delivery_mode(value: object) -> str:
    if not isinstance(value, str) or value not in DELIVERY_MODES:
        raise ValueError("monitor_delivery_mode_invalid")
    return value


def notification_settings(arguments: JsonDict, *, monitor_kind: str = "vasp") -> JsonDict:
    """Resolve Agent-selected policy once; observations never silently change it."""
    delivery_mode = validate_delivery_mode(arguments.get("delivery_mode", "auto"))
    requested = arguments.get("notification_profile")
    if requested is None:
        requested = "custom" if "wake_on" in arguments else "auto"
    if requested not in PROFILE_NAMES:
        raise ValueError("monitor_notification_profile_invalid")
    intent = arguments.get("monitoring_intent", "routine")
    if type(intent) is not str or intent not in {"routine", "short", "at_risk", "diagnostic", "milestones", "queue"}:
        raise ValueError("monitor_monitoring_intent_invalid")
    effective = requested
    reason = arguments.get("notification_reason")
    if requested == "auto":
        effective = {
            "short": "quiet_end", "at_risk": "balanced", "diagnostic": "debug",
            "milestones": "milestones", "queue": "queue_watch",
        }.get(intent, "quiet_end" if monitor_kind == "slurm" else "quiet_science")
    if not reason:
        reason = f"按任务类型和监控目的选择{PROFILE_LABELS[effective]}模式"
    result: JsonDict = {
        "notification_policy_version": POLICY_VERSION,
        "delivery_mode": delivery_mode,
        "notification_profile": requested,
        "effective_notification_profile": effective,
        "notification_reason": reason,
        "monitoring_intent": intent,
    }
    for name in ("display_name", "task_family", "notification_reason"):
        value = arguments.get(name, result.get(name, ""))
        if not isinstance(value, str) or len(value) > 512 or "\n" in value or "\r" in value:
            raise ValueError(f"monitor_{name}_invalid")
        result[name] = value
    wake_on = arguments.get("wake_on")
    if wake_on is None:
        if effective == "custom":
            raise ValueError("monitor_custom_wake_on_required")
        wake_on = sorted(NOTIFICATION_PROFILES[effective])
    if (
        type(wake_on) is not list or any(type(v) is not str or v not in WAKEUP_EVENT_TYPES for v in wake_on)
        or len(wake_on) != len(set(wake_on))
    ):
        raise ValueError("monitor_wake_on_invalid")
    result["wake_on"] = wake_on
    debug = effective == "debug"
    for name, default, upper in (
        ("abnormal_min_consecutive", 1 if debug else 3, 128),
        ("stalled_min_consecutive", 1 if debug else 6, 128),
        ("identity_violation_min_consecutive", 1 if debug else 2, 128),
        ("cooldown_seconds", 0 if debug else 1800, 86400),
    ):
        value = arguments.get(name, default)
        minimum = 0 if name == "cooldown_seconds" else 1
        if type(value) is not int or not minimum <= value <= upper:
            raise ValueError(f"monitor_{name}_out_of_range")
        result[name] = value
    for name, default in (("recovery_notifications", False), ("terminal_once", True), ("scientific_converged_once", True)):
        value = arguments.get(name, default)
        if type(value) is not bool:
            raise ValueError(f"monitor_{name}_invalid")
        result[name] = value
    if result["recovery_notifications"] and "recovered" not in result["wake_on"]:
        result["wake_on"] = [*result["wake_on"], "recovered"]
    return result


def notification_schema() -> JsonDict:
    result: JsonDict = {
        "delivery_mode": {
            "type": "string", "enum": list(DELIVERY_MODES), "default": "auto",
            "description": "New monitors use auto: steer an active turn or start an idle turn for selected critical events, queue routine events. direct requests immediate delivery for all selected events. queue retains CLI delivery. Independent of notification_profile. Never retry an uncertain handoff. Acknowledge only after processing.",
        },
        "notification_profile": {
            "type": "string", "enum": list(PROFILE_NAMES), "default": "auto",
            "description": "Agent selects without asking the user. auto resolves from monitor_kind and monitoring_intent and records the choice. Explicit wake_on without a profile selects custom. update changes policy in place.",
        },
        "notification_reason": {"type": "string", "maxLength": 512, "description": "Agent's brief reason for the selected mode; retained in status."},
        "monitoring_intent": {"type": "string", "enum": ["routine", "short", "at_risk", "diagnostic", "milestones", "queue"], "default": "routine"},
        "display_name": {"type": "string", "maxLength": 512, "description": "Readable task name used first in Chinese wake messages."},
        "task_family": {"type": "string", "maxLength": 512},
        "cooldown_seconds": {"type": "integer", "minimum": 0, "maximum": 86400, "default": 1800},
        "recovery_notifications": {"type": "boolean", "default": False},
        "terminal_once": {"type": "boolean", "default": True},
        "scientific_converged_once": {"type": "boolean", "default": True},
    }
    for name, default in (("abnormal_min_consecutive", 3), ("stalled_min_consecutive", 6), ("identity_violation_min_consecutive", 2)):
        result[name] = {"type": "integer", "minimum": 1, "maximum": 128, "default": default}
    return result


def _scope(event: JsonDict) -> str:
    details = event.get("details") or {}
    source = next((str(details[key]) for key in ("job_id", "workdir", "source_ref") if details.get(key)), "monitor")
    # A requeue may finish within the previous allocation's notification
    # cooldown. Separate timing records from the once-only delivery flags.
    if event["event_type"] in {"scientific_converged", "terminal"}:
        marker = details.get("allocation_epoch") or ""
        return f"{event['event_type']}|{source}|attempt:{marker}|state:{details.get('scheduler_state') or ''}"
    marker = details.get("marker") or details.get("failure_class") or ""
    return f"{event['event_type']}|{source}|{marker}"


def _recovery_sources(snapshot: JsonDict) -> dict[str, list[str]]:
    """Bind newly observed output to a single running allocation, not just a directory."""
    from chem_compute_ops.remote_slurm_monitor import confirmed_slurm_state

    jobs = (snapshot.get("jobs") or {}).get("lookup_by_job") or {}
    owners: dict[str, list[str]] = {}
    for job, row in jobs.items():
        path = (row or {}).get("WorkDir")
        if not path:
            continue
        if path in owners or confirmed_slurm_state(row) != "RUNNING":
            owners[path] = []
        else:
            owners[path] = [job, row.get("allocation_epoch") or row.get("StartTime") or ""]
    observed = {}
    for item in snapshot.get("progress") or []:
        path = item.get("workdir")
        if (not owners.get(path) or item.get("path_status") != "observed"
                or (item.get("resolved_workdir") or path) != path):
            continue
        for field, filename in (("outcar_tail", "OUTCAR"), ("oszicar_tail", "OSZICAR"), ("vasp_err_tail", "vasp.err")):
            if item.get(field):
                observed[f"progress:{path}:{field}"] = owners[path]
                observed[f"progress:{path}:{filename}"] = owners[path]
                observed[path] = owners[path]
    for log in snapshot.get("logs") or []:
        path = (log.get("path_observation") or {}).get("requested_path") or ""
        parent = path.rpartition("/")[0]
        if log.get("tail") and log.get("source_ref") and owners.get(parent):
            observed[log["source_ref"]] = owners[parent]
    if len(jobs) == 1 and len(owners) == 1:
        # Legacy single-job alerts can omit the source. A clean sample must
        # still include new output; the scheduler state alone is insufficient.
        owner = next(iter(owners.values()))
        if owner and (observed or snapshot.get("fatal_markers")):
            observed["monitor"] = owner
    return observed


def apply_notification_policy(
    state: JsonDict, candidates: list[JsonDict], *, now: float, snapshot: JsonDict | None = None,
) -> None:
    """Classify this sample; delivery receipts, rather than selection, consume notifications."""
    settings = state["settings"]
    if not settings.get("notification_policy_version"):
        return  # Already-running legacy workers retain their original delivery contract.
    sample = int(state.get("sampled_count") or 0)
    tracking = state.setdefault("notification_state", {})
    conditions = tracking.setdefault("conditions", {})
    delivered = tracking.get("delivered", {})
    wake_on = set(settings["wake_on"])
    profile = settings["effective_notification_profile"]
    terminal_jobs = {str((e.get("details") or {}).get("job_id")) for e in candidates if e["event_type"] == "terminal"}
    active_scopes = {_scope(event) for event in candidates}
    recovery = settings["recovery_notifications"] and snapshot is not None
    observed = _recovery_sources(snapshot) if snapshot and recovery else {}
    if (recovery and snapshot and state.get("last_snapshot_status") == "completed"
            and (snapshot.get("transport_receipt") or {}).get("status") == "completed"):
        for scope, condition in list(conditions.items()):
            if (scope in active_scopes or condition.get("resolved") or not delivered.get(scope)
                    or (delivered[scope].get("episode") != condition["episode"]
                        and not condition.get("pending_recovery"))):
                continue
            kind = scope.partition("|")[0]
            if kind in {"abnormal", "stalled"}:
                owner = condition.get("owner")
                if not owner or observed.get(condition["source"]) != owner:
                    continue
                if not owner[1] and condition.get("sample") != sample - 1:
                    continue
                if kind == "stalled":
                    history = (state.get("trend_history") or {}).get(condition["source"])
                    if (not history or history[-1].get("observation_sha256") != state["last_snapshot_sha256"]
                            or history[-1].get("progress_marker") == condition.get("progress_marker")):
                        continue
            elif (kind not in {"remote_unreachable", "monitor_observation_failed"}
                  or condition.get("sample") != sample - 1):
                continue
            condition["resolved"] = True
            key = hashlib.sha256(f"{state['monitor_id']}|recovered|{scope}|{condition['episode']}".encode()).hexdigest()
            candidates.append({
                "event_id": key[:32], "monitor_id": state["monitor_id"], "event_type": "recovered",
                "severity": "info", "observed_at": state["last_sampled_at"], "dedupe_key": key,
                "snapshot_sha256": state["last_snapshot_sha256"],
                "details": {"source_ref": scope}, "handled": False,
            })
    seen = set()
    for event in candidates:
        event_type = event["event_type"]
        scope = _scope(event)
        previous = conditions.get(scope) or {}
        continuous = previous.get("sample") == sample - 1 or scope in seen
        episode = int(previous.get("episode") or 0) + int(not continuous)
        count = int(previous.get("count") or 0) + int(scope not in seen) if continuous else 1
        conditions[scope] = {"sample": sample, "count": count, "episode": episode}
        seen.add(scope)
        details = event.get("details") or {}
        if recovery and event_type in {"abnormal", "stalled"}:
            source = details.get("workdir") or details.get("source_ref") or "monitor"
            owner = observed.get(source)
            if owner:
                conditions[scope].update(owner=owner, source=source)
                # A gap breaks consecutive-sample counting, not an unresolved
                # alert for this allocation. Preserve the normal cooldown.
                if (owner[1] and previous.get("owner") == owner and not previous.get("resolved")
                        and (previous.get("pending_recovery")
                             or (delivered.get(scope) or {}).get("episode") == previous["episode"])):
                    conditions[scope]["pending_recovery"] = True
                if event_type == "stalled" and (history := (state.get("trend_history") or {}).get(source)):
                    conditions[scope]["progress_marker"] = history[-1]["progress_marker"]
        # Existing trend/identity classifiers already count their evidence. Do not debounce twice.
        if event_type == "stalled":
            count = max(count, int(details.get("unchanged_progress_count") or 0))
        elif event_type == "scientific_identity_violation_persistent":
            count = int(details.get("confirmation_observations") or 0)
        threshold = {
            "abnormal": settings["abnormal_min_consecutive"],
            "stalled": settings["stalled_min_consecutive"],
            "scientific_identity_violation_persistent": settings["identity_violation_min_consecutive"],
        }.get(event_type, 1)
        reason = "selected"
        if event_type not in wake_on:
            reason = "profile_suppressed"
        elif count < threshold:
            reason = "awaiting_consecutive_observations"
        elif event_type == "scheduler_state_changed" and profile == "milestones" and details.get("scheduler_state") != "RUNNING":
            reason = "ordinary_scheduler_change"
        last = delivered.get(scope) or {}
        if reason == "selected" and last:
            persistent = event_type in {"abnormal", "stalled", "scientific_identity_violation_persistent", "remote_unreachable", "monitor_observation_failed", "scheduler_mismatch"}
            if (persistent and episode == last.get("episode")) or now - float(last.get("at") or 0) < settings["cooldown_seconds"]:
                reason = "already_notified_or_cooldown"
            elif event_type == "scheduler_state_changed" and profile == "milestones":
                reason = "running_milestone_already_reported"
        job = str(details.get("job_id") or "")
        allocation = str(details.get("allocation_epoch") or "")
        convergence_key = f"scientific_converged|{job}|{allocation}"
        if event_type == "scientific_converged" and job in terminal_jobs:
            reason = "included_in_terminal"
        elif event_type == "terminal" and details.get("scheduler_state") == "COMPLETED" and details.get("scientific_converged") is True and delivered.get(convergence_key):
            reason = "successful_end_already_reported"
        elif event_type == "scientific_converged" and settings["scientific_converged_once"] and delivered.get(convergence_key):
            reason = "convergence_already_reported"
        elif event_type == "terminal" and settings["terminal_once"] and delivered.get(f"terminal|{job}|{allocation}|{details.get('scheduler_state')}"):
            reason = "terminal_already_reported"
        event["notification"] = {
            "eligible": reason == "selected", "reason": reason, "scope": scope,
            "episode": episode, "consecutive_observations": count, "required_observations": threshold,
            "evaluated_at_epoch": now,
        }
        # Separate recurrence episodes while preserving within-episode event deduplication.
        if event_type in {"abnormal", "stalled", "scientific_identity_violation_persistent", "remote_unreachable", "monitor_observation_failed", "scheduler_mismatch", "recovered"}:
            event["dedupe_key"] = hashlib.sha256(f"{event['dedupe_key']}|episode:{episode}".encode()).hexdigest()


def record_delivery(state: JsonDict, receipt: JsonDict) -> None:
    if receipt.get("status") not in SUBMITTED and receipt.get("status") != "uncertain":
        return
    delivered = state.setdefault("notification_state", {}).setdefault("delivered", {})
    for item in receipt.get("notification_items") or []:
        delivered[item["scope"]] = {"at": receipt["notified_at_epoch"], "episode": item["episode"]}
        details = item.get("details") or {}
        kind = item["event_type"]
        if kind in {"terminal", "scientific_converged"}:
            key = f"{kind}|{details.get('job_id', '')}|{details.get('allocation_epoch') or ''}"
            if kind == "terminal":
                key += f"|{details.get('scheduler_state')}"
            delivered[key] = True


EVENT_TEXT = {
    "neb_images_advanced": "同一作业分配内所有中间图像的迭代均有推进",
    "neb_stall_suspected": "部分或全部图像长时间没有新输出，请检查同步等待和迭代进度",
    "abnormal": "计算输出连续出现明确错误，需要诊断",
    "checkpoint_updated": "已生成新的续算检查点",
    "monitor_blocked": "监控被阻断，需要检查监控条件",
    "monitor_completed": "本轮监控期限已到，计算是否结束仍以最后一次采样为准",
    "monitor_observation_failed": "部分监控数据连续读取失败",
    "parse_empty": "本次状态输出暂时无法解析",
    "permission_denied": "监控读取被拒绝，需要检查访问权限",
    "progress_scope_ambiguous": "计算目录对应关系不明确，需要核对监控范围",
    "remote_unreachable": "连续多次无法连接集群，当前进度暂时未知",
    "scheduler_mismatch": "调度器信息存在冲突，需要核对作业状态",
    "scheduler_state_changed": "作业调度阶段发生变化",
    "scientific_identity_violation_persistent": "结构连续不满足已设置的身份检查，需要检查模型",
    "scf_consecutive_failures": "连续电子自洽失败，请检查收敛设置、磁矩和结构演化。仅预警，不自动停止",
    "scientific_identity_suspect": "结构身份出现一次可疑观察，尚需确认",
    "scientific_monitor_unavailable": "结构检查缺少有效证据",
    "scientific_progress_needs_diagnosis": "首个电子自洽阶段连续多次未观察到新输出，需要核对计算进度",
    "stalled": "计算进度连续多次未推进，需要检查是否停滞",
    "walltime_budget_risk": "剩余运行时间可能不足，需要评估后续安排",
    "scientific_converged": "已确认本阶段的科学收敛条件",
    "worker_failed": "后台监控程序出现故障，需要恢复监控",
    "recovered": "此前监控到的异常已恢复",
}
STATE_TEXT = {
    "RUNNING": "正在运行", "PENDING": "排队中", "COMPLETED": "计算已结束",
    "FAILED": "计算失败", "CANCELLED": "作业已取消", "TIMEOUT": "达到运行时限",
    "OUT_OF_MEMORY": "内存不足终止", "OOM": "内存不足终止", "NODE_FAIL": "节点故障终止",
}


def readable_wakeup(state: JsonDict, events: list[JsonDict]) -> str:
    if events and events[0]["event_type"] == "workflow_finished":
        details = events[0]["details"]
        reference = details["resume"]["arguments"]
        outcome = {
            "scientifically_qualified": "科学验收通过",
            "completed_without_scientific_qualification": "流程已结束，科学资格仍需确认",
            "finished_with_blocks": "部分任务需要处理",
            "blocked": "流程需要处理",
            "stopped": "已停止后续推进",
            "expired": "达到流程时限",
        }[details["outcome"]]
        return (
            f"工作流 {reference['workflow_id']} {outcome}。\n"
            f"使用 {details['resume']['tool']} 查询阶段回执和后续操作。\n"
            f"project_root={reference['project_root']}\nworkflow_id={reference['workflow_id']}\n"
            f"event_id={events[0]['event_id']}\n"
            "处理后在原会话用 chem_compute_project_workflow(action=acknowledge) 确认。"
            "沿用 project_root、workflow_id，将该 event_id 放入 event_ids 数组。"
        )
    settings = state.get("settings") or {}
    name = settings.get("display_name") or Path(state.get("project_root") or "计算项目").name
    job_ids = settings.get("job_ids") or []
    summary = state.get("last_summary") or {}
    states = summary.get("job_states") or {}
    terminal = [e for e in events if e["event_type"] == "terminal"]
    unallocated = {e["details"]["job_id"] for e in terminal
                   if (e.get("details") or {}).get("allocation_status") == "cancelled_before_start"}
    convergence = state.get("scientific_convergence") or {}
    readable_states = []
    for job_id in job_ids:
        if job_id in unallocated:
            readable_states.append(f"{job_id}：未启动")
            continue
        scheduler = STATE_TEXT.get(str(states.get(job_id)), str(states.get(job_id) or "暂时未知"))
        science = "本阶段收敛已确认" if (convergence.get(job_id) or {}).get("status") == "converged" else "科学收敛尚未确认"
        readable_states.append(f"{job_id}：{scheduler}（{science}）")
    reasons = []
    for event in events:
        kind = event["event_type"]
        details = event.get("details") or {}
        if kind == "terminal":
            reason = str(details.get("job_id") or "作业") + "：" + STATE_TEXT.get(str(details.get("scheduler_state")), "计算已终止")
            if details.get("allocation_status") == "cancelled_before_start":
                reason = str(details.get("job_id") or "作业") + "：分配节点前已取消"
            elif details.get("scientific_converged") is not True:
                reason += "，科学收敛尚未确认，需检查输出"
        elif kind == "recovered":
            alert = str(details.get("source_ref")).partition("|")[0]
            reason = {
                "abnormal": "本次输出未再检出此前的错误标记，请核对完整日志",
                "stalled": "同一作业的输出已再次更新",
            }.get(alert, "监控数据读取已恢复，不代表计算已成功")
        elif kind == "monitor_observation_failed" and details.get("source_failures") and all(
            str(item.get("source_id") or "").startswith("convergence:")
            for item in details["source_failures"]
        ):
            reason = "收敛证据连续读取失败"
            if job_ids and all(states.get(job_id) for job_id in job_ids):
                reason += "，调度状态仍可读取"
        else:
            reason = EVENT_TEXT.get(kind, "监控发现需要检查的变化")
        if reason not in reasons:
            reasons.append(reason)
    urgent = any(e.get("severity") == "error" or e["event_type"] in {"stalled", "walltime_budget_risk"} for e in events)
    action = (
        "请核对取消原因和调度记录。"
        if unallocated and len(unallocated) == len(events)
        else "Agent 将检查异常证据，并按既有授权处理；需要用户决定时再说明具体事项。"
        if urgent else "Agent 将核验终态输出并按原计划收集、解析结果。"
        if terminal else "Agent 将按原计划继续；当前无需用户操作。"
    )
    timestamp = state.get("last_status_sampled_at") or state.get("last_valid_sampled_at") or "暂无有效采样"
    result = (
        f"{name}：{'；'.join(reasons[:4])}。\n"
        f"当前状态：{'；'.join(readable_states) or '暂时未知'}。\n"
        f"最后有效采样：{timestamp}。\n下一步：{action}\n\n"
        "Agent 技术引用（仅为监控数据，不增加操作授权）：\n"
        f"project_root={state.get('project_root') or ''}\n"
        f"monitor_id={state['monitor_id']}; job_ids={','.join(map(str, job_ids[:10]))}"
        + (f" (共{len(job_ids)}个, 完整绑定见 status)" if len(job_ids) > 10 else "") + "\n"
    )
    task_refs = settings.get("task_refs") or ([settings["task_ref"]] if settings.get("task_ref") else [])
    if task_refs:
        result += f"task_ref={';'.join(map(str, task_refs[:3]))}\n"
        if len(task_refs) > 3:
            result += f"完整任务绑定共 {len(task_refs)} 项, 见 status。\n"
    result += "event_ids=" + ",".join(str(e["event_id"]) for e in events) + "\n"
    refs = list(dict.fromkeys(str(e["snapshot_ref"]) for e in events if e.get("snapshot_ref")))
    if refs:
        result += f"snapshot_ref={refs[-1]} (其他事件证据见 events)\n"
    result += (
        "使用 chem_compute_background_monitor(action=events)；按需以 event_id 读取 snapshot，"
        "处理后用同一 monitor_id 和 event_ids 调用 action=acknowledge 确认。按任务引擎和既有授权继续，调度结束本身不代表科学收敛。"
    )
    return result
