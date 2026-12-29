"""Score explicit event reviews without refreshing, acknowledging or waking a monitor."""
from __future__ import annotations

from pathlib import Path

from chem_mcp_shared import JsonDict
from project_monitor_store import _load_events

_SCOPE = {
    "abnormal": "engine", "scf_consecutive_failures": "engine", "stalled": "progress",
    "scientific_identity_violation_persistent": "structure", "neb_stall_suspected": "progress",
    "walltime_budget_risk": "scheduler", "scheduler_mismatch": "scheduler",
    "remote_unreachable": "monitor", "monitor_observation_failed": "monitor",
    "scientific_monitor_unavailable": "monitor", "worker_failed": "monitor",
}
_LIMIT = 1000
_REF = {"type": "string", "minLength": 1, "maxLength": 512}
REVIEW_SCHEMA = {
    "type": "array", "minItems": 1, "maxItems": _LIMIT,
    "description": "One recorded alert ID or an explicit reviewed no-alert window per sample. "
                   "Omit confirmed and review_ref together for unreviewed samples.",
    "items": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "event_type": {"type": "string", "enum": sorted(_SCOPE)},
            "event_id": _REF, "no_alert_ref": _REF, "confirmed": {"type": "boolean"}, "review_ref": _REF,
        },
        "required": ["event_type"], "oneOf": [{"required": ["event_id"]}, {"required": ["no_alert_ref"]}],
        "dependentRequired": {"confirmed": ["review_ref"], "review_ref": ["confirmed"]},
    },
}


def _ref(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip() or len(value) > 512:
        raise ValueError("monitor_review_reference_invalid")
    return value


def assess_events(directory: Path, state: JsonDict, arguments: JsonDict) -> JsonDict:
    if (state.get("monitor_id") != directory.name or not state.get("project_root")
            or Path(state["project_root"]).resolve() != Path(arguments["project_root"]).resolve()):
        raise ValueError("monitor_review_project_mismatch")
    samples = arguments.get("review_samples")
    if not isinstance(samples, list) or not 1 <= len(samples) <= _LIMIT:
        raise ValueError("monitor_review_samples_required")
    alert_ids: dict[str, str] = {}
    observations: dict[tuple[str, bool, str], bool | None] = {}
    for item in samples:
        if not isinstance(item, dict) or item.keys() - REVIEW_SCHEMA["items"]["properties"].keys():
            raise ValueError("monitor_review_sample_invalid")
        kind = _ref(item.get("event_type"))
        alert = "event_id" in item
        if kind not in _SCOPE or alert == ("no_alert_ref" in item):
            raise ValueError("monitor_review_observation_invalid")
        source = _ref(item.get("event_id" if alert else "no_alert_ref"))
        if alert and alert_ids.setdefault(source, kind) != kind:
            raise ValueError("monitor_review_event_type_conflict")
        label = item.get("confirmed")
        if ("confirmed" in item or "review_ref" in item) and (
            type(label) is not bool or _ref(item.get("review_ref")) == source
        ):
            raise ValueError("monitor_review_independent_label_required")
        key = (kind, alert, source)
        prior = observations.get(key)
        if prior is not None and label is not None and label != prior:
            raise ValueError("monitor_review_label_conflict")
        observations[key] = label if label is not None else prior

    if any(not alert and source in alert_ids for _, alert, source in observations):
        raise ValueError("monitor_review_conflicting_alert_reference")
    if alert_ids:
        events = _load_events(directory, event_ids=list(alert_ids))
        if (any(e.get("monitor_id") != directory.name for e in events)
                or {e.get("event_id"): e.get("event_type") for e in events} != alert_ids):
            raise ValueError("monitor_review_event_mismatch")
    counts: dict[str, JsonDict] = {}
    unreviewed = 0
    for (kind, alert, _), confirmed in observations.items():
        row = counts.setdefault(kind, dict(scope=_SCOPE[kind], tp=0, tn=0, fp=0, fn=0, unreviewed=0))
        if confirmed is None:
            row["unreviewed"] += 1
            unreviewed += 1
        elif alert:
            row["tp" if confirmed else "fp"] += 1
        else:
            row["fn" if confirmed else "tn"] += 1
    for row in counts.values():
        tp, tn, fp, fn = (row[key] for key in ("tp", "tn", "fp", "fn"))
        n = tp + tn + fp + fn
        row.update(reviewed=n, accuracy=(tp + tn) / n if n else None,
                   false_negative_rate=fn / (fn + tp) if fn + tp else None,
                   false_positive_rate=fp / (fp + tn) if fp + tn else None)
    return dict(status="ok", monitor_id=directory.name, by_type=counts,
                duplicates=len(samples) - len(observations), unreviewed=unreviewed,
                reviewed=len(observations) - unreviewed, can_promote_to_success=False,
                evidence_scope="selected_events_and_caller_supplied_reviews_only")
