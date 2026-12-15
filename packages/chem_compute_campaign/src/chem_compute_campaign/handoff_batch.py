"""Local incremental replay of pure campaign observations and predictions."""

import hashlib
import json
from collections import OrderedDict
from threading import Lock

_cache = OrderedDict()
_lock = Lock()


def _evaluate(item, invoke, refresh):
    family = item.get("task_family")
    if family not in {"periodic_review", "md_interface", "microkinetics"}:
        raise ValueError("unsupported_batch_family")
    payload = json.dumps(item, allow_nan=False, ensure_ascii=False)
    key = hashlib.sha256(payload.encode()).hexdigest()
    # Re-read file evidence and rerender mode-sensitive inputs on every invocation.
    cacheable = not any(k in payload for k in ('"output_files"', '"vasp"', '"periodic_state"'))
    if cacheable and not refresh:
        with _lock:
            if key in _cache:
                _cache.move_to_end(key)
                return json.loads(_cache[key]), True
    result = invoke({"task": item})
    if cacheable and result["status"] == "ok":
        encoded = json.dumps(result, allow_nan=False)
        if len(encoded) <= 32768:
            with _lock:
                _cache[key] = encoded
                if len(_cache) > 2048:
                    _cache.popitem(last=False)
    return result, False


def replay(task, invoke):
    items = task["items"]
    ids = [item["task_id"] for item in items]
    requested = set(task.get("detail_ids", []))
    if not ids or len(ids) != len(set(ids)) or not requested.issubset(ids):
        raise ValueError("unique_batch_ids_and_known_details_required")
    details = {}
    rows = []
    hits = failures = 0
    for item in items:
        identifier = item["task_id"]
        try:
            result, hit = _evaluate(item, invoke, task.get("refresh", False))
            hits += int(hit)
        except (
            ValueError,
            KeyError,
            TypeError,
            ArithmeticError,
            IndexError,
            AttributeError,
        ) as exc:
            result = dict(status="BLOCK", caveats=[str(exc)], required_followups=[])
        row = dict(task_id=identifier, status=result["status"])
        if result["status"] == "ok":
            value = result["required_followups"][0]
            row.update(
                {
                    k: value[k]
                    for k in (
                        "kind",
                        "type",
                        "residual_s_inv",
                        "energy_sigma0_ev",
                        "scientific_qualification_passed",
                        "qualification_ceiling",
                        "time_ps",
                        "selectivity",
                    )
                    if k in value
                }
            )
        else:
            failures += 1
            row["reason"] = str(result["caveats"][0])[:240]
        rows.append(row)
        if identifier in requested:
            details[identifier] = result
    return dict(
        status="ok" if not failures else "partial" if failures < len(rows) else "BLOCK",
        rows=rows,
        failed=failures,
        recomputed=len(rows) - hits,
        reused=hits,
        details=details,
        can_promote_to_success=False,
    )
