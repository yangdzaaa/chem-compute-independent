"""Local incremental replay of pure campaign observations and predictions."""

import hashlib
import json
from collections import OrderedDict
from graphlib import TopologicalSorter
from threading import Lock
from time import monotonic

_cache = OrderedDict()
_snapshots = OrderedDict()
_lock = Lock()


class BatchDeadline(Exception):
    pass


def _evaluate(item, invoke, refresh, snapshot):
    family = item.get("task_family")
    if family not in {"periodic_review", "md_interface", "microkinetics"}:
        raise ValueError("unsupported_batch_family")
    payload = json.dumps(item, allow_nan=False, ensure_ascii=False)
    # Re-read file evidence and rerender mode-sensitive inputs on every invocation.
    cacheable = not any(
        k in payload
        for k in (
            '"output_files"',
            '"vasp"',
            '"periodic_state"',
            '"stream_request"',
            '"input_sha256"',
            '"joint_blocks"',
        )
    )
    if snapshot is not None:
        return snapshot.evaluate(item, invoke, refresh or not cacheable)
    key = hashlib.sha256(payload.encode()).hexdigest()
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


def _delta(rows, current, since):
    token = hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest()
    with _lock:
        previous = _snapshots.get(since)
        if len(current) <= 2048:
            _snapshots[token] = current
            _snapshots.move_to_end(token)
            if len(_snapshots) > 16:
                _snapshots.popitem(last=False)
        else:
            token = None
    removed = []
    if previous is not None:
        removed = sorted(previous.keys() - current.keys())
        rows = [r for r in rows if previous.get(r["task_id"]) != current[r["task_id"]]]
    return dict(
        rows=rows,
        total=len(current),
        removed_ids=removed,
        snapshot_token=token,
        baseline="matched" if previous is not None else "unavailable" if since else "initial",
    )


def _with_md_parent(item, source_id, by_id, parents):
    if source_id not in parents or by_id[source_id].get("task_family") != "md_interface":
        raise ValueError("md_parent_must_be_a_passing_md_interface_dependency")
    if item.get("task_family") != "microkinetics":
        raise ValueError("md_parent_requires_a_microkinetics_child")
    handoff = item["handoff"]
    selected = by_id[source_id]["handoff"]
    if handoff.get("model") != "open" or "md_analysis" in handoff:
        raise ValueError("md_parent_requires_open_network_without_inline_md_analysis")
    handoff = dict(handoff, md_analysis=selected["md_analysis"])
    if "periodic_state" in handoff:
        state = handoff["periodic_state"]
        if "selection" in state or "vasp" not in selected or selected.get("target") != "dft":
            raise ValueError("periodic_state_requires_parent_static_selection")
        if "assessment" in state and "vasp_result" in selected:
            raise ValueError("provide_one_periodic_assessment")
        selection = {k: v for k, v in selected.items() if k not in {"md_analysis", "vasp_result"}}
        state = dict(state, selection=selection)
        if "vasp_result" in selected:
            state["assessment"] = selected["vasp_result"]
        handoff["periodic_state"] = state
    return dict(item, handoff=handoff)


def replay(task, invoke):
    from .bridge_snapshot import Snapshot

    snapshot = None
    timeout = task.get("timeout_s")
    if timeout is not None and (type(timeout) not in (int, float) or not 0 < timeout <= 86400):
        raise ValueError("batch_timeout_s_must_be_positive_and_bounded")
    deadline = monotonic() + timeout if timeout is not None else None
    if "batch_ref" in task:
        if task.get("changes_only") is not True:
            raise ValueError("persistent_batch_requires_changes_only")
        snapshot = Snapshot(task)
    elif "changes" in task or "removed_ids" in task:
        raise ValueError("delta_inputs_require_batch_ref")
    items = snapshot.items(task) if snapshot else task["items"]
    resume = task.get("resume_ids", [])
    if not isinstance(resume, list) or len(set(resume)) != len(resume):
        raise ValueError("unique_resume_ids_required")
    ids = [item["task_id"] for item in items]
    if resume and (not snapshot or not snapshot.previous or set(resume) - set(ids)):
        raise ValueError("resume_requires_known_persistent_batch_baseline")
    requested = set(task.get("detail_ids", []))
    if (
        (not ids and not snapshot)
        or not all(isinstance(k, str) and k for k in ids)
        or len(ids) != len(set(ids))
        or not requested.issubset(ids)
    ):
        raise ValueError("unique_batch_ids_and_known_details_required")
    since = task.get("since_token")
    changes_only = task.get("changes_only", False)
    if type(changes_only) is not bool or (
        since is not None and (not changes_only or not isinstance(since, str))
    ):
        raise ValueError("since_token_requires_changes_only")
    current = {}
    details = {}
    rows = []
    hits = failures = pending = attempts = 0
    by_id = {item["task_id"]: item for item in items}
    resumed = {key: snapshot.resume_input(by_id[key]) for key in resume}
    graph = {}
    for key, item in by_id.items():
        deps = item.get("depends_on", [])
        if (
            not isinstance(deps, list)
            or not all(isinstance(d, str) and d for d in deps)
            or len(set(deps)) != len(deps)
        ):
            raise ValueError("unique_dependency_ids_required")
        graph[key] = deps
    fingerprints = {}
    upstream = {key for dependencies in graph.values() for key in dependencies}
    results = {}

    def run(args):
        nonlocal attempts
        if deadline is not None and monotonic() >= deadline:
            raise BatchDeadline
        child = args["task"]
        if (
            sum(key in child for key in ("md_from_task_id", "fit_from_task", "spatial_from_task"))
            > 1
        ):
            raise ValueError("choose_one_input_binding")
        if child["task_id"] in resumed:
            child = dict(child, handoff=resumed[child["task_id"]])
        if "spatial_from_task" in child:
            from .bridge_spatial import bind_spatial, compare_spatial

            source = child["spatial_from_task"]["task_id"]
            if child.get("task_family") != "microkinetics" or source not in child.get(
                "_parent_digests", {}
            ):
                raise ValueError("spatial_bridge_requires_a_passing_mean_field_dependency")
            handoff, evidence = bind_spatial(child, results[source]["required_followups"][0])
            attempts += 1
            response = invoke({"task": dict(child, handoff=handoff)})
            if response["status"] == "ok":
                result = response["required_followups"][0]
                result["mean_field_comparison"] = compare_spatial(result, evidence)
            return response
        if "md_from_task_id" in child:
            child = _with_md_parent(
                child, child["md_from_task_id"], by_id, child.get("_parent_digests", {})
            )
        fit = child.get("fit_from_task")
        if fit is not None:
            from .bridge_fit import bind_fit

            source = fit["task_id"]
            if (
                child.get("task_family") != "microkinetics"
                or source not in child.get("_parent_digests", {})
                or by_id[source]["handoff"].get("model") != "fit_kinetics"
            ):
                raise ValueError("fit_replay_requires_a_passing_fit_dependency")
            document, evidence = bind_fit(
                child, by_id[source], results[source]["required_followups"][0]
            )
            attempts += 1
            response = invoke({"task": dict(child, handoff=document)})
            if response["status"] == "ok":
                response["required_followups"][0]["fit_evidence"] = evidence
            return response
        attempts += 1
        return invoke({"task": child})

    for identifier in TopologicalSorter(graph).static_order():
        if identifier not in by_id:
            continue
        item = by_id[identifier]
        parents = {k: fingerprints.get(k) for k in graph[identifier]}
        try:
            unavailable = [key for key, value in parents.items() if value is None]
            if unavailable:
                waiting = [
                    key for key in unavailable if results.get(key, {}).get("status") == "partial"
                ]
                reason = "dependency_failed_or_missing:" + str(unavailable)
                if waiting:
                    reason += " pending:" + str(waiting)
                raise ValueError(reason)
            bound = dict(item, _parent_digests=parents) if parents else item

            old = (snapshot.previous or {}).get(identifier) if snapshot else None
            if (
                old
                and identifier not in resumed
                and not task.get("refresh")
                and old["item"] == item
                and old["parents"] == parents
                and old["result"]["status"] == "partial"
                and any("checkpoint" in row for row in old["result"]["required_followups"])
            ):
                result, hit = old["result"], True
            else:
                result, hit = _evaluate(bound, run, task.get("refresh", False), snapshot)
            hits += int(hit)
        except BatchDeadline:
            result = dict(
                status="partial", caveats=["batch_deadline_before_item"], required_followups=[]
            )
        except TimeoutError:
            result = dict(status="partial", caveats=["solver_timed_out"], required_followups=[])
        except (
            ValueError,
            KeyError,
            TypeError,
            ArithmeticError,
            IndexError,
            AttributeError,
            OSError,
        ) as exc:
            result = dict(status="BLOCK", caveats=[str(exc)], required_followups=[])
        results[identifier] = result
        row = dict(task_id=identifier, status=result["status"])
        if result["status"] == "ok":
            if identifier in upstream:
                value = result["required_followups"][0]
                evidence = _dependency_evidence(bound, result, value)
                fingerprints[identifier] = hashlib.sha256(
                    json.dumps(evidence, allow_nan=False, sort_keys=True).encode()
                ).hexdigest()
            value = result["required_followups"][0]
            row.update(
                {
                    k: value[k]
                    for k in (
                        "kind",
                        "type",
                        "residual_s_inv",
                        "residual_within_tolerance",
                        "steady_window",
                        "energy_sigma0_ev",
                        "scientific_qualification_passed",
                        "qualification_ceiling",
                        "time_ps",
                        "selectivity",
                    )
                    if k in value
                }
            )
            if "steady_review" in value:
                row["steady_status"] = value["steady_review"]["status"]
        elif result["status"] == "partial":
            pending += 1
            row["reason"] = str(result["caveats"][0])[:240]
        else:
            failures += 1
            row["reason"] = str(result["caveats"][0])[:240]
        rows.append(row)
        if snapshot:
            snapshot.records[identifier] = dict(item=item, result=result, parents=parents)
        elif changes_only:
            # Include detail-only changes even when the summary is unchanged.
            current[identifier] = hashlib.sha256(
                json.dumps([item, result, parents], sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
        if identifier in requested:
            details[identifier] = result
    delta = (
        snapshot.finish(rows, since)
        if snapshot
        else _delta(rows, current, since)
        if changes_only
        else {"rows": rows}
    )
    return dict(
        status="partial" if pending or 0 < failures < len(rows) else "BLOCK" if failures else "ok",
        **delta,
        **(
            {
                "snapshot_io": {
                    "read_bytes": snapshot.bytes_read,
                    "written_bytes": snapshot.bytes_written,
                }
            }
            if snapshot
            else {}
        ),
        failed=failures,
        pending=pending,
        solver_invocations=attempts,
        recomputed=len(rows) - hits,
        reused=hits,
        details=details,
        can_promote_to_success=False,
    )


def _dependency_evidence(bound, result, value):
    # Resume effort is operational metadata. The fitted output binds the scientific dependencies.
    if value.get("mode") == "fit":
        return [
            bound.get("_parent_digests"),
            {
                key: value.get(key)
                for key in (
                    "problem_sha256",
                    "parameter_values_ev",
                    "status",
                    "training",
                    "independent_validation",
                    "sensitivity",
                    "nearby_objective_distinct_start_indices",
                )
            },
        ]
    return [bound, result]
