"""Local incremental replay of pure campaign observations and predictions."""

import hashlib
import json
from collections import OrderedDict
from threading import Lock
from time import monotonic
from typing import Any

from .bridge_snapshot import Snapshot, same_input
from .task_evidence import dependency_order, source_issue

_cache = OrderedDict()
_snapshots = OrderedDict()
_lock = Lock()
_DYNAMIC_KEYS = {
    "output_files",
    "vasp",
    "periodic_state",
    "stream_request",
    "input_sha256",
    "joint_blocks",
}


class BatchDeadline(Exception):
    pass


def _uses_dynamic_evidence(value: object) -> bool:
    if isinstance(value, dict):
        return bool(value.keys() & _DYNAMIC_KEYS) or any(
            _uses_dynamic_evidence(child) for child in value.values()
        )
    if isinstance(value, list):
        return any(_uses_dynamic_evidence(child) for child in value)
    return False


def _evaluate(item, bound, invoke, refresh, snapshot, *, dynamic, md_digests, results):
    family = item.get("task_family")
    if family not in {"periodic_review", "md_interface", "microkinetics"}:
        raise ValueError("unsupported_batch_family")
    if issue := source_issue(item):
        raise ValueError(issue)
    # Re-read file evidence and rerender mode-sensitive inputs on every invocation.
    cacheable = not dynamic
    if snapshot is not None:
        if not cacheable and not refresh:
            cacheable = (
                _verified_md_parent(item, results)
                or _verified_md_reuse(item, snapshot.previous or {}, md_digests)
                or _signed_table_link(item, results)
            )
        return snapshot.evaluate(item, bound, invoke, refresh or not cacheable)
    key = hashlib.sha256(
        json.dumps(bound, allow_nan=False, ensure_ascii=False).encode()
    ).hexdigest()
    if cacheable and not refresh:
        with _lock:
            if key in _cache:
                _cache.move_to_end(key)
                return json.loads(_cache[key]), True
    result = invoke({"task": bound})
    if cacheable and result["status"] == "ok":
        encoded = json.dumps(result, allow_nan=False)
        if len(encoded) <= 32768:
            with _lock:
                _cache[key] = encoded
                if len(_cache) > 2048:
                    _cache.popitem(last=False)
    return result, False


def _signed_table_link(item: dict[str, Any], results: dict[str, Any]) -> bool:
    """The binding is only names, not the live periodic file-selection workflow.

    Snapshot.evaluate still requires the exact item and every parent digest,
    including the complete signed table. Never waive other dynamic inputs.
    """
    source = item.get("reference_from_task_id")
    document = item.get("handoff", {})
    binding = document.get("periodic_state")
    if (
        item.get("task_family") != "microkinetics" or document.get("model") not in ("open", "closed")
        or not isinstance(source, str) or source not in item.get("depends_on", [])
        or not isinstance(binding, dict) or set(binding) not in ({"species", "system_ref"}, {"selected_species", "system_ref"})
    ):
        return False
    result = results.get(source, {})
    if result.get("status") != "ok" or not result["required_followups"][0].get("states"):
        return False
    remaining = {key: value for key, value in document.items() if key != "periodic_state"}
    return not _uses_dynamic_evidence(dict(item, handoff=remaining)) and not _uses_dynamic_evidence(binding)


def _verified_md_parent(item, results):
    result = results.get(item.get("md_from_task_id"), {})
    if (
        result.get("status") != "ok"
        or item["task_family"] != "microkinetics"
        or item["handoff"].get("model") != "open"
        or "md_analysis" in item["handoff"]
    ):
        return False
    parent = result["required_followups"][0]
    source = parent.get("md_source") or {}
    if not (
        source.get("input_identity_checked")
        and source.get("input_sha256")
        and ("periodic_state" not in item["handoff"] or parent.get("vasp"))
    ):
        return False
    remaining = {key: val for key, val in item["handoff"].items() if key != "periodic_state"}
    # The passing parent already verified all source hashes and rendered the
    # periodic input in this request. Independently bound options still need checks.
    return not _uses_dynamic_evidence(remaining) and not _uses_dynamic_evidence(
        item["handoff"].get("periodic_state")
    )


def _verified_md_reuse(item, previous, md_digests):
    handoff = item["handoff"]
    old = previous.get(item["task_id"])
    if (
        item["task_family"] != "microkinetics"
        or handoff.get("model") != "open"
        or "md_analysis" not in handoff
        or not old
        or not same_input(old["item"], item)
        or old["result"]["status"] != "ok"
        or "stream_request" in handoff["md_analysis"]
        or _uses_dynamic_evidence({k: v for k, v in handoff.items() if k != "md_analysis"})
    ):
        return False
    evidence = old["result"]["required_followups"][0].get("md_source") or {}
    if not evidence.get("input_identity_checked") or not evidence.get("input_sha256"):
        return False
    from .md_profile import verify_md_files

    return verify_md_files(evidence["input_sha256"], digests=md_digests) == evidence.get(
        "input_resolved_paths"
    )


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
    if "replica_seed" in selected:
        from .md_profile import md_replica

        handoff["md_analysis"] = md_replica(selected["md_analysis"], selected["replica_seed"])
    if "periodic_state" in handoff:
        state = handoff["periodic_state"]
        if "selection" in state or "vasp" not in selected or selected.get("target") != "dft":
            raise ValueError("periodic_state_requires_parent_static_selection")
        if "assessment" in state and "vasp_result" in selected:
            raise ValueError("provide_one_periodic_assessment")
        selection = {
            k: v
            for k, v in selected.items()
            if k not in {"md_analysis", "vasp_result", "replica_seed"}
        }
        state = dict(state, selection=selection)
        if "vasp_result" in selected:
            state["assessment"] = selected["vasp_result"]
        handoff["periodic_state"] = state
    return dict(item, handoff=handoff)


def _with_energy_parents(
    child: dict[str, Any], by_id: dict[str, Any], results: dict[str, Any],
) -> dict[str, Any]:
    parents = child.get("_parent_digests", {})
    handoff = dict(child["handoff"])
    closed = handoff.get("model") == "closed"
    if closed and ("molecular_from_task_id" in child or not child.get("reference_from_task_id")
                   or set(child.get("neb_from_task_ids", {})) != {step["ts"] for step in handoff["steps"]}):
        raise ValueError("closed_hops_require_signed_parent_and_every_neb_link")
    if child.get("task_family") != "microkinetics" or (not closed and handoff.get("model") != "open"):
        raise ValueError("energy_dependencies_require_an_open_kinetic_network")
    if "molecular_from_task_id" in child:
        source = child["molecular_from_task_id"]
        if source not in parents or by_id[source]["task_family"] != "microkinetics":
            raise ValueError("molecular_dependency_missing")
        original = by_id[source]["handoff"]
        prediction = results[source]["required_followups"][0]
        binding = handoff["molecular_thermal"]
        thermal_keys = {"enthalpy_evidence", "gibbs_entropy_evidence"}
        if (
            "molecular" not in original
            or "report" in binding
            or "case_id" in binding
            or thermal_keys & binding.keys()
            or not prediction.get("rates")
            or not prediction.get("analysis_id")
        ):
            raise ValueError("molecular_dependency_requires_one_verified_report")
        if by_id[source].get("system_ref") != child.get("system_ref"):
            raise ValueError("molecular_dependency_system_mismatch")
        binding = dict(
            binding,
            report=original["molecular"],
            **{key: original[key] for key in thermal_keys if key in original},
        )
        if "case_id" in original:
            binding["case_id"] = original["case_id"]
        handoff["molecular_thermal"] = binding
    if "reference_from_task_id" in child:
        source = child["reference_from_task_id"]
        if source not in parents or by_id[source]["task_family"] != "periodic_review":
            raise ValueError("periodic_reference_dependency_missing")
        receipt = by_id[source]["handoff"]
        evidence = results[source]["required_followups"][0]
        binding = dict(handoff["periodic_state"])
        if "rows" in receipt and isinstance(evidence.get("states"), dict):
            # The parent reviewed the signed rows, but the network still needs
            # the original receipt (including its CHE origin and state checks).
            if set(binding) not in ({"species", "system_ref"}, {"selected_species", "system_ref"}):
                raise ValueError("provide_one_periodic_energy_source")
            system = binding["system_ref"]
            if not system or any(
                item.get("system_ref", system) != system for item in (child, by_id[source], receipt)
            ):
                raise ValueError("periodic_reference_dependency_system_or_method_mismatch")
            binding["free_energy"] = receipt
        else:
            state = binding["state"]
            if (
                "reference_static_ev" in binding
                or "reference_evidence" in binding
                or not binding.get("system_ref")
                or receipt.get("system_ref") != binding["system_ref"]
                or receipt.get("method_profile") != state["method_profile"]
                or receipt.get("method_version") != state["method_version"]
                or receipt.get("energy_kind") != "e_0_energy"
                or not evidence.get("artifact_sha256")
            ):
                raise ValueError("periodic_reference_dependency_system_or_method_mismatch")
            binding["reference_static_ev"] = evidence["energy_sigma0_ev"]
            binding["reference_evidence"] = evidence["artifact_sha256"]
        handoff["periodic_state"] = binding
    if "neb_from_task_ids" in child:
        links = child["neb_from_task_ids"]
        steps = handoff["steps"]
        if (
            not isinstance(links, dict)
            or not links
            or not set(links) <= {step["ts"] for step in steps}
            or not all(isinstance(key, str) and key in parents for key in links.values())
        ):
            raise ValueError("NEB_links_require_declared_channel_and_parent")
        rendered = []
        for step in steps:
            parent_id = links.get(step["ts"])
            if parent_id is None:
                rendered.append(step)
                continue
            parent = results[parent_id]["required_followups"][0]
            binding = step.get("neb")
            if (
                parent.get("type") != "neb_qualification"
                or not child.get("system_ref")
                or child["system_ref"] != parent["system_ref"]
                or step.get("connectivity_evidence") not in (None, parent["qualification_id"])
                or not isinstance(binding, dict)
                or {"report", "method_version"} & binding.keys()
            ):
                raise ValueError("NEB_parent_system_channel_or_inline_evidence_mismatch")
            report = by_id[parent_id]["handoff"]["neb_qualification"]
            rendered.append(
                dict(
                    step,
                    connectivity_evidence=parent["qualification_id"],
                    neb=dict(
                        binding,
                        report=report,
                        method_version=parent["method_profile"]["profile_version"],
                    ),
                )
            )
        handoff["steps"] = rendered
    return dict(child, handoff=handoff)


def replay(task, invoke):
    if "md_frozen_pair" in task and "batch_ref" in task:
        raise ValueError("md_frozen_pair_requires_inline_batch")
    snapshot = None
    system = task.get("system_ref")
    if "system_ref" in task and (not isinstance(system, str) or not system.strip()):
        raise ValueError("nonempty_batch_system_ref_required")
    timeout = task.get("timeout_s")
    if timeout is not None and (type(timeout) not in (int, float) or not 0 < timeout <= 86400):
        raise ValueError("batch_timeout_s_must_be_positive_and_bounded")
    deadline = monotonic() + timeout if timeout is not None else None
    summary_limit = task.get("summary_limit")
    if "summary_limit" in task and (
        "batch_ref" not in task or type(summary_limit) is not int or not 0 <= summary_limit <= 500
    ):
        raise ValueError("summary_limit_requires_persistent_batch_and_limit_between_0_and_500")
    if "batch_ref" in task:
        if task.get("changes_only") is not True:
            raise ValueError("persistent_batch_requires_changes_only")
        unchanged_query = (
            task.get("changes") == []
            and not task.keys()
            & {
                "items",
                "retry_ids",
                "resume_ids",
                "timeout_s",
                "snapshot_page",
            }
            and (
                task.get("removed_ids", []) == []
                and task.get("detail_ids", []) == []
                and task.get("refresh", False) is False
            )
        )
        snapshot = Snapshot(task, index_only=True)
        if unchanged_query:
            unchanged = snapshot.validate_unchanged()
            if unchanged is not None:
                if summary_limit is not None:
                    unchanged.update(matching_row_count=0, rows_truncated=False)
                return unchanged
        if "snapshot_page" not in task and not snapshot.try_scoped_delta(task):
            snapshot.load_previous()
    elif "changes" in task or "removed_ids" in task:
        raise ValueError("delta_inputs_require_batch_ref")
    if "snapshot_page" in task:
        if snapshot is None or task.keys() & {
            "items",
            "changes",
            "removed_ids",
            "retry_ids",
            "resume_ids",
            "refresh",
            "timeout_s",
            "summary_limit",
        }:
            raise ValueError("snapshot_page_requires_read_only_persistent_request")
        return snapshot.page(
            task.get("since_token"), task["snapshot_page"], task.get("detail_ids", [])
        )
    items = snapshot.items(task) if snapshot else task["items"]
    if snapshot and snapshot.manifest:
        for candidate in items:
            if "barrier_from_task" in candidate:
                key = candidate["task_id"]
                old = (snapshot.previous or {}).get(key)
                if key in snapshot.unavailable_ids or (old and "barrier_from_task" not in old["item"]):
                    raise ValueError("barrier_hypothesis_requires_new_task_id")
    resume = task.get("resume_ids", [])
    if not isinstance(resume, list) or len(set(resume)) != len(resume):
        raise ValueError("unique_resume_ids_required")
    ids = [item["task_id"] for item in items]
    if resume and (not snapshot or not snapshot.previous or set(resume) - set(ids)):
        raise ValueError("resume_requires_known_persistent_batch_baseline")
    retry = task.get("retry_ids")
    if retry is not None and (
        not snapshot
        or snapshot.previous is None
        or task.get("refresh")
        or not isinstance(retry, list)
        or not retry
        or not all(isinstance(key, str) for key in retry)
        or len(set(retry)) != len(retry)
        or set(retry) & set(resume)
        or any(
            key not in ids
            or key not in snapshot.previous
            or snapshot.previous[key]["result"]["status"] != "BLOCK"
            for key in retry
        )
    ):
        raise ValueError("retry_ids_require_distinct_blocked_items_in_the_baseline")
    retry_ids = set(retry or ())
    requested = set(task.get("detail_ids", []))
    if (
        (not ids and not snapshot)
        or not all(isinstance(k, str) and k.strip() for k in ids)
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
    replay_ids = set()
    md_digests = {}
    by_id = {item["task_id"]: item for item in items}
    resume_ids = set(resume)
    resumed = {}
    graph = {}
    invalid_dependencies = set()
    for key, item in by_id.items():
        deps = item.get("depends_on", [])
        if (
            not isinstance(deps, list)
            or not all(isinstance(d, str) and d.strip() for d in deps)
            or len(set(deps)) != len(deps)
        ):
            invalid_dependencies.add(key)
            deps = []
        graph[key] = deps
    fingerprints = {}
    upstream = {key for dependencies in graph.values() for key in dependencies}
    results = {}

    def fit_conditions(item):
        from .bridge_fit import bind_condition_networks

        predictions = {
            key: results[key]["required_followups"][0] for key in item.get("depends_on", [])
        }
        return bind_condition_networks(item, predictions)

    def bound_grid_item(source: str) -> dict[str, Any]:
        original: dict[str, Any] = by_id[source]
        if {"neb_from_task_ids", "reference_from_task_id"} & original.keys():
            parents = {key: fingerprints[key] for key in graph[source]}
            return _with_energy_parents(dict(original, _parent_digests=parents), by_id, results)
        return original

    def derived_grid(child: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str]:
        from .kinetic_contrast import bind_hypothesis

        source = child["barrier_from_task"]["task_id"]
        parent = results[source]["required_followups"][0]
        network, evidence = bind_hypothesis(child, bound_grid_item(source), parent)
        field = "control_source" if "steady_review" in child["handoff"] else "barrier_hypothesis"
        return network, evidence, field

    def run(args):
        nonlocal attempts
        if deadline is not None and monotonic() >= deadline:
            raise BatchDeadline
        child = args["task"]
        bindings = {
            "md_from_task_id",
            "aimd_from_task_id",
            "molecular_from_task_id",
            "reference_from_task_id",
            "neb_from_task_ids",
            "condition_network_from",
        }
        model_bindings = {
            "fit_from_task",
            "barrier_from_task",
            "spatial_from_task",
            "cantera_from_task",
            "spatial_bootstrap",
            "md_condition_comparison",
        } & child.keys()
        if len(model_bindings) > 1 or (model_bindings and bindings & child.keys()):
            raise ValueError("choose_one_input_binding")
        if child["task_id"] in resumed:
            child = dict(child, handoff=resumed[child["task_id"]])
        if "md_condition_comparison" in child:
            from .bridge_md_elapsed import compare_md_conditions

            prediction = compare_md_conditions(child, results, by_id)
            return dict(status="ok", required_followups=[prediction], can_promote_to_success=False)
        if "spatial_bootstrap" in child:
            from .bridge_spatial import compare_bootstrap_conditions

            if (
                child["task_family"] != "microkinetics"
                or child["handoff"] != {"model": "lattice_kmc"}
                or (
                    child["spatial_bootstrap"] is not True
                    and not isinstance(child["spatial_bootstrap"], dict)
                )
                or not 3 <= len(child.get("depends_on", [])) <= 256
            ):
                raise ValueError("spatial_bootstrap_requires_passed_paired_draw_dependencies")
            prediction = compare_bootstrap_conditions(
                {key: results[key]["required_followups"][0] for key in child["depends_on"]},
                None if child["spatial_bootstrap"] is True else child["spatial_bootstrap"],
            )
            return dict(status="ok", required_followups=[prediction], can_promote_to_success=False)
        if "condition_network_from" in child:
            if {
                "md_from_task_id",
                "aimd_from_task_id",
                "molecular_from_task_id",
                "reference_from_task_id",
                "neb_from_task_ids",
            } & child.keys():
                raise ValueError("fit_conditions_require_separate_open_network_tasks")
            child = fit_conditions(child)
        if "barrier_from_task" in child:
            network, evidence, field = derived_grid(child)
            if field == "control_source":
                from .kinetic_sweep_report import _identity

                source = child["barrier_from_task"]["task_id"]
                evidence["baseline_source_sha256"] = _identity(
                    results[source]["required_followups"][0], {"parents": {key: fingerprints[key] for key in graph[source]}},
                )
            attempts += 1
            response = invoke({"task": dict(child, handoff=network)})
            if response["status"] == "ok":
                result = response["required_followups"][0]
                result[field] = evidence
                result["condition_context"][field] = evidence
                for row in result["conditions"]:
                    if "rates" in row.get("prediction", {}):
                        row["prediction"][field] = evidence
            return response
        if "cantera_from_task" in child:
            from .bridge_cantera import bind_cantera, compare_parent

            link = child["cantera_from_task"]
            source = link["task_id"]
            if (
                set(link) - {"task_id", "condition_index"} or child.get("task_family") != "microkinetics"
                or source not in child.get("_parent_digests", {})
                or by_id[source]["task_family"] != "microkinetics"
            ):
                raise ValueError("cantera_requires_a_passing_open_network_dependency")
            if child.get("system_ref") != by_id[source].get("system_ref"):
                raise ValueError("cantera_bridge_system_mismatch")
            parent = results[source]["required_followups"][0]
            original = bound_grid_item(source) if "condition_index" in link else by_id[source]
            document = original["handoff"]
            if "condition_index" in link and "barrier_from_task" in original:
                # A derived item stores a binding, not a copy of the network.
                # Resolve the same parents, without running the original solve.
                parents = {key: fingerprints[key] for key in graph[source]}
                document, evidence, field = derived_grid(dict(original, _parent_digests=parents))
                if any(parent.get(field, {}).get(k) != v for k, v in evidence.items()):
                    raise ValueError("cantera_condition_derived_grid_binding_mismatch")
            handoff, observed, context = bind_cantera(child["handoff"], parent, document, link)
            attempts += 1
            response = invoke({"task": dict(child, handoff=handoff)})
            if response["status"] == "ok":
                result = response["required_followups"][0]
                result["parent_comparison"] = compare_parent(
                    source, child["_parent_digests"][source], observed, result,
                    handoff["cantera_mapped"], context,
                )
            return response
        if "spatial_from_task" in child:
            from .bridge_spatial import bind_spatial, compare_spatial

            source = child["spatial_from_task"]["task_id"]
            if child.get("task_family") != "microkinetics" or source not in child.get(
                "_parent_digests", {}
            ):
                raise ValueError("spatial_bridge_requires_a_passing_mean_field_dependency")
            if child.get("system_ref") != by_id[source].get("system_ref"):
                raise ValueError("spatial_bridge_system_mismatch")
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
        if {"molecular_from_task_id", "reference_from_task_id", "neb_from_task_ids"} & child.keys():
            child = _with_energy_parents(child, by_id, results)
        if "aimd_from_task_id" in child:
            aimd_id = child["aimd_from_task_id"]
            md_id = child.get("md_from_task_id")
            parents = child.get("_parent_digests", {})
            if (
                aimd_id == md_id
                or not {aimd_id, md_id} <= parents.keys()
                or by_id[aimd_id]["task_family"] != "md_interface"
                or by_id[aimd_id]["handoff"].get("target") != "aimd"
            ):
                raise ValueError("aimd_requires_passing_aimd_and_md_frame_dependencies")
            aimd = results[aimd_id]["required_followups"][0]["vasp"]
            md = results[md_id]["required_followups"][0]["vasp"]
            observation = aimd.get("observation")
            if (
                not observation
                or not observation.get("trajectory_segment_parameters")
                or aimd["frame_ref"] != md["frame_ref"]
                or aimd["input_sha256"]["POSCAR"] != md["input_sha256"]["POSCAR"]
            ):
                raise ValueError("aimd_observation_must_match_selected_periodic_geometry")
            attempts += 1
            response = invoke({"task": child})
            if response["status"] == "ok":
                response["required_followups"][0]["aimd_evidence"] = dict(
                    task_id=aimd_id,
                    observation=observation,
                    input_sha256=aimd["input_sha256"],
                )
            return response
        fit = child.get("fit_from_task")
        if fit is not None:
            from .bridge_fit import bind_fit, carry_fit_condition_evidence

            source = fit["task_id"]
            if (
                child.get("task_family") != "microkinetics"
                or source not in child.get("_parent_digests", {})
                or by_id[source]["handoff"].get("model") != "fit_kinetics"
            ):
                raise ValueError("fit_replay_requires_a_passing_fit_dependency")
            parent = by_id[source]
            condition_sources = parent.get("condition_network_from", {})
            if condition_sources:
                parent = fit_conditions(parent)
            matched_source = condition_sources.get(fit["condition_id"])
            condition_prediction = (
                results[matched_source]["required_followups"][0] if matched_source else {}
            )
            products = condition_prediction.get("local_activity", {}).get("products", ())
            document, evidence = bind_fit(
                child, parent, results[source]["required_followups"][0], products=products
            )
            attempts += 1
            response = invoke({"task": dict(child, handoff=document)})
            if response["status"] == "ok":
                prediction = response["required_followups"][0]
                if matched_source is not None:
                    carry_fit_condition_evidence(prediction, condition_prediction)
                    evidence["condition_network_task_id"] = matched_source
                prediction["fit_evidence"] = evidence
            return response
        attempts += 1
        return invoke({"task": child})

    order, stalled = dependency_order(graph)
    for identifier in order:
        item = by_id[identifier]
        stored_item = item
        dynamic = _uses_dynamic_evidence(item)
        parents = {k: fingerprints.get(k) for k in graph[identifier]}
        try:
            if identifier in invalid_dependencies:
                raise ValueError("unique_dependency_ids_required")
            if identifier in stalled:
                raise ValueError("dependency_cycle_in_lineage")
            if system is not None and (
                item.get("system_ref") != system
                or any(
                    value != system
                    for value in (
                        item["handoff"].get("system_ref", system),
                        (item["handoff"].get("periodic_state") or {}).get("system_ref", system),
                    )
                )
            ):
                raise ValueError("batch_item_system_ref_mismatch")
            unavailable = [key for key, value in parents.items() if value is None]
            if unavailable:
                waiting = [
                    key for key in unavailable if results.get(key, {}).get("status") == "partial"
                ]
                reason = "dependency_failed_or_missing:" + str(unavailable)
                if waiting:
                    reason += " pending:" + str(waiting)
                raise ValueError(reason)
            # A readable electronic observation is not necessarily a usable
            # species reference. Check before reusing a previous kinetic solve.
            ref = item.get("reference_from_task_id")
            if (item.get("task_family") == "microkinetics" and isinstance(ref, str) and ref in parents
                    and by_id[ref].get("task_family") == "periodic_review"):
                evidence = results[ref]["required_followups"][0]
                if evidence.get("original_species_metric_eligible") is False or evidence.get("species_metric_issue"):
                    raise ValueError("periodic_reference_species_changed_or_unverified")
            bound = dict(item, _parent_digests=parents) if parents else item
            if identifier in resume_ids:
                resumed[identifier] = snapshot.resume_input(item, parents)

            old = (snapshot.previous or {}).get(identifier) if snapshot else None
            if (
                old
                and identifier not in resumed
                and not task.get("refresh")
                and same_input(old["item"], item)
                and old["parents"] == parents
                and (
                    (
                        old["result"]["status"] == "partial"
                        and (snapshot.gates_checked or not source_issue(item))
                        and any("checkpoint" in row for row in old["result"]["required_followups"])
                    )
                    or (
                        retry_ids
                        and identifier not in retry_ids
                        and old["result"]["status"] == "BLOCK"
                    )
                )
            ):
                result, hit = old["result"], True
            else:
                result, hit = _evaluate(
                    item,
                    bound,
                    run,
                    task.get("refresh", False),
                    snapshot,
                    dynamic=dynamic,
                    md_digests=md_digests,
                    results=results,
                )
            hits += int(hit)
            if snapshot and hit:
                # Reuse the validated object identity for an unchanged item
                # supplied in full or repeated in a delta.
                stored_item = old["item"]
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
            result = dict(
                status="BLOCK", gate_status="BLOCK", task_id=identifier,
                caveats=[str(exc)], required_followups=[], can_promote_to_success=False,
            )
        results[identifier] = result
        if snapshot and (dynamic or result["status"] != "ok"):
            replay_ids.add(identifier)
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
            if "barrier_hypothesis" in value:
                row["hypothesis_ref"] = value["barrier_hypothesis"]["hypothesis_ref"]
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
            record = dict(item=stored_item, result=result, parents=parents, summary=row)
            if (
                result["status"] != "ok"
                and not any("checkpoint" in row for row in result["required_followups"])
                and (checkpoint := snapshot.checkpoint_record(identifier)) is not None
            ):
                record["saved_checkpoint"] = checkpoint
            snapshot.records[identifier] = record
        elif changes_only:
            # Include detail-only changes even when the summary is unchanged.
            current[identifier] = hashlib.sha256(
                json.dumps([item, result, parents], sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
        if identifier in requested:
            details[identifier] = result
    delta = (
        snapshot.finish(rows, since, replay_ids=replay_ids)
        if snapshot
        else _delta(rows, current, since)
        if changes_only
        else {"rows": rows}
    )
    if summary_limit is not None:
        delta["matching_row_count"] = len(delta["rows"])
        delta["rows_truncated"] = len(delta["rows"]) > summary_limit
        delta["rows"] = delta["rows"][:summary_limit]
    if "md_frozen_pair" in task:
        from .md_frozen_pair import compare_pair

        delta["md_frozen_pair"] = compare_pair(task["md_frozen_pair"], by_id, results)
    untouched = len(snapshot.untouched) if snapshot else 0
    return dict(
        status="partial"
        if pending or 0 < failures < len(rows) + untouched
        else "BLOCK"
        if failures
        else "ok",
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
        reused=hits + untouched,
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
                    "uncertainty",
                    "experiment_design",
                )
            },
        ]
    if bound["task_family"] == "md_interface" and "replica_seed" in bound["handoff"]:
        # The passing result is already bound to the chosen trajectory, frame
        # and freshly verified source. Other ensemble members were not consumed.
        return [bound.get("_parent_digests"), result]
    return [bound, result]
