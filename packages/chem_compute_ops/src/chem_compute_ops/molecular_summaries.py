"""Concurrent independent output snapshots. Changed bytes always invalidate a summary."""

import hashlib
import json
import os
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from chem_compute_core.molecular_analysis import identity

from chem_compute_ops.molecular_polling import snapshot
from chem_compute_ops.project_file_store import ProjectFileError

_INCOMPLETE_GAUSSIAN_OPT = {
    "gaussian_optimization_step_number_missing", "gaussian_optimization_convergence_table_missing",
    "gaussian_optimization_convergence_table_incomplete",
}
_RECOVER_OPT = "recover_original_log_with_optimization_steps_and_convergence_table"

EVIDENCE_ARRAYS = {
    "atomnos", "coordinates_angstrom", "isotope_masses_amu",
    "mode_indices", "frequencies_cm1", "ir_intensities_km_mol",
    "tables",
}


def task_segment(parsed: dict[str, Any]) -> int | None:
    """Gaussian summaries use log_scope, ORCA summaries a zero-based segment."""
    scope = parsed.get("current_segment")
    if scope is None:
        scope = parsed.get("log_scope") or {}
    index = scope.get("segment_index", parsed.get("segment")) if isinstance(scope, dict) else scope
    if isinstance(index, dict):
        index = index.get("segment_index")
    if index is not None and (type(index) is not int or index < 0):
        raise ValueError("task_segment_mismatch")
    return index


def registered_log(
    service: Any, request: dict[str, Any], task: dict[str, Any], record: dict[str, Any], result: dict[str, Any],
    *, verify_bytes: bool = False,
) -> tuple[str, str]:
    """Identify one saved output without scanning for alternatives or selecting a last file."""
    missing = "task_complete_scientific_arrays_unavailable_reanalyze_or_import_output"
    outputs = record.get("output_identity") or {}
    context = record.get("context") or {}
    directory = (record.get("preparation_plan") or {}).get("local_bundle_dir") or context.get("workdir")
    if (task["engine"] not in ("gaussian", "orca") or context.get("engine") != task["engine"]
            or record.get("output_origin") not in ("local_import", "collected") or not directory
            or not outputs or (result.get("output_identity") and result["output_identity"] != outputs)):
        raise ValueError(missing)
    if record["output_origin"] == "collected" and result.get("status") == "analyzed":
        # Native collections may include scheduler files, wavefunctions
        # or trajectories alongside the log. Only accept the exact file parsed
        # in that bundle, never the first .out or a filename/digest search.
        analysis = result.get("analysis_result") or {}
        source = analysis.get("source")
        if not isinstance(source, str) or not analysis.get("source_sha256"):
            raise ValueError(missing)
        log = Path(source)
        name = log.name
        expected = outputs.get(name)
        suffix = {"gaussian": ".log", "orca": ".out"}[task["engine"]]
        if (not log.is_absolute() or log.parent != Path(directory) or log.suffix.lower() != suffix
                or not isinstance(expected, dict) or expected.get("sha256") != analysis["source_sha256"]):
            raise ValueError("task_output_identity_mismatch")
    elif len(outputs) == 1:
        name, expected = next(iter(outputs.items()))
    else:
        raise ValueError(missing)
    if (Path(name).name != name or Path(name).suffix.lower() not in {".out", ".log"}
            or not isinstance(expected, dict) or not expected.get("sha256") or type(expected.get("bytes")) is not int):
        raise ValueError(missing)
    root = service.files.root
    # A local batch's generated task directory need not contain the imported
    # log. Use only a recorded project source, never a basename search.
    path = Path(directory) / name
    if result.get("status") == "analyzed":
        # Native parser cache and public task IDs have different scopes.
        # Use the same dual validation as the historical result card.
        from chem_compute_ops.project_task_store import _bound_analysis

        if _bound_analysis(record) is not result or record["analysis_id"] != task.get("task_analysis_id"):
            raise ValueError("task_analysis_identity_mismatch")
    elif result.get("analysis_id") and result["analysis_id"] != task.get("task_analysis_id"):
        raise ValueError("task_analysis_identity_mismatch")
    if record.get("output_origin") == "local_import":
        analysis = result.get("analysis_result") or {}
        if "source_project_path" in analysis:
            relative_source = analysis["source_project_path"]
            if not isinstance(relative_source, str) or Path(relative_source).is_absolute():
                raise ValueError("task_output_identity_mismatch")
            path = root / relative_source
        elif task["engine"] == "gaussian" and isinstance(analysis.get("source"), str):
            original = Path(analysis["source"])
            if original.is_absolute():
                path = original
    if path.name != name or not path.is_relative_to(root) or ".." in path.parts:
        raise ValueError(missing)
    relative = path.relative_to(root).as_posix()
    if request.get("source_path", relative) != relative:
        raise ValueError("task_output_identity_mismatch")
    try:
        with service.files.open_binary(relative) as stream:
            if os.fstat(stream.fileno()).st_size != expected["bytes"]:
                raise ValueError("task_output_identity_mismatch")
            if verify_bytes and hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
                raise ValueError("task_output_identity_mismatch")
    except ProjectFileError as exc:
        # An independent local analysis may have a generated working directory
        # unrelated to the original log. Never search the project by basename.
        if exc.code in {"parent_directory_not_found", "file_not_found"}:
            raise ValueError(missing) from exc
        raise
    return relative, expected["sha256"]


def import_task_arrays(
    service: Any, request: dict[str, Any], task: dict[str, Any], record: dict[str, Any],
    result: dict[str, Any], parsed: dict[str, Any],
) -> dict[str, Any]:
    """Resolve a single registered log only. Reuse import's reader, digest check and versioned cache."""
    missing = "task_complete_scientific_arrays_unavailable_reanalyze_or_import_output"
    relative, digest = registered_log(service, request, task, record, result)
    segment = task_segment(parsed)
    document: dict[str, Any] = service.execute(dict(
        operation="import", task_id=task["task_id"], engine=task["engine"], source_path=relative,
        segment_index=segment if segment is not None else 0,
    ))["document"]
    source = document["source"]
    if source["sha256"] != digest or any(source.get(k) != v for k, v in task.items()):
        raise ValueError("task_output_identity_mismatch")
    if segment is None and source.get("segment_count") != 1:
        raise ValueError("task_segment_mismatch")
    if not document["data"].get("atomcoords"):
        raise ValueError(missing)
    return document


def compact_evidence(evidence):
    return {
        name: {key: value for key, value in values.items() if key not in EVIDENCE_ARRAYS}
        for name, values in evidence.items()
    }


def _summary_page(sources, page):
    inventory = identity(sources)
    limit = page["limit"]
    after = page.get("after")
    if type(limit) is not int or limit < 1:
        raise ValueError("positive_summary_page_limit_required")
    start = 0
    if after is not None:
        start = after["next_index"]
        if (
            after["inventory_sha256"] != inventory
            or type(start) is not int
            or not 0 < start < len(sources)
        ):
            raise ValueError("summary_cursor_inventory_mismatch")
    end = min(start + limit, len(sources))
    next_page = dict(inventory_sha256=inventory, next_index=end) if end < len(sources) else None
    return start, sources[start:end], dict(
        inventory_sha256=inventory, start_index=start, end_index_exclusive=end,
        total=len(sources), next=next_page,
    )


def _summary_task_source(service: Any, spec: dict[str, Any]) -> dict[str, Any]:
    """Resolve a task row against one analyzed log; do not trust a supplied alternate path."""
    if "parts" in spec or not isinstance(spec["task_id"], str) or not spec["task_id"]:
        raise ValueError("analyzed_project_task_required")
    request = {"operation": "from_task", "task_id": spec["task_id"], "engine": spec.get("engine")}
    if "path" in spec:
        request["source_path"] = spec["path"]
    task, record, result, parsed = service._task_source(request)
    for key in ("analysis_id", "task_analysis_id", "calculation_id"):
        field = "task_analysis_id" if key == "analysis_id" else key
        if key in spec and (not spec[key] or spec[key] != task.get(field)):
            raise ValueError("task_analysis_identity_mismatch")
    if record.get("local_terminal_confirmed") and record.get("local_process_status") in {"failed", "timeout", "stopped"}:
        raise ValueError("local_task_confirmed_failed")
    if not result or not parsed:
        raise ValueError("task_analysis_required_before_review")
    path, digest = registered_log(service, request, task, record, result)
    if spec.get("expected_sha256", digest) != digest:
        raise ValueError("task_output_identity_mismatch")
    segment = task_segment(parsed)
    if segment is None or spec.get("segment_index", segment) != segment:
        raise ValueError("task_segment_mismatch")
    selection = {k: v for k, v in spec.items() if k != "analysis_id"}
    return {**selection, **task, "path": path, "segment_index": segment, "expected_sha256": digest}


def _minimum_frequency_preview(row, observed, pin):
    """Expose the validated deck, not a second rendering or an execution receipt."""
    import re

    if re.search(r"\b(?:TS|OptTS|QST[23])\b", observed["route"], re.I) or row.get("imaginary_count"):
        return dict(status="needs_review", reason="review_saddle_or_imaginary_modes_separately")
    # Progress follows the tail of the file, not a selected historical job.
    progress = row.get("progress", {})
    if (row.get("evidence", {}).get("vibrations", {}).get("frequency_count")
            or (progress.get("segment") == pin["segment_index"] and progress.get("frequency_count"))
            or re.search(r"\b(?:Num|An)?Freq\b", observed["route"], re.I)):
        return dict(status="needs_review", reason="check_existing_frequency_output")
    text = observed["inputs"]["frequency"]
    raw = text.encode()
    if len(raw) > 64 * 1024:
        return dict(status="needs_review", reason="frequency_input_preview_too_large")
    return dict(
        status="preview", role="frequency", optimization_source=pin,
        input_text=text, input_sha256=hashlib.sha256(raw).hexdigest(),
        minimum_verified=False, execution_performed=False,
        next_action="Check active jobs and independent logs first. For output_summaries include both sets of "
                    "full sources with include_evidence, set include_thermal_sources=true and supply "
                    "frequency_review={max_rmsd_angstrom, temperature_k} alongside optimization_review.",
    )


def _review_optimization(
    service: Any, request: dict[str, Any], spec: Any, row: dict[str, Any], geometries: dict[str, bytes],
    *, workload_route: str | None = None,
) -> dict[str, Any]:
    """Energy acceptance alone says nothing about convergence or the requested state."""
    from chem_compute_core.molecular_followup import validated_followup_record
    from chem_compute_core.molecular_irc import continuation_seed, verify_thermal_source

    review: dict[str, Any] = {"status": "blocked", "convergence": "unverified"}
    options = request["parameters"]["optimization_review"].get(row.get("engine"))
    if isinstance(options, dict):
        review["expected"] = {
            key: options[key] for key in ("smiles", "charge", "multiplicity", "electronic_model", "spin_tolerance")
            if key in options
        }
    if row["status"] != "available":
        return {**review, "reason": row.get("reason", "accepted_output_required")}
    if "thermal_source" not in row:
        return {**review, "reason": "single_optimization_log_required"}
    if "read_budget_bytes" in spec:
        return {**review, "reason": "optimization_review_requires_unbudgeted_read"}
    engine, pin = row["engine"], row["thermal_source"]
    if not isinstance(options, dict) or "optimization_source" in options:
        return {**review, "reason": "engine_followup_settings_required"}
    if not {"charge", "multiplicity"} <= options.keys():
        return {**review, "reason": "expected_optimization_electronic_state_required"}
    try:
        _, reader = service.readers[engine]
        raw, digest = service._source(pin["path"])
        row["io"] = {**row.get("io", {}), "optimization_review_bytes": len(raw)}
        if digest != pin["expected_sha256"]:
            raise ValueError("optimization_source_revision_mismatch")
        followup = {key: value for key, value in options.items() if key != "geometry_review"}
        proposal = {
            "engine": engine, "operation": "conformer_inputs", "output_stem": request.get("output_stem"),
            "parameters": {**followup, "optimization_source": pin},
        }
        try:
            observed = validated_followup_record(proposal, lambda _: (raw, digest), reader)
        except (OSError, KeyError, ValueError, TypeError, IndexError, OverflowError):
            # A blocked deck (e.g. wrong requested spin) is not evidence of
            # failed convergence. Only then run the independent geometry review.
            observed = reader(pin["path"], raw, segment_index=pin["segment_index"], irc_role="optimization")
            verify_thermal_source(pin, {**observed, "sha256": digest}, "optimization")
            review.update(convergence="confirmed", charge=observed["state"][0], multiplicity=observed["state"][1])
            raise
        review.update(convergence="confirmed", charge=observed["state"][0], multiplicity=observed["state"][1])
        # Exclude a stale Opt result before choosing representatives. It must
        # neither absorb a current geometry nor invalidate unrelated children.
        if workload_route is not None and observed["route"].split() != workload_route.split():
            raise ValueError("optimization_route_mismatch")
        if workload_route is not None:
            # Internal only: reuse the exact checked geometry, state and model.
            review["_child_decks"] = observed["inputs"]
        candidate = observed["optimized_candidate"]
        if "geometry_review" in options:
            # Use the same snapshot, precision and child atom order as the verified deck.
            lines = continuation_seed(observed, "optimization", followup)["coordinates"].splitlines()
            coordinates = [lines[i] for i in candidate["atom_map"]]
            geometries[candidate["candidate_id"]] = "\n".join(
                [str(len(lines)), "optimized", *coordinates, ""]
            ).encode()
            review["optimization_route"] = observed["route"]
        if (workload_route is None and set(observed["inputs"]) == {"frequency"}
                and spec.get("include_evidence") and request["parameters"].get("detail") != "compact"):
            review["frequency_preview"] = _minimum_frequency_preview(row, observed, pin)
        review.update(status="ready", candidate_id=candidate["candidate_id"], spin_check=candidate["spin_check"],
                      followup_request=proposal)
    except (OSError, KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
        review["reason"] = str(exc)
        if engine == "gaussian" and str(exc) in _INCOMPLETE_GAUSSIAN_OPT:
            review["recovery"] = _RECOVER_OPT
    return review


def _prior_review(request: dict[str, Any], spec: Any, row: dict[str, Any]) -> None:
    """Offer a separate file review, never relabel old steps as the selected task's result."""
    latest = row.get("failure_evidence", {}).get("segment", row.get("progress", {}).get("segment"))
    review = row["optimization"]
    if (type(latest) is not int or latest < 1 or review["status"] == "ready" or not row.get("sha256")
            or spec.get("segment_index", latest) != latest or "expected_segment_sha256" in spec
            or "read_budget_bytes" in spec or spec.get("expected_sha256", row["sha256"]) != row["sha256"]):
        return
    engine = row["engine"]
    options = request["parameters"]["optimization_review"].get(engine)
    if not isinstance(options, dict) or not request.get("output_stem"):
        return
    base = {k: spec[k] for k in ("engine", "path", "level", "candidate_id", "atom_map", "include_evidence") if k in spec}
    # Bound the size and work of an optional replay for a long concatenated log.
    first = max(0, latest - 8)
    review["earlier_segments_omitted"] = first
    review["prior_segments_scope"] = "file_snapshot_only"

    def previous(level: str) -> dict[str, Any]:
        return {
            "operation": "output_summaries", "output_stem": request["output_stem"],
            "parameters": {
                "sources": [{**base, "level": level, "expected_sha256": row["sha256"], "segment_index": i}
                            for i in range(first, latest)],
                "optimization_review": {engine: options}, "detail": "compact",
            },
        }

    review["prior_segments_request"] = previous(base["level"])
    # A failed correlated energy is not an acceptance criterion for a
    # preceding HF/DFT geometry. Offer a separate, explicit geometry review.
    native = {"gaussian": "SCF", "orca": "FINAL"}.get(engine)
    if native and native != base["level"] and "failure_evidence" in row:
        review["prior_optimization"] = {
            "scope": "geometry_review_only_not_requested_energy",
            "requested_level": base["level"], "review_level": native, "request": previous(native),
        }


def _geometry_review(
    rows: list[dict[str, Any]],
    engine: str,
    options: dict[str, Any],
    geometries: dict[str, bytes],
) -> dict[str, Any]:
    """First representative in the user's order, not a choice of energy or degeneracy."""
    from chem_compute_core.molecular_candidates import candidates

    ready = {}
    excluded = []
    for output, row in enumerate(rows, 1):
        if row.get("engine") != engine:
            continue
        if row["optimization"]["status"] == "ready":
            ready[output] = row["optimization"]
        else:
            excluded.append(output)
    result: dict[str, Any] = {"status": "blocked", "excluded_outputs": excluded}
    policy = options["geometry_review"]
    if (
        not isinstance(policy, dict)
        or "rmsd_angstrom" not in policy
        or policy.keys() - {"rmsd_angstrom", "symmetry_aware"}
    ):
        return {**result, "reason": "explicit_optimization_rmsd_policy_required"}
    if not ready:
        return {**result, "reason": "no_reviewed_optimizations"}
    if len({item["optimization_route"] for item in ready.values()}) != 1:
        return {**result, "reason": "same_optimization_route_required"}

    outputs = list(ready)
    xyz = b"".join(geometries[item["candidate_id"]] for item in ready.values())
    parameters = {key: options[key] for key in ("smiles", "charge", "multiplicity")}
    matches = []
    leaders = []
    try:
        for number, candidate in zip(
            outputs, candidates(xyz, {**parameters, **policy}), strict=True
        ):
            if candidate["candidate_id"] != ready[number]["candidate_id"]:
                raise ValueError("optimization_summary_geometry_mismatch")
            leader = outputs[candidate.get("duplicate_of_frame_index", candidate["frame_index"])]
            if leader == number:
                leaders.append(number)
            matches.append(
                {
                    "output": number,
                    "representative_output": leader,
                    "rmsd_to_representative_angstrom": candidate.get("rmsd_angstrom", 0.0),
                    "matching_atom_map": candidate.get("duplicate_atom_map", candidate["atom_map"]),
                }
            )
    except (ValueError, TypeError, OverflowError) as exc:
        return {**result, "reason": str(exc)}
    return {
        "status": "partial" if excluded else "complete",
        "selection_rule": "first_ready_in_source_order",
        "excluded_outputs": excluded,
        "representative_outputs": leaders,
        "matches": matches,
        "rmsd_threshold_angstrom": policy["rmsd_angstrom"],
        "symmetry_aware": policy.get("symmetry_aware", False),
    }


def _qst2_pair(review, frames, graphs, policy):
    """Review the declared edits in reactant order; never pick a symmetry-related H silently."""
    from itertools import islice

    import networkx as nx
    import numpy as np
    from ase.build.rotate import rotation_matrix_from_points
    from ase.data import chemical_symbols

    (z, left), (other, right) = frames
    if set(policy) - {"broken_bonds", "formed_bonds", "product_atom_mapping"}:
        raise ValueError("unexpected_qst2_option")
    expected = graphs[0].copy()
    changes = {}
    for key in ("broken_bonds", "formed_bonds"):
        edges = policy.get(key)
        if (not isinstance(edges, list) or any(
            not isinstance(edge, list) or len(edge) != 2 or edge[0] == edge[1]
            or any(type(i) is not int or not 0 <= i < len(z) for i in edge) for edge in edges
        )):
            raise ValueError("declare_broken_and_formed_bonds_in_zero_based_reactant_order")
        changes[key] = [sorted(edge) for edge in edges]
        for i, j in edges:
            if key == "broken_bonds" and expected.has_edge(i, j):
                expected.remove_edge(i, j)
            elif key == "formed_bonds" and not graphs[0].has_edge(i, j) and not expected.has_edge(i, j):
                expected.add_edge(i, j)
            else:
                raise ValueError("qst2_edits_conflict_with_reactant")
    if not any(changes.values()):
        raise ValueError("explicit_connectivity_change_required")
    order = policy.get("product_atom_mapping")
    if order is None:
        maps = nx.vf2pp_all_isomorphisms(expected, graphs[1], node_label="element")
        choices = [[m[i] for i in range(len(z))] for m in islice(maps, 5)]
        if not choices:
            raise ValueError("no_mapping_consistent_with_declared_bond_changes")
        return dict(review, status="review_mapping", possible_product_atom_mappings=choices[:4],
                    truncated=len(choices) > 4, next_action="verify_atom_identities_then_supply_product_atom_mapping")
    if (not isinstance(order, list) or any(type(i) is not int for i in order)
            or sorted(order) != list(range(len(z))) or [other[i] for i in order] != z):
        raise ValueError("qst_atom_map_mismatch")
    if (expected.number_of_edges() != graphs[1].number_of_edges()
            or any(not graphs[1].has_edge(order[i], order[j]) for i, j in expected.edges)):
        raise ValueError("qst2_mapping_conflicts_with_declared_bond_changes")

    heavy = [i for i, num in enumerate(z) if num != 1]
    a, b = np.asarray(left)[heavy], np.asarray(right)[order][heavy]
    if len(heavy) < 3 or any(np.linalg.matrix_rank(x - x.mean(axis=0), tol=1e-6) < 2 for x in (a, b)):
        raise ValueError("qst2_noncollinear_heavy_anchors_required")
    rot = rotation_matrix_from_points((b-b.mean(axis=0)).T, (a-a.mean(axis=0)).T)
    aligned = (np.asarray(right) - b.mean(axis=0)) @ rot.T + a.mean(axis=0)

    def block(numbers, xyz):
        return "\n".join(f"{chemical_symbols[num]} {x:.10f} {y:.10f} {z:.10f}"
                         for num, (x, y, z) in zip(numbers, xyz, strict=True))

    charge, mult = review["frames"][0]["state"]
    return dict(review, status="candidate", **changes, alignment_atoms=heavy,
                heavy_rmsd_angstrom=float(np.sqrt(np.mean(np.sum((a-aligned[order][heavy])**2, axis=1)))),
                render_template=dict(server="gaussian", tool="gaussian_render_qst2", arguments=dict(
                    charge=charge, multiplicity=mult, coordinates=block(z, left),
                    sections=[block(other, aligned)], atom_maps=[order])),
                next_action="review_angstrom_endpoints_and_qst2_route_not_path_or_ts_evidence")


def _endpoint_modes(reader, raw, pin, row):
    """Screen the selected post-Opt block, not frequencies from another step."""
    import numpy as np
    from chem_compute_core.molecular_irc import check_minimum_modes

    if not row.get("progress", {}).get("frequency_count"):
        return dict(status="not_seen", next_action="find_matching_frequency_before_preparing_one")
    try:
        stationary = reader(pin["path"], raw, segment_index=pin["segment_index"], irc_role="stationary")
        check_minimum_modes(stationary, np.asarray(stationary["frames"][-1][1]), "endpoint")
        return dict(status="complete_positive", count=len(stationary["frequencies_cm1"]))
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        return dict(status="review_required", reason=str(exc))


def _geometry_role(reader, raw, row, index):
    # ORCA summaries need not contain a convergence flag. Let the native
    # readers validate roles, never the order or filename.
    try:
        return "single_point", reader(row["path"], raw, segment_index=index,
                                      irc_role="single_point", summary_level=row["level"])
    except ValueError as exc:
        if str(exc) != "independent_molecular_single_point_required":
            raise
        return "optimization", reader(row["path"], raw, segment_index=index, irc_role="optimization")


def _geometry_segments(service, rows):
    """Bounded discovery for plain file pairs only; candidates still require a pinned review."""
    segments = []
    for row in rows:
        count = row["progress"]["segment"] + 1
        if count > 16 or row["bytes"] * count > 32 * 1024 * 1024:
            return dict(inventory_limit="select_segment_in_large_output")
        raw, digest = service._source(row["path"])
        if digest != row["sha256"]:
            raise ValueError("reviewed_source_revision_mismatch")
        row["io"] = {**row.get("io", {}), "segment_inventory_bytes": len(raw)}
        reader = service.readers[row["engine"]][1]
        for index in range(count):
            spec = dict(engine=row["engine"], level=row["level"], path=row["path"],
                        expected_sha256=digest, segment_index=index, include_evidence=True)
            entry = dict(source=spec)
            segments.append(entry)
            try:
                summary = reader(row["path"], raw, segment_index=index, summary_level=row["level"])
                entry["route"] = summary.get("route")
                role, record = _geometry_role(reader, raw, row, index)
                segment = record["segment"]
                if segment["segment_count"] != count or segment["segment_index"] != index:
                    raise ValueError("geometry_segment_boundary_mismatch")
                spec["expected_segment_sha256"] = segment["segment_sha256"]
                entry.update(candidate_role=role, state=record["state"])
            except (ValueError, TypeError, IndexError, KeyError, OverflowError) as exc:
                entry["reason"] = str(exc)
    return dict(segment_inventory=segments)


def _single_point_geometry(service, rows, sources):
    """Measure printed geometry only; neither a common electronic model nor a ranking."""
    from chem_compute_core.molecular_irc import verify_thermal_source
    from chem_compute_core.molecular_reactions import _single_point_alignment

    result = dict(status="unresolved", ranking_performed=False, isotope_identity_verified=False,
                  scope="printed_coordinates_only_not_provenance", alignment="proper_rotation_and_translation")
    try:
        # Do not widen a selected segment, task, mapping or pinned source to
        # other jobs in the same file. Preserve all ambiguity for the agent.
        if (all(set(s) <= {"path", "engine", "level", "include_evidence"} for s in sources)
                and all("sha256" in row and "progress" in row for row in rows)
                and any(row["progress"]["segment"] for row in rows)):
            return dict(result, reason="select_geometry_segment_explicitly", **_geometry_segments(service, rows))
        records = {}
        for row in rows:
            pin = row.get("thermal_source")
            if not pin or row["status"] != "available":
                raise ValueError("two_available_geometry_sources_required")
            if pin["segment_index"] and row.get("segment_index") is None:
                raise ValueError("select_geometry_segment_explicitly")
            raw, digest = service._source(pin["path"])
            row["io"] = {**row.get("io", {}), "geometry_review_bytes": len(raw)}
            reader = service.readers[row["engine"]][1]
            role, record = _geometry_role(reader, raw, row, pin["segment_index"])
            if role in records:
                raise ValueError("one_optimization_and_one_single_point_required")
            verify_thermal_source(pin, {**record, "sha256": digest}, role)
            if not record["frames"] or record.get("energy_scope", "molecular") != "molecular":
                raise ValueError("molecular_geometry_required")
            count = len(record["frames"][-1][0])
            order = pin.get("atom_map", list(range(count)))
            if not count or sorted(order) != list(range(count)):
                raise ValueError("review_atom_order")
            result[role] = dict(source=pin, engine=row["engine"], state=record["state"],
                                order="explicit_map" if "atom_map" in pin else "printed", frame_count=len(record["frames"]))
            records[role] = record, order
        opt, order = records["optimization"]
        point, mapping = records["single_point"]
        numbers, xyz = opt["frames"][-1]
        # Quantify the largest discrepancy across all SP orientations. A numeric
        # measurement does not choose an acceptance threshold for the user.
        rmsd = _single_point_alignment(point, mapping, [numbers[i] for i in order],
                                       [xyz[i] for i in order], float("inf"))
        drift = _single_point_alignment(point, list(range(len(numbers))), *point["frames"][0], float("inf"))
        return dict(result, status="measured", max_rmsd_angstrom=rmsd, sp_internal_max_rmsd_angstrom=drift,
                    printed_state_equal=opt["state"] == point["state"], atom_count=len(numbers))
    except (ImportError, OSError, KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
        return dict(result, reason=str(exc))


def _conformer_identity(service, rows, qst2=None):
    """Screen two final Opt frames; never promote graph isomorphism to an energy comparison."""
    from ase.data import chemical_symbols
    from chem_compute_core.molecular_irc import _rmsd, molecular_bonds, verify_thermal_source

    review = dict(status="unresolved", ranking_performed=False, frames=[], bond_scales=[1.15, 1.25])
    try:
        import networkx as nx

        graphs, frames = [], []
        for row in rows:
            pin = row.get("thermal_source")
            if not pin or row["status"] != "available":
                raise ValueError("two_accepted_optimization_sources_required")
            raw, digest = service._source(pin["path"])
            _, reader = service.readers[row["engine"]]
            record = reader(pin["path"], raw, segment_index=pin["segment_index"], irc_role="optimization")
            verify_thermal_source(pin, {**record, "sha256": digest}, "optimization")
            if qst2 is not None and (
                record.get("custom_isotopes") or record.get("geometry_constraints")
                or record.get("energy_scope", "molecular") != "molecular" or "atom_map" in pin
            ):
                raise ValueError("qst2_requires_unconstrained_nonisotopic_native_frames")
            z, xyz = record["frames"][-1]
            if not 2 <= len(z) <= 256:
                raise ValueError("small_molecular_geometry_required")
            bonds, loose = (molecular_bonds(z, xyz, scale) for scale in review["bond_scales"])
            if bonds != loose:
                raise ValueError("distance_sensitive_connectivity")
            graph = nx.Graph()
            graph.add_nodes_from((i, dict(element=chemical_symbols[num])) for i, num in enumerate(z))
            graph.add_edges_from(bonds)
            sites = []
            for i, num in enumerate(z):
                if num != 1:
                    continue
                if graph.degree[i] != 1:
                    raise ValueError("hydrogen_attachment_ambiguous")
                j = next(iter(graph[i]))
                sites.append(dict(hydrogen=i, attached_to=j, element=chemical_symbols[z[j]]))
            review["frames"].append(dict(state=record["state"], hydrogen_sites=sites))
            if qst2 is None:
                review["frames"][-1].update(source=pin, minimum_modes=_endpoint_modes(reader, raw, pin, row))
            else:
                review["frames"][-1].update(atomnos=z, bonds=bonds, coordinates_angstrom=xyz, source=pin)
            graphs.append(graph)
            frames.append((z, xyz))
        a, b = review["frames"]
        if a["state"] != b["state"]:
            raise ValueError("charge_or_multiplicity_changed")
        if sorted(frames[0][0]) != sorted(frames[1][0]):
            raise ValueError("composition_changed")
        if qst2 is not None:
            pair = _qst2_pair(review, frames, graphs, qst2)
            if pair["status"] == "candidate" and rows[0]["engine"] == rows[1]["engine"]:
                # The renderer reorders the product, but the IRC reader reopens
                # its native log. Only the expected graph is in reactant order.
                order = qst2["product_atom_mapping"]
                inverse = {j: i for i, j in enumerate(order)}
                pair["irc_endpoint_template"] = dict(
                    engine=rows[0]["engine"], operation="irc_endpoints", parameters=dict(
                        atomnos=a["atomnos"], charge=a["state"][0], multiplicity=a["state"][1],
                        sources=dict(reactant=dict(a["source"], atom_map=list(range(len(order)))),
                                     product=dict(b["source"], atom_map=order)),
                        expected_bonds=dict(reactant=a["bonds"], product=sorted(
                            sorted([inverse[i], inverse[j]]) for i, j in b["bonds"]
                        )),
                    ),
                )
            return pair
        mapping = nx.vf2pp_isomorphism(*graphs, node_label="element")
        if mapping is not None:
            order = [mapping[i] for i in range(len(mapping))]
            rmsd = _rmsd(*frames[0], [frames[1][1][i] for i in order])
            return dict(review, status="same_connectivity_candidate",
                        possible_left_to_right_map=order, possible_map_rmsd_angstrom=rmsd,
                        # Numerical coincidence under one proper map is evidence;
                        # a large RMSD under that map cannot rule out another symmetry.
                        geometry_screen="coincident_candidate" if rmsd < 1e-6 else "review_symmetry_and_torsions",
                        next_action="check_stereochemistry_isotopes_model_and_symmetry_duplicates_before_ranking")
        heavy = [g.subgraph([i for i in g if g.nodes[i]["element"] != "H"]) for g in graphs]
        same_heavy = nx.vf2pp_is_isomorphic(*heavy, node_label="element")
        return dict(review, status="different_connectivity",
                    reason="hydrogen_attachment_changed" if same_heavy else "heavy_atom_graph_changed",
                    next_action="review_as_separate_species_not_one_conformer_pool")
    except (ImportError, OSError, KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
        return dict(review, reason=str(exc))


def _mixed_model_review(rows):
    """Project only explicit, simple native routes into a read-only Opt review."""
    import re

    # No stripping of additional keywords: solvent, dispersion, SCF, constraints
    # and custom basis settings need the native input, not an invented default.
    methods = r"(HF|B3LYP|PBE0|PBE|BP86)"
    bases = r"(def2-(?:SVP|TZVP|TZVPP|QZVP|QZVPP)|(?:aug-)?cc-pV[DTQ]Z|6-31G\*{0,2}|STO-3G)"
    jobs = r"\s+(Opt(?:\s+Freq)?|Freq)"
    models, sources, settings = {}, [], {}
    for row in rows:
        engine = row["engine"]
        pin = row.get("thermal_source")
        route = row.get("route") or ""
        entry = models[engine] = dict(route=route)
        if not pin or row["status"] != "available" or "task_id" in row:
            entry["reason"] = "review_independent_pinned_output_required"
            continue
        evidence = row.get("evidence", {})
        thermo = evidence.get("thermochemistry", {})
        for key in ("temperature_kelvin", "pressure_atm"):
            if thermo.get(key) is not None:
                entry[key] = thermo[key]
        state = evidence.get("geometry", {}).get("state")
        if isinstance(state, (list, tuple)) and len(state) == 2 and all(type(v) is int for v in state):
            entry.update(charge=state[0], multiplicity=state[1])
        if evidence.get("vibrations", {}).get("frequency_count"):
            entry["printed_frequency_source"] = pin
        pair = (r"#[pnt]?\s*" + methods + "/" + bases if engine == "gaussian" else methods + r"\s+" + bases)
        match = re.fullmatch(pair + jobs, route.strip(), re.I)
        if not match:
            entry["reason"] = "review_full_route_and_native_input"
            continue
        method, basis, job = match.groups()
        entry.update(method=method, basis=basis)
        converged = row.get("optimization_converged", row.get("progress", {}).get("optimization_converged"))
        if not job.lower().startswith("opt") or converged is not True:
            entry["reason"] = "locate_converged_optimization_first"
            continue
        if "charge" not in entry:
            entry["reason"] = "printed_state_required"
            continue
        settings[engine] = dict(charge=state[0], multiplicity=state[1],
                                electronic_model=dict(method=method, basis=basis))
        sources.append(dict(pin, engine=engine, level=row["level"], include_evidence=True))
        resources = ["memory", "nprocshared"] if engine == "gaussian" else ["nprocs", "maxcore_mb"]
        entry["required_for_review"] = ["output_stem", "smiles", "electronic_model.environment", *resources]
    a, b = models.values()
    keys = ("method", "basis", "charge", "multiplicity", "temperature_kelvin", "pressure_atm")
    review = dict(
        printed=models, target_selected=False, ranking_performed=False,
        differing_fields=[k for k in keys if k in a and k in b and str(a[k]).casefold() != str(b[k]).casefold()],
        unconfirmed_fields=[k for k in keys if k not in a or k not in b] + ["environment", "standard_state"],
    )
    if sources:
        review["optimization_review_template"] = dict(operation="output_summaries", parameters=dict(
            sources=sources, optimization_review=settings, include_thermal_sources=True, detail="compact",
        ))
    return review


def _optimization_comparisons(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare only complete batches, with one declared molecule/model per engine."""
    from chem_compute_core.molecular_analysis import finite
    from chem_compute_core.molecular_cycles import KJ_PER_HARTREE

    sizes: dict[str, int] = {}
    eligible: dict[int, dict[str, Any]] = {}
    references: dict[str, int] = {}
    first: dict[tuple[str, str], int] = {}
    levels = {"gaussian": "SCF", "orca": "FINAL"}
    for output, row in enumerate(rows, 1):
        engine = row.get("engine")
        if (row["optimization"]["status"] != "ready" or not engine or row["level"] != levels.get(engine)
                or not finite(row.get("energy_hartree"))):
            continue
        sizes[engine] = sizes.get(engine, 0) + 1
        eligible[output] = row
        if engine not in references or row["energy_hartree"] < eligible[references[engine]]["energy_hartree"]:
            references[engine] = output
    comparisons = []
    for output, row in eligible.items():
        engine = row["engine"]
        if sizes[engine] < 2:
            continue
        reference = references[engine]
        same = first.setdefault((engine, row["optimization"]["candidate_id"]), output)
        delta = row["energy_hartree"] - eligible[reference]["energy_hartree"]
        comparisons.append({
            "output": output, "reference_output": reference,
            "relative_electronic_kj_mol": delta * KJ_PER_HARTREE,
            **({"same_geometry_as_output": same} if same != output else {}),
        })
    return comparisons


FollowupWriter = Callable[[str, bytes], dict[str, Any]]


@contextmanager
def staged_followup_outputs(
    service: Any, *, purpose: str = "optimization_followup", receipts: list[dict[str, Any]] | None = None,
) -> Iterator[FollowupWriter]:
    # Detect pre-existing conflicts across the whole selection. The normal
    # revision-aware writer still checks each file against concurrent changes.
    pending: dict[str, tuple[bytes, dict[str, Any]]] = {}

    def reserve(path: str, contents: bytes) -> dict[str, Any]:
        if path in pending:
            raise ValueError(f"duplicate_{purpose}_path")
        try:
            existing = service.files.get(path, content=False)
        except ProjectFileError as exc:
            if exc.status_code != 404:
                raise
        else:
            if existing.get("hash") != hashlib.sha256(contents).hexdigest():
                raise ValueError(f"{purpose}_path_conflict:{path}")
        receipt: dict[str, Any] = {}
        pending[path] = (contents, receipt)
        return receipt

    yield reserve
    for path, (contents, receipt) in pending.items():
        receipt.update(service._binary(path, contents))
        if receipts is not None:
            receipts.append(receipt)


def representative_selections(summary: dict[str, Any], digest: str) -> dict[str, Any]:
    """Recreate selectable output numbers, never a saved command or destination."""
    groups = summary.get("geometry_review")
    rows = summary.get("rows")
    if not isinstance(groups, dict) or not isinstance(rows, list):
        return {}
    selections = {}
    for engine, group in groups.items():
        if (engine not in ("gaussian", "orca") or not isinstance(group, dict)
                or group.get("status") not in ("complete", "partial")):
            continue
        outputs = group.get("representative_outputs")
        if (isinstance(outputs, list) and outputs
                and all(type(i) is int and 1 <= i <= len(rows) for i in outputs)
                and len(set(outputs)) == len(outputs)):
            selections[engine] = {"outputs": outputs, "expected_sha256": digest}
    return selections


def selected_followups(service: Any, request: dict[str, Any], reserve: FollowupWriter) -> dict[str, Any]:
    """Recheck every selected output from a saved review before writing the first deck."""
    from chem_compute_core.molecular_followup import save_followup, validated_followup

    params = request["parameters"]
    selection = params["optimization_selection"]
    point_only = params.get("followup_kind") == "single_point"
    allowed = {"optimization_selection", "followup_kind", "single_point_model"} if point_only else {"optimization_selection"}
    if (params.keys() - allowed or not isinstance(selection, dict)
            or set(selection) != {"outputs", "expected_sha256"} or "segment_index" in request or "task_id" in request):
        raise ValueError("explicit_optimization_summary_selection_required")
    raw, digest = service._source(request["source_path"])
    if digest != selection["expected_sha256"]:
        raise ValueError("optimization_summary_revision_mismatch")
    summary = json.loads(raw)
    if not isinstance(summary, dict) or summary.get("schema_version") != "molecular.summary.v1":
        raise ValueError("molecular_summary_required")
    rows, outputs = summary["rows"], selection["outputs"]
    if (not isinstance(outputs, list) or not outputs
            or any(type(i) is not int or not 1 <= i <= len(rows) for i in outputs)
            or len(set(outputs)) != len(outputs)):
        raise ValueError("distinct_one_based_review_outputs_required")
    engine = request["engine"]
    version, reader = service.readers[engine]
    staged = []
    seen: set[str] = set()
    for output in outputs:
        entry = rows[output - 1]
        review = entry.get("optimization") or {}
        if entry.get("engine") != engine or entry.get("status") != "available" or review.get("status") != "ready":
            raise ValueError(f"output_{output}_not_ready_for_{engine}_followup")
        proposal = review["followup_request"]
        options = proposal["parameters"]
        if point_only:
            if options.get("followup_kind") not in (None, "single_point"):
                raise ValueError("incompatible_saved_followup_kind")
            options = _completion_settings(options, params.get("single_point_model", True))
            options = {**options, "followup_kind": "single_point"}
        pin = options["optimization_source"]
        if (proposal["engine"] != engine or pin["path"] != entry["path"] or pin["segment_index"] != entry["segment"]
                or pin["expected_sha256"] != entry["sha256"]
                or pin["expected_segment_sha256"] != entry["reviewed_segment"]["sha256"]
                or pin.get("candidate_id") != entry.get("echoed_candidate_id")):
            raise ValueError("optimization_summary_source_mismatch")
        if "task_id" in entry:
            source = _summary_task_source(service, {**pin, "task_id": entry["task_id"], "engine": engine})
            if any(source.get(k) != entry.get(k) for k in ("task_analysis_id", "calculation_id")):
                raise ValueError("task_analysis_identity_mismatch")
        # Do not execute a saved tool call or trust its output destination.
        job = {"engine": engine, "output_stem": request["output_stem"], "parameters": options}
        candidate, inputs = validated_followup(job, service._source, reader)
        if candidate["candidate_id"] != review["candidate_id"]:
            raise ValueError("optimization_summary_geometry_mismatch")
        if candidate["candidate_id"] in seen:
            raise ValueError("duplicate_optimized_geometry_selected")
        seen.add(candidate["candidate_id"])
        candidate.update(output=output, optimization_source=pin)
        if "task_id" in entry:
            for field in ("task_id", "task_analysis_id", "calculation_id"):
                if entry.get(field):
                    candidate["optimization_" + field] = entry[field]
        staged.append((job, candidate, inputs))
    for job, candidate, inputs in staged:
        save_followup(job, candidate, inputs, reserve)
    return {"status": "ok", "result": {
        "status": "complete", "engine": engine, "source_path": request["source_path"],
        "source_sha256": digest, "reader": version, "candidates": [item[1] for item in staged],
        "scientifically_qualified": False,
    }}




def frequency_upgrade_template(path: str, digest: str) -> dict[str, Any]:
    """Model and resources for new jobs are choices; never copy them from an untrusted document."""
    return {"operation": "output_summaries", "parameters": {
        "sources": [], "include_thermal_sources": True,
        "followup_review": {"frequency_summary": {"path": path, "expected_sha256": digest}},
    }}


def _parent_order(
    parent: dict[str, Any], frequency: dict[str, Any], count: int, *, reopen: bool,
) -> dict[str, Any]:
    """Compose explicit deck → file maps; thermal references index the parent in frequency order."""
    if "atom_map" not in frequency:
        return parent
    direct = list(range(count))
    freq = frequency["atom_map"]
    source = parent.get("atom_map", direct)
    for order in (freq, source):
        if (not isinstance(order, list) or any(type(i) is not int for i in order)
                or sorted(order) != direct):
            raise ValueError("followup_atom_map_not_bijective")
    if freq == direct:
        return parent
    if reopen:
        # In the linked thermal record, source[freq[i]] is the original
        # optimization row for graph site i. Restore it for deck regeneration.
        return {**parent, "atom_map": [source[j] for j in freq]}
    mapped = direct.copy()
    for i, j in enumerate(freq):
        mapped[j] = source[i]
    return {**parent, "atom_map": mapped}


def _frequency_plan(service: Any, policy: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reopen a frequency-only review without inventing old input files or their digests."""
    pin = policy["frequency_summary"]
    if (not isinstance(pin, dict) or set(pin) != {"path", "expected_sha256"}
            or set(policy) != {"frequency_summary", "single_point_completion", "resources", "max_rmsd_angstrom"}
            or not isinstance(policy["single_point_completion"], dict)):
        raise ValueError("frequency_summary_requires_model_resources_and_rmsd_limit")
    raw, digest = service._source(pin["path"])
    if digest != pin["expected_sha256"]:
        raise ValueError("frequency_summary_revision_mismatch")
    document = json.loads(raw)
    links = document.get("followup_review") if isinstance(document, dict) else None
    if (not isinstance(links, dict) or document.get("schema_version") != "molecular.summary.v1"
            or links.get("status") != "linked"
            or "single_point_model" in links or not ensemble_templates(links, {"path": pin["path"], "sha256": digest})):
        raise ValueError("linked_frequency_only_summary_required")
    engine = links["engine"]
    required = {"gaussian": {"memory", "nprocshared"}, "orca": {"maxcore_mb", "nprocs"}}
    resources = policy["resources"]
    if not isinstance(resources, dict) or set(resources) != required[engine]:
        raise ValueError("explicit_followup_resources_required")
    molecule = links["molecule"]
    low = dict(links["electronic_model"])
    common = {**resources, **{k: molecule[k] for k in ("smiles", "charge", "multiplicity")}}
    if "spin_tolerance" in low:
        common["spin_tolerance"] = low.pop("spin_tolerance")
    common["electronic_model"] = low
    level = "SCF" if engine == "gaussian" else "FINAL"
    task_keys = ("task_id", "task_analysis_id", "calculation_id")
    source_keys = {"path", "segment_index", "expected_sha256", "expected_segment_sha256", "candidate_id", "atom_map"}
    planned: list[dict[str, Any]] = []
    frequencies: dict[int, dict[str, Any]] = {}
    weights: dict[str, int] = {}
    rows = document.get("rows")
    if (not isinstance(rows, list) or not rows or not isinstance(links.get("matches"), list)
            or not isinstance(links.get("conformers"), list)
            or not len(rows) == len(links["conformers"]) == len(links["matches"])):
        raise ValueError("complete_frequency_inventory_required")
    for member, match in zip(links["conformers"], links["matches"], strict=True):
        output = match["outputs"]["frequency"]
        if type(output) is not int or not 1 <= output <= len(rows) or output in frequencies:
            raise ValueError("frequency_summary_output_mismatch")
        row = rows[output - 1]
        title = member["candidate_id"]
        reference = row.get("thermal_source")
        required_pins = ("path", "expected_sha256", "expected_segment_sha256")
        for role, ref in (("frequency", reference), ("optimization", member.get("optimization"))):
            if (not isinstance(ref, dict) or type(ref.get("segment_index")) is not int
                    or not all(ref.get(k) for k in required_pins)):
                raise ValueError(f"pinned_{role}_path_segment_and_digests_required")
        if (not isinstance(reference, dict) or row.get("path") != reference["path"]
                or row.get("segment") != reference["segment_index"]
                or row.get("sha256") != reference["expected_sha256"]
                or row.get("reviewed_segment", {}).get("sha256") != reference["expected_segment_sha256"]):
            raise ValueError("frequency_summary_output_mismatch")
        data = {**reference, **{key: row[key] for key in task_keys if row.get(key)}}
        if (row["engine"] != engine or row["status"] != "available" or row["level"] != level
                or row.get("echoed_candidate_id") != title or match["candidate_id"] != title
                or title in weights or reference.keys() - source_keys
                or data != {k: v for k, v in member.items() if k not in ("optimization", "degeneracy")}):
            raise ValueError("frequency_summary_output_mismatch")
        source = {"engine": engine, "level": level, "candidate_id": title}
        parent = member["optimization"]
        opt = {k: parent[k] for k in source_keys if k in parent}
        opt = _parent_order(opt, data, len(molecule["atomnos"]), reopen=True)
        planned.append({
            "candidate_id": title, "followup_parameters": {**common, "optimization_source": opt},
            "review_sources": {"frequency": source}, "archived_frequency": data,
            "optimization_rmsd_limit": parent["max_rmsd_angstrom"],
            **{"optimization_" + key: parent[key] for key in task_keys if key in parent},
        })
        frequencies[output] = {**source, **data}
        weights[title] = member["degeneracy"]
    return {
        "candidates": planned, "degeneracies": weights, "max_rmsd_angstrom": policy["max_rmsd_angstrom"],
        "single_point_completion": policy["single_point_completion"],
    }, [frequencies[i] for i in sorted(frequencies)]


def _completion_settings(settings: dict[str, Any], model: Any) -> dict[str, Any]:
    """Allow a frequency-only plan to acquire one explicit correlated model."""
    if model is True and "single_point_model" in settings:
        return settings
    if (not isinstance(model, dict) or not {"method", "basis", "environment"} <= model.keys()
            or model.keys() - {"method", "basis", "environment", "solvation_model"}
            or settings.get("single_point_model", model) != model):
        raise ValueError("explicit_matching_single_point_model_required")
    return {**settings, "single_point_model": model}


def _unavailable_child(service: Any, output: dict[str, Any]) -> dict[str, Any]:
    """Keep a returned failure inspectable, never treat its claimed title as positive evidence."""
    evidence = {k: output[k] for k in ("task_id", "path", "level", "reason", "engine") if k in output}
    if "path" in output:
        with suppress(ValueError, OSError):
            evidence["observed_sha256"] = service._source(output["path"])[1]
    elif "task_id" in output:
        with suppress(ValueError, OSError, KeyError, TypeError, IndexError):
            resolved = _summary_task_source(service, {"task_id": output["task_id"], "engine": output.get("engine")})
            evidence["observed_sha256"] = resolved["expected_sha256"]
    return evidence


def _review_children(
    service: Any, engine: str, settings: dict[str, Any], member: dict[str, Any], limit: float,
    output: dict[str, Any] | None, *, allow_rejection: bool, combined: bool = False,
    frequency_output: dict[str, Any] | None = None, reviewed_deck: str | None = None,
    target_temperature_k: float | None = None, archived_modes: bool = False,
) -> dict[str, Any]:
    """Check returned fixed-geometry jobs independently of the echoed title."""
    import numpy as np
    from chem_compute_core.molecular_followup import point_level
    from chem_compute_core.molecular_irc import (
        check_minimum_modes,
        check_model,
        check_spin,
        verify_thermal_source,
    )
    from chem_compute_core.molecular_reactions import (
        _bind_frequency,
        _check_paired_graph,
        _population_routes,
        _single_point_alignment,
    )

    reader = service.readers[engine][1]

    def read(ref: dict[str, Any], kind: str) -> dict[str, Any]:
        if "task_id" in ref:
            _summary_task_source(service, {**ref, "engine": engine})
        data, sha = service._source(ref["path"])
        sp = kind == "single_point"
        model = settings["single_point_model" if sp else "electronic_model"]
        extra: dict[str, Any] = {"summary_level": point_level(engine, settings)} if sp else {}
        role = kind
        if kind == "frequency" and engine == "orca" and frequency_output:
            thermal = frequency_output.get("evidence", {}).get("thermochemistry", {})
            temperatures = thermal.get("printed_temperatures_k") or []
            if len(temperatures) > 1:
                role = "frequency_inventory"
        record: dict[str, Any] = reader(
            ref["path"], data, irc_role=role, segment_index=ref["segment_index"], **extra,
        )
        if role == "frequency_inventory" and record["printed_temperatures_k"] != temperatures:
            raise ValueError("followup_temperature_inventory_mismatch")
        record.update(sha256=sha, path=ref["path"], reader=service.readers[engine][0])
        verify_thermal_source(ref, record, kind)
        check_model(record["route"], model)
        if reviewed_deck is not None and kind in {"frequency", "single_point"}:
            marker = "!" if engine == "orca" else "#"
            routes = [line.lstrip("!").casefold().split() for line in reviewed_deck.splitlines()
                      if line.startswith(marker)]
            printed = record["route"].casefold().split()
            if archived_modes and engine == "orca":
                # Restart policy is not a vibrational model. The deck-bound
                # workload audit below still requires an exact route.
                routes = [[w for w in route if w != "noautostart"] for route in routes]
                printed = [w for w in printed if w != "noautostart"]
            if routes != [printed]:
                raise ValueError("followup_route_mismatch")
        check_spin(record, settings.get("spin_tolerance"))
        if not record["frames"]:
            raise ValueError(kind + "_geometry_required")
        return record

    point_only = settings.get("followup_kind") == "single_point"
    if point_only:
        parent = read(member["optimization"], "stationary" if combined else "optimization")
        z, reference = parent["frames"][-1]
        order = member["optimization"].get("atom_map", list(range(len(z))))
        z, reference = [z[i] for i in order], [reference[i] for i in order]
        state = parent["state"]
        if combined:
            check_minimum_modes(parent, np.asarray(reference, dtype=float), "followup")
    else:
        parent = read(member["optimization"], "optimization")
        frequency: dict[str, Any] = {}
        try:
            frequency = read(member, "frequency")
            binding = _bind_frequency(frequency, parent, member["optimization"])
            _population_routes(engine, {"route": frequency["route"], "optimization": binding},
                               compare_dispersion=True)
            z, reference = frequency["frames"][-1]
            if "atom_map" in member:
                # SP maps use graph order, not the raw frequency print order.
                order = member["atom_map"]
                z, reference = [z[i] for i in order], [reference[i] for i in order]
            state = frequency["state"]
            _check_paired_graph(frequency, member.get("atom_map", list(range(len(z)))), settings.get("smiles"), "frequency")
            check_minimum_modes(frequency, np.asarray(reference, dtype=float), "followup")
            if archived_modes:
                from chem_compute_core.molecular_irc import check_isotopes

                masses = frequency.get("isotope_masses_amu")
                if not masses or frequency.get("geometry_constraints"):
                    raise ValueError("unconstrained_frequency_with_printed_masses_required")
                check_isotopes(masses, parent, binding["atom_map"])
        except ValueError as exc:
            if not allow_rejection:
                raise
            rejected: dict[str, Any] = {"status": "frequency_rejected", "reason": str(exc)}
            if "frequencies_cm1" in frequency:
                rejected["imaginary_cm1"] = [v for v in frequency["frequencies_cm1"] if v < 0]
            return rejected
        if reviewed_deck is not None:
            if target_temperature_k is not None:
                from chem_compute_core.molecular_reactions import temperature_inventory

                tables = frequency.get("printed_temperatures_k") or [frequency["temperature"]]
                result = {"status": "retained", "temperature_review": temperature_inventory(
                    frequency, target_temperature_k, tables,
                )}
                if archived_modes:
                    result["max_rmsd_angstrom"] = binding["max_rmsd_angstrom"]
                return result
            return {"status": "retained"}
    if output is None:
        return {"status": "missing", "reason": "missing_single_point_output"}
    evidence = {k: output[k] for k in (
        "task_id", "task_analysis_id", "calculation_id", "path", "level", "segment", "sha256", "energy_hartree",
    ) if k in output}
    if output.get("status") != "available":
        return {**evidence, **_unavailable_child(service, output), "status": "unavailable",
                "reason": output.get("reason", "unavailable_single_point")}
    try:
        ref = member["single_point"]
        point = read(ref, "single_point")
        selection = point["energy_selection"]
        if (selection["segment_index"] != ref["segment_index"]
                or selection["level"] != point_level(engine, settings)
                or point["energy_hartree"] != output["energy_hartree"]):
            raise ValueError("single_point_energy_geometry_segment_mismatch")
        if point["state"] != state:
            raise ValueError("single_point_state_or_atoms_mismatch")
        mapping = ref.get("atom_map", list(range(len(z))))
        distance = _single_point_alignment(point, mapping, z, reference, limit, smiles=settings.get("smiles"))
        return {**evidence, "status": "retained", "rmsd_angstrom": distance, "energy_selection": selection}
    except (ValueError, KeyError, OSError, TypeError, IndexError, OverflowError) as exc:
        if not allow_rejection:
            raise
        return {**evidence, "status": "rejected", "reason": str(exc)}


def single_point_selection(links: dict[str, Any], digest: str) -> dict[str, Any]:
    """Offer only the one-based frequency output numbers, never a saved command."""
    items = links.get("single_point_inventory")
    if not isinstance(items, list) or links.get("status") != "partial":
        return {}
    return {"expected_sha256": digest, "frequency_outputs": [
        item["frequency_output"] for item in items if isinstance(item, dict)
        and item.get("status") in ("unavailable", "missing", "rejected")
        and type(item.get("frequency_output")) is int
    ]}


def selected_single_points(service: Any, request: dict[str, Any], reserve: FollowupWriter) -> dict[str, Any]:
    """Reopen the review and stage only explicitly selected unresolved SP inputs."""
    from chem_compute_core.molecular_followup import save_followup, validated_followup

    options = request["parameters"]
    selection = options["single_point_selection"]
    if (set(options) != {"single_point_selection"} or not isinstance(selection, dict)
            or set(selection) != {"expected_sha256", "frequency_outputs"}
            or "segment_index" in request or "task_id" in request):
        raise ValueError("explicit_single_point_completion_selection_required")
    raw, digest = service._source(request["source_path"])
    if digest != selection["expected_sha256"]:
        raise ValueError("single_point_summary_revision_mismatch")
    summary = json.loads(raw)
    engine = request["engine"]
    links = summary["followup_review"]
    if (summary["schema_version"] != "molecular.summary.v1" or links["status"] != "partial"
            or engine != links["engine"]):
        raise ValueError("partial_single_point_review_required")
    policy = links["completion_policy"]
    checked = _link_followups(service, summary["rows"], policy)
    if checked != links:
        raise ValueError("single_point_inventory_changed_review_again")
    allowed = single_point_selection(checked, digest)["frequency_outputs"]
    selected = selection["frequency_outputs"]
    if (not isinstance(selected, list) or not selected or any(type(i) is not int or i not in allowed for i in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("distinct_unresolved_frequency_outputs_required")
    candidates = []
    plan = _frequency_plan(service, policy)[0] if "frequency_summary" in policy else policy
    for item, slot in zip(plan["candidates"], checked["single_point_inventory"], strict=True):
        if slot["frequency_output"] not in selected:
            continue
        settings = _completion_settings(item["followup_parameters"], policy["single_point_completion"])
        job = {"engine": engine, "output_stem": request["output_stem"], "parameters": settings}
        candidate, inputs = validated_followup(job, service._source, service.readers[engine][1])
        if candidate["candidate_id"] != slot["candidate_id"]:
            raise ValueError("optimization_summary_geometry_mismatch")
        save_followup(job, candidate, {"single_point": inputs["single_point"]}, reserve)
        candidate.update(frequency_output=slot["frequency_output"], previous_status=slot["status"])
        candidates.append(candidate)
    return {"status": "ok", "result": {
        "status": "prepared", "engine": engine, "source_path": request["source_path"], "source_sha256": digest,
        "candidates": candidates, "unselected_frequency_outputs": [i for i in allowed if i not in selected],
        "resume_template": {"operation": "output_summaries", "parameters": {
            "include_thermal_sources": True, "followup_review": policy, "sources": checked["retained_sources"],
        }},
        "scientifically_qualified": False,
    }}


def _link_followups(service: Any, rows: list[dict[str, Any]], policy: Any) -> dict[str, Any]:
    """Bind all requested child sources, never infer their roles from file order."""
    from chem_compute_core.molecular_analysis import finite
    from chem_compute_core.molecular_followup import child_sources, validated_followup

    original = policy
    archived = isinstance(policy, dict) and "frequency_summary" in policy
    if archived:
        policy, _ = _frequency_plan(service, policy)
    completion = isinstance(policy, dict) and "single_point_completion" in policy
    combined = (isinstance(policy, dict) and policy.get("use_optimization_frequencies") is True
                and set(policy) == {"candidates", "degeneracies", "max_rmsd_angstrom", "use_optimization_frequencies"})
    electronic_only = isinstance(policy, dict) and set(policy) == {"candidates", "max_rmsd_angstrom"}
    point_only = electronic_only or combined
    if not point_only and (not isinstance(policy, dict)
            or set(policy) - {"single_point_completion"} != {"candidates", "degeneracies", "max_rmsd_angstrom"}):
        raise ValueError("explicit_followup_review_required")
    planned = policy["candidates"]
    if not isinstance(planned, list) or not planned:
        raise ValueError("generated_followups_required")
    if any(not isinstance(item, dict) or not isinstance(item.get("followup_parameters"), dict)
           for item in planned):
        raise ValueError("generated_followups_required")
    if not electronic_only and any("single_point_approximation" in item["followup_parameters"] for item in planned):
        raise ValueError("solvent_on_gas_geometry_electronic_only")
    if any(item["followup_parameters"].get("followup_kind") == "nmr" for item in planned):
        raise ValueError("frequency_followups_required_for_thermochemistry")
    keys = [item["candidate_id"] for item in planned]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate_optimized_geometry_selected")
    if any((item["followup_parameters"].get("followup_kind") == "single_point") != point_only for item in planned):
        raise ValueError("single_point_only_review_without_degeneracies_required" if not point_only
                         else "explicit_followup_review_required")
    weights = policy.get("degeneracies", {})
    if not electronic_only and (not isinstance(weights, dict) or set(weights) != set(keys)
            or any(type(n) is not int or n < 1 for n in weights.values())):
        raise ValueError("explicit_candidate_degeneracies_required")
    limit = policy["max_rmsd_angstrom"]
    if not finite(limit) or limit <= 0:
        raise ValueError("positive_optimization_frequency_rmsd_limit_required")

    children = {}
    unassigned = []
    if completion:
        first = planned[0]
        target_engine = first["review_sources"]["frequency"]["engine"]
        high = _completion_settings(first["followup_parameters"], policy["single_point_completion"])
        target_level = high["single_point_model"]["method"]
    for i, row in enumerate(rows, 1):
        if row.get("status") != "available" or "thermal_source" not in row:
            if (completion and row.get("status") == "blocked" and row.get("level") == target_level
                    and row.get("engine", target_engine) == target_engine):
                if "candidate_id" not in row:
                    unassigned.append({"output": i, **_unavailable_child(service, row)})
                    continue
                failed = (target_engine, row["candidate_id"], row["level"])
                if failed in children:
                    raise ValueError("ambiguous_followup_output")
                children[failed] = (i, row)
                continue
            raise ValueError(f"output_{i}_not_available_for_followup")
        title = row.get("echoed_candidate_id")
        # An explicit expected title was already enforced in projection.
        # For an unordered collection require the actual printed title and
        # match only against the regenerated candidate identities below.
        if not title or row["thermal_source"].get("candidate_id") != title:
            raise ValueError(f"output_{i}_requires_followup_title")
        key = (row["engine"], title, row["level"])
        if key in children:
            raise ValueError("ambiguous_followup_output")
        children[key] = (i, row)

    conformers = []
    matches = []
    models: set[str] = set()
    inventory = []
    retained = []
    for item in planned:
        title = item["candidate_id"]
        settings = item["followup_parameters"]
        original_roles = {"frequency", "single_point"} if "single_point_model" in settings else {"frequency"}
        if completion:
            settings = _completion_settings(settings, policy["single_point_completion"])
        if point_only:
            original_roles = {"single_point"}
        engine = item["review_sources"]["single_point" if point_only else "frequency"]["engine"]
        # Do not trust saved child paths or execute a supplied operation.
        job = {"engine": engine, "parameters": settings, "output_stem": "review"}
        candidate, inputs = validated_followup(job, service._source, service.readers[engine][1])
        if (candidate["candidate_id"] != title
                or item.get("optimization_source", settings["optimization_source"]) != settings["optimization_source"]):
            raise ValueError("optimization_summary_geometry_mismatch")
        molecule = {
            "smiles": settings["smiles"], "role": "minimum", "atomnos": candidate["atomnos"],
            "charge": candidate["charge"], "multiplicity": candidate["multiplicity"],
        }
        models.add(identity([engine, molecule, settings.get("spin_tolerance"),
                             settings["electronic_model"], settings.get("single_point_model")]))
        if len(models) > 1:
            raise ValueError("followup_review_requires_one_molecule_and_model")
        expected = child_sources(engine, title, inputs, settings)
        if ((not archived and original_roles != set(item["artifacts"]))
                or item["review_sources"] != {key: expected[key] for key in original_roles}):
            raise ValueError("followup_input_roles_mismatch")
        paired = {}
        indices = {}
        point_output = None
        for role, deck in inputs.items():
            if (not archived and role in original_roles
                    and hashlib.sha256(deck.encode()).hexdigest() != item["artifacts"][role]["sha256"]):
                raise ValueError("followup_input_revision_mismatch")
            matched = children.pop((engine, title, expected[role]["level"]), None)
            if matched is None:
                if completion and role == "single_point":
                    continue
                raise ValueError("missing_followup_output")
            index, row = matched
            if role == "single_point":
                point_output = row
                if completion and row.get("status") == "blocked":
                    indices[role] = index
                    continue
            elif row.get("status") != "available":
                raise ValueError(f"output_{index}_not_available_for_followup")
            if role == "frequency" and not row.get("evidence", {}).get("vibrations", {}).get("frequency_count"):
                raise ValueError("followup_frequency_evidence_missing")
            task = {key: row[key] for key in ("task_id", "task_analysis_id", "calculation_id") if row.get(key)}
            paired[role] = {**row["thermal_source"], **task}
            indices[role] = index
        if archived and paired["frequency"] != item["archived_frequency"]:
            raise ValueError("frequency_summary_output_mismatch")
        parent = settings["optimization_source"]
        binding = {
            key: item["optimization_" + key]
            for key in ("task_id", "task_analysis_id", "calculation_id") if "optimization_" + key in item
        }
        if binding:
            if "task_id" not in binding:
                raise ValueError("task_analysis_identity_mismatch")
            parent = _summary_task_source(service, {**parent, "engine": engine, **binding})
            # A local analysis import may have no calculation ID. Do not turn
            # its absent optional identity into an explicit null assertion.
            parent = {k: v for k, v in parent.items() if v is not None}
        if point_only:
            member = {"candidate_id": title, "optimization": parent, "single_point": paired["single_point"]}
            if combined:
                member["degeneracy"] = weights[title]
            check = _review_children(service, engine, settings, member, limit, point_output,
                                     allow_rejection=False, combined=combined,
                                     reviewed_deck=inputs["single_point"] if "single_point_approximation" in settings else None)
            inventory.append({"candidate_id": title, "single_point_output": indices["single_point"],
                              "max_rmsd_angstrom": limit, **check})
            conformers.append(member)
            matches.append({"candidate_id": title, "outputs": indices})
            continue
        parent = _parent_order(parent, paired["frequency"], len(candidate["atomnos"]), reopen=False)
        member = {
            **paired["frequency"], "degeneracy": weights[title],
            "optimization": {**parent, "max_rmsd_angstrom": item["optimization_rmsd_limit"] if archived else limit},
        }
        if "single_point" in paired:
            member["single_point"] = paired["single_point"]
        freq_row = rows[indices["frequency"] - 1]
        status = _review_children(service, engine, settings, member, limit, point_output,
                                  allow_rejection=completion, frequency_output=freq_row)
        if completion:
            inventory.append({
                "frequency_level": freq_row["level"], "frequency_segment": freq_row["segment"],
                "frequency_energy_hartree": freq_row.get("energy_hartree"),
                "candidate_id": title, "frequency_output": indices["frequency"],
                "frequency_path": member["path"], "frequency_sha256": member["expected_sha256"],
                "single_point_output": indices.get("single_point"), "max_rmsd_angstrom": limit, **status,
            })
            for role, pin in paired.items():
                if status["status"] == "frequency_rejected":
                    continue
                if (role == "single_point" and status["status"] == "retained") or (role == "frequency" and not archived):
                    retained.append({**expected[role], **pin})
        conformers.append(member)
        matches.append({"candidate_id": title, "outputs": indices})
    if children:
        raise ValueError("unexpected_followup_output")
    if completion and any(slot["status"] != "retained" for slot in inventory):
        return {
            "status": "blocked" if all(s["status"] == "frequency_rejected" for s in inventory) else "partial",
            "engine": engine,
            "reason": ("frequency_review_required" if any(s["status"] == "frequency_rejected" for s in inventory)
                       else "single_points_incomplete"),
            "single_point_inventory": inventory, "completion_policy": original, "retained_sources": retained,
            "unassigned_failed_outputs": unassigned, "scientifically_qualified": False,
        }
    if unassigned:
        raise ValueError("unexpected_unassigned_failed_output")
    # Reuse just the verified model fields, not arbitrary request keys.
    levels = {
        name: {k: settings[name][k] for k in ("method", "basis", "environment", "solvation_model")
               if k in settings[name]}
        for name in ("electronic_model", "single_point_model") if name in settings
    }
    if "spin_tolerance" in settings:
        levels["electronic_model"]["spin_tolerance"] = settings["spin_tolerance"]
    if electronic_only:
        molecule.pop("role")
    return {"status": "linked", "engine": engine, "matches": matches, "conformers": conformers,
            "molecule": molecule, **levels, "scientifically_qualified": False,
            **({"single_point_inventory": inventory} if completion or point_only else {}),
            **({"scope": "electronic_energy_only_not_thermochemistry"} if electronic_only else {}),
            **({"scope": "combined_optimization_frequency"} if combined else {}),
            **({"frequency_summary": original["frequency_summary"]} if archived else {})}


def ensemble_templates(links: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
    """A choice of inputs, not computed results or default physical conditions."""
    # load() also reads user-edited JSON. Never copy arbitrary options into
    # a proposed analysis request, or interpret a document as a saved command.
    fields = {"method", "basis", "environment"}
    if (links.get("engine") not in ("gaussian", "orca")
            or not isinstance(links.get("molecule"), dict)
            or set(links["molecule"]) != {"smiles", "role", "atomnos", "charge", "multiplicity"}
            or links["molecule"]["role"] != "minimum"):
        return {}
    for key in ("electronic_model", "single_point_model"):
        if key == "single_point_model" and key not in links:
            continue
        level = links.get(key)
        if (not isinstance(level, dict) or not fields <= level.keys()
                or level.keys() - fields - {"solvation_model", "spin_tolerance"}):
            return {}
    templates = {}
    for name in ("thermal", "corrected"):
        corrected = name == "corrected"
        if corrected and "single_point_model" not in links:
            continue
        selector = {"path": receipt["path"], "expected_sha256": receipt["sha256"], "use_single_point": corrected}
        species = {**links["molecule"], "followup_summary": selector}
        parameters = {**links["electronic_model"], "ensemble_only": True, "species": {"molecule": species}}
        if corrected:
            parameters["single_point_model"] = links["single_point_model"]
        templates[name] = {"engine": links["engine"], "parameters": parameters}
    return templates


def ensemble_actions(document: dict[str, Any], path: str, digest: str) -> list[dict[str, Any]]:
    """Carry a saved selection into the existing scene and spectrum tools."""
    multi = document.get("schema_version") == "molecular.cycles.v1"
    runs = document.get("runs") if multi else [document]
    actions: list[dict[str, Any]] = []
    if not isinstance(runs, list):
        return actions
    for case in runs:
        if not isinstance(case, dict) or case.get("schema_version") != "molecular.reaction.v1":
            continue
        conditions, groups = case.get("conditions"), case.get("ensembles")
        if (not isinstance(conditions, dict) or not isinstance(groups, dict)
                or conditions.get("ensemble_only") is not True or (multi and "id" not in case)):
            continue
        for name, group in groups.items():
            if not isinstance(group, dict) or group.get("status") != "complete":
                continue
            selected = {"case_id": case["id"]} if multi else {}
            donor = {"case_ids": [case["id"]], "spectral_case_id": case["id"]} if multi else {}
            actions.append({
                **selected, "species": name, "temperature_k": conditions.get("temperature_k"),
                "scene_request": {
                    "operation": "scene", "path": path,
                    "parameters": {"expected_sha256": digest, "species": name, **selected},
                },
                # Width, observable, and any Raman settings are user choices.
                "spectra_template": {
                    "operation": "spectra_batch",
                    "parameters": {"ensemble": {
                        "reaction_path": path, "reaction_sha256": digest, "species": name, **donor,
                    }},
                },
            })
    return actions


def _mode_document(service: Any, spec: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """Only a pinned ORCA Hessian can supply missing vectors from a separate file."""
    from chem_compute_core.molecular_reactions import _paired_hess

    path, engine, segment = row["path"], row["engine"], row["segment"]
    companion = spec.get("mode_source")
    try:
        document = service.execute(dict(
            operation="import", engine=engine, source_path=path, segment_index=segment,
        ))["document"]
        if document["source"]["sha256"] != row["sha256"]:
            raise ValueError("reviewed_source_revision_mismatch")
        if companion is None:
            return dict(document)
        if document["data"].get("vibdisps"):
            raise ValueError("review_printed_modes_before_using_companion")
    except ValueError as exc:
        if companion is None or not str(exc).startswith("orca_scientific_data_unavailable:"):
            raise
        if service._source(path)[1] != row["sha256"]:
            raise ValueError("reviewed_source_revision_mismatch") from exc
    if (engine != "orca" or row["level"] != "FINAL" or not isinstance(companion, dict)
            or set(companion) != {"path", "expected_sha256"} or not companion["path"].lower().endswith(".hess")):
        raise ValueError("pinned_orca_hess_displacements_required")
    hess = service.execute(dict(
        operation="import", engine=engine, source_path=companion["path"], segment_index=0,
    ))["document"]
    if hess["source"]["sha256"] != companion["expected_sha256"]:
        raise ValueError("orca_hess_source_revision_mismatch")
    evidence = row["evidence"]
    geometry = evidence["geometry"]
    temperature = evidence.get("thermochemistry", {}).get("temperature_kelvin")
    if "temperature" in hess["data"] and temperature is None:
        raise ValueError("orca_hess_temperature_unconfirmed")
    _paired_hess({
        "state": geometry["state"], "isotope_masses_amu": geometry.get("isotope_masses_amu"),
        "frequencies_cm1": evidence["vibrations"]["frequencies_cm1"],
        "electronic": row["energy_hartree"], "temperature": temperature,
    }, hess)
    return dict(hess)


def _imaginary_review(service: Any, spec: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """Explore negative directions without claiming an unconstrained stationary point or TS."""
    import numpy as np
    from ase.data import chemical_symbols
    from chem_compute_core.molecular_analysis import mode_identity
    from chem_compute_core.molecular_irc import cartesian_imaginary_mode

    review: dict[str, Any] = {"status": "blocked", "modes": [], "scientifically_qualified": False}
    if row.get("status") != "available":
        return {**review, "reason": row.get("reason", "accepted_source_required")}
    vibration = row.get("evidence", {}).get("vibrations", {})
    if vibration.get("status") != "available":
        return {**review, "reason": vibration.get("reason", "printed_frequencies_required")}
    printed = vibration["frequencies_cm1"]
    native = vibration.get("mode_indices", [])
    modes = [
        {"frequency_index": i, "frequency_cm1": value, **({"native_index": native[i]} if i < len(native) else {})}
        for i, value in enumerate(printed) if value < 0
    ]
    review.update(modes=modes, negative_count=len(modes),
                  motion_normalization="Cartesian atom displacement divided by largest atom displacement")
    if not modes:
        return {**review, "status": "none_printed"}
    if "read_budget_bytes" in spec or "sha256" not in row:
        return {**review, "reason": "mode_review_requires_unbudgeted_single_output"}
    geometry = row["evidence"].get("geometry", {})
    if geometry.get("status") != "available" or vibration["sample_count"] != 1:
        return {**review, "reason": "one_frequency_sample_and_final_geometry_required"}
    try:
        numbers = geometry["atomnos"]
        order = spec.get("atom_map", list(range(len(numbers))))
        if (not isinstance(order, list) or any(type(i) is not int for i in order)
                or sorted(order) != list(range(len(numbers)))):
            raise ValueError("mode_atom_map_not_bijective")
        frame = [numbers[i] for i in order], [geometry["coordinates_angstrom"][i] for i in order]
        document = _mode_document(service, spec, row)
        data, source = document["data"], document["source"]
        if not data.get("vibdisps"):
            raise ValueError(data.get("mode_displacement_issue", "printed_imaginary_displacement_unavailable"))
        observed = [f for f in data["vibfreqs"] if f != 0]
        expected = [f for f in printed if f != 0]
        if len(observed) != len(expected) or not np.allclose(observed, expected, atol=0.1, rtol=0):
            raise ValueError("displacement_frequency_inventory_mismatch")
        for mode in modes:
            try:
                index, _, vector = cartesian_imaginary_mode(data, mode["frequency_cm1"], frame, order)
                magnitudes = np.linalg.norm(vector[order], axis=1)
                peak = float(max(magnitudes))
                active = [{"atom_index": int(i), "source_atom_index": order[i],
                           "element": chemical_symbols[frame[0][i]], "relative_motion": float(magnitudes[i]) / peak}
                          for i in np.argsort(-magnitudes, kind="stable")[:5] if magnitudes[i] > 0]
                binding = dict(
                    engine=row["engine"], path=source["path"], sha256=source["sha256"],
                    segment_index=source["segment_index"], mode_index=index, frequency_cm1=data["vibfreqs"][index],
                    thermal_mode_index=mode["frequency_index"], thermal_segment_index=row["segment"],
                    thermal_path=row["path"], atom_map=order, witnesses={row["path"]: row["sha256"]},
                    observation="printed_negative_mode", state=geometry["state"],
                )
                if "task_id" in row:
                    binding["summary_task"] = {k: row[k] for k in (
                        "task_id", "task_analysis_id", "calculation_id",
                    ) if row.get(k)}
                binding["displacement_digest"] = mode_identity(data, binding)
                mode.update(status="available", leading_atoms=active, vibration_request=dict(
                    operation="vibration", engine=row["engine"], source_path=source["path"],
                    segment_index=source["segment_index"],
                    parameters=dict(mode_index=index, amplitude_angstrom=.1, mode_binding=binding),
                ))
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                mode.update(status="blocked", reason=str(exc))
        ready = sum("vibration_request" in item for item in modes)
        review.update(status="available" if ready == len(modes) else "partial" if ready else "blocked",
                      preview_count=ready)
    except (ValueError, KeyError, TypeError, IndexError, OSError, AttributeError, OverflowError) as exc:
        review["reason"] = str(exc)
        if row["engine"] == "gaussian" and str(exc) in _INCOMPLETE_GAUSSIAN_OPT:
            review["recovery"] = _RECOVER_OPT
        if row["engine"] == "orca" and "mode_source" not in spec and (
                str(exc).startswith("orca_scientific_data_unavailable:")
                or str(exc) == "printed_imaginary_displacement_unavailable"):
            review["recovery"] = "supply_paired_mode_source_path_and_expected_sha256"
    return review


def summaries(service, request, *, workload_route: str | None = None):
    p = request["parameters"]
    sources = p["sources"]
    policy = p.get("followup_review")
    if isinstance(policy, dict) and "frequency_summary" in policy:
        _, pinned = _frequency_plan(service, policy)
        if request.get("output_path") and Path(request["output_path"]) == Path(policy["frequency_summary"]["path"]):
            raise ValueError("frequency_summary_requires_new_output_path")
        sources = [*pinned, *sources]
    workers = p.get("workers", 1)
    if "qst2_review" in p and (not isinstance(p["qst2_review"], dict) or "conformer_identity_review" in p):
        raise ValueError("choose_conformer_identity_or_qst2_review")
    identity_review = p.get("conformer_identity_review", "qst2_review" in p)
    if type(identity_review) is not bool or (identity_review and (
        len(sources) != 2 or any(k in p for k in ("page", "previous_revisions", "optimization_review", "followup_review"))
        or any(not isinstance(s, dict) or "read_budget_bytes" in s for s in sources)
    )):
        raise ValueError("conformer_identity_requires_two_unbudgeted_outputs")
    sp_geometry = p.get("single_point_geometry_review", False)
    if type(sp_geometry) is not bool or (sp_geometry and (
        identity_review or len(sources) != 2 or any(k in p for k in (
            "page", "previous_revisions", "optimization_review", "followup_review", "imaginary_review",
        )) or any(not isinstance(s, dict) or "read_budget_bytes" in s for s in sources)
    )):
        raise ValueError("single_point_geometry_requires_two_unbudgeted_outputs")
    handoff = p.get("include_thermal_sources", False)
    if type(handoff) is not bool:
        raise ValueError("include_thermal_sources_requires_boolean")
    imaginary = p.get("imaginary_review", False)
    if type(imaginary) is not bool:
        raise ValueError("imaginary_review_requires_boolean")
    reviewing = "optimization_review" in p
    if reviewing and not isinstance(p["optimization_review"], dict):
        raise ValueError("engine_followup_settings_required")
    if not sources or type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("sources_and_one_to_four_workers_required")
    page = None
    start = 0
    if "page" in p:
        start, sources, page = _summary_page(sources, p["page"])
    prior = p.get("previous_revisions")
    if prior is not None and not isinstance(prior, dict):
        raise ValueError("summary_revision_mapping_required")
    if p.get("changed_only") and prior is None:
        raise ValueError("previous_revisions_required_for_changes")
    cache = service.files.evidence_root / "molecular-summaries" / service.files.project_identity
    cache.mkdir(parents=True, exist_ok=True)

    def parse(spec):
        try:
            if not isinstance(spec, dict) or not spec.get("level"):
                raise ValueError("explicit_summary_level_required")
            if type(spec.get("include_evidence", False)) is not bool:
                raise ValueError("include_evidence_must_be_boolean")
            version, reader = service.readers[spec["engine"]]
            return snapshot(service.files, cache, reader, version, spec, p.get("refresh", False))
        except (OSError, KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
            return {"status": "blocked", "reason": str(exc)}

    geometries: dict[str, bytes] = {}

    def projection(spec: Any, parsed: dict[str, Any]) -> dict[str, Any]:
        row = {
            key: spec[key]
            for key in ("path", "level", "engine", "segment_index", "candidate_id", "task_id", "task_analysis_id", "calculation_id")
            if isinstance(spec, dict) and key in spec
        }
        result = parsed.copy()
        try:
            if "task_id" in row and "sha256" in result and result["sha256"] != spec.get("expected_sha256"):
                raise ValueError("task_output_identity_mismatch")
            if ("expected_sha256" in spec and (result["status"] == "available" or "sha256" in result)
                    and ("sha256" not in result or spec["expected_sha256"] != result["sha256"])):
                raise ValueError("reviewed_source_revision_mismatch")
            if (
                result["status"] == "available"
                and "expected_segment_sha256" in spec
                and spec["expected_segment_sha256"] != result["reviewed_segment"]["sha256"]
            ):
                raise ValueError("reviewed_segment_revision_mismatch")
            if (
                result["status"] == "available"
                and "candidate_id" in spec
                and (
                    not spec["candidate_id"]
                    or spec["candidate_id"] != result.get("echoed_candidate_id")
                )
            ):
                raise ValueError("candidate_title_missing_or_mismatched")
            row.update(result)
            # A manifest of stream parts has no single file for thermal reuse.
            # Bind the observed segment, not the default (moving) last job.
            if (handoff or reviewing or identity_review or sp_geometry) and result["status"] == "available" and "sha256" in result:
                ref = dict(
                    path=spec["path"], segment_index=result["segment"],
                    expected_sha256=result["sha256"],
                    expected_segment_sha256=result["reviewed_segment"]["sha256"],
                )
                if result.get("echoed_candidate_id"):
                    ref["candidate_id"] = result["echoed_candidate_id"]
                if "atom_map" in spec:
                    # The review supplies the order, the output supplies the count.
                    # Element and endpoint identity still require the full IRC check.
                    order = spec["atom_map"]
                    count = result.get("evidence", {}).get("geometry", {}).get("atom_count")
                    if (not isinstance(order, list) or not order or len(order) != count
                            or any(type(index) is not int for index in order) or sorted(order) != list(range(count))):
                        raise ValueError("thermal_atom_map_not_bijective")
                    ref["atom_map"] = order
                row["thermal_source"] = ref
        except (OSError, KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
            row.update(status="blocked", reason=str(exc))
        if imaginary:
            row["imaginary_review"] = _imaginary_review(service, spec, row)
        if reviewing:
            row["optimization"] = _review_optimization(
                service, request, spec, row, geometries, workload_route=workload_route,
            )
            _prior_review(request, spec, row)
            if not handoff:
                row.pop("thermal_source", None)
        return row

    source_keys = [identity(spec) for spec in sources]
    unique = dict(zip(source_keys, sources, strict=True))
    operations = {}
    operation_keys = {}
    records = {}
    for key, spec in unique.items():
        if isinstance(spec, dict) and "task_id" in spec:
            try:
                spec = unique[key] = _summary_task_source(service, spec)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                records[key] = projection(spec, {"status": "blocked", "reason": str(exc)})
                if str(exc) == "task_complete_scientific_arrays_unavailable_reanalyze_or_import_output":
                    records[key]["recovery"] = {
                        "action": "reanalyze_or_select_exact_project_log_without_task_binding",
                        "source_fields": ["path", "engine", "level", "segment_index"],
                    }
                continue
        parsing_spec = (
            {k: v for k, v in spec.items() if k not in (
                "candidate_id", "expected_sha256", "expected_segment_sha256", "atom_map",
                "task_id", "task_analysis_id", "calculation_id",
            )}
            if isinstance(spec, dict)
            else spec
        )
        if imaginary and isinstance(parsing_spec, dict):
            parsing_spec.pop("mode_source", None)
            parsing_spec.setdefault("include_evidence", True)
        if (isinstance(parsing_spec, dict) and ("followup_review" in p or (reviewing and "atom_map" in spec))
                and (parsing_spec.get("level") in ("SCF", "FINAL") or "atom_map" in spec)):
            parsing_spec.setdefault("include_evidence", True)
        operation = identity(parsing_spec)
        operation_keys[key] = operation
        operations[operation] = parsing_spec
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parsed = dict(zip(operations, pool.map(parse, operations.values()), strict=True))
    for key, operation in operation_keys.items():
        records[key] = projection(unique[key], parsed[operation])
    rows = [records[key] for key in source_keys]
    # Count requested entries on this page, before changed_only hides unchanged failures.
    available = sum(row["status"] == "available" for row in rows)
    source_counts = {"available": available, "blocked": len(rows) - available}
    if imaginary:
        mode_counts = {
            state: sum(row["imaginary_review"]["status"] == state for row in rows)
            for state in ("none_printed", "available", "partial", "blocked")
        }
    if reviewing:
        ready = sum(row["optimization"]["status"] == "ready" for row in rows)
        counts = {"ready": ready, "blocked": len(rows) - ready}
    science = [{k: v for k, v in row.items() if k not in ("parser_reused", "io", "delta")} for row in rows]
    analysis_id = identity(science)
    if page is not None or prior is not None:
        entries = []
        for index, (spec, row, evidence) in enumerate(zip(sources, rows, science, strict=True), start):
            row_id = identity({k: v for k, v in spec.items() if k != "read_budget_bytes"} if isinstance(spec, dict) else spec)
            revision = identity(evidence)
            entry = dict(row, batch_index=index, row_id=row_id, row_revision=revision)
            if prior is not None:
                changed = prior.get(row_id) != revision
                if p.get("changed_only") and not changed:
                    continue
                entry["changed"] = changed
            entries.append(entry)
        rows = entries
    if p.get("detail") == "compact":
        rows = [
            {
                **{k: v for k, v in row.items() if k not in ("printed_electronic", "parts")},
                **({"parts_count": len(row["parts"])} if "parts" in row else {}),
            }
            for row in rows
        ]
        for row in rows:
            if "evidence" in row:
                row["evidence"] = compact_evidence(row["evidence"])
            if "last_confirmed_scan_point" in row.get("progress", {}):
                point = row["progress"]["last_confirmed_scan_point"]
                row["progress"] = {
                    **row["progress"],
                    "last_confirmed_scan_point": {
                        key: value for key, value in point.items() if key not in ("coordinates", "coordinate_labels")
                    },
                }
    result = {
        "schema_version": "molecular.summary.v1",
        "source_counts": source_counts,
        "rows": rows,
        "unique_count": len(unique),
        "parsed_source_count": len(operations),
        "analysis_id": analysis_id,
        "scientifically_qualified": False,
    }
    # A pinned whole-file reference may end in an SP after an earlier
    # frequency job. Offer a bounded replay, not an implicit composite energy.
    if (handoff and 1 <= len(rows) == len(sources) <= 2 and all(
            row.get("thermal_source")
            and set(spec) == {"path", "engine", "level", "include_evidence", "expected_sha256"}
            and spec["include_evidence"] for row, spec in zip(rows, sources, strict=True)
    )):
        counts = [row["progress"]["segment"] + 1 for row in rows]
        if (len(rows) < sum(counts) <= 16
                and sum(row["bytes"] * n for row, n in zip(rows, counts, strict=True)) <= 32 * 1024 * 1024):
            result["segment_review_request"] = dict(operation="output_summaries", parameters=dict(
                sources=[dict(spec, segment_index=i)
                         for spec, n in zip(sources, counts, strict=True) for i in range(n)],
                include_thermal_sources=True,
            ))
    if sp_geometry:
        result["single_point_geometry_review"] = _single_point_geometry(service, rows, sources)
        result["analysis_id"] = identity([analysis_id, result["single_point_geometry_review"]])
    if identity_review:
        key = "qst2_review" if "qst2_review" in p else "conformer_identity_review"
        result[key] = _conformer_identity(service, rows, p.get("qst2_review"))
        result["analysis_id"] = identity([analysis_id, result[key]])
        if (handoff and key == "conformer_identity_review"
                and {row.get("engine") for row in rows} == {"gaussian", "orca"}):
            result["common_model_review"] = _mixed_model_review(rows)
            result["analysis_id"] = identity([result["analysis_id"], result["common_model_review"]])
    if imaginary:
        result["imaginary_review_counts"] = mode_counts
    if "frequency_review" in p:
        if (not reviewing or not handoff or prior is not None or page is not None or p.get("detail") == "compact"
                or not all(isinstance(src, dict) and src.get("include_evidence") is True for src in sources)):
            raise ValueError("full_optimization_review_with_thermal_sources_and_evidence_required")
        result["frequency_review"] = _archived_frequency_review(service, rows, p["frequency_review"])
        result["analysis_id"] = identity([analysis_id, result["frequency_review"]])
    if reviewing:
        result["optimization_counts"] = counts
        if page is None and prior is None:
            result["optimization_comparisons"] = _optimization_comparisons(rows)
            groups = {
                engine: _geometry_review(rows, engine, options, geometries)
                for engine, options in p["optimization_review"].items()
                if isinstance(options, dict) and "geometry_review" in options
            }
            if groups:
                result["geometry_review"] = groups
                result["analysis_id"] = identity([science, groups])
    if "followup_review" in p:
        try:
            if page is not None or prior is not None or not handoff or reviewing:
                raise ValueError("complete_followup_summary_required")
            links = _link_followups(service, rows, p["followup_review"])
        except (OSError, KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
            links = {"status": "blocked", "reason": str(exc)}
        result["followup_review"] = links
        result["analysis_id"] = identity([science, links])
    if page is not None:
        result["page"] = page
    return result


def optimization_frame(
    service: Any,
    request: dict[str, Any],
    document: dict[str, Any],
) -> tuple[bytes, list[dict[str, Any]], dict[str, Any]]:
    """Bind an editable result frame to the original printed state, not to the energy of that geometry."""
    from chem_compute_core.molecular_analysis import VERSION
    from chem_compute_core.molecular_candidates import candidates, conformer_scene_xyz
    from chem_compute_core.molecular_scene import MolecularScene

    params = request["parameters"]
    options = params["optimization_candidate"]
    if (
        set(params) != {"optimization_candidate", "frame_index"}
        or not isinstance(options, dict)
        or set(options) - {"smiles", "rmsd_angstrom", "atom_map", "charge", "multiplicity", "source_role"}
        or options.get("source_role", "optimization") not in ("optimization", "single_point")
        or not isinstance(options.get("smiles"), str)
        or not options["smiles"].strip()
    ):
        raise ValueError("select_one_optimization_frame_and_candidate_graph")
    index = params["frame_index"]
    if document.get("schema_version") == VERSION:
        scene = MolecularScene(
            scene_id=document["analysis_id"],
            atomnos=document["data"]["atomnos"],
            frames=document["data"]["atomcoords"],
            source=document["source"],
        )
    else:
        scene = MolecularScene.model_validate(document)
    if type(index) is not int or not 0 <= index < len(scene.frames):
        raise ValueError("xyz_frame_index_out_of_range")
    source = scene.source
    engine = request.get("engine", document.get("engine"))
    if not engine and source.get("parser_version"):
        known = [k for k, (v, _) in service.readers.items() if v == source["parser_version"]]
        if len(known) == 1:
            engine = known[0]
    if engine not in ("gaussian", "orca") or document.get("engine", engine) != engine:
        raise ValueError("explicit_optimization_engine_required")
    pin = {
        k: source[k]
        for k in ("path", "task_id", "task_analysis_id", "calculation_id", "segment_index")
        if source.get(k) is not None
    }
    if not source.get("sha256") or type(pin.get("segment_index")) is not int:
        raise ValueError("pinned_optimization_segment_required")
    if "task_id" in pin:
        pin = _summary_task_source(
            service, dict(pin, engine=engine, expected_sha256=source["sha256"])
        )
    path = pin["path"]
    raw, digest = service._source(path)
    if digest != source["sha256"]:
        raise ValueError("optimization_source_revision_mismatch")
    version, reader = service.readers[engine]
    segment = pin["segment_index"]
    # Reopen via the original cache key. Scene coordinates may be edited,
    # but a different segment must not supply the electronic state.
    replay = dict(operation="import", engine=engine, source_path=path)
    if source.get("selection") != "last_job_only":
        replay["segment_index"] = segment
    if "task_id" in pin:
        replay["task_id"] = pin["task_id"]
        if not source.get("path"):
            replay = dict(operation="from_task", engine=engine, task_id=pin["task_id"])
    scan = source.get("relaxed_scan") is True
    single_point = options.get("source_role") == "single_point"
    if scan and single_point:
        raise ValueError("independent_molecular_single_point_required")
    if scan:
        replay["parameters"] = {"relaxed_scan": True}
    if replay["operation"] == "import":
        # The archived arrays and the electronic-state evidence must describe
        # one immutable snapshot, even if an editor replaces the path later.
        current, _ = service._import_document(replay, snapshot=(raw, digest))
    else:
        current = service.execute(replay).get("result", {})
    if (
        current.get("analysis_id") != document.get("analysis_id", source.get("analysis_id"))
        or current["source"].get("sha256") != digest
        or current["source"].get("segment_index") != segment
    ):
        raise ValueError("optimization_scene_source_mismatch")
    arrays = current["data"]
    if (
        arrays["atomnos"] != scene.atomnos
        or len(arrays["atomcoords"]) != len(scene.frames)
        or arrays.get("energy_scope", "molecular") != "molecular"
    ):
        raise ValueError("optimization_scene_inventory_mismatch")
    if scan:
        from chem_compute_core.molecular_analysis import trajectory

        if scene.frames[index] != arrays["atomcoords"][index]:
            raise ValueError("edited_frame_cannot_retain_scan_energy")
        numbers, final = arrays["atomnos"], arrays["atomcoords"][-1]
        record = dict(state=[arrays["charge"], arrays["mult"]], custom_isotopes=current["source"]["custom_isotopes"],
                      isotope_masses_amu=arrays.get("atommasses"))
        sampled = trajectory(current)["frames"][index]
    elif single_point:
        from chem_compute_core.molecular_reactions import _single_point_alignment

        if scene.frames[index] != arrays["atomcoords"][index]:
            raise ValueError("edited_frame_not_original_single_point")
        # Use the ordinary SCF/FINAL evidence gate to verify a fixed-nuclei
        # job. No energy, method, or stationarity claim is transferred.
        record = reader(path, raw, segment_index=segment, irc_role="single_point",
                        summary_level="SCF" if engine == "gaussian" else "FINAL")
        numbers, final = record["frames"][-1]
        _single_point_alignment(record, list(range(len(numbers))), scene.atomnos, scene.frames[index], 1e-5)
    else:
        record = reader(path, raw, segment_index=segment, irc_role="optimization")
        numbers, final = record["frames"][-1]
    if numbers != scene.atomnos or record.get("energy_scope", "molecular") != "molecular":
        raise ValueError("optimization_scene_inventory_mismatch")
    charge, mult = record["state"]
    for key, actual in (("charge", charge), ("multiplicity", mult)):
        for obj, field in ((options, key), (arrays, "mult" if key == "multiplicity" else key)):
            if field in obj and (type(obj[field]) is not int or obj[field] != actual):
                raise ValueError("optimization_electronic_state_mismatch")
    frame: dict[str, Any] = dict(frame_index=index, atom_map=list(range(len(numbers))))
    masses = record.get("isotope_masses_amu")
    if masses is None and record.get("custom_isotopes"):
        raise ValueError("printed_isotope_masses_required")
    if masses is not None and arrays.get("atommasses") is not None:
        from chem_compute_core.molecular_irc import check_isotopes

        check_isotopes(arrays["atommasses"], record, frame["atom_map"])
    if masses is None:
        masses = arrays.get("atommasses")
    if masses is not None:
        frame["mass_record"] = {"source_masses_dalton": masses}
    origin = dict(
        source_sha256=digest,
        segment_index=segment,
        frame_sources=[frame] * len(scene.frames),
        charge=charge,
        multiplicity=mult,
        smiles=options["smiles"],
        rmsd_angstrom=options["rmsd_angstrom"],
    )
    if single_point:
        origin["source_role"] = "single_point"
    if scan:
        origin["scan_point"] = sampled["scan_point"]
        origin["energy_hartree"] = sampled["energy_hartree"]
    content, origins, settings = conformer_scene_xyz(
        scene.model_dump(mode="json"),
        [index],
        extended=True,
        candidate_origin=origin,
    )
    if "atom_map" in options:
        settings["atom_maps"] = [options["atom_map"]]
    # Confirm the graph and atom order on exactly the bytes to be written.
    list(candidates(content, settings))
    parent = {**pin, "path": path, "sha256": digest, "engine": engine, "reader": version}
    origins[0]["single_point_source" if single_point else "optimization_source"] = parent
    origins[0].update(
        charge=charge,
        multiplicity=mult,
        state_source="printed_single_point_segment" if single_point else "printed_optimization_segment",
        matches_imported_frame=scene.frames[index] == arrays["atomcoords"][index],
        matches_printed_final=scene.frames[index] == final,
        interpretation=("fixed_geometry_not_optimization_evidence" if single_point
                        else "trial_geometry_not_stationary_evidence"),
    )
    if scan:
        origins[0].update(
            state_source="printed_relaxed_scan_segment",
            scan_sample={k: sampled[k] for k in ("scan_point", "constraints", "energy_hartree", "lowest_sampled")},
            analysis_id=current["analysis_id"],
        )
        if "completed_prefix" in current["source"]:
            origins[0]["matches_printed_final"] = None
            origins[0]["scan_sample"].update({key: current["source"][key] for key in (
                "completed_prefix", "expected_points", "normal_termination", "energy_label",
            )})
    return content, origins, settings


def _archived_frequency_review(service, rows, policy):
    """Check independent logs, not input receipts. Neither filenames nor order establish identity."""
    from chem_compute_core.molecular_analysis import finite

    if (not isinstance(policy, dict) or set(policy) != {"max_rmsd_angstrom", "temperature_k"}
            or not all(finite(v) and v > 0 for v in policy.values())):
        raise ValueError("explicit_frequency_rmsd_and_temperature_required")
    limit = policy["max_rmsd_angstrom"]
    parents = {i: r for i, r in enumerate(rows, 1)
               if r["optimization"].get("frequency_preview", {}).get("status") == "preview"}
    children = {i: r for i, r in enumerate(rows, 1)
                if r.get("thermal_source") and r.get("imaginary_count") is not None}
    if len(parents) * len(children) > 64:
        raise ValueError("narrow_archived_frequency_review")
    pairs = [(i, j) for i, p in parents.items() for j, f in children.items() if p["engine"] == f["engine"]]
    if sum(parents[i]["bytes"] + children[j]["bytes"] for i, j in pairs) > 64 * 1024**2:
        raise ValueError("narrow_archived_frequency_review")
    matched = {i: [] for i in parents}
    checks = []
    for i, j in pairs:
        parent, freq = parents[i], children[j]
        opt = parent["optimization"]
        preview = opt["frequency_preview"]
        pin = freq["thermal_source"]
        check = dict(optimization_output=i, frequency_output=j)
        checks.append(check)
        try:
            n = parent["evidence"]["geometry"]["atom_count"]
            ref = _parent_order(preview["optimization_source"], pin, n, reopen=False)
            member = {**pin, "optimization": dict(ref, max_rmsd_angstrom=limit)}
            review = _review_children(
                service, parent["engine"], opt["followup_request"]["parameters"], member, limit, None,
                allow_rejection=False, reviewed_deck=preview["input_text"], frequency_output=freq,
                target_temperature_k=policy["temperature_k"], archived_modes=True,
            )
            check.update(status="compatible", temperature_review=review["temperature_review"],
                         max_rmsd_angstrom=review["max_rmsd_angstrom"])
            matched[i].append(j)
        except (ValueError, KeyError, OSError, TypeError, IndexError, OverflowError) as exc:
            check.update(status="unresolved", reason=str(exc))
    result = dict(policy=policy, checks=checks, reusable_modes=[], ambiguous_outputs=[],
                  unmatched_optimization_outputs=[], thermal_corrections_credited=False,
                  scope="One-based output rows; modes only, not original input or execution receipts.",
                  next_action="Do not rerun reusable_modes for temperature alone. Resolve ambiguous pairs; "
                              "for unmatched outputs inspect failures and active jobs before using frequency_preview.")
    for i, js in matched.items():
        if not js:
            result["unmatched_optimization_outputs"].append(i)
        elif len(js) == 1 and sum(js[0] in hits for hits in matched.values()) == 1:
            result["reusable_modes"].append(dict(optimization_output=i, frequency_output=js[0]))
        else:
            result["ambiguous_outputs"].append(i)
    return result


def _child_workload(service, engine, policy, proposals, target_temperature_k, *, partial=False):
    """Count only current, verified child outputs of the selected representatives."""
    from chem_compute_core.molecular_analysis import finite
    from chem_compute_core.molecular_followup import (
        child_sources,
        solvent_hf_point,
        validated_followup,
    )

    if (not isinstance(policy, dict) or set(policy) != {"sources", "max_rmsd_angstrom"}
            or not isinstance(policy["sources"], list) or not finite(policy["max_rmsd_angstrom"])
            or policy["max_rmsd_angstrom"] <= 0):
        raise ValueError("explicit_child_workload_policy_required")
    limit = policy["max_rmsd_angstrom"]
    results, plans, seen = [], {}, {}
    for spec in policy["sources"]:
        if (not isinstance(spec, dict) or spec.get("engine") != engine
                or not all(isinstance(spec.get(k), str) and spec[k]
                           for k in ("input_path", "candidate_id", "level"))
                or "read_budget_bytes" in spec):
            raise ValueError("explicit_child_input_and_output_required")
        title = spec["candidate_id"]
        entry = {k: spec[k] for k in ("candidate_id", "level", "input_path", "path", "task_id") if k in spec}
        results.append(entry)
        if title not in proposals:
            entry.update(status="unresolved", reason="no_matching_reviewed_representative")
            continue
        try:
            job = proposals[title]
            settings = job["parameters"]
            # Keep the gas frequency input byte-identical. Only the independent
            # SP is regenerated with the solvent setting; never retag a gas SP.
            gas_freq = ("single_point_approximation" in settings
                        and spec["level"] == ("SCF" if engine == "gaussian" else "FINAL"))
            # Gas Freq and same-HF solvent SP share SCF/FINAL. Match the
            # regenerated input digest rather than guessing from a filename.
            if gas_freq and solvent_hf_point(settings):
                if (title, False) not in plans:
                    plans[title, False] = validated_followup(job, service._source, service.readers[engine][1])
                point = plans[title, False][1]["single_point"]
                gas_freq = (service.files.get(spec["input_path"], content=False)["hash"]
                            != hashlib.sha256(point.encode()).hexdigest())
            if gas_freq:
                settings = {k: v for k, v in settings.items()
                            if k not in {"single_point_model", "single_point_approximation", "followup_kind"}}
                job = dict(job, parameters=settings)
            plan_key = title, gas_freq
            if plan_key not in plans:
                plans[plan_key] = validated_followup(job, service._source, service.readers[engine][1])
            candidate, inputs = plans[plan_key]
            expected = child_sources(engine, title, inputs, settings)
            roles = [name for name, source in expected.items() if source["level"] == spec["level"]]
            if candidate["candidate_id"] != title or len(roles) != 1:
                raise ValueError("followup_input_roles_mismatch")
            role = roles[0]
            digest = hashlib.sha256(inputs[role].encode()).hexdigest()
            entry.update(role=role, expected_input_sha256=digest)
            entry["observed_input_sha256"] = service.files.get(spec["input_path"], content=False)["hash"]
            if entry["observed_input_sha256"] != digest:
                raise ValueError("followup_input_revision_mismatch")
            source = {**spec, "include_evidence": True}
            row, = summaries(service, {"parameters": {"sources": [source], "include_thermal_sources": True}})["rows"]
            if row.get("status") != "available" or "thermal_source" not in row:
                raise ValueError(row.get("reason", "verified_followup_output_required"))
            pin = {**row["thermal_source"], **{k: row[k] for k in ("task_id", "task_analysis_id", "calculation_id")
                                             if row.get(k)}}
            entry["source"] = pin
            parent = settings["optimization_source"]
            if role == "frequency":
                parent = _parent_order(parent, pin, len(candidate["atomnos"]), reopen=False)
                member = {**pin, "optimization": {**parent, "max_rmsd_angstrom": limit}}
            else:
                member = {"optimization": parent, "single_point": pin}
                settings = dict(settings, followup_kind="single_point")
            check = _review_children(service, engine, settings, member, limit, row,
                                     allow_rejection=role == "frequency", reviewed_deck=inputs[role],
                                     frequency_output=row, target_temperature_k=target_temperature_k)
            if check["status"] == "frequency_rejected":
                entry.update(status="unresolved", reason=check["reason"])
                # Only attribute modes after the deck, state, frame and graph match.
                if check["reason"] == "followup_minimum_frequency_evidence_invalid" and check.get("imaginary_cm1"):
                    entry.update(imaginary_cm1=check["imaginary_cm1"],
                                 next_action="inspect_mode_and_stationarity_before_retry")
                continue
            entry["status"] = check["status"]
            if "temperature_review" in check:
                entry["temperature_review"] = check["temperature_review"]
                if gas_freq:
                    entry["temperature_review"].update(
                        scope="gas_frequency_inventory_only",
                        next_action="仅列出气相频率的温度表;固定几何溶剂单点无需补气相热校正,也不提供溶液自由能。",
                    )
        except ProjectFileError as exc:
            if exc.status_code != 404:
                raise
            entry.update(status="unresolved", reason="missing_followup_input")
        except (ValueError, KeyError, OSError, TypeError, IndexError, OverflowError) as exc:
            entry.update(status="unresolved", reason=str(exc))
    # The same title and energy level can appear in several media. Exclude
    # jobs outside the reviewed representatives and proven different decks.
    # Never choose between two possible matches by order or success.
    for entry in results:
        if entry["candidate_id"] not in proposals:
            continue
        if ("observed_input_sha256" in entry
                and entry["observed_input_sha256"] != entry["expected_input_sha256"]):
            continue
        key = entry["candidate_id"], entry["level"]
        # Allow equal energy labels only when distinct verified decks
        # disambiguate the gas frequency and solvent single point.
        siblings = seen.setdefault(key, {})
        role = entry.get("role") if "observed_input_sha256" in entry else None
        for other, previous in siblings.items():
            if other is not None and role is not None and other != role:
                continue
            if not partial:
                raise ValueError("ambiguous_followup_output")
            previous.update(status="unresolved", reason="ambiguous_followup_output")
            entry.update(status="unresolved", reason="ambiguous_followup_output")
        siblings.setdefault(role, entry)
    return results


def optimization_workload(service, request, params, rows, writer, suffix):
    """Read-only inventory for reviewed Opt decks, not a scheduler or a result cache."""
    from chem_compute_core.molecular_analysis import finite
    from chem_compute_core.molecular_followup import solvent_on_gas_geometry
    from chem_compute_core.molecular_irc import check_model

    policy = params["workload_review"]
    engine = request["engine"]
    if (not isinstance(policy, dict) or not isinstance(policy.get("sources"), list)
            or not isinstance(policy.get("electronic_model"), dict)
            or not isinstance(policy.get("geometry_review"), dict)
            or policy.keys() - {"sources", "electronic_model", "geometry_review", "spin_tolerance",
                                "single_point_model", "single_point_approximation", "child_review", "temperature_k",
                                "preview_unverified_inputs", "budget"}):
        raise ValueError("explicit_optimization_workload_policy_required")
    if "budget" in policy and ("child_review" not in policy or not isinstance(policy["budget"], dict)):
        raise ValueError("budget_requires_child_review")
    preview = policy.get("preview_unverified_inputs", False)
    if type(preview) is not bool or (preview and "child_review" not in policy):
        raise ValueError("input_preview_requires_child_review")
    geometry = policy["geometry_review"]
    if (geometry.keys() - {"rmsd_angstrom", "symmetry_aware"}
            or not finite(geometry.get("rmsd_angstrom")) or geometry["rmsd_angstrom"] <= 0
            or type(geometry.get("symmetry_aware", False)) is not bool):
        raise ValueError("explicit_optimization_rmsd_policy_required")
    high = policy.get("single_point_model")
    separate = solvent_on_gas_geometry(policy)
    target = policy.get("temperature_k")
    if "temperature_k" in policy and (not finite(target) or target <= 0 or "child_review" not in policy):
        raise ValueError("positive_temperature_requires_thermal_child_review")
    if "single_point_model" in policy and (not isinstance(high, dict)
            or not high.get("method") or not high.get("basis")
            or (not separate and any(high.get(k) != policy["electronic_model"].get(k)
                                     for k in ("environment", "solvation_model")))):
        raise ValueError("explicit_correlated_model_same_environment_required")
    route = params["keywords" if engine == "orca" else "route"]
    if (not isinstance(route, str) or len(route.splitlines()) != 1 or "opt" not in route.lower().split()
            or any(word in route.lower() for word in ("freq", "irc", "modredundant"))):
        raise ValueError("workload_requires_plain_optimization_route")
    check_model(route, policy["electronic_model"])
    options = {k: v for k, v in policy.items() if k not in {"sources", "child_review", "temperature_k", "preview_unverified_inputs", "budget"}}
    if separate:
        options["followup_kind"] = "single_point"
    resources = ("nprocs", "maxcore_mb") if engine == "orca" else ("nprocshared", "memory")
    options.update({k: params[k] for k in ("smiles", "charge", "multiplicity", *resources)})
    inventory = {}
    for row in rows:
        key = row["candidate_id"]
        path = request["output_stem"] + "-" + key[:16] + "." + suffix
        expected = hashlib.sha256(writer(row, params).encode()).hexdigest()
        try:
            observed = service.files.get(path, content=False)["hash"]
        except ProjectFileError as exc:
            if exc.status_code != 404:
                raise
            observed = None
        inventory[key] = {
            "candidate_id": key, "frame_index": row["frame_index"], "input_path": path,
            "expected_input_sha256": expected, "observed_input_sha256": observed,
            "input_status": "missing" if observed is None else "identical" if expected == observed else "conflict",
            "optimization_status": "unresolved", "reason": "no_output_supplied",
        }

    # Only explicitly assigned logs with a matching deck can enter the
    # ordinary title, state, route, graph, convergence and geometry review.
    sources = []
    seen = set()
    for spec in policy["sources"]:
        if (not isinstance(spec, dict) or spec.get("engine") != engine
                or spec.get("candidate_id") not in inventory or spec["candidate_id"] in seen):
            raise ValueError("one_output_per_selected_candidate_required")
        key = spec["candidate_id"]
        seen.add(key)
        if inventory[key]["input_status"] != "identical":
            inventory[key]["reason"] = "verify_original_input_before_result_reuse"
        else:
            sources.append(spec)
    group, proposals = {}, {}
    if sources:
        summary = summaries(service, {
            "output_stem": request["output_stem"],
            "parameters": {"sources": sources, "optimization_review": {engine: options}},
        }, workload_route=route)
        group = summary["geometry_review"][engine]
        for spec, record in zip(sources, summary["rows"], strict=True):
            entry = inventory[spec["candidate_id"]]
            review = record["optimization"]
            if review["status"] != "ready":
                entry["reason"] = review["reason"]
            elif review["followup_request"]["parameters"]["optimization_source"].get("candidate_id") != entry["candidate_id"]:
                entry["reason"] = "candidate_title_missing_or_mismatched"
                group = {"reason": "verify_optimization_sources_before_grouping"}
            else:
                entry.pop("reason")
                entry.update(optimization_status="ready_for_followup", optimized_candidate_id=review["candidate_id"],
                             optimization_source=review["followup_request"]["parameters"]["optimization_source"])
    items = list(inventory.values())
    ready = sum(entry["optimization_status"] == "ready_for_followup" for entry in items)
    unresolved = len(items) - ready
    reps = [sources[i - 1]["candidate_id"] for i in group.get("representative_outputs", [])]
    # Active jobs and the outcomes of unresolved optimizations remain unknown.
    checked = "child_review" in policy
    decks = {}
    if reps and checked:
        for i in group["representative_outputs"]:
            review = summary["rows"][i - 1]["optimization"]
            proposals[review["candidate_id"]] = review["followup_request"]
            if preview:
                decks[review["candidate_id"]] = review["_child_decks"]
    children = _child_workload(
        service, engine, policy["child_review"], proposals, target, partial="budget" in policy,
    ) if checked else []
    verified = {(row["candidate_id"], row["role"]) for row in children if row["status"] == "retained"}
    retained = {role: sum(kind == role for _, kind in verified) for role in ("frequency", "single_point")}
    # Frequency receipts remain visible, but an electronic SP comparison
    # never requires buying a missing gas-phase frequency calculation.
    roles = ("single_point",) if separate else ("frequency", "single_point") if high else ("frequency",)
    # A printed imaginary mode is evidence to inspect, not a missing
    # calculation. Keep its cost ceiling but do not suggest the same deck.
    inspect_modes = [row["candidate_id"] for row in children
                     if row.get("imaginary_cm1") and "frequency" in roles]
    gaps = [{"candidate_id": title, "role": role}
            for title in proposals for role in roles if (title, role) not in verified
            and not (role == "frequency" and title in inspect_modes)]
    previews = []
    if preview:
        # Never truncate a deck, reissue a retained sibling, or overwrite files.
        remaining = 64 * 1024
        for gap in gaps:
            title = gap["candidate_id"]
            text = decks[title][gap["role"]]
            raw = text.encode()
            if len(raw) > remaining:
                break
            remaining -= len(raw)
            previews.append({**gap, "input_text": text, "input_sha256": hashlib.sha256(raw).hexdigest(),
                             "optimization_source": proposals[title]["parameters"]["optimization_source"]})
    upper = len(reps) + unresolved if reps else len(items)
    action = "review_existing_child_outputs_before_submission"
    if inspect_modes:
        action = "inspect_mode_and_stationarity_before_retry"
    elif unresolved or gaps:
        action = "check_active_jobs_and_recover_logs_before_submission"
    elif checked and reps:
        action = ("review_fixed_geometry_electronic_energies_only" if separate
                  else "review_thermal_conditions_before_comparison")
        if not separate and any(row.get("temperature_review", {}).get("matching_table_count") == 0 for row in children):
            action = "recover_target_tables_or_recompute_thermochemistry_from_verified_modes"
    return {
        **({"requested_temperature_k": target, "thermal_corrections_credited": False} if target is not None else {}),
        "candidates": items, "selected_count": len(items),
        **({"single_point_approximation": policy["single_point_approximation"], "solution_thermochemistry": False,
            "geometry_and_frequency_model": {k: policy["electronic_model"][k] for k in ("method", "basis", "environment")},
            "single_point_model": {k: high[k] for k in ("method", "basis", "environment", "solvation_model")},
            "required_child_roles": list(roles)} if separate else {}),
        "identical_input_count": sum(item["input_status"] == "identical" for item in items),
        "ready_optimization_count": ready, "unresolved_optimization_count": unresolved,
        "reviewed_representative_input_ids": reps, "geometry_review_blocker": group.get("reason"),
        **({"unverified_input_previews": previews, "omitted_preview_count": len(gaps) - len(previews),
            "preview_scope": "original_model_only_no_target_thermochemistry_or_submission"} if preview else {}),
        **({"frequency_mode_review_ids": inspect_modes} if inspect_modes else {}),
        **({"child_inventory": children, "reusable_child_counts": retained,
            "unverified_representative_jobs": gaps} if checked else {}),
        "additional_job_upper_bounds": {
            "optimization": unresolved, "frequency": 0 if separate else upper - retained["frequency"],
            "single_point": upper - retained["single_point"] if "single_point_model" in policy else 0,
        },
        "next_action": action,
        "scope": "supplied_optimization_and_child_evidence_no_scheduler_or_thermal_qualification" if checked
                 else "supplied_optimization_evidence_only_no_scheduler_or_child_output_check",
        "bounds_assume": "reviewed_representatives_first_one_job_per_role_excluding_retries",
    }
