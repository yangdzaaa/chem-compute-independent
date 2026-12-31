"""Concurrent independent output snapshots. Changed bytes always invalidate a summary."""

from concurrent.futures import ThreadPoolExecutor

from chem_compute_core.molecular_analysis import identity

from chem_compute_ops.molecular_polling import snapshot

EVIDENCE_ARRAYS = {
    "atomnos", "coordinates_angstrom", "isotope_masses_amu",
    "mode_indices", "frequencies_cm1", "ir_intensities_km_mol",
    "tables",
}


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


def summaries(service, request):
    p = request["parameters"]
    sources = p["sources"]
    workers = p.get("workers", 1)
    handoff = p.get("include_thermal_sources", False)
    if type(handoff) is not bool:
        raise ValueError("include_thermal_sources_requires_boolean")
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

    def projection(spec, parsed):
        row = {
            key: spec[key]
            for key in ("path", "level", "engine", "segment_index", "candidate_id")
            if isinstance(spec, dict) and key in spec
        }
        result = parsed.copy()
        try:
            if result["status"] == "available" and "expected_sha256" in spec and (
                "sha256" not in result or spec["expected_sha256"] != result["sha256"]
            ):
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
            if handoff and result["status"] == "available" and "sha256" in result:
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
        return row

    source_keys = [identity(spec) for spec in sources]
    unique = dict(zip(source_keys, sources, strict=True))
    operations = {}
    operation_keys = {}
    for key, spec in unique.items():
        parsing_spec = (
            {k: v for k, v in spec.items() if k not in (
                "candidate_id", "expected_sha256", "expected_segment_sha256", "atom_map",
            )}
            if isinstance(spec, dict)
            else spec
        )
        operation = identity(parsing_spec)
        operation_keys[key] = operation
        operations[operation] = parsing_spec
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parsed = dict(zip(operations, pool.map(parse, operations.values()), strict=True))
    records = {key: projection(spec, parsed[operation_keys[key]]) for key, spec in unique.items()}
    rows = [records[key] for key in source_keys]
    # Count requested entries on this page, before changed_only hides unchanged failures.
    available = sum(row["status"] == "available" for row in rows)
    source_counts = {"available": available, "blocked": len(rows) - available}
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
    if page is not None:
        result["page"] = page
    return result
