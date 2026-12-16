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


def summaries(service, request):
    p = request["parameters"]
    sources = p["sources"]
    workers = p.get("workers", 1)
    if not sources or type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("sources_and_one_to_four_workers_required")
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
        except (OSError, KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
            row.update(status="blocked", reason=str(exc))
        return row

    unique = {identity(spec): spec for spec in sources}
    operations = {}
    operation_keys = {}
    for key, spec in unique.items():
        parsing_spec = (
            {k: v for k, v in spec.items() if k not in ("candidate_id", "expected_segment_sha256")}
            if isinstance(spec, dict)
            else spec
        )
        operation = identity(parsing_spec)
        operation_keys[key] = operation
        operations[operation] = parsing_spec
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parsed = dict(zip(operations, pool.map(parse, operations.values()), strict=True))
    records = {key: projection(spec, parsed[operation_keys[key]]) for key, spec in unique.items()}
    rows = [records[identity(spec)] for spec in sources]
    analysis_id = identity(
        [
            {k: v for k, v in row.items() if k not in ("parser_reused", "io", "delta")}
            for row in rows
        ]
    )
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
    return {
        "schema_version": "molecular.summary.v1",
        "rows": rows,
        "unique_count": len(unique),
        "parsed_source_count": len(operations),
        "analysis_id": analysis_id,
        "scientifically_qualified": False,
    }
