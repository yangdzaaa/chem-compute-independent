"""Concurrent independent output snapshots. Changed bytes always invalidate a summary."""

from concurrent.futures import ThreadPoolExecutor

from chem_compute_core.molecular_analysis import identity

from chem_compute_ops.molecular_polling import snapshot


def summaries(service, request):
    p = request["parameters"]
    sources = p["sources"]
    workers = p.get("workers", 1)
    if not sources or type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("sources_and_one_to_four_workers_required")
    cache = service.files.evidence_root / "molecular-summaries" / service.files.project_identity
    cache.mkdir(parents=True, exist_ok=True)

    def one(spec):
        row = {}
        try:
            if not isinstance(spec, dict) or not spec.get("level"):
                raise ValueError("explicit_summary_level_required")
            row = {
                key: spec[key]
                for key in ("path", "level", "engine", "segment_index", "candidate_id")
                if key in spec
            }
            engine = spec["engine"]
            version, reader = service.readers[engine]
            result = snapshot(service.files, cache, reader, version, spec, p.get("refresh", False))
            if (
                result["status"] == "available"
                and "candidate_id" in spec
                and (
                    not spec["candidate_id"]
                    or spec["candidate_id"] != result.get("echoed_candidate_id")
                )
            ):
                raise ValueError("candidate_title_missing_or_mismatched")
            if p.get("detail") == "compact":
                result.pop("printed_electronic", None)
            row.update(result)
        except (OSError, KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
            row.update(status="blocked", reason=str(exc))
        return row

    unique = {identity(spec): spec for spec in sources}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = dict(zip(unique, pool.map(one, unique.values()), strict=True))
    rows = [records[identity(spec)] for spec in sources]
    return {
        "schema_version": "molecular.summary.v1",
        "rows": rows,
        "unique_count": len(unique),
        "analysis_id": identity(
            [
                {k: v for k, v in row.items() if k not in ("parser_reused", "io", "delta")}
                for row in rows
            ]
        ),
        "scientifically_qualified": False,
    }
