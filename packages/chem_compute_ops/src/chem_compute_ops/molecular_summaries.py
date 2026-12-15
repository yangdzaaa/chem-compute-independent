"""Concurrent independent output snapshots. Changed bytes always invalidate a summary."""

import json
from concurrent.futures import ThreadPoolExecutor

from chem_compute_core.molecular_analysis import identity

from chem_compute_ops.project_field_store import ProjectFieldStore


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
            engine, path = spec["engine"], spec["path"]
            version, reader = service.readers[engine]
            raw, digest = service._source(path)
            row.update(sha256=digest, bytes=len(raw), reader=version)
            key = identity([version, engine, digest, spec.get("segment_index"), spec["level"]])
            target = cache / (key + ".json")
            reused = target.exists()
            if reused:
                result = json.loads(target.read_text())
            else:
                result = reader(
                    path, raw, segment_index=spec.get("segment_index"), summary_level=spec["level"]
                )
                ProjectFieldStore._write_cache(target, result)
            if "candidate_id" in spec and (
                not spec["candidate_id"] or spec["candidate_id"] != result.get("echoed_candidate_id")
            ):
                raise ValueError("candidate_title_missing_or_mismatched")
            row.update(result, parser_reused=reused, status="available")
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
            [{k: v for k, v in row.items() if k != "parser_reused"} for row in rows]
        ),
        "scientifically_qualified": False,
    }
