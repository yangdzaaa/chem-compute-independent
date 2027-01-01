"""Bounded projections and inline export for a completed explanation."""

import csv
import hashlib
import io
import json

from chem_compute_ml.matrix_regression import digest

_PAGE_METADATA = {"request_sha256", "cache_status", "page_sha256", "report_sha256"}


def project_report(analysis, request, request_sha, analysis_sha, cache_status):
    if request.expected_analysis_sha256 and analysis_sha != request.expected_analysis_sha256:
        raise ValueError("explanation_analysis_digest_mismatch")
    selected = analysis["holdout_comparisons"].get(request.detail_holdout, analysis)
    if request.detail_fold is not None and request.detail_fold not in {
        fold["fold"] for fold in selected.get("fold_reports", [])
    }:
        raise ValueError("unknown_explanation_detail_fold")
    primary_detail = request.detail_fold if request.detail_holdout is None else None
    report = _project_section(analysis, request, detail_fold=primary_detail)
    if "local" in report:
        local = report["local"]
        start = request.local_offset
        stop = start + request.local_limit
        report["local"] = local[start:stop]
        report["local_page"] = dict(
            total=len(local),
            offset=start,
            returned=len(report["local"]),
            next_offset=stop if stop < len(local) else None,
        )
    if "group_errors" in report:
        groups = report["group_errors"]
        records = groups["records"]
        start = request.group_error_offset
        stop = start + request.group_error_limit
        page = records[start:stop]
        report["group_errors"] = dict(
            groups, records=page, page=dict(
                total=len(records), offset=start, returned=len(page),
                next_offset=stop if stop < len(records) else None,
            ),
        )
    if report["portable_replay"] and report["portable_replay"]["candidates"]:
        replay = report["portable_replay"].copy()
        candidates = replay["candidates"].copy()
        records = candidates["records"]
        start = request.candidate_offset
        stop = start + request.candidate_limit
        candidates.update(
            records=records[start:stop],
            page=dict(
                total=len(records),
                offset=start,
                returned=len(records[start:stop]),
                next_offset=stop if stop < len(records) else None,
            ),
        )
        if isinstance(candidates.get("multi_model_ranking"), dict) and "records" in candidates["multi_model_ranking"]:
            multi = candidates["multi_model_ranking"].copy()
            multi_records = multi["records"]
            multi.update(
                records=multi_records[start:stop],
                page=dict(
                    total=len(multi_records),
                    offset=start,
                    returned=len(multi_records[start:stop]),
                    next_offset=stop if stop < len(multi_records) else None,
                ),
            )
            candidates["multi_model_ranking"] = multi
        if isinstance(candidates.get("multi_model_ranking"), dict):
            multi = candidates["multi_model_ranking"].copy()
            if request.compact and len(records) > 1000 and "cohorts" in multi:
                multi["pareto_front_count"] = len(multi.pop("pareto_front_ids"))
                multi["objectives"] = _large_pool_objectives(multi["objectives"])
                multi["cohorts"] = [
                    dict(
                        {key: value for key, value in cohort.items()
                         if key not in {"eligible_ids", "pareto_front_ids", "objectives"}},
                        pareto_front_count=len(cohort["pareto_front_ids"]),
                        objectives=_large_pool_objectives(cohort["objectives"]),
                    )
                    for cohort in multi["cohorts"]
                ]
            pairs = []
            start = request.relative_offset
            stop = start + request.relative_limit
            for pair in multi.get("relative_decomposition", []):
                records = pair.get("records", [])
                page_pair = pair.copy()
                page_pair["records"] = records[start:stop]
                page_pair["page"] = dict(
                    total=len(records),
                    offset=start,
                    returned=len(page_pair["records"]),
                    next_offset=stop if stop < len(records) else None,
                )
                pairs.append(page_pair)
            if "relative_decomposition" in multi:
                multi["relative_decomposition"] = pairs
            candidates["multi_model_ranking"] = multi
        if candidates["ranking"] and request.compact and not request.include_ranking_boundary_members:
            candidates["ranking"] = _compact_ranking(candidates["ranking"])
        replay["candidates"] = candidates
        report["portable_replay"] = replay
    report.update(
        request_sha256=request_sha,
        analysis_sha256=analysis_sha,
        holdout_comparisons={
            key: _project_section(
                value,
                request,
                include_effects=request.include_comparison_effects or key == request.detail_holdout,
                include_folds=not request.compact or key == request.detail_holdout,
                detail_fold=request.detail_fold if key == request.detail_holdout else None,
            )
            for key, value in analysis["holdout_comparisons"].items()
        },
    )
    report["page_sha256"] = digest(_page_content(report))
    if request.expected_page_sha256 and request.expected_page_sha256 != report["page_sha256"]:
        raise ValueError("explanation_page_digest_mismatch")
    if request.show_cache_status:
        report["cache_status"] = cache_status
    if request.export_format:
        report = _export(report, request.export_format)
    report["report_sha256"] = digest(report)
    size = len(json.dumps(report, ensure_ascii=True, allow_nan=False).encode())
    if size > request.max_output_bytes:
        raise ValueError(
            f"explanation_output_budget_exceeded: bytes={size}, max_output_bytes={request.max_output_bytes}; use an effect page or compact output"
        )
    return report


def _large_pool_objectives(objectives):
    return {
        name: dict(
            objective, boundary={
                key: value for key, value in objective["boundary"].items() if key != "near_boundary"
            }
        )
        for name, objective in objectives.items()
    }


def _compact_ranking(ranking):
    if "feature_families" in ranking:
        return dict(ranking, feature_families={
            name: _compact_ranking(report) for name, report in ranking["feature_families"].items()
        })
    cohorts = []
    for cohort in ranking["cohorts"]:
        projected = cohort.copy()
        for key in ("boundary_before", "boundary_after"):
            if key in cohort:
                projected[key] = {name: value for name, value in cohort[key].items()
                                  if name != "near_boundary"}
        cohorts.append(projected)
    return dict(ranking, cohorts=cohorts)


def _page_content(report):
    return {key: value for key, value in report.items() if key not in _PAGE_METADATA}


def _project_section(
    section, request, *, include_effects=True, include_folds=True, detail_fold=None
):
    if "effects" not in section:
        return section.copy()
    report = {key: value for key, value in section.items() if key != "holdout_comparisons"}
    full = section["effects"]
    start = request.effect_offset
    stop = len(full) if request.effect_limit is None else start + request.effect_limit
    page = full[start:stop] if include_effects else []
    report["effects"] = page
    report["fold_count"] = len(section["fold_reports"])
    if not include_folds:
        report["fold_reports"] = []
    report["effect_page"] = dict(
        total=len(full),
        offset=start,
        returned=len(page),
        next_offset=stop if include_effects and stop < len(full) else None,
        omitted=not include_effects,
    )
    if detail_fold is not None:
        report["fold_reports"] = [
            fold for fold in report["fold_reports"] if fold["fold"] == detail_fold
        ]
        report["effects"] = [
            dict(item, by_fold=[row for row in item["by_fold"] if row["fold"] == detail_fold])
            for item in page
        ]
    elif not request.compact:
        return report
    else:
        report["effects"] = [
            {key: value for key, value in item.items() if key != "by_fold"} for item in page
        ]
        hidden = {"training_ids", "evaluation_ids", "conditioning_bins"}
        report["fold_reports"] = [
            {key: value for key, value in fold.items() if key not in hidden}
            for fold in report["fold_reports"]
        ]
    if request.compact and report.get("matrix_evidence") is not None:
        report["matrix_evidence"] = {
            key: value
            for key, value in report["matrix_evidence"].items()
            if key not in {"provenance", "trainable_samples"}
        }
    return report


def _export(report, format_):
    if format_ == "json":
        stable = dict(_page_content(report), page_sha256=report["page_sha256"])
        content = json.dumps(stable, ensure_ascii=True, sort_keys=True, allow_nan=False)
        media_type = "application/json"
    else:
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(
            [
                "evaluation_scope",
                "holdout",
                "kind",
                "features_json",
                "unit",
                "status",
                "rows",
                "groups",
                "delta_group_mae",
                "interval_lower",
                "interval_upper",
                "interval_status",
                "supported_folds",
                "descriptive_fold_sd",
                "analysis_sha256",
                "page_sha256",
                "target",
                "feature_units_json",
                "regression_request_sha256",
            ]
        )
        # Effects are expressed in target units, not the units of the
        # perturbed descriptors. Joint contrasts carry their own name order.
        units = {column["name"]: column["unit"] for column in report["feature_columns"]}
        target = report["target"]["name"]
        if target.lstrip().startswith(("=", "+", "-", "@", "'")):
            target = "'" + target
        effect_count = 0
        for holdout, section in [("primary", report), *report["holdout_comparisons"].items()]:
            for effect in section.get("effects", []):
                effect_count += 1
                interval = effect["interval"] or {}
                unit = effect["unit"]
                if unit.lstrip().startswith(("=", "+", "-", "@")):
                    unit = "'" + unit
                writer.writerow(
                    [
                        report["evaluation_scope"],
                        holdout,
                        effect["kind"],
                        json.dumps(effect["features"], ensure_ascii=True),
                        unit,
                        effect["status"],
                        effect["rows"],
                        effect["groups"],
                        effect["delta_group_mae"],
                        interval.get("lower"),
                        interval.get("upper"),
                        effect["interval_status"],
                        effect["cross_fold_consistency"]["supported_fits"],
                        effect["cross_fold_consistency"]["descriptive_fold_sd"],
                        report["analysis_sha256"],
                        report["page_sha256"],
                        target,
                        json.dumps([units[name] for name in effect["features"]], ensure_ascii=True),
                        report["regression_request_sha256"],
                    ]
                )
        if not effect_count:
            writer.writerow(
                [
                    report["evaluation_scope"],
                    "primary",
                    "empty_page",
                    "[]",
                    *([""] * 10),
                    report["analysis_sha256"],
                    report["page_sha256"],
                    target,
                    "[]",
                    report["regression_request_sha256"],
                ]
            )
        content = buffer.getvalue()
        media_type = "text/csv"
    metadata = {
        key: report[key]
        for key in (
            "schema_version",
            "evaluation_scope",
            "request_sha256",
            "analysis_sha256",
            "page_sha256",
            "effect_page",
        )
    }
    if "cache_status" in report:
        metadata["cache_status"] = report["cache_status"]
    metadata["comparison_effect_pages"] = {
        key: value["effect_page"]
        for key, value in report["holdout_comparisons"].items()
        if "effect_page" in value
    }
    return dict(
        **metadata,
        export=dict(
            format=format_,
            media_type=media_type,
            content=content,
            sha256=hashlib.sha256(content.encode()).hexdigest(),
        ),
    )


def read_explanation_export(receipt, *, expected_sha256, expected_page_sha256):
    """Decode a retained export using the caller's independently retained content and page hashes."""
    artifact = receipt.get("export")
    if not isinstance(artifact, dict) or not isinstance(artifact.get("content"), str):
        raise ValueError("invalid_explanation_export")
    content = artifact["content"]
    if (
        hashlib.sha256(content.encode()).hexdigest() != expected_sha256
        or artifact.get("sha256") != expected_sha256
    ):
        raise ValueError("explanation_export_digest_mismatch")
    if receipt.get("page_sha256") != expected_page_sha256:
        raise ValueError("explanation_page_digest_mismatch")
    if (artifact.get("format"), artifact.get("media_type")) == ("json", "application/json"):
        report = json.loads(content)
        if (
            not isinstance(report, dict)
            or report.get("page_sha256") != expected_page_sha256
            or digest(_page_content(report)) != expected_page_sha256
            or report.get("analysis_sha256") != receipt.get("analysis_sha256")
            or report.get("effect_page") != receipt.get("effect_page")
        ):
            raise ValueError("explanation_page_digest_mismatch")
        return report
    if (artifact.get("format"), artifact.get("media_type")) == ("csv", "text/csv"):
        reader = csv.DictReader(io.StringIO(content, newline=""))
        if not {"analysis_sha256", "page_sha256", "features_json"} <= set(reader.fieldnames or []):
            raise ValueError("invalid_explanation_export")
        rows = list(reader)
        if not rows or any(
            row["page_sha256"] != expected_page_sha256
            or row["analysis_sha256"] != receipt.get("analysis_sha256")
            for row in rows
        ):
            raise ValueError("explanation_page_digest_mismatch")
        comparison_pages = receipt.get("comparison_effect_pages", {})
        if not isinstance(comparison_pages, dict) or "primary" in comparison_pages:
            raise ValueError("invalid_explanation_export")
        pages = {"primary": receipt.get("effect_page"), **comparison_pages}
        if any(
            not isinstance(page, dict)
            or type(page.get("returned")) is not int
            or page["returned"] < 0
            for page in pages.values()
        ):
            raise ValueError("invalid_explanation_export")
        counts = {holdout: 0 for holdout in pages}
        if (
            len(rows) == 1
            and rows[0].get("kind") == "empty_page"
            and not any(p["returned"] for p in pages.values())
        ):
            return []
        for row in rows:
            if row.get("kind") == "empty_page" or row.get("holdout") not in counts:
                raise ValueError("invalid_explanation_export")
            counts[row["holdout"]] += 1
        if any(counts[holdout] != page["returned"] for holdout, page in pages.items()):
            raise ValueError("explanation_export_row_count_mismatch")
        return rows
    raise ValueError("invalid_explanation_export_format")
