"""Bounded projections and inline export for a completed explanation."""

import csv
import hashlib
import io
import json

from chem_compute_ml.matrix_regression import digest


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
        stable = {
            key: value
            for key, value in report.items()
            if key not in {"request_sha256", "cache_status"}
        }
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
            ]
        )
        for holdout, section in [("primary", report), *report["holdout_comparisons"].items()]:
            for effect in section.get("effects", []):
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
