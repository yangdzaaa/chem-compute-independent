"""Read a completed elastic analysis receipt, never the latest file by timestamp."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from chem_compute_campaign.specialized_vasp_workflow import _load
from chem_compute_core.workflow_envelope import StageReceipt
from chem_compute_ops.project_authorization import assert_no_reparse_path
from chem_compute_ops.research_plan_store import ResearchPlanStore
from chem_compute_vasp.modeling.elastic import ElasticAnalysisRequest, ElasticAnalysisResult
from chem_compute_vasp.modeling.elastic_export import elastic_tables
from chem_compute_vasp.modeling.specialized import (
    inspect_elastic_series,
    specialized_analysis_calls,
)

_RECIPE = "vasp.elastic-lifecycle.v1"


def _digest(data: Any) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _analysis_record(root: Path, plan_id: str, plan: dict[str, Any]) -> tuple[StageReceipt, dict[str, Any]]:
    latest = plan.get("latest_receipt") or {}
    stages = [item for item in latest.get("stage_receipts", []) if item["stage_id"] == "analyze"]
    if plan.get("recipe_id") != _RECIPE or len(stages) != 1:
        raise ValueError("elastic_plan_analysis_receipt_required")
    stage = StageReceipt.model_validate(stages[0])
    if (stage.workflow_id != plan_id or stage.recipe_id != _RECIPE or stage.state != "completed"
            or stage.preview or not stage.output_parsed or not stage.integrity_passed
            or len(stage.output_refs) != 1):
        raise ValueError("elastic_plan_analysis_receipt_invalid")

    ref = stage.output_refs[0]
    parent = root / ".chem-compute" / "specialized" / plan_id
    assert_no_reparse_path(root, parent)
    # Use the lifecycle reader to resolve the exact digest across successive attempts.
    context = SimpleNamespace(project_root=root, workflow_id=plan_id, recipe_id=_RECIPE)
    record = _load(context, ref)
    if (not isinstance(record, dict) or record.get("kind") != "elastic"
            or len(record.get("results", [])) != 1):
        raise ValueError("elastic_plan_invalid_analysis_record")
    return stage, record


def inspect_archived_elastic(
    root: Path, spec: dict[str, Any], *, preflight: bool,
) -> dict[str, Any]:
    """Replay archived observations only. No live paths or authorization are inherited."""
    plan_id = spec["plan_id"]
    plan = ResearchPlanStore(root).read(plan_id)
    if plan is None:
        raise ValueError("elastic_plan_not_found")
    stage, record = _analysis_record(root, plan_id, plan)
    inputs = plan["recipe_inputs"]
    request = inputs["modeling_request"]
    report = inspect_elastic_series(root, request, preflight=True, cache=None, workers=1)
    points = report["points"]
    observations = record["observations"]
    if len(stage.input_refs) != len(points) or len(observations) != len(points):
        raise ValueError("elastic_plan_observation_count_mismatch")
    for point, row, source in zip(points, observations, stage.input_refs, strict=True):
        key = point["key"]
        if (row["key"] != key or source.stage_id != key + "-parse"
                or source.ref_id != "specialized-record:" + source.sha256
                or _digest(row) != source.sha256 or row["structure_sha256"] != point["structure_sha256"]
                or row["stress_unit"] != "GPa"
                or row["stress_conversion"] != "vasp_compressive_kbar_to_tensile_GPa:-0.1.v1"
                or row["artifact_hashes"]["OUTCAR"] != row["outcar_sha256"]
                or row["artifact_hashes"]["vasprun.xml"] != row["xml_sha256"]):
            raise ValueError("elastic_plan_observation_mismatch:" + key)
        point.update(
            stress_gpa=row["stress"], xml_sha256=row["xml_sha256"], outcar_sha256=row["outcar_sha256"],
            final_step_index=row["final_step_index"], observation_sha256=source.sha256,
        )

    [(_, args)] = specialized_analysis_calls("elastic", request, inputs["analysis_parameters"], observations)
    fit_input = ElasticAnalysisRequest.model_validate(args)
    raw = dict(record["results"][0])
    if raw.pop("status", None) != "ok" or raw.pop("operation", "elastic_analysis") != "elastic_analysis":
        raise ValueError("elastic_plan_fit_not_completed")
    raw.pop("decision_context", None)
    fit = ElasticAnalysisResult.model_validate(raw)
    matrix = np.asarray(fit.voigt_stiffness_gpa)
    if (fit.input_sha256 != _digest(fit_input.model_dump(mode="json", exclude={"decision_context"}))
            or fit.strain_count != len(observations) - 1 or matrix.shape != (6, 6)
            or not np.isfinite(matrix).all()):
        raise ValueError("elastic_plan_fit_input_mismatch")

    digest = stage.output_refs[0].sha256
    report.update(
        source="archived_analysis", plan_id=plan_id, analysis_attempt_id=stage.attempt_id,
        plan_status=plan["latest_receipt"]["status"], analysis_record_sha256=digest,
        live_files_checked=False, scheduler_submit_performed=False,
    )
    if preflight:
        selected = spec.get("point_keys", [point["key"] for point in points])
        subset = [point for point in points if point["key"] in selected]
        if not subset or len(subset) != len(selected):
            raise ValueError("elastic_point_keys_unknown_or_duplicate")
        execution = inputs["execution"]
        for point in subset:
            bundle = point["input_bundle_arguments"]
            for name in ("potential_family", "potential_mapping", "kpoints_strategy", "kpoints", "incar_overrides"):
                if execution.get(name) is not None:
                    bundle[name] = execution[name]
        return dict(report, points=subset)

    for point in points:
        del point["input_bundle_arguments"]
    for point, change in zip(points[1:], args["stress_tensors"], strict=True):
        point["stress_change_gpa"] = change
    analysis = fit.model_dump(mode="json", exclude={"decision_context"})
    report.update(mode="acceptance", analysis=analysis)
    report.update(elastic_tables(points, analysis, plan_id=plan_id, record_hash=digest))
    return report
