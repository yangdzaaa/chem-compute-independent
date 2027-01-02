"""Read one pinned project-local grouped regression receipt, never a serialized Python model."""

import csv
from collections.abc import Callable
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.active_learning import MlActiveLearningBridgeRequest
from chem_compute_ml.candidate_predictions import check_prospective_pool
from chem_compute_ml.electronic_table import project_table
from chem_compute_ml.grouped_csv import (
    MAX_TABLE_BYTES,
    CandidateCsv,
    CsvReference,
    JoinedCsv,
    ProspectiveCandidate,
    ProspectiveCsv,
    check_training_table,
    expand_pool,
    prospective_csv_review,
    prospective_review,
)
from chem_compute_ml.grouped_parity import budget_guidance, grouped_parity
from chem_compute_ml.grouped_regression import GroupedRegression, _dataset_version, label_provenance
from chem_compute_ml.json_records import parse_json_record
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.regression_cache import RegressionCache
from pydantic import BaseModel, ConfigDict, Field

from servers.ml_data import _check_dataset_paths

_MAX_BYTES = 32 * 1024 * 1024
_TRAINING_SNAPSHOTS = RegressionCache()
_SAVED_MODELS = ("grouped_rf_json_v1", "grouped_sissopp_formula_v1", "grouped_pysr_formula_v1")


class SavedRegression(BaseModel):
    """Reference to the saved receipt or successful evaluation result of a grouped regression."""

    model_config = ConfigDict(extra="forbid", strict=True)
    receipt_path: str = Field(min_length=1)
    expected_file_sha256: str = Field(pattern="^[0-9a-f]{64}$")


CONTRAST_H_CONTACT = {"NOH": "O", "NHO": "N"}


class _EndpointPins(SavedRegression):
    """Explicit initial assignment and final-frame pin; never derive species or site from paths."""

    sample_id: str = Field(min_length=1)
    layer: str = Field(min_length=1)
    facet: str = Field(min_length=1)
    site: str = Field(min_length=1)
    initial_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    final_sha256: str = Field(pattern="^[a-f0-9]{64}$")


class ContrastEndpoint(_EndpointPins):
    contact_pairs_1based: list[list[int]] = Field(min_length=1)
    hydrogen_owners_1based: list[list[int]]


class PreflightEndpoint(_EndpointPins):
    """Pin the initial structure_adsorption_preflight result separately from the final VASP assessment."""

    initial_preflight_path: str = Field(min_length=1)
    initial_preflight_sha256: str = Field(pattern="^[a-f0-9]{64}$")


def _preflight_assignment(project: Path, entry: JsonDict) -> ContrastEndpoint:
    """Translate the measured zero-based graph of a single NOH/NHO, never the requested bond list."""
    ref = PreflightEndpoint.model_validate(entry)
    start = _read_project_json(project, SavedRegression(
        receipt_path=ref.initial_preflight_path, expected_file_sha256=ref.initial_preflight_sha256,
    ))
    if start.get("source_poscar_sha256") != ref.initial_sha256:
        raise ValueError("contrast_preflight_initial_frame_mismatch")
    graph = start.get("adsorption")
    if (not isinstance(graph, dict) or start.get("status") not in ("ok", "review")
            or start.get("problems") != [] or start.get("unassigned_indices") != []
            or start.get("review_reasons") not in ([], ["adsorbate_bond_pairs_not_provided"])
            or any(graph.get(k) != [] for k in ("incomplete", "unknown_pairs", "short"))):
        raise ValueError("contrast_preflight_unresolved_geometry")
    symbols, counts = start.get("symbols"), start.get("counts")
    ads, slab = start.get("adsorbate_indices"), start.get("slab_indices")
    if (not isinstance(symbols, list) or not isinstance(counts, list)
            or not isinstance(ads, list) or not isinstance(slab, list)
            or len(symbols) != len(counts) or not all(isinstance(s, str) for s in symbols)
            or not all(type(n) is int and n > 0 for n in counts)
            or len(ads) != 3 or not all(type(i) is int for i in ads + slab)
            or sum(counts) != start.get("atom_count") or sum(counts) != len(ads + slab)
            or sorted(ads + slab) != list(range(len(ads + slab)))):
        raise ValueError("contrast_preflight_invalid_atom_map")
    atoms = [s for s, count in zip(symbols, counts, strict=True) for _ in range(count)]
    indices = {atoms[i]: i for i in ads}
    if set(indices) != {"N", "O", "H"} or ref.layer not in CONTRAST_H_CONTACT:
        raise ValueError("contrast_preflight_requires_single_NOH_or_NHO")
    h, owner = indices["H"], indices[CONTRAST_H_CONTACT[ref.layer]]
    bonds, contacts = graph.get("bonds"), graph.get("contacts")
    if (not isinstance(bonds, list) or not isinstance(contacts, list) or not contacts or len(bonds) != 2
            or not all(isinstance(p, list) and len(p) == 2 and all(type(i) is int for i in p) for p in bonds + contacts)
            or any(i not in ads or j not in slab for i, j in contacts)
            or {frozenset(p) for p in bonds} != {frozenset((indices["N"], indices["O"])), frozenset((h, owner))}):
        raise ValueError("contrast_preflight_contact_or_hydrogen_mismatch")
    return ContrastEndpoint(
        **ref.model_dump(exclude={"initial_preflight_path", "initial_preflight_sha256"}),
        contact_pairs_1based=[[i + 1, j + 1] for i, j in contacts], hydrogen_owners_1based=[[h + 1, owner + 1]],
    )


def contrast_endpoints(project: Path, entries: list[JsonDict]) -> dict[tuple[str, str], JsonDict]:
    from chem_compute_core.energy_evidence import (
        endpoint_preserved,
        energy_evidence_issue,
        species_metric_issue,
    )

    checks: dict[tuple[str, str], JsonDict] = {}
    seen = set()
    for entry in entries:
        automatic = "initial_preflight_path" in entry
        ref = _preflight_assignment(project, entry) if automatic else ContrastEndpoint.model_validate(entry)
        key = (ref.sample_id, ref.layer)
        if key in checks or ref.final_sha256 in seen:
            raise ValueError("duplicate_contrast_endpoint_or_assignment")
        seen.add(ref.final_sha256)
        for pairs in (ref.contact_pairs_1based, ref.hydrogen_owners_1based):
            if any(len(pair) != 2 or min(pair) < 1 for pair in pairs):
                raise ValueError("contrast_endpoint_requires_one_based_pairs")
        result = _read_project_json(project, ref)
        record = result.get("scientific_assessment", result)
        if not isinstance(record, dict):
            raise ValueError("missing_contrast_endpoint_assessment")
        identity = record.get("endpoint_identity") or {}
        frame = record.get("endpoint_structure") or {}
        geometry = record.get("geometry") or {}
        contact = geometry.get("surface_contact") if isinstance(geometry, dict) else None
        if not all(isinstance(v, dict) for v in (identity, frame, geometry, contact or {})):
            raise ValueError("malformed_contrast_endpoint_assessment")
        contact = contact or {}
        blockers: list[str] = []
        if not endpoint_preserved(identity, require_complete=True) or record.get("retain_original_label") is not True:
            blockers.append("original_label_not_retained")
        if (identity.get("reference_sha256") != ref.initial_sha256
                or identity.get("source_poscar_sha256") != ref.final_sha256
                or frame.get("sha256") != ref.final_sha256 or frame.get("matches_output_frame") is not True):
            blockers.append("endpoint_frame_mismatch")
        if (contact.get("state") != "retained" or contact.get("internal_graph_connected") is not True
                or contact.get("initial_pairs_1based") != ref.contact_pairs_1based
                or contact.get("final_pairs_1based") != ref.contact_pairs_1based):
            blockers.append("surface_contact_changed_or_unverified")
        owners = geometry.get("hydrogen_assignments")
        if (not isinstance(owners, list) or any(not isinstance(h, dict) or h.get("state") != "retained" for h in owners)
                or any([[h.get("h_1based"), h.get(field)] for h in owners] != ref.hydrogen_owners_1based
                       for field in ("initial_owner_1based", "owner_1based"))):
            blockers.append("hydrogen_owner_changed_or_unverified")
        checks[key] = dict(
            **ref.model_dump(exclude={"receipt_path"}), classification=identity.get("classification"),
            **({"initial_preflight_sha256": entry["initial_preflight_sha256"]} if automatic else {}),
            observed_initial_sha256=identity.get("reference_sha256"), observed_final_sha256=frame.get("sha256"),
            contact_state=contact.get("state"), final_contacts=contact.get("final_pairs_1based"),
            identity_blockers=blockers, assessment_blockers=record.get("blockers"),
            qualification_blockers=result.get("blockers"),
            qualification_passed=(
                result.get("status") == record.get("status") == "accepted"
                and result.get("blockers") == record.get("blockers") == []
                and record.get("project_original_species_metric_eligible") is True
                and record.get("stage") == "relax" and not record.get("simulation_only")
                and record.get("numerical_convergence") == {"electronic": True, "ionic": True}
                and energy_evidence_issue(record) is None and species_metric_issue(record) is None
            ),
        )
    return checks


class EmtRefit(BaseModel):
    """Refit a fixed-split mixed RF from its saved training and checked feedback receipts."""

    model_config = SavedRegression.model_config
    operation: Literal["grouped_regression_v1"]
    before: SavedRegression
    emt_feedback: SavedRegression


class SavedSparseLayer(SavedRegression):
    """One exported forest in a saved sparse_multiobjective_v1 panel."""

    layer: str = Field(min_length=1)


class SavedJointRegression(SavedRegression):
    """Complete multiobjective_matrix_v1 training receipt with data-only forests or formulas."""


class SavedElectronic(SavedRegression):
    """Pinned project JSON result from electronic-post/sumo_band_dos_render."""


class SavedPrediction(SavedRegression):
    """Pinned successful predict_grouped_v1 result with a single-target acquisition plan."""


class SavedPricePool(SavedPrediction):
    """Priced rows only, from a confirmed worksheet for the same continuation pool."""

    expected_plan_sha256: str = Field(pattern="^[a-f0-9]{64}$")


class ElectronicTable(SavedElectronic):
    operation: Literal["electronic_table_v1"]
    samples: list[str] | None = Field(default=None, min_length=1)
    features: list[str] | None = Field(default=None, min_length=1)


def saved_table(project: Path, request: JsonDict) -> JsonDict:
    source = ElectronicTable.model_validate(request)
    try:
        return project_table(
            _read_project_json(project, source), source.expected_file_sha256, source.samples, source.features,
        )
    except (AttributeError, IndexError, KeyError, TypeError, csv.Error) as exc:
        raise ValueError("malformed_saved_electronic_table") from exc


class ResidualReview(BaseModel):
    """Optional descriptive subset only. Both thresholds use the original target unit."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    limit: int = Field(default=10, ge=1, le=100)
    min_absolute_error: float = Field(default=0, ge=0)
    label_tolerance: float | None = Field(default=None, ge=0)


class ProspectiveGuard(SavedRegression):
    """Pinned inputs for recomputing a family review, not caller-supplied verdicts."""

    scope: Literal["out_of_fold", "independent_test"]
    source_table: JoinedCsv | None = None
    prospective_candidates: ProspectiveCsv
    review_ref: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")


class GroupedParity(SavedRegression):
    """Report retained OOF or independent predictions without fitting or running the estimator."""

    operation: Literal["grouped_parity_v1"]
    scope: Literal["out_of_fold", "independent_test"]
    layer: str | None = Field(default=None, min_length=1)
    expected_formula_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    source_table: JoinedCsv | None = None
    review: ResidualReview | None = None
    prospective_candidates: Annotated[list[ProspectiveCandidate], Field(min_length=1, max_length=128)] | ProspectiveCsv | None = None
    compare_to: SavedRegression | None = None
    feedback_round: bool = False
    feedback_evidence: SavedRegression | None = Field(
        default=None, description="Pinned mixed-table prediction result with follow_up plan and EMT feedback.",
    )
    linear_feature: str | None = Field(default=None, min_length=1)
    evaluation_weights: dict[str, Annotated[float, Field(gt=0, le=1e12)]] = Field(default_factory=dict)
    export_format: Literal["csv", "svg", "aligned_csv"] | None = None
    plot: Literal["parity", "absolute_error"] = "parity"


def previous_sparse_panel(project: Path, locator: JsonDict) -> JsonDict:
    source = SavedRegression.model_validate(locator)
    data = _read_project_json(project, source)
    # The router marks a successful sparse inventory blocked if no layer
    # can be evaluated. Reopen it for review/completion only, never inference.
    if data.get("result_status") == "blocked":
        body = data.get("result")
        receipt = body.get("receipt") if isinstance(body, dict) else None
        layers = receipt.get("layers") if isinstance(receipt, dict) else None
        if not (
            data.get("call_status") == "ok" and isinstance(layers, dict) and layers
            and body.get("metric_origin") == "not_evaluable" and receipt.get("fitted_layers") == []
            and body.get("training_executed") is False and body.get("evaluation_executed") is False
            and all(isinstance(row, dict) and row.get("status") == "not_evaluable" for row in layers.values())
        ):
            raise ValueError("invalid_saved_regression_envelope")
        data = body
    return _receipt(data, operation="sparse_multiobjective_v1")


def read_feedback(project: Path, source: SavedRegression) -> JsonDict:
    stored = _read_project_json(project, source)
    if "receipt" in stored or "result" in stored:
        stored = _receipt(stored, operation="predict_grouped_v1")
    return dict(
        plan=stored["candidate_table"]["follow_up"] if "candidate_table" in stored else stored["plan"],
        evidence=stored["emt_feedback"] if "emt_feedback" in stored else stored["feedback"],
        file_sha256=source.expected_file_sha256,
    )


def parity_report(project: Path, request: JsonDict) -> JsonDict:
    options = GroupedParity.model_validate(request)
    if options.plot == "absolute_error" and options.export_format != "svg":
        raise ValueError("absolute_error_plot_requires_svg")
    if options.compare_to and options.linear_feature is not None:
        raise ValueError("parity_choose_saved_comparison_or_linear_reference")
    if options.layer is not None and (options.source_table or options.compare_to):
        raise ValueError("saved_sparse_use_layer_scope_and_export_only")
    receipt = _receipt(
        _read_project_json(project, options), operation="sparse_multiobjective_v1" if options.layer else None,
    )
    if options.expected_formula_sha256:
        _validated_training(receipt, options.expected_formula_sha256)
    comparison = (
        (_read(project, options.compare_to), options.compare_to.expected_file_sha256)
        if options.compare_to else None
    )
    feedback = None
    if options.feedback_round and "table_audit" in receipt and "matrix" not in receipt and not options.feedback_evidence:
        raise ValueError("mixed_feedback_comparison_requires_feedback_evidence")
    if options.feedback_evidence:
        if not options.feedback_round or options.scope != "independent_test" or not comparison:
            raise ValueError("feedback_comparison_requires_independent_test_and_parent")
        for fit in (receipt, comparison[0]):
            _validated_training(fit, fit["artifact_sha256"])
        feedback = read_feedback(project, options.feedback_evidence)
    table_sha = None
    if options.source_table is not None:
        source = options.source_table
        check_training_table(receipt, source, partial(read_table, project))
        table_sha = source.expected_file_sha256
    if options.prospective_candidates and (
        options.layer or options.compare_to or options.linear_feature or options.expected_formula_sha256
    ):
        raise ValueError("prospective_review_requires_one_stored_regression_without_refit")
    report = grouped_parity(
        receipt, options.expected_file_sha256, options.scope,
        options.evaluation_weights, options.export_format, options.linear_feature, table_sha, comparison, options.plot, options.feedback_round,
        review=options.review.model_dump() if options.review else None, layer=options.layer,
        formula=options.expected_formula_sha256 is not None, feedback=feedback,
    )
    if candidates := options.prospective_candidates:
        batch = GroupedRegression.model_validate(receipt["request"])
        report["prospective_review"] = (
            prospective_csv_review(batch, candidates, read_table(project, candidates))
            if isinstance(candidates, ProspectiveCsv) else prospective_review(batch, candidates)
        )
        if isinstance(candidates, ProspectiveCsv):
            review = report["prospective_review"]
            review["candidate_pool_ref"] = digest({
                "regression": options.expected_file_sha256, "pool": review["file_sha256"],
                "records": review["records"],
            })
            review["prospective_guard"] = options.model_dump(
                include=set(ProspectiveGuard.model_fields), exclude_none=True,
            )
            review["prospective_guard"]["review_ref"] = review["candidate_pool_ref"]
    return report


def protect_prospective_round(
    project: Path, pins: JsonDict, request: MlActiveLearningBridgeRequest,
) -> tuple[MlActiveLearningBridgeRequest, JsonDict]:
    """Reopen both inputs. Only identity links, never held-out errors, inform the veto."""
    from chem_compute_ml.round_budget import prospective_exclusions

    guard = ProspectiveGuard.model_validate(pins)
    options = guard.model_dump(exclude={"review_ref"})
    review = parity_report(project, dict(operation="grouped_parity_v1", **options))["prospective_review"]
    # Imported predictions already pin their original pool reference. Never
    # rewrite it or the prediction file to insert a later family-review digest.
    imported = request.candidate_predictions
    if guard.review_ref and guard.review_ref != review["candidate_pool_ref"]:
        raise ValueError("prospective_guard_stale_review_ref:refresh_grouped_parity_v1")
    expected = guard.review_ref if imported and guard.review_ref else request.candidate_pool_ref
    if not request.round_budget or expected != review["candidate_pool_ref"]:
        raise ValueError("prospective_guard_requires_budget_and_matching_review_candidate_pool_ref")
    scores = request.benchmark_payload.get("candidate_scores")
    held = set()
    if imported:
        check_prospective_pool(imported.request, review["records"])
        scores = [row.model_dump() for row in imported.candidate_scores]
        held = {key for key, reason in imported.eligibility_exclusions.items() if reason == "held_out"}
    excluded = prospective_exclusions(request.round_budget, review["records"], scores, held)
    budget = request.round_budget.model_copy(update={"exclude_candidates": excluded})
    return request.model_copy(update={
        "round_budget": budget,
        "source_refs": [
            *request.source_refs, f"prospective_review:{expected}",
            f"prospective_regression:{guard.expected_file_sha256}",
            f"prospective_pool:{guard.prospective_candidates.expected_file_sha256}",
        ],
    }), review


def _checked_bytes(project: Path, source: SavedRegression) -> tuple[bytes, str]:
    kind = ("electronic" if isinstance(source, SavedElectronic)
            else "prediction" if isinstance(source, SavedPrediction) else "regression")
    path = Path(source.receipt_path)
    if path.suffix.lower() != ".json":
        raise ValueError(f"saved_{kind}_requires_project_json")
    _check_dataset_paths(project, {source.receipt_path})
    try:
        with path.open("rb") as stream:
            content = stream.read(_MAX_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"saved_{kind}_file_unavailable") from exc
    if len(content) > _MAX_BYTES:
        raise ValueError(f"saved_{kind}_exceeds_32_mib")
    if sha256(content).hexdigest() != source.expected_file_sha256:
        raise ValueError(f"saved_{kind}_file_digest_mismatch")
    return content, kind


def _read_project_json(project: Path, source: SavedRegression) -> JsonDict:
    return _parse(*_checked_bytes(project, source))


def _parse(content: bytes, kind: str) -> JsonDict:
    try:
        data = parse_json_record(content.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"invalid_saved_{kind}_json") from exc
    return data


def _saved_selection(project: Path, source: SavedPrediction, expected: str | None, target: JsonDict | None) -> JsonDict:
    data = _read_project_json(project, source)
    if "result" in data:
        if data.get("result_status", "ok") != "ok" or not isinstance(data["result"], dict):
            raise ValueError("invalid_saved_prediction_envelope")
        data = data["result"]
    receipt = data.get("receipt")
    if (
        data.get("schema_version") != "chem.compute.ml.preview-operation.v1"
        or data.get("status") != "ok" or data.get("operation") != "predict_grouped_v1"
        or not isinstance(receipt, dict) or not isinstance(receipt.get("acquisition"), dict)
    ):
        raise ValueError("saved_prediction_requires_acquisition")
    plan = receipt["acquisition"]
    if (
        plan.get("artifact_sha256") != receipt.get("artifact_sha256")
        or plan.get("plan_sha256") != expected
        or (target is not None and receipt.get("target") != target)
    ):
        raise ValueError("saved_prediction_plan_mismatch")
    return receipt


def reopen_prices(project: Path, request: JsonDict) -> tuple[JsonDict, str]:
    """Only rejoin costs and identities. The predictor independently rebinds the complete priced pool."""
    settings = request["acquisition"]
    if not settings.get("continuation"):
        raise ValueError("saved_prices_require_continuation")
    source = SavedPricePool.model_validate(settings["rows"])
    receipt = _saved_selection(project, source, source.expected_plan_sha256, request["artifact"]["target"])
    plan = receipt["acquisition"]
    sheet = receipt.get("selection_sheet")
    if not isinstance(sheet, dict) or not isinstance(sheet.get("priced_rows"), list):
        raise ValueError("saved_prices_require_confirmed_sheet: reuse original confirmed acquisition.rows, not a later plan")
    if (
        digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != source.expected_plan_sha256
        or plan.get("cost_unit") != settings.get("cost_unit")
    ):
        raise ValueError("saved_prices_plan_or_cost_unit_mismatch")
    return dict(request, acquisition=dict(settings, rows=sheet["priced_rows"])), plan["pool_sha256"]


def _reopen_plans(project: Path, request: JsonDict) -> JsonDict:
    """Read only explicit caller pins, never paths inside a prediction result."""
    current = request.get("feedback")
    expanded = request.copy()
    parent, field = expanded, "feedback"
    remaining = 2 * _MAX_BYTES
    while isinstance(current, dict):
        node = current.copy()
        parent[field] = node
        ref = current.get("plan")
        if isinstance(ref, dict) and "receipt_path" in ref:
            source = SavedPrediction.model_validate(ref)
            _check_dataset_paths(project, {source.receipt_path})
            remaining -= Path(source.receipt_path).stat().st_size
            if remaining < 0:
                raise ValueError("saved_prediction_history_exceeds_64_mib")
            receipt = _saved_selection(project, source, current.get("expected_plan_sha256"), request.get("target"))
            plan = receipt["acquisition"]
            # bind_feedback still rehashes the plan and checks the exact parent
            # request, selected identities, costs, split and actual incoming labels.
            node["plan"] = plan
        parent, field, current = node, "previous", current.get("previous")
    return expanded


def reopen_electronic(project: Path, request: JsonDict) -> tuple[JsonDict, JsonDict | None]:
    """Expand each referenced batch independently, before the normal conversion and split."""
    remaining = 2 * _MAX_BYTES
    snapshots: dict[tuple[str, str], tuple[JsonDict, int]] = {}
    operation = request["operation"]

    def expand(item: JsonDict) -> tuple[JsonDict, JsonDict | None]:
        nonlocal remaining
        ref = item.get("feature_matrix")
        if not isinstance(ref, dict) or "receipt_path" not in ref:
            return item, None
        source = SavedElectronic.model_validate(ref)
        key = source.receipt_path, source.expected_file_sha256
        if key not in snapshots:
            content, kind = _checked_bytes(project, source)
            if len(content) > remaining:
                raise ValueError("saved_electronic_batches_exceed_64_mib")
            snapshots[key] = _parse(content, kind), len(content)
        # Shared files are pinned once in this call, but each expansion
        # counts against the limit and each target still validates all rows.
        data, size = snapshots[key]
        remaining -= size
        if remaining < 0:
            raise ValueError("saved_electronic_batches_exceed_64_mib")
        return _one_electronic(data, source, item, operation)

    def training(target: JsonDict) -> tuple[JsonDict, JsonDict | None]:
        expanded, audit = expand(target)
        batches = target.get("additional_batches")
        if isinstance(batches, list) and batches:
            items = [expand(b) if isinstance(b, dict) else (b, None) for b in batches]
            sources = [audit, *(s for _, s in items)]
            if any(sources):
                expanded = dict(expanded, additional_batches=[b for b, _ in items])
                audit = dict(audit or {}, batch_sources=sources)
        return expanded, audit

    if operation == "predict_grouped_v1":
        matrices = request.get("feature_matrices")
        if isinstance(matrices, list) and any(isinstance(m, dict) and "receipt_path" in m for m in matrices):
            if {"dataset", "datasets", "feature_matrix", "adsorption_study"} & request.keys():
                raise ValueError("saved_electronic_result_conflicting_sources")
            # Each file owns its own metadata; never broadcast one dataset to
            # the other batches or silently drop evidence from just one batch.
            options = {k: request[k] for k in ("screen", "acquisition") if k in request}
            parts = [expand(dict(options, feature_matrix=m)) for m in matrices]
            if any(audit is None for _, audit in parts):
                raise ValueError("saved_electronic_batches_require_all_references")
            expanded = dict(request, feature_matrices=[item["feature_matrix"] for item, _ in parts])
            if any("dataset" in item for item, _ in parts):
                if not all("dataset" in item for item, _ in parts):
                    raise ValueError("saved_electronic_batches_inconsistent_datasets")
                expanded["datasets"] = [item["dataset"] for item, _ in parts]
            return expanded, dict(batch_sources=[audit for _, audit in parts])
    if operation == "matrix_regression_v1":
        return training(_reopen_plans(project, request) if request.get("feedback") else request)
    if operation == "multiobjective_matrix_v1":
        targets = request.get("targets")
        if isinstance(targets, list) and all(isinstance(t, dict) for t in targets):
            results = [training(t) for t in targets]
            if any(audit for _, audit in results):
                return dict(request, targets=[t for t, _ in results]), dict(
                    targets={t["target"]["name"]: audit for t, audit in results if audit}
                )
        return request, None
    return expand(request)


def _one_electronic(
    data: JsonDict, source: SavedElectronic, request: JsonDict, operation: str,
) -> tuple[JsonDict, JsonDict]:
    """Use the complete successful electronic-post result, never paths or recipes inside it."""
    if "result" in data:
        if data.get("result_status", "ok") != "ok" or not isinstance(data["result"], dict):
            raise ValueError("invalid_saved_electronic_envelope")
        data = data["result"]
    if data.get("status") != "ok" or not isinstance(data.get("feature_matrix"), dict):
        raise ValueError("requires_complete_electronic_result")
    if {"dataset", "adsorption_study", "datasets", "feature_matrices"} & request.keys():
        raise ValueError("saved_electronic_result_conflicting_sources")
    matrix = data["feature_matrix"]
    dataset = data.get("dataset")
    study = data.get("adsorption_study")
    expanded = dict(request, feature_matrix=matrix)
    if dataset is not None:
        if not isinstance(dataset, dict):
            raise ValueError("invalid_saved_electronic_dataset")
        expanded["dataset"] = dataset
    if study is not None:
        if not isinstance(study, dict) or dataset is None:
            raise ValueError("invalid_saved_adsorption_study")
        if operation == "matrix_regression_v1":
            expanded["adsorption_study"] = study
        elif operation in ("multiobjective_matrix_v1", "sparse_multiobjective_v1"):
            raise ValueError("joint_targets_require_descriptors_without_adsorption_study")
        elif operation == "predict_multiobjective_v1" or request.get("acquisition") or request.get("screen"):
            raise ValueError("saved_adsorption_study_not_blind_pool")
    return expanded, dict(
        file_sha256=source.expected_file_sha256, matrix_sha256=digest(matrix),
        dataset_sha256=digest(dataset) if dataset is not None else None,
        study_sha256=study.get("sha256") if study else None, labels_from_study="adsorption_study" in expanded,
        original_calculation_files_reread=False,
    )


def _read(project: Path, source: SavedRegression) -> JsonDict:
    return _receipt(_read_project_json(project, source))


def _receipt(data: JsonDict, *, operation: str | None = None) -> JsonDict:
    operations = (operation,) if operation else ("matrix_regression_v1", "grouped_regression_v1")
    if "result" in data and isinstance(data["result"], dict):
        if operation and data.get("result_status", "ok") != "ok":
            # The router marks the entire sparse result partial when even
            # one *other* layer was not evaluable. Only a complete, hash-
            # checked panel and an explicitly evaluated layer can be used.
            result = data["result"]
            if not (
                operation == "sparse_multiobjective_v1" and data.get("call_status") == "ok"
                and data.get("result_status") == "partial" and result.get("operation") == operation
                and isinstance(result.get("receipt"), dict)
                and isinstance(result["receipt"].get("layers"), dict)
                and any(isinstance(r, dict) and r.get("status") == "not_evaluable"
                        for r in result["receipt"]["layers"].values())
            ):
                raise ValueError("invalid_saved_regression_envelope")
        data = data["result"]
    if operation is None and "sparse_multiobjective_v1" in (data.get("method"), data.get("operation")):
        raise ValueError("saved_sparse_specify_layer_from_fitted_layers")
    if "receipt" in data:
        if (
            data.get("schema_version") != "chem.compute.ml.preview-operation.v1"
            or data.get("status") != "ok"
            or data.get("operation") not in operations
            or not isinstance(data["receipt"], dict)
        ):
            raise ValueError("invalid_saved_regression_envelope")
        data = data["receipt"]
    return data


def read_table(project: Path, table: CsvReference) -> bytes:
    _check_dataset_paths(project, {table.csv_path})
    path = Path(table.csv_path)
    if path.suffix.lower() != ".csv":
        raise ValueError("grouped_csv_requires_project_csv")
    with path.open("rb") as stream:
        return stream.read(MAX_TABLE_BYTES + 1)


def _structure_reader(project: Path) -> Callable[[str, str], JsonDict]:
    """Bind optional candidate POSCARs in the project, including off-page records."""
    total = 0
    # One immutable input snapshot per file in this request only. Never
    # reuse an asserted SHA across paths or carry this cache between pages.
    checked: dict[str, JsonDict] = {}

    def read(path: str, expected: str) -> JsonDict:
        from chem_compute_vasp.electronic_adsorption import structure_context

        from servers.structure_poscar import parse_poscar

        nonlocal total
        local = project / path
        if previous := checked.get(str(local)):
            if previous["poscar_sha256"] != expected:
                raise ValueError("candidate_poscar_digest_mismatch")
            return dict(previous, poscar_path=path)
        _check_dataset_paths(project, {str(local)})
        size = local.stat().st_size
        total += size
        if local.name.upper().startswith("POTCAR") or not 0 < size <= 8_000_000 or total > 128_000_000:
            raise ValueError("invalid_candidate_poscar_attachment")
        structure = parse_poscar(local)
        if structure["source_poscar_sha256"] != expected:
            raise ValueError("candidate_poscar_digest_mismatch")
        fingerprint: Callable[..., str | None] = structure_context
        geometry = fingerprint(dict(
            symbols=structure["atom_symbols"], lattice_angstrom=structure["lattice"],
            fractional=structure["fractional"],
        ))
        if not geometry:
            raise ValueError("invalid_candidate_poscar_geometry")
        checked[str(local)] = dict(
            poscar_path=path, poscar_sha256=expected, structure_fingerprint=geometry,
            symbols=structure["symbols"], counts=structure["counts"], lattice_angstrom=structure["lattice"],
            selective_dynamics=structure["selective_dynamics"],
            fixed_atoms_1based=[i for i, row in enumerate(structure["selective_flags"], 1) if not any(row)],
            partial_constraints_1based=[i for i, row in enumerate(structure["selective_flags"], 1) if any(row) and not all(row)],
        )
        return checked[str(local)]

    return read


def _training_snapshot(content: bytes, kind: str, expected: str) -> JsonDict:
    """Retain only the verified model and training inputs, not plots or evaluation rows."""
    receipt = _receipt(_parse(content, kind))
    snapshot = _validated_training(receipt, expected)
    if snapshot["request"].get("compare_baselines") and snapshot["table_audit"]:
        advice = budget_guidance(receipt)
        prior = receipt.get("feedback_round")
        if isinstance(prior, dict) and prior.get("current_artifact_sha256") == expected:
            if prior.get("deferred"):
                snapshot["deferred"] = prior["deferred"]
            if (prior.get("observed_improvement") is False
                    and advice["model_driven_expansion"] == "requires_independent_evidence"):
                advice.update(model_driven_expansion="pause_no_fixed_test_improvement")
        snapshot["budget_guidance"] = advice
    return snapshot


def _validated_training(receipt: JsonDict, expected: str) -> JsonDict:
    artifact = receipt.get("artifact")
    if not isinstance(artifact, dict) or artifact.get("format") not in _SAVED_MODELS:
        raise ValueError("saved_regression_requires_exported_forest_or_formula")
    if receipt.get("artifact_sha256") != expected or digest(artifact) != expected:
        raise ValueError("artifact_digest_mismatch")
    raw = receipt.get("request")
    if (
        not isinstance(raw, dict) or digest(raw) != artifact.get("request_sha256")
        or receipt.get("request_sha256") != artifact.get("request_sha256")
    ):
        raise ValueError("saved_regression_training_request_mismatch")
    batch = GroupedRegression.model_validate(raw)
    if artifact["format"] != "grouped_rf_json_v1":
        formula = artifact.get("symbolic")
        if (
            not isinstance(formula, dict) or formula != receipt.get("symbolic")
            or batch.model_family != artifact.get("model_family")
            or any(k in receipt and receipt[k] != formula.get(k) for k in (
                "expression", "formula", "input_sha256", "native_report_sha256",
            ))
        ):
            raise ValueError("saved_regression_formula_mismatch")
        if "partition" in receipt:
            features = {f.name: dict(request_index=j, **f.model_dump()) for j, f in enumerate(batch.features)}
            if (
                batch.model_family != "sissopp" or receipt["partition"] != "final"
                or receipt["target"] != batch.target.model_dump()
                or receipt["native_settings"] != formula["native_settings"]
                or receipt["columns"] != {f"x{i}": features[name] for i, name in enumerate(artifact["selected_features"])}
            ):
                raise ValueError("saved_regression_formula_input_mismatch")
    version_of: Callable[[GroupedRegression], JsonDict] = _dataset_version
    provenance_of: Callable[[GroupedRegression], JsonDict | None] = label_provenance
    version, labels = version_of(batch), provenance_of(batch)
    if version != receipt.get("dataset_version") or version != artifact.get("dataset_version"):
        raise ValueError("saved_regression_dataset_version_mismatch")
    if (
        labels != artifact.get("label_provenance") or labels != receipt.get("label_provenance")
        or artifact.get("features") != raw["features"] or artifact.get("target") != raw["target"]
        or any(receipt.get(k) != artifact.get(k) for k in ("selected_features", "label_context", "training_bounds"))
    ):
        raise ValueError("saved_regression_training_evidence_mismatch")
    return dict(request=raw, artifact=artifact, table_audit=receipt.get("table_audit"))


def reopen_explanation(project: Path, request: JsonDict) -> JsonDict:
    """Use the exact retained request and reference, not any paths named inside the file."""
    if request.get("regression_receipt") is not None:
        raise ValueError("saved_explanation_conflicting_regression_receipt")
    source = SavedRegression.model_validate(request["regression"])
    receipt = _receipt(_read_project_json(project, source), operation="grouped_regression_v1")
    original = receipt.get("request")
    if "matrix" in receipt:
        raise ValueError("saved_explanation_requires_original_matrix_inputs")
    if not isinstance(original, dict) or original.get("operation") != "grouped_regression_v1":
        raise ValueError("saved_explanation_requires_complete_grouped_regression")
    # Keep the independent canonical receipt and artifact pins, if supplied.
    # read_batch checks row order, versions and reference evidence before fitting.
    return dict(request, regression=original, regression_receipt=receipt)


def reopen_joint(project: Path, request: JsonDict) -> tuple[JsonDict, JsonDict]:
    """Read the original joint receipt. Never assemble models from different fits."""
    source = SavedJointRegression.model_validate(request["bundle"])
    receipt = _receipt(_read_project_json(project, source), operation="multiobjective_matrix_v1")
    bundle, targets = receipt.get("bundle"), receipt.get("targets")
    if not isinstance(bundle, dict) or receipt.get("bundle_sha256") != request["expected_bundle_sha256"]:
        raise ValueError("saved_joint_bundle_mismatch")
    models = bundle.get("models")
    if not isinstance(models, dict) or not isinstance(targets, dict) or models.keys() != targets.keys():
        raise ValueError("saved_joint_targets_mismatch")
    for name, model in models.items():
        artifact = model["artifact"]
        if not isinstance(artifact, dict) or artifact.get("format") not in _SAVED_MODELS:
            raise ValueError(f"saved_joint_requires_exported_forest_or_formula:{name}")
        summary = targets[name]
        if (
            summary["unit"] != artifact["target"]["unit"]
            or summary["labelled"] != len(artifact["seen"]["sample_id"])
            or summary.get("symbolic") != artifact.get("symbolic")
        ):
            raise ValueError(f"saved_joint_target_summary_mismatch:{name}")
    # predict_multiobjective hashes the bundle before cache access and
    # verifies each artifact and the common descriptors during scoring.
    return dict(request, bundle=bundle), dict(
        file_sha256=source.expected_file_sha256, bundle_sha256=receipt["bundle_sha256"],
        refitted=False, original_label_sources_reread=False,
    )


def reopen_regression(project: Path, request: JsonDict) -> tuple[JsonDict, JsonDict]:
    """Always recheck the project file. Only a byte-identical model may reuse prior validation."""
    if "layer" in request["artifact"]:
        from chem_compute_ml.sparse_multiobjective import saved_layer_model

        if isinstance(request.get("candidates"), dict):
            raise ValueError("saved_sparse_use_inline_candidates_or_electronic_matrix")
        layer = SavedSparseLayer.model_validate(request["artifact"])
        panel = _receipt(_read_project_json(project, layer), operation="sparse_multiobjective_v1")
        model, info = saved_layer_model(panel, layer.layer, request["expected_sha256"])
        return dict(request, artifact=model), dict(info, file_sha256=layer.expected_file_sha256)
    source = SavedRegression.model_validate(request["artifact"])
    content, kind = _checked_bytes(project, source)
    expected = request["expected_sha256"]
    policy = request.get("cache_policy")
    extra: JsonDict = {}
    if policy in ("use", "refresh", "discard") and len(content) <= RegressionCache._MAX_BYTES:
        key = digest([str(project), source.receipt_path, source.expected_file_sha256, expected])
        load = partial(_training_snapshot, content, kind, expected)
        receipt, _, extra["snapshot_cache_status"] = _TRAINING_SNAPSHOTS.resolve(key, load, policy)
    else:
        receipt = _training_snapshot(content, kind, expected)
    artifact = receipt["artifact"]
    batch = GroupedRegression.model_validate(receipt["request"])
    version, labels = artifact["dataset_version"], artifact.get("label_provenance")
    if isinstance(request.get("candidates"), dict):
        pool = CandidateCsv.model_validate(request["candidates"])
        deferred = receipt.get("deferred") if pool.from_training_table else None
        if pool.follow_up and deferred:
            exclusions = sorted(set(pool.follow_up.exclude_sample_ids).union(deferred))
            pool = pool.model_copy(update={"follow_up": pool.follow_up.model_copy(update={"exclude_sample_ids": exclusions})})
        request, audit = expand_pool(request, batch, pool, partial(read_table, project), receipt, _structure_reader(project))
        if deferred:
            audit["deferred"] = deferred
        if pool.follow_up:
            audit["budget_guidance"] = receipt["budget_guidance"]
        extra["candidate_table"] = audit
    return dict(request, artifact=artifact), dict(
        **extra,
        file_sha256=source.expected_file_sha256, training_request_sha256=artifact["request_sha256"],
        dataset_sha256=version["sha256"], partitions=version["partitions"],
        label_context=artifact.get("label_context"), label_provenance=labels,
        labelled_rows_checked=len(batch.rows),
        training_rows_checked=sum(row.split in (None, "train") for row in batch.rows),
        refitted=False, original_label_sources_reread=False,
    )


def reopen_status_model(project: Path, source: SavedRegression, plan: JsonDict, matrix: JsonDict) -> JsonDict:
    """Reuse the exact model behind the validated zero-batch plan, not its old validation metrics."""
    feedback = matrix["feedback"]
    pin = feedback["previous_artifact_sha256"]
    restored, evidence = reopen_regression(project, dict(artifact=source.model_dump(), expected_sha256=pin))
    model = restored["artifact"]
    if (
        model["format"] != "grouped_rf_json_v1" or not model["identity_bound"] or model["matrix_spec"] != matrix["spec"]
        or model["request_sha256"] != plan["parent_request_sha256"]
        or model["dataset_version"]["sha256"] != feedback["previous_dataset_sha256"]
    ):
        raise ValueError("status_model_parent_mismatch")
    return dict(
        status_only=True, artifact_sha256=pin, reopened_training=evidence,
        dataset_version=model["dataset_version"], matrix=dict(feedback=feedback),
    )
